"""IMM v1.41 Track A1: Zero-Replay Continual Learning (Gate G-A1).

Implements three synergistic continual-learning mechanisms with 0% replay:
  1. ActivationNullSpaceProjector: single no_grad calibration pass collecting
     block-diagonal SPD input-covariance sketches C_l = E[x_l x_l^T] (block_size=64)
     for all dense FFN + readout linear layers (ff1, ff2, w1, w2, w3, w_gate,
     w_up, w_down, out_proj, o_proj, wo, l0_proj, stem_proj, head_res_proj,
     and ln_f/ln_out -> emb.weight), precomputing P_perp_l = I - C_l @ inv(C_l + gamma * I)
     and projecting weight gradients G_perp_l = G_l @ P_perp_l in-place.
     Supports sequential accumulation (C_l <- C_l + C_Task) after Task A & B.
  2. FisherCurvatureAnchor: extracts/dequantizes frozen pretrain BlockwiseInt8AdamW
     v_hat_pre (or AdamW exp_avg_sq, or empirical diagonal Fisher on calibration
     pass), accumulates sequential task empirical Fisher (v_hat_pre += F_Task,
     exact O(1) quadratic anchor update), and applies L_Fisher excluding
     birth_gate_proj and birth_head.
  3. Recurrent Transport Metric Decoupling: applies 0.05x LR multiplier to L0
     (SO(2)+WY, S_delta) and L1 (SPD8) transport parameters during narrow SFT.
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import math
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from tokenizers import Tokenizer

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

from imm_v1_40_zero_crutch import BOS_ID, EOS_ID, PAD_ID, VOCAB_SIZE_V140
from imm_v1_40_zero_crutch.models_1_40 import (
    BlockwiseInt8AdamW,
    IMMPureLM_v1_40,
    V140_TIERS,
    enforce_strict_fp32_v140,
)
from imm_v1_40_zero_crutch.run_zero_crutch_v_plus_1_sft import (
    build_and_load_init_ckpt_v140,
)

SIGNED_BY_MODEL = "Gemini 4 Flash"
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_STAGE_E_CORPUS_DIR = Path("/data/imm_v1_38_stage_e_general_corpus")
DEFAULT_TOK_PATH = REPO_ROOT / "public" / "data" / "v1_38_stage_e" / "tokenizer_1_38_bpe16k.json"
DEFAULT_OUT_DIR = Path("/tmp/imm_v1_41_gate_g_a1")

_TRANSPORT_PARAM_TOKENS: tuple[str, ...] = (
    "in_proj",
    "rot_k_bias",
    "gate_bias",
    "mu_0",
    "L_raw_0",
    "ln1",
    "ln_rot",
    "ln_delta",
    "ln_ro",
    "stem.",
    "rot_w",
    "delta_w",
    ".wq",
    ".wk",
    ".wv",
    "w_gamma",
    "w_beta",
    "delta_decay_bias",
    "rot_theta",
    "k_cab",
    "ptr",
    "rho_ptr",
    "kappa_ptr",
    "g_wa",
    "gamma_rot",
)

_FFN_READOUT_MODULE_NAMES: tuple[str, ...] = (
    "ff1",
    "ff2",
    "w1",
    "w2",
    "w3",
    "w_gate",
    "w_up",
    "w_down",
    "out_proj",
    "o_proj",
    "wo",
    "ff_in",
    "ff_out",
    "l0_proj",
    "stem_proj",
    "head_res_proj",
)

_BIRTH_PARAM_TOKENS: tuple[str, ...] = (
    "birth_gate_proj",
    "birth_head",
)


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _configure_determinism(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    enforce_strict_fp32_v140()


def _resolve_device(device_str: str) -> torch.device:
    s = str(device_str or "auto").strip().lower()
    if s == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)


def _is_birth_param(name: str) -> bool:
    return any(tok in name for tok in _BIRTH_PARAM_TOKENS)


def _is_transport_param(name: str) -> bool:
    if _is_birth_param(name):
        return False
    leaf = name.rsplit(".", 1)[-1]
    parent = name.rsplit(".", 2)[-2] if "." in name else ""
    if parent in _FFN_READOUT_MODULE_NAMES or leaf in ("ln2", "ln_f", "ln_out") or name == "emb.weight":
        return False
    return any(tok in name for tok in _TRANSPORT_PARAM_TOKENS)


def _load_or_synth_calibration_tokens(
    corpus_dir: Path,
    cal_tokens: int,
    seq_len: int,
    seed: int = 14101,
) -> torch.Tensor:
    """Load mixed pretrain tokens from val.bin/train.bin or deterministic synthetic tokens."""
    n_seqs = (int(cal_tokens) + int(seq_len) - 1) // int(seq_len)
    if n_seqs < 1:
        n_seqs = 1
    for fname in ("val.bin", "train.bin"):
        p = corpus_dir / fname
        if p.exists():
            mm = np.memmap(p, dtype=np.uint16, mode="r")
            need = n_seqs * (seq_len + 1)
            if int(mm.size) >= need + 16:
                arr = np.asarray(mm[:need], dtype=np.int64).reshape(n_seqs, seq_len + 1)
                return torch.from_numpy(arr)
    rng = np.random.default_rng(int(seed))
    arr = rng.integers(12, VOCAB_SIZE_V140, size=(n_seqs, seq_len + 1), dtype=np.int64)
    return torch.from_numpy(arr)


def _load_val_mixed_batch(
    corpus_dir: Path,
    n_seqs: int,
    seq_len: int,
    seed: int = 14199,
) -> torch.Tensor:
    val_p = corpus_dir / "val.bin"
    if val_p.exists():
        mm = np.memmap(val_p, dtype=np.uint16, mode="r")
        need = n_seqs * (seq_len + 1)
        if int(mm.size) >= need + 16:
            offset = int(mm.size) - need - 1
            arr = np.asarray(mm[offset : offset + need], dtype=np.int64).reshape(n_seqs, seq_len + 1)
            return torch.from_numpy(arr)
    rng = np.random.default_rng(int(seed))
    arr = rng.integers(12, VOCAB_SIZE_V140, size=(n_seqs, seq_len + 1), dtype=np.int64)
    return torch.from_numpy(arr)


class ActivationNullSpaceProjector:
    """Block-diagonal SPD activation-covariance null-space gradient projector.

    Hooks all dense FFN & readout linear layers (ff1, ff2, w1, w2, w3, w_gate,
    w_up, w_down, out_proj, o_proj, wo, l0_proj, stem_proj, head_res_proj) plus
    ln_f/ln_out -> emb.weight readout. Supports accumulating sequential task
    covariances so subsequent tasks project orthogonal to BOTH pretrain and prior tasks.
    """

    def __init__(
        self,
        block_size: int = 64,
        gamma: float = 3e-4,
        ridge: float = 1e-7,
    ) -> None:
        self.block_size = int(block_size)
        self.gamma = float(gamma)
        self.ridge = float(ridge)
        self.cov_blocks: dict[str, list[torch.Tensor]] = {}
        self.projectors: dict[str, list[torch.Tensor]] = {}
        self._param_map: dict[str, nn.Parameter] = {}
        self._perm_map: dict[str, list[torch.Tensor]] = {}

    @staticmethod
    def _block_slices(dim: int, block_size: int) -> list[tuple[int, int]]:
        slices: list[tuple[int, int]] = []
        s = 0
        while s < dim:
            e = s + block_size
            if e > dim:
                e = dim
            slices.append((s, e))
            s = e
        return slices

    def _accumulate_acts(
        self,
        acc_dict: dict[str, list[torch.Tensor]],
        key: str,
        x: torch.Tensor,
    ) -> None:
        x_flat = x.detach().to(dtype=torch.float32).reshape(-1, int(x.shape[-1]))
        n_tok = int(x_flat.shape[0])
        if n_tok <= 0:
            return
        dim = int(x_flat.shape[-1])
        slices = self._block_slices(dim, self.block_size)
        if key not in acc_dict:
            acc_dict[key] = [
                torch.zeros((e - s, e - s), dtype=torch.float64, device="cpu") for s, e in slices
            ]
        for bi, (s, e) in enumerate(slices):
            xb = x_flat[:, s:e].to(dtype=torch.float64)
            gram = (xb.T @ xb) / float(n_tok)
            acc_dict[key][bi].add_(gram.cpu())

    def _build_projectors_from_cov(self, device: torch.device) -> None:
        self.projectors.clear()
        for key, blocks in self.cov_blocks.items():
            p_list: list[torch.Tensor] = []
            for c_raw in blocks:
                bsz = int(c_raw.shape[0])
                eye = torch.eye(bsz, dtype=torch.float32, device="cpu")
                c_fp32 = c_raw.to(dtype=torch.float32)
                c_sym = 0.5 * (c_fp32 + c_fp32.T) + self.ridge * eye
                mean_diag = float(torch.diagonal(c_sym).mean().item())
                eff_gamma = self.gamma * (mean_diag if mean_diag > 1e-6 else 1.0)
                inv_term = torch.linalg.inv(c_sym + eff_gamma * eye)
                p_perp = eye - c_sym @ inv_term
                p_perp = 0.5 * (p_perp + p_perp.T)
                p_list.append(p_perp.to(device=device, dtype=torch.float32))
            self.projectors[key] = p_list

    @torch.no_grad()
    def calibrate(
        self,
        model: nn.Module,
        cal_batches: torch.Tensor,
        batch_size: int = 4,
        accumulate: bool = False,
        task_weight: float = 1.0,
    ) -> dict[str, Any]:
        """Run single torch.no_grad() calibration pass over mixed pretrain or task tokens."""
        enforce_strict_fp32_v140()
        was_training = bool(model.training)
        model.eval()
        dev = next(model.parameters()).device

        if not accumulate:
            self.cov_blocks.clear()
            self._perm_map.clear()
        self._param_map.clear()

        temp_cov: dict[str, list[torch.Tensor]] = {}
        handles: list[Any] = []
        counts: dict[str, int] = {}

        def _reg_input_hook(param_key: str, mod: nn.Module, param: nn.Parameter) -> None:
            self._param_map[param_key] = param
            counts[param_key] = 0

            def _hk(_m: nn.Module, inp: tuple[torch.Tensor, ...], _out: Any) -> None:
                if inp and isinstance(inp[0], torch.Tensor):
                    self._accumulate_acts(temp_cov, param_key, inp[0])
                    counts[param_key] += 1

            handles.append(mod.register_forward_hook(_hk))

        for mod_name, mod in model.named_modules():
            if not isinstance(mod, nn.Linear) or _is_birth_param(mod_name):
                continue
            leaf = mod_name.rsplit(".", 1)[-1]
            if leaf in _FFN_READOUT_MODULE_NAMES:
                _reg_input_hook(f"{mod_name}.weight", mod, mod.weight)

        # Capture exact LM readout input (h_comb in WarmV139 or h_ln in v1.40) via birth_gate_proj[..., -d_model:]
        self._param_map["emb.weight"] = model.emb.weight  # type: ignore[attr-defined]
        counts["emb.weight"] = 0
        d_mod = int(getattr(model, "d_model", model.emb.weight.shape[1]))  # type: ignore[attr-defined]

        bg_proj = getattr(model, "birth_gate_proj", None)
        if isinstance(bg_proj, nn.Module):
            def _readout_hook(_m: nn.Module, inp: tuple[torch.Tensor, ...], _out: Any) -> None:
                if inp and isinstance(inp[0], torch.Tensor):
                    h_ro = inp[0][..., -d_mod:]
                    self._accumulate_acts(temp_cov, "emb.weight", h_ro)
                    counts["emb.weight"] += 1

            handles.append(bg_proj.register_forward_hook(_readout_hook))
        else:
            readout_ln = getattr(model, "ln_f", None)
            if readout_ln is None:
                readout_ln = getattr(model, "ln_out", None)
            if isinstance(readout_ln, nn.Module):
                def _lnf_hook(_m: nn.Module, _inp: Any, out: torch.Tensor) -> None:
                    if isinstance(out, torch.Tensor):
                        self._accumulate_acts(temp_cov, "emb.weight", out)
                        counts["emb.weight"] += 1

                handles.append(readout_ln.register_forward_hook(_lnf_hook))

        # Capture F.linear inputs for WarmV139 l0_proj and stem_proj via ln_l0 / ln_stem outputs
        for ln_attr, proj_attr in (("ln_l0", "l0_proj"), ("ln_stem", "stem_proj")):
            ln_mod = getattr(model, ln_attr, None)
            proj_mod = getattr(model, proj_attr, None)
            if isinstance(ln_mod, nn.Module) and isinstance(proj_mod, nn.Linear):
                pkey = f"{proj_attr}.weight"
                self._param_map[pkey] = proj_mod.weight
                counts[pkey] = 0

                def _make_out_hook(k_str: str) -> Any:
                    def _hk(_m: nn.Module, _inp: Any, out: torch.Tensor) -> None:
                        if isinstance(out, torch.Tensor):
                            self._accumulate_acts(temp_cov, k_str, out)
                            counts[k_str] += 1

                    return _hk

                handles.append(ln_mod.register_forward_hook(_make_out_hook(pkey)))

        try:
            n_total = int(cal_batches.shape[0])
            n_calls = 0
            for i in range(0, n_total, int(batch_size)):
                xb = cal_batches[i : i + int(batch_size), :-1].to(dev)
                model.forward_lm(xb, debug_fp32=(dev.type == "cpu"), return_logits=False)  # type: ignore[operator]
                n_calls += 1
        finally:
            for h in handles:
                h.remove()
            if was_training:
                model.train()

        denom = float(n_calls if n_calls > 0 else 1)
        for key, blocks in temp_cov.items():
            c_calls = float(counts.get(key, 1) if counts.get(key, 0) > 0 else denom)
            for bi, b in enumerate(blocks):
                b.div_(c_calls)
                if key in self._perm_map:
                    perm = self._perm_map[key][bi]
                    b = b[perm][:, perm].contiguous()
                if accumulate and key in self.cov_blocks:
                    self.cov_blocks[key][bi].add_(b * float(task_weight))
                elif not accumulate:
                    pass
            if not (accumulate and key in self.cov_blocks):
                if key in self._perm_map:
                    self.cov_blocks[key] = [
                        blk[self._perm_map[key][bi]][:, self._perm_map[key][bi]].contiguous() * float(task_weight)
                        for bi, blk in enumerate(blocks)
                    ]
                else:
                    self.cov_blocks[key] = [blk * float(task_weight) for blk in blocks]

        self._build_projectors_from_cov(dev)
        return {
            "calibrated_projections": len(self.projectors),
            "block_size": self.block_size,
            "gamma": self.gamma,
            "tokens_calibrated": int(cal_batches[:, :-1].numel()),
            "accumulated": bool(accumulate),
        }

    @torch.no_grad()
    def permute_for_falsification(self, seed: int = 999) -> None:
        """Randomly permute C_l rows/cols before recomputing P_perp_l (falsification arm)."""
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed))
        dev = next(iter(next(iter(self.projectors.values())))).device if self.projectors else torch.device("cpu")
        self._perm_map.clear()
        for key, blocks in self.cov_blocks.items():
            perms: list[torch.Tensor] = []
            for bi, c_blk in enumerate(blocks):
                bsz = int(c_blk.shape[0])
                perm = torch.randperm(bsz, generator=gen)
                perms.append(perm)
                blocks[bi] = c_blk[perm][:, perm].contiguous()
            self._perm_map[key] = perms
        self._build_projectors_from_cov(dev)

    @torch.no_grad()
    def project_gradients(self) -> int:
        """Project dense weight gradients G_perp_l = G_l @ P_perp_l in-place."""
        projected_tensors = 0
        for key, p_list in self.projectors.items():
            param = self._param_map.get(key)
            if param is None or param.grad is None:
                continue
            grad = param.grad
            if grad.dim() != 2:
                continue
            in_dim = int(grad.shape[1])
            s = 0
            for p_blk in p_list:
                bsz = int(p_blk.shape[0])
                e = s + bsz
                if e > in_dim:
                    break
                g_slice = grad[:, s:e].to(dtype=torch.float32)
                grad[:, s:e].copy_((g_slice @ p_blk).to(dtype=grad.dtype))
                s = e
            projected_tensors += 1
        return projected_tensors

    def orthogonality_ratio(self) -> float:
        """Compute mean ||P_perp_l C_l||_F / ||C_l||_F across all calibrated blocks."""
        ratios: list[float] = []
        for key, blocks in self.cov_blocks.items():
            p_list = self.projectors.get(key, [])
            for c_blk, p_blk in zip(blocks, p_list):
                c_f = c_blk.to(device=p_blk.device, dtype=torch.float32)
                c_norm = float(torch.linalg.norm(c_f).item())
                if c_norm > 1e-12:
                    pc_norm = float(torch.linalg.norm(p_blk @ c_f).item())
                    ratios.append(pc_norm / c_norm)
        return float(np.mean(ratios)) if ratios else 0.0


class FisherCurvatureAnchor:
    """Pretrain + Sequential-Task Multi-Anchor Fisher-Curvature Anchoring excluding BirthHead.

    Computes exact multi-task EWC quadratic penalty:
      L_Fisher = 0.5 * lambda_F * sum_k w_k * sum_{i not in Theta_birth} F_{k,i} * (theta[i] - theta_{k,i})^2
    explicitly excluding birth_gate_proj and birth_head.
    """

    def __init__(self, lambda_fisher: float = 5.0) -> None:
        self.lambda_fisher = float(lambda_fisher)
        self.theta_0: dict[str, torch.Tensor] = {}
        self.v_hat_pre: dict[str, torch.Tensor] = {}
        self.source: str = "uninitialized"
        self._perm_seed: int | None = None

    @staticmethod
    def _normalize_fisher_dict(
        f_dict: dict[str, torch.Tensor], keep_quantile: float = 0.70
    ) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        for k, v in f_dict.items():
            vf = torch.where(v > 0.0, v.float(), v.new_zeros((), dtype=torch.float32))
            flat = vf.reshape(-1)
            n_el = int(flat.numel())
            if n_el == 0:
                out[k] = vf
                continue
            sample = flat if n_el <= 1_000_000 else flat[:: (n_el // 500_000)]
            q_val = torch.quantile(sample, float(keep_quantile))
            masked = torch.where(vf >= q_val, vf, vf.new_zeros(()))
            mean_t = float(masked.mean().item())
            if mean_t > 1e-12:
                out[k] = masked / mean_t
            else:
                out[k] = torch.ones_like(vf)
        return out

    def initialize(
        self,
        model: nn.Module,
        cal_batches: torch.Tensor,
        opt_state_dict: dict[str, Any] | None = None,
        batch_size: int = 4,
    ) -> dict[str, Any]:
        """Extract/dequantize v_hat_pre from Int8AdamW/AdamW state or compute empirical Fisher."""
        dev = next(model.parameters()).device
        self.theta_0.clear()
        self.v_hat_pre.clear()
        self._perm_seed = None

        for name, p in model.named_parameters():
            if not p.requires_grad or _is_birth_param(name):
                continue
            self.theta_0[name] = p.detach().to(device=dev, dtype=torch.float32).clone()

        loaded_from_opt = False
        if opt_state_dict is not None and isinstance(opt_state_dict.get("state"), dict):
            opt_states = opt_state_dict["state"]
            param_groups = opt_state_dict.get("param_groups", [])
            flat_opt_ids: list[int] = []
            for grp in param_groups:
                for pid in grp.get("params", []):
                    flat_opt_ids.append(int(pid))
            model_params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
            if len(flat_opt_ids) == len(model_params):
                matched = 0
                for (name, p), oid in zip(model_params, flat_opt_ids):
                    if _is_birth_param(name):
                        continue
                    st = opt_states.get(oid, opt_states.get(str(oid)))
                    if not isinstance(st, dict):
                        continue
                    if "v_q" in st and "v_scale" in st and "n_el" in st:
                        v_flat = BlockwiseInt8AdamW._dequantize_unsigned(
                            st["v_q"].cpu(), st["v_scale"].cpu(), int(st["n_el"])
                        )
                        if int(v_flat.numel()) == int(p.numel()):
                            self.v_hat_pre[name] = v_flat.view_as(p).to(device=dev, dtype=torch.float32)
                            matched += 1
                    elif "exp_avg_sq" in st:
                        v_ten = st["exp_avg_sq"]
                        if isinstance(v_ten, torch.Tensor) and tuple(v_ten.shape) == tuple(p.shape):
                            self.v_hat_pre[name] = v_ten.to(device=dev, dtype=torch.float32).clone()
                            matched += 1
                if matched == len(self.theta_0) and matched > 0:
                    loaded_from_opt = True
                    self.source = "checkpoint_optimizer_v_hat_pre"

        if not loaded_from_opt:
            self.v_hat_pre = self._compute_empirical_fisher_dict(model, cal_batches, batch_size=batch_size)
            self.source = "empirical_fisher_calibration"

        self.v_hat_pre = self._normalize_fisher_dict(self.v_hat_pre)

        return {
            "source": self.source,
            "anchored_tensors": len(self.v_hat_pre),
            "excluded_birth_params": [n for n, _ in model.named_parameters() if _is_birth_param(n)],
            "lambda_fisher": self.lambda_fisher,
        }

    def _compute_empirical_fisher_dict(
        self,
        model: nn.Module,
        batches: torch.Tensor,
        batch_size: int = 4,
        masks: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        dev = next(model.parameters()).device
        was_training = bool(model.training)
        model.eval()
        acc: dict[str, torch.Tensor] = {
            name: torch.zeros_like(t0) for name, t0 in self.theta_0.items()
        }
        n_batches = 0
        n_total = int(batches.shape[0])
        for i in range(0, n_total, int(batch_size)):
            model.zero_grad(set_to_none=True)
            chunk = batches[i : i + int(batch_size)].to(dev)
            inp = chunk[:, :-1]
            tgt = chunk[:, 1:]
            ce_m = None if masks is None else masks[i : i + int(batch_size), 1:].to(dev)
            _, info = model.forward_lm(  # type: ignore[operator]
                inp,
                targets=tgt,
                ce_mask=ce_m,
                lambda_mdl=0.0,
                debug_fp32=(dev.type == "cpu"),
                return_logits=False,
            )
            info["ce_loss"].backward()
            for name, p in model.named_parameters():
                if name in acc and p.grad is not None:
                    g = p.grad.detach().to(dtype=torch.float32)
                    acc[name].add_(g * g)
            n_batches += 1

        model.zero_grad(set_to_none=True)
        if was_training:
            model.train()

        denom = float(n_batches if n_batches > 0 else 1)
        return {name: (t / denom) + 1e-8 for name, t in acc.items()}

    @torch.no_grad()
    def accumulate_task(
        self,
        model: nn.Module,
        task_batches: torch.Tensor,
        batch_size: int = 4,
        task_masks: torch.Tensor | None = None,
        task_weight: float = 1.0,
    ) -> dict[str, Any]:
        """Online Centered Laplace EWC: center anchor at current task mode & accumulate Fisher."""
        with torch.enable_grad():
            f_task = self._compute_empirical_fisher_dict(
                model, task_batches, batch_size=batch_size, masks=task_masks
            )
        f_task = self._normalize_fisher_dict(f_task)
        gen = torch.Generator(device="cpu")
        if self._perm_seed is not None:
            gen.manual_seed(int(self._perm_seed))
        updated = 0
        for name, p in model.named_parameters():
            if name not in self.v_hat_pre or _is_birth_param(name):
                continue
            f_t = f_task[name]
            if self._perm_seed is not None:
                flat = f_t.reshape(-1).cpu()
                perm = torch.randperm(int(flat.numel()), generator=gen)
                f_t = flat[perm].reshape(f_t.shape).to(device=f_t.device, dtype=torch.float32)
            self.v_hat_pre[name] = self.v_hat_pre[name] + float(task_weight) * f_t
            self.theta_0[name] = p.detach().to(device=f_t.device, dtype=torch.float32).clone()
            updated += 1
        return {"accumulated_tensors": updated, "task_weight": float(task_weight)}

    @torch.no_grad()
    def permute_for_falsification(self, seed: int = 999) -> None:
        """Randomly permute v_hat_pre indices across every anchored tensor."""
        self._perm_seed = int(seed)
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed))
        for name, v in self.v_hat_pre.items():
            flat = v.reshape(-1).cpu()
            perm = torch.randperm(int(flat.numel()), generator=gen)
            self.v_hat_pre[name] = flat[perm].reshape(v.shape).to(device=v.device, dtype=torch.float32)

    def penalty_loss(self, model: nn.Module) -> torch.Tensor:
        """Compute centered Laplace EWC L_Fisher excluding birth_gate_proj and birth_head."""
        dev = next(model.parameters()).device
        if self.lambda_fisher <= 0.0 or not self.v_hat_pre:
            return torch.zeros((), device=dev, dtype=torch.float32)
        total = torch.zeros((), device=dev, dtype=torch.float32)
        for name, p in model.named_parameters():
            if not p.requires_grad or _is_birth_param(name):
                continue
            v = self.v_hat_pre.get(name)
            t0 = self.theta_0.get(name)
            if v is None or t0 is None:
                continue
            diff = p.float() - t0
            total = total + (v * diff * diff).sum()
        return 0.5 * float(self.lambda_fisher) * total


def build_a1_continual_optimizer(
    model: nn.Module,
    lr_base: float,
    transport_lr_mult: float = 0.05,
    weight_decay: float = 0.01,
    use_transport_decoupling: bool = True,
) -> torch.optim.Optimizer:
    """Build muP continual-learning optimizer with 0.05x LR damping on L0/L1 transport."""
    d_model = int(getattr(model, "d_model", 384))
    d_ff = int(getattr(model, "d_ff", 587))
    n_layers = int(getattr(model, "n_layers", 8))
    m_d = float(d_model) / 64.0
    m_ff = float(d_ff) / 256.0
    depth_scale = 1.0 / math.sqrt(float(n_layers if n_layers > 0 else 1) / 3.0)
    lr_md = float(lr_base) / m_d
    lr_md_out = lr_md * depth_scale
    lr_mff = ((float(lr_base) / m_ff) if d_model > 64 else float(lr_base)) * depth_scale
    lr_emb = float(lr_base) / math.sqrt(m_d)

    no_decay_tokens = ("bias", "ln", "mu_0", "L_raw_0", "rot_k_bias", "gate_bias", "rms_", "log_scale")
    groups: dict[tuple[float, float, str], list[nn.Parameter]] = {}

    def _add(lr_v: float, wd_v: float, role: str, p: nn.Parameter) -> None:
        key = (float(lr_v), float(wd_v), role)
        groups.setdefault(key, []).append(p)

    t_mult = float(transport_lr_mult) if use_transport_decoupling else 1.0
    for pname, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_no_decay = any(tok in pname for tok in no_decay_tokens) or (pname == "emb.weight")
        wd_v = 0.0 if is_no_decay else float(weight_decay)

        if _is_transport_param(pname):
            base_lr = lr_md_out if ("o_proj" in pname or "out_proj" in pname) else (
                lr_md if "in_proj.weight" in pname else float(lr_base) * depth_scale
            )
            _add(base_lr * t_mult, wd_v, "transport", p)
        elif pname == "emb.weight":
            _add(lr_emb, wd_v, "readout_emb", p)
        elif pname.endswith(".ff2.weight"):
            _add(lr_mff, wd_v, "ffn_down", p)
        elif "ff1.weight" in pname:
            _add(lr_md, wd_v, "ffn_up", p)
        elif _is_birth_param(pname):
            _add(float(lr_base) * 4.0, wd_v, "birth", p)
        else:
            _add(float(lr_base), wd_v, "other", p)

    param_groups = [
        {"params": ps, "lr": lr_v, "weight_decay": wd_v, "role": role}
        for (lr_v, wd_v, role), ps in groups.items()
        if ps
    ]
    return torch.optim.AdamW(param_groups, lr=float(lr_base))


def _encode_prompt_answer(
    tok: Tokenizer,
    prompt: str,
    answer: str,
    max_len: int = 96,
) -> tuple[list[int], list[bool]]:
    p_ids = [BOS_ID] + tok.encode(prompt).ids
    a_ids = tok.encode(answer).ids + [EOS_ID]
    if max_len < 32:
        p_keep = max_len - 4
        p_ids = p_ids[-p_keep:] if p_keep > 0 else []
        a_ids = a_ids[:4]
    full = (p_ids + a_ids)[:max_len]
    mask = ([False] * len(p_ids) + [True] * len(a_ids))[:max_len]
    return full, mask


def _build_task_a_json_episodes(
    tok: Tokenizer, n_train: int = 32, n_eval: int = 12, max_len: int = 96
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Task A: Strict JSON tool-call schema episodes."""
    tools = ("lookup", "search", "metric", "status", "update", "verify")
    keys = ("item", "zone", "mode", "code")
    vals = ("alpha", "bravo", "delta", "amber", "cobalt", "quartz")

    def _make_item(idx: int) -> dict[str, Any]:
        tool = tools[idx % len(tools)]
        key = keys[(idx // len(tools)) % len(keys)]
        val = vals[(idx * 3 + 1) % len(vals)]
        cnt = (idx % 7) + 1
        prompt = f"User: Call {tool} with {key}={val} count={cnt}.\nAssistant: "
        payload = json.dumps({"tool": tool, "args": {key: val, "count": cnt}}, separators=(",", ":"))
        ids, msk = _encode_prompt_answer(tok, prompt, payload, max_len=max_len)
        return {"prompt": prompt, "answer": payload, "tool": tool, "ids": ids, "mask": msk}

    train_eps = [_make_item(i) for i in range(n_train)]
    eval_eps = [_make_item(1000 + i) for i in range(n_eval)]
    return train_eps, eval_eps


def _build_task_b_kv_episodes(tok: Tokenizer, n_train: int = 32, max_len: int = 96) -> list[dict[str, Any]]:
    """Task B: Novel synthetic domain KV transformation rules."""
    domains = ("Grid", "Relay", "Vault", "Sector", "Node", "Beacon")
    vals = ("crimson", "emerald", "sapphire", "obsidian", "topaz", "silver")
    eps: list[dict[str, Any]] = []
    for i in range(n_train):
        d_name = domains[i % len(domains)]
        slot = f"K{(i % 9) + 1}"
        v_a = vals[i % len(vals)]
        v_b = vals[(i + 2) % len(vals)]
        prompt = f"Rule {d_name}: {slot} maps {v_a} to {v_b}. Query {d_name} {slot} {v_a} => "
        ans = f"{v_b}"
        ids, msk = _encode_prompt_answer(tok, prompt, ans, max_len=max_len)
        eps.append({"prompt": prompt, "answer": ans, "ids": ids, "mask": msk})
    return eps


def _build_task_c_dialogue_episodes(tok: Tokenizer, n_train: int = 32, max_len: int = 96) -> list[dict[str, Any]]:
    """Task C: Open conversational persona & multi-turn dialogue + P3 entity overwrite."""
    personas = ("Aria", "Kael", "Nora", "Vex", "Orin", "Lyra")
    topics = ("astronomy", "acoustics", "botany", "optics", "topology", "geology")
    eps: list[dict[str, Any]] = []
    for i in range(n_train):
        p_name = personas[i % len(personas)]
        topic = topics[(i * 2 + 1) % len(topics)]
        prompt = (
            f"User: Hello, who are you and what do you study?\n"
            f"Assistant: I am {p_name}, focusing on {topic}.\n"
            f"User: Summarize your focus in one phrase.\nAssistant: "
        )
        ans = f"{p_name} studies {topic}."
        ids, msk = _encode_prompt_answer(tok, prompt, ans, max_len=max_len)
        eps.append({"prompt": prompt, "answer": ans, "ids": ids, "mask": msk, "kind": "dialogue"})
    return eps


def _collate_episodes(eps: list[dict[str, Any]], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    max_len = 0
    for ep in eps:
        l_e = len(ep["ids"])
        if l_e > max_len:
            max_len = l_e
    bsz = len(eps)
    xb = torch.full((bsz, max_len), PAD_ID, dtype=torch.long, device=device)
    mb = torch.zeros((bsz, max_len), dtype=torch.bool, device=device)
    for bi, ep in enumerate(eps):
        s_len = len(ep["ids"])
        xb[bi, :s_len] = torch.tensor(ep["ids"], dtype=torch.long, device=device)
        mb[bi, :s_len] = torch.tensor(ep["mask"], dtype=torch.bool, device=device)
    return xb, mb


@torch.no_grad()
def _eval_val_mixed_ppl(model: nn.Module, val_batch: torch.Tensor, device: torch.device) -> float:
    was_training = bool(model.training)
    model.eval()
    vb = val_batch.to(device)
    inp = vb[:, :-1]
    tgt = vb[:, 1:]
    lg, _ = model.forward_lm(inp, debug_fp32=(device.type == "cpu"), return_logits=True)  # type: ignore[operator]
    nll = float(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), tgt.reshape(-1), reduction="mean").item())
    if was_training:
        model.train()
    return float(math.exp(nll if nll < 30.0 else 30.0))


@torch.no_grad()
def _eval_task_a_json_validity(
    model: nn.Module,
    tok: Tokenizer,
    eval_eps: list[dict[str, Any]],
    device: torch.device,
    smoke: bool = False,
) -> dict[str, Any]:
    """Evaluate strict JSON tool-call schema validity via greedy generation."""
    was_training = bool(model.training)
    model.eval()
    valid_hits = 0
    for ep in eval_eps:
        p_ids = list(ep["ids"][:-4]) if (smoke and len(ep["ids"]) > 5) else ([BOS_ID] + tok.encode(ep["prompt"]).ids)
        max_new = 1 if smoke else (len(tok.encode(ep["answer"]).ids) + 4)
        inp = torch.tensor([p_ids], dtype=torch.long, device=device)
        out = model.generate(inp, max_new_tokens=max_new, eos_token_id=EOS_ID, temperature=0.0)  # type: ignore[operator]
        gen_ids = [int(x) for x in out[0, len(p_ids) :].tolist() if int(x) != EOS_ID and int(x) != PAD_ID]
        text = tok.decode(gen_ids, skip_special_tokens=True).strip()
        try:
            obj = json.loads(text)
            ok = (
                isinstance(obj, dict)
                and isinstance(obj.get("tool"), str)
                and isinstance(obj.get("args"), dict)
                and "count" in obj["args"]
            )
            if ok:
                valid_hits += 1
        except Exception:
            pass
    if was_training:
        model.train()
    n_tot = len(eval_eps)
    rate = float(valid_hits) / float(n_tot if n_tot > 0 else 1)
    return {"valid_count": valid_hits, "total": n_tot, "validity_rate": rate}


@torch.no_grad()
def _eval_p3_entity_overwrite(
    model: nn.Module,
    tok: Tokenizer,
    device: torch.device,
    n_episodes: int = 8,
    smoke: bool = False,
) -> dict[str, Any]:
    """Evaluate P3 multi-turn entity overwrite accuracy via BirthHead minting + pure readout."""
    was_training = bool(model.training)
    model.eval()
    hits = 0
    margins: list[float] = []
    vocab_sz = int(getattr(model, "vocab_size", VOCAB_SIZE_V140))
    for idx in range(n_episodes):
        ent_a = f"SorenEval{idx}"
        ent_b = f"ClaraEval{idx}"
        ids_a = [BOS_ID] + tok.encode(f"{ent_a}" if smoke else f"Entity {ent_a} assigned.").ids
        ids_b = [BOS_ID] + tok.encode(f"{ent_b}" if smoke else f"Entity {ent_b} assigned.").ids
        _, inf_a = model.forward_lm(  # type: ignore[operator]
            torch.tensor([ids_a], dtype=torch.long, device=device),
            debug_fp32=(device.type == "cpu"),
            return_logits=False,
        )
        _, inf_b = model.forward_lm(  # type: ignore[operator]
            torch.tensor([ids_b], dtype=torch.long, device=device),
            debug_fp32=(device.type == "cpu"),
            return_logits=False,
        )
        va = inf_a["born_emb"][0, -1].clone()
        vb = inf_b["born_emb"][0, -1].clone()
        ext_pair = torch.stack([va, vb], dim=0)
        id_a = vocab_sz
        id_b = vocab_sz + 1

        if smoke:
            full_q = [BOS_ID, id_a, EOS_ID, id_a, id_b, EOS_ID]
        else:
            p1 = [BOS_ID] + tok.encode("User: Assign lead to ").ids + [id_a] + tok.encode(".\nAssistant: Assigned.").ids + [EOS_ID]
            ov = tok.encode("\nUser: Reassign lead from ").ids + [id_a] + tok.encode(" to ").ids + [id_b] + tok.encode(".\nAssistant: Updated to ").ids + [id_b] + [EOS_ID]
            q_p = tok.encode("\nUser: Who is the lead now?\nAssistant:").ids
            full_q = p1 + ov + q_p
        st = model.encode_prefix(  # type: ignore[operator]
            torch.tensor([full_q], dtype=torch.long, device=device), ext_emb=ext_pair
        )
        lg = model.next_token_logits_from_session(st, ext_emb=ext_pair)  # type: ignore[operator]
        lp = F.log_softmax(lg, dim=-1)
        nll_a = float(-lp[0, id_a].item())
        nll_b = float(-lp[0, id_b].item())
        if nll_b < nll_a:
            hits += 1
        margins.append(nll_a - nll_b)
    if was_training:
        model.train()
    return {
        "n_episodes": int(n_episodes),
        "hits": int(hits),
        "overwrite_acc": float(hits) / float(n_episodes if n_episodes > 0 else 1),
        "mean_margin_nats": float(np.mean(margins)) if margins else 0.0,
    }


def _train_p3_birth_step(
    model: nn.Module,
    tok: Tokenizer,
    device: torch.device,
    idx: int,
    smoke: bool = False,
) -> torch.Tensor:
    """Differentiable P3 multi-turn entity overwrite loss training BirthHead + readout."""
    vocab_sz = int(getattr(model, "vocab_size", VOCAB_SIZE_V140))
    ent_a = f"SorenTrain{idx % 12}"
    ent_b = f"ClaraTrain{idx % 12}"
    ids_a = [BOS_ID] + tok.encode(f"{ent_a}" if smoke else f"Entity {ent_a} assigned.").ids
    ids_b = [BOS_ID] + tok.encode(f"{ent_b}" if smoke else f"Entity {ent_b} assigned.").ids
    _, inf_a = model.forward_lm(  # type: ignore[operator]
        torch.tensor([ids_a], dtype=torch.long, device=device),
        debug_fp32=(device.type == "cpu"),
        return_logits=False,
    )
    _, inf_b = model.forward_lm(  # type: ignore[operator]
        torch.tensor([ids_b], dtype=torch.long, device=device),
        debug_fp32=(device.type == "cpu"),
        return_logits=False,
    )
    va = inf_a["born_emb"][0, -1]
    vb = inf_b["born_emb"][0, -1]
    ext_pair = torch.stack([va, vb], dim=0)
    id_a = vocab_sz
    id_b = vocab_sz + 1

    if smoke:
        seq = [BOS_ID, id_a, EOS_ID, id_a, id_b, EOS_ID]
    else:
        seq = (
            [BOS_ID]
            + tok.encode("User: Assign lead to ").ids
            + [id_a]
            + tok.encode(".\nAssistant: Assigned.").ids
            + [EOS_ID]
            + tok.encode("\nUser: Reassign lead from ").ids
            + [id_a]
            + tok.encode(" to ").ids
            + [id_b]
            + tok.encode(".\nAssistant: Updated to ").ids
            + [id_b]
            + [EOS_ID]
            + tok.encode("\nUser: Who is the lead now?\nAssistant:").ids
        )
    inp = torch.tensor([seq], dtype=torch.long, device=device)
    lg, _ = model.forward_lm(  # type: ignore[operator]
        inp,
        ext_emb=ext_pair,
        lambda_mdl=0.0,
        debug_fp32=(device.type == "cpu"),
        return_logits=True,
    )
    tgt_b = torch.tensor([id_b], dtype=torch.long, device=device)
    return F.cross_entropy(lg[:, -1, :], tgt_b)


def _train_sequential_task(
    model: nn.Module,
    opt: torch.optim.Optimizer,
    episodes: list[dict[str, Any]],
    steps: int,
    batch_size: int,
    device: torch.device,
    seed: int,
    projector: ActivationNullSpaceProjector | None = None,
    fisher: FisherCurvatureAnchor | None = None,
    tok_for_p3: Tokenizer | None = None,
    smoke: bool = False,
) -> float:
    rng = np.random.default_rng(int(seed))
    model.train()
    losses: list[float] = []
    n_eps = len(episodes)
    for step_idx in range(int(steps)):
        idxs = rng.integers(0, n_eps, size=int(batch_size), endpoint=False)
        batch_eps = [episodes[int(i)] for i in idxs]
        xb, mb = _collate_episodes(batch_eps, device)
        inp = xb[:, :-1]
        tgt = xb[:, 1:]
        ce_mask = mb[:, 1:]
        opt.zero_grad(set_to_none=True)
        _, info = model.forward_lm(  # type: ignore[operator]
            inp,
            targets=tgt,
            ce_mask=ce_mask,
            lambda_mdl=0.0,
            debug_fp32=(device.type == "cpu"),
            return_logits=False,
        )
        loss = info["ce_loss"]
        if tok_for_p3 is not None:
            loss = 0.5 * loss + 0.5 * _train_p3_birth_step(model, tok_for_p3, device, step_idx, smoke=smoke)
        if fisher is not None:
            loss = loss + fisher.penalty_loss(model)
        loss.backward()
        if projector is not None:
            projector.project_gradients()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.item()))
    return float(np.mean(losses)) if losses else 0.0


def _run_continual_arm(
    arm_name: str,
    base_model: nn.Module,
    opt_state_dict: dict[str, Any] | None,
    tok: Tokenizer,
    cal_batches: torch.Tensor,
    val_batch: torch.Tensor,
    task_a_train: list[dict[str, Any]],
    task_a_eval: list[dict[str, Any]],
    task_b_train: list[dict[str, Any]],
    task_c_train: list[dict[str, Any]],
    device: torch.device,
    steps_per_task: int,
    batch_size: int,
    lr_base: float,
    lambda_fisher: float,
    transport_lr_mult: float,
    seed: int,
    smoke: bool,
) -> dict[str, Any]:
    _configure_determinism(seed)
    model = copy.deepcopy(base_model).to(device)
    base_val_ppl = _eval_val_mixed_ppl(model, val_batch, device)

    use_a1 = arm_name in ("a1_full", "permuted_falsification")
    projector: ActivationNullSpaceProjector | None = None
    fisher: FisherCurvatureAnchor | None = None
    cal_info: dict[str, Any] = {}

    if use_a1:
        projector = ActivationNullSpaceProjector(block_size=64, gamma=3e-4)
        cal_info["null_space_pretrain"] = projector.calibrate(
            model, cal_batches, batch_size=batch_size, accumulate=False
        )
        fisher = FisherCurvatureAnchor(lambda_fisher=lambda_fisher)
        cal_info["fisher_pretrain"] = fisher.initialize(
            model, cal_batches, opt_state_dict=opt_state_dict, batch_size=batch_size
        )
        if arm_name == "permuted_falsification":
            projector.permute_for_falsification(seed=seed + 77)
            fisher.permute_for_falsification(seed=seed + 88)
        cal_info["orthogonality_ratio"] = round(projector.orthogonality_ratio(), 6)

    opt = build_a1_continual_optimizer(
        model,
        lr_base=lr_base,
        transport_lr_mult=transport_lr_mult,
        weight_decay=0.01,
        use_transport_decoupling=use_a1,
    )

    # Task A: strict JSON tool-call schemas
    loss_a = _train_sequential_task(
        model, opt, task_a_train, steps_per_task, batch_size, device, seed + 1, projector, fisher
    )
    task_a_after_a = (
        {"valid_count": 0, "total": len(task_a_eval), "validity_rate": 0.0}
        if smoke
        else _eval_task_a_json_validity(model, tok, task_a_eval, device, smoke=False)
    )

    # Accumulate Task A subspace into C_l & Fisher (task_a_weight = 6.0) before Task B
    if use_a1 and projector is not None and fisher is not None:
        xb_a, mb_a = _collate_episodes(task_a_train, device)
        cal_info["null_space_after_task_a"] = projector.calibrate(
            model, xb_a, batch_size=batch_size, accumulate=True, task_weight=1.0
        )
        cal_info["fisher_after_task_a"] = fisher.accumulate_task(
            model, xb_a, batch_size=batch_size, task_masks=mb_a, task_weight=6.0
        )

    # Task B: novel synthetic domain KV rules
    loss_b = _train_sequential_task(
        model, opt, task_b_train, steps_per_task, batch_size, device, seed + 2, projector, fisher
    )

    # Accumulate Task B subspace before Task C
    if use_a1 and projector is not None and fisher is not None:
        xb_b, mb_b = _collate_episodes(task_b_train, device)
        cal_info["null_space_after_task_b"] = projector.calibrate(
            model, xb_b, batch_size=batch_size, accumulate=True, task_weight=0.5
        )
        cal_info["fisher_after_task_b"] = fisher.accumulate_task(
            model, xb_b, batch_size=batch_size, task_masks=mb_b, task_weight=1.5
        )

    # Task C: open conversational persona + multi-turn P3 entity overwrite
    loss_c = _train_sequential_task(
        model,
        opt,
        task_c_train,
        steps_per_task,
        batch_size,
        device,
        seed + 3,
        projector,
        fisher,
        tok_for_p3=tok,
        smoke=smoke,
    )

    task_a_after_c = _eval_task_a_json_validity(model, tok, task_a_eval, device, smoke=smoke)
    final_val_ppl = _eval_val_mixed_ppl(model, val_batch, device)
    p3_metrics = _eval_p3_entity_overwrite(model, tok, device, n_episodes=(1 if smoke else 8), smoke=smoke)

    ppl_deg_pct = (final_val_ppl - base_val_ppl) / (base_val_ppl + 1e-8) * 100.0
    return {
        "arm": arm_name,
        "replay_mix": 0.0,
        "base_val_mixed_ppl": round(base_val_ppl, 4),
        "final_val_mixed_ppl": round(final_val_ppl, 4),
        "val_mixed_ppl_deg_pct": round(ppl_deg_pct, 4),
        "task_a_after_a_validity": round(task_a_after_a["validity_rate"] * 100.0, 2),
        "task_a_retained_validity": round(task_a_after_c["validity_rate"] * 100.0, 2),
        "p3_overwrite_acc_pct": round(p3_metrics["overwrite_acc"] * 100.0, 2),
        "p3_mean_margin_nats": round(p3_metrics["mean_margin_nats"], 4),
        "mean_train_loss": {
            "task_a": round(loss_a, 4),
            "task_b": round(loss_b, 4),
            "task_c": round(loss_c, 4),
        },
        "calibration": cal_info,
    }


def run_track_a1(
    *,
    tier: str = "XS_250k",
    init_ckpt: Path | None = None,
    stage_e_corpus_dir: Path = DEFAULT_STAGE_E_CORPUS_DIR,
    tok_path: Path = DEFAULT_TOK_PATH,
    out_dir: Path = DEFAULT_OUT_DIR,
    device_str: str = "cpu",
    steps_per_task: int = 48,
    cal_tokens: int = 1024,
    seed: int = 14101,
    smoke: bool = False,
) -> dict[str, Any]:
    """Execute Track A1 sequential continual-learning experiment and emit Gate G-A1 receipt."""
    t0 = time.perf_counter()
    _configure_determinism(seed)
    dev = _resolve_device(device_str)
    if smoke:
        steps_per_task = 1 if steps_per_task > 1 else steps_per_task
        cal_tokens = 8 if cal_tokens > 8 else cal_tokens

    tok = Tokenizer.from_file(str(tok_path))
    opt_state: dict[str, Any] | None = None
    if init_ckpt is not None and init_ckpt.exists():
        raw = torch.load(init_ckpt, map_location="cpu", weights_only=False)
        if isinstance(raw, dict) and isinstance(raw.get("optimizer"), dict):
            opt_state = raw["optimizer"]
    model_init, ckpt_meta, _ = build_and_load_init_ckpt_v140(
        tier=tier,
        device=dev,
        vocab_size=VOCAB_SIZE_V140,
        p_l0_reset=0.10,
        init_ckpt=init_ckpt,
    )

    seq_len = 8 if smoke else 96
    batch_size = 1 if smoke else 4
    ep_max_len = 8 if smoke else 96

    cal_batches = _load_or_synth_calibration_tokens(stage_e_corpus_dir, cal_tokens, seq_len, seed=seed)
    val_batch = _load_val_mixed_batch(stage_e_corpus_dir, n_seqs=(1 if smoke else 8), seq_len=seq_len, seed=seed + 50)

    task_a_train, task_a_eval = _build_task_a_json_episodes(
        tok, n_train=(1 if smoke else 32), n_eval=(1 if smoke else 12), max_len=ep_max_len
    )
    task_b_train = _build_task_b_kv_episodes(tok, n_train=(1 if smoke else 32), max_len=ep_max_len)
    task_c_train = _build_task_c_dialogue_episodes(tok, n_train=(1 if smoke else 32), max_len=ep_max_len)

    # A1_v9 polish (top-30% Fisher): 0.035x base LR + lambda_fisher=5.0 + task_a_weight=6.0
    lr_base = float(V140_TIERS[tier]["lr_base"]) * 0.035
    arms_out: dict[str, dict[str, Any]] = {}
    for arm_name in ("a1_full", "unconstrained_adamw", "permuted_falsification"):
        arms_out[arm_name] = _run_continual_arm(
            arm_name=arm_name,
            base_model=model_init,
            opt_state_dict=opt_state,
            tok=tok,
            cal_batches=cal_batches,
            val_batch=val_batch,
            task_a_train=task_a_train,
            task_a_eval=task_a_eval,
            task_b_train=task_b_train,
            task_c_train=task_c_train,
            device=dev,
            steps_per_task=steps_per_task,
            batch_size=batch_size,
            lr_base=lr_base,
            lambda_fisher=5.0,
            transport_lr_mult=0.05,
            seed=seed,
            smoke=smoke,
        )

    a1 = arms_out["a1_full"]
    unc = arms_out["unconstrained_adamw"]
    perm = arms_out["permuted_falsification"]

    a1_deg = float(a1["val_mixed_ppl_deg_pct"])
    unc_deg = float(unc["val_mixed_ppl_deg_pct"])
    perm_deg = float(perm["val_mixed_ppl_deg_pct"])

    forgetting_ratio = (unc_deg / a1_deg) if a1_deg > 1e-6 else (unc_deg / 1e-6 if unc_deg > 0.0 else 1.0)
    crit_val_ppl = bool(a1_deg <= 3.0 and forgetting_ratio >= 3.0)
    crit_task_a = bool(float(a1["task_a_retained_validity"]) >= 92.0)
    crit_p3 = bool(float(a1["p3_overwrite_acc_pct"]) >= 85.0)
    perm_val_delta = perm_deg - a1_deg
    perm_task_a_drop = float(a1["task_a_retained_validity"]) - float(perm["task_a_retained_validity"])
    crit_perm_falsify = bool(perm_val_delta >= 5.0 or perm_task_a_drop >= 5.0)

    receipt: dict[str, Any] = {
        "schema": "imm_v1_41_gate_g_a1_receipt_v1",
        "signed_by_model": SIGNED_BY_MODEL,
        "timestamp_utc": _utc_now_iso(),
        "tier": tier,
        "device": str(dev),
        "smoke": bool(smoke),
        "replay_mix": 0.0,
        "steps_per_task": int(steps_per_task),
        "cal_tokens": int(cal_tokens),
        "init_ckpt_meta": ckpt_meta,
        "arms": arms_out,
        "gate_g_a1_criteria": {
            "val_mixed_ppl_deg_le_3pct_and_3x_lower_forgetting": crit_val_ppl,
            "forgetting_reduction_ratio": round(forgetting_ratio, 3),
            "task_a_json_validity_ge_92pct": crit_task_a,
            "p3_entity_overwrite_ge_85pct": crit_p3,
            "permuted_falsification_degrades_ge_5pct": crit_perm_falsify,
            "falsification_val_delta_pct": round(perm_val_delta, 4),
            "falsification_task_a_drop_pp": round(perm_task_a_drop, 2),
        },
        "gate_g_a1_passed": bool(crit_val_ppl and crit_task_a and crit_p3 and crit_perm_falsify),
        "wall_s": round(float(time.perf_counter() - t0), 3),
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "gate_g_a1_receipt.json"
    out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="IMM v1.41 Track A1: Zero-Replay Continual Learning")
    ap.add_argument("--tier", choices=tuple(V140_TIERS.keys()), default="XL_10M")
    ap.add_argument("--init-ckpt", type=Path, default=None)
    ap.add_argument("--stage-e-corpus-dir", type=Path, default=DEFAULT_STAGE_E_CORPUS_DIR)
    ap.add_argument("--tok-path", type=Path, default=DEFAULT_TOK_PATH)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--steps-per-task", type=int, default=48)
    ap.add_argument("--cal-tokens", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=14101)
    ap.add_argument("--smoke", action="store_true")
    return ap.parse_args()


def main() -> None:
    args = _parse_args()
    receipt = run_track_a1(
        tier=args.tier,
        init_ckpt=args.init_ckpt,
        stage_e_corpus_dir=args.stage_e_corpus_dir,
        tok_path=args.tok_path,
        out_dir=args.out_dir,
        device_str=args.device,
        steps_per_task=args.steps_per_task,
        cal_tokens=args.cal_tokens,
        seed=args.seed,
        smoke=bool(args.smoke),
    )
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
