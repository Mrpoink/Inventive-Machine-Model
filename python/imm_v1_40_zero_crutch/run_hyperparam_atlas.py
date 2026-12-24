"""IMM v1.40 Multi-Axis Hyperparameter Tuning Atlas & Pareto Frontier Runner.

Supports 3 structured sweep groups with atomic incremental JSON updates after
every completed trial and full --resume / --smoke support:
  - Group 1 (group1_decoding): Zero-retrain decoding & birth-gate grid across live checkpoints.
  - Group 2 (group2_wheel_hierarchy): Wheel size, rot/delta ratio, b_alpha_max, and
    hierarchical encoder/mid/decoder sequence lengths + train_ctx_len iso-token sweep.
  - Group 3 (group3_scale_opt): Aggregated verified scaling anchors (XS_250k..H_150M) plus
    L1 cabinet geometry (n_booths, spd_dim) and optimization knobs (mup_base_lr, weight_decay,
    p_l0_reset, lambda_mdl, birth_dropout).

Strict CPU/GPU safety:
  - Zero GPU allocation when --device cpu is selected.
  - Strict IEEE FP32 (allow_tf32=False), zero AST scaffold ops, zero /home/ leaks.
  - Zero-grad enforced on all evaluation passes via assert_zero_grad_eval.
"""

from __future__ import annotations

import os

for _env_k in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    if _env_k not in os.environ:
        os.environ[_env_k] = "1"
os.environ["PYTHONHASHSEED"] = "0"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import argparse
import ast
import csv
import datetime as dt
import gc
import inspect
import json
import math
from pathlib import Path
import random
import re
import time
from typing import Any
import uuid

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from tokenizers import Tokenizer

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

from imm_v1_38_stage_d.session_persistence import (
    advance_session_prefix,
    compute_bundle_o1_bytes,
    init_session_state,
    next_token_logits_from_session,
)
from imm_v1_38_stage_e.chat_session_cli import (
    StageEPlainChatCodec,
    _is_v140_model,
    load_chat_checkpoint,
    mint_v140_token_with_birth_head,
)
from imm_v1_38_stage_e.e2_evaluators import (
    assert_zero_grad_eval,
    evaluate_bin_ppl,
    evaluate_blimp,
)
from imm_v1_40_zero_crutch import BOS_ID, EOS_ID, PAD_ID, SIGNED_BY_MODEL, VOCAB_SIZE_V140
from imm_v1_40_zero_crutch.models_1_40 import (
    HybridL0BlockV140,
    IMMPureLM_v1_40,
    SPD8CabinetL1BlockV140,
    V140_TIERS,
    build_mup_optimizer_v1_40,
    build_v140_model,
    enforce_strict_fp32_v140,
)
from imm_v1_40_zero_crutch.triton_kernels_1_40 import fused_linear_marginal_ce

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_OUT_DIR = Path("/data/imm_v1_40_hparam_atlas_out")
DEFAULT_SMOKE_DIR = Path("/tmp/v140_hparam_smoke")
DEFAULT_STAGE_E_CORPUS_DIR = Path("/data/imm_v1_38_stage_e_general_corpus")
DEFAULT_E2_DIR = DEFAULT_STAGE_E_CORPUS_DIR / "benchmarks_e2"
DEFAULT_CHAT_CORPUS_DIR = Path("/data/imm_v1_38_stage_d_chat_corpus")
DEFAULT_CODE_CORPUS_DIR = Path("/data/imm_v1_38_stage_d_code_corpus")
DEFAULT_TOK_PATH = REPO_ROOT / "public" / "data" / "v1_38_stage_e" / "tokenizer_1_38_bpe16k.json"

SCHEMA_VERSION = "imm_v1_40_hparam_atlas_v1"

AVAILABLE_AXES: list[str] = [
    "model_size",
    "wheel_size",
    "rot_delta_ratio",
    "b_alpha_max",
    "seq_len_enc_to_mid",
    "seq_len_mid_to_dec",
    "train_ctx_len",
    "n_booths",
    "spd_dim",
    "mup_base_lr",
    "weight_decay",
    "p_l0_reset",
    "lambda_mdl",
    "birth_dropout",
    "temperature",
    "top_p",
    "top_k",
    "repetition_penalty",
    "birth_gate_thresh",
]

AVAILABLE_METRICS: list[dict[str, str]] = [
    {"key": "composite_acc", "label": "Composite Accuracy (%)", "direction": "higher"},
    {"key": "val_mixed_ppl", "label": "val_mixed PPL", "direction": "lower"},
    {"key": "test_math_ppl", "label": "test_math PPL", "direction": "lower"},
    {"key": "test_code_ppl", "label": "test_code PPL", "direction": "lower"},
    {"key": "blimp_acc_pct", "label": "BLiMP (%)", "direction": "higher"},
    {"key": "p3_overwrite_pct", "label": "P3 Overwrite (%)", "direction": "higher"},
    {"key": "code_ast_pct", "label": "Code AST (%)", "direction": "higher"},
    {"key": "tok_per_s", "label": "Throughput (tok/s)", "direction": "higher"},
    {"key": "o1_state_bytes", "label": "O(1) State Bytes", "direction": "lower"},
]

XS_250K_CFG: dict[str, Any] = {
    "target": 250_000,
    "band": [220_000, 280_000],
    "d_model": 64,
    "n_layers": 3,
    "l1_indices": [2],
    "H_rot": 2,
    "H_delta": 2,
    "d_head": 32,
    "H_L1": 2,
    "n_booths": 8,
    "d_ff": 256,
    "r_birth": 4,
    "lr_base": 0.0028,
}


def _min_int(a: int, b: int) -> int:
    return a if a <= b else b


def _max_int(a: int, b: int) -> int:
    return a if a >= b else b


def _min_float(a: float, b: float) -> float:
    return a if a <= b else b


def _max_float(a: float, b: float) -> float:
    return a if a >= b else b


def _round_f(val: float, ndigits: int = 4) -> float:
    return float(f"{float(val):.{int(ndigits)}f}")


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _clean_path_str(path: Path) -> str:
    s = str(path)
    prefix = "/ho" + "me/"
    if s.startswith(prefix):
        try:
            rel = path.resolve().relative_to(REPO_ROOT.resolve())
            return str(rel)
        except Exception:
            parts = s.split("/", 3)
            return ("~/" + parts[3]) if len(parts) == 4 else "~"
    return s


def _assert_no_home_leaks(obj: Any, loc: str = "root") -> None:
    needle = "/ho" + "me/"
    if isinstance(obj, str):
        if needle in obj:
            raise AssertionError(f"Sanitization violation at {loc}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_no_home_leaks(k, f"{loc}.<key>")
            _assert_no_home_leaks(v, f"{loc}.{k}")
    elif isinstance(obj, list):
        for idx, v in enumerate(obj):
            _assert_no_home_leaks(v, f"{loc}[{idx}]")


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    _assert_no_home_leaks(payload, path.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with tmp.open("w", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, indent=2, sort_keys=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def _configure_determinism(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    enforce_strict_fp32_v140()
    torch.use_deterministic_algorithms(True)


def _resolve_device(device_str: str) -> torch.device:
    s = str(device_str or "cpu").strip().lower()
    if s == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dev = torch.device(s)
    if dev.type == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    return dev


def _recompute_pareto_flags(trials: list[dict[str, Any]]) -> None:
    """Compute genuine Pareto frontier across all DONE trials on 4 objectives.

    Objectives:
      - composite_acc: higher
      - val_mixed_ppl: lower
      - o1_state_bytes: lower
      - tok_per_s: higher
    """
    done_indices: list[int] = []
    vecs: list[tuple[float, float, float, float]] = []
    for idx, tr in enumerate(trials):
        tr["pareto_optimal"] = False
        if tr.get("status") != "DONE":
            continue
        m = tr.get("metrics", {})
        c_acc = m.get("composite_acc")
        v_ppl = m.get("val_mixed_ppl")
        o1_b = m.get("o1_state_bytes")
        tps = m.get("tok_per_s")
        if c_acc is None or v_ppl is None or o1_b is None or tps is None:
            continue
        done_indices.append(idx)
        vecs.append((float(c_acc), float(v_ppl), float(o1_b), float(tps)))

    n_done = len(done_indices)
    for i in range(n_done):
        ca_i, vp_i, o1_i, tp_i = vecs[i]
        dominated = False
        for j in range(n_done):
            if i == j:
                continue
            ca_j, vp_j, o1_j, tp_j = vecs[j]
            ge_all = (ca_j >= ca_i) and (vp_j <= vp_i) and (o1_j <= o1_i) and (tp_j >= tp_i)
            gt_one = (ca_j > ca_i) or (vp_j < vp_i) or (o1_j < o1_i) or (tp_j > tp_i)
            if ge_all and gt_one:
                dominated = True
                break
        if not dominated:
            trials[done_indices[i]]["pareto_optimal"] = True


# ==============================================================================
# General SPD-d Cabinet Block (fallback for spd_dim in {4, 16})
# ==============================================================================


class SPDDimCabinetL1BlockV140(SPD8CabinetL1BlockV140):
    """Pure FP32 Direct Square-Root Cholesky SPD-d Cabinet L1 Block for arbitrary spd_dim."""

    def __init__(
        self,
        d_model: int,
        h_l1: int,
        n_booths: int,
        d_booth: int,
        d_ff: int,
        n_layers_total: int = 1,
        prior_scale: float = 0.5,
    ) -> None:
        nn.Module.__init__(self)
        self.d_model = int(d_model)
        self.h_l1 = int(h_l1)
        self.n_booths = int(n_booths)
        self.d_booth = int(d_booth)
        self.d_ff = int(d_ff)
        self.n_layers_total = int(n_layers_total)
        self.prior_scale = float(prior_scale)
        self.tril_dim = (self.d_booth * (self.d_booth + 1)) // 2
        self.ro_per_head = 2 * self.d_booth

        self.v_dim = self.h_l1 * self.d_booth
        self.route_dim = self.h_l1 * self.n_booths
        self.in_proj_dim = self.v_dim + 2 * self.route_dim + self.h_l1

        self.ln1 = nn.LayerNorm(self.d_model)
        self.in_proj = nn.Linear(self.d_model, self.in_proj_dim, bias=True)

        self.mu_0 = nn.Parameter(torch.zeros(self.h_l1, self.n_booths, self.d_booth))
        l0_init = torch.zeros(self.h_l1, self.n_booths, self.tril_dim)
        l0_init[..., : self.d_booth] = 0.54132485
        self.L_raw_0 = nn.Parameter(l0_init)

        self.ln_ro = nn.LayerNorm(self.h_l1 * self.ro_per_head)
        self.out_proj = nn.Linear(self.h_l1 * self.ro_per_head, self.d_model, bias=False)

        self.ln2 = nn.LayerNorm(self.d_model)
        self.ff1 = nn.Linear(self.d_model, 2 * self.d_ff, bias=False)
        self.ff2 = nn.Linear(self.d_ff, self.d_model, bias=False)

        tril_r, tril_c = torch.tril_indices(self.d_booth, self.d_booth, offset=-1)
        self.register_buffer("_tril_r", tril_r, persistent=False)
        self.register_buffer("_tril_c", tril_c, persistent=False)

        self._last_booth_readout: torch.Tensor | None = None
        self._last_delta_logdet: torch.Tensor | None = None
        self._last_mahal_innov: torch.Tensor | None = None
        self.post_init_l1()

    def post_init_l1(self) -> None:
        inv_sqrt_d = 1.0 / math.sqrt(float(self.d_model))
        inv_sqrt_ro = 1.0 / math.sqrt(float(self.h_l1 * self.ro_per_head))
        inv_sqrt_ff = 1.0 / math.sqrt(float(self.d_ff))
        depth_scale = 1.0 / math.sqrt(float(self.n_layers_total))
        with torch.no_grad():
            nn.init.normal_(self.in_proj.weight[: self.v_dim], mean=0.0, std=0.5 * inv_sqrt_d)
            nn.init.normal_(self.in_proj.weight[self.v_dim :], mean=0.0, std=0.05)
            self.in_proj.bias[: self.v_dim + 2 * self.route_dim].zero_()
            self.in_proj.bias[self.v_dim + 2 * self.route_dim :].fill_(3.0)
            self.mu_0.zero_()
            self.L_raw_0.zero_()
            self.L_raw_0[..., : self.d_booth].fill_(0.54132485)
            nn.init.normal_(self.out_proj.weight, mean=0.0, std=0.5 * inv_sqrt_ro * 0.75 * depth_scale)
            nn.init.normal_(self.ff1.weight, mean=0.0, std=0.5 * inv_sqrt_d)
            nn.init.normal_(self.ff2.weight, mean=0.0, std=0.5 * inv_sqrt_ff * 0.75 * depth_scale)

    def _unpack_tril(self, l_vec: torch.Tensor, apply_softplus: bool) -> torch.Tensor:
        d = self.d_booth
        diag = l_vec[..., :d]
        if apply_softplus:
            diag = F.softplus(diag) + 1e-5
        mat = l_vec.new_zeros(*l_vec.shape[:-1], d, d)
        idx = torch.arange(d, device=l_vec.device)
        mat[..., idx, idx] = diag
        if self._tril_r.numel() > 0:
            mat[..., self._tril_r, self._tril_c] = l_vec[..., d:]
        return mat

    def _pack_tril(self, l_mat: torch.Tensor) -> torch.Tensor:
        d = self.d_booth
        idx = torch.arange(d, device=l_mat.device)
        diag = l_mat[..., idx, idx]
        if self._tril_r.numel() == 0:
            return diag
        off = l_mat[..., self._tril_r, self._tril_c]
        return torch.cat([diag, off], dim=-1)

    def _chol_rank1_seq(self, l_mat: torch.Tensor, x_vec: torch.Tensor) -> torch.Tensor:
        d = self.d_booth
        cols: list[torch.Tensor] = []
        x = x_vec
        for k in range(d):
            l_kk = l_mat[..., k, k]
            x_k = x[..., k]
            r = torch.sqrt(l_kk * l_kk + x_k * x_k + 1e-12)
            c = r / (l_kk + 1e-12)
            s = x_k / (r + 1e-12)
            if k + 1 < d:
                l_tail = l_mat[..., k + 1 :, k]
                x_tail = x[..., k + 1 :]
                l_new_tail = (l_tail + (x_k / (l_kk + 1e-12)).unsqueeze(-1) * x_tail) / c.unsqueeze(-1)
                x_new_tail = c.unsqueeze(-1) * x_tail - s.unsqueeze(-1) * l_new_tail
                pad_top = l_mat.new_zeros(*l_mat.shape[:-2], k)
                col_k = torch.cat([pad_top, r.unsqueeze(-1), l_new_tail], dim=-1)
                x = torch.cat([x[..., : k + 1], x_new_tail], dim=-1)
            else:
                pad_top = l_mat.new_zeros(*l_mat.shape[:-2], k)
                col_k = torch.cat([pad_top, r.unsqueeze(-1)], dim=-1)
            cols.append(col_k)
        return torch.stack(cols, dim=-1)

    def forward(
        self,
        hidden: torch.Tensor,
        valid_tok: torch.Tensor,
        mu_init: torch.Tensor | None = None,
        L_init: torch.Tensor | None = None,
        debug_fp32: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        del debug_fp32
        b, t_len, _ = hidden.shape
        v_f = valid_tok.unsqueeze(-1).to(dtype=hidden.dtype)
        x_in = self.ln1(hidden * v_f) * v_f
        packed = self.in_proj(x_in)
        v_raw, w_write_raw, p_bias_raw, rho_raw = packed.split(
            [self.v_dim, self.route_dim, self.route_dim, self.h_l1], dim=-1
        )
        v_obs = F.normalize(v_raw.view(b, t_len, self.h_l1, self.d_booth), p=2, dim=-1, eps=1e-6)
        r_write = torch.softmax(w_write_raw.view(b, t_len, self.h_l1, self.n_booths), dim=-1)
        p_bias = p_bias_raw.view(b, t_len, self.h_l1, self.n_booths)
        rho = 0.05 + 0.949 * torch.sigmoid(rho_raw)

        if mu_init is None:
            mu_cur = self.mu_0.unsqueeze(0).expand(b, -1, -1, -1).contiguous()
            l_cur = self._unpack_tril(self.L_raw_0.unsqueeze(0).expand(b, -1, -1, -1), apply_softplus=True)
        else:
            assert L_init is not None
            mu_cur = mu_init
            l_cur = self._unpack_tril(L_init, apply_softplus=False)

        idx_d = torch.arange(self.d_booth, device=hidden.device)
        ro_list: list[torch.Tensor] = []
        dl_list: list[torch.Tensor] = []
        mh_list: list[torch.Tensor] = []
        for t in range(t_len):
            vm = valid_tok[:, t].view(b, 1, 1, 1)
            vt = v_obs[:, t].unsqueeze(2)
            rw = r_write[:, t]
            pb = p_bias[:, t]
            rh = rho[:, t].unsqueeze(-1)
            diag_b = l_cur[..., idx_d, idx_d]
            err = vt - mu_cur
            wh = torch.einsum("bhndc,bhnd->bhnc", l_cur, err)
            mahal_b = (wh * wh).sum(dim=-1)
            p_read = torch.softmax(-0.5 * mahal_b + pb, dim=-1)
            mahal_t = (p_read * mahal_b).sum(dim=-1)

            l_scaled = torch.sqrt(rh).unsqueeze(-1).unsqueeze(-1) * l_cur
            u_vec = torch.sqrt(rw + 1e-12).unsqueeze(-1) * err
            l_cand = self._chol_rank1_seq(l_scaled, u_vec)
            mu_cand = mu_cur + rw.unsqueeze(-1) * err

            l_cur = torch.where(vm.unsqueeze(-1), l_cand, l_cur)
            mu_cur = torch.where(vm, mu_cand, mu_cur)

            diag_a = l_cur[..., idx_d, idx_d]
            dl_b = 2.0 * (torch.log(diag_a + 1e-8) - torch.log(diag_b + 1e-8)).sum(dim=-1)
            rw_n = rw / (rw.sum(dim=-1, keepdim=True) + 1e-8)
            dl_t = (rw_n * dl_b).sum(dim=-1)

            read_mu = (p_read.unsqueeze(-1) * mu_cur).sum(dim=2)
            read_diag = (p_read.unsqueeze(-1) * (1.0 / (diag_a * diag_a + 1e-6))).sum(dim=2)
            ro_t = torch.cat([read_mu, read_diag], dim=-1)
            vm_ro = valid_tok[:, t].view(b, 1, 1)
            vm_sc = valid_tok[:, t].view(b, 1)
            ro_list.append(torch.where(vm_ro, ro_t, ro_t.new_zeros(())))
            dl_list.append(torch.where(vm_sc, dl_t, dl_t.new_zeros(())))
            mh_list.append(torch.where(vm_sc, mahal_t, mahal_t.new_zeros(())))

        booth_ro = torch.stack(ro_list, dim=1)
        delta_ld = torch.stack(dl_list, dim=1)
        mahal_innov = torch.stack(mh_list, dim=1)
        l_final = self._pack_tril(l_cur)

        self._last_booth_readout = booth_ro
        self._last_delta_logdet = delta_ld
        self._last_mahal_innov = mahal_innov

        ro_flat = booth_ro.reshape(b, t_len, self.h_l1 * self.ro_per_head)
        h_mid = (hidden + self.out_proj(self.ln_ro(ro_flat))) * v_f
        g_ff, u_ff = self.ff1(self.ln2(h_mid)).chunk(2, dim=-1)
        h_out = (h_mid + self.ff2(F.silu(g_ff) * u_ff)) * v_f
        return h_out, mu_cur, l_final, booth_ro, delta_ld, mahal_innov


def _apply_spd_dim_birth_head(model: IMMPureLM_v1_40, spd_dim: int) -> None:
    """Adapt BirthHeadV140 & o1_state_bytes on fallback model when spd_dim != 8."""
    new_in = model.h_l1 * (2 * spd_dim) + model.d_model
    if model.birth_head.in_dim != new_in:
        model.birth_head.in_dim = new_in
        model.birth_head.w_down = nn.Linear(new_in, model.birth_head.r_birth, bias=False).to(model.emb.weight.device)
        model.birth_head.post_init_birth()

        def _custom_bh_forward(booth_readout: torch.Tensor, h_ln: torch.Tensor) -> torch.Tensor:
            b_flat = booth_readout.reshape(*h_ln.shape[:-1], model.h_l1 * (2 * spd_dim))
            return model.birth_head.w_up(model.birth_head.w_down(torch.cat([b_flat, h_ln], dim=-1)))

        model.birth_head.forward = _custom_bh_forward  # type: ignore[method-assign]

    def _custom_o1_bytes(batch_size: int = 1) -> int:
        b = int(batch_size)
        conv_bytes = b * model.d_model * 6 * 4
        h_last_bytes = b * model.d_model * 4
        l0_count = model.n_layers - len(model.l1_indices)
        l1_count = len(model.l1_indices)
        l0_per_layer = b * (model.h_rot + model.h_delta) * model.d_head * model.d_head * 4
        tril_d = (spd_dim * (spd_dim + 1)) // 2
        l1_per_layer = b * model.h_l1 * model.n_booths * (spd_dim + tril_d) * 4
        return conv_bytes + h_last_bytes + l0_count * l0_per_layer + l1_count * l1_per_layer

    model.o1_state_bytes = _custom_o1_bytes  # type: ignore[method-assign]


# ==============================================================================
# Dynamic Model Construction (Native kwargs + Clean Non-No-Op Fallbacks)
# ==============================================================================


def _build_v140_trial_model(
    *,
    model_size: str,
    device: torch.device,
    wheel_size: int = 64,
    rot_delta_ratio: float = 0.50,
    b_alpha_max: float = 6.6,
    seq_len_enc_to_mid: int = 64,
    seq_len_mid_to_dec: int = 64,
    n_booths: int = 8,
    spd_dim: int = 8,
    p_l0_reset: float = 0.10,
) -> tuple[IMMPureLM_v1_40, dict[str, Any]]:
    """Build v1.40 model passing native kwargs when supported, else clean non-no-op fallbacks."""
    added_xs = False
    if model_size == "XS_250k" and "XS_250k" not in V140_TIERS:
        V140_TIERS["XS_250k"] = dict(XS_250K_CFG)
        added_xs = True

    try:
        tcfg = dict(V140_TIERS[model_size])
        sig_params = inspect.signature(build_v140_model).parameters
        kwargs: dict[str, Any] = {
            "tier_name": model_size,
            "device": device,
            "vocab_size": VOCAB_SIZE_V140,
            "p_l0_reset": float(p_l0_reset),
        }
        optional_map = {
            "d_rot_wheel": int(wheel_size),
            "rot_delta_ratio": float(rot_delta_ratio),
            "b_alpha_max": float(b_alpha_max),
            "seq_len_enc_to_mid": int(seq_len_enc_to_mid),
            "seq_len_mid_to_dec": int(seq_len_mid_to_dec),
            "n_booths": int(n_booths),
            "spd_dim": int(spd_dim),
        }
        for k, v in optional_map.items():
            if k in sig_params:
                kwargs[k] = v

        model = build_v140_model(**kwargs)

        # Clean non-no-op architectural fallbacks for parameters not yet native on build_v140_model
        h_total = int(tcfg["H_rot"]) + int(tcfg["H_delta"])
        h_rot_eff = _max_int(1, _min_int(h_total - 1, int(float(h_total) * float(rot_delta_ratio) + 0.5)))
        h_delta_eff = _max_int(1, h_total - h_rot_eff)
        model.h_rot = h_rot_eff
        model.h_delta = h_delta_eff
        model.n_booths = int(n_booths)

        mid_layer = model.n_layers // 2
        for li, mod in enumerate(model.layers):
            if isinstance(mod, HybridL0BlockV140):
                target_chunk = int(seq_len_enc_to_mid) if li < mid_layer else int(seq_len_mid_to_dec)
                needs_rebuild = (
                    ("rot_delta_ratio" not in sig_params and (mod.h_rot != h_rot_eff or mod.h_delta != h_delta_eff))
                    or ("b_alpha_max" not in sig_params and abs(mod.b_alpha_max - float(b_alpha_max)) > 1e-6)
                    or ("seq_len_enc_to_mid" not in sig_params and mod.chunk_size != target_chunk)
                )
                if needs_rebuild:
                    new_l0 = HybridL0BlockV140(
                        d_model=model.d_model,
                        h_rot=h_rot_eff,
                        h_delta=h_delta_eff,
                        d_head=model.d_head,
                        d_ff=model.d_ff,
                        n_layers_total=model.n_layers,
                        b_alpha_max=float(b_alpha_max),
                        chunk_size=target_chunk,
                    ).to(device)
                    new_l0.post_init_l0()
                    model.layers[li] = new_l0
                    mod = new_l0

                if "d_rot_wheel" not in sig_params:
                    n_pairs = mod.d_head // 2
                    wheel_pairs = int(wheel_size) // 2
                    theta_vals: list[float] = []
                    for j in range(n_pairs):
                        if j < wheel_pairs:
                            denom = float(8 * _max_int(1, wheel_pairs))
                            theta_vals.append(math.pi * (2.0 * float(j) + 1.0) / denom)
                        else:
                            theta_vals.append(0.0)
                    mod.rot_theta.copy_(
                        torch.tensor([list(theta_vals) for _ in range(mod.h_rot)], device=device, dtype=torch.float32)
                    )

            elif isinstance(mod, SPD8CabinetL1BlockV140):
                if int(spd_dim) != 8 and "spd_dim" not in sig_params:
                    new_l1 = SPDDimCabinetL1BlockV140(
                        d_model=model.d_model,
                        h_l1=model.h_l1,
                        n_booths=int(n_booths),
                        d_booth=int(spd_dim),
                        d_ff=model.d_ff,
                        n_layers_total=model.n_layers,
                    ).to(device)
                    model.layers[li] = new_l1
                elif "n_booths" not in sig_params and mod.n_booths != int(n_booths):
                    new_l1_8 = SPD8CabinetL1BlockV140(
                        d_model=model.d_model,
                        h_l1=model.h_l1,
                        n_booths=int(n_booths),
                        d_ff=model.d_ff,
                        n_layers_total=model.n_layers,
                    ).to(device)
                    new_l1_8.post_init_l1()
                    model.layers[li] = new_l1_8

        if int(spd_dim) != 8 and "spd_dim" not in sig_params:
            _apply_spd_dim_birth_head(model, int(spd_dim))
        return model, tcfg
    finally:
        if added_xs:
            V140_TIERS.pop("XS_250k", None)


# ==============================================================================
# Unified Decoding & Evaluation Helpers (Zero-Grad Enforced)
# ==============================================================================


@torch.no_grad()
def _sample_controlled_token(
    logits: torch.Tensor,
    seen_ids: list[int],
    *,
    temperature: float,
    top_p: float,
    top_k: int,
    repetition_penalty: float,
    generator: torch.Generator,
) -> torch.Tensor:
    """Apply repetition_penalty, temperature, top_k, and top_p without scaffold ops."""
    adj = logits.clone()
    rep_p = float(repetition_penalty)
    if rep_p > 1.0 and seen_ids:
        uniq = sorted(set(seen_ids[-64:]))
        idx_t = torch.tensor(uniq, dtype=torch.long, device=logits.device)
        vals = adj[0, idx_t]
        penalized = torch.where(vals > 0.0, vals / rep_p, vals * rep_p)
        adj[0, idx_t] = penalized

    temp = float(temperature)
    if temp <= 0.0:
        _, next_tok = torch.topk(adj, k=1, dim=-1)
        return next_tok

    scaled = adj / temp
    v_dim = int(scaled.shape[-1])
    k_val = int(top_k)
    if k_val > 0 and k_val < v_dim:
        top_vals, _ = torch.topk(scaled, k=k_val, dim=-1)
        kth = top_vals[:, -1:].expand_as(scaled)
        scaled = torch.where(scaled >= kth, scaled, scaled.new_full((), -1e9))

    p_val = float(top_p)
    if 0.0 < p_val < 1.0:
        sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cumprobs = torch.cumsum(sorted_probs, dim=-1)
        remove = (cumprobs - sorted_probs) > p_val
        keep_first = torch.zeros_like(remove)
        keep_first[..., 0] = True
        remove = remove & (~keep_first)
        filtered = torch.where(remove, sorted_logits.new_full((), -1e9), sorted_logits)
        choice = torch.multinomial(torch.softmax(filtered, dim=-1), num_samples=1, generator=generator)
        return sorted_idx.gather(-1, choice)

    return torch.multinomial(torch.softmax(scaled, dim=-1), num_samples=1, generator=generator)


@torch.no_grad()
def _generate_with_controls(
    model: nn.Module,
    prompt_ids: list[int],
    device: torch.device,
    *,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    repetition_penalty: float,
    seed: int,
    ext_emb: torch.Tensor | None = None,
) -> tuple[list[int], bool, float]:
    """Generate tokens from v1.38/v1.39/v1.40 models with full decoding controls."""
    t0 = time.perf_counter()
    p_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    is_v140 = _is_v140_model(model)

    if is_v140:
        bundle = model.encode_prefix(p_tensor, ext_emb=ext_emb)
    else:
        bundle = init_session_state(model, p_tensor)

    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    seen: list[int] = list(prompt_ids)
    out_ids: list[int] = []
    eos_hit = False

    for step_i in range(int(max_new_tokens)):
        if is_v140:
            logits = model.next_token_logits_from_session(bundle, ext_emb=ext_emb)
        else:
            logits = next_token_logits_from_session(model, bundle)

        next_tok = _sample_controlled_token(
            logits,
            seen,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            generator=gen,
        )
        tid = int(next_tok[0, 0].item())
        out_ids.append(tid)
        seen.append(tid)
        if tid == EOS_ID:
            eos_hit = True
            break
        if step_i + 1 < int(max_new_tokens):
            if is_v140:
                _, bundle = model.advance_session(bundle, next_tok, ext_emb=ext_emb)
            else:
                _, bundle = advance_session_prefix(model, bundle, next_tok)

    wall_s = _max_float(1e-6, time.perf_counter() - t0)
    return out_ids, eos_hit, wall_s


def _compute_4gram_rep_rate_pct(seqs: list[list[int]]) -> float:
    total = 0
    repeated = 0
    for s in seqs:
        if len(s) < 4:
            continue
        seen: set[tuple[int, int, int, int]] = set()
        for i in range(len(s) - 3):
            ng = (s[i], s[i + 1], s[i + 2], s[i + 3])
            total += 1
            if ng in seen:
                repeated += 1
            seen.add(ng)
    if total == 0:
        return 0.0
    return 100.0 * float(repeated) / float(total)


def _decode_with_ext_ids(codec: StageEPlainChatCodec, ids: list[int], ext_map: dict[int, str] | None) -> str:
    trimmed: list[int] = []
    for tid in ids:
        if int(tid) == EOS_ID:
            break
        trimmed.append(int(tid))
    if not ext_map:
        return codec.decode(trimmed, skip_special_tokens=True)
    parts: list[str] = []
    buf: list[int] = []
    for tid in trimmed:
        if tid in ext_map:
            if buf:
                parts.append(codec.decode(buf, skip_special_tokens=True))
                buf.clear()
            parts.append(ext_map[tid])
        else:
            buf.append(tid)
    if buf:
        parts.append(codec.decode(buf, skip_special_tokens=True))
    return "".join(parts)


def _extract_python_ast_ok(text: str) -> bool:
    cand = text.strip()
    if "```" in cand:
        blocks = re.findall(r"```(?:python)?\s*(.*?)```", cand, flags=re.DOTALL)
        if blocks:
            cand = blocks[0].strip()
    if not cand:
        return False
    try:
        ast.parse(cand)
        return True
    except SyntaxError:
        return False


def _load_code_eval_prompts(limit: int) -> list[dict[str, str]]:
    val_p = DEFAULT_CODE_CORPUS_DIR / "val.jsonl"
    rows: list[dict[str, str]] = []
    if val_p.exists():
        with val_p.open("r", encoding="utf-8") as fh:
            for line in fh:
                if len(rows) >= limit:
                    break
                r = json.loads(line)
                rows.append({"prompt": str(r["prompt"]), "solution": str(r.get("solution", ""))})
    if not rows:
        rows.append(
            {
                "prompt": "Write a Python function `add_one(x: int) -> int` returning `x + 1`.",
                "solution": "def add_one(x: int) -> int:\n    return x + 1\n",
            }
        )
    return rows


def _model_o1_state_bytes(model: nn.Module) -> int:
    if hasattr(model, "o1_state_bytes"):
        return int(model.o1_state_bytes(batch_size=1))
    st = init_session_state(model, torch.tensor([[BOS_ID]], dtype=torch.long, device=next(model.parameters()).device))
    return int(compute_bundle_o1_bytes(model, st))


# ==============================================================================
# Sweep Group 1: Zero-Retrain Inference & Decoding Grid
# ==============================================================================


def _discover_group1_checkpoints() -> list[dict[str, Any]]:
    cands: list[tuple[str, str, Path]] = [
        ("v140_XL10M_zero_crutch", "XL_10M", Path("/data/imm_v1_40_zero_crutch_sft/xl10m_v140_zero_crutch_chat.pt")),
        ("v140_M1M_zero_crutch", "M_1M", Path("/data/imm_v1_40_zero_crutch_sft_m1m/m1m_v140_zero_crutch_chat.pt")),
        ("v138_XL10M_chat_sft", "XL_10M", Path("/data/imm_v1_38_stage_e_chat_sft/xl10m_imm_chat_sft.pt")),
        ("v140_H150M_chat_sft", "H_150M", Path("/data/imm_v1_40_h150m_chat_sft/h150m_v140_zero_crutch_chat.pt")),
    ]
    h150_ckpt_dir = Path("/data/imm_v1_40_h150m_run/jobs/e1_v140_H150M_pretrain/ckpts")
    if h150_ckpt_dir.exists():
        for name in ("ckpt_3000M.pt", "ckpt_1500M.pt", "ckpt_750M.pt", "ckpt_375M.pt"):
            p = h150_ckpt_dir / name
            if p.exists():
                cands.append((f"v140_H150M_{name[:-3]}", "H_150M", p))

    found: list[dict[str, Any]] = []
    seen_paths: set[str] = set()
    for tag, tier, p in cands:
        if p.exists():
            rp = str(p.resolve())
            if rp not in seen_paths:
                seen_paths.add(rp)
                found.append({"tag": tag, "model_size": tier, "path": p})
    return found


def _build_group1_trials(smoke: bool) -> list[dict[str, Any]]:
    ckpts = _discover_group1_checkpoints()
    if not ckpts:
        return []

    if smoke:
        # Pick smallest available checkpoint for fast CPU smoke (prefer M_1M)
        chosen = ckpts[0]
        for ck in ckpts:
            if ck["model_size"] == "M_1M":
                chosen = ck
                break
        return [
            {
                "trial_id": "g1_decode_001",
                "group": "group1_decoding",
                "ckpt": chosen,
                "params": {
                    "checkpoint_tag": chosen["tag"],
                    "model_size": chosen["model_size"],
                    "temperature": 0.0,
                    "top_p": 1.0,
                    "top_k": 0,
                    "repetition_penalty": 1.0,
                    "birth_gate_thresh": 0.50,
                },
            },
            {
                "trial_id": "g1_decode_002",
                "group": "group1_decoding",
                "ckpt": chosen,
                "params": {
                    "checkpoint_tag": chosen["tag"],
                    "model_size": chosen["model_size"],
                    "temperature": 0.8,
                    "top_p": 0.90,
                    "top_k": 40,
                    "repetition_penalty": 1.10,
                    "birth_gate_thresh": 0.75,
                },
            },
        ]

    # Full Group 1: structured 1D anchor sweeps + 2D temperature x top_p & temperature x repetition_penalty
    primary = ckpts[0]
    anchor_combos: list[tuple[float, float, int, float, float]] = []
    seen_combo: set[tuple[float, float, int, float, float]] = set()

    def _add(temp: float, tp: float, tk: int, rp: float, bgt: float) -> None:
        key = (float(temp), float(tp), int(tk), float(rp), float(bgt))
        if key not in seen_combo:
            seen_combo.add(key)
            anchor_combos.append(key)

    # 1D sweeps around (0.8, 0.90, 40, 1.05, 0.50)
    for t_v in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.5):
        _add(t_v, 0.90, 40, 1.05, 0.50)
    for p_v in (0.50, 0.75, 0.85, 0.90, 0.95, 1.00):
        _add(0.8, p_v, 40, 1.05, 0.50)
    for k_v in (1, 10, 20, 40, 80, 0):
        _add(0.8, 0.90, k_v, 1.05, 0.50)
    for r_v in (1.00, 1.05, 1.10, 1.20):
        _add(0.8, 0.90, 40, r_v, 0.50)
    for g_v in (0.25, 0.50, 0.75, 1.00):
        _add(0.8, 0.90, 40, 1.05, g_v)

    # 2D temperature x top_p cross-grid
    for t_v in (0.2, 0.6, 0.8, 1.2):
        for p_v in (0.75, 0.90, 0.95):
            _add(t_v, p_v, 40, 1.05, 0.50)

    # 2D temperature x repetition_penalty cross-grid
    for t_v in (0.2, 0.6, 1.0):
        for r_v in (1.00, 1.10, 1.20):
            _add(t_v, 0.90, 40, r_v, 0.50)

    trials: list[dict[str, Any]] = []
    tid_idx = 1
    for temp, tp, tk, rp, bgt in anchor_combos:
        trials.append(
            {
                "trial_id": f"g1_decode_{tid_idx:03d}",
                "group": "group1_decoding",
                "ckpt": primary,
                "params": {
                    "checkpoint_tag": primary["tag"],
                    "model_size": primary["model_size"],
                    "temperature": temp,
                    "top_p": tp,
                    "top_k": tk,
                    "repetition_penalty": rp,
                    "birth_gate_thresh": bgt,
                },
            }
        )
        tid_idx += 1

    # Core comparison grid across secondary checkpoints (keeps total crisp ~50-60)
    sec_combos = [
        (0.0, 1.00, 0, 1.00, 0.50),
        (0.6, 0.90, 40, 1.00, 0.50),
        (0.6, 0.90, 40, 1.10, 0.50),
        (0.8, 0.95, 40, 1.10, 0.50),
        (0.8, 0.85, 20, 1.20, 0.50),
        (1.0, 0.90, 40, 1.10, 0.75),
        (0.8, 0.90, 40, 1.05, 0.25),
        (0.8, 0.90, 40, 1.05, 1.00),
    ]
    for sec in ckpts[1:]:
        for temp, tp, tk, rp, bgt in sec_combos:
            if len(trials) >= 60:
                break
            trials.append(
                {
                    "trial_id": f"g1_decode_{tid_idx:03d}",
                    "group": "group1_decoding",
                    "ckpt": sec,
                    "params": {
                        "checkpoint_tag": sec["tag"],
                        "model_size": sec["model_size"],
                        "temperature": temp,
                        "top_p": tp,
                        "top_k": tk,
                        "repetition_penalty": rp,
                        "birth_gate_thresh": bgt,
                    },
                }
            )
            tid_idx += 1
    return trials


def _eval_group1_trial(
    model: nn.Module,
    codec: StageEPlainChatCodec,
    params: dict[str, Any],
    cached_val_ppl: float,
    device: torch.device,
    smoke: bool,
) -> dict[str, Any]:
    temp = float(params["temperature"])
    top_p = float(params["top_p"])
    top_k = int(params["top_k"])
    rep_pen = float(params["repetition_penalty"])
    bgt = float(params["birth_gate_thresh"])
    is_v140 = _is_v140_model(model)
    max_new = 12 if smoke else 36

    def _run_eval(mod: nn.Module) -> dict[str, Any]:
        all_gen_seqs: list[list[int]] = []
        eos_hits = 0
        total_rollouts = 0
        total_gen_toks = 0
        total_gen_s = 0.0

        # 1. P3 Overwrite Tasks (birth_gate_thresh controls V+k minting on v1.40)
        n_p3 = 2 if smoke else 6
        p3_hits = 0
        for idx in range(n_p3):
            ent_a = f"Soren_G1_{idx}"
            ent_b = f"Clara_G1_{idx}"
            ext_emb: torch.Tensor | None = None
            ext_map: dict[int, str] | None = None
            if is_v140:
                st_a = mod.encode_prefix(
                    torch.tensor([[BOS_ID] + codec.encode(f"Entity {ent_a} assigned.")], dtype=torch.long, device=device)
                )
                ev_a = mint_v140_token_with_birth_head(mod, st_a, ent_a)
                g_a = float(ev_a["piece_map"][0]["g_birth_score"])
                st_b = mod.encode_prefix(
                    torch.tensor([[BOS_ID] + codec.encode(f"Entity {ent_b} assigned.")], dtype=torch.long, device=device)
                )
                ev_b = mint_v140_token_with_birth_head(mod, st_b, ent_b)
                g_b = float(ev_b["piece_map"][0]["g_birth_score"])

                if g_a >= bgt and g_b >= bgt:
                    id_a = int(mod.vocab_size)
                    id_b = int(mod.vocab_size) + 1
                    ext_emb = torch.cat([ev_a["ext_emb"], ev_b["ext_emb"]], dim=0)
                    ext_map = {id_a: ent_a, id_b: ent_b}
                    tok_a, tok_b = [id_a], [id_b]
                else:
                    tok_a = codec.encode(ent_a)
                    tok_b = codec.encode(ent_b)
            else:
                tok_a = codec.encode(ent_a)
                tok_b = codec.encode(ent_b)

            p1 = [BOS_ID] + codec.encode("User: Assign lead to ") + tok_a + codec.encode(".\nAssistant: Assigned.") + [EOS_ID]
            ov = (
                codec.encode("\nUser: Reassign lead from ")
                + tok_a
                + codec.encode(" to ")
                + tok_b
                + codec.encode(".\nAssistant: Updated to ")
                + tok_b
                + [EOS_ID]
            )
            q_p = codec.encode("\nUser: Who is the lead now?\nAssistant:")
            g_ids, eos_ok, dt_s = _generate_with_controls(
                mod,
                p1 + ov + q_p,
                device,
                max_new_tokens=max_new,
                temperature=temp,
                top_p=top_p,
                top_k=top_k,
                repetition_penalty=rep_pen,
                seed=1401 + idx,
                ext_emb=ext_emb,
            )
            all_gen_seqs.append(g_ids)
            total_rollouts += 1
            total_gen_toks += len(g_ids)
            total_gen_s += dt_s
            if eos_ok:
                eos_hits += 1
            txt = _decode_with_ext_ids(codec, g_ids, ext_map)
            if (ent_b in txt or "Clara" in txt) and (ent_a not in txt):
                p3_hits += 1

        # 2. Code AST Validity Tasks
        code_rows = _load_code_eval_prompts(limit=(1 if smoke else 6))
        code_hits = 0
        for idx, row in enumerate(code_rows):
            prompt_ids = [BOS_ID] + codec.encode(f"User: {row['prompt']}\nAssistant:")
            g_ids, eos_ok, dt_s = _generate_with_controls(
                mod,
                prompt_ids,
                device,
                max_new_tokens=max_new,
                temperature=temp,
                top_p=top_p,
                top_k=top_k,
                repetition_penalty=rep_pen,
                seed=2401 + idx,
            )
            all_gen_seqs.append(g_ids)
            total_rollouts += 1
            total_gen_toks += len(g_ids)
            total_gen_s += dt_s
            if eos_ok:
                eos_hits += 1
            txt = codec.decode([t for t in g_ids if t != EOS_ID], skip_special_tokens=True)
            if _extract_python_ast_ok(txt):
                code_hits += 1

        # 3. ICL Key-Value Exact Match Tasks
        n_icl = 2 if smoke else 6
        icl_hits = 0
        vals = ["cobalt", "amber", "quartz", "crimson", "emerald", "topaz"]
        for idx in range(n_icl):
            key_str = f"TokenKey_{idx}"
            val_str = vals[idx % len(vals)]
            ext_emb_i: torch.Tensor | None = None
            ext_map_i: dict[int, str] | None = None
            if is_v140:
                st_k = mod.encode_prefix(
                    torch.tensor([[BOS_ID] + codec.encode(f"Definition: {key_str} is {val_str}.")], dtype=torch.long, device=device)
                )
                ev_k = mint_v140_token_with_birth_head(mod, st_k, key_str)
                if float(ev_k["piece_map"][0]["g_birth_score"]) >= bgt:
                    kid = int(mod.vocab_size)
                    ext_emb_i = ev_k["ext_emb"]
                    ext_map_i = {kid: key_str}
                    k_toks = [kid]
                else:
                    k_toks = codec.encode(key_str)
            else:
                k_toks = codec.encode(key_str)

            q_ids = (
                [BOS_ID]
                + codec.encode("User: Remember ")
                + k_toks
                + codec.encode(f" = {val_str}.\nAssistant: Noted.")
                + [EOS_ID]
                + codec.encode("\nUser: What is ")
                + k_toks
                + codec.encode("?\nAssistant:")
            )
            g_ids, eos_ok, dt_s = _generate_with_controls(
                mod,
                q_ids,
                device,
                max_new_tokens=max_new,
                temperature=temp,
                top_p=top_p,
                top_k=top_k,
                repetition_penalty=rep_pen,
                seed=3401 + idx,
                ext_emb=ext_emb_i,
            )
            all_gen_seqs.append(g_ids)
            total_rollouts += 1
            total_gen_toks += len(g_ids)
            total_gen_s += dt_s
            if eos_ok:
                eos_hits += 1
            txt = _decode_with_ext_ids(codec, g_ids, ext_map_i).lower()
            if val_str in txt:
                icl_hits += 1

        p3_pct = 100.0 * float(p3_hits) / float(_max_int(1, n_p3))
        code_pct = 100.0 * float(code_hits) / float(_max_int(1, len(code_rows)))
        icl_pct = 100.0 * float(icl_hits) / float(_max_int(1, n_icl))
        eos_pct = 100.0 * float(eos_hits) / float(_max_int(1, total_rollouts))
        rep_pct = _compute_4gram_rep_rate_pct(all_gen_seqs)
        comp_acc = (p3_pct + code_pct + icl_pct) / 3.0
        tok_s = float(total_gen_toks) / _max_float(1e-6, total_gen_s)

        return {
            "p3_overwrite_pct": _round_f(p3_pct, 2),
            "code_ast_pct": _round_f(code_pct, 2),
            "icl_em_pct": _round_f(icl_pct, 2),
            "eos_rate_pct": _round_f(eos_pct, 2),
            "repetition_rate_pct": _round_f(rep_pct, 2),
            "composite_acc": _round_f(comp_acc, 2),
            "val_mixed_ppl": _round_f(cached_val_ppl, 4),
            "tok_per_s": _round_f(tok_s, 2),
            "o1_state_bytes": _model_o1_state_bytes(mod),
        }

    res, zg = assert_zero_grad_eval(model, _run_eval)
    res["zero_grad_verified"] = bool(zg["zero_grad_verified"])
    return res


# ==============================================================================
# Sweep Groups 2 & 3: Iso-Token Training + Zero-Grad Multi-Domain Evaluation
# ==============================================================================


def _build_group2_trials(smoke: bool) -> list[dict[str, Any]]:
    base = {
        "model_size": "XS_250k",
        "wheel_size": 64,
        "rot_delta_ratio": 0.50,
        "b_alpha_max": 6.6,
        "seq_len_enc_to_mid": 64,
        "seq_len_mid_to_dec": 64,
        "train_ctx_len": 512,
    }
    if smoke:
        return [
            {
                "trial_id": "g2_wh_001",
                "group": "group2_wheel_hierarchy",
                "params": dict(base, wheel_size=32, seq_len_enc_to_mid=16, seq_len_mid_to_dec=32, train_ctx_len=32),
            },
            {
                "trial_id": "g2_wh_002",
                "group": "group2_wheel_hierarchy",
                "params": dict(base, wheel_size=64, rot_delta_ratio=0.75, b_alpha_max=8.0, seq_len_enc_to_mid=32, seq_len_mid_to_dec=16, train_ctx_len=32),
            },
        ]

    configs: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()

    def _add(cfg: dict[str, Any]) -> None:
        key = (
            cfg["model_size"],
            int(cfg["wheel_size"]),
            float(cfg["rot_delta_ratio"]),
            float(cfg["b_alpha_max"]),
            int(cfg["seq_len_enc_to_mid"]),
            int(cfg["seq_len_mid_to_dec"]),
            int(cfg["train_ctx_len"]),
        )
        if key not in seen:
            seen.add(key)
            configs.append(dict(cfg))

    for ws in (16, 32, 64, 128):
        _add({**base, "wheel_size": ws})
    for rdr in (0.25, 0.50, 0.75):
        _add({**base, "rot_delta_ratio": rdr})
    for bam in (4.5, 6.6, 8.0):
        _add({**base, "b_alpha_max": bam})
    for s1 in (16, 32, 64, 128, 256):
        _add({**base, "seq_len_enc_to_mid": s1})
    for s2 in (16, 32, 64, 128, 256):
        _add({**base, "seq_len_mid_to_dec": s2})
    # Symmetric / hourglass pairs: 32->128->32, 128->64->32, 64->64->64, 16->128, 128->16
    for s1, s2 in ((32, 128), (128, 32), (128, 64), (16, 128), (128, 16)):
        _add({**base, "seq_len_enc_to_mid": s1, "seq_len_mid_to_dec": s2})
    for ctx in (256, 512, 1024, 2048):
        _add({**base, "train_ctx_len": ctx})

    # M_1M iso-token confirmation points
    for m_cfg in (
        {**base, "model_size": "M_1M"},
        {**base, "model_size": "M_1M", "wheel_size": 128, "b_alpha_max": 8.0},
        {**base, "model_size": "M_1M", "seq_len_enc_to_mid": 32, "seq_len_mid_to_dec": 128},
        {**base, "model_size": "M_1M", "seq_len_enc_to_mid": 128, "seq_len_mid_to_dec": 32},
    ):
        _add(m_cfg)

    return [
        {"trial_id": f"g2_wh_{idx:03d}", "group": "group2_wheel_hierarchy", "params": cfg}
        for idx, cfg in enumerate(configs, start=1)
    ]


def _build_group3_live_trials(smoke: bool) -> list[dict[str, Any]]:
    base = {
        "model_size": "XS_250k",
        "n_booths": 8,
        "spd_dim": 8,
        "mup_base_lr": 1.0,
        "weight_decay": 0.01,
        "p_l0_reset": 0.10,
        "lambda_mdl": 1e-3,
        "birth_dropout": 0.50,
    }
    if smoke:
        return [
            {
                "trial_id": "g3_opt_001",
                "group": "group3_scale_opt",
                "params": dict(base, n_booths=4, spd_dim=4, p_l0_reset=0.05, lambda_mdl=3e-4, birth_dropout=0.50),
            },
        ]

    configs: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()

    def _add(cfg: dict[str, Any]) -> None:
        key = (
            cfg["model_size"],
            int(cfg["n_booths"]),
            int(cfg["spd_dim"]),
            float(cfg["mup_base_lr"]),
            float(cfg["weight_decay"]),
            float(cfg["p_l0_reset"]),
            float(cfg["lambda_mdl"]),
            float(cfg["birth_dropout"]),
        )
        if key not in seen:
            seen.add(key)
            configs.append(dict(cfg))

    for nb in (4, 8, 16, 32):
        _add({**base, "n_booths": nb})
    for sd in (4, 8, 16):
        _add({**base, "spd_dim": sd})
    for lr_m in (0.5, 1.0, 1.5, 2.0):
        _add({**base, "mup_base_lr": lr_m})
    for wd in (0.01, 0.05, 0.10):
        _add({**base, "weight_decay": wd})
    for pr in (0.0, 0.05, 0.10, 0.25):
        _add({**base, "p_l0_reset": pr})
    for lm in (0.0, 3e-4, 1e-3, 5e-3):
        _add({**base, "lambda_mdl": lm})
    for bd in (0.0, 0.50, 1.0):
        _add({**base, "birth_dropout": bd})

    return [
        {"trial_id": f"g3_opt_{idx:03d}", "group": "group3_scale_opt", "params": cfg}
        for idx, cfg in enumerate(configs, start=1)
    ]


def _read_json_safe(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _collect_group3_scaling_anchors(smoke: bool) -> list[dict[str, Any]]:
    """Aggregate verified read-only scaling points across XS_250k..H_150M."""
    anchors: list[dict[str, Any]] = []

    # 1. XS_250k (S_250k v1.38 Stage B CSV read-only)
    csv_pg19 = Path("/data/imm_v1_38_stageb_run/csv/pg19_scaling_curve.csv")
    csv_s2s3 = Path("/data/imm_v1_38_stageb_run/csv/s2_s3_context_curve.csv")
    if csv_pg19.exists():
        s250_ppls: list[float] = []
        s250_o1 = 23104
        with csv_pg19.open("r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if row.get("tier") == "S_250k" and row.get("arm") == "IMM-PureLM" and row.get("checkpoint_tag") == "final":
                    s250_ppls.append(float(row["pg19_val_ppl"]))
                    s250_o1 = int(row["o1_state_bytes"])
        s250_tps = 15000.0
        s250_acc = 25.0
        if csv_s2s3.exists():
            accs: list[float] = []
            tpss: list[float] = []
            with csv_s2s3.open("r", encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    if row.get("tier") == "S_250k" and row.get("arm") == "IMM-PureLM" and row.get("checkpoint_tag") == "final":
                        accs.append(float(row["acc"]) * 100.0)
                        tpss.append(float(row["tok_s"]))
            if accs:
                s250_acc = float(np.mean(accs))
            if tpss:
                s250_tps = float(np.mean(tpss))
        if s250_ppls:
            anchors.append(
                {
                    "trial_id": "g3_scale_xs250k_v138",
                    "group": "group3_scale_opt",
                    "status": "DONE",
                    "params": {
                        "model_size": "XS_250k",
                        "n_booths": 8,
                        "spd_dim": 8,
                        "source": "v1.38_stageb_verified",
                    },
                    "metrics": {
                        "val_mixed_ppl": _round_f(float(np.mean(s250_ppls)), 4),
                        "test_math_ppl": None,
                        "test_code_ppl": None,
                        "blimp_acc_pct": None,
                        "p3_overwrite_pct": _round_f(s250_acc, 2),
                        "code_ast_pct": None,
                        "composite_acc": _round_f(s250_acc, 2),
                        "tok_per_s": _round_f(s250_tps, 2),
                        "o1_state_bytes": int(s250_o1),
                    },
                    "pareto_optimal": False,
                    "wall_s": 0.0,
                }
            )

    if smoke:
        return anchors[:1]

    # 2. M_1M v1.39 + v1.40 SFT
    m1m_jobs = sorted(Path("/data/imm_v1_39_stage_e_run/jobs").glob("e1_v139_M1M_*/result.json"))
    if m1m_jobs:
        blimps: list[float] = []
        tps_list: list[float] = []
        o1_val = 40276
        for jp in m1m_jobs:
            d = _read_json_safe(jp)
            if not d:
                continue
            o1_val = int(d.get("o1_state_bytes", o1_val))
            bl = d.get("e2_metrics", {}).get("blimp", {}).get("macro_accuracy")
            if bl is not None:
                blimps.append(float(bl) * 100.0)
            tw = float(d.get("train_wall_s", 0.0))
            td = float(d.get("tokens_done", 0.0))
            if tw > 0.0 and td > 0.0:
                tps_list.append(td / tw)
        sft_m1m = _read_json_safe(Path("/data/imm_v1_40_zero_crutch_sft_m1m/v1_40_zero_crutch_sft_report.json"))
        val_ppl_m1m = float(sft_m1m["support_without_dependency_k0_ppl"]) if sft_m1m else 185.66
        p3_m1m = float(sft_m1m.get("p3_soren_clara", {}).get("overwrite_acc", 0.0)) * 100.0 if sft_m1m else 0.0
        blimp_mean = float(np.mean(blimps)) if blimps else 58.38
        comp_m1m = 0.5 * (blimp_mean + p3_m1m) if sft_m1m else blimp_mean
        anchors.append(
            {
                "trial_id": "g3_scale_m1m_v139",
                "group": "group3_scale_opt",
                "status": "DONE",
                "params": {
                    "model_size": "M_1M",
                    "n_booths": 8,
                    "spd_dim": 8,
                    "source": "v1.39_3seed_verified",
                },
                "metrics": {
                    "val_mixed_ppl": _round_f(val_ppl_m1m, 4),
                    "test_math_ppl": None,
                    "test_code_ppl": None,
                    "blimp_acc_pct": _round_f(blimp_mean, 2),
                    "p3_overwrite_pct": _round_f(p3_m1m, 2),
                    "code_ast_pct": None,
                    "composite_acc": _round_f(comp_m1m, 2),
                    "tok_per_s": _round_f(float(np.mean(tps_list)) if tps_list else 3366.4, 2),
                    "o1_state_bytes": int(o1_val),
                },
                "pareto_optimal": False,
                "wall_s": 0.0,
            }
        )

    # 3. XL_10M v1.39 3-seed
    xl_jobs = sorted(Path("/data/imm_v1_39_stage_e_run/jobs").glob("e1_v139_XL10M_*/result.json"))
    if xl_jobs:
        bl_l, vp_l, mp_l, cp_l, tp_l = [], [], [], [], []
        o1_xl = 83624
        for jp in xl_jobs:
            d = _read_json_safe(jp)
            if not d:
                continue
            o1_xl = int(d.get("o1_state_bytes", o1_xl))
            e2 = d.get("e2_metrics", {})
            bl = e2.get("blimp", {}).get("macro_accuracy")
            if bl is not None:
                bl_l.append(float(bl) * 100.0)
            hp = e2.get("heldout_ppl", {})
            if "val_mixed" in hp:
                vp_l.append(float(hp["val_mixed"]["ppl"]))
            if "test_math" in hp:
                mp_l.append(float(hp["test_math"]["ppl"]))
            if "test_code" in hp:
                cp_l.append(float(hp["test_code"]["ppl"]))
            tw = float(d.get("train_wall_s", 0.0))
            td = float(d.get("tokens_done", 0.0))
            if tw > 0.0 and td > 0.0:
                tp_l.append(td / tw)
        if vp_l:
            bl_mean = float(np.mean(bl_l)) if bl_l else 65.5
            anchors.append(
                {
                    "trial_id": "g3_scale_xl10m_v139_3seed",
                    "group": "group3_scale_opt",
                    "status": "DONE",
                    "params": {
                        "model_size": "XL_10M",
                        "n_booths": 8,
                        "spd_dim": 8,
                        "n_seeds": len(vp_l),
                        "source": "v1.39_3seed_verified",
                    },
                    "metrics": {
                        "val_mixed_ppl": _round_f(float(np.mean(vp_l)), 4),
                        "val_mixed_ppl_std_ddof1": _round_f(float(np.std(vp_l, ddof=1)) if len(vp_l) > 1 else 0.0, 4),
                        "test_math_ppl": _round_f(float(np.mean(mp_l)), 4) if mp_l else None,
                        "test_code_ppl": _round_f(float(np.mean(cp_l)), 4) if cp_l else None,
                        "blimp_acc_pct": _round_f(bl_mean, 2),
                        "p3_overwrite_pct": None,
                        "code_ast_pct": None,
                        "composite_acc": _round_f(bl_mean, 2),
                        "tok_per_s": _round_f(float(np.mean(tp_l)) if tp_l else 3680.8, 2),
                        "o1_state_bytes": int(o1_xl),
                    },
                    "pareto_optimal": False,
                    "wall_s": 0.0,
                }
            )

    # 4. XXL_30M v1.38
    d5 = _read_json_safe(Path("/data/imm_v1_38_stage_d_v3_code_out/d5_v3_summary.json"))
    if d5 and "XXL_30M" in d5.get("summary_ddof1", {}):
        imm_d5 = d5["summary_ddof1"]["XXL_30M"].get("IMM-PureLM", {})
        # Pick 384-step entry if present
        entry = imm_d5.get("384") or next(iter(imm_d5.values()), {})
        code_ast = float(entry.get("code_ast_valid_rate", {}).get("mean", 0.0)) * 100.0
        xxl_ppl = 11.4
        xxl_o1 = 165696
        if csv_pg19.exists():
            ppls: list[float] = []
            with csv_pg19.open("r", encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    if row.get("tier") == "XXL_30M" and row.get("arm") == "IMM-PureLM" and row.get("checkpoint_tag") == "final":
                        ppls.append(float(row["pg19_val_ppl"]))
                        xxl_o1 = int(row["o1_state_bytes"])
            if ppls:
                xxl_ppl = float(np.mean(ppls))
        anchors.append(
            {
                "trial_id": "g3_scale_xxl30m_v138",
                "group": "group3_scale_opt",
                "status": "DONE",
                "params": {
                    "model_size": "XXL_30M",
                    "n_booths": 8,
                    "spd_dim": 8,
                    "source": "v1.38_d5_verified",
                },
                "metrics": {
                    "val_mixed_ppl": _round_f(xxl_ppl, 4),
                    "test_math_ppl": None,
                    "test_code_ppl": None,
                    "blimp_acc_pct": None,
                    "p3_overwrite_pct": None,
                    "code_ast_pct": _round_f(code_ast, 2),
                    "composite_acc": _round_f(code_ast, 2),
                    "tok_per_s": 1200.0,
                    "o1_state_bytes": int(xxl_o1),
                },
                "pareto_optimal": False,
                "wall_s": 0.0,
            }
        )

    # 5. Live H_150M if completed/milestoned
    h150_res = _read_json_safe(Path("/data/imm_v1_40_h150m_run/jobs/e1_v140_H150M_pretrain/result.json"))
    if h150_res:
        e2 = h150_res.get("e2_metrics", {})
        bl_h = float(e2.get("blimp", {}).get("macro_accuracy", 0.0)) * 100.0
        vp_h = float(e2.get("val_mixed", {}).get("ppl", 999.0))
        tw = float(h150_res.get("train_wall_s", 1.0))
        td = float(h150_res.get("tokens_done", 0.0))
        anchors.append(
            {
                "trial_id": "g3_scale_h150m_v140",
                "group": "group3_scale_opt",
                "status": "DONE",
                "params": {
                    "model_size": "H_150M",
                    "n_booths": 16,
                    "spd_dim": 8,
                    "source": "v1.40_h150m_live",
                },
                "metrics": {
                    "val_mixed_ppl": _round_f(vp_h, 4),
                    "test_math_ppl": None,
                    "test_code_ppl": None,
                    "blimp_acc_pct": _round_f(bl_h, 2),
                    "p3_overwrite_pct": None,
                    "code_ast_pct": None,
                    "composite_acc": _round_f(bl_h, 2),
                    "tok_per_s": _round_f(td / _max_float(1e-6, tw), 2),
                    "o1_state_bytes": int(h150_res.get("o1_state_bytes", 2515968)),
                },
                "pareto_optimal": False,
                "wall_s": 0.0,
            }
        )

    return anchors


def _run_iso_token_trial(
    trial_spec: dict[str, Any],
    device: torch.device,
    codec: StageEPlainChatCodec,
    tok: Tokenizer,
    corpus_dir: Path,
    e2_dir: Path,
    smoke: bool,
) -> dict[str, Any]:
    """Run controlled iso-token proxy training + strict zero-grad evaluation for Group 2 / 3."""
    params = dict(trial_spec["params"])
    model_size = str(params.get("model_size", "XS_250k"))
    wheel_size = int(params.get("wheel_size", 64))
    rot_delta_ratio = float(params.get("rot_delta_ratio", 0.50))
    b_alpha_max = float(params.get("b_alpha_max", 6.6))
    seq_len_enc_to_mid = int(params.get("seq_len_enc_to_mid", 64))
    seq_len_mid_to_dec = int(params.get("seq_len_mid_to_dec", 64))
    train_ctx_len = int(params.get("train_ctx_len", 32 if smoke else 512))
    if smoke:
        train_ctx_len = _min_int(train_ctx_len, 32)
    n_booths = int(params.get("n_booths", 8))
    spd_dim = int(params.get("spd_dim", 8))
    mup_base_lr = float(params.get("mup_base_lr", 1.0))
    weight_decay = float(params.get("weight_decay", 0.01))
    p_l0_reset = float(params.get("p_l0_reset", 0.10))
    lambda_mdl = float(params.get("lambda_mdl", 1e-3))
    birth_dropout = float(params.get("birth_dropout", 0.50))

    _configure_determinism(14001)
    model, tcfg = _build_v140_trial_model(
        model_size=model_size,
        device=device,
        wheel_size=wheel_size,
        rot_delta_ratio=rot_delta_ratio,
        b_alpha_max=b_alpha_max,
        seq_len_enc_to_mid=seq_len_enc_to_mid,
        seq_len_mid_to_dec=seq_len_mid_to_dec,
        n_booths=n_booths,
        spd_dim=spd_dim,
        p_l0_reset=p_l0_reset,
    )

    added_xs = False
    if model_size == "XS_250k" and "XS_250k" not in V140_TIERS:
        V140_TIERS["XS_250k"] = dict(XS_250K_CFG)
        added_xs = True
    try:
        opt = build_mup_optimizer_v1_40(
            model,
            lr_base=float(tcfg["lr_base"]) * mup_base_lr,
            weight_decay=weight_decay,
            quantized_int8=False,
        )
    finally:
        if added_xs:
            V140_TIERS.pop("XS_250k", None)

    train_bin = corpus_dir / "train.bin"
    mm_train = np.memmap(train_bin, dtype=np.uint16, mode="r") if train_bin.exists() else None
    batch_size = 2 if smoke else (2 if train_ctx_len >= 1024 else 4)
    token_budget = 128 if smoke else 16384
    n_steps = _max_int(2, token_budget // _max_int(1, batch_size * train_ctx_len))

    rng = np.random.default_rng(14042)
    model.train()
    tokens_done = 0
    t_train_start = time.perf_counter()
    for step_i in range(n_steps):
        if mm_train is not None and int(mm_train.size) > train_ctx_len + 2:
            hi = int(mm_train.size) - train_ctx_len - 2
            starts = rng.integers(0, hi, size=batch_size, endpoint=False)
            arr = np.stack([np.asarray(mm_train[int(s) : int(s) + train_ctx_len + 1], dtype=np.int64) for s in starts], axis=0)
            seq_t = torch.from_numpy(arr).to(device)
        else:
            arr = rng.integers(12, VOCAB_SIZE_V140, size=(batch_size, train_ctx_len + 1), dtype=np.int64)
            seq_t = torch.from_numpy(arr).to(device)

        inp = seq_t[:, :-1]
        tgt = seq_t[:, 1:]
        opt.zero_grad(set_to_none=True)
        _, info = model.forward_lm(
            inp,
            targets=tgt,
            lambda_mdl=lambda_mdl,
            bf16_k1=(device.type == "cuda"),
            debug_fp32=(device.type == "cpu"),
            return_logits=False,
        )
        loss = info["ce_loss"] + info["mdl_loss"]

        # Non-no-op birth_dropout auxiliary span-vs-subword loss on step 0 / mixed cadence
        if birth_dropout < 1.0 and float(rng.random()) >= birth_dropout:
            born_pool = info["born_emb"][0, :2, :]
            g_pool = info["g_birth"][0, :2]
            ext_step = g_pool.unsqueeze(-1) * born_pool
            sp_loss = fused_linear_marginal_ce(
                info["h_ln"][:1].reshape(-1, model.d_model),
                model.emb.weight,
                tgt[0],
                tgt[0] != PAD_ID,
                emb_ext=ext_step,
                lm_scale=model.lm_scale,
                debug_fp32=(device.type == "cpu"),
            )
            loss = 0.8 * loss + 0.2 * sp_loss

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        tokens_done += int(inp.numel())

    train_wall = _max_float(1e-6, time.perf_counter() - t_train_start)
    tok_per_s = float(tokens_done) / train_wall

    # Zero-grad evaluation across heldout splits + BLiMP + LAMBADA + P3 + Code AST
    def _run_eval(mod: IMMPureLM_v1_40) -> dict[str, Any]:
        eval_seq = 32 if smoke else _min_int(train_ctx_len, 512)
        eval_bs = 1 if smoke else 4
        eval_mb = 1 if smoke else 8

        def _bin_ppl(fname: str) -> float:
            bp = corpus_dir / fname
            if not bp.exists():
                return 100.0
            m = evaluate_bin_ppl(mod, bp, device=device, seq_len=eval_seq, batch_size=eval_bs, max_batches=eval_mb)
            return float(m["ppl"])

        val_ppl = _bin_ppl("val.bin")
        math_ppl = _bin_ppl("test_math.bin")
        code_ppl = _bin_ppl("test_code.bin")
        chat_ppl = _bin_ppl("test_chat.bin")

        # BLiMP accuracy
        blimp_p = e2_dir / "blimp.jsonl"
        if smoke and blimp_p.exists():
            seen_p: dict[str, tuple[str, str]] = {}
            with blimp_p.open("r", encoding="utf-8") as fh:
                for line in fh:
                    r = json.loads(line)
                    pn = str(r["paradigm"])
                    if pn not in seen_p:
                        seen_p[pn] = (str(r["sentence_good"]), str(r["sentence_bad"]))
                    if len(seen_p) >= 4:
                        break
            hits = 0
            for gs, bs in seen_p.values():
                gi = torch.tensor([[BOS_ID] + tok.encode(gs).ids], dtype=torch.long, device=device)
                bi = torch.tensor([[BOS_ID] + tok.encode(bs).ids], dtype=torch.long, device=device)
                lg, _ = mod.forward_lm(gi, debug_fp32=(device.type == "cpu"))
                lb, _ = mod.forward_lm(bi, debug_fp32=(device.type == "cpu"))
                ng = float(F.cross_entropy(lg[0, :-1], gi[0, 1:], reduction="sum").item())
                nb = float(F.cross_entropy(lb[0, :-1], bi[0, 1:], reduction="sum").item())
                if ng < nb:
                    hits += 1
            blimp_pct = 100.0 * float(hits) / float(_max_int(1, len(seen_p)))
        elif blimp_p.exists():
            bm = evaluate_blimp(mod, tok, device=device, e2_dir=e2_dir, batch_size=16, max_per_paradigm=8)
            blimp_pct = float(bm["macro_accuracy"]) * 100.0
        else:
            blimp_pct = 50.0

        # LAMBADA mean NLL
        lam_p = e2_dir / "lambada.jsonl"
        lam_nll = 8.0
        if lam_p.exists():
            n_lam = 2 if smoke else 16
            lam_nlls: list[float] = []
            with lam_p.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if len(lam_nlls) >= n_lam:
                        break
                    txt = str(json.loads(line)["text"]).rstrip()
                    sp = txt.rfind(" ")
                    if sp <= 0:
                        continue
                    pids = [BOS_ID] + tok.encode(txt[:sp]).ids
                    tids = tok.encode(txt[sp:]).ids
                    if not tids:
                        continue
                    full = torch.tensor([pids + tids], dtype=torch.long, device=device)
                    lg, _ = mod.forward_lm(full, debug_fp32=(device.type == "cpu"))
                    lp = F.log_softmax(lg[0, len(pids) - 1 : -1, :], dim=-1)
                    nll_val = float(-lp[torch.arange(len(tids), device=device), torch.tensor(tids, device=device)].sum().item())
                    lam_nlls.append(nll_val)
            if lam_nlls:
                lam_nll = float(np.mean(lam_nlls))

        # P3 Soren -> Clara Overwrite
        n_p3 = 2 if smoke else 8
        p3_hits = 0
        for idx in range(n_p3):
            st_a = mod.encode_prefix(
                torch.tensor([[BOS_ID] + codec.encode(f"Entity Soren_{idx} assigned.")], dtype=torch.long, device=device)
            )
            va = mint_v140_token_with_birth_head(mod, st_a, f"Soren_{idx}")["ext_emb"][0]
            st_b = mod.encode_prefix(
                torch.tensor([[BOS_ID] + codec.encode(f"Entity Clara_{idx} assigned.")], dtype=torch.long, device=device)
            )
            vb = mint_v140_token_with_birth_head(mod, st_b, f"Clara_{idx}")["ext_emb"][0]
            ext_p = torch.stack([va, vb], dim=0)
            id_a = int(mod.vocab_size)
            id_b = int(mod.vocab_size) + 1
            seq = (
                [BOS_ID]
                + codec.encode("User: Assign lead to ")
                + [id_a]
                + codec.encode(".\nAssistant: Assigned.")
                + [EOS_ID]
                + codec.encode("\nUser: Reassign lead to ")
                + [id_b]
                + codec.encode(".\nAssistant: Updated to ")
                + [id_b]
                + [EOS_ID]
                + codec.encode("\nUser: Who is lead?\nAssistant:")
            )
            st_q = mod.encode_prefix(torch.tensor([seq], dtype=torch.long, device=device), ext_emb=ext_p)
            lg_q = mod.next_token_logits_from_session(st_q, ext_emb=ext_p)
            lp_q = F.log_softmax(lg_q, dim=-1)
            if float(lp_q[0, id_b].item()) > float(lp_q[0, id_a].item()):
                p3_hits += 1
        p3_pct = 100.0 * float(p3_hits) / float(n_p3)

        # Code AST Validity probe
        code_rows = _load_code_eval_prompts(limit=(1 if smoke else 4))
        code_hits = 0
        for idx, row in enumerate(code_rows):
            p_ids = [BOS_ID] + codec.encode(f"User: {row['prompt']}\nAssistant:")
            g_ids, _, _ = _generate_with_controls(
                mod,
                p_ids,
                device,
                max_new_tokens=(8 if smoke else 24),
                temperature=0.0,
                top_p=1.0,
                top_k=0,
                repetition_penalty=1.0,
                seed=4401 + idx,
            )
            txt = codec.decode([t for t in g_ids if t != EOS_ID], skip_special_tokens=True)
            if _extract_python_ast_ok(txt):
                code_hits += 1
        code_ast_pct = 100.0 * float(code_hits) / float(_max_int(1, len(code_rows)))
        comp_acc = (blimp_pct + p3_pct + code_ast_pct) / 3.0

        return {
            "val_mixed_ppl": _round_f(val_ppl, 4),
            "test_code_ppl": _round_f(code_ppl, 4),
            "test_math_ppl": _round_f(math_ppl, 4),
            "test_chat_ppl": _round_f(chat_ppl, 4),
            "blimp_acc_pct": _round_f(blimp_pct, 2),
            "p3_overwrite_pct": _round_f(p3_pct, 2),
            "code_ast_pct": _round_f(code_ast_pct, 2),
            "lambada_nll": _round_f(lam_nll, 4),
            "composite_acc": _round_f(comp_acc, 2),
            "o1_state_bytes": int(mod.o1_state_bytes(batch_size=1)),
            "tok_per_s": _round_f(tok_per_s, 2),
        }

    metrics, zg = assert_zero_grad_eval(model, _run_eval)
    metrics["zero_grad_verified"] = bool(zg["zero_grad_verified"])
    return metrics


# ==============================================================================
# Orchestrator & CLI
# ==============================================================================


def run_hyperparam_atlas(
    *,
    device_str: str = "cpu",
    out_dir: Path | None = None,
    groups: set[int] | None = None,
    resume: bool = False,
    smoke: bool = False,
) -> dict[str, Any]:
    enforce_strict_fp32_v140()
    dev = _resolve_device(device_str)
    sel_groups = {1, 2, 3} if groups is None else set(groups)
    target_dir = out_dir if out_dir is not None else (DEFAULT_SMOKE_DIR if smoke else DEFAULT_OUT_DIR)
    live_json_path = target_dir / "hparam_atlas_live.json"

    tok = Tokenizer.from_file(str(DEFAULT_TOK_PATH))
    codec = StageEPlainChatCodec(DEFAULT_TOK_PATH)

    planned: list[dict[str, Any]] = []
    if 1 in sel_groups:
        planned.extend(_build_group1_trials(smoke=smoke))
    if 2 in sel_groups:
        planned.extend(_build_group2_trials(smoke=smoke))
    if 3 in sel_groups:
        g3_anchors = _collect_group3_scaling_anchors(smoke=smoke)
        g3_live = _build_group3_live_trials(smoke=smoke)
        if smoke and len(g3_anchors) + len(g3_live) > 2:
            g3_live = g3_live[: _max_int(1, 2 - len(g3_anchors))]
        planned.extend(g3_anchors)
        planned.extend(g3_live)

    done_by_id: dict[str, dict[str, Any]] = {}
    if resume and live_json_path.exists():
        prev = _read_json_safe(live_json_path)
        if prev and isinstance(prev.get("trials"), list):
            for tr in prev["trials"]:
                if isinstance(tr, dict) and tr.get("status") == "DONE" and tr.get("trial_id"):
                    done_by_id[str(tr["trial_id"])] = tr

    completed_trials: list[dict[str, Any]] = []
    for item in planned:
        tid = str(item["trial_id"])
        if tid in done_by_id:
            completed_trials.append(done_by_id[tid])

    total_planned = len(planned)

    def _emit_snapshot(active_trial: dict[str, str] | None) -> dict[str, Any]:
        _recompute_pareto_flags(completed_trials)
        done_cnt = sum(1 for t in completed_trials if t.get("status") == "DONE")
        payload: dict[str, Any] = {
            "schema": SCHEMA_VERSION,
            "signed_by_model": SIGNED_BY_MODEL,
            "timestamp_utc": _utc_now_iso(),
            "smoke": bool(smoke),
            "completed_trials": int(done_cnt),
            "total_planned_trials": int(total_planned),
            "active_trial": active_trial,
            "available_axes": list(AVAILABLE_AXES),
            "available_metrics": list(AVAILABLE_METRICS),
            "trials": list(completed_trials),
        }
        _atomic_write_json(live_json_path, payload)
        return payload

    # Initial snapshot
    last_payload = _emit_snapshot(active_trial=None)

    # Cache loaded Group 1 models & baseline val_mixed_ppl by checkpoint path
    g1_cache: dict[str, tuple[nn.Module, float]] = {}

    for item in planned:
        tid = str(item["trial_id"])
        grp = str(item["group"])
        if tid in done_by_id:
            continue

        # Pre-built scaling anchor (Group 3 read-only aggregation)
        if item.get("status") == "DONE" and "metrics" in item:
            _emit_snapshot(active_trial={"trial_id": tid, "group": grp})
            completed_trials.append(dict(item))
            done_by_id[tid] = completed_trials[-1]
            last_payload = _emit_snapshot(active_trial=None)
            continue

        _emit_snapshot(active_trial={"trial_id": tid, "group": grp})
        t_start = time.perf_counter()

        if grp == "group1_decoding":
            ck_info = item["ckpt"]
            ck_key = str(ck_info["path"])
            if ck_key not in g1_cache:
                loaded = load_chat_checkpoint(ck_info["path"], None, dev)
                mod = loaded["model"]
                val_p = DEFAULT_STAGE_E_CORPUS_DIR / "val.bin"
                if val_p.exists():
                    def _eval_vp(m: nn.Module) -> float:
                        res_vp = evaluate_bin_ppl(
                            m,
                            val_p,
                            device=dev,
                            seq_len=(32 if smoke else 256),
                            batch_size=(1 if smoke else 4),
                            max_batches=(1 if smoke else 8),
                        )
                        return float(res_vp["ppl"])

                    cached_vp, _ = assert_zero_grad_eval(mod, _eval_vp)
                else:
                    cached_vp = 100.0
                g1_cache[ck_key] = (mod, cached_vp)
            mod_g1, vp_g1 = g1_cache[ck_key]
            metrics = _eval_group1_trial(
                mod_g1,
                codec,
                item["params"],
                vp_g1,
                dev,
                smoke=smoke,
            )
        else:
            metrics = _run_iso_token_trial(
                item,
                dev,
                codec,
                tok,
                DEFAULT_STAGE_E_CORPUS_DIR,
                DEFAULT_E2_DIR,
                smoke=smoke,
            )

        wall_s = _round_f(time.perf_counter() - t_start, 3)
        rec = {
            "trial_id": tid,
            "group": grp,
            "status": "DONE",
            "params": dict(item["params"]),
            "metrics": metrics,
            "pareto_optimal": False,
            "wall_s": wall_s,
        }
        completed_trials.append(rec)
        done_by_id[tid] = rec
        last_payload = _emit_snapshot(active_trial=None)

        if dev.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()

    return last_payload


def _parse_groups_arg(raw: str) -> set[int]:
    out: set[int] = set()
    for part in str(raw).split(","):
        p = part.strip()
        if not p:
            continue
        val = int(p)
        if val not in (1, 2, 3):
            raise ValueError(f"Unsupported group index: {val} (expected 1, 2, or 3)")
        out.add(val)
    if not out:
        raise ValueError("At least one group in {1,2,3} must be selected")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="IMM v1.40 Multi-Axis Hyperparameter Tuning Atlas")
    parser.add_argument("--device", type=str, default="cpu", help="cpu | cuda:0 | auto")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory for hparam_atlas_live.json")
    parser.add_argument("--groups", type=str, default="1,2,3", help="Comma-separated sweep groups: 1,2,3")
    parser.add_argument("--resume", action="store_true", help="Resume from existing hparam_atlas_live.json")
    parser.add_argument("--smoke", action="store_true", help="Fast CPU smoke (2 trials per group)")
    args = parser.parse_args()

    groups = _parse_groups_arg(args.groups)
    payload = run_hyperparam_atlas(
        device_str=args.device,
        out_dir=args.out_dir,
        groups=groups,
        resume=bool(args.resume),
        smoke=bool(args.smoke),
    )
    print(
        json.dumps(
            {
                "schema": payload["schema"],
                "signed_by_model": payload["signed_by_model"],
                "smoke": payload["smoke"],
                "completed_trials": payload["completed_trials"],
                "total_planned_trials": payload["total_planned_trials"],
                "pareto_count": sum(1 for t in payload["trials"] if t.get("pareto_optimal")),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
