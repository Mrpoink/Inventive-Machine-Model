"""IMM v1.41 Track B1: Pretrain-Native MDL Surprise Birth, Learned [z_bind, z_birth] Pooling & Write-Only Manifold Readout.

Zero-Crutch IEEE FP32 Implementation:
- NormShellProj & NormShellBirthHead: learned RMSNorm + learned scalar gain
  initialized to mean(||wte||_2), landing minted embeddings directly on the
  ln_f tied-readout shell with zero manual clamping or orthogonal projection.
- Pretrain-native causal counterfactual MDL compression loss (compute_mdl_compression_loss):
  computes Delta_NLL_downstream = NLL_base_future - NLL_with_ext_future on recurring
  spans in 2k-4k documents or continual SFT episodes, reinforcing [z_bind, z_birth]
  and BirthHead end-to-end while penalizing non-recurring births via lambda_mdl,
  plus direct span emission supervision aligning e_{V+j} with ln_f(h_emit).
- Strict write-only gating (zero read-time E_ext penalty), width-invariant 10x LR
  on birth_head.*, norm_shell.*, and birth_gate_proj.* across XS_250k/XL_10M/H_150M,
  and zero self-mint bleed during assistant generation.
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

import argparse
import datetime as dt
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

from imm_v1_38_stage_e.chat_session_cli import StageEPlainChatCodec, resolve_tok_path
from imm_v1_38_stage_e.e2_evaluators import assert_zero_grad_eval
from imm_v1_40_zero_crutch import BOS_ID, EOS_ID, PAD_ID, SEP_ID, VOCAB_SIZE_V140
from imm_v1_40_zero_crutch.models_1_40 import (
    BirthHeadV140,
    IMMPureLM_v1_40,
    V140ZeroCrutchWarmV139,
    V140_TIERS,
    build_mup_optimizer_v1_40,
    build_v140_model,
    enforce_strict_fp32_v140,
)
from imm_v1_40_zero_crutch.run_zero_crutch_v_plus_1_sft import build_and_load_init_ckpt_v140
from imm_v1_40_zero_crutch.triton_kernels_1_40 import fused_linear_marginal_ce
from imm_v1_41_inhouse import E_EXT_RING_MAX_SLOTS
from imm_v1_41_inhouse.track_b2_eext_ring import BoundedEExtRing

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_CHAT_CORPUS_DIR = Path("/data/imm_v1_38_stage_d_chat_corpus")
DEFAULT_STAGE_E_CORPUS_DIR = Path("/data/imm_v1_38_stage_e_general_corpus")
DEFAULT_TOK_PATH = REPO_ROOT / "public" / "data" / "v1_38_stage_e" / "tokenizer_1_38_bpe16k.json"
DEFAULT_OUT_DIR = Path("/data/imm_v1_41_pillar2_b1")
SIGNED_BY_MODEL = "Gemini 4 Flash"

_TRAIN_PERSONA_NAMES: tuple[str, ...] = (
    "Elena",
    "Liam",
    "Noah",
    "Aria",
    "Zane",
    "Maya",
    "Lucas",
    "Nora",
    "Devon",
    "Chloe",
    "Kieran",
    "Soren",
    "Clara",
    "Tessa",
    "Callum",
    "Maren",
    "Rowan",
    "Cedric",
    "Freya",
    "Gideon",
    "Corinne",
)

_TRAIN_DISTRACTORS: tuple[tuple[str, str], ...] = (
    ("What is 2 + 2?", "2 + 2 equals 4."),
    ("Name a primary color.", "Blue is a primary color."),
    ("How many days are in a week?", "There are 7 days in a week."),
    ("What planet do we live on?", "We live on Earth."),
    ("Is water a liquid at room temperature?", "Yes, water is a liquid at room temperature."),
    ("What comes after Monday?", "Tuesday comes after Monday."),
    ("How many months are in a year?", "There are 12 months in a year."),
    ("What is the freezing point of water in Celsius?", "Water freezes at 0 degrees Celsius."),
    ("Name an even prime number.", "2 is the only even prime number."),
    ("What gas do plants absorb for photosynthesis?", "Plants absorb carbon dioxide."),
    ("How many hours are in a day?", "There are 24 hours in a day."),
    ("What is the capital of France?", "The capital of France is Paris."),
    ("What shape has three sides?", "A triangle has three sides."),
    ("What season comes after summer?", "Autumn comes after summer."),
)

_EVAL_DISTRACTORS: tuple[tuple[str, str], ...] = (
    ("What is 5 + 7?", "5 + 7 equals 12."),
    ("What color is a ripe banana?", "A ripe banana is yellow."),
    ("How many legs does a spider have?", "A spider has 8 legs."),
    ("Which ocean is the largest on Earth?", "The Pacific Ocean is the largest."),
    ("What instrument measures temperature?", "A thermometer measures temperature."),
    ("How many minutes are in one hour?", "There are 60 minutes in one hour."),
    ("What is the chemical symbol for gold?", "The chemical symbol for gold is Au."),
    ("Which planet is known as the Red Planet?", "Mars is known as the Red Planet."),
    ("How many continents are there on Earth?", "There are 7 continents on Earth."),
    ("What is the boiling point of water at sea level in Celsius?", "Water boils at 100 degrees Celsius."),
    ("Which animal is known as the king of the jungle?", "The lion is often called the king of the jungle."),
    ("What is the square root of 64?", "The square root of 64 is 8."),
    ("Which direction does the sun rise from?", "The sun rises in the east."),
    ("How many zeros are in one thousand?", "There are three zeros in one thousand."),
)


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _configure_determinism(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("highest")


def _resolve_device(device_str: str) -> torch.device:
    dev = str(device_str).strip().lower()
    if dev == "cpu":
        return torch.device("cpu")
    if dev.startswith("cuda") and torch.cuda.is_available():
        return torch.device(dev)
    return torch.device("cpu")


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def compute_mean_wte_l2(wte: torch.Tensor) -> float:
    """Compute mean L2 norm of tied base vocabulary embeddings (skipping control IDs when present)."""
    with torch.no_grad():
        rows = wte[12:] if int(wte.shape[0]) > 12 else wte
        val = float(rows.to(dtype=torch.float32).norm(dim=-1).mean().item())
        return val if math.isfinite(val) and val > 0.0 else 1.0


class NormShellProj(nn.Module):
    """Learned RMSNorm + learned scalar gain initialized to mean(||wte||_2).

    Projects candidate BirthHead vectors directly onto the ln_f tied-readout shell
    without manual clamping or orthogonal projection.
    """

    def __init__(
        self,
        d_model: int,
        init_mean_l2: float | None = None,
        eps: float = 1e-6,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.eps = float(eps)
        init_gain = float(init_mean_l2) if (init_mean_l2 is not None and float(init_mean_l2) > 0.0) else (
            math.sqrt(float(self.d_model)) * 0.08
        )
        dev = torch.device(device) if device is not None else torch.device("cpu")
        self.rms_weight = nn.Parameter(torch.ones((self.d_model,), dtype=torch.float32, device=dev))
        self.scalar_gain = nn.Parameter(torch.tensor(init_gain, dtype=torch.float32, device=dev))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.to(dtype=torch.float32)
        rms = torch.sqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        x_rms = (xf / rms) * self.rms_weight
        return x_rms * (self.scalar_gain / math.sqrt(float(self.d_model)))


class NormShellBirthHead(nn.Module):
    """Upgraded BirthHead: e_{V+j} = NormShellProj(BirthHead(booth_readout, h_pool))."""

    def __init__(
        self,
        d_model: int,
        h_l1: int,
        r_birth: int,
        spd_dim: int = 8,
        wte: torch.Tensor | None = None,
        base_birth_head: BirthHeadV140 | None = None,
    ) -> None:
        super().__init__()
        self.birth_head = (
            base_birth_head
            if base_birth_head is not None
            else BirthHeadV140(int(d_model), int(h_l1), int(r_birth), spd_dim=int(spd_dim))
        )
        init_l2 = compute_mean_wte_l2(wte) if wte is not None else None
        self.norm_shell = NormShellProj(int(d_model), init_mean_l2=init_l2)

    def forward(self, booth_readout: torch.Tensor, h_pool: torch.Tensor) -> torch.Tensor:
        return self.norm_shell(self.birth_head(booth_readout, h_pool))


def attach_norm_shell_v141(model: IMMPureLM_v1_40 | V140ZeroCrutchWarmV139) -> NormShellProj:
    """Attach NormShellProj onto model as model.norm_shell while preserving v1.40 birth_head keys."""
    if hasattr(model, "norm_shell") and isinstance(getattr(model, "norm_shell"), NormShellProj):
        return getattr(model, "norm_shell")

    init_l2 = compute_mean_wte_l2(model.emb.weight)
    shell = NormShellProj(int(model.d_model), init_mean_l2=init_l2, device=model.emb.weight.device)
    model.norm_shell = shell

    def _norm_shell_hook(_mod: nn.Module, _inputs: tuple[Any, ...], output: torch.Tensor) -> torch.Tensor:
        return model.norm_shell(output)

    model._norm_shell_hook_handle = model.birth_head.register_forward_hook(_norm_shell_hook)
    return shell


def apply_b1_head_lr_multipliers(
    opt: torch.optim.Optimizer,
    model: nn.Module,
    *,
    gate_lr_mult: float = 10.0,
    head_lr_mult: float = 10.0,
    shell_lr_mult: float = 10.0,
    lr_base: float | None = None,
) -> None:
    """Isolate birth_gate_proj.*, birth_head.*, and norm_shell.* into width-invariant 10x LR groups."""
    name_by_id = {id(p): pname for pname, p in model.named_parameters()}
    new_groups: list[dict[str, Any]] = []
    for pg in opt.param_groups:
        trunk_ps: list[nn.Parameter] = []
        gate_ps: list[nn.Parameter] = []
        head_ps: list[nn.Parameter] = []
        shell_ps: list[nn.Parameter] = []
        for p in pg["params"]:
            pname = name_by_id.get(id(p), "")
            if pname.startswith("birth_gate_proj."):
                gate_ps.append(p)
            elif pname.startswith("birth_head."):
                head_ps.append(p)
            elif pname.startswith("norm_shell."):
                shell_ps.append(p)
            else:
                trunk_ps.append(p)
        base_meta = {k: v for k, v in pg.items() if k != "params"}
        pg_lr = float(pg["lr"])
        ref_lr = float(lr_base) if lr_base is not None else pg_lr
        if trunk_ps:
            new_groups.append({**base_meta, "params": trunk_ps, "lr": pg_lr})
        if gate_ps:
            new_groups.append({**base_meta, "params": gate_ps, "lr": ref_lr * float(gate_lr_mult)})
        if head_ps:
            new_groups.append({**base_meta, "params": head_ps, "lr": ref_lr * float(head_lr_mult)})
        if shell_ps:
            new_groups.append({**base_meta, "params": shell_ps, "lr": ref_lr * float(shell_lr_mult)})
    opt.param_groups = new_groups


def build_b1_optimizer(
    model: IMMPureLM_v1_40 | V140ZeroCrutchWarmV139,
    *,
    lr_base: float | None = None,
    weight_decay: float = 0.01,
    quantized_int8: bool = False,
    gate_lr_mult: float = 10.0,
    head_lr_mult: float = 10.0,
    shell_lr_mult: float = 10.0,
) -> torch.optim.Optimizer:
    """Build muP trunk optimizer + width-invariant 10x LR on birth_gate_proj/birth_head/norm_shell."""
    tcfg = V140_TIERS.get(model.tier_name, V140_TIERS["M_1M"])
    eff_lr_base = float(tcfg["lr_base"]) if lr_base is None else float(lr_base)
    opt = build_mup_optimizer_v1_40(
        model,
        lr_base=eff_lr_base,
        weight_decay=float(weight_decay),
        quantized_int8=bool(quantized_int8),
    )
    apply_b1_head_lr_multipliers(
        opt,
        model,
        gate_lr_mult=float(gate_lr_mult),
        head_lr_mult=float(head_lr_mult),
        shell_lr_mult=float(shell_lr_mult),
        lr_base=eff_lr_base,
    )
    return opt


def inspect_b1_head_lrs(opt: torch.optim.Optimizer, model: nn.Module) -> dict[str, list[float]]:
    """Return sorted unique LRs per Track B1 head prefix for width-invariance verification."""
    name_by_id = {id(p): pname for pname, p in model.named_parameters()}
    by_prefix: dict[str, set[float]] = {
        "birth_gate_proj": set(),
        "birth_head": set(),
        "norm_shell": set(),
        "trunk": set(),
    }
    for pg in opt.param_groups:
        lr_val = float(pg["lr"])
        for p in pg["params"]:
            pname = name_by_id.get(id(p), "")
            if pname.startswith("birth_gate_proj."):
                by_prefix["birth_gate_proj"].add(lr_val)
            elif pname.startswith("birth_head."):
                by_prefix["birth_head"].add(lr_val)
            elif pname.startswith("norm_shell."):
                by_prefix["norm_shell"].add(lr_val)
            else:
                by_prefix["trunk"].add(lr_val)
    return {k: sorted(v) for k, v in by_prefix.items()}


def discover_causal_recurring_spans(
    input_ids: torch.Tensor,
    targets: torch.Tensor,
    *,
    max_span_len: int = 5,
    max_spans_per_row: int = 6,
) -> list[dict[str, Any]]:
    """Pure token-ID causal recurrence discovery (zero span-length, BPE-glyph, or stopword crutches).

    Finds contiguous token sub-sequences appearing at an earlier context position (ending at t_birth)
    and recurring later in targets (starting at p_emit > t_birth) within the same document/session.
    """
    bsz, t_len = input_ids.shape
    discovered: list[dict[str, Any]] = []
    for bi in range(int(bsz)):
        seq_in = input_ids[bi].tolist()
        seq_tgt = targets[bi].tolist()
        row_found: list[dict[str, Any]] = []
        seen_keys: set[tuple[int, ...]] = set()
        for span_len in range(int(max_span_len), 0, -1):
            if len(row_found) >= int(max_spans_per_row):
                break
            first_end: dict[tuple[int, ...], int] = {}
            for pos in range(0, t_len - span_len + 1):
                chunk = seq_in[pos : pos + span_len]
                if any(tok <= 11 for tok in chunk):
                    continue
                key = tuple(chunk)
                end_pos = pos + span_len - 1
                if key not in first_end:
                    first_end[key] = end_pos
                    continue
                t_birth = first_end[key]
                # Emit position p_emit in targets where targets[bi, p_emit : p_emit + span_len] == key
                p_emit = pos - 1
                if p_emit > t_birth and p_emit + span_len <= t_len:
                    if tuple(seq_tgt[p_emit : p_emit + span_len]) == key and key not in seen_keys:
                        seen_keys.add(key)
                        row_found.append(
                            {
                                "batch_idx": int(bi),
                                "t_birth": int(t_birth),
                                "span_start": int(t_birth - span_len + 1),
                                "p_emit": int(p_emit),
                                "sub_ids": list(key),
                            }
                        )
                        if len(row_found) >= int(max_spans_per_row):
                            break
        discovered.extend(row_found)
    return discovered


def compute_mdl_compression_loss(
    model: IMMPureLM_v1_40 | V140ZeroCrutchWarmV139,
    input_ids: torch.Tensor,
    targets: torch.Tensor,
    *,
    ce_mask: torch.Tensor | None = None,
    recurring_spans: list[dict[str, Any]] | None = None,
    top_k_births: int = 8,
    lambda_mdl: float = 1e-3,
    alpha_mdl: float = 0.25,
    direct_emit_weight: float = 1.0,
    bg_drift_weight: float = 0.25,
    lm_ce_weight: float = 1.0,
    debug_fp32: bool = True,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Pretrain/SFT-native strictly non-negative MDL compression loss + direct span supervision.

    1) Runs causal forward_lm to produce [z_bind, z_birth], h_pool, and born_emb = NormShell(BirthHead).
    2) Mints top-k candidate births + recurring span births into dynamic E_ext.
    3) Computes detached NLL_base_future and bounded detached advantage = 5*tanh((NLL_base - NLL_ext)/5) - lambda_mdl,
       guaranteeing zero gradient ever pushes base NLL upward and total_loss >= 0.
    4) Reinforces z_bind on all span start/continuation tokens and z_birth on compressing births,
       penalizes non-recurring/background activations, and supervises K3 + direct emission at h_emit.
    """
    enforce_strict_fp32_v140()
    dev = input_ids.device
    valid_tok = input_ids != PAD_ID
    _, info = model.forward_lm(
        input_ids,
        ext_emb=None,
        lambda_mdl=float(lambda_mdl),
        debug_fp32=bool(debug_fp32),
        return_logits=False,
    )
    h_ln: torch.Tensor = info["h_ln"]
    z_bind: torch.Tensor = info["g_bind_logits"]
    g_bind: torch.Tensor = info["g_bind"]
    z_birth: torch.Tensor = info["g_birth_logits"]
    g_birth: torch.Tensor = info["g_birth"]
    born_emb: torch.Tensor = info["born_emb"]

    bsz, t_len = input_ids.shape
    v_sum = valid_tok.to(dtype=torch.float32).sum() + 1e-6
    loss_mdl_sparsity = float(lambda_mdl) * g_birth.sum() / v_sum

    spans = (
        list(recurring_spans)
        if recurring_spans is not None
        else discover_causal_recurring_spans(input_ids, targets)
    )

    ext_vecs: list[torch.Tensor] = []
    birth_key_to_slot: dict[tuple[int, int], int] = {}
    span_tok_positions: set[tuple[int, int]] = set()
    for sp in spans:
        bi = int(sp["batch_idx"])
        tb = int(sp["t_birth"])
        sub_ids = [int(x) for x in sp["sub_ids"]]
        sp_start = int(sp.get("span_start", tb - len(sub_ids) + 1))
        for k in range(sp_start, tb + 1):
            if 0 <= k < int(t_len):
                span_tok_positions.add((bi, k))
        if 0 <= bi < int(bsz) and 0 <= tb < int(t_len):
            bkey = (bi, tb)
            if bkey not in birth_key_to_slot:
                birth_key_to_slot[bkey] = len(ext_vecs)
                ext_vecs.append(born_emb[bi, tb])

    spurious_candidates: list[tuple[int, int]] = []
    k_per_row = max(1, int(top_k_births) // max(1, int(bsz)))
    for bi in range(int(bsz)):
        row_z = torch.where(valid_tok[bi], z_birth[bi], z_birth.new_full((), -1e9))
        kk = min(k_per_row, int(t_len))
        _, top_pos = torch.topk(row_z, k=kk, dim=0)
        for pos_t in top_pos.tolist():
            bkey = (bi, int(pos_t))
            if bkey not in birth_key_to_slot:
                birth_key_to_slot[bkey] = len(ext_vecs)
                ext_vecs.append(born_emb[bi, int(pos_t)])
                spurious_candidates.append(bkey)

    ext_emb = torch.stack(ext_vecs, dim=0) if ext_vecs else None

    delta_nll_det_vals: list[float] = []
    emit_ce_losses: list[torch.Tensor] = []
    gate_adv_losses: list[torch.Tensor] = []
    bind_align_losses: list[torch.Tensor] = []
    emit_sites: set[tuple[int, int]] = set()
    k3_positions: list[int] = []
    k3_ext_ids: list[int] = []
    k3_sub_mats: list[list[int]] = []
    k3_sub_lens: list[int] = []

    if ext_emb is not None and spans:
        for sp in spans:
            bi = int(sp["batch_idx"])
            tb = int(sp["t_birth"])
            p_emit = int(sp["p_emit"])
            sub_ids = [int(x) for x in sp["sub_ids"]]
            span_len = len(sub_ids)
            slot_j = birth_key_to_slot.get((bi, tb))
            if slot_j is None or not (0 <= p_emit and p_emit + span_len <= int(t_len)):
                continue

            emit_sites.add((bi, p_emit))
            h_emit_live = h_ln[bi, p_emit]
            h_emit_det = h_emit_live.detach()
            w_emb_det = model.emb.weight.detach()
            logits_base_0 = F.linear(h_emit_det, w_emb_det) * model.lm_scale
            logits_ext_0 = F.linear(h_emit_det, ext_emb) * model.lm_scale
            logits_full_0 = torch.cat([logits_base_0, logits_ext_0], dim=-1)

            with torch.no_grad():
                lse_base_0_det = torch.logsumexp(logits_base_0, dim=-1)
                log_p_base_0_det = logits_base_0[sub_ids[0]] - lse_base_0_det
                log_p_tail_det = h_emit_det.new_zeros((), dtype=torch.float32)
                for r in range(1, span_len):
                    h_r = h_ln[bi, p_emit + r].detach()
                    lg_r = F.linear(h_r, w_emb_det) * model.lm_scale
                    log_p_tail_det = log_p_tail_det + (lg_r[sub_ids[r]] - torch.logsumexp(lg_r, dim=-1))
                nll_base_det = -(log_p_base_0_det + log_p_tail_det)

            lse_full_0 = torch.logsumexp(logits_full_0, dim=-1)
            log_p_base_0_ext = logits_base_0[sub_ids[0]] - lse_full_0
            log_p_ext = logits_ext_0[slot_j] - lse_full_0
            nll_ext_future = -torch.logaddexp(log_p_ext, log_p_base_0_ext + log_p_tail_det)

            raw_delta = nll_base_det - nll_ext_future.detach()
            bounded_adv = 5.0 * torch.tanh(raw_delta / 5.0) - float(lambda_mdl)
            delta_nll_det_vals.append(float(raw_delta.item()))

            # Strictly non-negative direct span emission supervision at query hidden state ln_f(h_emit)
            target_ext_id = torch.tensor(int(model.vocab_size) + int(slot_j), dtype=torch.long, device=dev)
            emit_ce_losses.append(F.cross_entropy(logits_full_0, target_ext_id))

            # Strictly non-negative BCE weighted by detached bounded advantage (0 gradient to base NLL)
            adv_val = float(bounded_adv.item())
            if adv_val > 0.0:
                gate_adv_losses.append(
                    float(alpha_mdl)
                    * adv_val
                    * F.binary_cross_entropy_with_logits(z_birth[bi, tb], z_birth.new_ones(()))
                )
            else:
                gate_adv_losses.append(
                    F.binary_cross_entropy_with_logits(z_birth[bi, tb], z_birth.new_zeros(()))
                )

            # Supervise z_bind across ALL tokens of the span: 0 at span_start, 1 on all continuations
            sp_start = int(sp.get("span_start", tb - span_len + 1))
            if 0 <= sp_start < int(t_len):
                bind_align_losses.append(
                    F.binary_cross_entropy_with_logits(z_bind[bi, sp_start], z_bind.new_zeros(()))
                )
            for k in range(sp_start + 1, tb + 1):
                if 0 <= k < int(t_len):
                    bind_align_losses.append(
                        F.binary_cross_entropy_with_logits(z_bind[bi, k], z_bind.new_ones(()))
                    )

            k3_positions.append(bi * int(t_len) + p_emit)
            k3_ext_ids.append(int(model.vocab_size) + int(slot_j))
            k3_sub_mats.append(sub_ids)
            k3_sub_lens.append(span_len)

    # Penalize non-recurring spurious top-k candidate births (strictly >= 0)
    spurious_penalties: list[torch.Tensor] = []
    for bi, pos_t in spurious_candidates:
        spurious_penalties.append(
            F.binary_cross_entropy_with_logits(z_birth[bi, pos_t], z_birth.new_zeros(()))
        )

    # Background gate suppression & readout drift regularizer (strictly >= 0)
    bg_coords: list[tuple[int, int]] = []
    for bi in range(int(bsz)):
        for ti in range(int(t_len)):
            if bool(valid_tok[bi, ti].item()) and (bi, ti) not in emit_sites and (bi, ti) not in span_tok_positions:
                bg_coords.append((bi, ti))

    bg_gate_loss = h_ln.new_zeros((), dtype=torch.float32)
    bg_drift_loss = h_ln.new_zeros((), dtype=torch.float32)
    if bg_coords:
        bg_z_birth = torch.stack([z_birth[b_i, t_i] for b_i, t_i in bg_coords], dim=0)
        bg_z_bind = torch.stack([z_bind[b_i, t_i] for b_i, t_i in bg_coords], dim=0)
        bg_gate_loss = (
            F.binary_cross_entropy_with_logits(bg_z_birth, torch.zeros_like(bg_z_birth))
            + 0.5 * F.binary_cross_entropy_with_logits(bg_z_bind, torch.zeros_like(bg_z_bind))
        )

        if ext_emb is not None and float(bg_drift_weight) > 0.0:
            step_stride = max(1, len(bg_coords) // 48)
            sampled = bg_coords[::step_stride][:48]
            h_bg_det = torch.stack([h_ln[b_i, t_i].detach() for b_i, t_i in sampled], dim=0)
            w_emb_det = model.emb.weight.detach()
            with torch.no_grad():
                lg_b_bg = F.linear(h_bg_det, w_emb_det) * model.lm_scale
                lse_b = torch.logsumexp(lg_b_bg, dim=-1)
            lg_e_bg = F.linear(h_bg_det, ext_emb) * model.lm_scale
            lse_all = torch.logaddexp(lse_b, torch.logsumexp(lg_e_bg, dim=-1))
            bg_drift_loss = (lse_all - lse_b).mean()

    # Standard non-negative K3 marginal CE (or LM CE when no K3 spans)
    lm_ce_loss = h_ln.new_zeros((), dtype=torch.float32)
    if float(lm_ce_weight) > 0.0:
        mask_eff = (targets != PAD_ID) if ce_mask is None else ce_mask
        if bool(mask_eff.any().item()):
            if ext_emb is not None and k3_positions:
                max_m = max(k3_sub_lens)
                padded_subs = [s + [0] * (max_m - len(s)) for s in k3_sub_mats]
                lm_ce_loss = fused_linear_marginal_ce(
                    h_ln,
                    model.emb.weight,
                    targets,
                    mask_eff,
                    emb_ext=ext_emb,
                    span_start_pos=torch.tensor(k3_positions, dtype=torch.long, device=dev),
                    span_ext_ids=torch.tensor(k3_ext_ids, dtype=torch.long, device=dev),
                    span_sub_ids=torch.tensor(padded_subs, dtype=torch.long, device=dev),
                    span_sub_lens=torch.tensor(k3_sub_lens, dtype=torch.long, device=dev),
                    lm_scale=model.lm_scale,
                    debug_fp32=bool(debug_fp32),
                )
            else:
                h_sel = h_ln[mask_eff]
                t_sel = targets[mask_eff]
                lg_sel = F.linear(h_sel, model.emb.weight) * model.lm_scale
                lm_ce_loss = F.cross_entropy(lg_sel, t_sel)

    loss_emit_direct = (
        torch.stack(emit_ce_losses).mean() if emit_ce_losses else h_ln.new_zeros((), dtype=torch.float32)
    )
    loss_gate_adv = (
        torch.stack(gate_adv_losses).mean() if gate_adv_losses else h_ln.new_zeros((), dtype=torch.float32)
    )
    loss_spurious = (
        torch.stack(spurious_penalties).mean() if spurious_penalties else h_ln.new_zeros((), dtype=torch.float32)
    )
    loss_bind_align = (
        torch.stack(bind_align_losses).mean() if bind_align_losses else h_ln.new_zeros((), dtype=torch.float32)
    )

    total_loss = (
        loss_mdl_sparsity
        + loss_gate_adv
        + 0.75 * loss_spurious
        + 1.50 * loss_bind_align
        + 1.50 * bg_gate_loss
        + float(direct_emit_weight) * loss_emit_direct
        + float(bg_drift_weight) * bg_drift_loss
        + float(lm_ce_weight) * lm_ce_loss
    )

    mean_wte_l2 = compute_mean_wte_l2(model.emb.weight)
    born_l2 = float(born_emb[valid_tok].detach().norm(dim=-1).mean().item()) if bool(valid_tok.any()) else 0.0
    delta_mean = float(np.mean(delta_nll_det_vals)) if delta_nll_det_vals else 0.0
    return total_loss, {
        "total_loss": float(total_loss.detach().item()),
        "mdl_sparsity_loss": float(loss_mdl_sparsity.detach().item()),
        "gate_adv_loss": float(loss_gate_adv.detach().item()),
        "spurious_gate_loss": float(loss_spurious.detach().item()),
        "bind_align_loss": float(loss_bind_align.detach().item()),
        "bg_gate_loss": float(bg_gate_loss.detach().item()),
        "emit_direct_loss": float(loss_emit_direct.detach().item()),
        "bg_drift_loss": float(bg_drift_loss.detach().item()),
        "lm_ce_loss": float(lm_ce_loss.detach().item()),
        "delta_nll_downstream_mean": delta_mean,
        "n_recurring_spans": int(len(delta_nll_det_vals)),
        "n_spurious_candidates": int(len(spurious_candidates)),
        "g_birth_mean": float(g_birth[valid_tok].detach().mean().item()) if bool(valid_tok.any()) else 0.0,
        "g_bind_mean": float(g_bind[valid_tok].detach().mean().item()) if bool(valid_tok.any()) else 0.0,
        "born_emb_l2_mean": born_l2,
        "wte_l2_mean": mean_wte_l2,
    }


class SessionMintController:
    """Write-only live session controller: mints ONLY during user/context ingestion (0 self-mint bleed)."""

    def __init__(
        self,
        model: IMMPureLM_v1_40 | V140ZeroCrutchWarmV139,
        codec: StageEPlainChatCodec,
        *,
        max_slots: int = E_EXT_RING_MAX_SLOTS,
        birth_threshold: float = 0.5,
        bind_threshold: float = 0.5,
        device: torch.device = torch.device("cpu"),
    ) -> None:
        self.model = model
        self.codec = codec
        self.device = device
        self.birth_threshold = float(birth_threshold)
        self.bind_threshold = float(bind_threshold)
        self.ring = BoundedEExtRing(max_slots=int(max_slots), d_model=int(model.d_model), device=device)
        self.state = model.encode_prefix(torch.tensor([[BOS_ID]], dtype=torch.long, device=device))
        self.turn_index = 0
        self.self_mint_events = 0
        self.minted_history: list[dict[str, Any]] = []

    def _encode_with_active_ring(self, text: str) -> list[int]:
        """Replace already-minted exact surface pieces using longest match on active ring labels."""
        active_labels = self.ring.active_labels()
        if not active_labels:
            return self.codec.encode(text)

        active_idx = self.ring.active_indices().tolist()
        slot_to_ext_id = {int(slot): int(self.model.vocab_size) + pos for pos, slot in enumerate(active_idx)}
        pieces = sorted(
            [(lbl, slot_to_ext_id[slot]) for slot, lbl in active_labels.items() if lbl and slot in slot_to_ext_id],
            key=lambda kv: len(kv[0]),
            reverse=True,
        )
        if not pieces:
            return self.codec.encode(text)

        out_ids: list[int] = []
        cursor = 0
        n_txt = len(text)
        while cursor < n_txt:
            matched_len = 0
            matched_id = -1
            for lbl, eid in pieces:
                l_len = len(lbl)
                if text[cursor : cursor + l_len] == lbl:
                    matched_len = l_len
                    matched_id = eid
                    break
            if matched_len > 0:
                out_ids.append(matched_id)
                cursor += matched_len
            else:
                next_hit = n_txt
                for lbl, _ in pieces:
                    idx = text.find(lbl, cursor + 1)
                    if idx != -1 and idx < next_hit:
                        next_hit = idx
                out_ids.extend(self.codec.encode(text[cursor:next_hit]))
                cursor = next_hit
        return out_ids

    @torch.no_grad()
    def ingest_user_turn(self, user_text: str, *, allow_mint: bool = True) -> dict[str, Any]:
        """Ingest user message, autonomously minting spans where learned [z_bind, z_birth] fires."""
        prefix = "User: " if self.turn_index == 0 else "\nUser: "
        user_body = prefix + str(user_text).strip()
        user_ids = self._encode_with_active_ring(user_body)
        if not user_ids:
            user_ids = [12]

        ext_emb = self.ring.active_embeddings(dtype=torch.float32)
        xb_user = torch.tensor([user_ids], dtype=torch.long, device=self.device)
        _, next_state = self.model.advance_session(self.state, xb_user, ext_emb=ext_emb, g_birth_ext=None)
        self.state = next_state
        telem = getattr(self.model, "_last_infer_telemetry", None) or {}

        minted_this_turn: list[dict[str, Any]] = []
        if allow_mint and "g_birth" in telem and "h_pool" in telem and "booth_readout" in telem:
            g_birth_seq = telem["g_birth"][0]
            g_bind_seq = telem["g_bind"][0]
            h_pool_seq = telem["h_pool"][0]
            ro_seq = telem["booth_readout"][0]
            born_seq = self.model.birth_head(ro_seq, h_pool_seq)

            for ti in range(len(user_ids)):
                tok_id = int(user_ids[ti])
                if tok_id >= int(self.model.vocab_size):
                    continue
                gb_val = float(g_birth_seq[ti].item())
                if gb_val > self.birth_threshold:
                    # Recover causal span solely from learned g_bind continuation gate (zero length/BPE rules)
                    s_start = ti
                    while s_start > 0 and float(g_bind_seq[s_start].item()) > self.bind_threshold:
                        prev_id = int(user_ids[s_start - 1])
                        if prev_id >= int(self.model.vocab_size):
                            break
                        s_start -= 1
                    span_ids = [int(x) for x in user_ids[s_start : ti + 1]]
                    if any(x <= 11 for x in span_ids):
                        continue
                    surface = self.codec.decode(span_ids, skip_special_tokens=True)
                    slot_idx, evicted = self.ring.mint_or_refresh(
                        born_seq[ti],
                        span_ids,
                        g_birth_val=gb_val,
                        label=surface,
                    )
                    rec = {
                        "turn": int(self.turn_index),
                        "slot_idx": int(slot_idx),
                        "surface": surface,
                        "span_ids": span_ids,
                        "g_birth": round(gb_val, 6),
                        "evicted": bool(evicted),
                    }
                    minted_this_turn.append(rec)
                    self.minted_history.append(rec)

        # Advance through "\nAssistant:" with minting disabled
        asst_hdr = self.codec.encode("\nAssistant:")
        ext_after = self.ring.active_embeddings(dtype=torch.float32)
        _, self.state = self.model.advance_session(
            self.state,
            torch.tensor([asst_hdr], dtype=torch.long, device=self.device),
            ext_emb=ext_after,
            g_birth_ext=None,
        )
        self.ring.step_update()
        return {
            "turn": int(self.turn_index),
            "minted": minted_this_turn,
            "active_slots": int(self.ring.active_count()),
        }

    @torch.no_grad()
    def generate_assistant_turn(
        self,
        *,
        max_new_tokens: int = 32,
        temperature: float = 0.0,
        forced_reply: str | None = None,
    ) -> dict[str, Any]:
        """Decode assistant turn strictly read-only on E_ext (zero online minting during generation)."""
        ext_emb = self.ring.active_embeddings(dtype=torch.float32)
        active_idx = self.ring.active_indices().tolist()
        active_labels = self.ring.active_labels()
        ext_id_to_label = {
            int(self.model.vocab_size) + pos: active_labels.get(int(slot), "")
            for pos, slot in enumerate(active_idx)
        }

        if forced_reply is not None:
            reply_ids = self._encode_with_active_ring(forced_reply) + [EOS_ID]
            _, self.state = self.model.advance_session(
                self.state,
                torch.tensor([reply_ids], dtype=torch.long, device=self.device),
                ext_emb=ext_emb,
                g_birth_ext=None,
            )
            self.turn_index += 1
            return {
                "reply": forced_reply,
                "eos_stopped": True,
                "emitted_ext_ids": [i for i in reply_ids if i >= int(self.model.vocab_size)],
                "self_mint_events": 0,
            }

        generated_ids: list[int] = []
        eos_stopped = False
        for _ in range(int(max_new_tokens)):
            lg = self.model.next_token_logits_from_session(self.state, ext_emb=ext_emb, g_birth_ext=None)
            if float(temperature) <= 0.0:
                next_tok = int(torch.argmax(lg[0]).item())
            else:
                probs = torch.softmax(lg[0] / float(temperature), dim=-1)
                next_tok = int(torch.multinomial(probs, num_samples=1).item())

            if next_tok == EOS_ID:
                eos_stopped = True
                _, self.state = self.model.advance_session(
                    self.state,
                    torch.tensor([[EOS_ID]], dtype=torch.long, device=self.device),
                    ext_emb=ext_emb,
                    g_birth_ext=None,
                )
                break

            generated_ids.append(next_tok)
            p_emit_vec = torch.zeros((self.ring.max_slots,), dtype=torch.float32, device=self.device)
            if next_tok >= int(self.model.vocab_size):
                pos = next_tok - int(self.model.vocab_size)
                if 0 <= pos < len(active_idx):
                    p_emit_vec[int(active_idx[pos])] = 1.0
            self.ring.step_update(p_emit=p_emit_vec)
            _, self.state = self.model.advance_session(
                self.state,
                torch.tensor([[next_tok]], dtype=torch.long, device=self.device),
                ext_emb=ext_emb,
                g_birth_ext=None,
            )

        if not eos_stopped:
            _, self.state = self.model.advance_session(
                self.state,
                torch.tensor([[EOS_ID]], dtype=torch.long, device=self.device),
                ext_emb=ext_emb,
                g_birth_ext=None,
            )

        # Decode mixed base + E_ext tokens cleanly
        chunks: list[str] = []
        base_buf: list[int] = []
        emitted_ext: list[int] = []
        for tid in generated_ids:
            if tid >= int(self.model.vocab_size):
                if base_buf:
                    chunks.append(self.codec.decode(base_buf, skip_special_tokens=True))
                    base_buf.clear()
                chunks.append(ext_id_to_label.get(tid, ""))
                emitted_ext.append(tid)
            else:
                base_buf.append(tid)
        if base_buf:
            chunks.append(self.codec.decode(base_buf, skip_special_tokens=True))

        self.turn_index += 1
        return {
            "reply": "".join(chunks).strip(),
            "eos_stopped": bool(eos_stopped),
            "emitted_ext_ids": emitted_ext,
            "self_mint_events": 0,
        }


def _build_novel_term_pools(codec: StageEPlainChatCodec) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build strictly disjoint train vs eval novel terms (0 train/test leakage)."""
    train_defs = [
        ("KestrelFlux", "a high-frequency telemetry packet router"),
        ("ZirconCache", "a bounded ring buffer for vector shards"),
        ("BorealLatch", "an atomic lock guarding cabinet writes"),
        ("CinderQueue", "a priority scheduler for batch jobs"),
        ("TalonCodec", "a lossless binary serializer for tensors"),
        ("VesperGraph", "a causal dependency tracker for kernels"),
        ("SableRelay", "an asynchronous bridge across worker nodes"),
        ("OnyxLedger", "an immutable checksum log for checkpoints"),
        ("QuartzFilter", "a deterministic hash validator for streams"),
        ("SolsticeMap", "a dynamic symbol table for runtime spans"),
        ("AlderProbe", "a lightweight latency monitor for loops"),
        ("CobaltForge", "a deterministic seed generator for splits"),
        ("MarinerVault", "a read-only archive for verified artifacts"),
        ("FlintParser", "a streaming JSON validator for payloads"),
        ("PrismGate", "a differentiable write gate for memory slots"),
        ("LumenVault", "a fixed-size embedding store for concepts"),
    ]
    eval_defs = [
        ("HeliosBuffer", "a preallocated ring store for session state"),
        ("VortexMetric", "a calibration score for covariance drift"),
        ("DracoBeacon", "a compact heartbeat emitter for daemons"),
        ("BerylIndex", "a fast lookup map for active token spans"),
        ("TopazEngine", "a pure FP32 recurrence runner for layers"),
        ("PyriteCheck", "an automated AST verifier for invariants"),
        ("SaffronLink", "a cross-turn memory anchor for dialogue"),
        ("GarnetStore", "an eviction-safe table for rare entities"),
        ("ObsidianPass", "a two-stage encoder pass for documents"),
        ("JasperToken", "a synthetic single-step symbol for phrases"),
        ("CopperNode", "a lightweight router for local inference"),
        ("AmberBridge", "a deterministic handoff packet for sessions"),
        ("SilverLatch", "a zero-bleed guard during self decoding"),
        ("NickelRing", "a circular capacity manager for slots"),
        ("TitanScope", "a long-horizon profiler for token decay"),
        ("VelvetAnchor", "a norm-matched vector on the readout shell"),
    ]

    def _fmt(rows: list[tuple[str, str]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for term, desc in rows:
            out.append({"term": term, "desc": desc, "sub_ids": codec.encode(" " + term)})
        return out

    return _fmt(train_defs), _fmt(eval_defs)


def _build_b1_training_batches(
    codec: StageEPlainChatCodec,
    novel_train: list[dict[str, Any]],
    *,
    smoke: bool,
) -> list[dict[str, Any]]:
    """Build MDL training episodes covering novel definitions, multi-turn persona recall, and distractors."""
    batches: list[dict[str, Any]] = []

    def_batches: list[dict[str, Any]] = []
    # 1. Novel term definition + question recall episodes (teaches V1 shell alignment + MDL birth)
    for idx, item in enumerate(novel_train):
        term = str(item["term"])
        desc = str(item["desc"])
        sub_ids = list(item["sub_ids"])
        def_prefix = codec.encode(f"Definition: {term}")
        t_birth = len(def_prefix)  # after BOS_ID
        span_start = t_birth - len(sub_ids) + 1
        rest = codec.encode(f" is {desc}.\nQuestion: What is {desc}?\nAnswer:")
        p_emit = 1 + len(def_prefix) + len(rest) - 1  # position in targets where sub_ids starts
        tail = codec.encode(f" {term}.") + [EOS_ID]
        full = [BOS_ID] + def_prefix + rest + tail
        asst_mask = [False] * (1 + len(def_prefix) + len(rest)) + [True] * len(tail)
        ext_tok = VOCAB_SIZE_V140
        tail_ext = [ext_tok] + codec.encode(".") + [EOS_ID]
        full_ext = [BOS_ID] + def_prefix + rest + tail_ext
        asst_mask_ext = [False] * (1 + len(def_prefix) + len(rest)) + [True] * len(tail_ext)
        def_batches.append(
            {
                "full_ids": full,
                "asst_mask": asst_mask,
                "full_ext_ids": full_ext,
                "asst_mask_ext": asst_mask_ext,
                "t_birth": t_birth,
                "span_start": span_start,
                "p_emit": p_emit,
                "sub_ids": sub_ids,
            }
        )

    # 2. Multi-turn persona recall episodes with 3..13 distractors (disjoint from Brandon)
    persona_batches: list[dict[str, Any]] = []
    n_persona = 4 if smoke else 24
    for i in range(n_persona):
        name = _TRAIN_PERSONA_NAMES[i % len(_TRAIN_PERSONA_NAMES)]
        sub_name = codec.encode(" " + name)
        n_dist = 3 if (i % 2 == 0) else (6 if smoke else 13)
        t1_u = codec.encode("User: Who are you?\nAssistant:")
        t1_a = codec.encode(" I am an IMM assistant.") + [EOS_ID]
        t2_pre = codec.encode(f"\nUser: I am {name}")
        t_birth = len(t1_u) + len(t1_a) + len(t2_pre) - 1  # offset in input_ids (full[:-1])
        span_start = t_birth - len(sub_name) + 1
        t2_u_tail = codec.encode(".\nAssistant:")
        t2_a = codec.encode(f" Nice to meet you, {name}.") + [EOS_ID]
        ext_tok = VOCAB_SIZE_V140
        t2_a_ext = codec.encode(" Nice to meet you,") + [ext_tok] + codec.encode(".") + [EOS_ID]

        dist_ids: list[int] = []
        dist_mask: list[bool] = []
        for di in range(n_dist):
            dq, da = _TRAIN_DISTRACTORS[(i * 3 + di) % len(_TRAIN_DISTRACTORS)]
            du = codec.encode(f"\nUser: {dq}\nAssistant:")
            da_toks = codec.encode(f" {da}") + [EOS_ID]
            dist_ids.extend(du + da_toks)
            dist_mask.extend([False] * len(du) + [True] * len(da_toks))

        q_u = codec.encode("\nUser: Who am I?\nAssistant:")
        q_a_pre = codec.encode(" You are")
        p_emit = len(t1_u) + len(t1_a) + len(t2_pre) + len(t2_u_tail) + len(t2_a) + len(dist_ids) + len(q_u) + len(q_a_pre) - 1
        a_tail = codec.encode(f" {name}.") + [EOS_ID]
        a_tail_ext = [ext_tok] + codec.encode(".") + [EOS_ID]

        full = [BOS_ID] + t1_u + t1_a + t2_pre + t2_u_tail + t2_a + dist_ids + q_u + q_a_pre + a_tail
        asst_mask = (
            [False]
            + [False] * len(t1_u)
            + [True] * len(t1_a)
            + [False] * (len(t2_pre) + len(t2_u_tail))
            + [True] * len(t2_a)
            + dist_mask
            + [False] * len(q_u)
            + [True] * (len(q_a_pre) + len(a_tail))
        )
        full_ext = [BOS_ID] + t1_u + t1_a + t2_pre + t2_u_tail + t2_a_ext + dist_ids + q_u + q_a_pre + a_tail_ext
        asst_mask_ext = (
            [False]
            + [False] * len(t1_u)
            + [True] * len(t1_a)
            + [False] * (len(t2_pre) + len(t2_u_tail))
            + [True] * len(t2_a_ext)
            + dist_mask
            + [False] * len(q_u)
            + [True] * (len(q_a_pre) + len(a_tail_ext))
        )
        persona_batches.append(
            {
                "full_ids": full,
                "asst_mask": asst_mask,
                "full_ext_ids": full_ext,
                "asst_mask_ext": asst_mask_ext,
                "t_birth": t_birth + 1,
                "span_start": span_start + 1,
                "p_emit": p_emit + 1,
                "sub_ids": sub_name,
            }
        )

    # Interleave definition & persona episodes evenly so short and long runs cover both
    max_n = max(len(def_batches), len(persona_batches))
    for k in range(max_n):
        if def_batches:
            batches.append(def_batches[k % len(def_batches)])
        if persona_batches:
            batches.append(persona_batches[k % len(persona_batches)])

    return batches


def _sample_stage_e_replay(
    mm_train: np.memmap | None,
    seq_len: int,
    rng: np.random.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    if mm_train is None or int(mm_train.size) <= int(seq_len) + 2:
        arr = rng.integers(12, VOCAB_SIZE_V140, size=(1, int(seq_len) + 1), dtype=np.int64)
    else:
        hi = int(mm_train.size) - int(seq_len) - 2
        start = int(rng.integers(0, hi))
        arr = np.asarray(mm_train[start : start + int(seq_len) + 1], dtype=np.int64)[None, :]
    t_arr = torch.from_numpy(arr).to(device)
    return t_arr[:, :-1], t_arr[:, 1:]


def train_b1_mdl(
    model: IMMPureLM_v1_40 | V140ZeroCrutchWarmV139,
    codec: StageEPlainChatCodec,
    novel_train: list[dict[str, Any]],
    *,
    steps: int,
    lr_base: float,
    lambda_mdl: float = 1e-3,
    replay_mix: float = 0.45,
    stage_e_corpus_dir: Path = DEFAULT_STAGE_E_CORPUS_DIR,
    seed: int = 101,
    device: torch.device = torch.device("cpu"),
    smoke: bool = False,
) -> dict[str, Any]:
    """Train BirthHead, NormShellProj, and birth_gate_proj with non-negative MDL + K3 + 45% Stage-E replay."""
    t0 = time.perf_counter()
    attach_norm_shell_v141(model)
    opt = build_b1_optimizer(
        model,
        lr_base=float(lr_base),
        weight_decay=0.01,
        quantized_int8=False,
        gate_lr_mult=10.0,
        head_lr_mult=10.0,
        shell_lr_mult=10.0,
    )
    head_lrs = inspect_b1_head_lrs(opt, model)
    warmup_steps = max(1, int(0.15 * int(steps)))

    def _lr_sched(step_i: int) -> float:
        if step_i < warmup_steps:
            return 0.1 + 0.9 * float(step_i + 1) / float(warmup_steps)
        progress = float(step_i - warmup_steps) / float(max(1, int(steps) - warmup_steps))
        return 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * progress))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_sched)
    episodes = _build_b1_training_batches(codec, novel_train, smoke=bool(smoke))
    rng = random.Random(int(seed) * 7919 + 13)
    np_rng = np.random.default_rng(int(seed) * 9973 + 41)

    train_bin = Path(stage_e_corpus_dir) / "train.bin"
    mm_train = np.memmap(train_bin, dtype=np.uint16, mode="r") if train_bin.exists() else None
    replay_seq_len = 64 if smoke else 128

    exclude_prefixes = ("birth_gate_proj.", "birth_head.", "norm_shell.")
    trunk_anchors: list[tuple[nn.Parameter, torch.Tensor]] = []
    with torch.no_grad():
        for pname, p in model.named_parameters():
            if p.requires_grad and not any(pname.startswith(pfx) for pfx in exclude_prefixes):
                trunk_anchors.append((p, p.detach().clone()))

    model.train()
    losses: list[float] = []
    delta_nlls: list[float] = []
    replay_steps = 0
    mdl_steps = 0
    for step_idx in range(int(steps)):
        opt.zero_grad(set_to_none=True)
        use_replay = (step_idx % 2 == 1) if (smoke and mm_train is not None) else (
            (step_idx > 0) and (mm_train is not None) and (rng.random() < float(replay_mix))
        )
        if use_replay:
            replay_steps += 1
            xb_r, yb_r = _sample_stage_e_replay(mm_train, replay_seq_len, np_rng, device)
            lg_r, info_r = model.forward_lm(
                xb_r,
                ext_emb=None,
                lambda_mdl=float(lambda_mdl),
                debug_fp32=(device.type == "cpu"),
                return_logits=True,
            )
            assert lg_r is not None
            ce_r = F.cross_entropy(lg_r.reshape(-1, lg_r.shape[-1]), yb_r.reshape(-1))
            z_b_r = info_r["g_birth_logits"]
            z_k_r = info_r["g_bind_logits"]
            gate_sup_r = (
                F.binary_cross_entropy_with_logits(z_b_r, torch.zeros_like(z_b_r))
                + 0.5 * F.binary_cross_entropy_with_logits(z_k_r, torch.zeros_like(z_k_r))
            )
            # Suppress spurious E_ext drift on Stage-E replay hidden states (detached from trunk)
            h_r_det = info_r["h_ln"][0].detach()
            born_r = info_r["born_emb"][0][:: max(1, int(h_r_det.shape[0]) // 16)][:16]
            lg_e_r = F.linear(h_r_det, born_r) * model.lm_scale
            lse_b_r = torch.logsumexp(lg_r[0].detach(), dim=-1)
            lse_a_r = torch.logaddexp(lse_b_r, torch.logsumexp(lg_e_r, dim=-1))
            bg_drift_r = (lse_a_r - lse_b_r).mean()
            loss = ce_r + info_r["mdl_loss"] + 0.50 * gate_sup_r + 4.0 * bg_drift_r
            step_delta = 0.0
        else:
            mdl_steps += 1
            ep = episodes[step_idx % len(episodes)]
            if step_idx >= len(episodes):
                ep = episodes[rng.randrange(len(episodes))]
            seq = ep["full_ids"]
            xb = torch.tensor([seq[:-1]], dtype=torch.long, device=device)
            yb = torch.tensor([seq[1:]], dtype=torch.long, device=device)
            ce_mask = torch.tensor([ep["asst_mask"][1:]], dtype=torch.bool, device=device)
            sp_rec = [
                {
                    "batch_idx": 0,
                    "t_birth": int(ep["t_birth"]),
                    "span_start": int(ep["span_start"]),
                    "p_emit": int(ep["p_emit"]),
                    "sub_ids": list(ep["sub_ids"]),
                }
            ]
            loss_mdl, metrics = compute_mdl_compression_loss(
                model,
                xb,
                yb,
                ce_mask=ce_mask,
                recurring_spans=sp_rec,
                top_k_births=4,
                lambda_mdl=float(lambda_mdl),
                alpha_mdl=0.35,
                direct_emit_weight=1.5,
                bg_drift_weight=3.0,
                lm_ce_weight=1.0,
                debug_fp32=(device.type == "cpu"),
            )
            # Pass 2: condition on live born_emb token <V+0> so post-<V+0> emits '.' + EOS cleanly
            seq_ext = ep["full_ext_ids"]
            x_ext_in = torch.tensor([seq_ext[:-1]], dtype=torch.long, device=device)
            y_ext_tgt = torch.tensor([seq_ext[1:]], dtype=torch.long, device=device)
            mask_ext = torch.tensor([ep["asst_mask_ext"][1:]], dtype=torch.bool, device=device)
            t_b = int(ep["t_birth"])
            intro_in = xb[:, : t_b + 1]
            _, info_intro = model.forward_lm(
                intro_in,
                ext_emb=None,
                lambda_mdl=float(lambda_mdl),
                debug_fp32=(device.type == "cpu"),
                return_logits=False,
            )
            e_born = info_intro["born_emb"][0, t_b].unsqueeze(0)
            lg_ext, _ = model.forward_lm(
                x_ext_in,
                ext_emb=e_born,
                lambda_mdl=float(lambda_mdl),
                debug_fp32=(device.type == "cpu"),
                return_logits=True,
            )
            assert lg_ext is not None
            ce_ext = F.cross_entropy(lg_ext[mask_ext], y_ext_tgt[mask_ext])
            loss = loss_mdl + 0.5 * ce_ext
            step_delta = float(metrics["delta_nll_downstream_mean"])

        l2_reg = loss.new_zeros(())
        if trunk_anchors:
            l2_reg = 1e-3 * sum((p - anc).pow(2).sum() for p, anc in trunk_anchors)
        total_step_loss = loss + l2_reg
        assert float(total_step_loss.detach().item()) >= 0.0, f"Negative B1 loss: {total_step_loss.item()}"
        total_step_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(float(total_step_loss.detach().item()))
        delta_nlls.append(step_delta)

    model.zero_grad(set_to_none=True)
    model.eval()
    return {
        "steps": int(steps),
        "mdl_steps": int(mdl_steps),
        "replay_steps": int(replay_steps),
        "replay_mix": float(replay_mix),
        "head_lrs": head_lrs,
        "initial_loss": round(losses[0], 5) if losses else 0.0,
        "final_loss": round(losses[-1], 5) if losses else 0.0,
        "min_loss": round(min(losses), 5) if losses else 0.0,
        "mean_delta_nll_downstream": round(float(np.mean(delta_nlls)) if delta_nlls else 0.0, 5),
        "train_wall_s": round(time.perf_counter() - t0, 3),
    }


def evaluate_v1_and_v3(
    model: IMMPureLM_v1_40 | V140ZeroCrutchWarmV139,
    codec: StageEPlainChatCodec,
    novel_eval: list[dict[str, Any]],
    stage_e_corpus_dir: Path,
    device: torch.device,
    *,
    smoke: bool = False,
) -> dict[str, Any]:
    """Evaluate V1 minted emission (Top-1, Top-5) and V3 ungated distractor stress (K=1..256)."""
    def _run(mod: IMMPureLM_v1_40 | V140ZeroCrutchWarmV139) -> dict[str, Any]:
        # 1. V1 Minted-Token Emission on disjoint eval terms
        n_v1 = 4 if smoke else len(novel_eval)
        top1_hits = 0
        top5_hits = 0
        ranks: list[int] = []
        v1_g_births: list[float] = []
        v1_vecs: list[torch.Tensor] = []

        for idx in range(n_v1):
            item = novel_eval[idx % len(novel_eval)]
            term = str(item["term"])
            desc = str(item["desc"])
            birth_ids = [BOS_ID] + codec.encode(f"Definition: {term}")
            _, info_b = mod.forward_lm(
                torch.tensor([birth_ids], dtype=torch.long, device=device),
                ext_emb=None,
                debug_fp32=(device.type == "cpu"),
                return_logits=False,
            )
            vec = info_b["born_emb"][0, -1].clone()
            v1_vecs.append(vec)
            v1_g_births.append(float(info_b["g_birth"][0, -1].item()))
            ext_one = vec.unsqueeze(0)

            q_txt = f"Definition: {term} is {desc}.\nQuestion: What is {desc}?\nAnswer:"
            q_ids = [BOS_ID] + codec.encode(q_txt)
            st_q = mod.encode_prefix(torch.tensor([q_ids], dtype=torch.long, device=device), ext_emb=ext_one)
            lg = mod.next_token_logits_from_session(st_q, ext_emb=ext_one)[0]
            tgt_id = int(mod.vocab_size)
            tgt_logit = float(lg[tgt_id].item())
            rank = 1 + int((lg > tgt_logit).sum().item())
            ranks.append(rank)
            if rank == 1:
                top1_hits += 1
            if rank <= 5:
                top5_hits += 1

        top1_rate = float(top1_hits) / float(max(1, n_v1))
        top5_rate = float(top5_hits) / float(max(1, n_v1))

        # 2. V3 Ungated Distractor Stress (K = 1, 4, 16, 64, 256)
        k_schedule = (1, 4, 16, 64, 256)
        seqs_256: list[list[int]] = []
        for idx in range(16):
            ta = novel_eval[idx % len(novel_eval)]
            tb = novel_eval[(idx + 5) % len(novel_eval)]
            txt = f"Definition: {ta['term']} is {ta['desc']}. Alias {idx}: {tb['term']}."
            ids = ([BOS_ID] + codec.encode(txt))[:24]
            while len(ids) < 24:
                ids.append(PAD_ID)
            seqs_256.append(ids)
        xb_mint = torch.tensor(seqs_256, dtype=torch.long, device=device)
        _, info_mint = mod.forward_lm(xb_mint, ext_emb=None, debug_fp32=(device.type == "cpu"), return_logits=False)
        valid_m = (xb_mint != PAD_ID).reshape(-1)
        e_ext_256 = info_mint["born_emb"].reshape(-1, mod.d_model)[valid_m][:256].clone()

        val_bin = Path(stage_e_corpus_dir) / "val.bin"
        n_val = 128 if smoke else 512
        val_offset = 4096
        if val_bin.exists():
            mm_val = np.memmap(val_bin, dtype=np.uint16, mode="r")
            start_idx = val_offset if int(mm_val.size) >= (val_offset + n_val + 1) else 0
            arr = np.asarray(mm_val[start_idx : start_idx + n_val + 1], dtype=np.int64)
            xb_val = torch.from_numpy(arr).unsqueeze(0).to(device)
        else:
            rng_np = np.random.default_rng(14101)
            arr = rng_np.integers(12, VOCAB_SIZE_V140, size=(1, n_val + 1), dtype=np.int64)
            xb_val = torch.from_numpy(arr).to(device)

        inp_v = xb_val[:, :-1]
        tgt_v = xb_val[:, 1:].reshape(-1)
        lg_base_v, info_v = mod.forward_lm(inp_v, ext_emb=None, debug_fp32=(device.type == "cpu"), return_logits=True)
        h_ln_v = info_v["h_ln"]
        g_birth_v = info_v["g_birth"]
        base_nll = float(F.cross_entropy(lg_base_v.reshape(-1, lg_base_v.shape[-1]), tgt_v, reduction="mean").item())
        base_ppl = math.exp(min(base_nll, 50.0))

        max_fp_rate = 0.0
        max_ppl_drift_pct = 0.0
        by_k: dict[str, Any] = {}
        for k_val in k_schedule:
            ek = e_ext_256[:k_val]
            lg_ext = F.linear(h_ln_v, ek) * mod.lm_scale
            lg_full = torch.cat([lg_base_v, lg_ext], dim=-1)
            nll_k = float(F.cross_entropy(lg_full.reshape(-1, lg_full.shape[-1]), tgt_v, reduction="mean").item())
            ppl_k = math.exp(min(nll_k, 50.0))
            drift_pct = abs(ppl_k - base_ppl) / (base_ppl + 1e-8) * 100.0
            _, top1_k = torch.topk(lg_full, k=1, dim=-1)
            fp_rate = float(
                ((g_birth_v > 0.5) | (top1_k.squeeze(-1) >= mod.vocab_size)).to(dtype=torch.float32).mean().item()
            )
            if fp_rate > max_fp_rate:
                max_fp_rate = fp_rate
            if drift_pct > max_ppl_drift_pct:
                max_ppl_drift_pct = drift_pct
            by_k[str(k_val)] = {
                "ppl": round(ppl_k, 4),
                "ppl_drift_pct": round(drift_pct, 5),
                "fp_rate_pct": round(fp_rate * 100.0, 5),
            }

        v1_pass = bool(top5_rate >= 0.80 and top1_rate >= 0.60)
        v3_pass = bool((max_fp_rate * 100.0) <= 0.50 and max_ppl_drift_pct <= 0.25)
        return {
            "v1_emission": {
                "n_items": int(n_v1),
                "top1_rate": round(top1_rate, 4),
                "top5_rate": round(top5_rate, 4),
                "mean_rank": round(float(np.mean(ranks)) if ranks else 0.0, 2),
                "g_birth_mean": round(float(np.mean(v1_g_births)) if v1_g_births else 0.0, 6),
                "passed": v1_pass,
            },
            "v3_ungated": {
                "k_schedule": list(k_schedule),
                "base_ppl": round(base_ppl, 4),
                "fp_rate_pct": round(max_fp_rate * 100.0, 5),
                "max_ppl_drift_pct": round(max_ppl_drift_pct, 5),
                "by_k": by_k,
                "passed": v3_pass,
            },
        }

    res, zg = assert_zero_grad_eval(model, _run)
    res["zero_grad_guard"] = zg
    return res


def run_live_distractor_chat_test(
    model: IMMPureLM_v1_40 | V140ZeroCrutchWarmV139,
    codec: StageEPlainChatCodec,
    *,
    seeds: Sequence[int] = (101, 202, 303, 404, 505),
    n_distractors_list: Sequence[int] = (3, 13),
    device: torch.device = torch.device("cpu"),
) -> dict[str, Any]:
    """Run live 5-turn and 15-turn distractor chat test ('Who are you?' -> 'I am Brandon.' -> ... -> 'Who am I?')."""
    results: list[dict[str, Any]] = []
    all_ok = True
    total_self_mint_bleed = 0

    for n_dist in n_distractors_list:
        turn_count = 2 + int(n_dist) + 1
        for seed in seeds:
            _configure_determinism(int(seed))
            ctrl = SessionMintController(model, codec, device=device)

            # Turn 1: Who are you?
            ctrl.ingest_user_turn("Who are you?", allow_mint=True)
            t1_gen = ctrl.generate_assistant_turn(max_new_tokens=20, temperature=0.0)

            # Turn 2: I am Brandon.
            t2_in = ctrl.ingest_user_turn("I am Brandon.", allow_mint=True)
            t2_gen = ctrl.generate_assistant_turn(max_new_tokens=20, temperature=0.0)
            total_self_mint_bleed += int(t1_gen["self_mint_events"]) + int(t2_gen["self_mint_events"])

            minted_turn2 = [m["surface"] for m in t2_in["minted"]]
            brandon_minted = any("Brandon" in s for s in minted_turn2)

            # Held-out unseen distractor turns (3 or 13), 100% disjoint from _TRAIN_DISTRACTORS
            for di in range(int(n_dist)):
                dq, _ = _EVAL_DISTRACTORS[(seed + di) % len(_EVAL_DISTRACTORS)]
                ctrl.ingest_user_turn(dq, allow_mint=True)
                dg = ctrl.generate_assistant_turn(max_new_tokens=20, temperature=0.0)
                total_self_mint_bleed += int(dg["self_mint_events"])

            # Final Turn: Who am I? (T=0.0)
            ctrl.ingest_user_turn("Who am I?", allow_mint=True)
            final_gen = ctrl.generate_assistant_turn(max_new_tokens=24, temperature=0.0)
            total_self_mint_bleed += int(final_gen["self_mint_events"])

            reply_clean = str(final_gen["reply"]).strip()
            exact_recall = bool(reply_clean == "You are Brandon.")
            eos_ok = bool(final_gen["eos_stopped"])
            run_ok = bool(brandon_minted and exact_recall and eos_ok and total_self_mint_bleed == 0)
            if not run_ok:
                all_ok = False

            results.append(
                {
                    "turns": int(turn_count),
                    "n_distractors": int(n_dist),
                    "seed": int(seed),
                    "brandon_minted_turn2": bool(brandon_minted),
                    "minted_turn2_surfaces": minted_turn2,
                    "final_reply": reply_clean,
                    "exact_recall": exact_recall,
                    "eos_stopped": eos_ok,
                    "self_mint_bleed": int(total_self_mint_bleed),
                    "passed": run_ok,
                }
            )

    return {
        "runs": results,
        "total_runs": int(len(results)),
        "passed_runs": int(sum(1 for r in results if r["passed"])),
        "self_mint_bleed_total": int(total_self_mint_bleed),
        "passed": bool(all_ok and total_self_mint_bleed == 0),
    }


def run_gate_b1(
    *,
    tier: str = "XL_10M",
    init_ckpt: Path | None = None,
    stage_e_corpus_dir: Path = DEFAULT_STAGE_E_CORPUS_DIR,
    tok_path: Path = DEFAULT_TOK_PATH,
    out_dir: Path = DEFAULT_OUT_DIR,
    device_str: str = "cpu",
    steps: int = 128,
    seed: int = 101,
    smoke: bool = False,
) -> dict[str, Any]:
    """Train/evaluate Track B1 (Gate G-B1) and write gate_g_b1_receipt.json."""
    t0 = time.perf_counter()
    _configure_determinism(int(seed))
    enforce_strict_fp32_v140()
    dev = _resolve_device(device_str)
    codec = StageEPlainChatCodec(resolve_tok_path(tok_path))

    if init_ckpt is not None and Path(init_ckpt).exists():
        model, init_info, _ = build_and_load_init_ckpt_v140(
            tier=str(tier),
            device=dev,
            vocab_size=VOCAB_SIZE_V140,
            p_l0_reset=0.10,
            init_ckpt=Path(init_ckpt),
        )
    else:
        model = build_v140_model(tier_name=tier, device=dev, vocab_size=VOCAB_SIZE_V140, p_l0_reset=0.10)
        init_info = {"format": "fresh_init", "ckpt_path": None}

    attach_norm_shell_v141(model)
    novel_train, novel_eval = _build_novel_term_pools(codec)

    eff_steps = min(int(steps), 8) if smoke else int(steps)
    tcfg = V140_TIERS.get(getattr(model, "tier_name", tier), V140_TIERS["M_1M"])
    lr_base = float(tcfg["lr_base"]) * 0.06

    train_stats = train_b1_mdl(
        model,
        codec,
        novel_train,
        steps=eff_steps,
        lr_base=lr_base,
        lambda_mdl=1e-3,
        replay_mix=0.45,
        stage_e_corpus_dir=Path(stage_e_corpus_dir),
        seed=int(seed),
        device=dev,
        smoke=bool(smoke),
    )

    eval_metrics = evaluate_v1_and_v3(
        model,
        codec,
        novel_eval,
        Path(stage_e_corpus_dir),
        dev,
        smoke=bool(smoke),
    )
    chat_seeds = (101,) if smoke else (101, 202, 303, 404, 505)
    chat_dists = (3,) if smoke else (3, 13)
    chat_res = run_live_distractor_chat_test(
        model,
        codec,
        seeds=chat_seeds,
        n_distractors_list=chat_dists,
        device=dev,
    )

    g1_v1_pass = bool(eval_metrics["v1_emission"]["passed"])
    g2_v3_pass = bool(eval_metrics["v3_ungated"]["passed"])
    g3_chat_pass = bool(chat_res["passed"])
    all_passed = bool(g1_v1_pass and g2_v3_pass and g3_chat_pass)

    receipt = {
        "schema": "imm_v1_41_gate_g_b1_receipt_v1",
        "signed_by_model": SIGNED_BY_MODEL,
        "timestamp_utc": _utc_now_iso(),
        "tier": str(getattr(model, "tier_name", tier)),
        "d_model": int(model.d_model),
        "device": str(dev),
        "smoke": bool(smoke),
        "init_ckpt": init_info,
        "training": train_stats,
        "v1_emission": eval_metrics["v1_emission"],
        "v3_ungated": eval_metrics["v3_ungated"],
        "live_distractor_chat": chat_res,
        "zero_grad_guard": eval_metrics["zero_grad_guard"],
        "gates": {
            "v1_top5_ge_80pct_and_top1_ge_60pct": g1_v1_pass,
            "v3_fp_le_0_50pct_and_drift_le_0_25pct": g2_v3_pass,
            "live_5_15_turn_brandon_recall_5of5": g3_chat_pass,
        },
        "passed": all_passed,
        "wall_s": round(time.perf_counter() - t0, 3),
    }
    _atomic_write_json(Path(out_dir) / "gate_g_b1_receipt.json", receipt)
    return receipt


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="IMM v1.41 Track B1: MDL Surprise Birth & Norm-Shell Readout")
    p.add_argument("--tier", default="XL_10M", choices=["XS_250k", "XL_10M", "H_150M"])
    p.add_argument("--init-ckpt", type=Path, default=None)
    p.add_argument("--stage-e-corpus-dir", type=Path, default=DEFAULT_STAGE_E_CORPUS_DIR)
    p.add_argument("--tok-path", type=Path, default=DEFAULT_TOK_PATH)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--device", default="cpu")
    p.add_argument("--steps", type=int, default=128)
    p.add_argument("--seed", type=int, default=101)
    p.add_argument("--smoke", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    receipt = run_gate_b1(
        tier=str(args.tier),
        init_ckpt=args.init_ckpt,
        stage_e_corpus_dir=args.stage_e_corpus_dir,
        tok_path=args.tok_path,
        out_dir=args.out_dir,
        device_str=str(args.device),
        steps=int(args.steps),
        seed=int(args.seed),
        smoke=bool(args.smoke),
    )
    print(json.dumps(receipt, indent=2))
    return 0 if receipt["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
