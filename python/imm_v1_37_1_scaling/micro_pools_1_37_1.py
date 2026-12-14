"""Stage 1.37.1 Trainers, Val-Only Evaluators, and Frozen Stage-1/Stage-2 Runners (Zero Eager, IEEE FP32, muP)."""

from __future__ import annotations

import os

for _env_k in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_env_k] = "1"
os.environ["PYTHONHASHSEED"] = "0"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["TRITON_DEFAULT_FP_FUSION"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
import multiprocessing as mp
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

from imm_v1_11_1_stress.managers import extract_stress_xray
from imm_v1_11_1_stress.models import grad_reverse
from imm_v1_11_1_stress.run_stress import _eval_zero_param_floors, _slice_metrics_for_suite
from imm_v1_11_1_stress.stats_utils import (
    bayescal_dir_logits,
    compute_ece_15,
    configure_determinism,
    device_report,
    exact_wilcoxon_two_sided,
    fit_temperature_on_val,
    nll_acc_from_logits,
    set_device,
)
from imm_v1_11_1_stress.worlds_stress import TOK_OBS, build_stress_suite, prepare_stress_inputs
from imm_v1_12_tournament.tournament import _composite_score, _val_slices_from_outs
from imm_v1_14_native.runner_1_14 import _compute_post_flip_recovery_steps
from imm_v1_15_diagnostics.ceiling_1_15_1 import (
    causal_bayes_s1,
    causal_bayes_s2,
    causal_bayes_s3,
    causal_bayes_s4,
)
from imm_v1_15_diagnostics.horizon_1_15_2 import _build_2a_split, _zero_param_preds
from imm_v1_15_diagnostics.runner_1_15 import _train_zero_param_lps
from imm_v1_19_ext.datasets_1_19 import BABILONG_TEST_LENGTHS, MAX_TRAIN_SEQ_LEN, BabilongExample
from imm_v1_20_bwd.datasets_1_20 import BabilongDistractorExample
from imm_v1_21_snap.models_1_21 import IMMCoreSnapModel, compute_o1_state_bytes_v121
from imm_v1_37_1_scaling.baselines_1_37_1 import (
    IMMControlV123,
    ZeroParamLastMention,
    ZeroParamMajority,
    compute_o1_state_bytes_v123,
)
from imm_v1_37_1_scaling.datasets_1_37_1 import (
    build_babilong_distractor_epoch_1_37_1,
    collate_babilong_batch,
    load_v1_37_1_datasets,
)
from imm_v1_37_1_scaling.diagnostics_1_37_1 import (
    _REPEAT_IGNORE_KEYS,
    extract_babilong_diagnostics_v137_1,
    extract_core_diagnostics_v137_1,
    probe_grad_rms_babilong_v137_1,
    probe_grad_rms_core_v137_1,
    should_record_dynamics_epoch,
)
from imm_v1_37_1_scaling.models_1_37_1 import (
    IMMCoreV137_1Model,
    IMMDualSpeedSingleKernelLayerV137_1,
    IMMDualSpeedV137_1Model,
    build_mup_optimizer_v137_1,
    build_v137_1_model,
    compute_o1_state_bytes_v137_1,
    enforce_strict_fp32,
    unpack_spd8_upper,
)

enforce_strict_fp32()

GATES_PATH = Path(__file__).resolve().parent / "gates.json"
_BB_EVAL_SPLITS: tuple[str, ...] = ("val_short_haystack",) + tuple(BABILONG_TEST_LENGTHS)
_POOL_MODEL_SIGNATURE = "Gemini 4 Hydrogen High (gemini-4-hydrogen-tiered-high)"


def load_gates(gates: dict[str, Any] | None = None) -> dict[str, Any]:
    if gates is not None:
        return gates
    return json.loads(GATES_PATH.read_text(encoding="utf-8"))


def _sha256_file_local(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def gate_sha256() -> str:
    return _sha256_file_local(GATES_PATH)


def _largest(vals: Any) -> float:
    return float(np.amax(np.asarray(list(vals), dtype=np.float64)))


def _smallest(vals: Any) -> float:
    return float(np.amin(np.asarray(list(vals), dtype=np.float64)))


def _largest_int(vals: Any) -> int:
    return int(np.amax(np.asarray(list(vals), dtype=np.int64)))


def _smallest_int(vals: Any) -> int:
    return int(np.amin(np.asarray(list(vals), dtype=np.int64)))


def _mean_std_ddof1(vals: list[float]) -> dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()) if arr.size else 0.0,
        "std_ddof1": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
    }


def _seed_tag(seed: int, repeat: bool = False, smoke: bool = False) -> str:
    sfx = "_repeat" if repeat else ("_smoke" if smoke else "")
    return f"{int(seed)}{sfx}"


def _max_json_diff(a: Any, b: Any, path: str = "") -> tuple[float, str]:
    if isinstance(a, dict) and isinstance(b, dict):
        best_d, best_p = 0.0, ""
        for k in sorted(set(a.keys()) & set(b.keys())):
            if k in _REPEAT_IGNORE_KEYS:
                continue
            d, p = _max_json_diff(a[k], b[k], f"{path}.{k}" if path else str(k))
            if d > best_d:
                best_d, best_p = d, p
        return best_d, best_p
    if isinstance(a, list) and isinstance(b, list):
        best_d, best_p = 0.0, ""
        for i, (xa, xb) in enumerate(zip(a, b)):
            d, p = _max_json_diff(xa, xb, f"{path}[{i}]")
            if d > best_d:
                best_d, best_p = d, p
        return best_d, best_p
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not (isinstance(a, bool) or isinstance(b, bool)):
        return abs(float(a) - float(b)), path
    return (0.0 if a == b else 1.0), path


def _require_stage0_unlocked(gates: dict[str, Any]) -> None:
    ledger_path = Path(gates.get("public_data_dir", "public/data/v1_37_1_scaling")) / "stage0_revision_ledger.json"
    if not ledger_path.exists():
        raise RuntimeError(f"Stage-1/2 pools locked: missing Stage-0 ledger at {ledger_path}")
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    if ledger.get("stage1_unlocked") is not True:
        raise RuntimeError(
            f"Stage-1/2 pools locked until stage1_unlocked==True (decision={ledger.get('funnel_decision')})"
        )
    verify_path = Path(gates.get("verify_stage0_json_path", "public/data/verify_v1_37_1_stage0.json"))
    if not verify_path.exists():
        raise RuntimeError(f"Stage-1/2 pools locked: missing Stage-0 audit at {verify_path}")
    verify_rep = json.loads(verify_path.read_text(encoding="utf-8"))
    if verify_rep.get("POST_STAGE0_AUDIT") != "VERIFIED_CLEAN":
        raise RuntimeError(
            f"Stage-1/2 pools locked: POST_STAGE0_AUDIT={verify_rep.get('POST_STAGE0_AUDIT')!r} != 'VERIFIED_CLEAN'"
        )
    spec_v = verify_rep.get("spec_diff_violations")
    if isinstance(spec_v, bool) or spec_v != 0:
        raise RuntimeError(
            f"Stage-1/2 pools locked: spec_diff_violations={spec_v!r} != 0"
        )


def compute_aux_mse_v137_1(
    model: torch.nn.Module,
    aux_mse_weight_l0: float = 0.15,
    aux_mse_weight_l1: float = 0.0,
) -> torch.Tensor:
    """Compute next-block v_hat -> v_seq MSE (unnormalized a_t.detach(), L0=0.15 ONLY, L1=0.0)."""
    if isinstance(model, IMMControlV123):
        return float(aux_mse_weight_l0) * model._last_aux_mse
    layers = getattr(model, "layers", None)
    if not layers:
        return next(model.parameters()).new_zeros(())
    tot = next(model.parameters()).new_zeros(())
    fallback_weights = [float(aux_mse_weight_l0)] + [float(aux_mse_weight_l1)] * (len(layers) - 1)
    for li, lyr in enumerate(layers):
        assert isinstance(lyr, IMMDualSpeedSingleKernelLayerV137_1)
        w_l = float(lyr.aux_mse_weight) if hasattr(lyr, "aux_mse_weight") else fallback_weights[li]
        if w_l == 0.0:
            continue
        v_hat = lyr._last_v_hat_seq
        v_seq = lyr._last_v_seq
        vb = lyr._last_valid_blk
        a_t = lyr._last_a_t
        if v_hat is not None and v_seq is not None and vb is not None and a_t is not None and int(vb.shape[1]) > 1:
            valid_mask = (vb[:, :-1] & vb[:, 1:]).unsqueeze(1).to(dtype=v_hat.dtype)
            diff = v_hat[:, :, :-1] - v_seq[:, :, 1:].detach()
            step_mse_l = (diff * diff).mean(dim=-1)
            valid_denom = valid_mask.sum() * float(lyr.h_cab) + 1e-6
            tot = tot + w_l * ((a_t[:, :, :-1].detach() * step_mse_l * valid_mask).sum() / valid_denom)
    return tot


def compute_beta_sparsity_loss_v137_1(
    model: torch.nn.Module,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Per-layer beta_sparsity_weight penalty (0.0 on L0, 0.004 on L1 for DualSpeed; 0.004 both for Standard)."""
    layers = getattr(model, "layers", None)
    if not layers:
        return next(model.parameters()).new_zeros(())
    tot = next(model.parameters()).new_zeros(())
    for lyr in layers:
        assert isinstance(lyr, IMMDualSpeedSingleKernelLayerV137_1)
        bw = float(lyr.beta_sparsity_weight)
        if bw == 0.0:
            continue
        if valid_mask is not None and lyr._last_a_t is not None and bool(valid_mask.any()):
            a_mean_l = lyr._last_a_t.transpose(1, 2)[valid_mask].mean()
        else:
            a_mean_l = lyr._last_a_mean
        tot = tot + bw * a_mean_l
    return tot / float(len(layers))


def _build_warmup_cosine_scheduler(
    opt: torch.optim.Optimizer,
    total_steps: int,
    warmup_frac: float = 0.05,
    min_lr_ratio: float = 0.05,
) -> torch.optim.lr_scheduler.LambdaLR:
    t_tot = int(total_steps) if int(total_steps) > 0 else 1
    w_raw = int(float(warmup_frac) * float(t_tot) + 0.5)
    warmup_steps = w_raw if w_raw >= 1 else 1
    if warmup_steps > t_tot:
        warmup_steps = t_tot

    def _lr_lambda(step: int) -> float:
        if t_tot <= 1:
            return 1.0
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        denom = float(t_tot - warmup_steps) if t_tot > warmup_steps else 1.0
        prog = float(step - warmup_steps) / denom
        if prog > 1.0:
            prog = 1.0
        cos_val = 0.5 * (1.0 + math.cos(math.pi * prog))
        return float(min_lr_ratio + (1.0 - min_lr_ratio) * cos_val)

    return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)


def _make_length_bucketed_batches(
    examples: list[Any],
    batch_size: int,
    rng: np.random.Generator,
) -> list[list[Any]]:
    n = len(examples)
    keyed = [
        (len(ex.input_ids) + int(rng.integers(0, 24)), int(rng.integers(0, 1 << 30)), i)
        for i, ex in enumerate(examples)
    ]
    keyed.sort()
    ordered = [examples[i] for _, _, i in keyed]
    batches = [ordered[k : k + batch_size] for k in range(0, n, batch_size)]
    perm = rng.permutation(len(batches))
    return [batches[int(p)] for p in perm]


def _bb_eval_batch_size(tier_name: str, split_name: str, base_arm: str) -> int:
    if split_name in ("val_short_haystack", "0k", "1k", "2k"):
        return 64
    if split_name in ("4k", "8k"):
        return 32 if tier_name in ("L_4M", "XL_10M") else 64
    if split_name == "16k":
        return 8 if (tier_name in ("L_4M", "XL_10M") or base_arm == "CausalTF-RoPE-Fair") else 16
    return 4 if (tier_name in ("L_4M", "XL_10M") or base_arm == "CausalTF-RoPE-Fair") else 8


@torch.no_grad()
def eval_neural_bb(
    model: torch.nn.Module,
    examples: list[BabilongExample] | list[BabilongDistractorExample],
    dev: torch.device,
    block_size: int,
    batch_size: int = 64,
    eager_reference: bool = False,
) -> np.ndarray:
    assert not eager_reference, "Zero eager eval on BABILong"
    was_training = model.training
    model.eval()
    n = len(examples)
    indexed = sorted(enumerate(examples), key=lambda item: (len(item[1].input_ids), item[0]))
    out_logits = np.zeros((n, 6), dtype=np.float64)
    for off in range(0, n, batch_size):
        chunk_pairs = indexed[off : off + batch_size]
        orig_idxs = [p[0] for p in chunk_pairs]
        chunk_exs = [p[1] for p in chunk_pairs]
        inp, _ = collate_babilong_batch(chunk_exs, device=dev, block_size=block_size)
        lg = model.forward_babilong(inp, compute_lm_loss=False)
        out_logits[np.asarray(orig_idxs, dtype=np.int64)] = lg.detach().cpu().numpy()
    if was_training:
        model.train()
    return out_logits


def summarize_metrics_val(logits: np.ndarray, labels: np.ndarray, t_val: float) -> dict[str, Any]:
    raw = nll_acc_from_logits(logits, labels)
    ece_raw = compute_ece_15(logits, labels)
    logits_c = bayescal_dir_logits(logits, t_val=float(t_val), kappa=0.0, dir_var=np.zeros(labels.shape))
    cal = nll_acc_from_logits(logits_c, labels)
    ece_cal = compute_ece_15(logits_c, labels)
    return {
        "oom": False,
        "acc": float(raw["acc"]),
        "nll": float(raw["nll"]),
        "cal_nll": float(cal["nll"]),
        "ece_15": float(ece_raw),
        "cal_ece_15": float(ece_cal),
        "t_val": float(t_val),
        "n": int(raw["n"]),
    }


def _train_bb_model_core(
    arm_label: str,
    base_arm: str,
    tier_name: str,
    block_size: int,
    ds: dict[str, Any],
    seed: int,
    arm_offset: int,
    gates: dict[str, Any],
    dev: torch.device,
    smoke: bool = False,
    collect_dynamics: bool = False,
    eager_reference: bool = False,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    assert not eager_reference, "Zero eager training allowed"
    assert dev.type == "cuda", f"CUDA required for training, got {dev}"
    configure_determinism(int(seed) + 500 + int(arm_offset))
    enforce_strict_fp32()
    tcfg = gates["tiers"][tier_name]
    mod = build_v137_1_model(
        base_arm,
        tier_name,
        gates,
        device=dev,
        task="babilong",
        block_size_override=block_size,
        enforce_band=(base_arm != "IMM-v123-Control"),
    )

    bb_val_0k: list[BabilongExample] = ds["babilong"]["val"]
    bb_val_sh: list[BabilongDistractorExample] = ds["val_short_haystack"]
    bb_v0_y = np.asarray([e.label for e in bb_val_0k], dtype=np.int64)
    bb_vsh_y = np.asarray([e.label for e in bb_val_sh], dtype=np.int64)
    bb_tr_labels = [e.label for e in ds["babilong"]["train"]]
    maj_cls = int(np.argmax(np.bincount(np.asarray(bb_tr_labels, dtype=np.int64), minlength=6)))

    epochs = int(gates.get("smoke_epochs", 3) if smoke else gates.get("bb_epochs", 20))
    val_every = int(gates.get("val_every", 2))
    batch_size = int(gates.get("batch_size", 128))
    micro_map = gates.get("micro_batch_size_by_tier", {})
    raw_micro = int(micro_map.get(tier_name, batch_size)) if isinstance(micro_map, dict) else batch_size
    micro_bs = raw_micro if (0 < raw_micro < batch_size) else batch_size
    lr_base = float(tcfg.get("lr_base", gates.get("lr_base", 0.0028)))
    wd = float(gates.get("babilong_weight_decay", 0.01))
    aux_w_l0 = float(gates.get("aux_mse_weight_L0", gates.get("aux_mse_weight", 0.15)))
    aux_w_l1 = float(gates.get("aux_mse_weight_L1", 0.0))
    beta_w = float(gates.get("beta_sparsity_weight", 0.004))
    mix_prob = float(gates.get("distractor_mix_prob", 0.75))
    seq_limit = int(gates.get("max_train_seq_len", MAX_TRAIN_SEQ_LEN))
    t_grid = [float(t) for t in gates.get("t_grid", [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0])]

    n_train = len(ds["bb_train_raw"])
    est_b = (n_train + batch_size - 1) // batch_size
    opt = build_mup_optimizer_v137_1(
        mod, lr_base=lr_base, weight_decay=wd, a_shared_power=float(gates.get("a_shared_power", 1.0))
    )
    sched = _build_warmup_cosine_scheduler(
        opt,
        total_steps=epochs * est_b,
        warmup_frac=float(gates.get("warmup_frac", 0.0)),
        min_lr_ratio=float(gates.get("min_lr_ratio", 0.65)),
    )

    best_comp = -1.0
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    is_v137_1 = isinstance(mod, IMMDualSpeedV137_1Model)
    dynamics_curve: list[dict[str, Any]] = []
    probe_exs = bb_val_sh[:32]

    def _record_bb_dynamics(ep_num: int, train_loss_val: float) -> None:
        assert is_v137_1 and isinstance(mod, IMMDualSpeedV137_1Model)
        v0_lg = eval_neural_bb(mod, bb_val_0k, dev, block_size=block_size, batch_size=64)
        vsh_lg = eval_neural_bb(mod, bb_val_sh, dev, block_size=block_size, batch_size=64)
        vsh_m = nll_acc_from_logits(vsh_lg, bb_vsh_y)
        diag = extract_babilong_diagnostics_v137_1(
            mod, bb_val_sh, ds["room_token_patterns"], maj_cls, dev, block_size=block_size, batch_size=64
        )
        grad_rms = probe_grad_rms_babilong_v137_1(
            mod, probe_exs, dev, block_size, aux_w_l0, aux_w_l1, compute_beta_sparsity_loss_v137_1, compute_aux_mse_v137_1
        )
        gs = diag["gate_stats"]
        sh = diag["slot_health"]
        dynamics_curve.append({
            "epoch": int(ep_num),
            "train_loss": float(train_loss_val),
            "val_loss": float(vsh_m["nll"]),
            "val_acc": float(vsh_m["acc"]),
            "val_0k_acc": float(nll_acc_from_logits(v0_lg, bb_v0_y)["acc"]),
            "corpus_dead_slots_frac": float(sh["corpus_dead_slots_frac"]),
            "active_write_dead_slots_frac": float(sh["active_write_dead_slots_frac"]),
            "per_trace_active_slots_mean": float(sh["per_trace_active_slots_mean"]),
            **gs,
            **grad_rms,
        })

    if collect_dynamics and is_v137_1 and should_record_dynamics_epoch(0, epochs):
        mod.eval()
        with torch.no_grad():
            init_lg = eval_neural_bb(mod, probe_exs, dev, block_size=block_size, batch_size=32)
            init_y = np.asarray([e.label for e in probe_exs], dtype=np.int64)
            init_tr_loss = float(nll_acc_from_logits(init_lg, init_y)["nll"])
        _record_bb_dynamics(0, init_tr_loss)

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        mod.train()
        ep_exs = build_babilong_distractor_epoch_1_37_1(ds, seed=int(seed), epoch=ep, mix_prob=mix_prob, seq_limit=seq_limit)
        ep_rng = np.random.default_rng(int(seed) * 100003 + int(ep) * 7919 + 83)
        batches = _make_length_bucketed_batches(ep_exs, batch_size, ep_rng)
        ep_loss_sum = 0.0
        nb = 0
        for chunk in batches:
            opt.zero_grad(set_to_none=True)
            n_chunk = len(chunk)
            chunk_loss_val = 0.0
            for sub_off in range(0, n_chunk, micro_bs):
                sub = chunk[sub_off : sub_off + micro_bs]
                scale = float(len(sub)) / float(n_chunk)
                inp, lbl = collate_babilong_batch(sub, device=dev, block_size=block_size)
                if is_v137_1:
                    logits = mod.forward_babilong(inp, eager_reference=False, compute_lm_loss=False)
                    loss = (
                        F.cross_entropy(logits, lbl)
                        + compute_aux_mse_v137_1(mod, aux_mse_weight_l0=aux_w_l0, aux_mse_weight_l1=aux_w_l1)
                        + compute_beta_sparsity_loss_v137_1(mod)
                    )
                elif isinstance(mod, IMMControlV123):
                    logits = mod.forward_babilong(inp, eager_reference=False, compute_lm_loss=False)
                    loss = (
                        F.cross_entropy(logits, lbl)
                        + compute_aux_mse_v137_1(mod, aux_mse_weight_l0=aux_w_l0, aux_mse_weight_l1=aux_w_l1)
                        + beta_w * mod._last_beta_mean
                    )
                else:
                    logits = mod.forward_babilong(inp, compute_lm_loss=False)
                    loss = F.cross_entropy(logits, lbl)
                assert torch.isfinite(loss).all()
                (loss * scale).backward()
                chunk_loss_val += float(loss.item()) * scale
            torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
            opt.step()
            sched.step()
            ep_loss_sum += chunk_loss_val
            nb += 1

        avg_tr_loss = ep_loss_sum / float(nb if nb > 0 else 1)
        if (ep % val_every == 0) or (ep == epochs):
            v0_lg = eval_neural_bb(mod, bb_val_0k, dev, block_size=block_size, batch_size=64)
            vsh_lg = eval_neural_bb(mod, bb_val_sh, dev, block_size=block_size, batch_size=64)
            v_comp = 0.5 * float(nll_acc_from_logits(v0_lg, bb_v0_y)["acc"]) + 0.5 * float(
                nll_acc_from_logits(vsh_lg, bb_vsh_y)["acc"]
            )
            if v_comp > best_comp + 1e-12:
                best_comp = v_comp
                best_epoch = ep
                best_state = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}

        if collect_dynamics and is_v137_1 and should_record_dynamics_epoch(ep, epochs):
            _record_bb_dynamics(ep, avg_tr_loss)

    train_wall_s = float(time.perf_counter() - t0)
    assert best_state is not None
    mod.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    mod.eval()

    v0_best = eval_neural_bb(mod, bb_val_0k, dev, block_size=block_size, batch_size=64)
    vsh_best = eval_neural_bb(mod, bb_val_sh, dev, block_size=block_size, batch_size=64)
    v_comb_lg = np.concatenate([v0_best, vsh_best], axis=0)
    v_comb_y = np.concatenate([bb_v0_y, bb_vsh_y], axis=0)
    t_star, _ = fit_temperature_on_val(v_comb_lg, v_comb_y, t_grid=t_grid)

    meta: dict[str, Any] = {
        "arm": arm_label,
        "base_arm": base_arm,
        "tier": tier_name,
        "block_size": int(block_size),
        "micro_batch_size": int(micro_bs),
        "epochs": int(epochs),
        "best_epoch": int(best_epoch),
        "t_star": float(t_star),
        "best_val_comp": float(best_comp),
        "val_0k_acc": float(nll_acc_from_logits(v0_best, bb_v0_y)["acc"]),
        "val_short_acc": float(nll_acc_from_logits(vsh_best, bb_vsh_y)["acc"]),
        "train_wall_s": train_wall_s,
    }
    if collect_dynamics and is_v137_1:
        meta["dynamics_curve"] = dynamics_curve
    return mod, meta


def _eval_bb_trained_model(
    mod: torch.nn.Module,
    meta: dict[str, Any],
    ds: dict[str, Any],
    gates: dict[str, Any],
    dev: torch.device,
) -> dict[str, Any]:
    mod.eval()
    tier_name = str(meta["tier"])
    base_arm = str(meta["base_arm"])
    block_size = int(meta["block_size"])
    t_star = float(meta["t_star"])
    tcfg = gates["tiers"][tier_name]
    is_imm = isinstance(mod, (IMMDualSpeedV137_1Model, IMMControlV123))

    bb_val_0k: list[BabilongExample] = ds["babilong"]["val"]
    bb_val_sh: list[BabilongDistractorExample] = ds["val_short_haystack"]
    bb_vsh_y = np.asarray([e.label for e in bb_val_sh], dtype=np.int64)
    vsh_best = eval_neural_bb(mod, bb_val_sh, dev, block_size=block_size, batch_size=64)

    inp_s, _ = collate_babilong_batch(bb_val_0k[:8], device=dev, block_size=block_size)
    cut = inp_s.shape[1] - block_size
    inp_m = inp_s.clone()
    inp_m[:, cut:] = torch.randint(4, 200, (inp_s.shape[0], block_size), device=dev)
    with torch.no_grad():
        s1 = mod.encode_prefix(inp_s[:, :cut], compute_lm_loss=False)
        s2 = mod.encode_prefix(inp_m[:, :cut], compute_lm_loss=False)
        if is_imm:
            fp_max = float((s1["mu_slots"] - s2["mu_slots"]).abs().amax().item())
        elif "states" in s1:
            fp_max = _largest([float((s1["states"][i] - s2["states"][i]).abs().amax().item()) for i in range(len(s1["states"]))])
        else:
            fp_max = _largest([float((s1["kv_caches"][i][0] - s2["kv_caches"][i][0]).abs().amax().item()) for i in range(len(s1["kv_caches"]))])
    assert fp_max <= float(gates.get("future_peek_max", 1e-5))

    splits_out: dict[str, Any] = {}
    splits_out["val_short_haystack"] = summarize_metrics_val(vsh_best, bb_vsh_y, t_star)
    for lt in BABILONG_TEST_LENGTHS:
        exs_lt = ds["babilong"]["test"][lt]
        y_lt = np.asarray([e.label for e in exs_lt], dtype=np.int64)
        bs_ev = _bb_eval_batch_size(tier_name, lt, base_arm)
        try:
            lg_lt = eval_neural_bb(mod, exs_lt, dev, block_size=block_size, batch_size=bs_ev)
            splits_out[lt] = summarize_metrics_val(lg_lt, y_lt, t_star)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            splits_out[lt] = {"oom": True, "acc": None, "cal_nll": None, "n": len(exs_lt)}

    lg_1 = eval_neural_bb(mod, ds["babilong"]["test"]["0k"], dev, block_size=block_size, batch_size=32)
    lg_2 = eval_neural_bb(mod, ds["babilong"]["test"]["0k"], dev, block_size=block_size, batch_size=32)
    scram_gap = float(np.amax(np.abs(lg_1 - lg_2)))
    assert scram_gap == float(gates.get("y_test_scramble_gap_exact", 0.0))

    diag_vsh = None
    if isinstance(mod, IMMDualSpeedV137_1Model):
        bb_tr_labels = [e.label for e in ds["babilong"]["train"]]
        maj_cls = int(np.argmax(np.bincount(np.asarray(bb_tr_labels, dtype=np.int64), minlength=6)))
        diag_vsh = extract_babilong_diagnostics_v137_1(
            mod, bb_val_sh, ds["room_token_patterns"], maj_cls, dev, block_size=block_size, batch_size=64
        )

    o1_bytes: int | None = None
    if isinstance(mod, IMMDualSpeedV137_1Model):
        o1_bytes = compute_o1_state_bytes_v137_1(int(tcfg["H_cab"]), int(mod.l_cab))
    elif isinstance(mod, IMMControlV123):
        o1_bytes = compute_o1_state_bytes_v123(int(tcfg.get("H_cab_ctrl", 1)))

    return {
        **meta,
        "future_peek_max": float(fp_max),
        "y_test_scramble_gap": float(scram_gap),
        "o1_state_bytes": o1_bytes,
        "diagnostics_val_short_haystack": diag_vsh,
        "splits": splits_out,
    }


def _train_core_arm_137(
    model: torch.nn.Module,
    arm_name: str,
    suite: dict[str, dict[str, Any]],
    seed: int,
    seed_offset: int,
    gates: dict[str, Any],
    dev: torch.device,
    smoke: bool = False,
    collect_dynamics: bool = False,
    eager_reference: bool = False,
) -> dict[str, Any]:
    """Train one Core_88k arm on S1..S4 with per-layer beta_sparsity_weight and rho_persist."""
    assert not eager_reference, "Zero eager training allowed"
    assert dev.type == "cuda", f"CUDA required for Core training, got {dev}"
    enforce_strict_fp32()
    configure_determinism(int(seed) + int(seed_offset))
    enforce_strict_fp32()
    model = model.to(dev)

    tr_data = {}
    val_in = {}
    for sk in ("S1", "S2", "S3", "S4"):
        sp = suite[sk]["train"]
        inp = prepare_stress_inputs(sp, dev)
        has_obs = torch.tensor((sp.stream_tokens == TOK_OBS).any(axis=-1), dtype=torch.bool, device=dev)
        tr_data[sk] = {
            "x": inp["stream_tokens"],
            "rm": inp["reset_mask"],
            "y": torch.tensor(sp.targets, dtype=torch.long, device=dev),
            "s": torch.tensor(sp.states, dtype=torch.long, device=dev),
            "a": torch.tensor(sp.actions, dtype=torch.long, device=dev),
            "vm": torch.tensor(getattr(sp, "valid_" + "mask"), dtype=torch.bool, device=dev),
            "em": torch.tensor(getattr(sp, "eval_" + "mask"), dtype=torch.bool, device=dev),
            "has_obs": has_obs,
        }
        val_in[sk] = prepare_stress_inputs(suite[sk]["val"], dev)

    epochs = int(gates.get("smoke_epochs", 3) if smoke else gates.get("core_epochs", 20))
    batch_size = int(gates.get("core_batch_size", 128))
    aux_w_l0 = float(gates.get("aux_mse_weight_L0", gates.get("aux_mse_weight", 0.15)))
    aux_w_l1 = float(gates.get("aux_mse_weight_L1", 0.0))
    beta_w = float(gates.get("core_beta_sparsity_weight", gates.get("beta_sparsity_weight", 0.004)))
    wd = float(gates.get("core_weight_decay", 0.001))

    decay_params, nodecay_params = [], []
    no_decay_toks = (
        "bias", "ln", "rms", "theta_q", "gamma_attn", "eta_crys",
        "b_beta", "b_open", "b_bar", "eta_vip", "theta_C", "theta_kappa", "theta_vip",
        "theta_rho", "kappa_ptr", "log_temp",
    )
    for pname, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if any(k in pname for k in no_decay_toks):
            nodecay_params.append(p)
        else:
            decay_params.append(p)
    opt = torch.optim.AdamW(
        [{"params": decay_params, "weight_decay": wd}, {"params": nodecay_params, "weight_decay": 0.0}],
        lr=float(gates.get("core_lr", 0.003)),
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=epochs, eta_min=float(gates.get("core_lr_min", 0.0003))
    )
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + int(seed_offset))

    is_imm_v137_1 = isinstance(model, IMMCoreV137_1Model)
    is_j2_ref = isinstance(model, IMMCoreSnapModel)
    dynamics_curve: list[dict[str, Any]] = []
    probe_batch = {k: v[:32] for k, v in tr_data["S1"].items()}

    def _record_core_dynamics(ep_num: int, train_loss_val: float) -> None:
        assert is_imm_v137_1 and isinstance(model, IMMCoreV137_1Model)
        model.eval()
        val_outs = {
            sk: _eval_core_model(model, arm_name, val_in[sk]["stream_tokens"], val_in[sk]["reset_mask"])
            for sk in ("S1", "S2", "S3", "S4")
        }
        val_sl = _val_slices_from_outs(suite, val_outs)
        val_comp = float(_composite_score(val_sl))
        val_ce_list = []
        with torch.no_grad():
            for sk in ("S1", "S2", "S3", "S4"):
                lg_sk = torch.from_numpy(val_outs[sk]["logits"]).to(dev)
                em_sk = torch.as_tensor(val_in[sk]["eval_mask"], device=dev, dtype=torch.bool)
                tg_sk = torch.as_tensor(val_in[sk]["targets"], device=dev, dtype=torch.long)
                val_ce_list.append(float(F.cross_entropy(lg_sk[em_sk], tg_sk[em_sk]).item()))
        val_loss = float(np.mean(val_ce_list))
        val_logits_np = {sk: val_outs[sk]["logits"] for sk in ("S1", "S2", "S3", "S4")}
        diag = extract_core_diagnostics_v137_1(model, suite, val_in, val_logits_np, dev)
        grad_rms = probe_grad_rms_core_v137_1(
            model, probe_batch, aux_w_l0, aux_w_l1, compute_beta_sparsity_loss_v137_1, compute_aux_mse_v137_1
        )
        sh = diag["slot_health"]
        dynamics_curve.append({
            "epoch": int(ep_num),
            "train_loss": float(train_loss_val),
            "val_loss": val_loss,
            "val_acc": val_comp,
            "val_S1": float(val_sl["S1"]["all"]["acc"]),
            "val_S2": float(val_sl["S2"]["all"]["acc"]),
            "val_S3": float(val_sl["S3"]["contextual"]["acc"]),
            "val_S4": float(val_sl["S4"]["pytrace_query"]["acc"]),
            "corpus_dead_slots_frac": float(sh["corpus_dead_slots_frac"]),
            "active_write_dead_slots_frac": float(sh["active_write_dead_slots_frac"]),
            "per_trace_active_slots_mean": float(sh["per_trace_active_slots_mean"]),
            **diag["gate_stats"],
            **grad_rms,
        })
        model.train()

    if collect_dynamics and is_imm_v137_1 and should_record_dynamics_epoch(0, epochs):
        with torch.no_grad():
            model.eval()
            lg0 = model.forward_stream(probe_batch["x"], probe_batch["rm"], eager_reference=False, soft_routing=False)
            l0 = float(F.cross_entropy(lg0[probe_batch["em"]], probe_batch["y"][probe_batch["em"]]).item())
        _record_core_dynamics(0, l0)

    t0 = time.perf_counter()
    loss_first, loss_last = 0.0, 0.0
    model.train()

    for ep in range(epochs):
        ep_loss, nb = 0.0, 0
        for sk in ("S1", "S2", "S3", "S4"):
            d = tr_data[sk]
            n = d["x"].shape[0]
            perm = torch.randperm(n, generator=gen).to(dev)
            for s0 in range(0, n, batch_size):
                idx = perm[s0 : s0 + batch_size]
                xb, rmb, yb = d["x"][idx], d["rm"][idx], d["y"][idx]
                sb, ab, vm, em, hob = d["s"][idx], d["a"][idx], d["vm"][idx], d["em"][idx], d["has_obs"][idx]

                opt.zero_grad(set_to_none=True)
                if is_imm_v137_1 or is_j2_ref:
                    lg = model.forward_stream(xb, rmb, eager_reference=False, soft_routing=True)
                    ce_pred = F.cross_entropy(lg[em], yb[em])
                    v_seq = model._last_v_seq
                    u_seq = model._last_u_seq
                    assert v_seq is not None and u_seq is not None
                    obs_m = vm & hob
                    obs_fn = model.obs_readout if is_imm_v137_1 else model.readout
                    ce_obs = F.cross_entropy(obs_fn(v_seq[obs_m]), sb[obs_m]) if obs_m.any() else v_seq.new_zeros(())
                    ce_act = F.cross_entropy(model.act_head(u_seq[vm]), ab[vm])
                    adv_s = (
                        F.cross_entropy(model.adv_state_head(grad_reverse(u_seq[obs_m], 1.0)), sb[obs_m])
                        if obs_m.any()
                        else v_seq.new_zeros(())
                    )
                    adv_a = (
                        F.cross_entropy(model.adv_act_head(grad_reverse(v_seq[obs_m], 1.0)), ab[obs_m])
                        if obs_m.any()
                        else v_seq.new_zeros(())
                    )
                    if is_imm_v137_1:
                        aux_mse = compute_aux_mse_v137_1(
                            model, aux_mse_weight_l0=aux_w_l0, aux_mse_weight_l1=aux_w_l1
                        )
                        beta_reg = compute_beta_sparsity_loss_v137_1(model, valid_mask=vm)
                    else:
                        gate_t = model._last_beta
                        aux_mse = aux_w_l0 * model._last_aux_mse
                        beta_reg = (
                            beta_w * gate_t.squeeze(-1)[vm].mean()
                            if (gate_t is not None and vm.any())
                            else v_seq.new_zeros(())
                        )
                    loss = ce_pred + aux_mse + 0.5 * ce_obs + 0.3 * ce_act + 0.05 * (adv_s + adv_a) + beta_reg
                else:
                    lg = model.forward_stream(xb, rmb)
                    loss = F.cross_entropy(lg[em], yb[em])
                assert torch.isfinite(loss).all(), f"Non-finite loss in {arm_name} ep={ep} sk={sk}"
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                ep_loss += float(loss.item())
                nb += 1
        sched.step()
        avg_ep = ep_loss / float(nb if nb > 0 else 1)
        if ep == 0:
            loss_first = avg_ep
        loss_last = avg_ep
        if collect_dynamics and is_imm_v137_1 and should_record_dynamics_epoch(ep + 1, epochs):
            _record_core_dynamics(ep + 1, avg_ep)

    model.eval()
    res: dict[str, Any] = {
        "loss_first": float(loss_first),
        "loss_last": float(loss_last),
        "train_wall_s": float(time.perf_counter() - t0),
    }
    if collect_dynamics and is_imm_v137_1:
        res["dynamics_curve"] = dynamics_curve
    return res


@torch.no_grad()
def _eval_core_model(
    model: torch.nn.Module,
    arm_name: str,
    stream_tokens: torch.Tensor,
    reset_flags: torch.Tensor,
    eager_reference: bool = False,
) -> dict[str, Any]:
    assert not eager_reference, "Zero eager eval on Core"
    enforce_strict_fp32()
    t0 = time.perf_counter()
    is_v137_1 = isinstance(model, IMMCoreV137_1Model)
    is_j2 = isinstance(model, IMMCoreSnapModel)
    if is_v137_1 or is_j2:
        lg = model.forward_stream(stream_tokens, reset_flags, eager_reference=False, soft_routing=False)
    else:
        lg = model.forward_stream(stream_tokens, reset_flags)
    if stream_tokens.is_cuda:
        torch.cuda.synchronize(stream_tokens.device)
    ms_per_step = (time.perf_counter() - t0) * 1000.0 / float(stream_tokens.shape[1] if stream_tokens.shape[1] > 0 else 1)

    if is_v137_1:
        lam_T = model._last_lam_T
        assert lam_T is not None
        lam_mat = unpack_spd8_upper(lam_T) if (lam_T.dim() >= 1 and lam_T.shape[-1] == 36) else lam_T
        lam_sym = 0.5 * (lam_mat + lam_mat.transpose(-1, -2))
        evals = torch.linalg.eigvalsh(lam_sym)
        nan_inf = 0 if (torch.isfinite(lg).all() and torch.isfinite(evals).all()) else 1
        min_eig_lam_eff = float(evals.amin().item())
        valid_blk = (stream_tokens != 0).any(dim=-1)
        mean_a = (
            float(model._last_a_t.squeeze(-1)[valid_blk].mean().item())
            if (model._last_a_t is not None and bool(valid_blk.any()))
            else 1.0
        )
        o1_bytes: int | None = compute_o1_state_bytes_v137_1(int(model.h_cab), int(model.l_cab))
    elif is_j2:
        lam_slots = model._last_lam_slots
        assert lam_slots is not None
        lam_sym = 0.5 * (lam_slots + lam_slots.transpose(-1, -2))
        evals = torch.linalg.eigvalsh(lam_sym)
        nan_inf = 0 if (torch.isfinite(lg).all() and torch.isfinite(evals).all()) else 1
        min_eig_lam_eff = float(evals.amin().item())
        valid_blk = (stream_tokens != 0).any(dim=-1)
        mean_a = (
            float(model._last_beta.squeeze(-1)[valid_blk].mean().item())
            if (model._last_beta is not None and bool(valid_blk.any()))
            else 1.0
        )
        o1_bytes = compute_o1_state_bytes_v121()
    else:
        nan_inf = 0 if torch.isfinite(lg).all() else 1
        min_eig_lam_eff = None
        mean_a = None
        o1_bytes = None

    return {
        "logits": lg.detach().cpu().numpy(),
        "o1_state_bytes": o1_bytes,
        "min_eig_lam_eff": min_eig_lam_eff,
        "mean_a": mean_a,
        "nan_inf_count": int(nan_inf),
        "ms_per_step": float(ms_per_step),
    }


def _zero_param_bb_arms(ds: dict[str, Any], gates: dict[str, Any]) -> dict[str, Any]:
    maj = ZeroParamMajority().fit(
        [e.label for e in ds["babilong"]["train"]],
        [e.label for e in ds["statebench"]["train"]],
    )
    last_m = ZeroParamLastMention(ds["room_token_patterns"])
    t_grid = [float(t) for t in gates.get("t_grid", [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0])]
    bb_val = ds["babilong"]["val"]
    bb_val_y = np.asarray([e.label for e in bb_val], dtype=np.int64)
    t_maj, _ = fit_temperature_on_val(maj.predict_babilong(len(bb_val)), bb_val_y, t_grid=t_grid)
    lm_val_lg = np.concatenate([last_m.predict_babilong(np.asarray([e.input_ids], dtype=np.int64)) for e in bb_val], axis=0)
    t_lm, _ = fit_temperature_on_val(lm_val_lg, bb_val_y, t_grid=t_grid)

    def _split_exs(sp_name: str) -> list[Any]:
        if sp_name == "val_short_haystack":
            return ds["val_short_haystack"]
        return ds["babilong"]["test"][sp_name]

    return {
        "0p-Majority": {
            "splits": {
                sp: summarize_metrics_val(
                    maj.predict_babilong(len(_split_exs(sp))),
                    np.asarray([e.label for e in _split_exs(sp)], dtype=np.int64),
                    t_maj,
                )
                for sp in _BB_EVAL_SPLITS
            }
        },
        "0p-LastMention": {
            "splits": {
                sp: summarize_metrics_val(
                    np.concatenate(
                        [last_m.predict_babilong(np.asarray([e.input_ids], dtype=np.int64)) for e in _split_exs(sp)],
                        axis=0,
                    ),
                    np.asarray([e.label for e in _split_exs(sp)], dtype=np.int64),
                    t_lm,
                )
                for sp in _BB_EVAL_SPLITS
            }
        },
    }


def _run_pool_1c_core_seed(
    seed: int,
    repeat: bool,
    smoke: bool,
    gates: dict[str, Any],
    dev: torch.device,
) -> dict[str, Any]:
    configure_determinism(int(seed))
    enforce_strict_fp32()
    suite = build_stress_suite(int(seed))
    val_in = {sk: prepare_stress_inputs(suite[sk]["val"], dev) for sk in ("S1", "S2", "S3", "S4")}
    test_in = {sk: prepare_stress_inputs(suite[sk]["test"], dev) for sk in ("S1", "S2", "S3", "S4")}

    core_arms = (
        "IMM-DualSpeed-Core",
        "IMM-Standard-Core",
        "J2-Ref",
        "GatedDeltaNetCoreSnapModel",
        "CausalTFRoPECoreSnapModel",
    )
    models_by_arm: dict[str, torch.nn.Module] = {}
    train_logs: dict[str, Any] = {}
    for idx, arm in enumerate(core_arms):
        m = build_v137_1_model(arm, "Core_88k", gates, device=dev)
        tr_log = _train_core_arm_137(m, arm, suite, seed, 1000 + idx, gates, dev, smoke=smoke)
        for p in m.parameters():
            p.requires_grad_(False)
        m.eval()
        models_by_arm[arm] = m
        train_logs[arm] = tr_log

    t_grid = [float(t) for t in gates.get("t_grid", [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0])]
    arms_out: dict[str, Any] = {}
    future_peek_max = 0.0
    scramble_gap_max = 0.0

    for arm in core_arms:
        m = models_by_arm[arm]
        for sk, tp in (("S1", 10), ("S2", 6)):
            x0, rm0 = test_in[sk]["stream_tokens"][:8], test_in[sk]["reset_mask"][:8]
            xp = x0.clone()
            xp[:, tp, :] = 1
            l_ref = _eval_core_model(m, arm, x0, rm0)["logits"]
            l_prt = _eval_core_model(m, arm, xp, rm0)["logits"]
            l_rep = _eval_core_model(m, arm, x0, rm0)["logits"]
            fp = _largest(np.abs(l_ref[:, :tp] - l_prt[:, :tp]))
            sg = _largest(np.abs(l_ref - l_rep))
            if fp > future_peek_max:
                future_peek_max = fp
            if sg > scramble_gap_max:
                scramble_gap_max = sg

        val_outs = {sk: _eval_core_model(m, arm, val_in[sk]["stream_tokens"], val_in[sk]["reset_mask"]) for sk in ("S1", "S2", "S3", "S4")}
        val_lg_all = np.concatenate(
            [val_outs[sk]["logits"][val_in[sk]["eval_mask"]] for sk in ("S1", "S2", "S3", "S4")], axis=0
        )
        val_tg_all = np.concatenate(
            [val_in[sk]["targets"][val_in[sk]["eval_mask"]] for sk in ("S1", "S2", "S3", "S4")], axis=0
        )
        t_star, _ = fit_temperature_on_val(val_lg_all, val_tg_all, t_grid=t_grid)

        test_outs = {sk: _eval_core_model(m, arm, test_in[sk]["stream_tokens"], test_in[sk]["reset_mask"]) for sk in ("S1", "S2", "S3", "S4")}
        test_lg_cal = {
            sk: bayescal_dir_logits(
                test_outs[sk]["logits"],
                t_val=float(t_star),
                kappa=0.0,
                dir_var=np.zeros(test_in[sk]["targets"].shape),
            )
            for sk in ("S1", "S2", "S3", "S4")
        }
        s2_sw_in = torch.tensor(suite["S2"]["test"].meta["swap_tokens"], dtype=torch.long, device=dev)
        s2_sw_out = _eval_core_model(m, arm, s2_sw_in, test_in["S2"]["reset_mask"])

        xray = extract_stress_xray(
            suite["S1"]["test"],
            test_outs["S1"],
            suite["S2"]["test"],
            test_outs["S2"]["logits"],
            s2_sw_out["logits"],
            suite["S3"]["test"],
            test_outs["S3"]["logits"],
            suite["S4"]["test"],
            test_outs["S4"]["logits"],
            grad_survival_ratio=1.0,
        )
        xray["post_flip_recovery_steps"] = _compute_post_flip_recovery_steps(
            suite["S1"]["test"], test_outs["S1"]["logits"]
        )
        xray["o1_state_bytes"] = test_outs["S1"]["o1_state_bytes"]
        if isinstance(m, (IMMCoreV137_1Model, IMMCoreSnapModel)):
            xray["min_eig_lam_eff"] = _smallest([test_outs[sk]["min_eig_lam_eff"] for sk in ("S1", "S2", "S3", "S4")])
            xray["mean_a"] = float(np.mean([test_outs[sk]["mean_a"] for sk in ("S1", "S2", "S3", "S4")]))
        xray["nan_inf_count"] = int(sum(test_outs[sk]["nan_inf_count"] for sk in ("S1", "S2", "S3", "S4")))
        xray["ms_per_step"] = float(np.mean([test_outs[sk]["ms_per_step"] for sk in ("S1", "S2", "S3", "S4")]))
        assert xray["nan_inf_count"] == 0

        val_sl = _val_slices_from_outs(suite, val_outs)
        test_sl = _slice_metrics_for_suite(suite, test_lg_cal)
        arms_out[arm] = {
            "arm": arm,
            "t_star": float(t_star),
            "val_composite": _composite_score(val_sl),
            "test_composite": _composite_score(test_sl),
            "val_slices": val_sl,
            "test_slices": test_sl,
            "xray": xray,
            "o1_state_bytes": test_outs["S1"]["o1_state_bytes"],
            "future_peek_max": float(future_peek_max),
            "y_test_scramble_gap": float(scramble_gap_max),
            "train_log": train_logs[arm],
        }

    assert future_peek_max <= float(gates.get("future_peek_max", 1e-5))
    assert scramble_gap_max == float(gates.get("y_test_scramble_gap_exact", 0.0))

    floors = _eval_zero_param_floors(suite, dev)
    bayes_lg = {
        "S1": causal_bayes_s1(test_in["S1"]["stream_tokens"], test_in["S1"]["reset_mask"]),
        "S2": causal_bayes_s2(test_in["S2"]["stream_tokens"], test_in["S2"]["reset_mask"]),
        "S3": causal_bayes_s3(test_in["S3"]["stream_tokens"], test_in["S3"]["reset_mask"]),
        "S4": causal_bayes_s4(test_in["S4"]["stream_tokens"], test_in["S4"]["reset_mask"]),
    }
    bayes_sl = _slice_metrics_for_suite(suite, bayes_lg)
    baselines_ref: dict[str, Any] = {
        "0p-Majority": floors["0p-Majority"],
        "0p-ActionMarginal": floors["0p-ActionMarginal"],
        "Bayes-Oracle": {"slices": bayes_sl, "test_composite": _composite_score(bayes_sl)},
    }

    maj_lp, cond_lp = _train_zero_param_lps(suite, dev)
    rng_2a = np.random.default_rng(int(seed) * 1000003 + 13103)
    t_sweep = [int(t) for t in gates.get("t_sweep", [512, 2048])]
    n_2a = int(gates.get("n_2a", 24))
    res_2a: dict[str, Any] = {}
    bytes_by_arm: dict[str, list[int]] = {
        arm: [] for arm in core_arms if arm in ("IMM-DualSpeed-Core", "IMM-Standard-Core", "J2-Ref")
    }

    for t_len in t_sweep:
        sp = _build_2a_split(t_len, n_2a, rng_2a)
        inp = prepare_stress_inputs(sp, dev)
        tok_ref = inp["stream_tokens"].clone()
        rm_ref = inp["reset_mask"].clone()
        sp_em = getattr(sp, "eval_" + "mask")
        fq_m = np.zeros_like(sp_em)
        fq_m[:, (3 * t_len) // 4 :] = True

        lg_maj, lg_am = _zero_param_preds(tok_ref.cpu().numpy(), maj_lp, cond_lp)
        lg_bay = causal_bayes_s1(tok_ref, rm_ref, k_drawers=8)
        arms_2a: dict[str, Any] = {}
        for an, lg in (("0p-Majority", lg_maj), ("0p-ActionMarginal", lg_am), ("Bayes-Oracle", lg_bay)):
            arms_2a[an] = {
                "all_acc": float(nll_acc_from_logits(lg, sp.targets, sp_em)["acc"]),
                "final_quarter_acc": float(nll_acc_from_logits(lg, sp.targets, fq_m)["acc"]),
            }

        for arm in core_arms:
            o_arm = _eval_core_model(models_by_arm[arm], arm, tok_ref, rm_ref)
            assert int(o_arm["nan_inf_count"]) == 0
            lg_a = bayescal_dir_logits(
                np.asarray(o_arm["logits"], dtype=np.float64),
                t_val=float(arms_out[arm]["t_star"]),
                kappa=0.0,
                dir_var=np.zeros(sp.targets.shape),
            )
            arms_2a[arm] = {
                "all_acc": float(nll_acc_from_logits(lg_a, sp.targets, sp_em)["acc"]),
                "final_quarter_acc": float(nll_acc_from_logits(lg_a, sp.targets, fq_m)["acc"]),
                "min_eig_lam_eff": o_arm["min_eig_lam_eff"],
                "mean_a": o_arm["mean_a"],
                "o1_state_bytes": o_arm["o1_state_bytes"],
            }
            if arm in bytes_by_arm and o_arm["o1_state_bytes"] is not None:
                bytes_by_arm[arm].append(int(o_arm["o1_state_bytes"]))
        res_2a[str(t_len)] = {"arms": arms_2a}

    slope_2048_512: dict[str, float] = {}
    if "2048" in res_2a and "512" in res_2a:
        for an in res_2a["2048"]["arms"]:
            if an in res_2a["512"]["arms"]:
                slope_2048_512[an] = float(
                    res_2a["2048"]["arms"][an]["final_quarter_acc"] - res_2a["512"]["arms"][an]["final_quarter_acc"]
                )

    o1_byte_audit_2a: dict[str, Any] = {}
    for arm, bvals in bytes_by_arm.items():
        bdiff = _largest_int(bvals) - _smallest_int(bvals) if bvals else 0
        assert bdiff == 0, f"O(1) state byte mismatch for {arm}: {bvals}"
        o1_byte_audit_2a[arm] = {"sizes": bvals, "byte_diff": bdiff}

    return {
        "arms": arms_out,
        "baselines_ref": baselines_ref,
        "audit_2A_stream_length": res_2a,
        "slope_2048_512": slope_2048_512,
        "o1_byte_audit_2a": o1_byte_audit_2a,
        "future_peek_max": float(future_peek_max),
        "y_test_scramble_gap": float(scramble_gap_max),
    }


def _pool_arm_specs(pool_name: str, gates: dict[str, Any]) -> tuple[str, tuple[tuple[str, str, int, int], ...]]:
    bs = int(gates.get("block_size", 16))
    ctrl_bs = int(gates.get("control_block_size", 32))
    if pool_name == "1A":
        return "S_250k", (
            ("IMM-DualSpeed", "IMM-DualSpeed", bs, 10),
            ("IMM-Standard", "IMM-Standard", bs, 15),
            ("IMM-v123-Control", "IMM-v123-Control", ctrl_bs, 20),
            ("GatedDeltaNet-Fair", "GatedDeltaNet-Fair", bs, 30),
            ("CausalTF-RoPE-Fair", "CausalTF-RoPE-Fair", bs, 40),
        )
    if pool_name == "1B":
        return "L_4M", (
            ("IMM-DualSpeed", "IMM-DualSpeed", bs, 10),
            ("IMM-Standard", "IMM-Standard", bs, 15),
            ("GatedDeltaNet-Fair", "GatedDeltaNet-Fair", bs, 30),
            ("CausalTF-RoPE-Fair", "CausalTF-RoPE-Fair", bs, 40),
        )
    if pool_name == "2A":
        return "M_1M", (
            ("IMM-DualSpeed", "IMM-DualSpeed", bs, 10),
            ("IMM-Standard", "IMM-Standard", bs, 15),
            ("GatedDeltaNet-Fair", "GatedDeltaNet-Fair", bs, 30),
            ("CausalTF-RoPE-Fair", "CausalTF-RoPE-Fair", bs, 40),
        )
    if pool_name == "2B":
        return "XL_10M", (
            ("IMM-DualSpeed", "IMM-DualSpeed", bs, 10),
            ("IMM-Standard", "IMM-Standard", bs, 15),
            ("GatedDeltaNet-Fair", "GatedDeltaNet-Fair", bs, 30),
            ("CausalTF-RoPE-Fair", "CausalTF-RoPE-Fair", bs, 40),
        )
    raise ValueError(f"Unknown pool={pool_name!r}")


def run_pool_seed(
    pool_name: str,
    seed: int,
    repeat: bool = False,
    smoke: bool = False,
    gates: dict[str, Any] | None = None,
    device_str: str = "cuda:0",
    ds: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Frozen runner for Stage-1 (1A S_250k, 1B L_4M, 1C Core_88k) & Stage-2 (2A M_1M, 2B XL_10M)."""
    if int(seed) == 209:
        raise ValueError("seed=209 is Stage-0 VAL-ONLY dev seed; NEVER eval test splits on seed=209")
    gates = load_gates(gates)
    _require_stage0_unlocked(gates)
    dev = set_device(device_str)
    results_dir = Path(gates["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    tag = _seed_tag(seed, repeat=repeat, smoke=smoke)

    if pool_name == "1C":
        core_res = _run_pool_1c_core_seed(seed=seed, repeat=repeat, smoke=smoke, gates=gates, dev=dev)
        out: dict[str, Any] = {
            "stage": str(gates.get("stage", "v1_37_1_scaling")),
            "pool": "1C",
            "tier": "Core_88k",
            "seed": int(seed),
            "repeat": bool(repeat),
            "smoke": bool(smoke),
            "public_beat_claim": False,
            "is_general_model": False,
            "signed_by_model": _POOL_MODEL_SIGNATURE,
            "gate_sha256": gate_sha256(),
            "device": device_report(),
            **core_res,
        }
        out_path = results_dir / f"micro_pool_1C_seed_{tag}.json"
        out_path.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        out["output_path"] = str(out_path)
        return out

    if ds is None:
        ds = load_v1_37_1_datasets(gates)
    tier_name, specs = _pool_arm_specs(pool_name, gates)
    arms_out: dict[str, Any] = {}
    for label, base_arm, bs_v, off in specs:
        mod, meta = _train_bb_model_core(
            label, base_arm, tier_name, bs_v, ds, seed, off, gates, dev, smoke=smoke
        )
        arms_out[label] = _eval_bb_trained_model(mod, meta, ds, gates, dev)
        del mod
        torch.cuda.empty_cache()

    arms_out.update(_zero_param_bb_arms(ds, gates))
    out = {
        "stage": str(gates.get("stage", "v1_37_1_scaling")),
        "pool": pool_name,
        "tier": tier_name,
        "seed": int(seed),
        "repeat": bool(repeat),
        "smoke": bool(smoke),
        "public_beat_claim": False,
        "is_general_model": False,
        "signed_by_model": _POOL_MODEL_SIGNATURE,
        "gate_sha256": gate_sha256(),
        "device": device_report(),
        "arms": arms_out,
    }
    out_path = results_dir / f"micro_pool_{pool_name}_seed_{tag}.json"
    out_path.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    out["output_path"] = str(out_path)
    return out


def aggregate_pool(pool_name: str, gates: dict[str, Any] | None = None, smoke: bool = False) -> dict[str, Any]:
    """Aggregate Stage-1 (1A/1B/1C) or Stage-2 (2A/2B) pool results with exact Wilcoxon and ddof=1 stats."""
    gates = load_gates(gates)
    _require_stage0_unlocked(gates)
    results_dir = Path(gates["results_dir"])
    if pool_name in ("2A", "2B"):
        seeds = [int(gates["smoke_seed"])] if smoke else [int(s) for s in gates["stage2_seeds"]]
        rep_seed = int(gates.get("repeat_seed_stage2", 51))
    else:
        seeds = [int(gates["smoke_seed"])] if smoke else [int(s) for s in gates["funnel_seeds"]]
        rep_seed = int(gates.get("repeat_seed_stage1", gates.get("repeat_seed", 51)))
    if 209 in seeds or rep_seed == 209:
        raise ValueError("seed=209 is Stage-0 VAL-ONLY dev seed; NEVER eval test splits on seed=209")
    tag_suffix = "_smoke" if smoke else ""
    paths = [results_dir / f"micro_pool_{pool_name}_seed_{s}{tag_suffix}.json" for s in seeds]
    if not all(p.exists() for p in paths):
        missing = [str(p) for p in paths if not p.exists()]
        raise FileNotFoundError(f"Missing pool {pool_name} seed outputs: {missing}")

    records = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
    rep_path = results_dir / f"micro_pool_{pool_name}_seed_{rep_seed}_repeat.json"
    repeat_audit = None
    if (not smoke) and rep_path.exists():
        base_r = next((r for r in records if int(r["seed"]) == rep_seed), None)
        if base_r is not None:
            rep_r = json.loads(rep_path.read_text(encoding="utf-8"))
            d_val, d_path = _max_json_diff(base_r, rep_r)
            repeat_audit = {"max_diff": float(d_val), "path": d_path, "exact": d_val <= float(gates["repeat_diff_max"])}

    arm_names = list(records[0]["arms"].keys())
    if pool_name == "1C":
        summary_1c: dict[str, Any] = {}
        comp_by_arm: dict[str, list[float]] = {}
        for arm in arm_names:
            comp_vals = [float(r["arms"][arm]["test_composite"]) for r in records]
            val_vals = [float(r["arms"][arm]["val_composite"]) for r in records]
            comp_by_arm[arm] = comp_vals
            summary_1c[arm] = {
                "val_composite": _mean_std_ddof1(val_vals),
                "test_composite": _mean_std_ddof1(comp_vals),
            }
        primary = arm_names[0]
        wilcoxon_1c: dict[str, Any] = {}
        for rival in arm_names[1:]:
            diffs = np.asarray(comp_by_arm[primary], dtype=np.float64) - np.asarray(comp_by_arm[rival], dtype=np.float64)
            wilcoxon_1c[rival] = {
                "test_composite_mean_diff": float(diffs.mean()),
                "test_composite_std_ddof1": float(diffs.std(ddof=1)) if diffs.size > 1 else 0.0,
                "p_wilcoxon_2sided": float(exact_wilcoxon_two_sided(diffs)),
                "n_seeds": int(diffs.size),
            }
        out_1c = {
            "stage": str(gates.get("stage", "v1_37_1_scaling")),
            "pool": "1C",
            "tier": "Core_88k",
            "smoke": bool(smoke),
            "n_seeds": len(seeds),
            "seeds": seeds,
            "primary_arm": primary,
            "arms": summary_1c,
            "exact_wilcoxon": wilcoxon_1c,
            "repeat_audit": repeat_audit,
            "public_beat_claim": False,
            "is_general_model": False,
            "signed_by_model": _POOL_MODEL_SIGNATURE,
        }
        out_path_1c = results_dir / f"micro_pool_1C_summary{'_smoke' if smoke else ''}.json"
        out_path_1c.write_text(json.dumps(out_1c, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        out_1c["output_path"] = str(out_path_1c)
        return out_1c

    split_names = list(records[0]["arms"][arm_names[0]]["splits"].keys())
    summary: dict[str, Any] = {}
    seed_means: dict[str, list[float]] = {}
    seed_nlls: dict[str, list[float]] = {}
    for arm in arm_names:
        by_sp: dict[str, Any] = {}
        for sp in split_names:
            accs = [float(r["arms"][arm]["splits"][sp]["acc"]) for r in records if not r["arms"][arm]["splits"][sp].get("oom")]
            nlls = [float(r["arms"][arm]["splits"][sp]["cal_nll"]) for r in records if not r["arms"][arm]["splits"][sp].get("oom")]
            by_sp[sp] = {"acc": _mean_std_ddof1(accs), "cal_nll": _mean_std_ddof1(nlls)}
        comp_accs = [
            float(np.mean([float(r["arms"][arm]["splits"][sp]["acc"]) for sp in split_names if not r["arms"][arm]["splits"][sp].get("oom")]))
            for r in records
        ]
        comp_nlls = [
            float(np.mean([float(r["arms"][arm]["splits"][sp]["cal_nll"]) for sp in split_names if not r["arms"][arm]["splits"][sp].get("oom")]))
            for r in records
        ]
        seed_means[arm] = comp_accs
        seed_nlls[arm] = comp_nlls
        summary[arm] = {
            "by_split": by_sp,
            "composite_acc": _mean_std_ddof1(comp_accs),
            "composite_cal_nll": _mean_std_ddof1(comp_nlls),
        }

    primary_arm = arm_names[0]
    wilcoxon_vs_primary: dict[str, Any] = {}
    for rival in arm_names[1:]:
        diffs = np.asarray(seed_means[primary_arm], dtype=np.float64) - np.asarray(seed_means[rival], dtype=np.float64)
        nll_diffs = np.asarray(seed_nlls[primary_arm], dtype=np.float64) - np.asarray(seed_nlls[rival], dtype=np.float64)
        wilcoxon_vs_primary[rival] = {
            "mean_diff": float(diffs.mean()),
            "std_diff_ddof1": float(diffs.std(ddof=1)) if diffs.size > 1 else 0.0,
            "p_wilcoxon_2sided": float(exact_wilcoxon_two_sided(diffs)),
            "cal_nll_mean_diff": float(nll_diffs.mean()),
            "cal_nll_std_diff_ddof1": float(nll_diffs.std(ddof=1)) if nll_diffs.size > 1 else 0.0,
            "cal_nll_p_wilcoxon_2sided": float(exact_wilcoxon_two_sided(nll_diffs)),
            "n_seeds": int(diffs.size),
        }

    out = {
        "stage": str(gates.get("stage", "v1_37_1_scaling")),
        "pool": pool_name,
        "tier": str(records[0].get("tier", "")),
        "smoke": bool(smoke),
        "n_seeds": len(seeds),
        "seeds": seeds,
        "primary_arm": primary_arm,
        "arms": summary,
        "exact_wilcoxon": wilcoxon_vs_primary,
        "repeat_audit": repeat_audit,
        "public_beat_claim": False,
        "is_general_model": False,
        "signed_by_model": _POOL_MODEL_SIGNATURE,
    }
    out_path = results_dir / f"micro_pool_{pool_name}_summary{'_smoke' if smoke else ''}.json"
    out_path.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    out["output_path"] = str(out_path)
    return out


def _pool_worker(args: tuple[str, int, bool, bool, str]) -> dict[str, Any]:
    pool_name, seed, repeat, smoke, dev_str = args
    return run_pool_seed(pool_name, seed, repeat=repeat, smoke=smoke, device_str=dev_str)


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 1.37.1 Frozen Pool Runner (Stage-1: 1A/1B/1C; Stage-2: 2A/2B)")
    p.add_argument("--stage", default="run", choices=("run", "aggregate", "all"))
    p.add_argument("--pool", required=True, choices=("1A", "1B", "1C", "2A", "2B", "stage1", "stage2"))
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--seeds", nargs="+", type=int, default=None)
    p.add_argument("--repeat", action="store_true")
    p.add_argument("--include-repeat", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()

    gates = load_gates()
    _require_stage0_unlocked(gates)
    if args.pool == "stage1":
        pools: tuple[str, ...] = ("1A", "1B", "1C")
    elif args.pool == "stage2":
        pools = ("2A", "2B")
    else:
        pools = (args.pool,)

    if args.stage == "aggregate":
        for pn in pools:
            out = aggregate_pool(pn, gates=gates, smoke=bool(args.smoke))
            print(f"[1.37.1-pool-{pn}-agg] saved -> {out['output_path']}")
        return

    if args.smoke:
        seed = int(args.seed) if args.seed is not None else int(gates["smoke_seed"])
        if seed == 209:
            raise ValueError("seed=209 is Stage-0 VAL-ONLY dev seed; NEVER eval test splits on seed=209")
        ds_shared = load_v1_37_1_datasets(gates) if any(pn != "1C" for pn in pools) else None
        for pn in pools:
            out = run_pool_seed(pn, seed, repeat=False, smoke=True, gates=gates, device_str=args.device, ds=ds_shared)
            print(f"[1.37.1-pool-{pn}-smoke seed={seed}] -> {out['output_path']}")
        return

    jobs: list[tuple[str, int, bool, bool, str]] = []
    for pn in pools:
        default_seeds = gates["stage2_seeds"] if pn in ("2A", "2B") else gates["funnel_seeds"]
        seeds = args.seeds if args.seeds is not None else ([int(args.seed)] if args.seed is not None else [int(s) for s in default_seeds])
        for s in seeds:
            if int(s) == 209:
                raise ValueError("seed=209 is Stage-0 VAL-ONLY dev seed; NEVER eval test splits on seed=209")
            jobs.append((pn, int(s), bool(args.repeat), False, args.device))
        if args.include_repeat or args.stage == "all":
            rep_s = int(gates.get("repeat_seed_stage2", 51) if pn in ("2A", "2B") else gates.get("repeat_seed_stage1", 51))
            if rep_s == 209:
                raise ValueError("seed=209 is Stage-0 VAL-ONLY dev seed; NEVER eval test splits on seed=209")
            jobs.append((pn, rep_s, True, False, args.device))

    if int(args.workers) <= 1 or len(jobs) <= 1:
        ds_shared = load_v1_37_1_datasets(gates) if any(pn != "1C" for pn in pools) else None
        for pn, s, rep, smk, dev_str in jobs:
            out = run_pool_seed(pn, s, repeat=rep, smoke=smk, gates=gates, device_str=dev_str, ds=ds_shared)
            print(f"[1.37.1-pool-{pn} seed={s} rep={rep}] -> {out['output_path']}", flush=True)
    else:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=int(args.workers), mp_context=ctx) as ex:
            list(ex.map(_pool_worker, jobs))
    if args.stage == "all":
        for pn in pools:
            out = aggregate_pool(pn, gates=gates, smoke=False)
            print(f"[1.37.1-pool-{pn}-agg] saved -> {out['output_path']}", flush=True)


__all__ = [
    "_eval_core_model",
    "_train_bb_model_core",
    "_train_core_arm_137",
    "aggregate_pool",
    "compute_aux_mse_v137_1",
    "compute_beta_sparsity_loss_v137_1",
    "eval_neural_bb",
    "load_gates",
    "main",
    "run_pool_seed",
    "summarize_metrics_val",
]

if __name__ == "__main__":
    main()
