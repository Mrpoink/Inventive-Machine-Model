"""Stage 1.26 Statistical Funnel & 4-Tier Bridge Runners (Pool 1A/1B/1C + Bridge S_250k..XL_10M)."""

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
import hashlib
import json
import math
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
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
from imm_v1_15_diagnostics.ceiling_1_15_1 import causal_bayes_s1, causal_bayes_s2, causal_bayes_s3, causal_bayes_s4
from imm_v1_15_diagnostics.horizon_1_15_2 import _build_2a_split, _zero_param_preds
from imm_v1_15_diagnostics.runner_1_15 import _train_zero_param_lps
from imm_v1_21_snap.models_1_21 import IMMCoreSnapModel, compute_o1_state_bytes_v121
from imm_v1_26_unify.baselines_1_26 import (
    IMMControlV123,
    ZeroParamLastMention,
    ZeroParamMajority,
    compute_o1_state_bytes_v123,
)
from imm_v1_26_unify.datasets_1_26 import (
    BABILONG_TEST_LENGTHS,
    MAX_TRAIN_SEQ_LEN,
    BabilongDistractorExample,
    BabilongExample,
    build_babilong_distractor_epoch_1_26,
    collate_babilong_batch,
    collate_babilong_diagnostic_masks,
    load_v1_26_datasets,
)
from imm_v1_26_unify.models_1_26 import (
    IMMCoreV126Model,
    IMMUnifiedCabinetLayerV126,
    IMMUnifiedV126Model,
    build_mup_optimizer_v126,
    build_v126_model,
    compute_o1_state_bytes_v126,
    enforce_strict_fp32,
)

enforce_strict_fp32()

GATES_PATH = Path(__file__).resolve().parent / "gates.json"
_BB_EVAL_SPLITS: tuple[str, ...] = ("val_short_haystack",) + tuple(BABILONG_TEST_LENGTHS)

_REPEAT_IGNORE_KEYS = frozenset({
    "ms_per_query",
    "ms_per_step",
    "wall_clock_s",
    "train_wall_s",
    "s_per_epoch",
    "eval_wall_s",
    "peak_vram_mib",
    "ckpt_path",
    "ckpt_sha256",
    "repeat",
    "smoke",
    "device",
    "eval_device",
    "gpu_name",
    "compute",
    "output_path",
    "tokenizer_path",
})


def load_gates(gates: dict[str, Any] | None = None) -> dict[str, Any]:
    if gates is not None:
        return gates
    return json.loads(GATES_PATH.read_text(encoding="utf-8"))


def gate_sha256() -> str:
    return hashlib.sha256(GATES_PATH.read_bytes()).hexdigest()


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
    if arr.size == 0:
        return {"mean": None, "std": None, "n": 0}
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "n": int(arr.size),
    }


def _seed_tag(seed: int, repeat: bool = False, smoke: bool = False) -> str:
    if smoke:
        return f"{int(seed)}_smoke"
    if repeat:
        return f"{int(seed)}_repeat"
    return f"{int(seed)}"


def compute_aux_mse_v126(model: torch.nn.Module) -> torch.Tensor:
    """Compute next-block v_hat -> v_seq prediction MSE in the trainer loop (0 .detach() in models_1_26.py)."""
    if isinstance(model, IMMControlV123):
        return model._last_aux_mse
    layers = getattr(model, "layers", None)
    if not layers:
        return next(model.parameters()).new_zeros(())
    tot = next(model.parameters()).new_zeros(())
    for lyr in layers:
        assert isinstance(lyr, IMMUnifiedCabinetLayerV126)
        v_hat = lyr._last_v_hat_seq
        v_seq = lyr._last_v_seq
        vb = lyr._last_valid_blk
        if v_hat is not None and v_seq is not None and vb is not None and int(vb.shape[1]) > 1:
            vt = vb[:, :-1] & vb[:, 1:]
            if bool(vt.any()):
                tot = tot + F.mse_loss(
                    v_hat.transpose(1, 2)[:, :-1][vt],
                    v_seq.transpose(1, 2)[:, 1:].detach()[vt],
                )
    return tot / float(len(layers))


def _max_json_diff(a: Any, b: Any, path: str = "") -> tuple[float, str]:
    if isinstance(a, dict) and isinstance(b, dict):
        ka = {k for k in a if k not in _REPEAT_IGNORE_KEYS}
        kb = {k for k in b if k not in _REPEAT_IGNORE_KEYS}
        if ka != kb:
            missing = sorted(ka ^ kb)
            return float("inf"), f"{path}.{missing[0]}"
        mx, mp_str = 0.0, ""
        for k in sorted(ka):
            d, p = _max_json_diff(a[k], b[k], f"{path}.{k}")
            if d > mx:
                mx, mp_str = d, p
        return mx, mp_str
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return float("inf"), path
        mx, mp_str = 0.0, ""
        for idx, (va, vb) in enumerate(zip(a, b)):
            d, p = _max_json_diff(va, vb, f"{path}[{idx}]")
            if d > mx:
                mx, mp_str = d, p
        return mx, mp_str
    if isinstance(a, bool) or isinstance(b, bool) or a is None or b is None or isinstance(a, str) or isinstance(b, str):
        if a != b or type(a) is not type(b):
            return float("inf"), path
        return 0.0, ""
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)), path
    return float("inf"), path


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
    keyed = [(len(ex.input_ids) + int(rng.integers(0, 24)), int(rng.integers(0, 1 << 30)), i) for i, ex in enumerate(examples)]
    keyed.sort()
    ordered = [examples[i] for _, _, i in keyed]
    batches = [ordered[k : k + batch_size] for k in range(0, n, batch_size)]
    perm = rng.permutation(len(batches))
    return [batches[int(p)] for p in perm]


def _bb_eval_batch_size(tier_name: str, split_name: str, base_arm: str) -> int:
    is_xl = tier_name in ("L_4M", "XL_10M")
    if split_name in ("val_short_haystack", "0k", "1k"):
        return 32 if tier_name == "XL_10M" else 64
    if split_name == "4k":
        return 16 if is_xl else 32
    if split_name == "16k":
        return 8 if tier_name == "XL_10M" else (16 if tier_name == "L_4M" else 32)
    if tier_name == "XL_10M":
        return 2 if base_arm == "CausalTF-RoPE-Fair" else 4
    if tier_name == "L_4M":
        return 4 if base_arm == "CausalTF-RoPE-Fair" else 8
    return 8 if base_arm == "CausalTF-RoPE-Fair" else 16


@torch.no_grad()
def eval_neural_bb(
    model: torch.nn.Module,
    examples: list[BabilongExample] | list[BabilongDistractorExample],
    dev: torch.device,
    block_size: int,
    batch_size: int = 64,
) -> np.ndarray:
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


def _summarize_metrics(logits: np.ndarray, labels: np.ndarray, t_val: float) -> dict[str, Any]:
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


@torch.no_grad()
def extract_beta_stats_val_haystack(
    model: IMMUnifiedV126Model | IMMControlV123,
    examples: list[BabilongDistractorExample],
    dev: torch.device,
    block_size: int,
    batch_size: int = 64,
) -> dict[str, Any]:
    """Post-eval beta_t & effective g = beta * r_kv selectivity diagnostic on val_short_haystack."""
    was_training = model.training
    model.eval()
    h_cab = int(model.h_cab)
    ratio = int(block_size) // 8
    assert int(block_size) % 8 == 0 and ratio >= 1

    fact_head_vals: list[torch.Tensor] = []
    dist_head_vals: list[torch.Tensor] = []
    all_valid_vals: list[torch.Tensor] = []
    fact_g_vals: list[torch.Tensor] = []
    dist_g_vals: list[torch.Tensor] = []
    fact_gsum_vals: list[torch.Tensor] = []
    dist_gsum_vals: list[torch.Tensor] = []

    for off in range(0, len(examples), batch_size):
        chunk = examples[off : off + batch_size]
        inp, _ = collate_babilong_batch(chunk, device=dev, block_size=block_size)
        b_stats = model.extract_beta_stats(inp)
        beta_h = b_stats["beta_heads"]
        valid_blk = b_stats["valid_blk"]

        f_8, d_8 = collate_babilong_diagnostic_masks(chunk, device=dev)
        b_sz = int(inp.shape[0])
        pad8 = (int(inp.shape[1]) // 8) - int(f_8.shape[1])
        if pad8 > 0:
            f_8 = F.pad(f_8, (pad8, 0))
            d_8 = F.pad(d_8, (pad8, 0))
        if ratio > 1:
            f_blk = f_8.view(b_sz, -1, ratio).any(dim=-1)
            d_blk = d_8.view(b_sz, -1, ratio).any(dim=-1)
            fact_blk = (f_blk & (~d_blk)) & valid_blk
            dist_blk = (d_blk & (~f_blk)) & valid_blk
        else:
            fact_blk = f_8 & valid_blk
            dist_blk = d_8 & valid_blk

        beta_bh = beta_h.transpose(1, 2)
        if bool(fact_blk.any()):
            fact_head_vals.append(beta_bh[fact_blk].detach().cpu())
        if bool(dist_blk.any()):
            dist_head_vals.append(beta_bh[dist_blk].detach().cpu())
        if bool(valid_blk.any()):
            all_valid_vals.append(beta_bh[valid_blk].detach().cpu())

        if "g_eff" in b_stats and "g_eff_sum" in b_stats:
            g_eff = b_stats["g_eff"]
            g_sum = b_stats["g_eff_sum"]
            if bool(fact_blk.any()):
                fact_g_vals.append(g_eff[fact_blk].detach().cpu())
                fact_gsum_vals.append(g_sum[fact_blk].detach().cpu())
            if bool(dist_blk.any()):
                dist_g_vals.append(g_eff[dist_blk].detach().cpu())
                dist_gsum_vals.append(g_sum[dist_blk].detach().cpu())

    if was_training:
        model.train()

    f_cat = torch.cat(fact_head_vals, dim=0) if fact_head_vals else torch.zeros(1, h_cab)
    d_cat = torch.cat(dist_head_vals, dim=0) if dist_head_vals else torch.zeros(1, h_cab)
    a_cat = torch.cat(all_valid_vals, dim=0) if all_valid_vals else torch.zeros(1, h_cab)

    f_head_mean = f_cat.double().mean(dim=0).numpy()
    d_head_mean = d_cat.double().mean(dim=0).numpy()
    diff_head = f_head_mean - d_head_mean

    f_mean_all = f_cat.double().mean(dim=1).numpy()
    d_mean_all = d_cat.double().mean(dim=1).numpy()
    mean_f = float(f_mean_all.mean())
    mean_d = float(d_mean_all.mean())

    out: dict[str, Any] = {
        "block_size": int(block_size),
        "mean_beta_fact": mean_f,
        "mean_beta_distractor": mean_d,
        "beta_diff_fact_minus_dist": float(mean_f - mean_d),
        "per_head_min_diff": _smallest(diff_head),
        "per_head_fact": [float(x) for x in f_head_mean.tolist()],
        "per_head_distractor": [float(x) for x in d_head_mean.tolist()],
        "per_head_diff": [float(x) for x in diff_head.tolist()],
        "std_beta_fact": float(f_mean_all.std(ddof=1)) if f_mean_all.size > 1 else 0.0,
        "std_beta_distractor": float(d_mean_all.std(ddof=1)) if d_mean_all.size > 1 else 0.0,
        "beta_low": float(a_cat.amin().item()),
        "beta_high": float(a_cat.amax().item()),
        "n_fact_blocks": int(f_cat.shape[0]) if fact_head_vals else 0,
        "n_distractor_blocks": int(d_cat.shape[0]) if dist_head_vals else 0,
    }
    if fact_g_vals and dist_g_vals:
        fg_cat = torch.cat(fact_g_vals, dim=0).double().numpy()
        dg_cat = torch.cat(dist_g_vals, dim=0).double().numpy()
        fgs_cat = torch.cat(fact_gsum_vals, dim=0).double().numpy()
        dgs_cat = torch.cat(dist_gsum_vals, dim=0).double().numpy()
        out["mean_g_eff_fact"] = float(fg_cat.mean())
        out["mean_g_eff_distractor"] = float(dg_cat.mean())
        out["g_eff_diff_fact_minus_dist"] = float(fg_cat.mean() - dg_cat.mean())
        out["mean_g_eff_sum_fact"] = float(fgs_cat.mean())
        out["mean_g_eff_sum_distractor"] = float(dgs_cat.mean())
        out["g_eff_sum_diff_fact_minus_dist"] = float(fgs_cat.mean() - dgs_cat.mean())
    return out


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
) -> tuple[torch.nn.Module, dict[str, Any]]:
    configure_determinism(int(seed) + 500 + int(arm_offset))
    enforce_strict_fp32()
    tcfg = gates["tiers"][tier_name]
    mod = build_v126_model(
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

    epochs = int(gates.get("smoke_epochs", 3) if smoke else gates.get("bb_epochs", 20))
    val_every = int(gates.get("val_every", 2))
    batch_size = int(gates.get("batch_size", 128))
    lr_base = float(tcfg.get("lr_base", gates.get("lr_base", 0.0028)))
    wd = float(gates.get("babilong_weight_decay", 0.01))
    aux_w = float(gates.get("aux_mse_weight", 0.3))
    beta_w = float(gates.get("beta_sparsity_weight", 0.005))
    mix_prob = float(gates.get("distractor_mix_prob", 0.75))
    seq_limit = int(gates.get("max_train_seq_len", MAX_TRAIN_SEQ_LEN))
    t_grid = [float(t) for t in gates.get("t_grid", [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0])]

    n_train = len(ds["bb_train_raw"])
    est_b = (n_train + batch_size - 1) // batch_size
    opt = build_mup_optimizer_v126(
        mod, lr_base=lr_base, weight_decay=wd, beta_shared_power=float(gates.get("beta_shared_power", 0.5))
    )
    sched = _build_warmup_cosine_scheduler(
        opt,
        total_steps=epochs * est_b,
        warmup_frac=float(gates.get("warmup_frac", 0.05)),
        min_lr_ratio=float(gates.get("min_lr_ratio", 0.05)),
    )

    best_comp = -1.0
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    is_imm = isinstance(mod, (IMMUnifiedV126Model, IMMControlV123))
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        mod.train()
        ep_exs = build_babilong_distractor_epoch_1_26(ds, seed=int(seed), epoch=ep, mix_prob=mix_prob, seq_limit=seq_limit)
        ep_rng = np.random.default_rng(int(seed) * 100003 + int(ep) * 7919 + 83)
        batches = _make_length_bucketed_batches(ep_exs, batch_size, ep_rng)
        for chunk in batches:
            opt.zero_grad(set_to_none=True)
            inp, lbl = collate_babilong_batch(chunk, device=dev, block_size=block_size)
            logits = mod.forward_babilong(inp, compute_lm_loss=False)
            loss = F.cross_entropy(logits, lbl)
            if is_imm:
                loss = loss + aux_w * compute_aux_mse_v126(mod) + beta_w * mod._last_beta_mean
            assert torch.isfinite(loss).all()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
            opt.step()
            sched.step()

        if (ep % val_every == 0) or (ep == epochs):
            v0_lg = eval_neural_bb(mod, bb_val_0k, dev, block_size=block_size, batch_size=64)
            vsh_lg = eval_neural_bb(mod, bb_val_sh, dev, block_size=block_size, batch_size=64)
            v_comp = 0.5 * float(nll_acc_from_logits(v0_lg, bb_v0_y)["acc"]) + 0.5 * float(nll_acc_from_logits(vsh_lg, bb_vsh_y)["acc"])
            if v_comp > best_comp + 1e-12:
                best_comp = v_comp
                best_epoch = ep
                best_state = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}

    train_wall_s = float(time.perf_counter() - t0)
    assert best_state is not None
    mod.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    mod.eval()

    v0_best = eval_neural_bb(mod, bb_val_0k, dev, block_size=block_size, batch_size=64)
    vsh_best = eval_neural_bb(mod, bb_val_sh, dev, block_size=block_size, batch_size=64)
    v_comb_lg = np.concatenate([v0_best, vsh_best], axis=0)
    v_comb_y = np.concatenate([bb_v0_y, bb_vsh_y], axis=0)
    t_star, _ = fit_temperature_on_val(v_comb_lg, v_comb_y, t_grid=t_grid)

    meta = {
        "arm": arm_label,
        "base_arm": base_arm,
        "tier": tier_name,
        "block_size": int(block_size),
        "epochs": int(epochs),
        "best_epoch": int(best_epoch),
        "t_star": float(t_star),
        "best_val_comp": float(best_comp),
        "val_0k_acc": float(nll_acc_from_logits(v0_best, bb_v0_y)["acc"]),
        "val_short_acc": float(nll_acc_from_logits(vsh_best, bb_vsh_y)["acc"]),
        "train_wall_s": train_wall_s,
    }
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
    is_imm = isinstance(mod, (IMMUnifiedV126Model, IMMControlV123))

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
    splits_out["val_short_haystack"] = _summarize_metrics(vsh_best, bb_vsh_y, t_star)
    for lt in BABILONG_TEST_LENGTHS:
        exs_lt = ds["babilong"]["test"][lt]
        y_lt = np.asarray([e.label for e in exs_lt], dtype=np.int64)
        bs_ev = _bb_eval_batch_size(tier_name, lt, base_arm)
        try:
            lg_lt = eval_neural_bb(mod, exs_lt, dev, block_size=block_size, batch_size=bs_ev)
            splits_out[lt] = _summarize_metrics(lg_lt, y_lt, t_star)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            splits_out[lt] = {"oom": True, "acc": None, "cal_nll": None, "n": len(exs_lt)}

    lg_1 = eval_neural_bb(mod, ds["babilong"]["test"]["0k"], dev, block_size=block_size, batch_size=32)
    lg_2 = eval_neural_bb(mod, ds["babilong"]["test"]["0k"], dev, block_size=block_size, batch_size=32)
    scram_gap = float(np.amax(np.abs(lg_1 - lg_2)))
    assert scram_gap == float(gates.get("y_test_scramble_gap_exact", 0.0))

    beta_diag = (
        extract_beta_stats_val_haystack(mod, bb_val_sh, dev, block_size=block_size, batch_size=64)
        if isinstance(mod, (IMMUnifiedV126Model, IMMControlV123))
        else None
    )
    o1_bytes: int | None = None
    if isinstance(mod, IMMUnifiedV126Model):
        o1_bytes = compute_o1_state_bytes_v126(int(tcfg["H_cab"]), int(mod.l_cab))
    elif isinstance(mod, IMMControlV123):
        o1_bytes = compute_o1_state_bytes_v123(int(tcfg.get("H_cab_ctrl", 1)))

    return {
        **meta,
        "future_peek_max": float(fp_max),
        "y_test_scramble_gap": float(scram_gap),
        "o1_state_bytes": o1_bytes,
        "beta_diag_val_short_haystack": beta_diag,
        "splits": splits_out,
    }


def _train_eval_bb_arm(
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
) -> dict[str, Any]:
    mod, meta = _train_bb_model_core(
        arm_label, base_arm, tier_name, block_size, ds, seed, arm_offset, gates, dev, smoke=smoke
    )
    return _eval_bb_trained_model(mod, meta, ds, gates, dev)


def _train_core_arm_126(
    model: torch.nn.Module,
    arm_name: str,
    suite: dict[str, dict[str, Any]],
    seed: int,
    seed_offset: int,
    gates: dict[str, Any],
    dev: torch.device,
    smoke: bool = False,
) -> dict[str, Any]:
    """Train one Core_88k arm on S1..S4 with exact unified Core pipeline (beta_sparsity_weight=0.005)."""
    enforce_strict_fp32()
    configure_determinism(int(seed) + int(seed_offset))
    enforce_strict_fp32()
    model = model.to(dev)

    tr_data = {}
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

    epochs = int(gates.get("smoke_epochs", 3) if smoke else gates.get("core_epochs", 18))
    batch_size = int(gates.get("core_batch_size", 128))
    aux_w = float(gates.get("aux_mse_weight", 0.3))
    beta_w = float(gates.get("core_beta_sparsity_weight", gates.get("beta_sparsity_weight", 0.005)))
    wd = float(gates.get("core_weight_decay", 0.001))

    decay_params, nodecay_params = [], []
    no_decay_toks = ("bias", "ln", "theta_q", "gamma_attn", "eta_crys", "b_beta", "log_temp")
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

    is_imm_v126 = isinstance(model, IMMCoreV126Model)
    is_j2_ref = isinstance(model, IMMCoreSnapModel)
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
                if is_imm_v126 or is_j2_ref:
                    lg = model.forward_stream(xb, rmb, eager_reference=False, soft_routing=True)
                    ce_pred = F.cross_entropy(lg[em], yb[em])
                    v_seq = model._last_v_seq
                    u_seq = model._last_u_seq
                    assert v_seq is not None and u_seq is not None
                    obs_m = vm & hob
                    obs_fn = model.obs_readout if is_imm_v126 else model.readout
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
                    beta_reg = (
                        beta_w * model._last_beta.squeeze(-1)[vm].mean()
                        if (model._last_beta is not None and vm.any())
                        else v_seq.new_zeros(())
                    )
                    aux_mse = compute_aux_mse_v126(model) if is_imm_v126 else model._last_aux_mse
                    loss = ce_pred + aux_w * aux_mse + 0.5 * ce_obs + 0.3 * ce_act + 0.05 * (adv_s + adv_a) + beta_reg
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

    model.eval()
    return {
        "loss_first": float(loss_first),
        "loss_last": float(loss_last),
        "train_wall_s": float(time.perf_counter() - t0),
    }


@torch.no_grad()
def _eval_core_model(
    model: torch.nn.Module,
    arm_name: str,
    stream_tokens: torch.Tensor,
    reset_flags: torch.Tensor,
    eager_reference: bool = False,
) -> dict[str, Any]:
    enforce_strict_fp32()
    t0 = time.perf_counter()
    is_imm = isinstance(model, (IMMCoreV126Model, IMMCoreSnapModel))
    if is_imm:
        lg = model.forward_stream(stream_tokens, reset_flags, eager_reference=eager_reference, soft_routing=False)
    else:
        lg = model.forward_stream(stream_tokens, reset_flags)
    if stream_tokens.is_cuda:
        torch.cuda.synchronize(stream_tokens.device)
    ms_per_step = (time.perf_counter() - t0) * 1000.0 / float(stream_tokens.shape[1] if stream_tokens.shape[1] > 0 else 1)

    if is_imm:
        lam_slots = model._last_lam_slots
        assert lam_slots is not None
        lam_sym = 0.5 * (lam_slots + lam_slots.transpose(-1, -2))
        evals = torch.linalg.eigvalsh(lam_sym)
        nan_inf = 0 if (torch.isfinite(lg).all() and torch.isfinite(evals).all()) else 1
        min_eig_lam_eff = float(evals.amin().item())
        valid_blk = (stream_tokens != 0).any(dim=-1)
        if model._last_beta is not None and bool(valid_blk.any()):
            mean_beta = float(model._last_beta.squeeze(-1)[valid_blk].mean().item())
        else:
            mean_beta = 1.0
        mean_g_eff: float | None = None
        if isinstance(model, IMMCoreV126Model) and model._last_g_eff is not None and bool(valid_blk.any()):
            mean_g_eff = float(model._last_g_eff.mean(dim=(1, 3))[valid_blk].mean().item())
        o1_bytes: int | None = (
            compute_o1_state_bytes_v126(int(model.h_cab), int(model.l_cab))
            if isinstance(model, IMMCoreV126Model)
            else compute_o1_state_bytes_v121()
        )
    else:
        nan_inf = 0 if torch.isfinite(lg).all() else 1
        min_eig_lam_eff = None
        mean_beta = None
        mean_g_eff = None
        o1_bytes = None

    return {
        "logits": lg.detach().cpu().numpy(),
        "o1_state_bytes": o1_bytes,
        "min_eig_lam_eff": min_eig_lam_eff,
        "mean_beta": mean_beta,
        "mean_g_eff": mean_g_eff,
        "nan_inf_count": int(nan_inf),
        "ms_per_step": float(ms_per_step),
    }


def _run_pool_1c_core_seed(
    seed: int,
    repeat: bool,
    smoke: bool,
    gates: dict[str, Any],
    dev: torch.device,
) -> dict[str, Any]:
    """Pool 1C: Core_88k (S1..S4 & 2A T=512/2048) with canonical Gate 1C arms."""
    configure_determinism(int(seed))
    enforce_strict_fp32()
    suite = build_stress_suite(int(seed))
    val_in = {sk: prepare_stress_inputs(suite[sk]["val"], dev) for sk in ("S1", "S2", "S3", "S4")}
    test_in = {sk: prepare_stress_inputs(suite[sk]["test"], dev) for sk in ("S1", "S2", "S3", "S4")}

    core_arms = ("IMM-v126-Core", "J2-Ref", "GatedDeltaNetCoreSnapModel", "CausalTFRoPECoreSnapModel")
    models_by_arm: dict[str, torch.nn.Module] = {}
    train_logs: dict[str, Any] = {}
    for idx, arm in enumerate(core_arms):
        m = build_v126_model(arm, "Core_88k", gates, device=dev)
        tr_log = _train_core_arm_126(m, arm, suite, seed, 1000 + idx, gates, dev, smoke=smoke)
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
        if isinstance(m, (IMMCoreV126Model, IMMCoreSnapModel)):
            xray["min_eig_lam_eff"] = _smallest([test_outs[sk]["min_eig_lam_eff"] for sk in ("S1", "S2", "S3", "S4")])
            xray["mean_beta"] = float(np.mean([test_outs[sk]["mean_beta"] for sk in ("S1", "S2", "S3", "S4")]))
            if isinstance(m, IMMCoreV126Model):
                xray["mean_g_eff"] = float(np.mean([test_outs[sk]["mean_g_eff"] for sk in ("S1", "S2", "S3", "S4")]))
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
    rng_2a = np.random.default_rng(int(seed) * 1000003 + 12603)
    t_sweep = [int(t) for t in gates.get("t_sweep", [512, 2048])]
    n_2a = int(gates.get("n_2a", 24))
    res_2a: dict[str, Any] = {}
    bytes_by_arm: dict[str, list[int]] = {arm: [] for arm in core_arms if arm in ("IMM-v126-Core", "J2-Ref")}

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
                "mean_beta": o_arm["mean_beta"],
                "mean_g_eff": o_arm["mean_g_eff"],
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
                sp: _summarize_metrics(
                    maj.predict_babilong(len(_split_exs(sp))),
                    np.asarray([e.label for e in _split_exs(sp)], dtype=np.int64),
                    t_maj,
                )
                for sp in _BB_EVAL_SPLITS
            }
        },
        "0p-LastMention": {
            "splits": {
                sp: _summarize_metrics(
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


def run_pool_seed(
    pool_name: str,
    seed: int,
    repeat: bool = False,
    smoke: bool = False,
    gates: dict[str, Any] | None = None,
    device_str: str = "cuda:0",
    ds: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run one seed for Stage-1 Pool 1A (S_250k), Pool 1B (L_4M), or Pool 1C (Core_88k)."""
    gates = load_gates(gates)
    dev = set_device(device_str)
    results_dir = Path(gates["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    tag = _seed_tag(seed, repeat=repeat, smoke=smoke)

    if pool_name == "1C":
        core_res = _run_pool_1c_core_seed(seed=seed, repeat=repeat, smoke=smoke, gates=gates, dev=dev)
        out: dict[str, Any] = {
            "stage": str(gates.get("stage", "v1_26_unify")),
            "pool": "1C",
            "tier": "Core_88k",
            "seed": int(seed),
            "repeat": bool(repeat),
            "smoke": bool(smoke),
            "public_beat_claim": False,
            "is_general_model": False,
            "gate_sha256": gate_sha256(),
            "device": device_report(),
            **core_res,
        }
        out_path = results_dir / f"micro_pool_1C_seed_{tag}.json"
        out_path.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        out["output_path"] = str(out_path)
        return out

    if ds is None:
        ds = load_v1_26_datasets(gates)

    bs = int(gates.get("block_size", 16))
    ctrl_bs = int(gates.get("control_block_size", 32))
    arms_out: dict[str, Any] = {}

    if pool_name == "1A":
        tier_name = "S_250k"
        specs = (
            ("IMM-v126", "IMM-v126", bs, 10),
            ("IMM-v123-Control", "IMM-v123-Control", ctrl_bs, 20),
            ("GatedDeltaNet-Fair", "GatedDeltaNet-Fair", bs, 30),
            ("CausalTF-RoPE-Fair", "CausalTF-RoPE-Fair", bs, 40),
        )
    elif pool_name == "1B":
        tier_name = "L_4M"
        specs = (
            ("IMM-v126", "IMM-v126", bs, 10),
            ("GatedDeltaNet-Fair", "GatedDeltaNet-Fair", bs, 30),
            ("CausalTF-RoPE-Fair", "CausalTF-RoPE-Fair", bs, 40),
        )
    else:
        raise ValueError(f"Unknown pool: {pool_name}")

    for label, base_arm, bs_v, off in specs:
        arms_out[label] = _train_eval_bb_arm(
            label, base_arm, tier_name, bs_v, ds, seed, off, gates, dev, smoke=smoke
        )

    arms_out.update(_zero_param_bb_arms(ds, gates))

    out = {
        "stage": str(gates.get("stage", "v1_26_unify")),
        "pool": pool_name,
        "tier": tier_name,
        "seed": int(seed),
        "repeat": bool(repeat),
        "smoke": bool(smoke),
        "public_beat_claim": False,
        "is_general_model": False,
        "gate_sha256": gate_sha256(),
        "device": device_report(),
        "arms": arms_out,
    }
    out_path = results_dir / f"micro_pool_{pool_name}_seed_{tag}.json"
    out_path.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    out["output_path"] = str(out_path)
    return out


def _aggregate_pool_1c(
    records: list[dict[str, Any]],
    gates: dict[str, Any],
    repeat_audit: dict[str, Any] | None,
    seeds: list[int],
    smoke: bool,
) -> dict[str, Any]:
    arm_names = list(records[0]["arms"].keys())
    summary: dict[str, Any] = {}
    comp_by_arm: dict[str, list[float]] = {}
    s14_keys = ("S1", "S2", "S3", "S4")
    t_keys = [str(int(t)) for t in gates.get("t_sweep", [512, 2048])]

    for arm in arm_names:
        comp_vals = [float(r["arms"][arm]["test_composite"]) for r in records]
        comp_by_arm[arm] = comp_vals
        val_vals = [float(r["arms"][arm]["val_composite"]) for r in records]
        slice_summary: dict[str, Any] = {}
        for sk in s14_keys:
            sub_keys = list(records[0]["arms"][arm]["test_slices"][sk].keys())
            slice_summary[sk] = {}
            for sub in sub_keys:
                accs = [float(r["arms"][arm]["test_slices"][sk][sub]["acc"]) for r in records]
                nlls = [float(r["arms"][arm]["test_slices"][sk][sub]["nll"]) for r in records]
                slice_summary[sk][sub] = {"acc": _mean_std_ddof1(accs), "nll": _mean_std_ddof1(nlls)}
        t2a_summary: dict[str, Any] = {}
        for tk in t_keys:
            all_accs = [float(r["audit_2A_stream_length"][tk]["arms"][arm]["all_acc"]) for r in records]
            fq_accs = [float(r["audit_2A_stream_length"][tk]["arms"][arm]["final_quarter_acc"]) for r in records]
            t2a_summary[tk] = {"all_acc": _mean_std_ddof1(all_accs), "final_quarter_acc": _mean_std_ddof1(fq_accs)}
        slopes = [float(r["slope_2048_512"][arm]) for r in records if arm in r.get("slope_2048_512", {})]
        summary[arm] = {
            "val_composite": _mean_std_ddof1(val_vals),
            "test_composite": _mean_std_ddof1(comp_vals),
            "test_slices": slice_summary,
            "audit_2A": t2a_summary,
            "slope_2048_512": _mean_std_ddof1(slopes),
        }

    primary_arm = arm_names[0]
    wilcoxon: dict[str, Any] = {}
    for rival in arm_names[1:]:
        diffs = np.asarray(comp_by_arm[primary_arm], dtype=np.float64) - np.asarray(comp_by_arm[rival], dtype=np.float64)
        by_2a: dict[str, Any] = {}
        for tk in t_keys:
            d2a = np.asarray(
                [
                    float(r["audit_2A_stream_length"][tk]["arms"][primary_arm]["final_quarter_acc"])
                    - float(r["audit_2A_stream_length"][tk]["arms"][rival]["final_quarter_acc"])
                    for r in records
                ],
                dtype=np.float64,
            )
            by_2a[tk] = {
                "fq_diff_mean": float(d2a.mean()),
                "fq_diff_std_ddof1": float(d2a.std(ddof=1)) if d2a.size > 1 else 0.0,
                "p_wilcoxon_2sided": float(exact_wilcoxon_two_sided(d2a)),
            }
        wilcoxon[rival] = {
            "test_composite_mean_diff": float(diffs.mean()),
            "test_composite_std_ddof1": float(diffs.std(ddof=1)) if diffs.size > 1 else 0.0,
            "p_wilcoxon_2sided": float(exact_wilcoxon_two_sided(diffs)),
            "audit_2A_fq": by_2a,
            "n_seeds": int(diffs.size),
        }

    return {
        "stage": str(gates.get("stage", "v1_26_unify")),
        "pool": "1C",
        "tier": "Core_88k",
        "smoke": bool(smoke),
        "n_seeds": len(seeds),
        "seeds": seeds,
        "primary_arm": primary_arm,
        "arms": summary,
        "exact_wilcoxon_2_10": wilcoxon,
        "repeat_audit": repeat_audit,
        "public_beat_claim": False,
        "is_general_model": False,
    }


def aggregate_pool(pool_name: str, gates: dict[str, Any] | None = None, smoke: bool = False) -> dict[str, Any]:
    """Aggregate Stage-1 N=10 seeds (51..60) + 51_repeat with exact 2^10 Wilcoxon (incl. Gate 1B-a 4M vs 250k)."""
    gates = load_gates(gates)
    results_dir = Path(gates["results_dir"])
    seeds = [int(gates["smoke_seed"])] if smoke else [int(s) for s in gates["funnel_seeds"]]
    tag_suffix = "_smoke" if smoke else ""
    paths = [results_dir / f"micro_pool_{pool_name}_seed_{s}{tag_suffix}.json" for s in seeds]
    if not all(p.exists() for p in paths):
        missing = [str(p) for p in paths if not p.exists()]
        raise FileNotFoundError(f"Missing pool {pool_name} seed outputs: {missing}")

    records = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
    rep_seed = int(gates.get("repeat_seed_stage1", gates.get("repeat_seed", 51)))
    rep_path = results_dir / f"micro_pool_{pool_name}_seed_{rep_seed}_repeat.json"
    repeat_audit = None
    if (not smoke) and rep_path.exists():
        base_r = next((r for r in records if int(r["seed"]) == rep_seed), None)
        if base_r is not None:
            rep_r = json.loads(rep_path.read_text(encoding="utf-8"))
            d_val, d_path = _max_json_diff(base_r, rep_r)
            repeat_audit = {"max_diff": float(d_val), "path": d_path, "exact": d_val <= float(gates["repeat_diff_max"])}

    if pool_name == "1C":
        out = _aggregate_pool_1c(records, gates, repeat_audit, seeds, smoke)
        out_path = results_dir / f"micro_pool_1C_summary{'_smoke' if smoke else ''}.json"
        out_path.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        out["output_path"] = str(out_path)
        return out

    arm_names = list(records[0]["arms"].keys())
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
        entry: dict[str, Any] = {
            "by_split": by_sp,
            "composite_acc": _mean_std_ddof1(comp_accs),
            "composite_cal_nll": _mean_std_ddof1(comp_nlls),
        }
        if records[0]["arms"][arm].get("beta_diag_val_short_haystack") is not None:
            b_diffs = [float(r["arms"][arm]["beta_diag_val_short_haystack"]["beta_diff_fact_minus_dist"]) for r in records]
            b_facts = [float(r["arms"][arm]["beta_diag_val_short_haystack"]["mean_beta_fact"]) for r in records]
            b_dists = [float(r["arms"][arm]["beta_diag_val_short_haystack"]["mean_beta_distractor"]) for r in records]
            diag_entry: dict[str, Any] = {
                "mean_beta_fact": _mean_std_ddof1(b_facts),
                "mean_beta_distractor": _mean_std_ddof1(b_dists),
                "beta_diff_fact_minus_dist": _mean_std_ddof1(b_diffs),
                "seeds_ge_0_15": int(sum(1 for d in b_diffs if d >= 0.15)),
            }
            if "g_eff_diff_fact_minus_dist" in records[0]["arms"][arm]["beta_diag_val_short_haystack"]:
                g_diffs = [float(r["arms"][arm]["beta_diag_val_short_haystack"]["g_eff_diff_fact_minus_dist"]) for r in records]
                diag_entry["g_eff_diff_fact_minus_dist"] = _mean_std_ddof1(g_diffs)
            entry["beta_diag_val_short_haystack"] = diag_entry
        summary[arm] = entry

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

    gate_1ba_vs_1a: dict[str, Any] | None = None
    if pool_name == "1B":
        paths_1a = [results_dir / f"micro_pool_1A_seed_{s}{tag_suffix}.json" for s in seeds]
        if all(p.exists() for p in paths_1a):
            recs_1a = [json.loads(p.read_text(encoding="utf-8")) for p in paths_1a]
            by_sp_1ba: dict[str, Any] = {}
            comp_1a: list[float] = []
            comp_1b: list[float] = list(seed_means["IMM-v126"])
            comp_nll_1a: list[float] = []
            comp_nll_1b: list[float] = list(seed_nlls["IMM-v126"])
            for r in recs_1a:
                comp_1a.append(
                    float(np.mean([float(r["arms"]["IMM-v126"]["splits"][sp]["acc"]) for sp in split_names if not r["arms"]["IMM-v126"]["splits"][sp].get("oom")]))
                )
                comp_nll_1a.append(
                    float(np.mean([float(r["arms"]["IMM-v126"]["splits"][sp]["cal_nll"]) for sp in split_names if not r["arms"]["IMM-v126"]["splits"][sp].get("oom")]))
                )
            for sp in split_names:
                a_4m = np.asarray([float(r["arms"]["IMM-v126"]["splits"][sp]["acc"]) for r in records], dtype=np.float64)
                a_250k = np.asarray([float(r["arms"]["IMM-v126"]["splits"][sp]["acc"]) for r in recs_1a], dtype=np.float64)
                n_4m = np.asarray([float(r["arms"]["IMM-v126"]["splits"][sp]["cal_nll"]) for r in records], dtype=np.float64)
                n_250k = np.asarray([float(r["arms"]["IMM-v126"]["splits"][sp]["cal_nll"]) for r in recs_1a], dtype=np.float64)
                da, dn = a_4m - a_250k, n_4m - n_250k
                by_sp_1ba[sp] = {
                    "acc_diff_mean": float(da.mean()),
                    "acc_diff_std_ddof1": float(da.std(ddof=1)) if da.size > 1 else 0.0,
                    "acc_p_wilcoxon_2sided": float(exact_wilcoxon_two_sided(da)),
                    "cal_nll_diff_mean": float(dn.mean()),
                    "cal_nll_diff_std_ddof1": float(dn.std(ddof=1)) if dn.size > 1 else 0.0,
                    "cal_nll_p_wilcoxon_2sided": float(exact_wilcoxon_two_sided(dn)),
                }
            d_comp = np.asarray(comp_1b, dtype=np.float64) - np.asarray(comp_1a, dtype=np.float64)
            d_nll = np.asarray(comp_nll_1b, dtype=np.float64) - np.asarray(comp_nll_1a, dtype=np.float64)
            gate_1ba_vs_1a = {
                "composite_acc_diff_mean": float(d_comp.mean()),
                "composite_acc_diff_std_ddof1": float(d_comp.std(ddof=1)) if d_comp.size > 1 else 0.0,
                "composite_acc_p_wilcoxon_2sided": float(exact_wilcoxon_two_sided(d_comp)),
                "composite_cal_nll_diff_mean": float(d_nll.mean()),
                "composite_cal_nll_diff_std_ddof1": float(d_nll.std(ddof=1)) if d_nll.size > 1 else 0.0,
                "composite_cal_nll_p_wilcoxon_2sided": float(exact_wilcoxon_two_sided(d_nll)),
                "by_split": by_sp_1ba,
            }

    out = {
        "stage": str(gates.get("stage", "v1_26_unify")),
        "pool": pool_name,
        "tier": str(records[0].get("tier", "")),
        "smoke": bool(smoke),
        "n_seeds": len(seeds),
        "seeds": seeds,
        "primary_arm": primary_arm,
        "arms": summary,
        "exact_wilcoxon_2_10": wilcoxon_vs_primary,
        "gate_1ba_4M_vs_250k_wilcoxon": gate_1ba_vs_1a,
        "repeat_audit": repeat_audit,
        "public_beat_claim": False,
        "is_general_model": False,
    }
    out_path = results_dir / f"micro_pool_{pool_name}_summary{'_smoke' if smoke else ''}.json"
    out_path.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    out["output_path"] = str(out_path)
    return out


# ======================================================================
# Stage-2 4-Tier Bridge (GPU 0 train -> ckpt -> GPU 1 eval + 32k bench)
# ======================================================================


def _bridge_specs(tier_name: str, gates: dict[str, Any]) -> tuple[tuple[str, str, int, int], ...]:
    bs = int(gates.get("block_size", 16))
    ctrl_bs = int(gates.get("control_block_size", 32))
    if tier_name == "S_250k":
        return (
            ("IMM-v126", "IMM-v126", bs, 10),
            ("IMM-v123-Control", "IMM-v123-Control", ctrl_bs, 20),
            ("GatedDeltaNet-Fair", "GatedDeltaNet-Fair", bs, 30),
            ("CausalTF-RoPE-Fair", "CausalTF-RoPE-Fair", bs, 40),
        )
    return (
        ("IMM-v126", "IMM-v126", bs, 10),
        ("GatedDeltaNet-Fair", "GatedDeltaNet-Fair", bs, 30),
        ("CausalTF-RoPE-Fair", "CausalTF-RoPE-Fair", bs, 40),
    )


def _sha256_file_local(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            blk = f.read(1 << 20)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def run_bridge_train_tier_seed(
    tier_name: str,
    seed: int,
    repeat: bool = False,
    smoke: bool = False,
    gates: dict[str, Any] | None = None,
    device_str: str = "cuda:0",
    ds: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Train all arms for (tier_name, seed) on GPU 0 and save checkpoint bundle for GPU 1 eval."""
    gates = load_gates(gates)
    dev = set_device(device_str)
    if ds is None:
        ds = load_v1_26_datasets(gates)
    ckpt_dir = Path(gates["ckpt_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    tag = _seed_tag(seed, repeat=repeat, smoke=smoke)
    ckpt_path = ckpt_dir / f"bridge_{tier_name}_seed_{tag}.pt"

    arm_payloads: dict[str, Any] = {}
    for label, base_arm, bs_v, off in _bridge_specs(tier_name, gates):
        mod, meta = _train_bb_model_core(
            label, base_arm, tier_name, bs_v, ds, seed, off, gates, dev, smoke=smoke
        )
        arm_payloads[label] = {
            "meta": meta,
            "state_dict": {k: v.detach().cpu() for k, v in mod.state_dict().items()},
        }
        del mod
        torch.cuda.empty_cache()

    bundle = {
        "stage": str(gates.get("stage", "v1_26_unify")),
        "tier": tier_name,
        "seed": int(seed),
        "repeat": bool(repeat),
        "smoke": bool(smoke),
        "gate_sha256": gate_sha256(),
        "train_device": device_report(),
        "arms": arm_payloads,
    }
    torch.save(bundle, ckpt_path)
    return {
        "tier": tier_name,
        "seed": int(seed),
        "repeat": bool(repeat),
        "smoke": bool(smoke),
        "ckpt_path": str(ckpt_path),
        "ckpt_sha256": _sha256_file_local(ckpt_path),
    }


def _bench_32k_eval_device(
    mod: torch.nn.Module,
    dev: torch.device,
    block_size: int,
) -> dict[str, Any]:
    from imm_v1_26_unify.napkin_probes_1_26 import _time_32k_forward

    t_tok = 32768
    inp_b1 = torch.randint(4, 2000, (1, t_tok), device=dev, dtype=torch.int64)
    inp_b4 = torch.randint(4, 2000, (4, t_tok), device=dev, dtype=torch.int64)
    return {
        "B1": _time_32k_forward(mod, inp_b1, dev),
        "B4": _time_32k_forward(mod, inp_b4, dev),
        "block_size": int(block_size),
        "L_blk": int(t_tok // block_size),
    }


def run_bridge_eval_tier_seed(
    tier_name: str,
    seed: int,
    repeat: bool = False,
    smoke: bool = False,
    gates: dict[str, Any] | None = None,
    device_str: str = "cuda:0",
    ds: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load trained bridge checkpoint and run full eval + 32k bench (intended for GPU 1 RTX 3060)."""
    gates = load_gates(gates)
    dev = set_device(device_str)
    if ds is None:
        ds = load_v1_26_datasets(gates)
    ckpt_dir = Path(gates["ckpt_dir"])
    results_dir = Path(gates["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    tag = _seed_tag(seed, repeat=repeat, smoke=smoke)
    ckpt_path = ckpt_dir / f"bridge_{tier_name}_seed_{tag}.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing bridge checkpoint: {ckpt_path}")

    bundle = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    arms_out: dict[str, Any] = {}
    bench_32k: dict[str, Any] = {}

    for label, base_arm, bs_v, _ in _bridge_specs(tier_name, gates):
        payload = bundle["arms"][label]
        meta = dict(payload["meta"])
        mod = build_v126_model(
            base_arm,
            tier_name,
            gates,
            device=dev,
            task="babilong",
            block_size_override=bs_v,
            enforce_band=(base_arm != "IMM-v123-Control"),
        )
        mod.load_state_dict({k: v.to(dev) for k, v in payload["state_dict"].items()})
        arms_out[label] = _eval_bb_trained_model(mod, meta, ds, gates, dev)
        bench_32k[label] = _bench_32k_eval_device(mod, dev, bs_v)
        del mod
        torch.cuda.empty_cache()

    arms_out.update(_zero_param_bb_arms(ds, gates))
    out = {
        "stage": str(gates.get("stage", "v1_26_unify")),
        "bridge": True,
        "tier": tier_name,
        "seed": int(seed),
        "repeat": bool(repeat),
        "smoke": bool(smoke),
        "public_beat_claim": False,
        "is_general_model": False,
        "gate_sha256": gate_sha256(),
        "ckpt_path": str(ckpt_path),
        "ckpt_sha256": _sha256_file_local(ckpt_path),
        "eval_device": device_report(),
        "arms": arms_out,
        "bench_32k": bench_32k,
    }
    out_path = results_dir / f"bridge_{tier_name}_seed_{tag}.json"
    out_path.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    out["output_path"] = str(out_path)
    return out


def aggregate_bridge(gates: dict[str, Any] | None = None, smoke: bool = False) -> dict[str, Any]:
    """Aggregate Stage-2 4-tier bridge (S_250k..XL_10M, seeds=[209,210,211] + 209_repeat)."""
    gates = load_gates(gates)
    results_dir = Path(gates["results_dir"])
    tiers = list(gates.get("tier_order", ["S_250k", "M_1M", "L_4M", "XL_10M"]))
    seeds = [int(gates["smoke_seed"])] if smoke else [int(s) for s in gates["bridge_seeds"]]
    rep_seed = int(gates.get("repeat_seed_stage2", 209))
    tag_suffix = "_smoke" if smoke else ""

    by_tier: dict[str, Any] = {}
    repeat_audits: dict[str, Any] = {}
    for tn in tiers:
        paths = [results_dir / f"bridge_{tn}_seed_{s}{tag_suffix}.json" for s in seeds]
        if not all(p.exists() for p in paths):
            missing = [str(p) for p in paths if not p.exists()]
            raise FileNotFoundError(f"Missing bridge outputs for {tn}: {missing}")
        records = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
        rep_path = results_dir / f"bridge_{tn}_seed_{rep_seed}_repeat.json"
        if (not smoke) and rep_path.exists():
            base_r = next((r for r in records if int(r["seed"]) == rep_seed), None)
            if base_r is not None:
                rep_r = json.loads(rep_path.read_text(encoding="utf-8"))
                d_val, d_path = _max_json_diff(base_r, rep_r)
                repeat_audits[tn] = {"max_diff": float(d_val), "path": d_path, "exact": d_val <= float(gates["repeat_diff_max"])}

        arm_names = list(records[0]["arms"].keys())
        split_names = list(records[0]["arms"][arm_names[0]]["splits"].keys())
        tier_arms: dict[str, Any] = {}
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
            tier_arms[arm] = {
                "by_split": by_sp,
                "composite_acc": _mean_std_ddof1(comp_accs),
                "composite_cal_nll": _mean_std_ddof1(comp_nlls),
            }
        by_tier[tn] = {"arms": tier_arms, "n_seeds": len(seeds), "seeds": seeds}

    out = {
        "stage": str(gates.get("stage", "v1_26_unify")),
        "bridge": True,
        "smoke": bool(smoke),
        "tiers": tiers,
        "by_tier": by_tier,
        "repeat_audits": repeat_audits,
        "public_beat_claim": False,
        "is_general_model": False,
    }
    out_path = results_dir / f"bridge_summary{'_smoke' if smoke else ''}.json"
    out_path.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    out["output_path"] = str(out_path)
    return out


def _pool_worker(args: tuple[str, int, bool, bool, str]) -> dict[str, Any]:
    pool_name, seed, repeat, smoke, dev_str = args
    return run_pool_seed(pool_name, seed, repeat=repeat, smoke=smoke, device_str=dev_str)


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 1.26 Micro-Pool Statistical Funnel Runner")
    p.add_argument("--stage", default="run", choices=("run", "aggregate", "all"))
    p.add_argument("--aggregate", action="store_true")
    p.add_argument("--pool", required=True, choices=("1A", "1B", "1C", "all"))
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--seeds", nargs="+", type=int, default=None)
    p.add_argument("--repeat", action="store_true")
    p.add_argument("--include-repeat", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()

    gates = load_gates()
    pools = ("1A", "1B", "1C") if args.pool == "all" else (args.pool,)

    if args.aggregate or args.stage == "aggregate":
        for pn in pools:
            out = aggregate_pool(pn, gates=gates, smoke=bool(args.smoke))
            print(f"[1.26-pool-{pn}-agg] saved -> {out['output_path']}")
        return

    if args.smoke:
        seed = int(args.seed) if args.seed is not None else int(gates["smoke_seed"])
        ds_shared = load_v1_26_datasets(gates) if any(pn in ("1A", "1B") for pn in pools) else None
        for pn in pools:
            out = run_pool_seed(pn, seed, repeat=False, smoke=True, gates=gates, device_str=args.device, ds=ds_shared)
            print(f"[1.26-pool-{pn}-smoke seed={seed}] -> {out['output_path']}")
        return

    seeds = args.seeds if args.seeds is not None else ([int(args.seed)] if args.seed is not None else [int(s) for s in gates["funnel_seeds"]])
    jobs = [(pn, int(s), bool(args.repeat), False, args.device) for pn in pools for s in seeds]
    if args.include_repeat or args.stage == "all":
        rep_s = int(gates.get("repeat_seed_stage1", gates.get("repeat_seed", 51)))
        for pn in pools:
            jobs.append((pn, rep_s, True, False, args.device))

    if int(args.workers) <= 1 or len(jobs) <= 1:
        ds_shared = load_v1_26_datasets(gates) if any(pn in ("1A", "1B") for pn in pools) else None
        for pn, s, rep, smk, dev_str in jobs:
            out = run_pool_seed(pn, s, repeat=rep, smoke=smk, gates=gates, device_str=dev_str, ds=ds_shared)
            print(f"[1.26-pool-{pn} seed={s} rep={rep}] -> {out['output_path']}", flush=True)
    else:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=int(args.workers), mp_context=ctx) as ex:
            list(ex.map(_pool_worker, jobs))
    if args.stage == "all":
        for pn in pools:
            out = aggregate_pool(pn, gates=gates, smoke=False)
            print(f"[1.26-pool-{pn}-agg] saved -> {out['output_path']}", flush=True)
    print(f"[1.26-pools] completed {len(jobs)} jobs")


if __name__ == "__main__":
    main()
