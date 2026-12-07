"""Stage 1.23 Hard Gate 1A Funnel: L_4M (d=256, H_cab=4) N=10 (51..60 + 51_repeat) + val_short_haystack beta_t selectivity."""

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

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

from imm_v1_11_1_stress.stats_utils import (
    compute_ece_15,
    configure_determinism,
    device_report,
    exact_wilcoxon_two_sided,
    fit_temperature_on_val,
    nll_acc_from_logits,
    set_device,
)
from imm_v1_23_funnel.datasets_1_23 import (
    BABILONG_TEST_LENGTHS,
    MAX_TRAIN_SEQ_LEN,
    BabilongDistractorExample,
    BabilongExample,
    build_babilong_distractor_epoch_1_23,
    collate_babilong_batch,
    collate_babilong_diagnostic_masks,
    load_v1_23_datasets,
)
from imm_v1_23_funnel.models_1_23 import (
    IMMMultiHeadV123Model,
    ZeroParamLastMention,
    ZeroParamMajority,
    build_mup_optimizer,
    build_v123_model,
    compute_o1_state_bytes_v123,
    enforce_strict_fp32,
)

enforce_strict_fp32()

GATES_PATH = Path(__file__).resolve().parent / "gates.json"
_EVAL_SPLITS: tuple[str, ...] = ("val_short_haystack",) + tuple(BABILONG_TEST_LENGTHS)

_REPEAT_IGNORE_KEYS = frozenset({
    "ms_per_query",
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
    "gpu_name",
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


def _eval_batch_size(split_name: str) -> int:
    if split_name in ("val_short_haystack", "0k", "1k"):
        return 64
    if split_name == "4k":
        return 32
    if split_name == "16k":
        return 16
    return 8


@torch.no_grad()
def _eval_neural_bb(
    model: torch.nn.Module,
    examples: list[BabilongExample] | list[BabilongDistractorExample],
    dev: torch.device,
    block_size: int,
    batch_size: int,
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
    logits_c = (logits - logits.mean(axis=-1, keepdims=True)) / float(t_val)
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
    model: IMMMultiHeadV123Model,
    examples: list[BabilongDistractorExample],
    dev: torch.device,
    block_size: int,
    batch_size: int = 64,
) -> dict[str, Any]:
    """Post-eval beta_t diagnostic on val_short_haystack (mean & per-head fact vs distractor)."""
    was_training = model.training
    model.eval()
    h_cab = int(model.h_cab)
    ratio = int(block_size) // 8
    assert int(block_size) % 8 == 0 and ratio >= 1

    fact_head_vals: list[torch.Tensor] = []
    dist_head_vals: list[torch.Tensor] = []
    all_valid_vals: list[torch.Tensor] = []

    for off in range(0, len(examples), batch_size):
        chunk = examples[off : off + batch_size]
        inp, _ = collate_babilong_batch(chunk, device=dev, block_size=block_size)
        _, u_seq, valid_blk, h_blk, _ = model.encode_dual_with_valid(inp)
        beta_h = model._compute_beta(u_seq, h_blk).squeeze(-1)  # [B, H_cab, T_blk]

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

        beta_bh = beta_h.transpose(1, 2)  # [B, T_blk, H_cab]
        if bool(fact_blk.any()):
            fact_head_vals.append(beta_bh[fact_blk].detach().cpu())
        if bool(dist_blk.any()):
            dist_head_vals.append(beta_bh[dist_blk].detach().cpu())
        if bool(valid_blk.any()):
            all_valid_vals.append(beta_bh[valid_blk].detach().cpu())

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

    return {
        "block_size": int(block_size),
        "beta_mode": str(model.beta_mode),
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


def _train_eval_l4m_arm(
    arm_label: str,
    block_size: int,
    ds: dict[str, Any],
    seed: int,
    arm_offset: int,
    gates: dict[str, Any],
    dev: torch.device,
    smoke: bool = False,
) -> dict[str, Any]:
    tier_name = "L_4M"
    configure_determinism(int(seed) + 500 + int(arm_offset))
    enforce_strict_fp32()
    tcfg = gates["tiers"][tier_name]

    mod = build_v123_model(
        arm_label,
        tier_name,
        gates,
        device=dev,
        task="babilong",
        block_size_override=block_size,
        use_lm_aux=False,
        enforce_band=(arm_label == "IMM-v123"),
    )
    assert isinstance(mod, IMMMultiHeadV123Model)

    bb_val_0k: list[BabilongExample] = ds["babilong"]["val"]
    bb_val_sh: list[BabilongDistractorExample] = ds["val_short_haystack"]
    bb_v0_y = np.asarray([e.label for e in bb_val_0k], dtype=np.int64)
    bb_vsh_y = np.asarray([e.label for e in bb_val_sh], dtype=np.int64)

    epochs = int(gates.get("smoke_epochs", 3) if smoke else gates.get("bb_epochs", 7))
    batch_size = int(gates.get("batch_size", 64))
    lr_base = float(tcfg.get("lr_base", 0.002))
    wd = float(gates.get("babilong_weight_decay", 0.01))
    aux_w = float(gates.get("aux_mse_weight", 0.3))
    beta_w = float(gates.get("beta_sparsity_weight", 0.005))
    mix_prob = float(gates.get("distractor_mix_prob", 0.75))
    seq_limit = int(gates.get("max_train_seq_len", MAX_TRAIN_SEQ_LEN))
    t_grid = [float(t) for t in gates.get("t_grid", [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0])]

    n_train = len(ds["bb_train_raw"])
    est_b = (n_train + batch_size - 1) // batch_size
    opt = build_mup_optimizer(
        mod,
        lr_base=lr_base,
        weight_decay=wd,
        beta_shared_power=float(gates.get("beta_shared_power", 0.5)),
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
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        mod.train()
        ep_exs = build_babilong_distractor_epoch_1_23(ds, seed=int(seed), epoch=ep, mix_prob=mix_prob, seq_limit=seq_limit)
        ep_rng = np.random.default_rng(int(seed) * 100003 + int(ep) * 7919 + 83)
        batches = _make_length_bucketed_batches(ep_exs, batch_size, ep_rng)
        for chunk in batches:
            opt.zero_grad(set_to_none=True)
            inp, lbl = collate_babilong_batch(chunk, device=dev, block_size=block_size)
            logits = mod.forward_babilong(inp, compute_lm_loss=False)
            loss = F.cross_entropy(logits, lbl) + aux_w * mod._last_aux_mse + beta_w * mod._last_beta_mean
            assert torch.isfinite(loss).all()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
            opt.step()
            sched.step()

        v0_lg = _eval_neural_bb(mod, bb_val_0k, dev, block_size=block_size, batch_size=64)
        vsh_lg = _eval_neural_bb(mod, bb_val_sh, dev, block_size=block_size, batch_size=64)
        v_comp = 0.5 * float(nll_acc_from_logits(v0_lg, bb_v0_y)["acc"]) + 0.5 * float(nll_acc_from_logits(vsh_lg, bb_vsh_y)["acc"])
        if v_comp > best_comp + 1e-12:
            best_comp = v_comp
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}

    train_wall_s = float(time.perf_counter() - t0)
    assert best_state is not None
    mod.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    mod.eval()

    # Symmetric val-tuned temperature T* on combined (val_0k + val_short_haystack)
    v0_best = _eval_neural_bb(mod, bb_val_0k, dev, block_size=block_size, batch_size=64)
    vsh_best = _eval_neural_bb(mod, bb_val_sh, dev, block_size=block_size, batch_size=64)
    v_comb_lg = np.concatenate([v0_best, vsh_best], axis=0)
    v_comb_y = np.concatenate([bb_v0_y, bb_vsh_y], axis=0)
    t_star, _ = fit_temperature_on_val(v_comb_lg, v_comb_y, t_grid=t_grid)

    # Anti-cheat future_peek <= 1e-5
    inp_s, _ = collate_babilong_batch(bb_val_0k[:8], device=dev, block_size=block_size)
    cut = inp_s.shape[1] - block_size
    inp_m = inp_s.clone()
    inp_m[:, cut:] = torch.randint(4, 200, (inp_s.shape[0], block_size), device=dev)
    with torch.no_grad():
        s1 = mod.encode_prefix(inp_s[:, :cut], compute_lm_loss=False)
        s2 = mod.encode_prefix(inp_m[:, :cut], compute_lm_loss=False)
        fp_max = float((s1["mu_slots"] - s2["mu_slots"]).abs().amax().item())
    assert fp_max <= float(gates.get("future_peek_max", 1e-5)), f"future_peek={fp_max}"

    # Evaluate val_short_haystack + 0k..32k
    splits_out: dict[str, Any] = {}
    splits_out["val_short_haystack"] = _summarize_metrics(vsh_best, bb_vsh_y, t_star)
    for lt in BABILONG_TEST_LENGTHS:
        exs_lt = ds["babilong"]["test"][lt]
        y_lt = np.asarray([e.label for e in exs_lt], dtype=np.int64)
        bs_ev = _eval_batch_size(lt)
        try:
            lg_lt = _eval_neural_bb(mod, exs_lt, dev, block_size=block_size, batch_size=bs_ev)
            splits_out[lt] = _summarize_metrics(lg_lt, y_lt, t_star)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            splits_out[lt] = {"oom": True, "acc": None, "cal_nll": None, "n": len(exs_lt)}

    # Repeat determinism / scramble check
    lg_1 = _eval_neural_bb(mod, ds["babilong"]["test"]["0k"], dev, block_size=block_size, batch_size=64)
    lg_2 = _eval_neural_bb(mod, ds["babilong"]["test"]["0k"], dev, block_size=block_size, batch_size=64)
    scram_gap = float(np.amax(np.abs(lg_1 - lg_2)))
    assert scram_gap == float(gates.get("y_test_scramble_gap_exact", 0.0))

    beta_diag = extract_beta_stats_val_haystack(mod, bb_val_sh, dev, block_size=block_size, batch_size=64)

    return {
        "arm": arm_label,
        "tier": tier_name,
        "d_model": int(tcfg["d_model"]),
        "H_cab": int(tcfg["H_cab"]),
        "block_size": int(block_size),
        "epochs": int(epochs),
        "best_epoch": int(best_epoch),
        "best_val_comp": float(best_comp),
        "t_star": float(t_star),
        "future_peek_max": float(fp_max),
        "y_test_scramble_gap": float(scram_gap),
        "o1_state_bytes": compute_o1_state_bytes_v123(int(tcfg["H_cab"])),
        "beta_diag_val_short_haystack": beta_diag,
        "splits": splits_out,
        "train_wall_s": train_wall_s,
    }


def run_seed_1a_d256(
    seed: int,
    repeat: bool = False,
    smoke: bool = False,
    gates: dict[str, Any] | None = None,
    device_str: str = "cuda:0",
    ds: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run one seed at L_4M (d=256, H_cab=4) for IMM-v123 (bs=32) vs IMM-v122-Snap (bs=8)."""
    gates = load_gates(gates)
    dev = set_device(device_str)
    assert dev.type == "cuda"
    if ds is None:
        ds = load_v1_23_datasets(gates)

    results_dir = Path(gates["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    tag = _seed_tag(seed, repeat=repeat, smoke=smoke)
    bs_v123 = int(gates.get("block_size", 32))

    arms_out: dict[str, Any] = {
        "IMM-v123": _train_eval_l4m_arm("IMM-v123", bs_v123, ds, seed, 10, gates, dev, smoke=smoke),
        "IMM-v122-Snap": _train_eval_l4m_arm("IMM-v122-Snap", 8, ds, seed, 20, gates, dev, smoke=smoke),
    }

    # 0-param empirical floors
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

    arms_out["0p-Majority"] = {
        "splits": {
            sp: _summarize_metrics(
                maj.predict_babilong(len(_split_exs(sp))),
                np.asarray([e.label for e in _split_exs(sp)], dtype=np.int64),
                t_maj,
            )
            for sp in _EVAL_SPLITS
        }
    }
    arms_out["0p-LastMention"] = {
        "splits": {
            sp: _summarize_metrics(
                np.concatenate(
                    [last_m.predict_babilong(np.asarray([e.input_ids], dtype=np.int64)) for e in _split_exs(sp)],
                    axis=0,
                ),
                np.asarray([e.label for e in _split_exs(sp)], dtype=np.int64),
                t_lm,
            )
            for sp in _EVAL_SPLITS
        }
    }

    out = {
        "stage": str(gates.get("stage", "v1_23_funnel")),
        "pool": "1A_d256",
        "tier": "L_4M",
        "d_model": 256,
        "H_cab": 4,
        "seed": int(seed),
        "repeat": bool(repeat),
        "smoke": bool(smoke),
        "public_beat_claim": False,
        "is_general_model": False,
        "gate_sha256": gate_sha256(),
        "device": device_report(),
        "arms": arms_out,
    }
    out_path = results_dir / f"micro_pool_1A_d256_seed_{tag}.json"
    out_path.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    out["output_path"] = str(out_path)
    return out


def aggregate_1a_d256(gates: dict[str, Any] | None = None, smoke: bool = False) -> dict[str, Any]:
    """Aggregate N=10 seeds (51..60) + 51_repeat for Hard Gate 1A (d=256, H_cab=4)."""
    gates = load_gates(gates)
    results_dir = Path(gates["results_dir"])
    seeds = [int(gates["smoke_seed"])] if smoke else [int(s) for s in gates["funnel_seeds"]]
    tag_suffix = "_smoke" if smoke else ""
    paths = [results_dir / f"micro_pool_1A_d256_seed_{s}{tag_suffix}.json" for s in seeds]
    if not all(p.exists() for p in paths):
        missing = [str(p) for p in paths if not p.exists()]
        raise FileNotFoundError(f"Missing 1A_d256 seed outputs: {missing}")

    records = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
    rep_seed = int(gates["repeat_seed"])
    rep_path = results_dir / f"micro_pool_1A_d256_seed_{rep_seed}_repeat.json"
    repeat_audit = None
    if (not smoke) and rep_path.exists():
        base_r = next((r for r in records if int(r["seed"]) == rep_seed), None)
        if base_r is not None:
            rep_r = json.loads(rep_path.read_text(encoding="utf-8"))
            d_val, d_path = _max_json_diff(base_r, rep_r)
            repeat_audit = {"max_diff": float(d_val), "path": d_path, "exact": d_val <= float(gates["repeat_diff_max"])}

    arm_names = list(records[0]["arms"].keys())
    arms_summary: dict[str, Any] = {}
    for arm in arm_names:
        by_sp: dict[str, Any] = {}
        for sp in _EVAL_SPLITS:
            accs = [float(r["arms"][arm]["splits"][sp]["acc"]) for r in records if not r["arms"][arm]["splits"][sp].get("oom")]
            nlls = [float(r["arms"][arm]["splits"][sp]["cal_nll"]) for r in records if not r["arms"][arm]["splits"][sp].get("oom")]
            by_sp[sp] = {"acc": _mean_std_ddof1(accs), "cal_nll": _mean_std_ddof1(nlls)}
        entry: dict[str, Any] = {"by_split": by_sp}
        if arm in ("IMM-v123", "IMM-v122-Snap"):
            b_diffs = [float(r["arms"][arm]["beta_diag_val_short_haystack"]["beta_diff_fact_minus_dist"]) for r in records]
            b_facts = [float(r["arms"][arm]["beta_diag_val_short_haystack"]["mean_beta_fact"]) for r in records]
            b_dists = [float(r["arms"][arm]["beta_diag_val_short_haystack"]["mean_beta_distractor"]) for r in records]
            b_hmin = [float(r["arms"][arm]["beta_diag_val_short_haystack"]["per_head_min_diff"]) for r in records]
            entry["beta_diag_val_short_haystack"] = {
                "mean_beta_fact": _mean_std_ddof1(b_facts),
                "mean_beta_distractor": _mean_std_ddof1(b_dists),
                "beta_diff_fact_minus_dist": _mean_std_ddof1(b_diffs),
                "per_head_min_diff": _mean_std_ddof1(b_hmin),
                "seeds_ge_0_15": int(sum(1 for d in b_diffs if d >= 0.15)),
                "per_seed_diffs": [float(d) for d in b_diffs],
            }
        arms_summary[arm] = entry

    wilcoxon: dict[str, Any] = {}
    for sp in _EVAL_SPLITS:
        acc_123 = np.asarray([float(r["arms"]["IMM-v123"]["splits"][sp]["acc"]) for r in records], dtype=np.float64)
        acc_122 = np.asarray([float(r["arms"]["IMM-v122-Snap"]["splits"][sp]["acc"]) for r in records], dtype=np.float64)
        nll_123 = np.asarray([float(r["arms"]["IMM-v123"]["splits"][sp]["cal_nll"]) for r in records], dtype=np.float64)
        nll_122 = np.asarray([float(r["arms"]["IMM-v122-Snap"]["splits"][sp]["cal_nll"]) for r in records], dtype=np.float64)
        acc_diff = acc_123 - acc_122
        nll_diff = nll_123 - nll_122  # negative means IMM-v123 has lower (better) Cal-NLL
        wilcoxon[sp] = {
            "acc_diff_mean": float(acc_diff.mean()),
            "acc_diff_std_ddof1": float(acc_diff.std(ddof=1)) if acc_diff.size > 1 else 0.0,
            "acc_p_wilcoxon_2sided": float(exact_wilcoxon_two_sided(acc_diff)),
            "cal_nll_diff_mean": float(nll_diff.mean()),
            "cal_nll_diff_std_ddof1": float(nll_diff.std(ddof=1)) if nll_diff.size > 1 else 0.0,
            "cal_nll_p_wilcoxon_2sided": float(exact_wilcoxon_two_sided(nll_diff)),
        }

    v123_beta_ge_015 = int(arms_summary["IMM-v123"]["beta_diag_val_short_haystack"]["seeds_ge_0_15"])
    vsh_w = wilcoxon["val_short_haystack"]
    rep_ok = bool(repeat_audit is not None and repeat_audit["exact"])
    hard_gate_1a_pass = bool(
        (not smoke)
        and v123_beta_ge_015 == len(seeds)
        and vsh_w["acc_diff_mean"] > 0.0
        and vsh_w["acc_p_wilcoxon_2sided"] <= float(gates.get("promote_p_max", 0.05))
        and vsh_w["cal_nll_diff_mean"] < 0.0
        and vsh_w["cal_nll_p_wilcoxon_2sided"] <= float(gates.get("promote_p_max", 0.05))
        and rep_ok
    )

    out = {
        "stage": str(gates.get("stage", "v1_23_funnel")),
        "pool": "1A_d256",
        "tier": "L_4M",
        "d_model": 256,
        "H_cab": 4,
        "smoke": bool(smoke),
        "n_seeds": len(seeds),
        "seeds": seeds,
        "arms": arms_summary,
        "exact_wilcoxon_v123_vs_v122": wilcoxon,
        "v123_beta_diff_ge_015_count": v123_beta_ge_015,
        "repeat_audit": repeat_audit,
        "hard_gate_1a_pass": hard_gate_1a_pass,
        "public_beat_claim": False,
        "is_general_model": False,
    }
    out_path = results_dir / f"micro_pool_1A_d256_summary{'_smoke' if smoke else ''}.json"
    out_path.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    out["output_path"] = str(out_path)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 1.23 Hard Gate 1A (L_4M d=256 H_cab=4) Runner")
    p.add_argument("--stage", default="all", choices=("run", "aggregate", "all"))
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--seeds", nargs="+", type=int, default=None)
    p.add_argument("--repeat", action="store_true")
    p.add_argument("--include-repeat", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()

    gates = load_gates()
    if args.stage == "aggregate":
        out = aggregate_1a_d256(gates=gates, smoke=bool(args.smoke))
        print(f"[1.23-1A-d256-agg] gate_pass={out['hard_gate_1a_pass']} saved={out['output_path']}")
        return

    ds = load_v1_23_datasets(gates)
    if args.smoke:
        seed = int(args.seed) if args.seed is not None else int(gates["smoke_seed"])
        out = run_seed_1a_d256(seed, repeat=False, smoke=True, gates=gates, device_str=args.device, ds=ds)
        print(f"[1.23-1A-d256-smoke seed={seed}] -> {out['output_path']}")
        return

    if args.seed is not None:
        out = run_seed_1a_d256(int(args.seed), repeat=bool(args.repeat), smoke=False, gates=gates, device_str=args.device, ds=ds)
        print(f"[1.23-1A-d256 seed={args.seed} rep={bool(args.repeat)}] -> {out['output_path']}")
        return

    seeds = list(args.seeds) if args.seeds is not None else [int(s) for s in gates["funnel_seeds"]]
    for s in seeds:
        out = run_seed_1a_d256(int(s), repeat=False, smoke=False, gates=gates, device_str=args.device, ds=ds)
        print(f"[1.23-1A-d256 seed={s}] -> {out['output_path']}", flush=True)
    if args.include_repeat or args.stage == "all":
        rep_s = int(gates["repeat_seed"])
        out_r = run_seed_1a_d256(rep_s, repeat=True, smoke=False, gates=gates, device_str=args.device, ds=ds)
        print(f"[1.23-1A-d256 seed={rep_s}_repeat] -> {out_r['output_path']}", flush=True)
    if args.stage == "all":
        agg = aggregate_1a_d256(gates=gates, smoke=False)
        print(f"[1.23-1A-d256-agg] gate_pass={agg['hard_gate_1a_pass']} saved={agg['output_path']}", flush=True)


if __name__ == "__main__":
    main()
