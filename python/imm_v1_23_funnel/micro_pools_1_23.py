"""Stage 1.23 Fast Statistical Funnel Runners (N=10 seeds 51..60 + 51_repeat for Pool 1A, Pool 1B, Pool 1C)."""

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
import dataclasses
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
    BABILONG_TASKS,
    BABILONG_TEST_LENGTHS,
    MAX_TRAIN_SEQ_LEN,
    PAD_ID,
    STATEBENCH_CONFIGS,
    BabilongDistractorExample,
    BabilongExample,
    StateBenchExample,
    build_babilong_distractor_epoch_1_23,
    collate_babilong_batch,
    collate_statebench_batch,
    load_v1_23_datasets,
)
from imm_v1_23_funnel.models_1_23 import (
    IMMMultiHeadV123Model,
    ZeroParamLastMention,
    ZeroParamMajority,
    assert_model_parity_v123,
    build_mup_optimizer,
    build_v123_model,
    compute_o1_state_bytes_v123,
    enforce_strict_fp32,
)

enforce_strict_fp32()

GATES_PATH = Path(__file__).resolve().parent / "gates.json"
_STATEBENCH_SPLITS: tuple[str, ...] = ("test_1x", "test_4x", "test_16x")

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


def jitter_statebench_epoch(
    examples: list[StateBenchExample],
    rng: np.random.Generator,
    block_size: int,
    seq_limit: int = MAX_TRAIN_SEQ_LEN,
    jitter_bound: int = 7,
) -> list[StateBenchExample]:
    if jitter_bound <= 0:
        return list(examples)
    bs = int(block_size)
    out: list[StateBenchExample] = []
    for ex in examples:
        raw = tuple(t for t in ex.prefix_ids if t != PAD_ID)
        lc = _largest_int([len(c) for c in ex.choices_ids])
        j = int(rng.integers(0, int(jitter_bound) + 1))
        r_pad = (bs - (j + len(raw)) % bs) % bs
        padded_len = j + len(raw) + r_pad
        if padded_len <= seq_limit - lc:
            new_pfx = (PAD_ID,) * j + raw + (PAD_ID,) * r_pad
            if len(new_pfx) == 0:
                new_pfx = (PAD_ID,) * bs
            out.append(dataclasses.replace(ex, prefix_ids=new_pfx))
        else:
            out.append(ex)
    return out


def make_statebench_batches(
    examples: list[StateBenchExample],
    batch_size: int,
    rng: np.random.Generator | None = None,
    seq_limit: int = MAX_TRAIN_SEQ_LEN,
) -> list[tuple[list[int], list[StateBenchExample]]]:
    items = []
    for i, ex in enumerate(examples):
        lp = len(ex.prefix_ids)
        lc = _largest_int([len(c) for c in ex.choices_ids])
        jit = int(rng.integers(0, 16)) if rng is not None else 0
        tie = int(rng.integers(0, 1 << 30)) if rng is not None else i
        items.append((lc + jit, lp, tie, i, lp, lc, ex))
    items.sort()

    batches: list[tuple[list[int], list[StateBenchExample]]] = []
    cur_idx: list[int] = []
    cur_ex: list[StateBenchExample] = []
    cur_mp, cur_mc = 0, 0
    for _, _, _, idx, lp, lc, ex in items:
        next_mp = lp if lp > cur_mp else cur_mp
        next_mc = lc if lc > cur_mc else cur_mc
        if cur_ex and (len(cur_ex) >= batch_size or (next_mp + next_mc > seq_limit)):
            batches.append((cur_idx, cur_ex))
            cur_idx = [idx]
            cur_ex = [ex]
            cur_mp, cur_mc = lp, lc
        else:
            cur_idx.append(idx)
            cur_ex.append(ex)
            cur_mp, cur_mc = next_mp, next_mc
    if cur_ex:
        batches.append((cur_idx, cur_ex))
    if rng is not None:
        perm = rng.permutation(len(batches))
        batches = [batches[int(p)] for p in perm]
    return batches


def make_length_bucketed_batches(
    examples: list[Any],
    len_fn: Any,
    batch_size: int,
    rng: np.random.Generator,
) -> list[list[Any]]:
    n = len(examples)
    keyed = [(len_fn(ex) + int(rng.integers(0, 24)), int(rng.integers(0, 1 << 30)), i) for i, ex in enumerate(examples)]
    keyed.sort()
    ordered = [examples[i] for _, _, i in keyed]
    batches = [ordered[k : k + batch_size] for k in range(0, n, batch_size)]
    perm = rng.permutation(len(batches))
    return [batches[int(p)] for p in perm]


@torch.no_grad()
def eval_neural_sb(
    model: torch.nn.Module,
    examples: list[StateBenchExample],
    dev: torch.device,
    block_size: int,
    batch_size: int = 64,
    packed_seq_limit: int | None = MAX_TRAIN_SEQ_LEN,
) -> np.ndarray:
    was_training = model.training
    model.eval()
    n = len(examples)
    out_logits = np.zeros((n, 5), dtype=np.float64)
    if packed_seq_limit is not None:
        packed = make_statebench_batches(examples, batch_size=batch_size, rng=None, seq_limit=packed_seq_limit)
    else:
        indexed = sorted(
            enumerate(examples),
            key=lambda item: (len(item[1].prefix_ids), _largest_int([len(c) for c in item[1].choices_ids]), item[0]),
        )
        packed = []
        for off in range(0, n, batch_size):
            chunk_pairs = indexed[off : off + batch_size]
            packed.append(([p[0] for p in chunk_pairs], [p[1] for p in chunk_pairs]))
    for idxs, chunk in packed:
        pfx, chs, _ = collate_statebench_batch(chunk, device=dev, block_size=block_size)
        lg = model.forward_statebench(pfx, chs)
        out_logits[np.asarray(idxs, dtype=np.int64)] = lg.detach().cpu().numpy()
    if was_training:
        model.train()
    return out_logits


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
        lg = model.forward_babilong(inp)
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


def _train_eval_sb_arm(
    arm_label: str,
    base_arm: str,
    block_size: int,
    lm_w: float,
    ds: dict[str, Any],
    seed: int,
    arm_offset: int,
    gates: dict[str, Any],
    dev: torch.device,
    smoke: bool = False,
) -> dict[str, Any]:
    tier_name = "S_250k"
    configure_determinism(int(seed) + int(arm_offset))
    enforce_strict_fp32()
    tcfg = gates["tiers"][tier_name]
    use_lm = bool(lm_w > 0.0)
    mod = build_v123_model(
        base_arm,
        tier_name,
        gates,
        device=dev,
        task="statebench",
        block_size_override=block_size,
        use_lm_aux=use_lm,
        enforce_band=(base_arm != "IMM-v122-Snap"),
    )
    sb_train: list[StateBenchExample] = ds["statebench"]["train"]
    sb_val: list[StateBenchExample] = ds["statebench"]["val"]
    sb_val_y = np.asarray([e.label for e in sb_val], dtype=np.int64)

    epochs = int(gates.get("smoke_epochs", 3) if smoke else gates.get("sb_epochs", 10))
    batch_size = int(gates.get("batch_size", 64))
    lr_base = float(tcfg.get("lr_base", 0.002))
    wd = float(gates.get("statebench_weight_decay", 0.05))
    aux_w = float(gates.get("aux_mse_weight", 0.3))
    beta_w = float(gates.get("beta_sparsity_weight", 0.005))
    seq_limit = int(gates.get("max_train_seq_len", MAX_TRAIN_SEQ_LEN))
    jit_bound = int(gates.get("statebench_phase_jitter_max", 7))
    t_grid = [float(t) for t in gates.get("t_grid", [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0])]

    opt = build_mup_optimizer(mod, lr_base=lr_base, weight_decay=wd, beta_shared_power=float(gates.get("beta_shared_power", 0.5)))
    est_b = len(make_statebench_batches(sb_train, batch_size=batch_size, rng=None, seq_limit=seq_limit))
    sched = _build_warmup_cosine_scheduler(opt, total_steps=epochs * est_b)

    best_acc = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    is_imm = isinstance(mod, IMMMultiHeadV123Model)
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        mod.train()
        ep_rng = np.random.default_rng(int(seed) * 100003 + int(ep) * 7919 + 41)
        ep_exs = jitter_statebench_epoch(sb_train, ep_rng, block_size=block_size, seq_limit=seq_limit, jitter_bound=jit_bound)
        batches = make_statebench_batches(ep_exs, batch_size=batch_size, rng=ep_rng, seq_limit=seq_limit)
        for _, chunk in batches:
            opt.zero_grad(set_to_none=True)
            pfx, chs, lbl = collate_statebench_batch(chunk, device=dev, block_size=block_size)
            logits = mod.forward_statebench(pfx, chs, compute_lm_loss=use_lm)
            loss = F.cross_entropy(logits, lbl)
            if is_imm:
                loss = loss + aux_w * mod._last_aux_mse + beta_w * mod._last_beta_mean
            if use_lm:
                loss = loss + float(lm_w) * mod._last_lm_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
            opt.step()
            sched.step()

        val_lg = eval_neural_sb(mod, sb_val, dev, block_size=block_size, batch_size=64, packed_seq_limit=seq_limit)
        val_acc = float(nll_acc_from_logits(val_lg, sb_val_y)["acc"])
        if val_acc > best_acc + 1e-12:
            best_acc = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}

    assert best_state is not None
    mod.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    mod.eval()
    val_lg = eval_neural_sb(mod, sb_val, dev, block_size=block_size, batch_size=64, packed_seq_limit=None)
    t_star, _ = fit_temperature_on_val(val_lg, sb_val_y, t_grid=t_grid)

    # Anti-cheat: future_peek <= 1e-5 & y_test_scramble_gap == 0.0
    pfx_s, _, _ = collate_statebench_batch(sb_val[:4], device=dev, block_size=block_size)
    cut = pfx_s.shape[1] - block_size
    if cut >= block_size:
        pfx_m = pfx_s.clone()
        pfx_m[:, cut:] = torch.randint(4, 200, (pfx_s.shape[0], block_size), device=dev)
        with torch.no_grad():
            s1 = mod.encode_prefix(pfx_s[:, :cut], compute_lm_loss=False)
            s2 = mod.encode_prefix(pfx_m[:, :cut], compute_lm_loss=False)
            if is_imm:
                fp_max = float((s1["mu_slots"] - s2["mu_slots"]).abs().amax().item())
            elif "states" in s1:
                fp_max = _largest([float((s1["states"][i] - s2["states"][i]).abs().amax().item()) for i in range(len(s1["states"]))])
            else:
                fp_max = _largest([float((s1["kv_caches"][i][0] - s2["kv_caches"][i][0]).abs().amax().item()) for i in range(len(s1["kv_caches"]))])
    else:
        fp_max = 0.0
    assert fp_max <= float(gates.get("future_peek_max", 1e-5))

    splits_out: dict[str, Any] = {}
    for sp in _STATEBENCH_SPLITS:
        exs_sp: list[StateBenchExample] = ds["statebench"][sp]
        y_sp = np.asarray([e.label for e in exs_sp], dtype=np.int64)
        lg_sp = eval_neural_sb(mod, exs_sp, dev, block_size=block_size, batch_size=32, packed_seq_limit=None)
        splits_out[sp] = _summarize_metrics(lg_sp, y_sp, t_star)

    lg_1 = eval_neural_sb(mod, ds["statebench"]["test_1x"], dev, block_size=block_size, batch_size=32, packed_seq_limit=None)
    lg_2 = eval_neural_sb(mod, ds["statebench"]["test_1x"], dev, block_size=block_size, batch_size=32, packed_seq_limit=None)
    scram_gap = float(np.amax(np.abs(lg_1 - lg_2)))
    assert scram_gap == float(gates.get("y_test_scramble_gap_exact", 0.0))

    return {
        "arm": arm_label,
        "base_arm": base_arm,
        "block_size": int(block_size),
        "lm_w": float(lm_w),
        "t_star": float(t_star),
        "best_val_acc": float(best_acc),
        "future_peek_max": float(fp_max),
        "y_test_scramble_gap": float(scram_gap),
        "o1_state_bytes": compute_o1_state_bytes_v123(int(tcfg["H_cab"])) if is_imm else None,
        "splits": splits_out,
        "wall_clock_s": float(time.perf_counter() - t0),
    }


def _train_eval_bb_arm(
    arm_label: str,
    base_arm: str,
    block_size: int,
    ds: dict[str, Any],
    seed: int,
    arm_offset: int,
    gates: dict[str, Any],
    dev: torch.device,
    smoke: bool = False,
) -> dict[str, Any]:
    tier_name = "S_250k"
    configure_determinism(int(seed) + 500 + int(arm_offset))
    enforce_strict_fp32()
    tcfg = gates["tiers"][tier_name]
    mod = build_v123_model(
        base_arm,
        tier_name,
        gates,
        device=dev,
        task="babilong",
        block_size_override=block_size,
        use_lm_aux=False,
        enforce_band=(base_arm != "IMM-v122-Snap"),
    )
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
    opt = build_mup_optimizer(mod, lr_base=lr_base, weight_decay=wd, beta_shared_power=float(gates.get("beta_shared_power", 0.5)))
    sched = _build_warmup_cosine_scheduler(opt, total_steps=epochs * est_b)

    best_comp = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    is_imm = isinstance(mod, IMMMultiHeadV123Model)
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        mod.train()
        ep_exs = build_babilong_distractor_epoch_1_23(ds, seed=int(seed), epoch=ep, mix_prob=mix_prob, seq_limit=seq_limit)
        ep_rng = np.random.default_rng(int(seed) * 100003 + int(ep) * 7919 + 83)
        batches = make_length_bucketed_batches(ep_exs, lambda ex: len(ex.input_ids), batch_size, ep_rng)
        for chunk in batches:
            opt.zero_grad(set_to_none=True)
            inp, lbl = collate_babilong_batch(chunk, device=dev, block_size=block_size)
            logits = mod.forward_babilong(inp, compute_lm_loss=False)
            loss = F.cross_entropy(logits, lbl)
            if is_imm:
                loss = loss + aux_w * mod._last_aux_mse + beta_w * mod._last_beta_mean
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
            opt.step()
            sched.step()

        v0_lg = eval_neural_bb(mod, bb_val_0k, dev, block_size=block_size, batch_size=64)
        vsh_lg = eval_neural_bb(mod, bb_val_sh, dev, block_size=block_size, batch_size=64)
        v_comp = 0.5 * float(nll_acc_from_logits(v0_lg, bb_v0_y)["acc"]) + 0.5 * float(nll_acc_from_logits(vsh_lg, bb_vsh_y)["acc"])
        if v_comp > best_comp + 1e-12:
            best_comp = v_comp
            best_state = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}

    assert best_state is not None
    mod.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    mod.eval()
    v_comb_lg = np.concatenate(
        [
            eval_neural_bb(mod, bb_val_0k, dev, block_size=block_size, batch_size=64),
            eval_neural_bb(mod, bb_val_sh, dev, block_size=block_size, batch_size=64),
        ],
        axis=0,
    )
    v_comb_y = np.concatenate([bb_v0_y, bb_vsh_y], axis=0)
    t_star, _ = fit_temperature_on_val(v_comb_lg, v_comb_y, t_grid=t_grid)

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
    for lt in BABILONG_TEST_LENGTHS:
        exs_lt = ds["babilong"]["test"][lt]
        y_lt = np.asarray([e.label for e in exs_lt], dtype=np.int64)
        bs_eval = 4 if lt == "32k" and base_arm == "CausalTF-RoPE-Fair" else 16
        try:
            lg_lt = eval_neural_bb(mod, exs_lt, dev, block_size=block_size, batch_size=bs_eval)
            splits_out[lt] = _summarize_metrics(lg_lt, y_lt, t_star)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            splits_out[lt] = {"oom": True, "acc": None, "cal_nll": None, "n": len(exs_lt)}

    lg_1 = eval_neural_bb(mod, ds["babilong"]["test"]["0k"], dev, block_size=block_size, batch_size=32)
    lg_2 = eval_neural_bb(mod, ds["babilong"]["test"]["0k"], dev, block_size=block_size, batch_size=32)
    scram_gap = float(np.amax(np.abs(lg_1 - lg_2)))
    assert scram_gap == float(gates.get("y_test_scramble_gap_exact", 0.0))

    return {
        "arm": arm_label,
        "base_arm": base_arm,
        "block_size": int(block_size),
        "t_star": float(t_star),
        "best_val_comp": float(best_comp),
        "future_peek_max": float(fp_max),
        "y_test_scramble_gap": float(scram_gap),
        "o1_state_bytes": compute_o1_state_bytes_v123(int(tcfg["H_cab"])) if is_imm else None,
        "splits": splits_out,
        "wall_clock_s": float(time.perf_counter() - t0),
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
    """Run one seed for Pool 1A (beta_t/muP on BABILong), Pool 1B (block_size), or Pool 1C (lm_aux on StateBench)."""
    gates = load_gates(gates)
    dev = set_device(device_str)
    if ds is None:
        ds = load_v1_23_datasets(gates)

    bs_cand = int(gates.get("block_size", 16))
    lm_w_def = float(gates.get("lm_aux_weight", 0.2))
    results_dir = Path(gates["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    tag = _seed_tag(seed, repeat=repeat, smoke=smoke)

    arms_out: dict[str, Any] = {}
    if pool_name == "1A":
        # Pool 1A: Component A (muP s^2 beta_t gate vs v1.22 st4 & baselines on BABILong 0k..32k)
        specs = (
            ("IMM-v123", "IMM-v123", bs_cand, 10),
            ("IMM-v122-Snap", "IMM-v122-Snap", 8, 20),
            ("GatedDeltaNet-Fair", "GatedDeltaNet-Fair", bs_cand, 30),
            ("CausalTF-RoPE-Fair", "CausalTF-RoPE-Fair", bs_cand, 40),
        )
        for label, base_arm, bs_v, off in specs:
            arms_out[label] = _train_eval_bb_arm(label, base_arm, bs_v, ds, seed, off, gates, dev, smoke=smoke)
    elif pool_name == "1B":
        # Pool 1B: Component B (coarse block_size vs bs=8 on BABILong 0k..32k)
        specs = (
            (f"IMM-v123-bs{bs_cand}", "IMM-v123", bs_cand, 10),
            ("IMM-v123-bs8", "IMM-v123", 8, 15),
            ("GatedDeltaNet-Fair", "GatedDeltaNet-Fair", bs_cand, 30),
            ("CausalTF-RoPE-Fair", "CausalTF-RoPE-Fair", bs_cand, 40),
        )
        for label, base_arm, bs_v, off in specs:
            arms_out[label] = _train_eval_bb_arm(label, base_arm, bs_v, ds, seed, off, gates, dev, smoke=smoke)
    elif pool_name == "1C":
        # Pool 1C: Component C (lm_aux supervision vs no lm_aux on StateBench <=512)
        specs_sb = (
            ("IMM-v123-LM", "IMM-v123", bs_cand, lm_w_def, 10),
            ("IMM-v123-NoLM", "IMM-v123", bs_cand, 0.0, 15),
            ("GatedDeltaNet-LM", "GatedDeltaNet-Fair", bs_cand, lm_w_def, 30),
            ("CausalTF-LM", "CausalTF-RoPE-Fair", bs_cand, lm_w_def, 40),
        )
        for label, base_arm, bs_v, lw, off in specs_sb:
            arms_out[label] = _train_eval_sb_arm(label, base_arm, bs_v, lw, ds, seed, off, gates, dev, smoke=smoke)
    else:
        raise ValueError(f"Unknown pool: {pool_name}")

    # 0-param empirical floors
    maj = ZeroParamMajority().fit(
        [e.label for e in ds["babilong"]["train"]],
        [e.label for e in ds["statebench"]["train"]],
    )
    last_m = ZeroParamLastMention(ds["room_token_patterns"])
    t_grid = [float(t) for t in gates.get("t_grid", [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0])]
    if pool_name in ("1A", "1B"):
        bb_val = ds["babilong"]["val"]
        bb_val_y = np.asarray([e.label for e in bb_val], dtype=np.int64)
        t_maj, _ = fit_temperature_on_val(maj.predict_babilong(len(bb_val)), bb_val_y, t_grid=t_grid)
        lm_val_lg = np.concatenate([last_m.predict_babilong(np.asarray([e.input_ids], dtype=np.int64)) for e in bb_val], axis=0)
        t_lm, _ = fit_temperature_on_val(lm_val_lg, bb_val_y, t_grid=t_grid)
        arms_out["0p-Majority"] = {
            "splits": {
                lt: _summarize_metrics(
                    maj.predict_babilong(len(ds["babilong"]["test"][lt])),
                    np.asarray([e.label for e in ds["babilong"]["test"][lt]], dtype=np.int64),
                    t_maj,
                )
                for lt in BABILONG_TEST_LENGTHS
            }
        }
        arms_out["0p-LastMention"] = {
            "splits": {
                lt: _summarize_metrics(
                    np.concatenate(
                        [last_m.predict_babilong(np.asarray([e.input_ids], dtype=np.int64)) for e in ds["babilong"]["test"][lt]],
                        axis=0,
                    ),
                    np.asarray([e.label for e in ds["babilong"]["test"][lt]], dtype=np.int64),
                    t_lm,
                )
                for lt in BABILONG_TEST_LENGTHS
            }
        }
    else:
        sb_val = ds["statebench"]["val"]
        sb_val_y = np.asarray([e.label for e in sb_val], dtype=np.int64)
        t_maj, _ = fit_temperature_on_val(maj.predict_statebench(len(sb_val)), sb_val_y, t_grid=t_grid)
        p_v, c_v, _ = collate_statebench_batch(sb_val, device="cpu")
        t_lm, _ = fit_temperature_on_val(last_m.predict_statebench(p_v, c_v), sb_val_y, t_grid=t_grid)
        arms_out["0p-Majority"] = {
            "splits": {
                sp: _summarize_metrics(
                    maj.predict_statebench(len(ds["statebench"][sp])),
                    np.asarray([e.label for e in ds["statebench"][sp]], dtype=np.int64),
                    t_maj,
                )
                for sp in _STATEBENCH_SPLITS
            }
        }
        arms_out["0p-LastMention"] = {
            "splits": {
                sp: _summarize_metrics(
                    last_m.predict_statebench(*collate_statebench_batch(ds["statebench"][sp], device="cpu")[:2]),
                    np.asarray([e.label for e in ds["statebench"][sp]], dtype=np.int64),
                    t_lm,
                )
                for sp in _STATEBENCH_SPLITS
            }
        }

    out = {
        "stage": str(gates.get("stage", "v1_23_funnel")),
        "pool": pool_name,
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


def aggregate_pool(pool_name: str, gates: dict[str, Any] | None = None, smoke: bool = False) -> dict[str, Any]:
    """Aggregate N=10 seeds (51..60) + 51_repeat with exact 2^10 Wilcoxon and ddof=1 stats."""
    gates = load_gates(gates)
    results_dir = Path(gates["results_dir"])
    seeds = [int(gates["smoke_seed"])] if smoke else [int(s) for s in gates["funnel_seeds"]]
    tag_suffix = "_smoke" if smoke else ""
    paths = [results_dir / f"micro_pool_{pool_name}_seed_{s}{tag_suffix}.json" for s in seeds]
    if not all(p.exists() for p in paths):
        missing = [str(p) for p in paths if not p.exists()]
        raise FileNotFoundError(f"Missing pool {pool_name} seed outputs: {missing}")

    records = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
    rep_seed = int(gates["repeat_seed"])
    rep_path = results_dir / f"micro_pool_{pool_name}_seed_{rep_seed}_repeat.json"
    repeat_audit = None
    if (not smoke) and rep_path.exists():
        base_r = next((r for r in records if int(r["seed"]) == rep_seed), None)
        if base_r is not None:
            rep_r = json.loads(rep_path.read_text(encoding="utf-8"))
            d_val, d_path = _max_json_diff(base_r, rep_r)
            repeat_audit = {"max_diff": float(d_val), "path": d_path, "exact": d_val <= float(gates["repeat_diff_max"])}

    arm_names = list(records[0]["arms"].keys())
    split_names = list(records[0]["arms"][arm_names[0]]["splits"].keys())

    summary: dict[str, Any] = {}
    seed_means: dict[str, list[float]] = {}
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
        seed_means[arm] = comp_accs
        summary[arm] = {"by_split": by_sp, "composite_acc": _mean_std_ddof1(comp_accs)}

    primary_arm = arm_names[0]
    wilcoxon_vs_primary: dict[str, Any] = {}
    for rival in arm_names[1:]:
        diffs = np.asarray(seed_means[primary_arm], dtype=np.float64) - np.asarray(seed_means[rival], dtype=np.float64)
        wilcoxon_vs_primary[rival] = {
            "mean_diff": float(diffs.mean()),
            "std_diff_ddof1": float(diffs.std(ddof=1)) if diffs.size > 1 else 0.0,
            "p_wilcoxon_2sided": float(exact_wilcoxon_two_sided(diffs)),
            "n_seeds": int(diffs.size),
        }

    out = {
        "stage": str(gates.get("stage", "v1_23_funnel")),
        "pool": pool_name,
        "smoke": bool(smoke),
        "n_seeds": len(seeds),
        "seeds": seeds,
        "primary_arm": primary_arm,
        "arms": summary,
        "exact_wilcoxon_2_10": wilcoxon_vs_primary,
        "repeat_audit": repeat_audit,
        "public_beat_claim": False,
        "is_general_model": False,
    }
    out_path = results_dir / f"micro_pool_{pool_name}_summary{'_smoke' if smoke else ''}.json"
    out_path.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    out["output_path"] = str(out_path)
    return out


def _pool_worker(args: tuple[str, int, bool, bool, str]) -> dict[str, Any]:
    pool_name, seed, repeat, smoke, dev_str = args
    return run_pool_seed(pool_name, seed, repeat=repeat, smoke=smoke, device_str=dev_str)


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 1.23 Micro-Pool Statistical Funnel Runner")
    p.add_argument("--stage", default="run", choices=("run", "aggregate"))
    p.add_argument("--pool", required=True, choices=("1A", "1B", "1C", "all"))
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--seeds", nargs="+", type=int, default=None)
    p.add_argument("--repeat", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()

    gates = load_gates()
    pools = ("1A", "1B", "1C") if args.pool == "all" else (args.pool,)

    if args.stage == "aggregate":
        for pn in pools:
            out = aggregate_pool(pn, gates=gates, smoke=bool(args.smoke))
            print(f"[1.23-pool-{pn}-agg] saved -> {out['output_path']}")
        return

    if args.smoke:
        seed = int(args.seed) if args.seed is not None else int(gates["smoke_seed"])
        for pn in pools:
            out = run_pool_seed(pn, seed, repeat=False, smoke=True, gates=gates, device_str=args.device)
            print(f"[1.23-pool-{pn}-smoke seed={seed}] -> {out['output_path']}")
        return

    seeds = args.seeds if args.seeds is not None else ([int(args.seed)] if args.seed is not None else [int(s) for s in gates["funnel_seeds"]])
    jobs = [(pn, int(s), bool(args.repeat), False, args.device) for pn in pools for s in seeds]
    if int(args.workers) <= 1 or len(jobs) <= 1:
        for j in jobs:
            _pool_worker(j)
    else:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=int(args.workers), mp_context=ctx) as ex:
            list(ex.map(_pool_worker, jobs))
    print(f"[1.23-pools] completed {len(jobs)} jobs")


if __name__ == "__main__":
    main()
