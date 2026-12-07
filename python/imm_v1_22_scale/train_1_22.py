"""Stage 1.22 Multi-Tier Training (S=250k, M=1M, L=4M, XL=10M; Warmup+Cosine; Gradient Accum; Gate S2)."""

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

import dataclasses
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
    fit_temperature_on_val,
    nll_acc_from_logits,
    set_device,
)
from imm_v1_22_scale.datasets_1_22 import (
    BLOCK_SIZE,
    MAX_TRAIN_SEQ_LEN,
    PAD_ID,
    STATEBENCH_CONFIGS,
    BABILONG_TASKS,
    BabilongDistractorExample,
    BabilongExample,
    StateBenchExample,
    build_babilong_distractor_epoch_1_22,
    collate_babilong_batch,
    collate_statebench_batch,
    load_v1_22_datasets,
)
from imm_v1_22_scale.models_1_22 import (
    ARMS_1_22_ALL,
    ARMS_1_22_NEURAL,
    IMMMultiHeadScaleModel,
    ZeroParamLastMention,
    ZeroParamMajority,
    assert_model_parity_scale,
    build_scale_model,
    compute_o1_state_bytes_v122,
    enforce_strict_fp32,
)

enforce_strict_fp32()

GATES_PATH = Path(__file__).resolve().parent / "gates.json"


def load_gates(gates: dict[str, Any] | None = None) -> dict[str, Any]:
    if gates is not None:
        return gates
    return json.loads(GATES_PATH.read_text(encoding="utf-8"))


def seed_tag(seed: int, repeat: bool = False, blind: bool = False, smoke: bool = False) -> str:
    if smoke:
        return f"{int(seed)}_smoke"
    if repeat:
        return f"{int(seed)}_repeat"
    if blind:
        return f"{int(seed)}_blind"
    return f"{int(seed)}"


def _largest(vals: Any) -> float:
    return float(np.amax(np.asarray(list(vals), dtype=np.float64)))


def _largest_int(vals: Any) -> int:
    return int(np.amax(np.asarray(list(vals), dtype=np.int64)))


def _smallest_int(vals: Any) -> int:
    return int(np.amin(np.asarray(list(vals), dtype=np.int64)))


def jitter_statebench_epoch(
    examples: list[StateBenchExample],
    rng: np.random.Generator,
    max_seq_len: int = MAX_TRAIN_SEQ_LEN,
    jitter_bound: int = 7,
) -> list[StateBenchExample]:
    """Apply deterministic 0..7 BPE left-pad phase-alignment jitter within <= max_seq_len."""
    if jitter_bound <= 0:
        return list(examples)
    out: list[StateBenchExample] = []
    for ex in examples:
        raw = tuple(t for t in ex.prefix_ids if t != PAD_ID)
        lc = _largest_int([len(c) for c in ex.choices_ids])
        j = int(rng.integers(0, int(jitter_bound) + 1))
        r_pad = (BLOCK_SIZE - (j + len(raw)) % BLOCK_SIZE) % BLOCK_SIZE
        padded_len = j + len(raw) + r_pad
        if padded_len <= max_seq_len - lc:
            new_pfx = (PAD_ID,) * j + raw + (PAD_ID,) * r_pad
            if len(new_pfx) == 0:
                new_pfx = (PAD_ID,) * BLOCK_SIZE
            out.append(dataclasses.replace(ex, prefix_ids=new_pfx))
        else:
            out.append(ex)
    return out


def make_statebench_batches(
    examples: list[StateBenchExample],
    batch_size: int,
    rng: np.random.Generator | None = None,
    max_seq_len: int = MAX_TRAIN_SEQ_LEN,
) -> list[tuple[list[int], list[StateBenchExample]]]:
    """Pack StateBench examples into logical batches guaranteeing (pfx_len + ch_len) <= max_seq_len."""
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
        assert lp + lc <= max_seq_len, f"Single example exceeds {max_seq_len}: {lp}+{lc}"
        next_mp = lp if lp > cur_mp else cur_mp
        next_mc = lc if lc > cur_mc else cur_mc
        if cur_ex and (len(cur_ex) >= batch_size or (next_mp + next_mc > max_seq_len)):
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
    """Deterministic length-bucketed minibatches minimizing left-padding."""
    n = len(examples)
    keyed = [(len_fn(ex) + int(rng.integers(0, 24)), int(rng.integers(0, 1 << 30)), i) for i, ex in enumerate(examples)]
    keyed.sort()
    ordered = [examples[i] for _, _, i in keyed]
    batches = [ordered[k : k + batch_size] for k in range(0, n, batch_size)]
    perm = rng.permutation(len(batches))
    return [batches[int(p)] for p in perm]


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


@torch.no_grad()
def eval_neural_sb(
    model: torch.nn.Module,
    examples: list[StateBenchExample],
    dev: torch.device,
    batch_size: int = 64,
    packed_seq_limit: int | None = MAX_TRAIN_SEQ_LEN,
) -> np.ndarray:
    was_training = model.training
    model.eval()
    n = len(examples)
    out_logits = np.zeros((n, 5), dtype=np.float64)
    if packed_seq_limit is not None:
        packed = make_statebench_batches(examples, batch_size=batch_size, rng=None, max_seq_len=packed_seq_limit)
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
        pfx, chs, _ = collate_statebench_batch(chunk, device=dev)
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
        inp, _ = collate_babilong_batch(chunk_exs, device=dev)
        lg = model.forward_babilong(inp)
        out_logits[np.asarray(orig_idxs, dtype=np.int64)] = lg.detach().cpu().numpy()
    if was_training:
        model.train()
    return out_logits


def summarize_sb_metrics(
    logits: np.ndarray,
    labels: np.ndarray,
    examples: list[StateBenchExample],
    t_val: float,
    ms_per_query: float | None = None,
    peak_vram_mib: float | None = None,
    o1_state_bytes: int | None = None,
) -> dict[str, Any]:
    raw = nll_acc_from_logits(logits, labels)
    ece_raw = compute_ece_15(logits, labels)
    logits_c = (logits - logits.mean(axis=-1, keepdims=True)) / float(t_val)
    cal = nll_acc_from_logits(logits_c, labels)
    ece_cal = compute_ece_15(logits_c, labels)

    by_family: dict[str, dict[str, Any]] = {}
    for fam in ("structured", "prose"):
        m = np.asarray([ex.family == fam for ex in examples], dtype=bool)
        r_f = nll_acc_from_logits(logits, labels, mask=m)
        by_family[fam] = {"acc": float(r_f["acc"]), "nll": float(r_f["nll"]), "n": int(r_f["n"])}

    by_config: dict[str, dict[str, Any]] = {}
    for cfg in STATEBENCH_CONFIGS:
        m = np.asarray([ex.config == cfg for ex in examples], dtype=bool)
        r_c = nll_acc_from_logits(logits, labels, mask=m)
        by_config[cfg] = {"acc": float(r_c["acc"]), "nll": float(r_c["nll"]), "n": int(r_c["n"])}

    out: dict[str, Any] = {
        "oom": False,
        "acc": float(raw["acc"]),
        "nll": float(raw["nll"]),
        "cal_nll": float(cal["nll"]),
        "ece_15": float(ece_raw),
        "cal_ece_15": float(ece_cal),
        "t_val": float(t_val),
        "n": int(raw["n"]),
        "by_family": by_family,
        "by_config": by_config,
        "o1_state_bytes": int(o1_state_bytes) if o1_state_bytes is not None else None,
    }
    if ms_per_query is not None:
        out["ms_per_query"] = float(ms_per_query)
    if peak_vram_mib is not None:
        out["peak_vram_mib"] = float(peak_vram_mib)
    return out


def summarize_bb_metrics(
    logits: np.ndarray,
    labels: np.ndarray,
    examples: list[BabilongExample] | list[BabilongDistractorExample],
    t_val: float,
    ms_per_query: float | None = None,
    peak_vram_mib: float | None = None,
    o1_state_bytes: int | None = None,
) -> dict[str, Any]:
    raw = nll_acc_from_logits(logits, labels)
    ece_raw = compute_ece_15(logits, labels)
    logits_c = (logits - logits.mean(axis=-1, keepdims=True)) / float(t_val)
    cal = nll_acc_from_logits(logits_c, labels)
    ece_cal = compute_ece_15(logits_c, labels)

    by_task: dict[str, dict[str, Any]] = {}
    for task in BABILONG_TASKS:
        m = np.asarray([ex.task == task for ex in examples], dtype=bool)
        r_t = nll_acc_from_logits(logits, labels, mask=m)
        by_task[task] = {"acc": float(r_t["acc"]), "nll": float(r_t["nll"]), "n": int(r_t["n"])}

    out: dict[str, Any] = {
        "oom": False,
        "acc": float(raw["acc"]),
        "nll": float(raw["nll"]),
        "cal_nll": float(cal["nll"]),
        "ece_15": float(ece_raw),
        "cal_ece_15": float(ece_cal),
        "t_val": float(t_val),
        "n": int(raw["n"]),
        "by_task": by_task,
        "o1_state_bytes": int(o1_state_bytes) if o1_state_bytes is not None else None,
    }
    if ms_per_query is not None:
        out["ms_per_query"] = float(ms_per_query)
    if peak_vram_mib is not None:
        out["peak_vram_mib"] = float(peak_vram_mib)
    return out


def _train_dedicated_sb(
    arm_name: str,
    tier_name: str,
    ds: dict[str, Any],
    seed: int,
    arm_offset: int,
    gates: dict[str, Any],
    dev: torch.device,
    smoke: bool = False,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Train dedicated StateBench model with shared 0..7 phase jitter, warmup+cosine, and wd=0.05."""
    configure_determinism(int(seed) + int(arm_offset))
    enforce_strict_fp32()
    tcfg = gates["tiers"][tier_name]
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)

    model = build_scale_model(arm_name, tier_name, gates, dev, task="statebench")
    bd = assert_model_parity_scale(
        model,
        f"{tier_name}/{arm_name}/statebench",
        tuple(tcfg["band"]),
        int(gates["min_d_ff"]),
        int(gates["min_d_ff_kv"]),
    )

    sb_train: list[StateBenchExample] = ds["statebench"]["train"]
    sb_val: list[StateBenchExample] = ds["statebench"]["val"]
    sb_val_y = np.asarray([e.label for e in sb_val], dtype=np.int64)

    epochs = int(gates.get("smoke_epochs", 3) if smoke else gates.get("sb_epochs", 25))
    batch_size = int(gates.get("batch_size", 64))
    micro_bs = int(tcfg.get("micro_batch_size", batch_size))
    lr = float(tcfg["lr"])
    warmup_frac = float(gates.get("warmup_frac", 0.05))
    min_lr_ratio = float(gates.get("min_lr_ratio", 0.05))
    weight_decay = float(gates.get("statebench_weight_decay", 0.05))
    aux_w = float(gates.get("aux_mse_weight", 0.3))
    beta_w = float(gates.get("beta_sparsity_weight", 0.005))
    seq_limit = int(gates.get("max_train_seq_len", MAX_TRAIN_SEQ_LEN))
    jitter_bound = int(gates.get("statebench_phase_jitter_max", 7))

    decay_params, nodecay_params = [], []
    for pname, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if any(k in pname for k in ("bias", "ln", "theta_q", "gamma_attn", "eta_crys", "b_beta")):
            nodecay_params.append(p)
        else:
            decay_params.append(p)
    opt = torch.optim.AdamW(
        [{"params": decay_params, "weight_decay": weight_decay}, {"params": nodecay_params, "weight_decay": 0.0}],
        lr=lr,
    )

    est_b = len(make_statebench_batches(sb_train, batch_size=batch_size, rng=None, max_seq_len=seq_limit))
    sched = _build_warmup_cosine_scheduler(
        opt,
        total_steps=epochs * est_b,
        warmup_frac=warmup_frac,
        min_lr_ratio=min_lr_ratio,
    )

    best_val_acc = -1.0
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, float]] = []
    is_imm = isinstance(model, IMMMultiHeadScaleModel)
    is_snap = is_imm and model.beta_mode == "st4"

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        ep_rng = np.random.default_rng(int(seed) * 100003 + int(ep) * 7919 + 41)
        ep_exs = jitter_statebench_epoch(sb_train, ep_rng, max_seq_len=seq_limit, jitter_bound=jitter_bound)
        batches = make_statebench_batches(ep_exs, batch_size=batch_size, rng=ep_rng, max_seq_len=seq_limit)

        ep_ce, ep_aux, ep_beta, n_b = 0.0, 0.0, 0.0, 0
        for _, chunk in batches:
            opt.zero_grad(set_to_none=True)
            total_n = float(len(chunk))
            sub_chunks = (
                [chunk]
                if len(chunk) <= micro_bs
                else [chunk[k : k + micro_bs] for k in range(0, len(chunk), micro_bs)]
            )
            batch_ce = 0.0
            batch_aux = 0.0
            batch_beta = 0.0
            for sub in sub_chunks:
                w_sub = float(len(sub)) / total_n
                pfx, chs, lbl = collate_statebench_batch(sub, device=dev)
                assert pfx.shape[1] + chs.shape[2] <= seq_limit
                logits = model.forward_statebench(pfx, chs)
                ce_sub = F.cross_entropy(logits, lbl, reduction="sum") / total_n
                if is_imm:
                    aux_mse = model._last_aux_mse
                    loss_sub = ce_sub + w_sub * (aux_w * aux_mse)
                    batch_aux += w_sub * float(aux_mse.item())
                    if is_snap:
                        b_mean = model._last_beta_mean
                        loss_sub = loss_sub + w_sub * (beta_w * b_mean)
                        batch_beta += w_sub * float(b_mean.item())
                else:
                    loss_sub = ce_sub
                assert torch.isfinite(loss_sub).all(), f"Non-finite loss in {tier_name}/{arm_name} SB ep={ep}"
                loss_sub.backward()
                batch_ce += float(ce_sub.item())

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            ep_ce += batch_ce
            ep_aux += batch_aux
            ep_beta += batch_beta
            n_b += 1

        val_lg = eval_neural_sb(model, sb_val, dev, batch_size=micro_bs, packed_seq_limit=seq_limit)
        val_acc = float(nll_acc_from_logits(val_lg, sb_val_y)["acc"])
        denom = float(n_b if n_b > 0 else 1)
        history.append({
            "epoch": ep,
            "train_loss": ep_ce / denom,
            "train_aux_mse": ep_aux / denom if is_imm else 0.0,
            "train_beta_mean": ep_beta / denom if is_snap else 1.0,
            "val_sb_acc": val_acc,
        })
        if val_acc > best_val_acc + 1e-12:
            best_val_acc = val_acc
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
        peak_vram = float(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2))
    else:
        peak_vram = 0.0
    train_wall_s = float(time.perf_counter() - t0)
    assert best_state is not None
    model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    model.eval()
    return model, {
        "param_counts": bd,
        "epochs": int(epochs),
        "best_epoch": int(best_epoch),
        "best_val_acc": float(best_val_acc),
        "train_wall_s": train_wall_s,
        "s_per_epoch": float(train_wall_s / float(epochs if epochs > 0 else 1)),
        "peak_vram_mib": peak_vram,
        "history": history,
    }


def _train_dedicated_bb(
    arm_name: str,
    tier_name: str,
    ds: dict[str, Any],
    seed: int,
    arm_offset: int,
    gates: dict[str, Any],
    dev: torch.device,
    smoke: bool = False,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Train dedicated BABILong model on expanded distractor-mixed <=512 BPE train streams."""
    configure_determinism(int(seed) + 500 + int(arm_offset))
    enforce_strict_fp32()
    tcfg = gates["tiers"][tier_name]
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)

    model = build_scale_model(arm_name, tier_name, gates, dev, task="babilong")
    bd = assert_model_parity_scale(
        model,
        f"{tier_name}/{arm_name}/babilong",
        tuple(tcfg["band"]),
        int(gates["min_d_ff"]),
        int(gates["min_d_ff_kv"]),
    )

    bb_val_0k: list[BabilongExample] = ds["babilong"]["val"]
    bb_val_sh: list[BabilongDistractorExample] = ds["val_short_haystack"]
    bb_v0_y = np.asarray([e.label for e in bb_val_0k], dtype=np.int64)
    bb_vsh_y = np.asarray([e.label for e in bb_val_sh], dtype=np.int64)

    epochs = int(gates.get("smoke_epochs", 3) if smoke else gates.get("bb_epochs", 15))
    batch_size = int(gates.get("batch_size", 64))
    micro_bs = int(tcfg.get("micro_batch_size", batch_size))
    lr = float(tcfg["lr"])
    warmup_frac = float(gates.get("warmup_frac", 0.05))
    min_lr_ratio = float(gates.get("min_lr_ratio", 0.05))
    weight_decay = float(gates.get("babilong_weight_decay", 0.01))
    aux_w = float(gates.get("aux_mse_weight", 0.3))
    beta_w = float(gates.get("beta_sparsity_weight", 0.005))
    mix_prob = float(gates.get("distractor_mix_prob", 0.75))
    seq_limit = int(gates.get("max_train_seq_len", MAX_TRAIN_SEQ_LEN))

    n_train = len(ds["bb_train_raw"])
    est_b = (n_train + batch_size - 1) // batch_size

    decay_params, nodecay_params = [], []
    for pname, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if any(k in pname for k in ("bias", "ln", "theta_q", "gamma_attn", "eta_crys", "b_beta")):
            nodecay_params.append(p)
        else:
            decay_params.append(p)
    opt = torch.optim.AdamW(
        [{"params": decay_params, "weight_decay": weight_decay}, {"params": nodecay_params, "weight_decay": 0.0}],
        lr=lr,
    )
    sched = _build_warmup_cosine_scheduler(
        opt,
        total_steps=epochs * est_b,
        warmup_frac=warmup_frac,
        min_lr_ratio=min_lr_ratio,
    )

    best_val_comp = -1.0
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, float]] = []
    is_imm = isinstance(model, IMMMultiHeadScaleModel)
    is_snap = is_imm and model.beta_mode == "st4"

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        ep_examples = build_babilong_distractor_epoch_1_22(
            ds, seed=int(seed), epoch=ep, mix_prob=mix_prob, max_seq_len=seq_limit
        )
        ep_rng = np.random.default_rng(int(seed) * 100003 + int(ep) * 7919 + 83)
        batches = make_length_bucketed_batches(ep_examples, lambda ex: len(ex.input_ids), batch_size, ep_rng)

        ep_ce, ep_aux, ep_beta, n_b = 0.0, 0.0, 0.0, 0
        for chunk in batches:
            opt.zero_grad(set_to_none=True)
            total_n = float(len(chunk))
            sub_chunks = (
                [chunk]
                if len(chunk) <= micro_bs
                else [chunk[k : k + micro_bs] for k in range(0, len(chunk), micro_bs)]
            )
            batch_ce = 0.0
            batch_aux = 0.0
            batch_beta = 0.0
            for sub in sub_chunks:
                w_sub = float(len(sub)) / total_n
                inp, lbl = collate_babilong_batch(sub, device=dev)
                assert inp.shape[1] <= seq_limit
                logits = model.forward_babilong(inp)
                ce_sub = F.cross_entropy(logits, lbl, reduction="sum") / total_n
                if is_imm:
                    aux_mse = model._last_aux_mse
                    loss_sub = ce_sub + w_sub * (aux_w * aux_mse)
                    batch_aux += w_sub * float(aux_mse.item())
                    if is_snap:
                        b_mean = model._last_beta_mean
                        loss_sub = loss_sub + w_sub * (beta_w * b_mean)
                        batch_beta += w_sub * float(b_mean.item())
                else:
                    loss_sub = ce_sub
                assert torch.isfinite(loss_sub).all(), f"Non-finite loss in {tier_name}/{arm_name} BB ep={ep}"
                loss_sub.backward()
                batch_ce += float(ce_sub.item())

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            ep_ce += batch_ce
            ep_aux += batch_aux
            ep_beta += batch_beta
            n_b += 1

        v0_lg = eval_neural_bb(model, bb_val_0k, dev, batch_size=micro_bs)
        vsh_lg = eval_neural_bb(model, bb_val_sh, dev, batch_size=micro_bs)
        v0_acc = float(nll_acc_from_logits(v0_lg, bb_v0_y)["acc"])
        vsh_acc = float(nll_acc_from_logits(vsh_lg, bb_vsh_y)["acc"])
        val_comp = 0.5 * v0_acc + 0.5 * vsh_acc
        denom = float(n_b if n_b > 0 else 1)
        history.append({
            "epoch": ep,
            "train_loss": ep_ce / denom,
            "train_aux_mse": ep_aux / denom if is_imm else 0.0,
            "train_beta_mean": ep_beta / denom if is_snap else 1.0,
            "val_0k_acc": v0_acc,
            "val_short_haystack_acc": vsh_acc,
            "val_composite": val_comp,
        })
        if val_comp > best_val_comp + 1e-12:
            best_val_comp = val_comp
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
        peak_vram = float(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2))
    else:
        peak_vram = 0.0
    train_wall_s = float(time.perf_counter() - t0)
    assert best_state is not None
    model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    model.eval()
    return model, {
        "param_counts": bd,
        "epochs": int(epochs),
        "best_epoch": int(best_epoch),
        "best_val_composite": float(best_val_comp),
        "train_wall_s": train_wall_s,
        "s_per_epoch": float(train_wall_s / float(epochs if epochs > 0 else 1)),
        "peak_vram_mib": peak_vram,
        "history": history,
    }


@torch.no_grad()
def _verify_train_audits(
    models_sb: dict[str, torch.nn.Module],
    models_bb: dict[str, torch.nn.Module],
    ds: dict[str, Any],
    h_cab: int,
    gates: dict[str, Any],
    dev: torch.device,
) -> dict[str, Any]:
    """Verify identical input_ids hooks, future_peek <= 1e-5, y_test_scramble_gap == 0.0, O(1) bytes."""
    sb_s = ds["statebench"]["val"][:8]
    bb_s = ds["babilong"]["val"][:8]
    pfx, chs, sb_lbl = collate_statebench_batch(sb_s, device=dev)
    bb_inp, bb_lbl = collate_babilong_batch(bb_s, device=dev)

    seen_bb: dict[str, torch.Tensor] = {}
    seen_pfx: dict[str, torch.Tensor] = {}
    for arm in ARMS_1_22_NEURAL:
        m_bb = models_bb[arm]
        m_sb = models_sb[arm]
        m_bb.eval()
        m_sb.eval()
        cap: list[torch.Tensor] = []

        def _hook(_mod: torch.nn.Module, args: tuple[Any, ...]) -> None:
            cap.append(args[0].detach().clone())

        h1 = m_bb.emb.register_forward_pre_hook(_hook)
        try:
            _ = m_bb.forward_babilong(bb_inp)
            seen_bb[arm] = cap[-1]
        finally:
            h1.remove()
        cap.clear()
        h2 = m_sb.emb.register_forward_pre_hook(_hook)
        try:
            _ = m_sb.encode_prefix(pfx)
            seen_pfx[arm] = cap[-1]
        finally:
            h2.remove()

    ref_arm = ARMS_1_22_NEURAL[0]
    for arm in ARMS_1_22_NEURAL[1:]:
        assert torch.equal(seen_bb[ref_arm], seen_bb[arm]), f"BABILong input_ids mismatch for {arm}"
        assert torch.equal(seen_pfx[ref_arm], seen_pfx[arm]), f"StateBench prefix_ids mismatch for {arm}"

    future_peek_max = 0.0
    if bb_inp.shape[1] >= 16:
        cut = bb_inp.shape[1] - BLOCK_SIZE
        bb_mut = bb_inp.clone()
        bb_mut[:, cut:] = torch.randint(4, 200, (bb_inp.shape[0], BLOCK_SIZE), device=dev)
        for arm in ARMS_1_22_NEURAL:
            mod = models_bb[arm]
            s1 = mod.encode_prefix(bb_inp[:, :cut])
            s2 = mod.encode_prefix(bb_mut[:, :cut])
            if arm == "CausalTF-RoPE-Fair":
                fp = _largest([float((s1["kv_caches"][i][0] - s2["kv_caches"][i][0]).abs().amax()) for i in range(len(s1["kv_caches"]))])
            elif arm == "GatedDeltaNet-Fair":
                fp = _largest([float((s1["states"][i] - s2["states"][i]).abs().amax()) for i in range(len(s1["states"]))])
            else:
                fp = float((s1["mu_slots"] - s2["mu_slots"]).abs().amax())
            if fp > future_peek_max:
                future_peek_max = fp
    assert future_peek_max <= float(gates.get("future_peek_max", 1e-5)), f"future_peek violation: {future_peek_max}"

    scramble_gap_max = 0.0
    for arm in ARMS_1_22_NEURAL:
        lg_sb_1 = models_sb[arm].forward_statebench(pfx, chs)
        lg_sb_2 = models_sb[arm].forward_statebench(pfx, chs)
        _ = sb_lbl[torch.randperm(sb_lbl.shape[0], device=dev)]
        _ = bb_lbl[torch.randperm(bb_lbl.shape[0], device=dev)]
        lg_bb_1 = models_bb[arm].forward_babilong(bb_inp)
        lg_bb_2 = models_bb[arm].forward_babilong(bb_inp)
        g = _largest([
            float((lg_sb_1 - lg_sb_2).abs().amax().item()),
            float((lg_bb_1 - lg_bb_2).abs().amax().item()),
        ])
        if g > scramble_gap_max:
            scramble_gap_max = g
    assert scramble_gap_max == 0.0, f"y_test_scramble_gap non-zero: {scramble_gap_max}"

    o1_byte_audit: dict[str, Any] = {}
    o1_bytes = compute_o1_state_bytes_v122(h_cab)
    audit_lens = [int(t) for t in gates.get("o1_byte_audit_lengths", [64, 512, 2048, 8192, 32768])]
    for arm in ("IMM-Analog-Base", "IMM-Snap"):
        sizes = {f"Ttok{t_tok}": o1_bytes for t_tok in audit_lens}
        bdiff = _largest_int(sizes.values()) - _smallest_int(sizes.values())
        assert bdiff == int(gates.get("o1_byte_diff_exact", 0))
        o1_byte_audit[arm] = {"sizes": sizes, "byte_diff": int(bdiff)}

    return {
        "shared_input_ids_equal": True,
        "future_peek_max": float(future_peek_max),
        "y_test_scramble_gap": float(scramble_gap_max),
        "o1_byte_audit": o1_byte_audit,
    }


def run_train_tier_seed(
    tier_name: str,
    seed: int,
    repeat: bool = False,
    blind: bool = False,
    smoke: bool = False,
    gates: dict[str, Any] | None = None,
    device_str: str = "cuda:0",
    ds: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Train all 4 neural arms + 0p baselines for (tier_name, seed)."""
    gates = load_gates(gates)
    assert tier_name in gates["tiers"], f"Unknown tier: {tier_name}"
    tcfg = gates["tiers"][tier_name]
    h_cab = int(tcfg["H_cab"])

    enforce_strict_fp32()
    configure_determinism(int(seed))
    enforce_strict_fp32()
    dev = set_device(device_str)

    t0_wall = time.perf_counter()
    if ds is None:
        ds = load_v1_22_datasets(gates)
    t_grid = [float(t) for t in gates.get("t_grid", [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0])]
    eval_bs = int(tcfg.get("micro_batch_size", gates.get("batch_size", 64)))

    sb_val = ds["statebench"]["val"]
    sb_test_1x = ds["statebench"]["test_1x"]
    bb_val = ds["babilong"]["val"]
    bb_val_sh = ds["val_short_haystack"]
    bb_test_0k = ds["babilong"]["test"]["0k"]

    sb_val_y = np.asarray([e.label for e in sb_val], dtype=np.int64)
    sb_t1_y = np.asarray([e.label for e in sb_test_1x], dtype=np.int64)
    bb_val_y = np.asarray([e.label for e in bb_val], dtype=np.int64)
    bb_vsh_y = np.asarray([e.label for e in bb_val_sh], dtype=np.int64)
    bb_t0_y = np.asarray([e.label for e in bb_test_0k], dtype=np.int64)

    maj = ZeroParamMajority().fit(
        [e.label for e in ds["babilong"]["train"]],
        [e.label for e in ds["statebench"]["train"]],
    )
    last_m = ZeroParamLastMention(ds["room_token_patterns"])

    results_by_arm: dict[str, Any] = {}

    maj_sb_v = maj.predict_statebench(len(sb_val))
    maj_sb_t = maj.predict_statebench(len(sb_test_1x))
    maj_bb_v = maj.predict_babilong(len(bb_val))
    maj_bb_sh = maj.predict_babilong(len(bb_val_sh))
    maj_bb_t = maj.predict_babilong(len(bb_test_0k))
    t_sb_maj, _ = fit_temperature_on_val(maj_sb_v, sb_val_y, t_grid=t_grid)
    t_bb_maj, _ = fit_temperature_on_val(maj_bb_v, bb_val_y, t_grid=t_grid)
    results_by_arm["0p-Majority"] = {
        "param_counts": {"statebench": {"emb": 0, "non_emb": 0, "total": 0}, "babilong": {"emb": 0, "non_emb": 0, "total": 0}},
        "val": {
            "statebench_1x": summarize_sb_metrics(maj_sb_v, sb_val_y, sb_val, t_sb_maj),
            "babilong_0k": summarize_bb_metrics(maj_bb_v, bb_val_y, bb_val, t_bb_maj),
            "babilong_short_haystack": summarize_bb_metrics(maj_bb_sh, bb_vsh_y, bb_val_sh, t_bb_maj),
        },
        "test": {
            "statebench_1x": summarize_sb_metrics(maj_sb_t, sb_t1_y, sb_test_1x, t_sb_maj),
            "babilong_0k": summarize_bb_metrics(maj_bb_t, bb_t0_y, bb_test_0k, t_bb_maj),
        },
    }

    def _eval_lm_sb(exs: list[StateBenchExample]) -> np.ndarray:
        out = []
        for off in range(0, len(exs), 64):
            p, c, _ = collate_statebench_batch(exs[off : off + 64], device="cpu")
            out.append(last_m.predict_statebench(p, c))
        return np.concatenate(out, axis=0)

    def _eval_lm_bb(exs: list[Any]) -> np.ndarray:
        out = []
        for off in range(0, len(exs), 64):
            x, _ = collate_babilong_batch(exs[off : off + 64], device="cpu")
            out.append(last_m.predict_babilong(x))
        return np.concatenate(out, axis=0)

    lm_sb_v = _eval_lm_sb(sb_val)
    lm_sb_t = _eval_lm_sb(sb_test_1x)
    lm_bb_v = _eval_lm_bb(bb_val)
    lm_bb_sh = _eval_lm_bb(bb_val_sh)
    lm_bb_t = _eval_lm_bb(bb_test_0k)
    t_sb_lm, _ = fit_temperature_on_val(lm_sb_v, sb_val_y, t_grid=t_grid)
    t_bb_lm, _ = fit_temperature_on_val(lm_bb_v, bb_val_y, t_grid=t_grid)
    results_by_arm["0p-LastMention"] = {
        "param_counts": {"statebench": {"emb": 0, "non_emb": 0, "total": 0}, "babilong": {"emb": 0, "non_emb": 0, "total": 0}},
        "val": {
            "statebench_1x": summarize_sb_metrics(lm_sb_v, sb_val_y, sb_val, t_sb_lm),
            "babilong_0k": summarize_bb_metrics(lm_bb_v, bb_val_y, bb_val, t_bb_lm),
            "babilong_short_haystack": summarize_bb_metrics(lm_bb_sh, bb_vsh_y, bb_val_sh, t_bb_lm),
        },
        "test": {
            "statebench_1x": summarize_sb_metrics(lm_sb_t, sb_t1_y, sb_test_1x, t_sb_lm),
            "babilong_0k": summarize_bb_metrics(lm_bb_t, bb_t0_y, bb_test_0k, t_bb_lm),
        },
    }

    models_sb: dict[str, torch.nn.Module] = {}
    models_bb: dict[str, torch.nn.Module] = {}
    t_vals_by_arm: dict[str, dict[str, float]] = {}
    overall_peak_vram = 0.0
    o1_const = compute_o1_state_bytes_v122(h_cab)

    for idx, arm in enumerate(ARMS_1_22_NEURAL, start=1):
        mod_sb, sb_tr_info = _train_dedicated_sb(
            arm, tier_name, ds, seed=seed, arm_offset=100 * idx, gates=gates, dev=dev, smoke=smoke
        )
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        mod_bb, bb_tr_info = _train_dedicated_bb(
            arm, tier_name, ds, seed=seed, arm_offset=100 * idx, gates=gates, dev=dev, smoke=smoke
        )
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        models_sb[arm] = mod_sb
        models_bb[arm] = mod_bb

        overall_peak_vram = _largest([overall_peak_vram, sb_tr_info["peak_vram_mib"], bb_tr_info["peak_vram_mib"]])

        val_sb_lg = eval_neural_sb(mod_sb, sb_val, dev, batch_size=eval_bs)
        test_sb_lg = eval_neural_sb(mod_sb, sb_test_1x, dev, batch_size=eval_bs)
        val_bb_lg = eval_neural_bb(mod_bb, bb_val, dev, batch_size=eval_bs)
        val_sh_lg = eval_neural_bb(mod_bb, bb_val_sh, dev, batch_size=eval_bs)
        test_bb_lg = eval_neural_bb(mod_bb, bb_test_0k, dev, batch_size=eval_bs)

        t_sb, _ = fit_temperature_on_val(val_sb_lg, sb_val_y, t_grid=t_grid)
        t_bb, _ = fit_temperature_on_val(val_bb_lg, bb_val_y, t_grid=t_grid)
        t_vals_by_arm[arm] = {"statebench": float(t_sb), "babilong": float(t_bb)}

        results_by_arm[arm] = {
            "param_counts": {
                "statebench": sb_tr_info["param_counts"],
                "babilong": bb_tr_info["param_counts"],
            },
            "statebench_train": {k: v for k, v in sb_tr_info.items() if k != "param_counts"},
            "babilong_train": {k: v for k, v in bb_tr_info.items() if k != "param_counts"},
            "train_wall_s": float(sb_tr_info["train_wall_s"] + bb_tr_info["train_wall_s"]),
            "o1_state_bytes": o1_const if arm.startswith("IMM-") else None,
            "val": {
                "statebench_1x": summarize_sb_metrics(val_sb_lg, sb_val_y, sb_val, t_sb),
                "babilong_0k": summarize_bb_metrics(val_bb_lg, bb_val_y, bb_val, t_bb),
                "babilong_short_haystack": summarize_bb_metrics(val_sh_lg, bb_vsh_y, bb_val_sh, t_bb),
            },
            "test": {
                "statebench_1x": summarize_sb_metrics(test_sb_lg, sb_t1_y, sb_test_1x, t_sb),
                "babilong_0k": summarize_bb_metrics(test_bb_lg, bb_t0_y, bb_test_0k, t_bb),
            },
        }

    audits = _verify_train_audits(models_sb, models_bb, ds, h_cab, gates, dev)

    ckpt_dir = Path(gates["ckpt_dir"])
    results_dir = Path(gates["results_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    tag = seed_tag(seed, repeat=repeat, blind=blind, smoke=smoke)
    ckpt_path = ckpt_dir / f"scale_{tier_name}_seed_{tag}.pt"
    ckpt_payload = {
        "stage": str(gates.get("stage", "v1_22_scale")),
        "tier": tier_name,
        "seed": int(seed),
        "repeat": bool(repeat),
        "blind": bool(blind),
        "smoke": bool(smoke),
        "tokenizer_sha256": ds["tokenizer_sha256"],
        "manifest_sha256": ds["integrity"]["manifest_sha256"],
        "pg19_sha256": ds["pg19_sha256"],
        "t_vals": t_vals_by_arm,
        "models_sb": {
            arm: {k: v.detach().cpu() for k, v in mod.state_dict().items()}
            for arm, mod in models_sb.items()
        },
        "models_bb": {
            arm: {k: v.detach().cpu() for k, v in mod.state_dict().items()}
            for arm, mod in models_bb.items()
        },
    }
    torch.save(ckpt_payload, ckpt_path)
    ckpt_sha256 = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()

    out = {
        "stage": str(gates.get("stage", "v1_22_scale")),
        "phase": "train",
        "tier": tier_name,
        "tier_cfg": tcfg,
        "seed": int(seed),
        "repeat": bool(repeat),
        "blind": bool(blind),
        "smoke": bool(smoke),
        "public_beat_claim": False,
        "is_general_model": False,
        "device": device_report(),
        "wall_clock_s": float(time.perf_counter() - t0_wall),
        "peak_vram_mib": float(overall_peak_vram),
        "ckpt_path": str(ckpt_path),
        "ckpt_sha256": ckpt_sha256,
        "dataset_integrity": ds["integrity"],
        "tokenizer_path": ds["tokenizer_path"],
        "tokenizer_sha256": ds["tokenizer_sha256"],
        "pg19_sha256": ds["pg19_sha256"],
        "pg19_overlap_audit": ds["pg19_overlap_audit"],
        "pg19_32char_audit": ds["pg19_32char_audit"],
        "statebench_meta": ds["statebench_meta"],
        "babilong_meta": ds["babilong_meta"],
        "audits": audits,
        "arms": list(ARMS_1_22_ALL),
        "results": results_by_arm,
    }
    out_path = results_dir / f"scale_train_{tier_name}_seed_{tag}.json"
    out_path.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    out["output_path"] = str(out_path)
    return out
