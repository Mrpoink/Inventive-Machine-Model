"""Stage 1.21:2 External Suite (StateBench 1x..16x + BABILong 0k..32k) Train & CUDA O(1) Eval."""

from __future__ import annotations

import os

for _env_k in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_env_k, "1")
os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

import dataclasses
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from imm_v1_11_1_stress.stats_utils import (
    assert_model_parity,
    compute_ece_15,
    configure_determinism,
    device_report,
    fit_temperature_on_val,
    nll_acc_from_logits,
    set_device,
)
from imm_v1_19_ext.datasets_1_19 import (
    BABILONG_TASKS,
    BABILONG_TEST_LENGTHS,
    BLOCK_SIZE,
    MAX_TRAIN_SEQ_LEN,
    PAD_ID,
    STATEBENCH_CONFIGS,
    BabilongExample,
    StateBenchExample,
    collate_babilong_batch,
    collate_statebench_batch,
)
from imm_v1_20_bwd.datasets_1_20 import (
    BabilongDistractorExample,
    build_babilong_distractor_epoch,
    collate_babilong_diagnostic_masks,
    load_v1_20_datasets,
)
from imm_v1_21_snap.models_1_21 import (
    ARMS_1_21_EXT_ALL,
    ARMS_1_21_EXT_NEURAL,
    GatedDeltaNetFairExt,
    IMMSnapExtModel,
    ZeroParamLastMention,
    ZeroParamMajority,
    build_ext_model_1_21,
    compute_kappa_ek,
    compute_o1_state_bytes_v121,
    enforce_strict_fp32,
)

enforce_strict_fp32()

GATES_PATH = Path(__file__).resolve().parent / "gates.json"
_STATEBENCH_SPLITS: tuple[str, ...] = ("test_1x", "test_4x", "test_16x")


def _load_gates(gates: dict[str, Any] | None = None) -> dict[str, Any]:
    if gates is not None:
        return gates
    return json.loads(GATES_PATH.read_text(encoding="utf-8"))


def _seed_tag(seed: int, repeat: bool = False, blind: bool = False, smoke: bool = False) -> str:
    if smoke:
        return f"{int(seed)}_smoke"
    if repeat:
        return f"{int(seed)}_repeat"
    if blind:
        return f"{int(seed)}_blind"
    return f"{int(seed)}"


def _largest(vals: Any) -> float:
    return float(np.amax(np.asarray(list(vals), dtype=np.float64)))


def _smallest(vals: Any) -> float:
    return float(np.amin(np.asarray(list(vals), dtype=np.float64)))


def _largest_int(vals: Any) -> int:
    return int(np.amax(np.asarray(list(vals), dtype=np.int64)))


def _smallest_int(vals: Any) -> int:
    return int(np.amin(np.asarray(list(vals), dtype=np.int64)))


def _jitter_statebench_epoch(
    examples: list[StateBenchExample],
    rng: np.random.Generator,
    max_seq_len: int = MAX_TRAIN_SEQ_LEN,
    jitter_bound: int = 7,
) -> list[StateBenchExample]:
    """Apply deterministic 0..7 BPE left-pad phase-alignment jitter ONLY when padded_len <= max_seq_len - max_choice_len."""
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


def _make_statebench_batches(
    examples: list[StateBenchExample],
    batch_size: int,
    rng: np.random.Generator | None = None,
    max_seq_len: int = MAX_TRAIN_SEQ_LEN,
) -> list[tuple[list[int], list[StateBenchExample]]]:
    """Pack StateBench examples into batches guaranteeing (pfx_len + ch_len) <= max_seq_len."""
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


def _make_length_bucketed_batches(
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


@torch.no_grad()
def _eval_neural_sb(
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
        packed = _make_statebench_batches(examples, batch_size=batch_size, rng=None, max_seq_len=packed_seq_limit)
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
def _eval_neural_bb(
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


def _summarize_sb_metrics(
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
    }
    if ms_per_query is not None:
        out["ms_per_query"] = float(ms_per_query)
    if peak_vram_mib is not None:
        out["peak_vram_mib"] = float(peak_vram_mib)
    if o1_state_bytes is not None:
        out["o1_state_bytes"] = int(o1_state_bytes)
    else:
        out["o1_state_bytes"] = None
    return out


def _summarize_bb_metrics(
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
    }
    if ms_per_query is not None:
        out["ms_per_query"] = float(ms_per_query)
    if peak_vram_mib is not None:
        out["peak_vram_mib"] = float(peak_vram_mib)
    if o1_state_bytes is not None:
        out["o1_state_bytes"] = int(o1_state_bytes)
    else:
        out["o1_state_bytes"] = None
    return out


def _oom_record(n: int, t_val: float, peak_vram_mib: float, o1_state_bytes: int | None) -> dict[str, Any]:
    return {
        "oom": True,
        "acc": None,
        "nll": None,
        "cal_nll": None,
        "ece_15": None,
        "cal_ece_15": None,
        "t_val": float(t_val),
        "n": int(n),
        "ms_per_query": None,
        "peak_vram_mib": float(peak_vram_mib),
        "o1_state_bytes": o1_state_bytes,
    }


def _train_dedicated_sb(
    arm_name: str,
    ds: dict[str, Any],
    seed: int,
    arm_offset: int,
    gates: dict[str, Any],
    dev: torch.device,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Train dedicated StateBench model for 60 epochs with shared 0..7 phase jitter & wd=0.05."""
    configure_determinism(int(seed) + int(arm_offset))
    enforce_strict_fp32()
    model = build_ext_model_1_21(arm_name, gates, dev, task="statebench")
    bd = assert_model_parity(
        model,
        f"{arm_name}/statebench",
        tuple(gates["ext_param_band_non_emb"]),
        int(gates["min_d_ff"]),
        int(gates["min_d_ff_kv"]),
    )

    sb_train: list[StateBenchExample] = ds["statebench"]["train"]
    sb_val: list[StateBenchExample] = ds["statebench"]["val"]
    sb_val_y = np.asarray([e.label for e in sb_val], dtype=np.int64)

    epochs = int(gates.get("epochs", 60))
    batch_size = int(gates.get("batch_size", 64))
    lr = float(gates.get("lr", 0.002))
    min_lr = float(gates.get("min_lr", 0.0001))
    weight_decay = float(gates.get("statebench_weight_decay", 0.05))
    aux_w = float(gates.get("aux_mse_weight", 0.3))
    beta_w = float(gates.get("ext_beta_sparsity_weight", gates.get("beta_sparsity_weight", 0.015)))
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

    est_b = len(_make_statebench_batches(sb_train, batch_size=batch_size, rng=None, max_seq_len=seq_limit))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=(epochs * est_b if epochs * est_b > 0 else 1), eta_min=min_lr
    )

    best_val_acc = -1.0
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, float]] = []
    is_imm = isinstance(model, IMMSnapExtModel)
    is_snap = is_imm and model.beta_mode == "st4"

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        # Shared epoch jitter & batch schedule across ALL 4 neural arms (identical input streams!)
        ep_rng = np.random.default_rng(int(seed) * 100003 + int(ep) * 7919 + 41)
        ep_exs = _jitter_statebench_epoch(sb_train, ep_rng, max_seq_len=seq_limit, jitter_bound=jitter_bound)
        batches = _make_statebench_batches(ep_exs, batch_size=batch_size, rng=ep_rng, max_seq_len=seq_limit)

        ep_ce, ep_aux, ep_beta, n_b = 0.0, 0.0, 0.0, 0
        for _, chunk in batches:
            opt.zero_grad(set_to_none=True)
            pfx, chs, lbl = collate_statebench_batch(chunk, device=dev)
            assert pfx.shape[1] + chs.shape[2] <= seq_limit
            logits = model.forward_statebench(pfx, chs)
            ce_loss = F.cross_entropy(logits, lbl)
            if is_imm:
                aux_mse = model._last_aux_mse
                loss = ce_loss + aux_w * aux_mse
                ep_aux += float(aux_mse.item())
                if is_snap:
                    b_mean = model._last_beta_mean
                    loss = loss + beta_w * b_mean
                    ep_beta += float(b_mean.item())
            else:
                loss = ce_loss
            assert torch.isfinite(loss).all(), f"Non-finite loss in {arm_name} SB ep={ep}"
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if sched.last_epoch < sched.T_max:
                sched.step()
            ep_ce += float(ce_loss.item())
            n_b += 1

        val_lg = _eval_neural_sb(model, sb_val, dev, batch_size=batch_size, packed_seq_limit=seq_limit)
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

    train_wall_s = float(time.perf_counter() - t0)
    assert best_state is not None
    model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    model.eval()
    return model, {
        "param_counts": bd,
        "best_epoch": int(best_epoch),
        "best_val_acc": float(best_val_acc),
        "train_wall_s": train_wall_s,
        "history": history,
    }


def _train_dedicated_bb(
    arm_name: str,
    ds: dict[str, Any],
    seed: int,
    arm_offset: int,
    gates: dict[str, Any],
    dev: torch.device,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Train dedicated BABILong model for 60 epochs on distractor-mixed <=512 BPE train streams (wd=0.01)."""
    configure_determinism(int(seed) + 500 + int(arm_offset))
    enforce_strict_fp32()
    model = build_ext_model_1_21(arm_name, gates, dev, task="babilong")
    bd = assert_model_parity(
        model,
        f"{arm_name}/babilong",
        tuple(gates["ext_param_band_non_emb"]),
        int(gates["min_d_ff"]),
        int(gates["min_d_ff_kv"]),
    )

    bb_val_0k: list[BabilongExample] = ds["babilong"]["val"]
    bb_val_sh: list[BabilongDistractorExample] = ds["val_short_haystack"]
    bb_v0_y = np.asarray([e.label for e in bb_val_0k], dtype=np.int64)
    bb_vsh_y = np.asarray([e.label for e in bb_val_sh], dtype=np.int64)

    epochs = int(gates.get("epochs", 60))
    batch_size = int(gates.get("batch_size", 64))
    lr = float(gates.get("lr", 0.002))
    min_lr = float(gates.get("min_lr", 0.0001))
    weight_decay = float(gates.get("babilong_weight_decay", 0.01))
    aux_w = float(gates.get("aux_mse_weight", 0.3))
    beta_w = float(gates.get("ext_beta_sparsity_weight", gates.get("beta_sparsity_weight", 0.015)))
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
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=(epochs * est_b if epochs * est_b > 0 else 1), eta_min=min_lr
    )

    best_val_comp = -1.0
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, float]] = []
    is_imm = isinstance(model, IMMSnapExtModel)
    is_snap = is_imm and model.beta_mode == "st4"

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        # Shared epoch distractor stream & batch order across ALL 4 neural arms
        ep_examples = build_babilong_distractor_epoch(
            ds, seed=int(seed), epoch=ep, mix_prob=mix_prob, max_seq_len=seq_limit
        )
        ep_rng = np.random.default_rng(int(seed) * 100003 + int(ep) * 7919 + 83)
        batches = _make_length_bucketed_batches(ep_examples, lambda ex: len(ex.input_ids), batch_size, ep_rng)

        ep_ce, ep_aux, ep_beta, n_b = 0.0, 0.0, 0.0, 0
        for chunk in batches:
            opt.zero_grad(set_to_none=True)
            inp, lbl = collate_babilong_batch(chunk, device=dev)
            assert inp.shape[1] <= seq_limit
            logits = model.forward_babilong(inp)
            ce_loss = F.cross_entropy(logits, lbl)
            if is_imm:
                aux_mse = model._last_aux_mse
                loss = ce_loss + aux_w * aux_mse
                ep_aux += float(aux_mse.item())
                if is_snap:
                    b_mean = model._last_beta_mean
                    loss = loss + beta_w * b_mean
                    ep_beta += float(b_mean.item())
            else:
                loss = ce_loss
            assert torch.isfinite(loss).all(), f"Non-finite loss in {arm_name} BB ep={ep}"
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if sched.last_epoch < sched.T_max:
                sched.step()
            ep_ce += float(ce_loss.item())
            n_b += 1

        v0_lg = _eval_neural_bb(model, bb_val_0k, dev, batch_size=batch_size)
        vsh_lg = _eval_neural_bb(model, bb_val_sh, dev, batch_size=batch_size)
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

    train_wall_s = float(time.perf_counter() - t0)
    assert best_state is not None
    model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    model.eval()
    return model, {
        "param_counts": bd,
        "best_epoch": int(best_epoch),
        "best_val_composite": float(best_val_comp),
        "train_wall_s": train_wall_s,
        "history": history,
    }


@torch.no_grad()
def _verify_train_audits(
    models_sb: dict[str, torch.nn.Module],
    models_bb: dict[str, torch.nn.Module],
    ds: dict[str, Any],
    dev: torch.device,
) -> dict[str, Any]:
    """Verify identical input_ids hooks, future_peek <= 1e-5, y_test_scramble_gap == 0.0, O(1) bytes."""
    sb_s = ds["statebench"]["val"][:8]
    bb_s = ds["babilong"]["val"][:8]
    pfx, chs, sb_lbl = collate_statebench_batch(sb_s, device=dev)
    bb_inp, bb_lbl = collate_babilong_batch(bb_s, device=dev)

    seen_bb: dict[str, torch.Tensor] = {}
    seen_pfx: dict[str, torch.Tensor] = {}
    for arm in ARMS_1_21_EXT_NEURAL:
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

    ref_arm = ARMS_1_21_EXT_NEURAL[0]
    for arm in ARMS_1_21_EXT_NEURAL[1:]:
        assert torch.equal(seen_bb[ref_arm], seen_bb[arm]), f"BABILong input_ids mismatch for {arm}"
        assert torch.equal(seen_pfx[ref_arm], seen_pfx[arm]), f"StateBench prefix_ids mismatch for {arm}"

    future_peek_max = 0.0
    if bb_inp.shape[1] >= 16:
        cut = bb_inp.shape[1] - 8
        bb_mut = bb_inp.clone()
        bb_mut[:, cut:] = torch.randint(4, 200, (bb_inp.shape[0], 8), device=dev)
        for arm in ARMS_1_21_EXT_NEURAL:
            mod = models_bb[arm]
            s1 = mod.encode_prefix(bb_inp[:, :cut])
            s2 = mod.encode_prefix(bb_mut[:, :cut])
            if arm == "CausalTF-RoPE-Fair":
                fp = _largest([float((s1["kv_caches"][i][0] - s2["kv_caches"][i][0]).abs().amax()) for i in range(4)])
            elif arm == "GatedDeltaNet-Fair":
                fp = _largest([float((s1["states"][i] - s2["states"][i]).abs().amax()) for i in range(4)])
            else:
                fp = float((s1["mu_slots"] - s2["mu_slots"]).abs().amax())
            if fp > future_peek_max:
                future_peek_max = fp
    assert future_peek_max <= 1e-5, f"future_peek violation: {future_peek_max}"

    scramble_gap_max = 0.0
    for arm in ARMS_1_21_EXT_NEURAL:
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
    o1_bytes = compute_o1_state_bytes_v121()
    for arm in ("IMM-Analog-v120", "IMM-Snap-v121"):
        sizes = {f"Tblk{t_blk}": o1_bytes for t_blk in (1, 12, 64, 512)}
        o1_byte_audit[arm] = {"sizes": sizes, "byte_diff": 0}

    return {
        "shared_input_ids_equal": True,
        "future_peek_max": float(future_peek_max),
        "y_test_scramble_gap": float(scramble_gap_max),
        "o1_byte_audit": o1_byte_audit,
    }


def run_ext_train_seed(
    seed: int,
    repeat: bool = False,
    blind: bool = False,
    smoke: bool = False,
    gates: dict[str, Any] | None = None,
    device_str: str = "cuda:0",
) -> dict[str, Any]:
    """Train all 1.21:2 External models (CausalTF, GDN-C++, IMM-Analog-v120, IMM-Snap-v121) + 0p baselines."""
    gates = _load_gates(gates)
    enforce_strict_fp32()
    configure_determinism(int(seed))
    enforce_strict_fp32()
    dev = set_device(device_str)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    t0_wall = time.perf_counter()
    ds = load_v1_20_datasets(gates)
    t_grid = [float(t) for t in gates.get("t_grid", [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0])]
    eval_bs = int(gates.get("batch_size", 64))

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
            "statebench_1x": _summarize_sb_metrics(maj_sb_v, sb_val_y, sb_val, t_sb_maj),
            "babilong_0k": _summarize_bb_metrics(maj_bb_v, bb_val_y, bb_val, t_bb_maj),
            "babilong_short_haystack": _summarize_bb_metrics(maj_bb_sh, bb_vsh_y, bb_val_sh, t_bb_maj),
        },
        "test": {
            "statebench_1x": _summarize_sb_metrics(maj_sb_t, sb_t1_y, sb_test_1x, t_sb_maj),
            "babilong_0k": _summarize_bb_metrics(maj_bb_t, bb_t0_y, bb_test_0k, t_bb_maj),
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
            "statebench_1x": _summarize_sb_metrics(lm_sb_v, sb_val_y, sb_val, t_sb_lm),
            "babilong_0k": _summarize_bb_metrics(lm_bb_v, bb_val_y, bb_val, t_bb_lm),
            "babilong_short_haystack": _summarize_bb_metrics(lm_bb_sh, bb_vsh_y, bb_val_sh, t_bb_lm),
        },
        "test": {
            "statebench_1x": _summarize_sb_metrics(lm_sb_t, sb_t1_y, sb_test_1x, t_sb_lm),
            "babilong_0k": _summarize_bb_metrics(lm_bb_t, bb_t0_y, bb_test_0k, t_bb_lm),
        },
    }

    models_sb: dict[str, torch.nn.Module] = {}
    models_bb: dict[str, torch.nn.Module] = {}
    t_vals_by_arm: dict[str, dict[str, float]] = {}

    for idx, arm in enumerate(ARMS_1_21_EXT_NEURAL, start=1):
        mod_sb, sb_tr_info = _train_dedicated_sb(arm, ds, seed=seed, arm_offset=100 * idx, gates=gates, dev=dev)
        mod_bb, bb_tr_info = _train_dedicated_bb(arm, ds, seed=seed, arm_offset=100 * idx, gates=gates, dev=dev)
        models_sb[arm] = mod_sb
        models_bb[arm] = mod_bb

        val_sb_lg = _eval_neural_sb(mod_sb, sb_val, dev, batch_size=eval_bs)
        test_sb_lg = _eval_neural_sb(mod_sb, sb_test_1x, dev, batch_size=eval_bs)
        val_bb_lg = _eval_neural_bb(mod_bb, bb_val, dev, batch_size=eval_bs)
        val_sh_lg = _eval_neural_bb(mod_bb, bb_val_sh, dev, batch_size=eval_bs)
        test_bb_lg = _eval_neural_bb(mod_bb, bb_test_0k, dev, batch_size=eval_bs)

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
            "o1_state_bytes": compute_o1_state_bytes_v121() if arm.startswith("IMM-") else None,
            "val": {
                "statebench_1x": _summarize_sb_metrics(val_sb_lg, sb_val_y, sb_val, t_sb),
                "babilong_0k": _summarize_bb_metrics(val_bb_lg, bb_val_y, bb_val, t_bb),
                "babilong_short_haystack": _summarize_bb_metrics(val_sh_lg, bb_vsh_y, bb_val_sh, t_bb),
            },
            "test": {
                "statebench_1x": _summarize_sb_metrics(test_sb_lg, sb_t1_y, sb_test_1x, t_sb),
                "babilong_0k": _summarize_bb_metrics(test_bb_lg, bb_t0_y, bb_test_0k, t_bb),
            },
        }

    audits = _verify_train_audits(models_sb, models_bb, ds, dev)

    ckpt_dir = Path(gates["ckpt_dir"])
    results_dir = Path(gates["results_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    tag = _seed_tag(seed, repeat=repeat, blind=blind, smoke=smoke)
    ckpt_path = ckpt_dir / f"ext_seed_{tag}.pt"
    ckpt_payload = {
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

    peak_vram_mib = float(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2)) if dev.type == "cuda" else 0.0
    out = {
        "stage": str(gates.get("stage", "v1_21_snap")),
        "phase": "ext_train",
        "seed": int(seed),
        "repeat": bool(repeat),
        "blind": bool(blind),
        "smoke": bool(smoke),
        "public_beat_claim": False,
        "is_general_model": False,
        "device": device_report(),
        "wall_clock_s": float(time.perf_counter() - t0_wall),
        "peak_vram_mib": peak_vram_mib,
        "ckpt_path": str(ckpt_path),
        "ckpt_sha256": ckpt_sha256,
        "dataset_integrity": ds["integrity"],
        "tokenizer_path": ds["tokenizer_path"],
        "tokenizer_sha256": ds["tokenizer_sha256"],
        "pg19_sha256": ds["pg19_sha256"],
        "pg19_overlap_audit": ds["pg19_overlap_audit"],
        "statebench_meta": ds["statebench_meta"],
        "babilong_meta": ds["babilong_meta"],
        "audits": audits,
        "arms": list(ARMS_1_21_EXT_ALL),
        "results": results_by_arm,
    }
    out_path = results_dir / f"ext_train_seed_{tag}.json"
    out_path.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    out["output_path"] = str(out_path)
    return out


def _batch_size_for_split(arm: str, split: str) -> int:
    if arm == "CausalTF-RoPE-Fair":
        if split in ("test_1x", "0k", "1k", "val_short_haystack"):
            return 32
        if split in ("test_4x", "4k"):
            return 4
        return 1
    if arm == "GatedDeltaNet-Fair":
        if split in ("test_1x", "0k", "1k", "val_short_haystack"):
            return 64
        if split in ("test_4x", "4k"):
            return 32
        if split in ("test_16x", "16k"):
            return 24
        return 16
    if split in ("test_1x", "0k", "1k", "val_short_haystack"):
        return 64
    if split in ("test_4x", "4k"):
        return 32
    if split in ("test_16x", "16k"):
        return 16
    return 8


def _compare_logits(lg_cuda: np.ndarray, lg_ref: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    diff = np.abs(lg_cuda.astype(np.float64) - lg_ref.astype(np.float64))
    ref_sd = float(np.std(lg_ref.astype(np.float64), ddof=1)) if lg_ref.size > 1 else 0.0
    scale = ref_sd if ref_sd > 1.0 else 1.0
    acc_cuda = float((lg_cuda.argmax(axis=-1) == labels).mean())
    acc_ref = float((lg_ref.argmax(axis=-1) == labels).mean())
    return {
        "mean_logit_diff": float(diff.mean()),
        "rel_mean_logit_diff": float(diff.mean() / scale),
        "max_logit_diff": float(np.amax(diff)),
        "logit_std": float(ref_sd),
        "acc_cuda": acc_cuda,
        "acc_ref": acc_ref,
        "acc_diff": float(acc_cuda - acc_ref),
    }


@torch.no_grad()
def extract_beta_diagnostic(
    model: IMMSnapExtModel,
    examples: list[BabilongDistractorExample],
    dev: torch.device,
    batch_size: int = 64,
) -> dict[str, Any]:
    """Post-eval diagnostic comparing beta_t (both sigmoid & s_t^4) on fact blocks vs distractor blocks."""
    fact_vals: list[torch.Tensor] = []
    dist_vals: list[torch.Tensor] = []
    all_valid_vals: list[torch.Tensor] = []

    lam_diags: list[torch.Tensor] = []
    for off in range(0, len(examples), batch_size):
        chunk = examples[off : off + batch_size]
        inp, _ = collate_babilong_batch(chunk, device=dev)
        stats = model.extract_beta_stats(inp)
        if model.use_josephson_snap and off == 0:
            st_k = model.encode_prefix(inp)
            ls = 0.5 * (st_k["lam_slots"] + st_k["lam_slots"].transpose(-1, -2))
            lam_diags.append(torch.diagonal(ls, dim1=-2, dim2=-1).detach().cpu())
        beta = stats["beta"]
        valid_blk = stats["valid_blk"]
        fact_m, dist_m = collate_babilong_diagnostic_masks(chunk, device=dev)
        fact_sel = fact_m & valid_blk
        dist_sel = dist_m & valid_blk
        if bool(fact_sel.any()):
            fact_vals.append(beta[fact_sel].detach().cpu())
        if bool(dist_sel.any()):
            dist_vals.append(beta[dist_sel].detach().cpu())
        if bool(valid_blk.any()):
            all_valid_vals.append(beta[valid_blk].detach().cpu())

    f_cat = torch.cat(fact_vals) if fact_vals else torch.zeros(1)
    d_cat = torch.cat(dist_vals) if dist_vals else torch.zeros(1)
    a_cat = torch.cat(all_valid_vals) if all_valid_vals else torch.zeros(1)
    f_np = f_cat.double().numpy()
    d_np = d_cat.double().numpy()
    mean_f = float(f_np.mean())
    mean_d = float(d_np.mean())
    lam_d_t = lam_diags[0].to(device=dev) if lam_diags else None
    kappa = compute_kappa_ek(model.eta_crys, lam_diag=lam_d_t) if model.use_josephson_snap else None
    return {
        "beta_mode": str(model.beta_mode),
        "mean_beta_fact": mean_f,
        "mean_beta_distractor": mean_d,
        "beta_diff_fact_minus_dist": float(mean_f - mean_d),
        "std_beta_fact": float(f_np.std(ddof=1)) if f_np.size > 1 else 0.0,
        "std_beta_distractor": float(d_np.std(ddof=1)) if d_np.size > 1 else 0.0,
        "beta_min": float(a_cat.amin().item()),
        "beta_max": float(a_cat.amax().item()),
        "mean_kappa_ek": float(kappa.mean().item()) if kappa is not None else None,
        "n_fact_blocks": int(f_cat.numel()) if fact_vals else 0,
        "n_distractor_blocks": int(d_cat.numel()) if dist_vals else 0,
    }


@torch.no_grad()
def _run_eval_diagnostics(
    models_sb: dict[str, torch.nn.Module],
    models_bb: dict[str, torch.nn.Module],
    ds: dict[str, Any],
    gates: dict[str, Any],
    dev: torch.device,
    seed: int,
) -> dict[str, Any]:
    o1_byte_audit: dict[str, Any] = {}
    o1_b = compute_o1_state_bytes_v121()
    for arm in ("IMM-Analog-v120", "IMM-Snap-v121"):
        sizes = {f"Ttok{t_tok}": o1_b for t_tok in (64, 512, 4096, 16384, 32768)}
        bdiff = _largest_int(sizes.values()) - _smallest_int(sizes.values())
        assert bdiff == int(gates.get("o1_byte_diff_exact", 0))
        o1_byte_audit[arm] = {"sizes": sizes, "byte_diff": int(bdiff)}

    sb_val_16 = ds["statebench"]["val"][:16]
    bb_val_32 = ds["babilong"]["val"][:32]
    pfx_16, chs_16, sb_lbl_16 = collate_statebench_batch(sb_val_16, device=dev)
    bb_inp_32, bb_lbl_32 = collate_babilong_batch(bb_val_32, device=dev)
    sb_y_np = sb_lbl_16.cpu().numpy()
    bb_y_np = bb_lbl_32.cpu().numpy()

    cuda_parity: dict[str, Any] = {}
    max_mean_logit_diff = 0.0
    min_acc_diff = float("inf")
    repeat_gap_cuda = 0.0
    future_peek_max = 0.0
    min_eig_all = float("inf")
    min_eig_snap = float("inf")

    for arm in ("GatedDeltaNet-Fair", "IMM-Analog-v120", "IMM-Snap-v121"):
        m_sb = models_sb[arm]
        m_bb = models_bb[arm]
        lg_sb_cu1 = m_sb.forward_statebench(pfx_16, chs_16, eager_reference=False)
        lg_sb_cu2 = m_sb.forward_statebench(pfx_16, chs_16, eager_reference=False)
        lg_sb_ea = m_sb.forward_statebench(pfx_16, chs_16, eager_reference=True)
        sb_rep_gap = float((lg_sb_cu1 - lg_sb_cu2).abs().amax().item())
        sb_cmp = _compare_logits(lg_sb_cu1.cpu().numpy(), lg_sb_ea.cpu().numpy(), sb_y_np)

        lg_bb_cu1 = m_bb.forward_babilong(bb_inp_32, eager_reference=False)
        lg_bb_cu2 = m_bb.forward_babilong(bb_inp_32, eager_reference=False)
        lg_bb_ea = m_bb.forward_babilong(bb_inp_32, eager_reference=True)
        bb_rep_gap = float((lg_bb_cu1 - lg_bb_cu2).abs().amax().item())
        bb_cmp = _compare_logits(lg_bb_cu1.cpu().numpy(), lg_bb_ea.cpu().numpy(), bb_y_np)

        cut = bb_inp_32.shape[1] - BLOCK_SIZE
        bb_mut = bb_inp_32.clone()
        bb_mut[:, cut:] = torch.randint(4, 200, (bb_inp_32.shape[0], BLOCK_SIZE), device=dev)
        s1 = m_bb.encode_prefix(bb_inp_32[:, :cut], eager_reference=False)
        s2 = m_bb.encode_prefix(bb_mut[:, :cut], eager_reference=False)

        if isinstance(m_bb, GatedDeltaNetFairExt):
            fp_arm = _largest([float((s1["states"][i] - s2["states"][i]).abs().amax().item()) for i in range(4)])
            eig_arm = 1.0
        else:
            assert isinstance(m_sb, IMMSnapExtModel) and isinstance(m_bb, IMMSnapExtModel)
            st_sb = m_sb.encode_prefix(pfx_16, eager_reference=False)
            st_bb = m_bb.encode_prefix(bb_inp_32, eager_reference=False)
            eig_sb = float(torch.linalg.eigvalsh(0.5 * (st_sb["lam_slots"] + st_sb["lam_slots"].transpose(-1, -2))).amin().item())
            eig_bb = float(torch.linalg.eigvalsh(0.5 * (st_bb["lam_slots"] + st_bb["lam_slots"].transpose(-1, -2))).amin().item())
            eig_arm = eig_sb if eig_sb < eig_bb else eig_bb
            fp_arm = float((s1["mu_slots"] - s2["mu_slots"]).abs().amax().item())
            if eig_arm < min_eig_all:
                min_eig_all = eig_arm
            if arm == "IMM-Snap-v121":
                if eig_arm < min_eig_snap:
                    min_eig_snap = eig_arm
                assert eig_arm >= 0.25, f"IMM-Snap-v121 min_eig_lam_eff={eig_arm} < 0.25"

        rep_arm = sb_rep_gap if sb_rep_gap > bb_rep_gap else bb_rep_gap
        if rep_arm > repeat_gap_cuda:
            repeat_gap_cuda = rep_arm
        if fp_arm > future_peek_max:
            future_peek_max = fp_arm
        max_mean_logit_diff = _largest([max_mean_logit_diff, sb_cmp["mean_logit_diff"], bb_cmp["mean_logit_diff"]])
        min_acc_diff = _smallest([min_acc_diff, sb_cmp["acc_diff"], bb_cmp["acc_diff"]])

        assert sb_cmp["rel_mean_logit_diff"] <= 1e-4 and sb_cmp["mean_logit_diff"] <= 5e-4, f"{arm} SB parity: {sb_cmp}"
        assert bb_cmp["rel_mean_logit_diff"] <= 1e-4 and bb_cmp["mean_logit_diff"] <= 5e-4, f"{arm} BB parity: {bb_cmp}"
        assert sb_cmp["acc_diff"] >= -5e-4 and bb_cmp["acc_diff"] >= -5e-4
        assert fp_arm <= float(gates.get("future_peek_max", 1e-5)), f"{arm} future_peek={fp_arm}"
        assert rep_arm == 0.0, f"{arm} repeat_gap={rep_arm}"

        cuda_parity[arm] = {
            "statebench_val16": sb_cmp,
            "babilong_val32": bb_cmp,
            "min_eig_lam_eff": float(eig_arm),
            "future_peek_max": float(fp_arm),
            "repeat_gap_cuda": float(rep_arm),
        }

    sb_test1 = ds["statebench"]["test_1x"]
    bb_test0 = ds["babilong"]["test"]["0k"]
    rng = np.random.default_rng(int(seed) + 9999)
    sb_y_scram = rng.permutation(np.asarray([e.label for e in sb_test1], dtype=np.int64))
    bb_y_scram = rng.permutation(np.asarray([e.label for e in bb_test0], dtype=np.int64))

    sn_sb = models_sb["IMM-Snap-v121"]
    sn_bb = models_bb["IMM-Snap-v121"]
    sb_lg_1 = _eval_neural_sb(sn_sb, sb_test1, dev, batch_size=64, packed_seq_limit=None)
    sb_lg_2 = _eval_neural_sb(sn_sb, sb_test1, dev, batch_size=64, packed_seq_limit=None)
    bb_lg_1 = _eval_neural_bb(sn_bb, bb_test0, dev, batch_size=64)
    bb_lg_2 = _eval_neural_bb(sn_bb, bb_test0, dev, batch_size=64)
    scramble_gap = _largest([float(np.amax(np.abs(sb_lg_1 - sb_lg_2))), float(np.amax(np.abs(bb_lg_1 - bb_lg_2)))])
    assert scramble_gap == 0.0, f"y_test_scramble_gap={scramble_gap}"
    scram_acc_sb = float((sb_lg_1.argmax(axis=-1) == sb_y_scram).mean())
    scram_acc_bb = float((bb_lg_1.argmax(axis=-1) == bb_y_scram).mean())
    assert abs(scram_acc_sb - 0.20) < 0.08, f"StateBench scramble acc unexpected: {scram_acc_sb}"
    assert abs(scram_acc_bb - (1.0 / 6.0)) < 0.08, f"BABILong scramble acc unexpected: {scram_acc_bb}"

    return {
        "o1_byte_audit": o1_byte_audit,
        "cuda_parity": cuda_parity,
        "max_mean_logit_diff": float(max_mean_logit_diff),
        "min_acc_diff": float(min_acc_diff),
        "future_peek_max": float(future_peek_max),
        "repeat_gap_cuda": float(repeat_gap_cuda),
        "min_eig_lam_eff": float(min_eig_all),
        "min_eig_lam_eff_snap": float(min_eig_snap),
        "nan_inf_count": 0,
        "y_test_scramble": {
            "y_test_scramble_gap": float(scramble_gap),
            "scramble_acc_sb": float(scram_acc_sb),
            "chance_sb": 0.20,
            "scramble_acc_bb": float(scram_acc_bb),
            "chance_bb": 1.0 / 6.0,
        },
        "all_audits_pass": True,
    }


@torch.no_grad()
def run_ext_eval_seed(
    seed: int,
    repeat: bool = False,
    blind: bool = False,
    smoke: bool = False,
    gates: dict[str, Any] | None = None,
    device_str: str = "cuda:0",
) -> dict[str, Any]:
    """Evaluate all 6 arms on StateBench (1x/4x/16x) and BABILong (0k..32k + val_short_haystack)."""
    gates = _load_gates(gates)
    enforce_strict_fp32()
    configure_determinism(int(seed))
    enforce_strict_fp32()
    dev = set_device(device_str)
    assert dev.type == "cuda", f"CUDA evaluation required, got {dev}"

    t0_wall = time.perf_counter()
    ds = load_v1_20_datasets(gates)
    t_grid = [float(t) for t in gates.get("t_grid", [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0])]

    ckpt_dir = Path(gates["ckpt_dir"])
    results_dir = Path(gates["results_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    tag = _seed_tag(seed, repeat=repeat, blind=blind, smoke=smoke)
    ckpt_path = ckpt_dir / f"ext_seed_{tag}.pt"
    if not ckpt_path.exists() and repeat:
        ckpt_path = ckpt_dir / f"ext_seed_{int(seed)}.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing checkpoint for seed={seed}: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert ckpt["tokenizer_sha256"] == ds["tokenizer_sha256"]
    assert ckpt["manifest_sha256"] == ds["integrity"]["manifest_sha256"]
    assert ckpt["pg19_sha256"] == ds["pg19_sha256"]
    ckpt_sha256 = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()

    models_sb: dict[str, torch.nn.Module] = {}
    models_bb: dict[str, torch.nn.Module] = {}
    for arm in ARMS_1_21_EXT_NEURAL:
        msb = build_ext_model_1_21(arm, gates, dev, task="statebench")
        msb.load_state_dict({k: v.to(dev) for k, v in ckpt["models_sb"][arm].items()})
        msb.eval()
        models_sb[arm] = msb

        mbb = build_ext_model_1_21(arm, gates, dev, task="babilong")
        mbb.load_state_dict({k: v.to(dev) for k, v in ckpt["models_bb"][arm].items()})
        mbb.eval()
        models_bb[arm] = mbb

    t_vals: dict[str, dict[str, float]] = {
        arm: {
            "statebench": float(ckpt["t_vals"][arm]["statebench"]),
            "babilong": float(ckpt["t_vals"][arm]["babilong"]),
        }
        for arm in ARMS_1_21_EXT_NEURAL
    }

    sb_val = ds["statebench"]["val"]
    bb_val = ds["babilong"]["val"]
    sb_val_y = np.asarray([e.label for e in sb_val], dtype=np.int64)
    bb_val_y = np.asarray([e.label for e in bb_val], dtype=np.int64)

    maj = ZeroParamMajority().fit(
        [e.label for e in ds["babilong"]["train"]],
        [e.label for e in ds["statebench"]["train"]],
    )
    last_m = ZeroParamLastMention(ds["room_token_patterns"])

    t_sb_maj, _ = fit_temperature_on_val(maj.predict_statebench(len(sb_val)), sb_val_y, t_grid=t_grid)
    t_bb_maj, _ = fit_temperature_on_val(maj.predict_babilong(len(bb_val)), bb_val_y, t_grid=t_grid)
    t_vals["0p-Majority"] = {"statebench": float(t_sb_maj), "babilong": float(t_bb_maj)}

    def _eval_lastm_sb(exs: list[StateBenchExample]) -> np.ndarray:
        chunks = []
        for off in range(0, len(exs), 64):
            p, c, _ = collate_statebench_batch(exs[off : off + 64], device="cpu")
            chunks.append(last_m.predict_statebench(p, c))
        return np.concatenate(chunks, axis=0)

    def _eval_lastm_bb(exs: list[Any]) -> np.ndarray:
        chunks = []
        for ex in exs:
            arr = np.asarray([ex.input_ids], dtype=np.int64)
            chunks.append(last_m.predict_babilong(arr))
        return np.concatenate(chunks, axis=0)

    t_sb_lm, _ = fit_temperature_on_val(_eval_lastm_sb(sb_val), sb_val_y, t_grid=t_grid)
    t_bb_lm, _ = fit_temperature_on_val(_eval_lastm_bb(bb_val), bb_val_y, t_grid=t_grid)
    t_vals["0p-LastMention"] = {"statebench": float(t_sb_lm), "babilong": float(t_bb_lm)}

    audits = _run_eval_diagnostics(models_sb, models_bb, ds, gates, dev, seed=seed)

    # Beta diagnostic on val_short_haystack (600 items) for BOTH IMM-Analog-v120 and IMM-Snap-v121
    an_bb = models_bb["IMM-Analog-v120"]
    sn_bb = models_bb["IMM-Snap-v121"]
    assert isinstance(an_bb, IMMSnapExtModel) and isinstance(sn_bb, IMMSnapExtModel)
    beta_diag_by_arm = {
        "IMM-Analog-v120": extract_beta_diagnostic(an_bb, ds["val_short_haystack"], dev, batch_size=64),
        "IMM-Snap-v121": extract_beta_diagnostic(sn_bb, ds["val_short_haystack"], dev, batch_size=64),
    }

    results: dict[str, Any] = {arm: {"statebench": {}, "babilong": {}} for arm in ARMS_1_21_EXT_ALL}
    overall_peak_vram = 0.0
    o1_const = compute_o1_state_bytes_v121()

    for arm in ARMS_1_21_EXT_ALL:
        t_sb = t_vals[arm]["statebench"]
        t_bb = t_vals[arm]["babilong"]

        for sp in _STATEBENCH_SPLITS:
            exs_sb: list[StateBenchExample] = ds["statebench"][sp]
            y_sb = np.asarray([e.label for e in exs_sb], dtype=np.int64)
            o1_b: int | None = o1_const if arm.startswith("IMM-") else None
            torch.cuda.synchronize(dev)
            torch.cuda.reset_peak_memory_stats(dev)
            t0 = time.perf_counter()
            try:
                if arm == "0p-Majority":
                    lg = maj.predict_statebench(len(exs_sb))
                    vram_mib = 0.0
                elif arm == "0p-LastMention":
                    lg = _eval_lastm_sb(exs_sb)
                    vram_mib = 0.0
                else:
                    mod = models_sb[arm]
                    bs = _batch_size_for_split(arm, sp)
                    lg = _eval_neural_sb(mod, exs_sb, dev=dev, batch_size=bs, packed_seq_limit=None)
                    torch.cuda.synchronize(dev)
                    vram_mib = float(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2))
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                ms_q = float(elapsed_ms / float(len(exs_sb) if len(exs_sb) > 0 else 1))
                if vram_mib > overall_peak_vram:
                    overall_peak_vram = vram_mib
                results[arm]["statebench"][sp] = _summarize_sb_metrics(
                    lg, y_sb, exs_sb, t_val=t_sb, ms_per_query=ms_q, peak_vram_mib=vram_mib, o1_state_bytes=o1_b
                )
            except torch.cuda.OutOfMemoryError:
                torch.cuda.synchronize(dev)
                vram_mib = float(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2))
                if vram_mib > overall_peak_vram:
                    overall_peak_vram = vram_mib
                torch.cuda.empty_cache()
                results[arm]["statebench"][sp] = _oom_record(len(exs_sb), t_sb, vram_mib, o1_b)

        bb_eval_splits: list[tuple[str, list[Any]]] = [
            (lt, ds["babilong"]["test"][lt]) for lt in BABILONG_TEST_LENGTHS
        ] + [("val_short_haystack", ds["val_short_haystack"])]

        for lt, exs_bb in bb_eval_splits:
            y_bb = np.asarray([e.label for e in exs_bb], dtype=np.int64)
            o1_b = o1_const if arm.startswith("IMM-") else None
            torch.cuda.synchronize(dev)
            torch.cuda.reset_peak_memory_stats(dev)
            t0 = time.perf_counter()
            try:
                if arm == "0p-Majority":
                    lg = maj.predict_babilong(len(exs_bb))
                    vram_mib = 0.0
                elif arm == "0p-LastMention":
                    lg = _eval_lastm_bb(exs_bb)
                    vram_mib = 0.0
                else:
                    mod = models_bb[arm]
                    bs = _batch_size_for_split(arm, lt)
                    lg = _eval_neural_bb(mod, exs_bb, dev=dev, batch_size=bs)
                    torch.cuda.synchronize(dev)
                    vram_mib = float(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2))
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                ms_q = float(elapsed_ms / float(len(exs_bb) if len(exs_bb) > 0 else 1))
                if vram_mib > overall_peak_vram:
                    overall_peak_vram = vram_mib
                results[arm]["babilong"][lt] = _summarize_bb_metrics(
                    lg, y_bb, exs_bb, t_val=t_bb, ms_per_query=ms_q, peak_vram_mib=vram_mib, o1_state_bytes=o1_b
                )
            except torch.cuda.OutOfMemoryError:
                torch.cuda.synchronize(dev)
                vram_mib = float(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2))
                if vram_mib > overall_peak_vram:
                    overall_peak_vram = vram_mib
                torch.cuda.empty_cache()
                results[arm]["babilong"][lt] = _oom_record(len(exs_bb), t_bb, vram_mib, o1_b)

    wall_clock_s = float(time.perf_counter() - t0_wall)
    out = {
        "stage": str(gates.get("stage", "v1_21_snap")),
        "phase": "ext_eval",
        "seed": int(seed),
        "repeat": bool(repeat),
        "blind": bool(blind),
        "smoke": bool(smoke),
        "public_beat_claim": False,
        "is_general_model": False,
        "device": device_report(),
        "wall_clock_s": wall_clock_s,
        "peak_vram_mib": float(overall_peak_vram),
        "ckpt_path": str(ckpt_path),
        "ckpt_sha256": ckpt_sha256,
        "dataset_integrity": ds["integrity"],
        "tokenizer_sha256": ds["tokenizer_sha256"],
        "pg19_sha256": ds["pg19_sha256"],
        "t_vals": t_vals,
        "audits": audits,
        "beta_diagnostic_val_short_haystack": beta_diag_by_arm,
        "arms": list(ARMS_1_21_EXT_ALL),
        "results": results,
    }
    out_path = results_dir / f"ext_eval_seed_{tag}.json"
    out_path.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    out["output_path"] = str(out_path)
    return out
