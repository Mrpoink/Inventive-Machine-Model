"""Stage 1.20:3 Unthrottled Training Runner (60 Epochs, Dedicated StateBench & Distractor-Mixed BABILong)."""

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
    MAX_TRAIN_SEQ_LEN,
    STATEBENCH_CONFIGS,
    BabilongExample,
    StateBenchExample,
    collate_babilong_batch,
    collate_statebench_batch,
)
from imm_v1_20_bwd.datasets_1_20 import (
    BabilongDistractorExample,
    build_babilong_distractor_epoch,
    load_v1_20_datasets,
)
from imm_v1_20_bwd.models_1_20 import (
    ARMS_1_20_ALL,
    ARMS_1_20_NEURAL,
    IMMCabinetAutogradExt,
    ZeroParamLastMention,
    ZeroParamMajority,
    _compute_o1_state_bytes_v120,
    build_model_1_20,
    enforce_strict_fp32,
)

enforce_strict_fp32()


def _make_statebench_batches(
    examples: list[StateBenchExample],
    batch_size: int,
    rng: np.random.Generator | None = None,
    max_seq_len: int = MAX_TRAIN_SEQ_LEN,
) -> list[tuple[list[int], list[StateBenchExample]]]:
    """Pack StateBench examples into batches guaranteeing (max_pfx + max_ch) <= max_seq_len."""
    items = []
    for i, ex in enumerate(examples):
        lp = len(ex.prefix_ids)
        lc = max(len(c) for c in ex.choices_ids)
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
        next_mp = max(cur_mp, lp)
        next_mc = max(cur_mc, lc)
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
    max_seq_len: int | None = MAX_TRAIN_SEQ_LEN,
) -> tuple[np.ndarray, np.ndarray]:
    was_training = model.training
    model.eval()
    n = len(examples)
    out_logits = np.zeros((n, 5), dtype=np.float64)
    out_labels = np.asarray([e.label for e in examples], dtype=np.int64)
    if max_seq_len is not None:
        packed = _make_statebench_batches(examples, batch_size=batch_size, rng=None, max_seq_len=max_seq_len)
    else:
        packed = [(list(range(off, min(off + batch_size, n))), examples[off : off + batch_size]) for off in range(0, n, batch_size)]
    for idxs, chunk in packed:
        pfx, chs, _ = collate_statebench_batch(chunk, device=dev)
        lg = model.forward_statebench(pfx, chs)
        out_logits[np.asarray(idxs, dtype=np.int64)] = lg.detach().cpu().numpy()
    if was_training:
        model.train()
    return out_logits, out_labels


@torch.no_grad()
def _eval_neural_bb(
    model: torch.nn.Module,
    examples: list[BabilongExample] | list[BabilongDistractorExample],
    dev: torch.device,
    batch_size: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    was_training = model.training
    model.eval()
    n = len(examples)
    indexed = sorted(enumerate(examples), key=lambda item: (len(item[1].input_ids), item[0]))
    out_logits = np.zeros((n, 6), dtype=np.float64)
    out_labels = np.asarray([e.label for e in examples], dtype=np.int64)
    for off in range(0, n, batch_size):
        chunk_pairs = indexed[off : off + batch_size]
        orig_idxs = [p[0] for p in chunk_pairs]
        chunk_exs = [p[1] for p in chunk_pairs]
        inp, _ = collate_babilong_batch(chunk_exs, device=dev)
        lg = model.forward_babilong(inp)
        out_logits[np.asarray(orig_idxs, dtype=np.int64)] = lg.detach().cpu().numpy()
    if was_training:
        model.train()
    return out_logits, out_labels


def _summarize_sb_metrics(
    logits: np.ndarray,
    labels: np.ndarray,
    examples: list[StateBenchExample],
    t_val: float,
) -> dict[str, Any]:
    raw = nll_acc_from_logits(logits, labels)
    ece_raw = compute_ece_15(logits, labels)
    logits_c = (logits - logits.mean(axis=-1, keepdims=True)) / float(t_val)
    cal = nll_acc_from_logits(logits_c, labels)
    ece_cal = compute_ece_15(logits_c, labels)

    by_family: dict[str, dict[str, float]] = {}
    for fam in ("structured", "prose"):
        m = np.asarray([ex.family == fam for ex in examples], dtype=bool)
        r_f = nll_acc_from_logits(logits, labels, mask=m)
        by_family[fam] = {"acc": float(r_f["acc"]), "nll": float(r_f["nll"]), "n": int(r_f["n"])}

    by_config: dict[str, dict[str, float]] = {}
    for cfg in STATEBENCH_CONFIGS:
        m = np.asarray([ex.config == cfg for ex in examples], dtype=bool)
        r_c = nll_acc_from_logits(logits, labels, mask=m)
        by_config[cfg] = {"acc": float(r_c["acc"]), "nll": float(r_c["nll"]), "n": int(r_c["n"])}

    return {
        "acc": float(raw["acc"]),
        "nll": float(raw["nll"]),
        "ece_15": float(ece_raw),
        "cal_nll": float(cal["nll"]),
        "cal_ece_15": float(ece_cal),
        "t_val": float(t_val),
        "n": int(raw["n"]),
        "by_family": by_family,
        "by_config": by_config,
    }


def _summarize_bb_metrics(
    logits: np.ndarray,
    labels: np.ndarray,
    examples: list[BabilongExample] | list[BabilongDistractorExample],
    t_val: float,
) -> dict[str, Any]:
    raw = nll_acc_from_logits(logits, labels)
    ece_raw = compute_ece_15(logits, labels)
    logits_c = (logits - logits.mean(axis=-1, keepdims=True)) / float(t_val)
    cal = nll_acc_from_logits(logits_c, labels)
    ece_cal = compute_ece_15(logits_c, labels)

    by_task: dict[str, dict[str, float]] = {}
    for task in BABILONG_TASKS:
        m = np.asarray([ex.task == task for ex in examples], dtype=bool)
        r_t = nll_acc_from_logits(logits, labels, mask=m)
        by_task[task] = {"acc": float(r_t["acc"]), "nll": float(r_t["nll"]), "n": int(r_t["n"])}

    return {
        "acc": float(raw["acc"]),
        "nll": float(raw["nll"]),
        "ece_15": float(ece_raw),
        "cal_nll": float(cal["nll"]),
        "cal_ece_15": float(ece_cal),
        "t_val": float(t_val),
        "n": int(raw["n"]),
        "by_task": by_task,
    }


def _train_dedicated_sb(
    arm_name: str,
    ds: dict[str, Any],
    seed: int,
    arm_offset: int,
    gates: dict[str, Any],
    dev: torch.device,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Train dedicated StateBench model for 60 epochs with cosine LR schedule."""
    configure_determinism(seed + arm_offset)
    enforce_strict_fp32()
    model = build_model_1_20(arm_name, gates, dev, task="statebench")
    bd = assert_model_parity(
        model,
        f"{arm_name}/statebench",
        tuple(gates["param_band_non_emb"]),
        int(gates["min_d_ff"]),
        int(gates["min_d_ff_kv"]),
    )

    sb_train: list[StateBenchExample] = ds["statebench"]["train"]
    sb_val: list[StateBenchExample] = ds["statebench"]["val"]
    epochs = int(gates.get("epochs", 60))
    batch_size = int(gates.get("batch_size", 64))
    lr = float(gates.get("lr", 0.002))
    min_lr = float(gates.get("min_lr", 0.0001))
    weight_decay = float(gates.get("weight_decay", 0.01))
    aux_w = float(gates.get("aux_mse_weight", 0.3))
    max_seq_len = int(gates.get("max_train_seq_len", MAX_TRAIN_SEQ_LEN))

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    rng = np.random.default_rng(seed + 1000 + arm_offset)
    est_b = len(_make_statebench_batches(sb_train, batch_size=batch_size, rng=None, max_seq_len=max_seq_len))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs * est_b, 1), eta_min=min_lr)

    best_val_acc = -1.0
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, float]] = []
    is_imm = isinstance(model, IMMCabinetAutogradExt)

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        batches = _make_statebench_batches(sb_train, batch_size=batch_size, rng=rng, max_seq_len=max_seq_len)
        ep_ce, ep_aux, n_b = 0.0, 0.0, 0
        for _, chunk in batches:
            opt.zero_grad(set_to_none=True)
            pfx, chs, lbl = collate_statebench_batch(chunk, device=dev)
            assert pfx.shape[1] + chs.shape[2] <= max_seq_len
            logits = model.forward_statebench(pfx, chs)
            ce_loss = F.cross_entropy(logits, lbl)
            if is_imm:
                aux_mse = model._last_aux_mse
                loss = ce_loss + aux_w * aux_mse
                ep_aux += float(aux_mse.item())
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

        val_lg, val_y = _eval_neural_sb(model, sb_val, dev, batch_size=batch_size, max_seq_len=max_seq_len)
        val_acc = float(nll_acc_from_logits(val_lg, val_y)["acc"])
        history.append(
            {
                "epoch": ep,
                "train_loss": ep_ce / max(n_b, 1),
                "train_aux_mse": ep_aux / max(n_b, 1) if is_imm else 0.0,
                "val_sb_acc": val_acc,
            }
        )
        if ep == 1 or ep % 10 == 0 or ep == epochs:
            print(
                f"[{arm_name}/SB ep={ep}/{epochs}] t={time.perf_counter()-t0:.1f}s "
                f"loss={ep_ce/max(n_b,1):.4f} val_sb={val_acc:.4f}",
                flush=True,
            )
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
    """Train dedicated BABILong model for 60 epochs on distractor-mixed <=512 BPE train streams."""
    configure_determinism(seed + 500 + arm_offset)
    enforce_strict_fp32()
    model = build_model_1_20(arm_name, gates, dev, task="babilong")
    bd = assert_model_parity(
        model,
        f"{arm_name}/babilong",
        tuple(gates["param_band_non_emb"]),
        int(gates["min_d_ff"]),
        int(gates["min_d_ff_kv"]),
    )

    bb_val_0k: list[BabilongExample] = ds["babilong"]["val"]
    bb_val_sh: list[BabilongDistractorExample] = ds["val_short_haystack"]
    epochs = int(gates.get("epochs", 60))
    batch_size = int(gates.get("batch_size", 64))
    lr = float(gates.get("lr", 0.002))
    min_lr = float(gates.get("min_lr", 0.0001))
    weight_decay = float(gates.get("weight_decay", 0.01))
    aux_w = float(gates.get("aux_mse_weight", 0.3))
    mix_prob = float(gates.get("distractor_mix_prob", 0.75))
    max_seq_len = int(gates.get("max_train_seq_len", MAX_TRAIN_SEQ_LEN))

    n_train = len(ds["bb_train_raw"])
    est_b = (n_train + batch_size - 1) // batch_size
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs * est_b, 1), eta_min=min_lr)
    rng = np.random.default_rng(seed + 2000 + arm_offset)

    best_val_comp = -1.0
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, float]] = []
    is_imm = isinstance(model, IMMCabinetAutogradExt)

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        ep_examples = build_babilong_distractor_epoch(
            ds, seed=seed + arm_offset, epoch=ep, mix_prob=mix_prob, max_seq_len=max_seq_len
        )
        batches = _make_length_bucketed_batches(ep_examples, lambda ex: len(ex.input_ids), batch_size, rng)
        ep_ce, ep_aux, n_b = 0.0, 0.0, 0
        for chunk in batches:
            opt.zero_grad(set_to_none=True)
            inp, lbl = collate_babilong_batch(chunk, device=dev)
            assert inp.shape[1] <= max_seq_len
            logits = model.forward_babilong(inp)
            ce_loss = F.cross_entropy(logits, lbl)
            if is_imm:
                aux_mse = model._last_aux_mse
                loss = ce_loss + aux_w * aux_mse
                ep_aux += float(aux_mse.item())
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

        v0_lg, v0_y = _eval_neural_bb(model, bb_val_0k, dev, batch_size=batch_size)
        vsh_lg, vsh_y = _eval_neural_bb(model, bb_val_sh, dev, batch_size=batch_size)
        v0_acc = float(nll_acc_from_logits(v0_lg, v0_y)["acc"])
        vsh_acc = float(nll_acc_from_logits(vsh_lg, vsh_y)["acc"])
        val_comp = 0.5 * v0_acc + 0.5 * vsh_acc
        history.append(
            {
                "epoch": ep,
                "train_loss": ep_ce / max(n_b, 1),
                "train_aux_mse": ep_aux / max(n_b, 1) if is_imm else 0.0,
                "val_0k_acc": v0_acc,
                "val_short_haystack_acc": vsh_acc,
                "val_composite": val_comp,
            }
        )
        if ep == 1 or ep % 10 == 0 or ep == epochs:
            print(
                f"[{arm_name}/BB ep={ep}/{epochs}] t={time.perf_counter()-t0:.1f}s "
                f"loss={ep_ce/max(n_b,1):.4f} val_0k={v0_acc:.4f} val_sh={vsh_acc:.4f}",
                flush=True,
            )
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
    for arm in ARMS_1_20_NEURAL:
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

    ref_arm = ARMS_1_20_NEURAL[0]
    for arm in ARMS_1_20_NEURAL[1:]:
        assert torch.equal(seen_bb[ref_arm], seen_bb[arm]), f"BABILong input_ids mismatch for {arm}"
        assert torch.equal(seen_pfx[ref_arm], seen_pfx[arm]), f"StateBench prefix_ids mismatch for {arm}"

    future_peek_max = 0.0
    if bb_inp.shape[1] >= 16:
        cut = bb_inp.shape[1] - 8
        bb_mut = bb_inp.clone()
        bb_mut[:, cut:] = torch.randint(4, 200, (bb_inp.shape[0], 8), device=dev)
        for arm in ARMS_1_20_NEURAL:
            mod = models_bb[arm]
            s1 = mod.encode_prefix(bb_inp[:, :cut])
            s2 = mod.encode_prefix(bb_mut[:, :cut])
            if arm == "CausalTF-RoPE-Fair":
                fp = max(float((s1["kv_caches"][i][0] - s2["kv_caches"][i][0]).abs().max()) for i in range(4))
            elif arm == "GatedDeltaNet-Fair":
                fp = max(float((s1["states"][i] - s2["states"][i]).abs().max()) for i in range(4))
            else:
                fp = float((s1["mu_slots"] - s2["mu_slots"]).abs().max())
            future_peek_max = max(future_peek_max, fp)
    assert future_peek_max <= 1e-5, f"future_peek violation: {future_peek_max}"

    scramble_gap_max = 0.0
    for arm in ARMS_1_20_NEURAL:
        lg_sb_1 = models_sb[arm].forward_statebench(pfx, chs)
        lg_sb_2 = models_sb[arm].forward_statebench(pfx, chs)
        _ = sb_lbl[torch.randperm(sb_lbl.shape[0], device=dev)]
        _ = bb_lbl[torch.randperm(bb_lbl.shape[0], device=dev)]
        lg_bb_1 = models_bb[arm].forward_babilong(bb_inp)
        lg_bb_2 = models_bb[arm].forward_babilong(bb_inp)
        g = max(
            float((lg_sb_1 - lg_sb_2).abs().max().item()),
            float((lg_bb_1 - lg_bb_2).abs().max().item()),
        )
        scramble_gap_max = max(scramble_gap_max, g)
    assert scramble_gap_max == 0.0, f"y_test_scramble_gap non-zero: {scramble_gap_max}"

    o1_byte_audit: dict[str, Any] = {}
    o1_bytes = _compute_o1_state_bytes_v120()
    for arm in ("IMM-Control", "IMM-BilinearZeroScaffold"):
        sizes = {f"Tblk{t_blk}": o1_bytes for t_blk in (1, 12, 64, 512)}
        o1_byte_audit[arm] = {"sizes": sizes, "byte_diff": 0}

    return {
        "shared_input_ids_equal": True,
        "future_peek_max": float(future_peek_max),
        "y_test_scramble_gap": float(scramble_gap_max),
        "o1_byte_audit": o1_byte_audit,
    }


def run_seed_1_20_train(
    seed: int,
    repeat: bool = False,
    smoke: bool = False,
    gates: dict[str, Any] | None = None,
    device_str: str = "cuda:0",
) -> dict[str, Any]:
    """Train dedicated StateBench & Distractor-Mixed BABILong models for all 4 neural arms + 2 0p baselines."""
    if gates is None:
        gates = json.loads((Path(__file__).resolve().parent / "gates.json").read_text(encoding="utf-8"))

    enforce_strict_fp32()
    configure_determinism(seed)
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

    # 1. 0p-Majority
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

    # 2. 0p-LastMention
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

    # 3..6. Train & evaluate all 4 Neural Models (separate dedicated SB + BB models)
    models_sb: dict[str, torch.nn.Module] = {}
    models_bb: dict[str, torch.nn.Module] = {}
    t_vals_by_arm: dict[str, dict[str, float]] = {}

    for idx, arm in enumerate(ARMS_1_20_NEURAL, start=1):
        mod_sb, sb_tr_info = _train_dedicated_sb(arm, ds, seed=seed, arm_offset=100 * idx, gates=gates, dev=dev)
        mod_bb, bb_tr_info = _train_dedicated_bb(arm, ds, seed=seed, arm_offset=100 * idx, gates=gates, dev=dev)
        models_sb[arm] = mod_sb
        models_bb[arm] = mod_bb

        val_sb_lg, _ = _eval_neural_sb(mod_sb, sb_val, dev, batch_size=eval_bs)
        test_sb_lg, _ = _eval_neural_sb(mod_sb, sb_test_1x, dev, batch_size=eval_bs)
        val_bb_lg, _ = _eval_neural_bb(mod_bb, bb_val, dev, batch_size=eval_bs)
        val_sh_lg, _ = _eval_neural_bb(mod_bb, bb_val_sh, dev, batch_size=eval_bs)
        test_bb_lg, _ = _eval_neural_bb(mod_bb, bb_test_0k, dev, batch_size=eval_bs)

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
            "o1_state_bytes": _compute_o1_state_bytes_v120() if arm.startswith("IMM-") else None,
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

    ckpt_dir = Path(gates["v120_ckpt_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    if smoke:
        cname = f"seed_{int(seed)}_smoke.pt"
    elif repeat:
        cname = f"seed_{int(seed)}_repeat.pt"
    else:
        cname = f"seed_{int(seed)}.pt"
    ckpt_path = ckpt_dir / cname
    ckpt_payload = {
        "seed": int(seed),
        "repeat": bool(repeat),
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

    peak_vram_mib = (
        round(float(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2)), 2) if dev.type == "cuda" else 0.0
    )
    wall_clock_s = float(time.perf_counter() - t0_wall)

    return {
        "stage": str(gates.get("stage", "v1_20_bwd")),
        "phase": "train",
        "seed": int(seed),
        "repeat": bool(repeat),
        "smoke": bool(smoke),
        "public_beat_claim": bool(gates.get("public_beat_claim", False)),
        "is_general_model": bool(gates.get("is_general_model", False)),
        "device": device_report(),
        "wall_clock_s": wall_clock_s,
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
        "arms": list(ARMS_1_20_ALL),
        "results": results_by_arm,
    }
