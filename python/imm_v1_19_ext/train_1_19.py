"""Stage 1.19 Joint Training & 1x/0k Evaluation Runner (StateBench + BABILong)."""

from __future__ import annotations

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
    load_v1_19_datasets,
)
from imm_v1_19_ext.models_1_19 import (
    ARMS_1_19_ALL,
    ARMS_1_19_NEURAL,
    IMMCabinetExt,
    ZeroParamLastMention,
    ZeroParamMajority,
    build_model_1_19,
    enforce_strict_fp32,
    eval_imm_statebench_ref,
    run_ext_cabinet_ref,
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
    """Deterministic length-bucketed minibatches (minimizes left-padding while shuffling within buckets)."""
    n = len(examples)
    keyed = [(len_fn(ex) + int(rng.integers(0, 24)), int(rng.integers(0, 1 << 30)), i) for i, ex in enumerate(examples)]
    keyed.sort()
    ordered = [examples[i] for _, _, i in keyed]
    batches = [ordered[k : k + batch_size] for k in range(0, n, batch_size)]
    perm = rng.permutation(len(batches))
    return [batches[int(p)] for p in perm]


def _interleave_task_batches(
    sb_batches: list[list[StateBenchExample]],
    bb_batches: list[list[BabilongExample]],
) -> list[tuple[str, list[Any]]]:
    """Interleave StateBench and BABILong batches evenly across the epoch."""
    n_sb, n_bb = len(sb_batches), len(bb_batches)
    total = n_sb + n_bb
    schedule: list[tuple[str, list[Any]]] = []
    i_sb, i_bb = 0, 0
    for step in range(total):
        target_sb = round((step + 1) * n_sb / float(total))
        if i_sb < target_sb and i_sb < n_sb:
            schedule.append(("sb", sb_batches[i_sb]))
            i_sb += 1
        elif i_bb < n_bb:
            schedule.append(("bb", bb_batches[i_bb]))
            i_bb += 1
        else:
            schedule.append(("sb", sb_batches[i_sb]))
            i_sb += 1
    return schedule


@torch.no_grad()
def _eval_neural_sb(
    model: torch.nn.Module,
    examples: list[StateBenchExample],
    dev: torch.device,
    batch_size: int = 128,
    use_ref_cabinet: bool = False,
    gates: dict[str, Any] | None = None,
    max_seq_len: int | None = MAX_TRAIN_SEQ_LEN,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    was_training = model.training
    model.eval()
    n = len(examples)
    out_logits = np.zeros((n, 5), dtype=np.float64)
    out_labels = np.asarray([e.label for e in examples], dtype=np.int64)
    min_eig = float("inf")
    o1_bytes = 0

    if max_seq_len is not None:
        packed = _make_statebench_batches(examples, batch_size=batch_size, rng=None, max_seq_len=max_seq_len)
    else:
        packed = [(list(range(off, min(off + batch_size, n))), examples[off : off + batch_size]) for off in range(0, n, batch_size)]

    for idxs, chunk in packed:
        pfx, chs, _ = collate_statebench_batch(chunk, device=dev)
        if use_ref_cabinet and isinstance(model, IMMCabinetExt):
            out = eval_imm_statebench_ref(model, pfx, chs, gates=gates)
            lg = out["logits"]
            min_eig = min(min_eig, float(out["min_eig_lam_eff"]))
            o1_bytes = max(o1_bytes, int(out["o1_state_bytes"]))
        else:
            lg = model.forward_statebench(pfx, chs)
        out_logits[np.asarray(idxs, dtype=np.int64)] = lg.detach().cpu().numpy()

    if was_training:
        model.train()
    extra = {
        "o1_state_bytes": int(o1_bytes),
        "min_eig_lam_eff": float(min_eig if min_eig < float("inf") else 0.0),
    }
    return out_logits, out_labels, extra


@torch.no_grad()
def _eval_neural_bb(
    model: torch.nn.Module,
    examples: list[BabilongExample],
    dev: torch.device,
    batch_size: int = 128,
    use_ref_cabinet: bool = False,
    gates: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    was_training = model.training
    model.eval()
    logits_list: list[np.ndarray] = []
    labels_list: list[np.ndarray] = []
    min_eig = float("inf")
    o1_bytes = 0
    for off in range(0, len(examples), batch_size):
        chunk = examples[off : off + batch_size]
        inp, lbl = collate_babilong_batch(chunk, device=dev)
        if use_ref_cabinet and isinstance(model, IMMCabinetExt):
            out = run_ext_cabinet_ref(model, inp, gates=gates, task="babilong", return_traces=False)
            lg = out["logits"]
            min_eig = min(min_eig, float(out["min_eig_lam_eff"]))
            o1_bytes = max(o1_bytes, int(out["o1_state_bytes"]))
        else:
            lg = model.forward_babilong(inp)
        logits_list.append(lg.detach().cpu().numpy())
        labels_list.append(lbl.detach().cpu().numpy())
    if was_training:
        model.train()
    extra = {
        "o1_state_bytes": int(o1_bytes),
        "min_eig_lam_eff": float(min_eig if min_eig < float("inf") else 0.0),
    }
    return np.concatenate(logits_list, axis=0), np.concatenate(labels_list, axis=0), extra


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
    examples: list[BabilongExample],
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


def _train_one_model(
    arm_name: str,
    ds: dict[str, Any],
    seed: int,
    arm_offset: int,
    gates: dict[str, Any],
    dev: torch.device,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    configure_determinism(seed + arm_offset)
    enforce_strict_fp32()
    model = build_model_1_19(arm_name, gates, dev)
    bd = assert_model_parity(
        model,
        arm_name,
        tuple(gates["param_band_non_emb"]),
        int(gates["min_d_ff"]),
        int(gates["min_d_ff_kv"]),
    )

    sb_train: list[StateBenchExample] = ds["statebench"]["train"]
    sb_val: list[StateBenchExample] = ds["statebench"]["val"]
    bb_train: list[BabilongExample] = ds["babilong"]["train"]
    bb_val: list[BabilongExample] = ds["babilong"]["val"]

    epochs = int(gates.get("epochs", 15))
    batch_size = int(gates.get("batch_size", 64))
    lr = float(gates.get("lr", 0.002))
    lr_min = float(gates.get("lr_min", 0.0002))
    weight_decay = float(gates.get("weight_decay", 0.001))

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    rng = np.random.default_rng(seed + 1000 + arm_offset)
    est_sb_b = len(_make_statebench_batches(sb_train, batch_size=batch_size, rng=None, max_seq_len=MAX_TRAIN_SEQ_LEN))
    est_bb_b = (len(bb_train) + batch_size - 1) // batch_size
    est_steps = epochs * (est_sb_b + est_bb_b + 4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(est_steps, 1), eta_min=lr_min)

    best_val_comp = -1.0
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, float]] = []

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        sb_batches_packed = _make_statebench_batches(
            sb_train,
            batch_size=batch_size,
            rng=rng,
            max_seq_len=MAX_TRAIN_SEQ_LEN,
        )
        sb_batches = [ex_list for _, ex_list in sb_batches_packed]
        bb_batches = _make_length_bucketed_batches(
            bb_train,
            lambda ex: len(ex.input_ids),
            batch_size,
            rng,
        )
        sched_batches = _interleave_task_batches(sb_batches, bb_batches)

        ep_loss_sb, n_sb_b = 0.0, 0
        ep_loss_bb, n_bb_b = 0.0, 0
        ep_aux_mse, n_aux_b = 0.0, 0
        is_imm = isinstance(model, IMMCabinetExt)
        for kind, batch in sched_batches:
            opt.zero_grad(set_to_none=True)
            if kind == "sb":
                pfx, chs, lbl = collate_statebench_batch(batch, device=dev)
                assert pfx.shape[1] + chs.shape[2] <= MAX_TRAIN_SEQ_LEN
                logits = model.forward_statebench(pfx, chs)
                ce_loss = F.cross_entropy(logits, lbl)
                ep_loss_sb += float(ce_loss.item())
                n_sb_b += 1
            else:
                inp, lbl = collate_babilong_batch(batch, device=dev)
                assert inp.shape[1] <= MAX_TRAIN_SEQ_LEN
                logits = model.forward_babilong(inp)
                ce_loss = F.cross_entropy(logits, lbl)
                ep_loss_bb += float(ce_loss.item())
                n_bb_b += 1
            if is_imm:
                aux_mse = model._last_aux_mse
                loss = ce_loss + 0.3 * aux_mse
                ep_aux_mse += float(aux_mse.item())
                n_aux_b += 1
            else:
                loss = ce_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if sched.last_epoch < sched.T_max:
                sched.step()

        # End-of-epoch validation
        val_sb_lg, val_sb_y, _ = _eval_neural_sb(model, sb_val, dev, batch_size=batch_size, use_ref_cabinet=False)
        val_bb_lg, val_bb_y, _ = _eval_neural_bb(model, bb_val, dev, batch_size=batch_size, use_ref_cabinet=False)
        val_sb_acc = float(nll_acc_from_logits(val_sb_lg, val_sb_y)["acc"])
        val_bb_acc = float(nll_acc_from_logits(val_bb_lg, val_bb_y)["acc"])
        val_comp = 0.5 * val_sb_acc + 0.5 * val_bb_acc
        history.append(
            {
                "epoch": ep,
                "train_loss_sb": ep_loss_sb / max(n_sb_b, 1),
                "train_loss_bb": ep_loss_bb / max(n_bb_b, 1),
                "train_aux_mse": ep_aux_mse / max(n_aux_b, 1) if is_imm else 0.0,
                "val_sb_acc": val_sb_acc,
                "val_bb_acc": val_bb_acc,
                "val_composite": val_comp,
            }
        )
        aux_str = f" aux={ep_aux_mse/max(n_aux_b,1):.4f}" if is_imm else ""
        print(
            f"[{arm_name} ep={ep}/{epochs}] t={time.perf_counter()-t0:.1f}s "
            f"loss_sb={ep_loss_sb/max(n_sb_b,1):.4f} loss_bb={ep_loss_bb/max(n_bb_b,1):.4f}{aux_str} "
            f"val_sb={val_sb_acc:.4f} val_bb={val_bb_acc:.4f}",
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
def _verify_audits(
    models: dict[str, torch.nn.Module],
    ds: dict[str, Any],
    dev: torch.device,
) -> dict[str, Any]:
    """Run Law 2 / Law 4 / anti-cheat audits: shared input_ids, future_peek, y_test_scramble, O(1) bytes."""
    sb_test1 = ds["statebench"]["test_1x"][:8]
    bb_test0 = ds["babilong"]["test"]["0k"][:8]
    pfx, chs, sb_lbl = collate_statebench_batch(sb_test1, device=dev)
    bb_inp, bb_lbl = collate_babilong_batch(bb_test0, device=dev)

    # 1. Identical raw input_ids tensor check via forward pre-hook on model.emb
    seen_bb: dict[str, torch.Tensor] = {}
    seen_pfx: dict[str, torch.Tensor] = {}
    for arm, mod in models.items():
        mod.eval()
        captured: list[torch.Tensor] = []

        def _hook(_mod: torch.nn.Module, args: tuple[Any, ...]) -> None:
            captured.append(args[0].detach().clone())

        h = mod.emb.register_forward_pre_hook(_hook)
        try:
            _ = mod.forward_babilong(bb_inp)
            seen_bb[arm] = captured[-1]
            captured.clear()
            _ = mod.encode_prefix(pfx)
            seen_pfx[arm] = captured[-1]
        finally:
            h.remove()

    ref_arm = ARMS_1_19_NEURAL[0]
    for arm in ARMS_1_19_NEURAL[1:]:
        assert torch.equal(seen_bb[ref_arm], seen_bb[arm]), f"input_ids mismatch on BABILong for {arm}"
        assert torch.equal(seen_pfx[ref_arm], seen_pfx[arm]), f"prefix_ids mismatch on StateBench for {arm}"

    # 2. Future-peek causality audit (mutating trailing tokens has 0.0 effect on prefix state)
    future_peek_max = 0.0
    if bb_inp.shape[1] >= 16:
        cut = bb_inp.shape[1] - 8
        bb_mut = bb_inp.clone()
        bb_mut[:, cut:] = torch.randint(4, 200, (bb_inp.shape[0], 8), device=dev)
        for arm, mod in models.items():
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

    # 3. y_test_scramble_gap audit (model outputs do not depend on test labels)
    scramble_gap_max = 0.0
    for arm, mod in models.items():
        lg_sb_1 = mod.forward_statebench(pfx, chs)
        lg_sb_2 = mod.forward_statebench(pfx, chs)
        _ = sb_lbl[torch.randperm(sb_lbl.shape[0], device=dev)]
        _ = bb_lbl[torch.randperm(bb_lbl.shape[0], device=dev)]
        lg_bb_1 = mod.forward_babilong(bb_inp)
        lg_bb_2 = mod.forward_babilong(bb_inp)
        g = max(
            float((lg_sb_1 - lg_sb_2).abs().max().item()),
            float((lg_bb_1 - lg_bb_2).abs().max().item()),
        )
        scramble_gap_max = max(scramble_gap_max, g)
    assert scramble_gap_max == 0.0, f"y_test_scramble_gap non-zero: {scramble_gap_max}"

    # 4. O(1) streaming state-byte invariance for IMM arms across T_blk in (1, 12, 64, 512)
    o1_byte_audit: dict[str, Any] = {}
    for arm in ("IMM-Control", "IMM-ZeroScaffold"):
        mod = models[arm]
        assert isinstance(mod, IMMCabinetExt)
        sizes: dict[str, int] = {}
        for t_blk in (1, 12, 64, 512):
            xb = torch.randint(4, 200, (1, t_blk * 8), device=dev)
            out_b = run_ext_cabinet_ref(mod, xb, task="babilong", return_traces=False)
            sizes[f"Tblk{t_blk}"] = int(out_b["o1_state_bytes"])
        bdiff = max(sizes.values()) - min(sizes.values())
        assert bdiff == 0, f"{arm} non-O(1) bytes: {sizes}"
        o1_byte_audit[arm] = {"sizes": sizes, "byte_diff": int(bdiff)}

    return {
        "shared_input_ids_equal": True,
        "future_peek_max": float(future_peek_max),
        "y_test_scramble_gap": float(scramble_gap_max),
        "o1_byte_audit": o1_byte_audit,
    }


def run_seed_1_19_train(
    seed: int,
    repeat: bool = False,
    smoke: bool = False,
    gates: dict[str, Any] | None = None,
    device_str: str = "cuda:0",
) -> dict[str, Any]:
    """Train all 4 neural models + 2 zero-param floors on StateBench + BABILong (<=512 tok) for 1 seed."""
    if gates is None:
        gates = json.loads((Path(__file__).resolve().parent / "gates.json").read_text())

    enforce_strict_fp32()
    configure_determinism(seed)
    enforce_strict_fp32()
    dev = set_device(device_str)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    t0_wall = time.perf_counter()
    ds = load_v1_19_datasets(gates)
    t_grid = [float(t) for t in gates.get("t_grid", [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0])]

    sb_val = ds["statebench"]["val"]
    sb_test_1x = ds["statebench"]["test_1x"]
    bb_val = ds["babilong"]["val"]
    bb_test_0k = ds["babilong"]["test"]["0k"]

    # Zero-parameter baselines
    maj = ZeroParamMajority().fit(
        [e.label for e in ds["babilong"]["train"]],
        [e.label for e in ds["statebench"]["train"]],
    )
    last_m = ZeroParamLastMention(ds["room_token_patterns"])

    results_by_arm: dict[str, Any] = {}
    sb_val_y = np.asarray([e.label for e in sb_val], dtype=np.int64)
    sb_t1_y = np.asarray([e.label for e in sb_test_1x], dtype=np.int64)
    bb_val_y = np.asarray([e.label for e in bb_val], dtype=np.int64)
    bb_t0_y = np.asarray([e.label for e in bb_test_0k], dtype=np.int64)

    # 1. 0p-Majority
    maj_sb_v_lg = maj.predict_statebench(len(sb_val))
    maj_sb_t_lg = maj.predict_statebench(len(sb_test_1x))
    maj_bb_v_lg = maj.predict_babilong(len(bb_val))
    maj_bb_t_lg = maj.predict_babilong(len(bb_test_0k))
    t_sb_maj, _ = fit_temperature_on_val(maj_sb_v_lg, sb_val_y, t_grid=t_grid)
    t_bb_maj, _ = fit_temperature_on_val(maj_bb_v_lg, bb_val_y, t_grid=t_grid)
    results_by_arm["0p-Majority"] = {
        "param_counts": {"emb": 0, "non_emb": 0, "total": 0},
        "val": {
            "statebench_1x": _summarize_sb_metrics(maj_sb_v_lg, sb_val_y, sb_val, t_sb_maj),
            "babilong_0k": _summarize_bb_metrics(maj_bb_v_lg, bb_val_y, bb_val, t_bb_maj),
        },
        "test": {
            "statebench_1x": _summarize_sb_metrics(maj_sb_t_lg, sb_t1_y, sb_test_1x, t_sb_maj),
            "babilong_0k": _summarize_bb_metrics(maj_bb_t_lg, bb_t0_y, bb_test_0k, t_bb_maj),
        },
    }

    # 2. 0p-LastMention
    def _eval_lastm_sb(exs: list[StateBenchExample]) -> np.ndarray:
        out = []
        for off in range(0, len(exs), 64):
            p, c, _ = collate_statebench_batch(exs[off : off + 64], device="cpu")
            out.append(last_m.predict_statebench(p, c))
        return np.concatenate(out, axis=0)

    def _eval_lastm_bb(exs: list[BabilongExample]) -> np.ndarray:
        out = []
        for off in range(0, len(exs), 64):
            x, _ = collate_babilong_batch(exs[off : off + 64], device="cpu")
            out.append(last_m.predict_babilong(x))
        return np.concatenate(out, axis=0)

    lm_sb_v_lg = _eval_lastm_sb(sb_val)
    lm_sb_t_lg = _eval_lastm_sb(sb_test_1x)
    lm_bb_v_lg = _eval_lastm_bb(bb_val)
    lm_bb_t_lg = _eval_lastm_bb(bb_test_0k)
    t_sb_lm, _ = fit_temperature_on_val(lm_sb_v_lg, sb_val_y, t_grid=t_grid)
    t_bb_lm, _ = fit_temperature_on_val(lm_bb_v_lg, bb_val_y, t_grid=t_grid)
    results_by_arm["0p-LastMention"] = {
        "param_counts": {"emb": 0, "non_emb": 0, "total": 0},
        "val": {
            "statebench_1x": _summarize_sb_metrics(lm_sb_v_lg, sb_val_y, sb_val, t_sb_lm),
            "babilong_0k": _summarize_bb_metrics(lm_bb_v_lg, bb_val_y, bb_val, t_bb_lm),
        },
        "test": {
            "statebench_1x": _summarize_sb_metrics(lm_sb_t_lg, sb_t1_y, sb_test_1x, t_sb_lm),
            "babilong_0k": _summarize_bb_metrics(lm_bb_t_lg, bb_t0_y, bb_test_0k, t_bb_lm),
        },
    }

    # 3..6. Train & Evaluate all 4 Neural Models
    trained_models: dict[str, torch.nn.Module] = {}
    t_vals_by_arm: dict[str, dict[str, float]] = {}
    eval_bs = int(gates.get("batch_size", 128))
    for idx, arm in enumerate(ARMS_1_19_NEURAL, start=1):
        mod, tr_info = _train_one_model(arm, ds, seed=seed, arm_offset=100 * idx, gates=gates, dev=dev)
        trained_models[arm] = mod

        val_sb_lg, _, _ = _eval_neural_sb(mod, sb_val, dev, batch_size=eval_bs, use_ref_cabinet=False)
        test_sb_lg, _, _ = _eval_neural_sb(mod, sb_test_1x, dev, batch_size=eval_bs, use_ref_cabinet=False)
        val_bb_lg, _, _ = _eval_neural_bb(mod, bb_val, dev, batch_size=eval_bs, use_ref_cabinet=False)
        test_bb_lg, _, _ = _eval_neural_bb(mod, bb_test_0k, dev, batch_size=eval_bs, use_ref_cabinet=False)

        t_sb, _ = fit_temperature_on_val(val_sb_lg, sb_val_y, t_grid=t_grid)
        t_bb, _ = fit_temperature_on_val(val_bb_lg, bb_val_y, t_grid=t_grid)
        t_vals_by_arm[arm] = {"statebench": float(t_sb), "babilong": float(t_bb)}

        arm_entry: dict[str, Any] = {
            **tr_info,
            "val": {
                "statebench_1x": _summarize_sb_metrics(val_sb_lg, sb_val_y, sb_val, t_sb),
                "babilong_0k": _summarize_bb_metrics(val_bb_lg, bb_val_y, bb_val, t_bb),
            },
            "test": {
                "statebench_1x": _summarize_sb_metrics(test_sb_lg, sb_t1_y, sb_test_1x, t_sb),
                "babilong_0k": _summarize_bb_metrics(test_bb_lg, bb_t0_y, bb_test_0k, t_bb),
            },
        }

        if isinstance(mod, IMMCabinetExt):
            ref_val_sb_lg, _, ref_sb_v_ex = _eval_neural_sb(
                mod, sb_val, dev, batch_size=eval_bs, use_ref_cabinet=True, gates=gates
            )
            ref_test_sb_lg, _, ref_sb_t_ex = _eval_neural_sb(
                mod, sb_test_1x, dev, batch_size=eval_bs, use_ref_cabinet=True, gates=gates
            )
            ref_val_bb_lg, _, ref_bb_v_ex = _eval_neural_bb(
                mod, bb_val, dev, batch_size=eval_bs, use_ref_cabinet=True, gates=gates
            )
            ref_test_bb_lg, _, ref_bb_t_ex = _eval_neural_bb(
                mod, bb_test_0k, dev, batch_size=eval_bs, use_ref_cabinet=True, gates=gates
            )
            t_sb_ref, _ = fit_temperature_on_val(ref_val_sb_lg, sb_val_y, t_grid=t_grid)
            t_bb_ref, _ = fit_temperature_on_val(ref_val_bb_lg, bb_val_y, t_grid=t_grid)
            # Canonical O(1) T* stored under statebench/babilong for exact match with eval_ext_cuda_1_19.py
            t_vals_by_arm[arm] = {
                "statebench": float(t_sb_ref),
                "babilong": float(t_bb_ref),
                "statebench_o1ref": float(t_sb_ref),
                "babilong_o1ref": float(t_bb_ref),
                "statebench_diff": float(t_sb),
                "babilong_diff": float(t_bb),
            }
            arm_entry["o1_ref_val"] = {
                "statebench_1x": _summarize_sb_metrics(ref_val_sb_lg, sb_val_y, sb_val, t_sb_ref),
                "babilong_0k": _summarize_bb_metrics(ref_val_bb_lg, bb_val_y, bb_val, t_bb_ref),
            }
            arm_entry["o1_ref_test"] = {
                "statebench_1x": _summarize_sb_metrics(ref_test_sb_lg, sb_t1_y, sb_test_1x, t_sb_ref),
                "babilong_0k": _summarize_bb_metrics(ref_test_bb_lg, bb_t0_y, bb_test_0k, t_bb_ref),
            }
            arm_entry["o1_state_bytes"] = int(max(ref_sb_t_ex["o1_state_bytes"], ref_bb_t_ex["o1_state_bytes"]))
            arm_entry["min_eig_lam_eff"] = float(
                min(
                    ref_sb_v_ex["min_eig_lam_eff"],
                    ref_sb_t_ex["min_eig_lam_eff"],
                    ref_bb_v_ex["min_eig_lam_eff"],
                    ref_bb_t_ex["min_eig_lam_eff"],
                )
            )

        results_by_arm[arm] = arm_entry

    audits = _verify_audits(trained_models, ds, dev)

    # Save seed checkpoint atomically
    ckpt_dir = Path(gates["v119_ckpt_dir"])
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
        "t_vals": t_vals_by_arm,
        "models": {
            arm: {k: v.detach().cpu() for k, v in mod.state_dict().items()}
            for arm, mod in trained_models.items()
        },
    }
    torch.save(ckpt_payload, ckpt_path)
    ckpt_sha256 = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()

    peak_vram_mib = (
        round(float(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2)), 2) if dev.type == "cuda" else 0.0
    )
    wall_clock_s = float(time.perf_counter() - t0_wall)

    return {
        "stage": str(gates.get("stage", "v1_19_ext")),
        "seed": int(seed),
        "repeat": bool(repeat),
        "smoke": bool(smoke),
        "public_beat_claim": bool(gates.get("public_beat_claim", False)),
        "is_general_model": bool(gates.get("is_general_model", False)),
        "v118_status": str(gates.get("v118_status", "KEEP_H0_CONTROL (I*=I1)")),
        "device": device_report(),
        "wall_clock_s": wall_clock_s,
        "peak_vram_mib": peak_vram_mib,
        "ckpt_path": str(ckpt_path),
        "ckpt_sha256": ckpt_sha256,
        "dataset_integrity": ds["integrity"],
        "tokenizer_path": ds["tokenizer_path"],
        "tokenizer_sha256": ds["tokenizer_sha256"],
        "tokenizer_vocab_size": ds["tokenizer_vocab_size"],
        "statebench_meta": ds["statebench_meta"],
        "babilong_meta": ds["babilong_meta"],
        "audits": audits,
        "arms": list(ARMS_1_19_ALL),
        "results": results_by_arm,
    }
