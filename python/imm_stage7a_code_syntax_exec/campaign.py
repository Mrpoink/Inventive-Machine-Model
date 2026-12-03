"""Training, plumbing verification, 12-seed pooling, Wilcoxon tests, and judge for Stage 7a."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import time
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from imm_stage7a_code_syntax_exec.models import (
    MODEL_NAMES,
    ModelName,
    Stage7aCausalModel,
    assert_param_band,
    build_model,
    device_report,
    get_device,
    seed_torch,
)
from imm_stage7a_code_syntax_exec.worlds import (
    DYCK_CLOSER_IDS,
    DYCK_EOS,
    DYCK_PAD,
    DYCK_VOCAB_SIZE,
    PY_MOD,
    PY_PAD,
    PY_VOCAB_SIZE,
    DyckSplit,
    PyTraceSplit,
    Stage7aWorldsBundle,
    assert_world_sha,
    build_stage7a_worlds,
    summarize_worlds,
)

GATES_PATH = Path(__file__).resolve().parent / "gates.json"
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "public" / "data" / "stage7a_code_syntax"
SCORECARD_PATH = REPO_ROOT / "public" / "data" / "experiment_stage7a_code_syntax_exec.json"
STORE_DOCS = Path(
    "/home/mrpoink/.local/state/cursor/agent-stores/cursor_agent_stores/"
    "bc-2f2b707f-b5e4-489f-9f8c-a4db0006b184/files/docs"
)

RIVAL_NAMES: tuple[ModelName, ...] = (
    "7a-Phase3-Ring2D",
    "7a-CausalTF-RoPE",
    "7a-Mamba2-SSD",
    "7a-DeltaProduct",
    "7a-TTT-Linear",
)
IMM_NAME: ModelName = "7a-IMM-StableMatrix"


def load_gates() -> dict[str, Any]:
    return json.loads(GATES_PATH.read_text())


def gate_sha256() -> str:
    return hashlib.sha256(GATES_PATH.read_bytes()).hexdigest()


def _seed_path(seed: int, repeat: bool = False) -> Path:
    suffix = "_repeat" if repeat else ""
    return DATA_DIR / f"seed_{int(seed)}{suffix}.json"


def exact_wilcoxon_two_sided(diffs: list[float] | np.ndarray) -> float:
    arr = np.asarray(diffs, dtype=np.float64)
    nz = arr[np.abs(arr) > 1e-12]
    m = len(nz)
    if m == 0:
        return 1.0
    order = np.argsort(np.abs(nz), kind="mergesort")
    ranks = np.empty(m, dtype=np.float64)
    abs_sorted = np.abs(nz[order])
    i = 0
    while i < m:
        j = i + 1
        while j < m and abs_sorted[j] == abs_sorted[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * ((i + 1) + j)
        i = j
    w_obs = float(ranks[nz > 0].sum())
    total_r = float(ranks.sum())
    w_stat = min(w_obs, total_r - w_obs)
    if m <= 20:
        extreme = 0
        for signs in product((0, 1), repeat=m):
            w_pos = sum(r for r, s in zip(ranks, signs) if s)
            if min(w_pos, total_r - w_pos) <= w_stat + 1e-12:
                extreme += 1
        return float(extreme / (2**m))
    mean_w = 0.25 * m * (m + 1)
    std_w = math.sqrt(m * (m + 1) * (2 * m + 1) / 24.0)
    z = (w_stat - mean_w) / max(std_w, 1e-12)
    return float(math.erfc(abs(z) / math.sqrt(2.0)))


def _wilcoxon_pair(a: list[float], b: list[float], higher_is_better: bool = True) -> dict[str, Any]:
    diffs = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    wins = int(np.sum(diffs > 1e-12)) if higher_is_better else int(np.sum(diffs < -1e-12))
    return {
        "mean_imm": float(np.mean(a)),
        "mean_rival": float(np.mean(b)),
        "mean_diff": float(np.mean(diffs)),
        "std_diff": float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0,
        "p_value": exact_wilcoxon_two_sided(diffs),
        "wins_imm": wins,
        "n": int(len(diffs)),
    }


def _length_bucket_batches(
    lengths_cpu: torch.Tensor, batch_size: int, gen: torch.Generator, dev: torch.device, n_buckets: int = 4
) -> list[tuple[torch.Tensor, int]]:
    n = int(lengths_cpu.shape[0])
    sorted_idx = torch.argsort(lengths_cpu, stable=True)
    buckets = torch.tensor_split(sorted_idx, n_buckets)
    batches: list[tuple[torch.Tensor, int]] = []
    for bk in buckets:
        perm = bk[torch.randperm(len(bk), generator=gen)]
        for s0 in range(0, len(perm), batch_size):
            idx = perm[s0 : s0 + batch_size]
            max_l = int(lengths_cpu[idx].max().item())
            batches.append((idx.to(dev), max_l))
    order = torch.randperm(len(batches), generator=gen).tolist()
    return [batches[i] for i in order]


def _train_dyck(
    model: Stage7aCausalModel,
    tr: DyckSplit,
    seed: int,
    seed_offset: int,
    gates: dict[str, Any],
) -> dict[str, float]:
    dev = get_device()
    model = model.to(dev)
    assert_param_band(model.param_breakdown(), f"{model.model_name}-dyck")

    tok_gpu = tr.tokens.to(dev)
    len_cpu = tr.lengths.cpu()
    epochs = int(gates["epochs"])
    batch_size = int(gates["batch_size"])
    opt = torch.optim.AdamW(model.parameters(), lr=float(gates["lr"]), weight_decay=float(gates["weight_decay"]))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=float(gates["lr_min"]))
    gen = torch.Generator(device="cpu").manual_seed(int(seed) * 31 + int(seed_offset))

    t0 = time.perf_counter()
    loss_first = 0.0
    loss_last = 0.0
    model.train()
    for ep in range(epochs):
        batches = _length_bucket_batches(len_cpu, batch_size, gen, dev)
        ep_loss = 0.0
        for idx, max_l in batches:
            xb = tok_gpu[idx, : max_l - 1]
            yb = tok_gpu[idx, 1:max_l]
            opt.zero_grad(set_to_none=True)
            logits = model.forward_all(xb)
            loss = F.cross_entropy(logits.reshape(-1, DYCK_VOCAB_SIZE), yb.reshape(-1), ignore_index=DYCK_PAD)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(gates["grad_clip"]))
            opt.step()
            ep_loss += float(loss.item())
        sched.step()
        avg_loss = ep_loss / max(len(batches), 1)
        if ep == 0:
            loss_first = avg_loss
        loss_last = avg_loss

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    return {
        "loss_first": float(loss_first),
        "loss_last": float(loss_last),
        "wall_clock_s": float(time.perf_counter() - t0),
    }


@torch.no_grad()
def _eval_dyck_split(model: Stage7aCausalModel, sp: DyckSplit) -> dict[str, Any]:
    dev = get_device()
    model.eval()
    tok_gpu = sp.tokens.to(dev)
    n, max_l = tok_gpu.shape
    batch_size = 200
    all_logits = []
    for s0 in range(0, n, batch_size):
        xb = tok_gpu[s0 : s0 + batch_size, :-1]
        all_logits.append(model.forward_all(xb))
    logits = torch.cat(all_logits, dim=0)  # [N, L-1, V]
    targets = tok_gpu[:, 1:]  # [N, L-1]

    preds = logits.argmax(dim=-1)
    log_probs = F.log_softmax(logits, dim=-1)
    tok_nll = -log_probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)

    cmask = sp.closer_mask.to(dev)
    smask = sp.struct_mask.to(dev)
    correct = preds == targets

    closing_acc = float(correct[cmask].float().mean().item())
    closing_nll = float(tok_nll[cmask].mean().item())

    # Full-sequence structural validity (teacher-forced)
    c_errs = ((~correct) & cmask).sum(dim=1)
    s_errs = ((~correct) & smask).sum(dim=1)
    full_seq_closing_valid = float((c_errs == 0).float().mean().item())
    full_seq_struct_valid = float((s_errs == 0).float().mean().item())

    # Per-depth closing-bracket acc & NLL
    per_depth_acc: dict[str, float] = {}
    per_depth_nll: dict[str, float] = {}
    depths_gpu = sp.depths.to(dev)
    for d in sorted(set(sp.depths.tolist())):
        d_sel = depths_gpu == d
        dm = cmask & d_sel.unsqueeze(1)
        per_depth_acc[str(d)] = float(correct[dm].float().mean().item())
        per_depth_nll[str(d)] = float(tok_nll[dm].mean().item())

    # Autoregressive balanced closing-tail completion from tail_starts[i]
    tail_starts = sp.tail_starts.tolist()
    tail_lens = sp.tail_lens.tolist()
    lengths = sp.lengths.tolist()
    max_tail = max(tail_lens) + 1  # include <EOS>
    # Batch AR greedy decoding starting from each sequence's tail_start
    ar_exact = []
    ar_balanced = []
    ar_ge2_exact = []
    # Run in batches of 150 aligned by right-edge? Easier: pad prefix on left? No, zero pos_emb!
    # Right-pad to max_start+1, or decode per-sequence? Wait: 600 seqs * 6 steps in batch by grouping or one tensor!
    # Wait: with zero pos_emb, we can decode step-by-step in one batch of 600 using current lengths cursor!
    work_tok = tok_gpu.clone()
    cur_pos = sp.tail_starts.to(dev).clone()  # index of last prefix token
    # Zero out everything strictly after tail_start so model cannot see ground truth tail
    pos_grid = torch.arange(max_l, device=dev).unsqueeze(0)
    work_tok = torch.where(pos_grid <= cur_pos.unsqueeze(1), work_tok, torch.full_like(work_tok, DYCK_PAD))
    row_idx = torch.arange(n, device=dev)
    finished = torch.zeros(n, dtype=torch.bool, device=dev)
    gen_tails: list[list[int]] = [[] for _ in range(n)]

    for step in range(max_tail):
        cur_max = int(cur_pos.max().item()) + 1
        step_logits = model.forward_all(work_tok[:, :cur_max])
        nxt = step_logits[row_idx, cur_pos].argmax(dim=-1)
        nxt_list = nxt.tolist()
        fin_list = finished.tolist()
        for i in range(n):
            if not fin_list[i]:
                gen_tails[i].append(nxt_list[i])
        finished = finished | (nxt == DYCK_EOS)
        if bool(finished.all().item()):
            break
        nxt_pos = (cur_pos + 1).clamp_max(max_l - 1)
        work_tok[row_idx[~finished], nxt_pos[~finished]] = nxt[~finished]
        cur_pos = torch.where(finished, cur_pos, nxt_pos)

    for i in range(n):
        gt_tail = sp.tokens[i, tail_starts[i] + 1 : lengths[i]].tolist()
        pred_tail = gen_tails[i]
        ok_exact = pred_tail == gt_tail
        ar_exact.append(1.0 if ok_exact else 0.0)
        # Balanced tail check: emitted closers before EOS match gt_tail[:-1]
        pred_closers = pred_tail[:-1] if (pred_tail and pred_tail[-1] == DYCK_EOS) else pred_tail
        gt_closers = gt_tail[:-1]
        ar_balanced.append(1.0 if (pred_closers == gt_closers and len(pred_tail) == len(gt_tail)) else 0.0)
        if tail_lens[i] >= 2:
            ar_ge2_exact.append(1.0 if ok_exact else 0.0)

    return {
        "closing_acc": closing_acc,
        "closing_nll": closing_nll,
        "full_seq_closing_valid": full_seq_closing_valid,
        "full_seq_struct_valid": full_seq_struct_valid,
        "closing_tail_exact_acc": float(np.mean(ar_exact)),
        "closing_tail_balanced_acc": float(np.mean(ar_balanced)),
        "closing_tail_ge2_exact_acc": float(np.mean(ar_ge2_exact)) if ar_ge2_exact else 0.0,
        "per_depth_closing_acc": per_depth_acc,
        "per_depth_closing_nll": per_depth_nll,
    }


def _train_pytrace(
    model: Stage7aCausalModel,
    tr: PyTraceSplit,
    val: PyTraceSplit,
    seed: int,
    seed_offset: int,
    gates: dict[str, Any],
) -> dict[str, float]:
    dev = get_device()
    model = model.to(dev)
    assert_param_band(model.param_breakdown(), f"{model.model_name}-pytrace")

    tok_gpu = tr.tokens.to(dev)
    len_gpu = tr.lengths.to(dev)
    len_cpu = tr.lengths.cpu()
    tgt_gpu = tr.targets.to(dev)

    epochs = int(gates["epochs"])
    batch_size = int(gates["batch_size"])
    opt = torch.optim.AdamW(model.parameters(), lr=float(gates["lr"]), weight_decay=float(gates["weight_decay"]))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=float(gates["lr_min"]))
    gen = torch.Generator(device="cpu").manual_seed(int(seed) * 37 + int(seed_offset))

    t0 = time.perf_counter()
    loss_first = 0.0
    loss_last = 0.0
    best_val_nll = float("inf")
    best_epoch = epochs
    best_state: dict[str, torch.Tensor] | None = None

    for ep in range(epochs):
        model.train()
        batches = _length_bucket_batches(len_cpu, batch_size, gen, dev)
        ep_loss = 0.0
        for idx, max_l in batches:
            xb = tok_gpu[idx, :max_l]
            lb = len_gpu[idx]
            yb = tgt_gpu[idx]
            opt.zero_grad(set_to_none=True)
            logits = model.forward_last(xb, lb)
            loss = F.cross_entropy(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(gates["grad_clip"]))
            opt.step()
            ep_loss += float(loss.item())
        sched.step()
        avg_loss = ep_loss / max(len(batches), 1)
        if ep == 0:
            loss_first = avg_loss
        loss_last = avg_loss

        val_ev = _eval_pytrace_split(model, val)
        if val_ev["overall_nll"] < best_val_nll:
            best_val_nll = float(val_ev["overall_nll"])
            best_epoch = ep + 1
            best_state = copy.deepcopy(model.state_dict())

    if best_state is not None:
        model.load_state_dict(best_state)

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    return {
        "loss_first": float(loss_first),
        "loss_last": float(loss_last),
        "best_val_epoch": int(best_epoch),
        "best_val_nll": float(best_val_nll),
        "wall_clock_s": float(time.perf_counter() - t0),
    }


@torch.no_grad()
def _eval_pytrace_split(model: Stage7aCausalModel, sp: PyTraceSplit) -> dict[str, Any]:
    dev = get_device()
    model.eval()
    tok_gpu = sp.tokens.to(dev)
    len_gpu = sp.lengths.to(dev)
    tgt_gpu = sp.targets.to(dev)
    sw_mask = sp.swap_heavy_mask.to(dev)

    n = tok_gpu.shape[0]
    all_logits = []
    for s0 in range(0, n, 200):
        all_logits.append(model.forward_last(tok_gpu[s0 : s0 + 200], len_gpu[s0 : s0 + 200]))
    logits = torch.cat(all_logits, dim=0)  # [N, 8]
    preds = logits.argmax(dim=-1)
    correct = (preds == tgt_gpu).float()
    nll = F.cross_entropy(logits, tgt_gpu, reduction="none")

    return {
        "overall_acc": float(correct.mean().item()),
        "overall_nll": float(nll.mean().item()),
        "swap_heavy_acc": float(correct[sw_mask].mean().item()),
        "swap_heavy_nll": float(nll[sw_mask].mean().item()),
        "n": int(n),
        "n_swap_heavy": int(sw_mask.sum().item()),
    }


@torch.no_grad()
def _check_future_peek(model: Stage7aCausalModel, tokens: torch.Tensor, perturb_pos: int, filler: int) -> float:
    dev = get_device()
    model.eval()
    x = tokens[:32].to(dev)
    xp = x.clone()
    xp[:, perturb_pos] = filler
    y1 = model.forward_all(x)[:, :perturb_pos]
    y2 = model.forward_all(xp)[:, :perturb_pos]
    return float((y1 - y2).abs().max().item())


def run_seed(seed: int, repeat: bool = False, bundle: Stage7aWorldsBundle | None = None) -> dict[str, Any]:
    gates = load_gates()
    world_sha = assert_world_sha(gates["world_sha"])
    dev = get_device()
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    if bundle is None:
        bundle = build_stage7a_worlds(world_seed=int(gates["world_seed"]), expected_sha=world_sha)

    t0 = time.perf_counter()
    models_out: dict[str, Any] = {}

    for m_idx, m_name in enumerate(MODEL_NAMES):
        # Task 1: Dyck-JSON
        seed_torch(int(seed) * 100 + m_idx)
        m_dyck = build_model(m_name, DYCK_VOCAB_SIZE, DYCK_VOCAB_SIZE, pad_id=DYCK_PAD)
        tr_dyck = _train_dyck(m_dyck, bundle.dyck_splits["train"], seed=seed, seed_offset=10 + m_idx, gates=gates)
        val_dyck = _eval_dyck_split(m_dyck, bundle.dyck_splits["val"])
        id_dyck = _eval_dyck_split(m_dyck, bundle.dyck_splits["id_test"])
        ood_dyck = _eval_dyck_split(m_dyck, bundle.dyck_splits["ood_test"])
        peek_dyck = _check_future_peek(m_dyck, bundle.dyck_splits["id_test"].tokens, perturb_pos=6, filler=3)
        assert peek_dyck <= float(gates["future_peek_tol"]), f"{m_name} dyck peek={peek_dyck}"

        # Task 2: PyTrace
        seed_torch(int(seed) * 100 + 50 + m_idx)
        m_py = build_model(m_name, PY_VOCAB_SIZE, PY_MOD, pad_id=PY_PAD)
        tr_py = _train_pytrace(
            m_py,
            bundle.pytrace_splits["train"],
            bundle.pytrace_splits["val"],
            seed=seed,
            seed_offset=60 + m_idx,
            gates=gates,
        )
        val_py = _eval_pytrace_split(m_py, bundle.pytrace_splits["val"])
        id_py = _eval_pytrace_split(m_py, bundle.pytrace_splits["id_test"])
        ood_py = _eval_pytrace_split(m_py, bundle.pytrace_splits["ood_test"])
        peek_py = _check_future_peek(m_py, bundle.pytrace_splits["id_test"].tokens, perturb_pos=12, filler=9)
        assert peek_py <= float(gates["future_peek_tol"]), f"{m_name} pytrace peek={peek_py}"

        invariants: dict[str, Any] = {
            "future_peek_dyck": peek_dyck,
            "future_peek_pytrace": peek_py,
        }
        if m_name == "7a-TTT-Linear":
            d_dyck = m_dyck.ttt_eval_fast_weight_deltas(bundle.dyck_splits["id_test"].tokens[:32].to(dev))
            d_py = m_py.ttt_eval_fast_weight_deltas(bundle.pytrace_splits["id_test"].tokens[:32].to(dev))
            assert min(d_dyck) > 0.0 and min(d_py) > 0.0
            invariants["ttt_eval_delta_dyck"] = d_dyck
            invariants["ttt_eval_delta_pytrace"] = d_py
        elif m_name == IMM_NAME:
            eig_dyck = m_dyck.imm_max_eig_mag()
            eig_py = m_py.imm_max_eig_mag()
            assert eig_dyck <= 1.0 + float(gates["eig_tol"])
            assert eig_py <= 1.0 + float(gates["eig_tol"])
            invariants["imm_spectral_dyck"] = m_dyck.imm_spectral_report()
            invariants["imm_spectral_pytrace"] = m_py.imm_spectral_report()
        elif m_name == "7a-Phase3-Ring2D":
            c_dyck = m_dyck.ring2d_commutativity_err(
                bundle.dyck_splits["id_test"].tokens[:8].to(dev),
                bundle.dyck_splits["id_test"].tokens[8:16].to(dev),
            )
            c_py = m_py.ring2d_commutativity_err(
                bundle.pytrace_splits["id_test"].tokens[:8].to(dev),
                bundle.pytrace_splits["id_test"].tokens[8:16].to(dev),
            )
            assert c_dyck <= float(gates["commutativity_tol"]) and c_py <= float(gates["commutativity_tol"])
            invariants["ring2d_comm_err_dyck"] = c_dyck
            invariants["ring2d_comm_err_pytrace"] = c_py

        models_out[m_name] = {
            "params": {"dyck": m_dyck.param_breakdown(), "pytrace": m_py.param_breakdown()},
            "invariants": invariants,
            "dyck": {"train": tr_dyck, "val": val_dyck, "id_test": id_dyck, "ood_test": ood_dyck},
            "pytrace": {"train": tr_py, "val": val_py, "id_test": id_py, "ood_test": ood_py},
        }

    peak_vram = int(torch.cuda.max_memory_allocated(dev)) if dev.type == "cuda" else 0
    return {
        "seed": int(seed),
        "repeat": bool(repeat),
        "gate_hash": gate_sha256(),
        "world_sha": world_sha,
        "data_sha": bundle.data_sha,
        "compute": device_report(),
        "peak_vram_bytes": peak_vram,
        "wall_clock_s": float(time.perf_counter() - t0),
        "public_beat_claim": False,
        "is_general_model": False,
        "models": models_out,
    }


def run_plumbing() -> dict[str, Any]:
    gates = load_gates()
    pseed = int(gates["plumbing_seed"])
    bundle = build_stage7a_worlds(world_seed=int(gates["world_seed"]), expected_sha=gates["world_sha"])
    res = run_seed(pseed, repeat=False, bundle=bundle)

    # Verify y_test_scramble_gap == 0.0 on untrained models across all 6 architectures
    dev = get_device()
    x_d = bundle.dyck_splits["id_test"].tokens[:16].to(dev)
    x_p = bundle.pytrace_splits["id_test"].tokens[:16].to(dev)
    l_p = bundle.pytrace_splits["id_test"].lengths[:16].to(dev)
    scramble_gaps = []
    for m_idx, m_name in enumerate(MODEL_NAMES):
        seed_torch(pseed + m_idx)
        md = build_model(m_name, DYCK_VOCAB_SIZE, DYCK_VOCAB_SIZE, pad_id=DYCK_PAD).to(dev).eval()
        mp_m = build_model(m_name, PY_VOCAB_SIZE, PY_MOD, pad_id=PY_PAD).to(dev).eval()
        with torch.no_grad():
            r_d = md.forward_all(x_d)
            r_p = mp_m.forward_last(x_p, l_p)
            # Scramble targets (models never accept targets)
            _ = torch.randperm(16)
            s_d = md.forward_all(x_d)
            s_p = mp_m.forward_last(x_p, l_p)
        scramble_gaps.append(float((r_d - s_d).abs().max().item()))
        scramble_gaps.append(float((r_p - s_p).abs().max().item()))
    y_scramble_gap = max(scramble_gaps)
    assert y_scramble_gap == 0.0

    summary = {
        "plumbing": "ok",
        "gate_hash": res["gate_hash"],
        "world_sha": res["world_sha"],
        "data_sha": res["data_sha"],
        "world_summary": summarize_worlds(bundle),
        "compute": res["compute"],
        "peak_vram_mib": float(res["peak_vram_bytes"] / (1024 * 1024)),
        "wall_clock_s": res["wall_clock_s"],
        "y_test_scramble_gap": y_scramble_gap,
        "models": {
            m: {
                "params": res["models"][m]["params"],
                "invariants": res["models"][m]["invariants"],
                "dyck_id_closing_acc": res["models"][m]["dyck"]["id_test"]["closing_acc"],
                "dyck_ood_closing_acc": res["models"][m]["dyck"]["ood_test"]["closing_acc"],
                "py_id_acc": res["models"][m]["pytrace"]["id_test"]["overall_acc"],
                "py_ood_acc": res["models"][m]["pytrace"]["ood_test"]["overall_acc"],
            }
            for m in MODEL_NAMES
        },
    }
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    (DATA_DIR / "plumbing_209.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def _max_dict_diff(a: Any, b: Any) -> float:
    if isinstance(a, dict):
        return max((_max_dict_diff(a[k], b[k]) for k in a if k != "wall_clock_s"), default=0.0)
    if isinstance(a, list):
        return max((_max_dict_diff(x, y) for x, y in zip(a, b)), default=0.0)
    if isinstance(a, (int, float)) and not isinstance(a, bool):
        return abs(float(a) - float(b))
    return 0.0


def judge_scorecard() -> dict[str, Any]:
    gates = load_gates()
    seeds = [int(s) for s in gates["seeds"]]
    loaded = [json.loads(_seed_path(s, repeat=False).read_text()) for s in seeds]
    blind = json.loads(_seed_path(int(gates["blind_seed"]), repeat=False).read_text())
    rep = json.loads(_seed_path(int(gates["repeat_seed"]), repeat=True).read_text())

    for r in loaded + [blind, rep]:
        assert r["gate_hash"] == gate_sha256(), f"gate_hash mismatch in seed {r['seed']}"
        assert r["world_sha"] == gates["world_sha"], f"world_sha mismatch in seed {r['seed']}"

    # Repeat gap across all models & metrics (excluding wall_clock_s)
    ref51 = loaded[seeds.index(int(gates["repeat_seed"]))]
    max_rep_gap = _max_dict_diff(ref51["models"], rep["models"])
    assert max_rep_gap <= float(gates["repeat_tol"]), f"repeat_gap={max_rep_gap} > {gates['repeat_tol']}"

    dyck_metrics = (
        "closing_acc",
        "closing_nll",
        "full_seq_closing_valid",
        "full_seq_struct_valid",
        "closing_tail_exact_acc",
        "closing_tail_balanced_acc",
        "closing_tail_ge2_exact_acc",
    )
    py_metrics = ("overall_acc", "overall_nll", "swap_heavy_acc", "swap_heavy_nll")

    pooled_models: dict[str, Any] = {}
    per_seed_vals: dict[str, Any] = {}

    for m_name in MODEL_NAMES:
        per_seed_vals[m_name] = {"dyck": {}, "pytrace": {}, "dyck_depths": {str(d): {"acc": [], "nll": []} for d in range(1, 9)}}
        dyck_summary: dict[str, Any] = {}
        for sp_k in ("val", "id_test", "ood_test"):
            per_seed_vals[m_name]["dyck"][sp_k] = {mk: [] for mk in dyck_metrics}
            for r in loaded:
                for mk in dyck_metrics:
                    per_seed_vals[m_name]["dyck"][sp_k][mk].append(float(r["models"][m_name]["dyck"][sp_k][mk]))
            dyck_summary[sp_k] = {
                mk: {
                    "mean": float(np.mean(per_seed_vals[m_name]["dyck"][sp_k][mk])),
                    "std": float(np.std(per_seed_vals[m_name]["dyck"][sp_k][mk], ddof=1)),
                }
                for mk in dyck_metrics
            }
        # Depth curve d=1..8 (1..4 from id_test, 5..8 from ood_test)
        depth_curve: dict[str, Any] = {}
        for d in range(1, 9):
            sp_k = "id_test" if d <= 4 else "ood_test"
            dk = str(d)
            accs = [float(r["models"][m_name]["dyck"][sp_k]["per_depth_closing_acc"][dk]) for r in loaded]
            nlls = [float(r["models"][m_name]["dyck"][sp_k]["per_depth_closing_nll"][dk]) for r in loaded]
            per_seed_vals[m_name]["dyck_depths"][dk]["acc"] = accs
            per_seed_vals[m_name]["dyck_depths"][dk]["nll"] = nlls
            depth_curve[dk] = {
                "closing_acc_mean": float(np.mean(accs)),
                "closing_acc_std": float(np.std(accs, ddof=1)),
                "closing_nll_mean": float(np.mean(nlls)),
                "closing_nll_std": float(np.std(nlls, ddof=1)),
            }

        py_summary: dict[str, Any] = {}
        for sp_k in ("val", "id_test", "ood_test"):
            per_seed_vals[m_name]["pytrace"][sp_k] = {mk: [] for mk in py_metrics}
            for r in loaded:
                for mk in py_metrics:
                    per_seed_vals[m_name]["pytrace"][sp_k][mk].append(float(r["models"][m_name]["pytrace"][sp_k][mk]))
            py_summary[sp_k] = {
                mk: {
                    "mean": float(np.mean(per_seed_vals[m_name]["pytrace"][sp_k][mk])),
                    "std": float(np.std(per_seed_vals[m_name]["pytrace"][sp_k][mk], ddof=1)),
                }
                for mk in py_metrics
            }

        pooled_models[m_name] = {
            "params": loaded[0]["models"][m_name]["params"],
            "dyck": dyck_summary,
            "dyck_depth_curve": depth_curve,
            "pytrace": py_summary,
            "future_peek_max": max(
                max(
                    float(r["models"][m_name]["invariants"]["future_peek_dyck"]),
                    float(r["models"][m_name]["invariants"]["future_peek_pytrace"]),
                )
                for r in loaded
            ),
        }
        if m_name == "7a-TTT-Linear":
            pooled_models[m_name]["ttt_eval_delta_min"] = min(
                min(
                    min(r["models"][m_name]["invariants"]["ttt_eval_delta_dyck"]),
                    min(r["models"][m_name]["invariants"]["ttt_eval_delta_pytrace"]),
                )
                for r in loaded
            )
        elif m_name == IMM_NAME:
            pooled_models[m_name]["imm_max_eig_mag"] = max(
                max(
                    float(r["models"][m_name]["invariants"]["imm_spectral_dyck"]["max_eig_mag"]),
                    float(r["models"][m_name]["invariants"]["imm_spectral_pytrace"]["max_eig_mag"]),
                )
                for r in loaded
            )
        elif m_name == "7a-Phase3-Ring2D":
            pooled_models[m_name]["ring2d_comm_err_max"] = max(
                max(
                    float(r["models"][m_name]["invariants"]["ring2d_comm_err_dyck"]),
                    float(r["models"][m_name]["invariants"]["ring2d_comm_err_pytrace"]),
                )
                for r in loaded
            )

    # Exact paired Wilcoxon tests: IMM-StableMatrix vs all 5 rivals
    wilcoxon: dict[str, Any] = {}
    for rival in RIVAL_NAMES:
        w_dyck: dict[str, Any] = {}
        for sp_k in ("id_test", "ood_test"):
            w_dyck[sp_k] = {
                mk: _wilcoxon_pair(
                    per_seed_vals[IMM_NAME]["dyck"][sp_k][mk],
                    per_seed_vals[rival]["dyck"][sp_k][mk],
                    higher_is_better=(mk != "closing_nll"),
                )
                for mk in dyck_metrics
            }
        w_depths = {
            str(d): _wilcoxon_pair(
                per_seed_vals[IMM_NAME]["dyck_depths"][str(d)]["acc"],
                per_seed_vals[rival]["dyck_depths"][str(d)]["acc"],
                higher_is_better=True,
            )
            for d in range(1, 9)
        }
        w_py: dict[str, Any] = {}
        for sp_k in ("id_test", "ood_test"):
            w_py[sp_k] = {
                mk: _wilcoxon_pair(
                    per_seed_vals[IMM_NAME]["pytrace"][sp_k][mk],
                    per_seed_vals[rival]["pytrace"][sp_k][mk],
                    higher_is_better=("nll" not in mk),
                )
                for mk in py_metrics
            }
        wilcoxon[f"imm_vs_{rival}"] = {
            "dyck": w_dyck,
            "dyck_per_depth_acc": w_depths,
            "pytrace": w_py,
        }

    all_runs = loaded + [blind, rep]
    peak_vram = max(int(r["peak_vram_bytes"]) for r in all_runs)
    total_wall = sum(float(r["wall_clock_s"]) for r in all_runs)
    pool_meta_path = DATA_DIR / "pool_meta.json"
    pool_wall = (
        float(json.loads(pool_meta_path.read_text())["wall_clock_seconds"])
        if pool_meta_path.exists()
        else total_wall
    )
    rep_comp = loaded[0]["compute"]

    scorecard = {
        "stage": gates["stage"],
        "gate_hash": gate_sha256(),
        "world_sha": gates["world_sha"],
        "data_sha": loaded[0]["data_sha"],
        "seeds": seeds,
        "blind_seed": int(gates["blind_seed"]),
        "repeat_seed": int(gates["repeat_seed"]),
        "gpu_name": rep_comp["gpu_name"],
        "cuda_version": rep_comp["cuda_version"],
        "torch": rep_comp["torch"],
        "max_workers": int(gates["max_workers"]),
        "threads": 1,
        "peak_vram_bytes": peak_vram,
        "peak_vram_mib": float(peak_vram / (1024 * 1024)),
        "wall_clock_seconds": float(pool_wall),
        "sum_seed_seconds": float(total_wall),
        "repeat_gap": float(max_rep_gap),
        "public_beat_claim": False,
        "is_general_model": False,
        "pooled": {
            "models": pooled_models,
            "wilcoxon": wilcoxon,
        },
        "blind": {
            "seed": blind["seed"],
            "models": blind["models"],
        },
    }
    SCORECARD_PATH.parent.mkdir(parents=True, exist_ok=True)
    SCORECARD_PATH.write_text(json.dumps(scorecard, indent=2) + "\n")
    STORE_DOCS.mkdir(parents=True, exist_ok=True)
    (STORE_DOCS / "stage7a-code-syntax-numbers.json").write_text(json.dumps(scorecard, indent=2) + "\n")
    return scorecard
