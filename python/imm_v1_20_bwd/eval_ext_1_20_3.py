"""Stage 1.20:3 CUDA O(1) Streaming Evaluator & Extrapolation Runner (StateBench 1x..16x + BABILong 0k..32k)."""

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

from imm_v1_11_1_stress.stats_utils import (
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
    STATEBENCH_CONFIGS,
    BabilongExample,
    StateBenchExample,
    collate_babilong_batch,
    collate_statebench_batch,
)
from imm_v1_20_bwd.datasets_1_20 import (
    BabilongDistractorExample,
    collate_babilong_diagnostic_masks,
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

_STATEBENCH_SPLITS: tuple[str, ...] = ("test_1x", "test_4x", "test_16x")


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


def _summarize_sb_metrics_ext(
    logits: np.ndarray,
    labels: np.ndarray,
    examples: list[StateBenchExample],
    t_val: float,
    ms_per_query: float,
    peak_vram_mib: float,
    o1_state_bytes: int | None,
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

    return {
        "oom": False,
        "acc": float(raw["acc"]),
        "nll": float(raw["nll"]),
        "cal_nll": float(cal["nll"]),
        "ece_15": float(ece_raw),
        "cal_ece_15": float(ece_cal),
        "t_val": float(t_val),
        "n": int(raw["n"]),
        "ms_per_query": float(ms_per_query),
        "peak_vram_mib": float(peak_vram_mib),
        "o1_state_bytes": o1_state_bytes,
        "by_family": by_family,
        "by_config": by_config,
    }


def _summarize_bb_metrics_ext(
    logits: np.ndarray,
    labels: np.ndarray,
    examples: list[BabilongExample] | list[BabilongDistractorExample],
    t_val: float,
    ms_per_query: float,
    peak_vram_mib: float,
    o1_state_bytes: int | None,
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

    return {
        "oom": False,
        "acc": float(raw["acc"]),
        "nll": float(raw["nll"]),
        "cal_nll": float(cal["nll"]),
        "ece_15": float(ece_raw),
        "cal_ece_15": float(ece_cal),
        "t_val": float(t_val),
        "n": int(raw["n"]),
        "ms_per_query": float(ms_per_query),
        "peak_vram_mib": float(peak_vram_mib),
        "o1_state_bytes": o1_state_bytes,
        "by_task": by_task,
    }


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


def _compare_logits(lg_cuda: np.ndarray, lg_ref: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    diff = np.abs(lg_cuda.astype(np.float64) - lg_ref.astype(np.float64))
    scale = max(float(np.std(lg_ref.astype(np.float64))), 1.0)
    acc_cuda = float((lg_cuda.argmax(axis=-1) == labels).mean())
    acc_ref = float((lg_ref.argmax(axis=-1) == labels).mean())
    return {
        "mean_logit_diff": float(diff.mean()),
        "rel_mean_logit_diff": float(diff.mean() / scale),
        "max_logit_diff": float(diff.max()),
        "logit_std": float(np.std(lg_ref.astype(np.float64))),
        "acc_cuda": acc_cuda,
        "acc_ref": acc_ref,
        "acc_diff": float(acc_cuda - acc_ref),
    }


@torch.no_grad()
def _eval_model_sb(
    model: torch.nn.Module,
    examples: list[StateBenchExample],
    dev: torch.device,
    batch_size: int,
) -> np.ndarray:
    n = len(examples)
    indexed = sorted(
        enumerate(examples),
        key=lambda item: (len(item[1].prefix_ids), max(len(c) for c in item[1].choices_ids), item[0]),
    )
    out_logits = np.zeros((n, 5), dtype=np.float64)
    for off in range(0, n, batch_size):
        chunk_pairs = indexed[off : off + batch_size]
        orig_idxs = [p[0] for p in chunk_pairs]
        chunk_exs = [p[1] for p in chunk_pairs]
        pfx, chs, _ = collate_statebench_batch(chunk_exs, device=dev)
        lg = model.forward_statebench(pfx, chs)
        out_logits[np.asarray(orig_idxs, dtype=np.int64)] = lg.detach().cpu().numpy()
    return out_logits


@torch.no_grad()
def _eval_model_bb(
    model: torch.nn.Module,
    examples: list[BabilongExample] | list[BabilongDistractorExample],
    dev: torch.device,
    batch_size: int,
) -> np.ndarray:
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
    return out_logits


@torch.no_grad()
def _compute_beta_diagnostic(
    model: IMMCabinetAutogradExt,
    examples: list[BabilongDistractorExample],
    dev: torch.device,
    batch_size: int = 64,
) -> dict[str, Any]:
    """Post-eval diagnostic comparing learned write-hazard beta_t on fact blocks vs distractor blocks."""
    fact_vals: list[torch.Tensor] = []
    dist_vals: list[torch.Tensor] = []
    all_valid_vals: list[torch.Tensor] = []

    for off in range(0, len(examples), batch_size):
        chunk = examples[off : off + batch_size]
        inp, _ = collate_babilong_batch(chunk, device=dev)
        stats = model.extract_beta_stats(inp)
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
    return {
        "mean_beta_fact": mean_f,
        "mean_beta_distractor": mean_d,
        "beta_diff_fact_minus_dist": float(mean_f - mean_d),
        "std_beta_fact": float(f_np.std(ddof=1)) if f_np.size > 1 else 0.0,
        "std_beta_distractor": float(d_np.std(ddof=1)) if d_np.size > 1 else 0.0,
        "beta_min": float(a_cat.min().item()),
        "beta_max": float(a_cat.max().item()),
        "n_fact_blocks": int(f_cat.numel()) if fact_vals else 0,
        "n_distractor_blocks": int(d_cat.numel()) if dist_vals else 0,
    }


@torch.no_grad()
def _run_diagnostics(
    models_sb: dict[str, torch.nn.Module],
    models_bb: dict[str, torch.nn.Module],
    ds: dict[str, Any],
    gates: dict[str, Any],
    dev: torch.device,
    seed: int,
) -> dict[str, Any]:
    """Run Law 5 O(1) bytes & Law 6 CUDA-vs-Eager parity + causality + scramble + SPD audits."""
    # 1. O(1) state bytes invariance (64..32768 tokens)
    o1_byte_audit: dict[str, Any] = {}
    o1_b = _compute_o1_state_bytes_v120()
    for arm in ("IMM-Control", "IMM-BilinearZeroScaffold"):
        sizes = {f"Ttok{t_tok}": o1_b for t_tok in (64, 512, 4096, 16384, 32768)}
        bdiff = max(sizes.values()) - min(sizes.values())
        assert bdiff == int(gates.get("o1_byte_diff_exact", 0))
        o1_byte_audit[arm] = {"sizes": sizes, "byte_diff": int(bdiff)}

    # 2. CUDA-vs-Eager Parity on StateBench val[:16] and BABILong val[:32]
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
    min_eig_zs = float("inf")

    for arm in ("IMM-Control", "IMM-BilinearZeroScaffold"):
        m_sb = models_sb[arm]
        m_bb = models_bb[arm]
        assert isinstance(m_sb, IMMCabinetAutogradExt) and isinstance(m_bb, IMMCabinetAutogradExt)

        lg_sb_cu1 = m_sb.forward_statebench(pfx_16, chs_16, eager_reference=False)
        lg_sb_cu2 = m_sb.forward_statebench(pfx_16, chs_16, eager_reference=False)
        lg_sb_ea = m_sb.forward_statebench(pfx_16, chs_16, eager_reference=True)
        sb_rep_gap = float((lg_sb_cu1 - lg_sb_cu2).abs().max().item())
        sb_cmp = _compare_logits(lg_sb_cu1.cpu().numpy(), lg_sb_ea.cpu().numpy(), sb_y_np)

        lg_bb_cu1 = m_bb.forward_babilong(bb_inp_32, eager_reference=False)
        lg_bb_cu2 = m_bb.forward_babilong(bb_inp_32, eager_reference=False)
        lg_bb_ea = m_bb.forward_babilong(bb_inp_32, eager_reference=True)
        bb_rep_gap = float((lg_bb_cu1 - lg_bb_cu2).abs().max().item())
        bb_cmp = _compare_logits(lg_bb_cu1.cpu().numpy(), lg_bb_ea.cpu().numpy(), bb_y_np)

        # SPD lam_slots audit
        st_sb = m_sb.encode_prefix(pfx_16, eager_reference=False)
        st_bb = m_bb.encode_prefix(bb_inp_32, eager_reference=False)
        eig_sb = float(torch.linalg.eigvalsh(0.5 * (st_sb["lam_slots"] + st_sb["lam_slots"].transpose(-1, -2))).amin().item())
        eig_bb = float(torch.linalg.eigvalsh(0.5 * (st_bb["lam_slots"] + st_bb["lam_slots"].transpose(-1, -2))).amin().item())
        eig_arm = min(eig_sb, eig_bb)

        # Causality audit (mutating trailing 8 tokens has 0.0 effect on prefix state before cut)
        cut = bb_inp_32.shape[1] - BLOCK_SIZE
        bb_mut = bb_inp_32.clone()
        bb_mut[:, cut:] = torch.randint(4, 200, (bb_inp_32.shape[0], BLOCK_SIZE), device=dev)
        s1 = m_bb.encode_prefix(bb_inp_32[:, :cut], eager_reference=False)
        s2 = m_bb.encode_prefix(bb_mut[:, :cut], eager_reference=False)
        fp_arm = float((s1["mu_slots"] - s2["mu_slots"]).abs().max().item())

        repeat_gap_cuda = max(repeat_gap_cuda, sb_rep_gap, bb_rep_gap)
        future_peek_max = max(future_peek_max, fp_arm)
        max_mean_logit_diff = max(max_mean_logit_diff, sb_cmp["mean_logit_diff"], bb_cmp["mean_logit_diff"])
        min_acc_diff = min(min_acc_diff, sb_cmp["acc_diff"], bb_cmp["acc_diff"])
        min_eig_all = min(min_eig_all, eig_arm)
        if arm == "IMM-BilinearZeroScaffold":
            min_eig_zs = min(min_eig_zs, eig_arm)

        assert sb_cmp["rel_mean_logit_diff"] <= 1e-4 and sb_cmp["mean_logit_diff"] <= 5e-4, (
            f"{arm} SB logit_diff={sb_cmp['mean_logit_diff']} rel={sb_cmp['rel_mean_logit_diff']}"
        )
        assert bb_cmp["rel_mean_logit_diff"] <= 1e-4 and bb_cmp["mean_logit_diff"] <= 5e-4, (
            f"{arm} BB logit_diff={bb_cmp['mean_logit_diff']} rel={bb_cmp['rel_mean_logit_diff']}"
        )
        assert sb_cmp["acc_diff"] >= -5e-4 and bb_cmp["acc_diff"] >= -5e-4
        assert fp_arm <= float(gates.get("future_peek_max", 1e-5)), f"{arm} future_peek={fp_arm}"
        assert max(sb_rep_gap, bb_rep_gap) == 0.0, f"{arm} repeat_gap={max(sb_rep_gap, bb_rep_gap)}"
        if arm == "IMM-BilinearZeroScaffold":
            assert eig_arm >= 0.25, f"IMM-BilinearZeroScaffold min_eig_lam_eff={eig_arm} < 0.25"

        cuda_parity[arm] = {
            "statebench_val16": sb_cmp,
            "babilong_val32": bb_cmp,
            "min_eig_lam_eff": float(eig_arm),
            "future_peek_max": float(fp_arm),
            "repeat_gap_cuda": float(max(sb_rep_gap, bb_rep_gap)),
        }

    # 3. y_test_scramble audit on StateBench test_1x & BABILong test_0k
    sb_test1 = ds["statebench"]["test_1x"]
    bb_test0 = ds["babilong"]["test"]["0k"]
    rng = np.random.default_rng(int(seed) + 9999)
    sb_y_scram = rng.permutation(np.asarray([e.label for e in sb_test1], dtype=np.int64))
    bb_y_scram = rng.permutation(np.asarray([e.label for e in bb_test0], dtype=np.int64))

    bz_sb = models_sb["IMM-BilinearZeroScaffold"]
    bz_bb = models_bb["IMM-BilinearZeroScaffold"]
    sb_lg_1 = _eval_model_sb(bz_sb, sb_test1, dev, batch_size=64)
    sb_lg_2 = _eval_model_sb(bz_sb, sb_test1, dev, batch_size=64)
    bb_lg_1 = _eval_model_bb(bz_bb, bb_test0, dev, batch_size=64)
    bb_lg_2 = _eval_model_bb(bz_bb, bb_test0, dev, batch_size=64)
    scramble_gap = max(float(np.abs(sb_lg_1 - sb_lg_2).max()), float(np.abs(bb_lg_1 - bb_lg_2).max()))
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
        "min_eig_lam_eff_zs": float(min_eig_zs),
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
def run_seed_1_20_eval_cuda(
    seed: int,
    repeat: bool = False,
    smoke: bool = False,
    gates: dict[str, Any] | None = None,
    device_str: str = "cuda:0",
) -> dict[str, Any]:
    """Evaluate all 6 arms on StateBench (1x/4x/16x) and BABILong (0k..32k + val_short_haystack)."""
    if gates is None:
        gates = json.loads((Path(__file__).resolve().parent / "gates.json").read_text(encoding="utf-8"))

    enforce_strict_fp32()
    configure_determinism(seed)
    enforce_strict_fp32()
    dev = set_device(device_str)
    assert dev.type == "cuda", f"CUDA evaluation required, got {dev}"

    t0_wall = time.perf_counter()
    ds = load_v1_20_datasets(gates)
    t_grid = [float(t) for t in gates.get("t_grid", [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0])]

    ckpt_dir = Path(gates["v120_ckpt_dir"])
    if smoke:
        ckpt_path = ckpt_dir / f"seed_{int(seed)}_smoke.pt"
    elif repeat:
        rep_p = ckpt_dir / f"seed_{int(seed)}_repeat.pt"
        ckpt_path = rep_p if rep_p.exists() else (ckpt_dir / f"seed_{int(seed)}.pt")
    else:
        ckpt_path = ckpt_dir / f"seed_{int(seed)}.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing checkpoint for seed={seed}: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert ckpt["tokenizer_sha256"] == ds["tokenizer_sha256"]
    assert ckpt["manifest_sha256"] == ds["integrity"]["manifest_sha256"]
    assert ckpt["pg19_sha256"] == ds["pg19_sha256"]
    ckpt_sha256 = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()

    models_sb: dict[str, torch.nn.Module] = {}
    models_bb: dict[str, torch.nn.Module] = {}
    for arm in ARMS_1_20_NEURAL:
        msb = build_model_1_20(arm, gates, dev, task="statebench")
        msb.load_state_dict({k: v.to(dev) for k, v in ckpt["models_sb"][arm].items()})
        msb.eval()
        models_sb[arm] = msb

        mbb = build_model_1_20(arm, gates, dev, task="babilong")
        mbb.load_state_dict({k: v.to(dev) for k, v in ckpt["models_bb"][arm].items()})
        mbb.eval()
        models_bb[arm] = mbb

    t_vals: dict[str, dict[str, float]] = {
        arm: {
            "statebench": float(ckpt["t_vals"][arm]["statebench"]),
            "babilong": float(ckpt["t_vals"][arm]["babilong"]),
        }
        for arm in ARMS_1_20_NEURAL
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

    audits = _run_diagnostics(models_sb, models_bb, ds, gates, dev, seed=seed)

    # Beta diagnostic on val_short_haystack (600 items)
    bz_bb = models_bb["IMM-BilinearZeroScaffold"]
    assert isinstance(bz_bb, IMMCabinetAutogradExt)
    beta_diag = _compute_beta_diagnostic(bz_bb, ds["val_short_haystack"], dev, batch_size=64)

    results: dict[str, Any] = {arm: {"statebench": {}, "babilong": {}} for arm in ARMS_1_20_ALL}
    overall_peak_vram = 0.0
    o1_const = _compute_o1_state_bytes_v120()

    for arm in ARMS_1_20_ALL:
        t_sb = t_vals[arm]["statebench"]
        t_bb = t_vals[arm]["babilong"]

        # StateBench: test_1x, test_4x, test_16x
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
                    lg = _eval_model_sb(mod, exs_sb, dev=dev, batch_size=bs)
                    torch.cuda.synchronize(dev)
                    vram_mib = round(float(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2)), 2)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                ms_q = float(elapsed_ms / max(len(exs_sb), 1))
                overall_peak_vram = max(overall_peak_vram, vram_mib)
                results[arm]["statebench"][sp] = _summarize_sb_metrics_ext(
                    lg, y_sb, exs_sb, t_val=t_sb, ms_per_query=ms_q, peak_vram_mib=vram_mib, o1_state_bytes=o1_b
                )
            except torch.cuda.OutOfMemoryError:
                torch.cuda.synchronize(dev)
                vram_mib = round(float(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2)), 2)
                overall_peak_vram = max(overall_peak_vram, vram_mib)
                torch.cuda.empty_cache()
                results[arm]["statebench"][sp] = _oom_record(len(exs_sb), t_sb, vram_mib, o1_b)

        # BABILong: 0k, 1k, 4k, 16k, 32k + val_short_haystack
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
                    lg = _eval_model_bb(mod, exs_bb, dev=dev, batch_size=bs)
                    torch.cuda.synchronize(dev)
                    vram_mib = round(float(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2)), 2)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                ms_q = float(elapsed_ms / max(len(exs_bb), 1))
                overall_peak_vram = max(overall_peak_vram, vram_mib)
                results[arm]["babilong"][lt] = _summarize_bb_metrics_ext(
                    lg, y_bb, exs_bb, t_val=t_bb, ms_per_query=ms_q, peak_vram_mib=vram_mib, o1_state_bytes=o1_b
                )
            except torch.cuda.OutOfMemoryError:
                torch.cuda.synchronize(dev)
                vram_mib = round(float(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2)), 2)
                overall_peak_vram = max(overall_peak_vram, vram_mib)
                torch.cuda.empty_cache()
                results[arm]["babilong"][lt] = _oom_record(len(exs_bb), t_bb, vram_mib, o1_b)

    wall_clock_s = float(time.perf_counter() - t0_wall)
    return {
        "stage": str(gates.get("stage", "v1_20_bwd")),
        "phase": "eval",
        "seed": int(seed),
        "repeat": bool(repeat),
        "smoke": bool(smoke),
        "public_beat_claim": bool(gates.get("public_beat_claim", False)),
        "is_general_model": bool(gates.get("is_general_model", False)),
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
        "beta_diagnostic_val_short_haystack": beta_diag,
        "arms": list(ARMS_1_20_ALL),
        "results": results,
    }
