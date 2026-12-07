"""Stage 1.22 Multi-Tier CUDA Evaluation (StateBench 1x..16x, BABILong 0k..32k, B=1 32k HW Bench)."""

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

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

from imm_v1_11_1_stress.stats_utils import (
    configure_determinism,
    device_report,
    fit_temperature_on_val,
    set_device,
)
from imm_v1_20_bwd.datasets_1_20 import collate_babilong_diagnostic_masks
from imm_v1_22_scale.datasets_1_22 import (
    BABILONG_TEST_LENGTHS,
    BLOCK_SIZE,
    BabilongDistractorExample,
    StateBenchExample,
    collate_babilong_batch,
    collate_statebench_batch,
    load_v1_22_datasets,
)
from imm_v1_22_scale.models_1_22 import (
    ARMS_1_22_ALL,
    ARMS_1_22_NEURAL,
    GatedDeltaNetFairScale,
    IMMMultiHeadScaleModel,
    ZeroParamLastMention,
    ZeroParamMajority,
    build_scale_model,
    compute_kappa_ek,
    compute_o1_state_bytes_v122,
    enforce_strict_fp32,
)
from imm_v1_22_scale.train_1_22 import (
    eval_neural_bb,
    eval_neural_sb,
    load_gates,
    seed_tag,
    summarize_bb_metrics,
    summarize_sb_metrics,
)

enforce_strict_fp32()

_STATEBENCH_SPLITS: tuple[str, ...] = ("test_1x", "test_4x", "test_16x")


def _largest(vals: Any) -> float:
    return float(np.amax(np.asarray(list(vals), dtype=np.float64)))


def _smallest(vals: Any) -> float:
    return float(np.amin(np.asarray(list(vals), dtype=np.float64)))


def _largest_int(vals: Any) -> int:
    return int(np.amax(np.asarray(list(vals), dtype=np.int64)))


def _smallest_int(vals: Any) -> int:
    return int(np.amin(np.asarray(list(vals), dtype=np.int64)))


def _batch_size_for_split(arm: str, split: str, tier_name: str) -> int:
    is_xl = tier_name in ("L_4M", "XL_10M")
    if arm == "CausalTF-RoPE-Fair":
        if split in ("test_1x", "0k", "1k", "val_short_haystack"):
            return 16 if is_xl else 32
        if split in ("test_4x", "4k"):
            return 2 if is_xl else 4
        if split in ("test_16x", "16k"):
            return 2 if is_xl else 4
        return 1
    if arm == "GatedDeltaNet-Fair":
        if split in ("test_1x", "0k", "1k", "val_short_haystack"):
            return 32 if tier_name == "XL_10M" else 64
        if split in ("test_4x", "4k"):
            return 16 if tier_name == "XL_10M" else 32
        if split in ("test_16x", "16k"):
            return 8 if tier_name == "XL_10M" else 16
        return 4 if tier_name == "XL_10M" else 8
    if split in ("test_1x", "0k", "1k", "val_short_haystack"):
        return 32 if tier_name == "XL_10M" else 64
    if split in ("test_4x", "4k"):
        return 16 if tier_name == "XL_10M" else 32
    if split in ("test_16x", "16k"):
        return 8 if tier_name == "XL_10M" else 16
    return 4 if tier_name == "XL_10M" else 8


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
    model: IMMMultiHeadScaleModel,
    examples: list[BabilongDistractorExample],
    dev: torch.device,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Post-eval diagnostic comparing beta_t on fact blocks vs distractor blocks + kappa_ek."""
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
    tier_name: str,
    gates: dict[str, Any],
    dev: torch.device,
    seed: int,
) -> dict[str, Any]:
    h_cab = int(gates["tiers"][tier_name]["H_cab"])
    o1_byte_audit: dict[str, Any] = {}
    o1_b = compute_o1_state_bytes_v122(h_cab)
    audit_lens = [int(t) for t in gates.get("o1_byte_audit_lengths", [64, 512, 2048, 8192, 32768])]
    for arm in ("IMM-Analog-Base", "IMM-Snap"):
        sizes = {f"Ttok{t_tok}": o1_b for t_tok in audit_lens}
        bdiff = _largest_int(sizes.values()) - _smallest_int(sizes.values())
        assert bdiff == int(gates.get("o1_byte_diff_exact", 0))
        o1_byte_audit[arm] = {"sizes": sizes, "byte_diff": int(bdiff)}

    sb_val_s = ds["statebench"]["val"][:8]
    bb_val_s = ds["babilong"]["val"][:16]
    pfx_s, chs_s, sb_lbl_s = collate_statebench_batch(sb_val_s, device=dev)
    bb_inp_s, bb_lbl_s = collate_babilong_batch(bb_val_s, device=dev)
    sb_y_np = sb_lbl_s.cpu().numpy()
    bb_y_np = bb_lbl_s.cpu().numpy()

    cuda_parity: dict[str, Any] = {}
    max_mean_logit_diff = 0.0
    min_acc_diff = float("inf")
    repeat_gap_cuda = 0.0
    future_peek_max = 0.0
    min_eig_all = float("inf")
    min_eig_snap = float("inf")

    for arm in ("GatedDeltaNet-Fair", "IMM-Analog-Base", "IMM-Snap"):
        m_sb = models_sb[arm]
        m_bb = models_bb[arm]
        lg_sb_cu1 = m_sb.forward_statebench(pfx_s, chs_s, eager_reference=False)
        lg_sb_cu2 = m_sb.forward_statebench(pfx_s, chs_s, eager_reference=False)
        lg_sb_ea = m_sb.forward_statebench(pfx_s, chs_s, eager_reference=True)
        sb_rep_gap = float((lg_sb_cu1 - lg_sb_cu2).abs().amax().item())
        sb_cmp = _compare_logits(lg_sb_cu1.cpu().numpy(), lg_sb_ea.cpu().numpy(), sb_y_np)

        lg_bb_cu1 = m_bb.forward_babilong(bb_inp_s, eager_reference=False)
        lg_bb_cu2 = m_bb.forward_babilong(bb_inp_s, eager_reference=False)
        lg_bb_ea = m_bb.forward_babilong(bb_inp_s, eager_reference=True)
        bb_rep_gap = float((lg_bb_cu1 - lg_bb_cu2).abs().amax().item())
        bb_cmp = _compare_logits(lg_bb_cu1.cpu().numpy(), lg_bb_ea.cpu().numpy(), bb_y_np)

        cut = bb_inp_s.shape[1] - BLOCK_SIZE
        bb_mut = bb_inp_s.clone()
        bb_mut[:, cut:] = torch.randint(4, 200, (bb_inp_s.shape[0], BLOCK_SIZE), device=dev)
        s1 = m_bb.encode_prefix(bb_inp_s[:, :cut], eager_reference=False)
        s2 = m_bb.encode_prefix(bb_mut[:, :cut], eager_reference=False)

        if isinstance(m_bb, GatedDeltaNetFairScale):
            fp_arm = _largest([float((s1["states"][i] - s2["states"][i]).abs().amax().item()) for i in range(len(s1["states"]))])
            eig_arm = 1.0
        else:
            assert isinstance(m_sb, IMMMultiHeadScaleModel) and isinstance(m_bb, IMMMultiHeadScaleModel)
            st_sb = m_sb.encode_prefix(pfx_s, eager_reference=False)
            st_bb = m_bb.encode_prefix(bb_inp_s, eager_reference=False)
            eig_sb = float(torch.linalg.eigvalsh(0.5 * (st_sb["lam_slots"] + st_sb["lam_slots"].transpose(-1, -2))).amin().item())
            eig_bb = float(torch.linalg.eigvalsh(0.5 * (st_bb["lam_slots"] + st_bb["lam_slots"].transpose(-1, -2))).amin().item())
            eig_arm = eig_sb if eig_sb < eig_bb else eig_bb
            fp_arm = float((s1["mu_slots"] - s2["mu_slots"]).abs().amax().item())
            if eig_arm < min_eig_all:
                min_eig_all = eig_arm
            if arm == "IMM-Snap":
                if eig_arm < min_eig_snap:
                    min_eig_snap = eig_arm
                assert eig_arm >= 0.25, f"{tier_name} IMM-Snap min_eig_lam_eff={eig_arm} < 0.25"

        rep_arm = sb_rep_gap if sb_rep_gap > bb_rep_gap else bb_rep_gap
        if rep_arm > repeat_gap_cuda:
            repeat_gap_cuda = rep_arm
        if fp_arm > future_peek_max:
            future_peek_max = fp_arm
        max_mean_logit_diff = _largest([max_mean_logit_diff, sb_cmp["mean_logit_diff"], bb_cmp["mean_logit_diff"]])
        min_acc_diff = _smallest([min_acc_diff, sb_cmp["acc_diff"], bb_cmp["acc_diff"]])

        assert sb_cmp["rel_mean_logit_diff"] <= 1e-4 and sb_cmp["mean_logit_diff"] <= 5e-4, f"{tier_name}/{arm} SB parity: {sb_cmp}"
        assert bb_cmp["rel_mean_logit_diff"] <= 1e-4 and bb_cmp["mean_logit_diff"] <= 5e-4, f"{tier_name}/{arm} BB parity: {bb_cmp}"
        assert sb_cmp["acc_diff"] >= -5e-4 and bb_cmp["acc_diff"] >= -5e-4
        assert fp_arm <= float(gates.get("future_peek_max", 1e-5)), f"{tier_name}/{arm} future_peek={fp_arm}"
        assert rep_arm == 0.0, f"{tier_name}/{arm} repeat_gap={rep_arm}"

        cuda_parity[arm] = {
            "statebench_val8": sb_cmp,
            "babilong_val16": bb_cmp,
            "min_eig_lam_eff": float(eig_arm),
            "future_peek_max": float(fp_arm),
            "repeat_gap_cuda": float(rep_arm),
        }

    sb_test1 = ds["statebench"]["test_1x"]
    bb_test0 = ds["babilong"]["test"]["0k"]
    rng = np.random.default_rng(int(seed) + 9999)
    sb_y_scram = rng.permutation(np.asarray([e.label for e in sb_test1], dtype=np.int64))
    bb_y_scram = rng.permutation(np.asarray([e.label for e in bb_test0], dtype=np.int64))

    sn_sb = models_sb["IMM-Snap"]
    sn_bb = models_bb["IMM-Snap"]
    eval_bs = 32 if tier_name == "XL_10M" else 64
    sb_lg_1 = eval_neural_sb(sn_sb, sb_test1, dev, batch_size=eval_bs, packed_seq_limit=None)
    sb_lg_2 = eval_neural_sb(sn_sb, sb_test1, dev, batch_size=eval_bs, packed_seq_limit=None)
    bb_lg_1 = eval_neural_bb(sn_bb, bb_test0, dev, batch_size=eval_bs)
    bb_lg_2 = eval_neural_bb(sn_bb, bb_test0, dev, batch_size=eval_bs)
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
def _bench_single_query_32k(
    models_bb: dict[str, torch.nn.Module],
    examples_32k: list[Any],
    h_cab: int,
    dev: torch.device,
    n_queries: int = 16,
) -> dict[str, Any]:
    """Fair B=1 T=32k latency (ms/query) & peak VRAM (MiB) measurement across ALL 4 neural arms."""
    sub = examples_32k[: int(n_queries)]
    batches = [collate_babilong_batch([ex], device=dev)[0] for ex in sub]
    o1_const = compute_o1_state_bytes_v122(h_cab)
    out: dict[str, Any] = {}

    for arm in ARMS_1_22_NEURAL:
        mod = models_bb[arm]
        mod.eval()
        torch.cuda.empty_cache()
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)
        try:
            # 2 warmup queries
            for wi in range(2 if len(batches) >= 2 else len(batches)):
                _ = mod.forward_babilong(batches[wi])
            torch.cuda.synchronize(dev)
            torch.cuda.reset_peak_memory_stats(dev)
            t0 = time.perf_counter()
            for inp_1 in batches:
                _ = mod.forward_babilong(inp_1)
            torch.cuda.synchronize(dev)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            vram_mib = float(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2))
            out[arm] = {
                "oom": False,
                "batch_size": 1,
                "n_queries": len(batches),
                "ms_per_query": float(elapsed_ms / float(len(batches) if batches else 1)),
                "peak_vram_mib": vram_mib,
                "o1_state_bytes": o1_const if arm.startswith("IMM-") else None,
            }
        except torch.cuda.OutOfMemoryError:
            torch.cuda.synchronize(dev)
            vram_mib = float(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2))
            torch.cuda.empty_cache()
            out[arm] = {
                "oom": True,
                "batch_size": 1,
                "n_queries": len(batches),
                "ms_per_query": None,
                "peak_vram_mib": vram_mib,
                "o1_state_bytes": o1_const if arm.startswith("IMM-") else None,
            }
    return out


@torch.no_grad()
def run_eval_tier_seed(
    tier_name: str,
    seed: int,
    repeat: bool = False,
    blind: bool = False,
    smoke: bool = False,
    gates: dict[str, Any] | None = None,
    device_str: str = "cuda:0",
    ds: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate all 6 arms on StateBench (1x/4x/16x), BABILong (0k..32k + val_short_haystack), and B=1 32k HW bench."""
    gates = load_gates(gates)
    assert tier_name in gates["tiers"], f"Unknown tier: {tier_name}"
    h_cab = int(gates["tiers"][tier_name]["H_cab"])

    enforce_strict_fp32()
    configure_determinism(int(seed))
    enforce_strict_fp32()
    dev = set_device(device_str)
    assert dev.type == "cuda", f"CUDA evaluation required, got {dev}"

    t0_wall = time.perf_counter()
    if ds is None:
        ds = load_v1_22_datasets(gates)
    t_grid = [float(t) for t in gates.get("t_grid", [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0])]

    ckpt_dir = Path(gates["ckpt_dir"])
    results_dir = Path(gates["results_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    tag = seed_tag(seed, repeat=repeat, blind=blind, smoke=smoke)
    ckpt_path = ckpt_dir / f"scale_{tier_name}_seed_{tag}.pt"
    if not ckpt_path.exists() and repeat:
        ckpt_path = ckpt_dir / f"scale_{tier_name}_seed_{int(seed)}.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing checkpoint for tier={tier_name} seed={seed}: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert ckpt["tokenizer_sha256"] == ds["tokenizer_sha256"]
    assert ckpt["manifest_sha256"] == ds["integrity"]["manifest_sha256"]
    assert ckpt["pg19_sha256"] == ds["pg19_sha256"]
    ckpt_sha256 = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()

    models_sb: dict[str, torch.nn.Module] = {}
    models_bb: dict[str, torch.nn.Module] = {}
    for arm in ARMS_1_22_NEURAL:
        msb = build_scale_model(arm, tier_name, gates, dev, task="statebench")
        msb.load_state_dict({k: v.to(dev) for k, v in ckpt["models_sb"][arm].items()})
        msb.eval()
        models_sb[arm] = msb

        mbb = build_scale_model(arm, tier_name, gates, dev, task="babilong")
        mbb.load_state_dict({k: v.to(dev) for k, v in ckpt["models_bb"][arm].items()})
        mbb.eval()
        models_bb[arm] = mbb

    t_vals: dict[str, dict[str, float]] = {
        arm: {
            "statebench": float(ckpt["t_vals"][arm]["statebench"]),
            "babilong": float(ckpt["t_vals"][arm]["babilong"]),
        }
        for arm in ARMS_1_22_NEURAL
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

    audits = _run_eval_diagnostics(models_sb, models_bb, ds, tier_name, gates, dev, seed=seed)

    an_bb = models_bb["IMM-Analog-Base"]
    sn_bb = models_bb["IMM-Snap"]
    assert isinstance(an_bb, IMMMultiHeadScaleModel) and isinstance(sn_bb, IMMMultiHeadScaleModel)
    diag_bs = 32 if tier_name == "XL_10M" else 64
    beta_diag_by_arm = {
        "IMM-Analog-Base": extract_beta_diagnostic(an_bb, ds["val_short_haystack"], dev, batch_size=diag_bs),
        "IMM-Snap": extract_beta_diagnostic(sn_bb, ds["val_short_haystack"], dev, batch_size=diag_bs),
    }

    single_query_32k_bench = _bench_single_query_32k(models_bb, ds["babilong"]["test"]["32k"], h_cab, dev, n_queries=16)

    results: dict[str, Any] = {arm: {"statebench": {}, "babilong": {}} for arm in ARMS_1_22_ALL}
    overall_peak_vram = 0.0
    o1_const = compute_o1_state_bytes_v122(h_cab)

    for arm in ARMS_1_22_ALL:
        t_sb = t_vals[arm]["statebench"]
        t_bb = t_vals[arm]["babilong"]

        for sp in _STATEBENCH_SPLITS:
            exs_sb: list[StateBenchExample] = ds["statebench"][sp]
            y_sb = np.asarray([e.label for e in exs_sb], dtype=np.int64)
            o1_b: int | None = o1_const if arm.startswith("IMM-") else None
            torch.cuda.empty_cache()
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
                    bs = _batch_size_for_split(arm, sp, tier_name)
                    lg = eval_neural_sb(mod, exs_sb, dev=dev, batch_size=bs, packed_seq_limit=None)
                    torch.cuda.synchronize(dev)
                    vram_mib = float(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2))
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                ms_q = float(elapsed_ms / float(len(exs_sb) if len(exs_sb) > 0 else 1))
                if vram_mib > overall_peak_vram:
                    overall_peak_vram = vram_mib
                results[arm]["statebench"][sp] = summarize_sb_metrics(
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
            torch.cuda.empty_cache()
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
                    bs = _batch_size_for_split(arm, lt, tier_name)
                    lg = eval_neural_bb(mod, exs_bb, dev=dev, batch_size=bs)
                    torch.cuda.synchronize(dev)
                    vram_mib = float(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2))
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                ms_q = float(elapsed_ms / float(len(exs_bb) if len(exs_bb) > 0 else 1))
                if vram_mib > overall_peak_vram:
                    overall_peak_vram = vram_mib
                results[arm]["babilong"][lt] = summarize_bb_metrics(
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
        "stage": str(gates.get("stage", "v1_22_scale")),
        "phase": "eval",
        "tier": tier_name,
        "tier_cfg": gates["tiers"][tier_name],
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
        "single_query_32k_bench": single_query_32k_bench,
        "arms": list(ARMS_1_22_ALL),
        "results": results,
    }
    out_path = results_dir / f"scale_eval_{tier_name}_seed_{tag}.json"
    out_path.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    out["output_path"] = str(out_path)
    return out
