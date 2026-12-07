"""Read-only aggregation, Power-Law Cal-NLL fit, 32k Scaling Slope, ddof=1 stats, & S1..S7 Gates for Stage 1.22."""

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
import math
from pathlib import Path
from typing import Any

import numpy as np

from imm_v1_11_1_stress.stats_utils import exact_wilcoxon_two_sided
from imm_v1_22_scale.datasets_1_22 import BABILONG_TASKS, BABILONG_TEST_LENGTHS, STATEBENCH_CONFIGS
from imm_v1_22_scale.models_1_22 import ARMS_1_22_ALL, ARMS_1_22_NEURAL

GATES_PATH = Path(__file__).resolve().parent / "gates.json"
REPO_ROOT = Path(__file__).resolve().parents[2]

_STATEBENCH_SPLITS: tuple[str, ...] = ("test_1x", "test_4x", "test_16x")
_WILCOXON_RIVALS: tuple[str, ...] = (
    "IMM-Analog-Base",
    "GatedDeltaNet-Fair",
    "CausalTF-RoPE-Fair",
    "0p-LastMention",
)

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


def load_gates() -> dict[str, Any]:
    return json.loads(GATES_PATH.read_text(encoding="utf-8"))


def gate_sha256() -> str:
    return hashlib.sha256(GATES_PATH.read_bytes()).hexdigest()


def _largest(vals: Any) -> float:
    return float(np.amax(np.asarray(list(vals), dtype=np.float64)))


def _smallest(vals: Any) -> float:
    return float(np.amin(np.asarray(list(vals), dtype=np.float64)))


def _largest_int(vals: Any) -> int:
    return int(np.amax(np.asarray(list(vals), dtype=np.int64)))


def _mean_std_ddof1(vals: list[float]) -> dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return {"mean": None, "std": None, "n": 0}
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "n": int(arr.size),
    }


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


def _agg_split_records(records: list[dict[str, Any]], sub_key: str | None = None) -> dict[str, Any]:
    oom_cnt = sum(1 for r in records if bool(r.get("oom", False)))
    valid = [r for r in records if not bool(r.get("oom", False))]
    out: dict[str, Any] = {"oom_count": int(oom_cnt), "n_seeds": len(valid)}
    for metric in ("acc", "nll", "cal_nll", "ece_15", "cal_ece_15", "ms_per_query", "peak_vram_mib"):
        vals = [float(r[metric]) for r in valid if r.get(metric) is not None]
        out[metric] = _mean_std_ddof1(vals)
    o1_vals = [float(r["o1_state_bytes"]) for r in valid if r.get("o1_state_bytes") is not None]
    out["o1_state_bytes"] = int(o1_vals[0]) if o1_vals else None

    if sub_key == "statebench":
        by_fam: dict[str, Any] = {}
        for fam in ("structured", "prose"):
            by_fam[fam] = _mean_std_ddof1([float(r["by_family"][fam]["acc"]) for r in valid if "by_family" in r])
        by_cfg: dict[str, Any] = {}
        for cfg in STATEBENCH_CONFIGS:
            by_cfg[cfg] = _mean_std_ddof1([float(r["by_config"][cfg]["acc"]) for r in valid if "by_config" in r])
        out["by_family"] = by_fam
        out["by_config"] = by_cfg
    elif sub_key == "babilong":
        by_task: dict[str, Any] = {}
        for task in BABILONG_TASKS:
            by_task[task] = _mean_std_ddof1([float(r["by_task"][task]["acc"]) for r in valid if "by_task" in r])
        out["by_task"] = by_task
    return out


def _fit_power_law(params: list[float], cal_nlls: list[float]) -> dict[str, Any]:
    """Fit log(Cal-NLL) = intercept - alpha * log(non_emb) and return alpha, R^2, slope."""
    if len(params) < 2 or len(params) != len(cal_nlls) or any(v <= 0.0 for v in cal_nlls) or any(n <= 0.0 for n in params):
        return {"alpha": None, "r2": None, "slope": None, "intercept": None, "valid": False}
    x = np.log(np.asarray(params, dtype=np.float64))
    y = np.log(np.asarray(cal_nlls, dtype=np.float64))
    x_mean = float(x.mean())
    y_mean = float(y.mean())
    sxx = float(np.sum((x - x_mean) ** 2))
    if sxx <= 1e-18:
        return {"alpha": None, "r2": None, "slope": None, "intercept": None, "valid": False}
    slope = float(np.sum((x - x_mean) * (y - y_mean)) / sxx)
    intercept = float(y_mean - slope * x_mean)
    y_hat = intercept + slope * x
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - y_mean) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-18 else 0.0
    return {
        "alpha": float(-slope),
        "slope": float(slope),
        "intercept": float(intercept),
        "r2": float(r2),
        "valid": True,
    }


def _seed_composite_long_acc(ev_rec: dict[str, Any], arm: str) -> float | None:
    sb = ev_rec["results"][arm]["statebench"]
    bb = ev_rec["results"][arm]["babilong"]
    parts: list[float] = []
    for sp in ("test_4x", "test_16x"):
        if bool(sb[sp].get("oom")) or sb[sp].get("acc") is None:
            return None
        parts.append(float(sb[sp]["acc"]))
    for lt in ("16k", "32k"):
        if bool(bb[lt].get("oom")) or bb[lt].get("acc") is None:
            return None
        parts.append(float(bb[lt]["acc"]))
    return float(0.25 * sum(parts))


def _seed_composite_cal_nll(ev_rec: dict[str, Any], arm: str) -> float | None:
    sb = ev_rec["results"][arm]["statebench"]
    bb = ev_rec["results"][arm]["babilong"]
    sb_vals: list[float] = []
    for sp in _STATEBENCH_SPLITS:
        if bool(sb[sp].get("oom")) or sb[sp].get("cal_nll") is None:
            return None
        sb_vals.append(float(sb[sp]["cal_nll"]))
    bb_vals: list[float] = []
    for lt in BABILONG_TEST_LENGTHS:
        if bool(bb[lt].get("oom")) or bb[lt].get("cal_nll") is None:
            return None
        bb_vals.append(float(bb[lt]["cal_nll"]))
    return float(0.5 * (sum(sb_vals) / float(len(sb_vals))) + 0.5 * (sum(bb_vals) / float(len(bb_vals))))


def _aggregate_tier(
    results_dir: Path,
    tier_name: str,
    seeds: list[int],
    gates: dict[str, Any],
    smoke: bool = False,
) -> dict[str, Any] | None:
    tag_suffix = "_smoke" if smoke else ""
    tr_paths = [results_dir / f"scale_train_{tier_name}_seed_{s}{tag_suffix}.json" for s in seeds]
    ev_paths = [results_dir / f"scale_eval_{tier_name}_seed_{s}{tag_suffix}.json" for s in seeds]
    if not all(p.exists() for p in tr_paths) or not all(p.exists() for p in ev_paths):
        return None

    tr_records = [json.loads(p.read_text(encoding="utf-8")) for p in tr_paths]
    ev_records = [json.loads(p.read_text(encoding="utf-8")) for p in ev_paths]

    rep_seed = int(gates["repeat_seed"])
    blind_seed = int(gates["blind_seed"])

    repeat_diff_train = None
    p_rep_tr = results_dir / f"scale_train_{tier_name}_seed_{rep_seed}_repeat.json"
    if (not smoke) and p_rep_tr.exists():
        base_r = next((r for r in tr_records if int(r["seed"]) == rep_seed), None)
        if base_r is not None:
            rep_r = json.loads(p_rep_tr.read_text(encoding="utf-8"))
            d_val, d_path = _max_json_diff(base_r, rep_r)
            repeat_diff_train = {
                "max_diff": float(d_val),
                "path": d_path,
                "exact": d_val <= float(gates["repeat_diff_max"]),
            }

    repeat_diff_eval = None
    p_rep_ev = results_dir / f"scale_eval_{tier_name}_seed_{rep_seed}_repeat.json"
    if (not smoke) and p_rep_ev.exists():
        base_ev = next((r for r in ev_records if int(r["seed"]) == rep_seed), None)
        if base_ev is not None:
            rep_ev = json.loads(p_rep_ev.read_text(encoding="utf-8"))
            d_val, d_path = _max_json_diff(base_ev, rep_ev)
            repeat_diff_eval = {
                "max_diff": float(d_val),
                "path": d_path,
                "exact": d_val <= float(gates["repeat_diff_max"]),
            }

    tcfg = gates["tiers"][tier_name]
    lo_band, hi_band = int(tcfg["band"][0]), int(tcfg["band"][1])
    train_arms: dict[str, Any] = {}
    band_ok = True
    for arm in ARMS_1_22_ALL:
        sb_accs = [float(r["results"][arm]["test"]["statebench_1x"]["acc"]) for r in tr_records]
        bb_accs = [float(r["results"][arm]["test"]["babilong_0k"]["acc"]) for r in tr_records]
        entry: dict[str, Any] = {
            "test_statebench_1x_acc": _mean_std_ddof1(sb_accs),
            "test_babilong_0k_acc": _mean_std_ddof1(bb_accs),
            "param_counts": tr_records[0]["results"][arm]["param_counts"],
        }
        if arm in ARMS_1_22_NEURAL:
            sb_spe = [float(r["results"][arm]["statebench_train"]["s_per_epoch"]) for r in tr_records]
            bb_spe = [float(r["results"][arm]["babilong_train"]["s_per_epoch"]) for r in tr_records]
            sb_vram = [float(r["results"][arm]["statebench_train"]["peak_vram_mib"]) for r in tr_records]
            bb_vram = [float(r["results"][arm]["babilong_train"]["peak_vram_mib"]) for r in tr_records]
            entry["sb_s_per_epoch"] = _mean_std_ddof1(sb_spe)
            entry["bb_s_per_epoch"] = _mean_std_ddof1(bb_spe)
            entry["sb_peak_vram_mib"] = _mean_std_ddof1(sb_vram)
            entry["bb_peak_vram_mib"] = _mean_std_ddof1(bb_vram)
            for tsk in ("statebench", "babilong"):
                ne = int(entry["param_counts"][tsk]["non_emb"])
                if not (lo_band <= ne <= hi_band):
                    band_ok = False
        train_arms[arm] = entry

    eval_arms: dict[str, Any] = {}
    for arm in ARMS_1_22_ALL:
        sb_agg = {
            sp: _agg_split_records([r["results"][arm]["statebench"][sp] for r in ev_records], sub_key="statebench")
            for sp in _STATEBENCH_SPLITS
        }
        bb_agg = {
            lt: _agg_split_records([r["results"][arm]["babilong"][lt] for r in ev_records], sub_key="babilong")
            for lt in tuple(BABILONG_TEST_LENGTHS) + ("val_short_haystack",)
        }
        comp_nll_vals = [v for r in ev_records if (v := _seed_composite_cal_nll(r, arm)) is not None]
        comp_long_vals = [v for r in ev_records if (v := _seed_composite_long_acc(r, arm)) is not None]
        eval_arms[arm] = {
            "statebench": sb_agg,
            "babilong": bb_agg,
            "composite_cal_nll": _mean_std_ddof1(comp_nll_vals),
            "long_context_acc": _mean_std_ddof1(comp_long_vals),
        }

    b1_32k_bench: dict[str, Any] = {}
    for arm in ARMS_1_22_NEURAL:
        b1_recs = [r["single_query_32k_bench"][arm] for r in ev_records if "single_query_32k_bench" in r]
        oom_cnt = sum(1 for x in b1_recs if bool(x.get("oom", False)))
        valid_b1 = [x for x in b1_recs if not bool(x.get("oom", False))]
        b1_32k_bench[arm] = {
            "oom_count": int(oom_cnt),
            "ms_per_query": _mean_std_ddof1([float(x["ms_per_query"]) for x in valid_b1]),
            "peak_vram_mib": _mean_std_ddof1([float(x["peak_vram_mib"]) for x in valid_b1]),
            "o1_state_bytes": valid_b1[0].get("o1_state_bytes") if valid_b1 else None,
        }

    beta_diag_agg: dict[str, Any] = {}
    for arm in ("IMM-Analog-Base", "IMM-Snap"):
        b_recs = [r["beta_diagnostic_val_short_haystack"][arm] for r in ev_records]
        beta_diag_agg[arm] = {
            "mean_beta_fact": _mean_std_ddof1([float(x["mean_beta_fact"]) for x in b_recs]),
            "mean_beta_distractor": _mean_std_ddof1([float(x["mean_beta_distractor"]) for x in b_recs]),
            "beta_diff_fact_minus_dist": _mean_std_ddof1([float(x["beta_diff_fact_minus_dist"]) for x in b_recs]),
            "mean_kappa_ek": _mean_std_ddof1(
                [float(x["mean_kappa_ek"]) for x in b_recs if x.get("mean_kappa_ek") is not None]
            ),
        }

    wilcoxon_p: dict[str, float | None] = {}
    for sp in _STATEBENCH_SPLITS:
        for rival in _WILCOXON_RIVALS:
            diffs = [
                float(r["results"]["IMM-Snap"]["statebench"][sp]["acc"])
                - float(r["results"][rival]["statebench"][sp]["acc"])
                for r in ev_records
                if not bool(r["results"]["IMM-Snap"]["statebench"][sp].get("oom"))
                and not bool(r["results"][rival]["statebench"][sp].get("oom"))
                and r["results"]["IMM-Snap"]["statebench"][sp].get("acc") is not None
                and r["results"][rival]["statebench"][sp].get("acc") is not None
            ]
            wilcoxon_p[f"sb_{sp}_vs_{rival}"] = exact_wilcoxon_two_sided(diffs) if len(diffs) >= 2 else None

    for lt in BABILONG_TEST_LENGTHS:
        for rival in _WILCOXON_RIVALS:
            diffs = [
                float(r["results"]["IMM-Snap"]["babilong"][lt]["acc"])
                - float(r["results"][rival]["babilong"][lt]["acc"])
                for r in ev_records
                if not bool(r["results"]["IMM-Snap"]["babilong"][lt].get("oom"))
                and not bool(r["results"][rival]["babilong"][lt].get("oom"))
                and r["results"]["IMM-Snap"]["babilong"][lt].get("acc") is not None
                and r["results"][rival]["babilong"][lt].get("acc") is not None
            ]
            wilcoxon_p[f"bb_{lt}_vs_{rival}"] = exact_wilcoxon_two_sided(diffs) if len(diffs) >= 2 else None

    for rival in _WILCOXON_RIVALS:
        diffs = []
        for r in ev_records:
            a_v = _seed_composite_long_acc(r, "IMM-Snap")
            b_v = _seed_composite_long_acc(r, rival)
            if a_v is not None and b_v is not None:
                diffs.append(a_v - b_v)
        wilcoxon_p[f"long_context_vs_{rival}"] = exact_wilcoxon_two_sided(diffs) if len(diffs) >= 2 else None

    audits_summary = {
        "band_ok": bool(band_ok),
        "max_mean_logit_diff": _largest([float(r["audits"]["max_mean_logit_diff"]) for r in ev_records]),
        "min_acc_diff": _smallest([float(r["audits"]["min_acc_diff"]) for r in ev_records]),
        "future_peek_max": _largest([float(r["audits"]["future_peek_max"]) for r in ev_records]),
        "repeat_gap_cuda_max": _largest([float(r["audits"]["repeat_gap_cuda"]) for r in ev_records]),
        "min_eig_lam_eff_snap_min": _smallest([float(r["audits"]["min_eig_lam_eff_snap"]) for r in ev_records]),
        "nan_inf_count_total": sum(int(r["audits"]["nan_inf_count"]) for r in ev_records),
        "o1_byte_diff_max": _largest_int([
            int(v["byte_diff"]) for r in ev_records for v in r["audits"]["o1_byte_audit"].values()
        ]),
        "pg19_32char_statebench_overlaps": _largest_int(
            [int(r["pg19_32char_audit"]["statebench_32char_overlaps"]) for r in tr_records]
        ),
        "pg19_32char_babilong_overlaps": _largest_int(
            [int(r["pg19_32char_audit"]["babilong_32char_overlaps"]) for r in tr_records]
        ),
        "eval_wall_s": _mean_std_ddof1([float(r["wall_clock_s"]) for r in ev_records]),
    }

    blind_summary = None
    if not smoke:
        for b_cand in (
            results_dir / f"scale_eval_{tier_name}_seed_{blind_seed}_blind.json",
            results_dir / f"scale_eval_{tier_name}_seed_{blind_seed}.json",
        ):
            if b_cand.exists():
                b_rec = json.loads(b_cand.read_text(encoding="utf-8"))
                blind_summary = {
                    "seed": blind_seed,
                    "imm_snap_32k_acc": b_rec["results"]["IMM-Snap"]["babilong"]["32k"]["acc"],
                    "imm_analog_32k_acc": b_rec["results"]["IMM-Analog-Base"]["babilong"]["32k"]["acc"],
                    "gdn_32k_acc": b_rec["results"]["GatedDeltaNet-Fair"]["babilong"]["32k"]["acc"],
                    "ctf_32k_acc": b_rec["results"]["CausalTF-RoPE-Fair"]["babilong"]["32k"]["acc"],
                }
                break

    return {
        "tier": tier_name,
        "tier_cfg": tcfg,
        "n_seeds": len(ev_records),
        "seeds": seeds,
        "repeat_diff_train": repeat_diff_train,
        "repeat_diff_eval": repeat_diff_eval,
        "train_arms": train_arms,
        "eval_arms": eval_arms,
        "single_query_32k_bench": b1_32k_bench,
        "beta_diagnostic": beta_diag_agg,
        "wilcoxon_p_vs_snap": wilcoxon_p,
        "audits_summary": audits_summary,
        "blind_seed_summary": blind_summary,
    }


def aggregate_and_judge(gates: dict[str, Any] | None = None, smoke: bool = False) -> dict[str, Any]:
    """Read-only aggregation over all 4 tiers -> v1_22_summary.json (or v1_22_smoke_summary.json)."""
    if gates is None:
        gates = load_gates()
    results_dir = Path(gates["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    pub_dir = Path(gates.get("public_data_dir", "public/data/v1_22_scale"))
    if not pub_dir.is_absolute():
        pub_dir = REPO_ROOT / pub_dir
    pub_dir.mkdir(parents=True, exist_ok=True)

    tier_order: list[str] = list(gates.get("tier_order", ["S_250k", "M_1M", "L_4M", "XL_10M"]))
    seeds = [int(gates["smoke_seed"])] if smoke else [int(s) for s in gates["seeds"]]

    tiers_out: dict[str, Any] = {}
    for tier_name in tier_order:
        t_agg = _aggregate_tier(results_dir, tier_name, seeds, gates, smoke=smoke)
        if t_agg is not None:
            tiers_out[tier_name] = t_agg

    all_4_present = all(t in tiers_out for t in tier_order)

    scaling_laws: dict[str, Any] = {}
    if all_4_present:
        log10_40 = math.log10(40.0)
        for arm in ARMS_1_22_NEURAL:
            non_embs: list[float] = []
            comp_nlls: list[float] = []
            sb_16x_nlls: list[float] = []
            bb_32k_nlls: list[float] = []
            acc_32k_by_tier: dict[str, float | None] = {}
            for t in tier_order:
                t_rec = tiers_out[t]
                ne = float(t_rec["train_arms"][arm]["param_counts"]["babilong"]["non_emb"])
                non_embs.append(ne)
                cn = t_rec["eval_arms"][arm]["composite_cal_nll"]["mean"]
                if cn is not None:
                    comp_nlls.append(float(cn))
                s16 = t_rec["eval_arms"][arm]["statebench"]["test_16x"]["cal_nll"]["mean"]
                if s16 is not None:
                    sb_16x_nlls.append(float(s16))
                b32 = t_rec["eval_arms"][arm]["babilong"]["32k"]["cal_nll"]["mean"]
                if b32 is not None:
                    bb_32k_nlls.append(float(b32))
                a32 = t_rec["eval_arms"][arm]["babilong"]["32k"]["acc"]["mean"]
                acc_32k_by_tier[t] = float(a32) if a32 is not None else None

            a_s = acc_32k_by_tier.get("S_250k")
            a_xl = acc_32k_by_tier.get("XL_10M")
            slope_32k = float((a_xl - a_s) / log10_40) if (a_s is not None and a_xl is not None) else None
            scaling_laws[arm] = {
                "non_emb_by_tier": {t: ne for t, ne in zip(tier_order, non_embs)},
                "composite_cal_nll_by_tier": {
                    t: tiers_out[t]["eval_arms"][arm]["composite_cal_nll"]["mean"] for t in tier_order
                },
                "power_law_composite_cal_nll": _fit_power_law(non_embs, comp_nlls) if len(comp_nlls) == 4 else {"valid": False},
                "power_law_sb_16x_cal_nll": _fit_power_law(non_embs, sb_16x_nlls) if len(sb_16x_nlls) == 4 else {"valid": False},
                "power_law_bb_32k_cal_nll": _fit_power_law(non_embs, bb_32k_nlls) if len(bb_32k_nlls) == 4 else {"valid": False},
                "acc_32k_by_tier": acc_32k_by_tier,
                "acc_32k_scaling_slope_per_decade": slope_32k,
            }

    # Evaluate Hard Scaling Proof Gates S1..S7
    gates_eval: dict[str, bool] = {}
    if all_4_present:
        s1_band = all(bool(tiers_out[t]["audits_summary"]["band_ok"]) for t in tier_order)
        s1_no_oom_snap = all(
            int(tiers_out[t]["eval_arms"]["IMM-Snap"]["babilong"]["32k"]["oom_count"]) == 0
            and int(tiers_out[t]["eval_arms"]["IMM-Snap"]["statebench"]["test_16x"]["oom_count"]) == 0
            for t in tier_order
        )
        gates_eval["S1_param_parity_and_arch"] = bool(s1_band and s1_no_oom_snap)

        s2_ok = all(
            float(tiers_out[t]["audits_summary"]["future_peek_max"]) <= float(gates["future_peek_max"])
            and int(tiers_out[t]["audits_summary"]["nan_inf_count_total"]) == 0
            and int(tiers_out[t]["audits_summary"]["pg19_32char_statebench_overlaps"]) == 0
            and int(tiers_out[t]["audits_summary"]["pg19_32char_babilong_overlaps"]) == 0
            for t in tier_order
        )
        gates_eval["S2_zero_leak_data"] = bool(s2_ok)

        xl_b1 = tiers_out["XL_10M"]["single_query_32k_bench"]
        snap_b1_ok = (
            int(xl_b1["IMM-Snap"]["oom_count"]) == 0
            and xl_b1["IMM-Snap"]["peak_vram_mib"]["mean"] is not None
            and xl_b1["CausalTF-RoPE-Fair"]["peak_vram_mib"]["mean"] is not None
            and float(xl_b1["IMM-Snap"]["peak_vram_mib"]["mean"]) < float(xl_b1["CausalTF-RoPE-Fair"]["peak_vram_mib"]["mean"])
        )
        s3_o1 = all(int(tiers_out[t]["audits_summary"]["o1_byte_diff_max"]) == 0 for t in tier_order)
        gates_eval["S3_o1_state_and_32k_hw"] = bool(s3_o1 and snap_b1_ok)

        pl_snap = scaling_laws["IMM-Snap"]["power_law_composite_cal_nll"]
        s4_ok = (
            bool(pl_snap.get("valid", False))
            and float(pl_snap["alpha"]) > 0.0
            and float(pl_snap["r2"]) >= 0.80
        )
        gates_eval["S4_power_law_cal_nll"] = bool(s4_ok)

        snap_sl = scaling_laws["IMM-Snap"]
        a32_s = snap_sl["acc_32k_by_tier"]["S_250k"]
        a32_xl = snap_sl["acc_32k_by_tier"]["XL_10M"]
        ctf_a32_xl = scaling_laws["CausalTF-RoPE-Fair"]["acc_32k_by_tier"]["XL_10M"]
        lm_a32_xl = tiers_out["XL_10M"]["eval_arms"]["0p-LastMention"]["babilong"]["32k"]["acc"]["mean"]
        s5_ok = (
            snap_sl["acc_32k_scaling_slope_per_decade"] is not None
            and float(snap_sl["acc_32k_scaling_slope_per_decade"]) > 0.0
            and a32_s is not None
            and a32_xl is not None
            and float(a32_xl) > float(a32_s)
            and ctf_a32_xl is not None
            and lm_a32_xl is not None
            and float(a32_xl) > float(ctf_a32_xl)
            and float(a32_xl) > float(lm_a32_xl)
        )
        gates_eval["S5_32k_scaling_gain"] = bool(s5_ok)

        p_xl = tiers_out["XL_10M"]["wilcoxon_p_vs_snap"]
        p_max = float(gates.get("promote_p_max", 0.05))
        beta_xl = tiers_out["XL_10M"]["beta_diagnostic"]["IMM-Snap"]
        s6_ok = (
            (not smoke)
            and p_xl.get("long_context_vs_IMM-Analog-Base") is not None
            and float(p_xl["long_context_vs_IMM-Analog-Base"]) <= p_max
            and p_xl.get("long_context_vs_GatedDeltaNet-Fair") is not None
            and float(p_xl["long_context_vs_GatedDeltaNet-Fair"]) <= p_max
            and p_xl.get("long_context_vs_CausalTF-RoPE-Fair") is not None
            and float(p_xl["long_context_vs_CausalTF-RoPE-Fair"]) <= p_max
            and float(beta_xl["beta_diff_fact_minus_dist"]["mean"]) > 0.0
        )
        gates_eval["S6_snap_vs_analog_and_rivals"] = bool(s6_ok)

        s7_ok = (
            (not smoke)
            and all(int(tiers_out[t]["n_seeds"]) == len(gates["seeds"]) for t in tier_order)
            and all(
                float(tiers_out[t]["audits_summary"]["max_mean_logit_diff"]) <= 5e-4
                and float(tiers_out[t]["audits_summary"]["min_acc_diff"]) >= -5e-4
                and float(tiers_out[t]["audits_summary"]["min_eig_lam_eff_snap_min"]) >= 0.25
                and float(tiers_out[t]["audits_summary"]["repeat_gap_cuda_max"]) == 0.0
                and (
                    tiers_out[t]["repeat_diff_train"] is None
                    or bool(tiers_out[t]["repeat_diff_train"]["exact"])
                )
                and (
                    tiers_out[t]["repeat_diff_eval"] is None
                    or bool(tiers_out[t]["repeat_diff_eval"]["exact"])
                )
                for t in tier_order
            )
        )
        gates_eval["S7_determinism_and_audits"] = bool(s7_ok)
    else:
        for gk in (
            "S1_param_parity_and_arch",
            "S2_zero_leak_data",
            "S3_o1_state_and_32k_hw",
            "S4_power_law_cal_nll",
            "S5_32k_scaling_gain",
            "S6_snap_vs_analog_and_rivals",
            "S7_determinism_and_audits",
        ):
            gates_eval[gk] = False

    scaling_law_verified = (not smoke) and all_4_present and all(gates_eval.values())

    out = {
        "stage": str(gates.get("stage", "v1_22_scale")),
        "smoke": bool(smoke),
        "gate_sha256": gate_sha256(),
        "public_beat_claim": False,
        "is_general_model": False,
        "scaling_law_verified": bool(scaling_law_verified),
        "gates_S1_to_S7": gates_eval,
        "tier_order": tier_order,
        "tiers": tiers_out,
        "scaling_laws": scaling_laws,
    }

    fname = "v1_22_smoke_summary.json" if smoke else "v1_22_summary.json"
    payload = json.dumps(out, indent=2, allow_nan=False) + "\n"
    summary_path = results_dir / fname
    summary_path.write_text(payload, encoding="utf-8")
    (pub_dir / fname).write_text(payload, encoding="utf-8")
    out["summary_path"] = str(summary_path)
    return out
