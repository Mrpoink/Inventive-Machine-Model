"""CPU-only exploratory paired Wilcoxon (exact 2^10) analysis for IMM-Standard across v1.37.1 N=10 pools."""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("PYTHONHASHSEED", "0")

REPO_ROOT = Path(__file__).resolve().parents[2]
PYTHON_DIR = REPO_ROOT / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

from imm_v1_11_1_stress.stats_utils import exact_wilcoxon_two_sided  # noqa: E402

SIGNED_BY_MODEL = "Gemini 4 Hydrogen High (gemini-4-hydrogen-tiered-high)"
SEEDS = [51, 52, 53, 54, 55, 56, 57, 58, 59, 60]
BB_SPLITS = ["val_short_haystack", "0k", "1k", "4k", "16k", "32k"]
BB_POOLS = [("1A", "S_250k"), ("2A", "M_1M"), ("1B", "L_4M"), ("2B", "XL_10M")]
BB_RIVALS = [
    "IMM-DualSpeed",
    "GatedDeltaNet-Fair",
    "CausalTF-RoPE-Fair",
    "0p-LastMention",
    "0p-Majority",
    "IMM-v123-Control",
]
CORE_RIVALS = [
    "IMM-DualSpeed-Core",
    "J2-Ref",
    "GatedDeltaNetCoreSnapModel",
    "CausalTFRoPECoreSnapModel",
]
CORE_SLICES = [
    ("S1", "all"),
    ("S1", "post_flip"),
    ("S1", "it_probe"),
    ("S1", "filler"),
    ("S2", "all"),
    ("S2", "abelian"),
    ("S2", "swap_shift"),
    ("S2", "irreversible"),
    ("S3", "core_all"),
    ("S3", "contextual"),
    ("S3", "hop8_core"),
    ("S4", "pytrace_query"),
]


def _mean_std_ddof1(vals: list[float]) -> dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "std_ddof1": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
    }


def _paired_comparison(primary_vals: list[float], rival_vals: list[float], higher_is_better: bool) -> dict[str, Any]:
    p_arr = np.asarray(primary_vals, dtype=np.float64)
    r_arr = np.asarray(rival_vals, dtype=np.float64)
    diffs = p_arr - r_arr
    n_pos = int(np.sum(diffs > 1e-12))
    n_neg = int(np.sum(diffs < -1e-12))
    n_tie = int(diffs.size - n_pos - n_neg)
    wins = n_pos if higher_is_better else n_neg
    losses = n_neg if higher_is_better else n_pos
    return {
        "n_seeds": int(diffs.size),
        "primary_mean": float(p_arr.mean()),
        "primary_std_ddof1": float(p_arr.std(ddof=1)),
        "rival_mean": float(r_arr.mean()),
        "rival_std_ddof1": float(r_arr.std(ddof=1)),
        "mean_diff": float(diffs.mean()),
        "std_diff_ddof1": float(diffs.std(ddof=1)),
        "p_wilcoxon_2sided": float(exact_wilcoxon_two_sided(diffs)),
        "wins_for_imm_standard": int(wins),
        "ties": int(n_tie),
        "losses_for_imm_standard": int(losses),
        "sign_flip_enum_n": int(2 ** int(np.sum(np.abs(diffs) > 1e-12))),
    }


def _load_pool_records(results_dir: Path, pool: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for seed in SEEDS:
        fp = results_dir / f"micro_pool_{pool}_seed_{seed}.json"
        if not fp.is_file():
            raise FileNotFoundError(f"Missing seed record: {fp}")
        with open(fp, "r", encoding="utf-8") as f:
            rec = json.load(f)
        if int(rec.get("seed", -1)) == 209 or seed == 209:
            raise ValueError("Forbidden seed=209 encountered")
        records.append(rec)
    return records


def analyze_babilong_pool(results_dir: Path, pool: str, tier: str, log_lines: list[str]) -> dict[str, Any]:
    records = _load_pool_records(results_dir, pool)
    primary = "IMM-Standard"
    arms_avail = list(records[0]["arms"].keys())
    rivals = [r for r in BB_RIVALS if r in arms_avail]

    def _comp_acc(rec: dict[str, Any], arm: str) -> float:
        return float(np.mean([float(rec["arms"][arm]["splits"][sp]["acc"]) for sp in BB_SPLITS]))

    def _comp_cnll(rec: dict[str, Any], arm: str) -> float:
        return float(np.mean([float(rec["arms"][arm]["splits"][sp]["cal_nll"]) for sp in BB_SPLITS]))

    prim_comp_acc = [_comp_acc(r, primary) for r in records]
    prim_comp_cnll = [_comp_cnll(r, primary) for r in records]

    arm_stats: dict[str, Any] = {}
    for arm in [primary] + rivals:
        arm_stats[arm] = {
            "composite_acc": _mean_std_ddof1([_comp_acc(r, arm) for r in records]),
            "composite_cal_nll": _mean_std_ddof1([_comp_cnll(r, arm) for r in records]),
            "by_split": {
                sp: {
                    "acc": _mean_std_ddof1([float(r["arms"][arm]["splits"][sp]["acc"]) for r in records]),
                    "cal_nll": _mean_std_ddof1([float(r["arms"][arm]["splits"][sp]["cal_nll"]) for r in records]),
                }
                for sp in BB_SPLITS
            },
        }

    comparisons: dict[str, Any] = {}
    for rival in rivals:
        riv_comp_acc = [_comp_acc(r, rival) for r in records]
        riv_comp_cnll = [_comp_cnll(r, rival) for r in records]
        by_split: dict[str, Any] = {}
        for sp in BB_SPLITS:
            p_acc = [float(r["arms"][primary]["splits"][sp]["acc"]) for r in records]
            r_acc = [float(r["arms"][rival]["splits"][sp]["acc"]) for r in records]
            p_cnll = [float(r["arms"][primary]["splits"][sp]["cal_nll"]) for r in records]
            r_cnll = [float(r["arms"][rival]["splits"][sp]["cal_nll"]) for r in records]
            by_split[sp] = {
                "acc": _paired_comparison(p_acc, r_acc, higher_is_better=True),
                "cal_nll": _paired_comparison(p_cnll, r_cnll, higher_is_better=False),
            }
        comp_acc_cmp = _paired_comparison(prim_comp_acc, riv_comp_acc, higher_is_better=True)
        comp_cnll_cmp = _paired_comparison(prim_comp_cnll, riv_comp_cnll, higher_is_better=False)
        comparisons[rival] = {
            "composite_acc": comp_acc_cmp,
            "composite_cal_nll": comp_cnll_cmp,
            "by_split": by_split,
        }
        log_lines.append(
            f"Pool {pool} ({tier}) IMM-Standard vs {rival}: "
            f"comp_acc delta={comp_acc_cmp['mean_diff']:+.6f} p={comp_acc_cmp['p_wilcoxon_2sided']:.6f} "
            f"({comp_acc_cmp['wins_for_imm_standard']}W/{comp_acc_cmp['ties']}T/{comp_acc_cmp['losses_for_imm_standard']}L) | "
            f"comp_cal_nll delta={comp_cnll_cmp['mean_diff']:+.6f} p={comp_cnll_cmp['p_wilcoxon_2sided']:.6f} | "
            f"16k p={by_split['16k']['acc']['p_wilcoxon_2sided']:.6f} (d={by_split['16k']['acc']['mean_diff']:+.6f}) | "
            f"32k p={by_split['32k']['acc']['p_wilcoxon_2sided']:.6f} (d={by_split['32k']['acc']['mean_diff']:+.6f})"
        )

    return {
        "pool": pool,
        "tier": tier,
        "n_seeds": len(records),
        "seeds": SEEDS,
        "exploratory_focal_arm": primary,
        "arms": arm_stats,
        "vs_rivals": comparisons,
    }


def analyze_core_pool(results_dir: Path, log_lines: list[str]) -> dict[str, Any]:
    records = _load_pool_records(results_dir, "1C")
    primary = "IMM-Standard-Core"
    rivals = [r for r in CORE_RIVALS if r in records[0]["arms"]]

    arm_stats: dict[str, Any] = {}
    for arm in [primary] + rivals:
        arm_stats[arm] = {
            "test_composite": _mean_std_ddof1([float(r["arms"][arm]["test_composite"]) for r in records]),
            "val_composite": _mean_std_ddof1([float(r["arms"][arm]["val_composite"]) for r in records]),
            "cal_nll": _mean_std_ddof1([float(r["arms"][arm]["cal_nll"]) for r in records]),
            "nll": _mean_std_ddof1([float(r["arms"][arm]["nll"]) for r in records]),
            "by_slice": {
                f"{sg}_{sk}": {
                    "acc": _mean_std_ddof1([float(r["arms"][arm]["test_slices"][sg][sk]["acc"]) for r in records]),
                    "nll": _mean_std_ddof1([float(r["arms"][arm]["test_slices"][sg][sk]["nll"]) for r in records]),
                }
                for sg, sk in CORE_SLICES
            },
        }

    comparisons: dict[str, Any] = {}
    p_tc = [float(r["arms"][primary]["test_composite"]) for r in records]
    p_vc = [float(r["arms"][primary]["val_composite"]) for r in records]
    p_cn = [float(r["arms"][primary]["cal_nll"]) for r in records]
    for rival in rivals:
        r_tc = [float(r["arms"][rival]["test_composite"]) for r in records]
        r_vc = [float(r["arms"][rival]["val_composite"]) for r in records]
        r_cn = [float(r["arms"][rival]["cal_nll"]) for r in records]
        by_slice = {
            f"{sg}_{sk}": _paired_comparison(
                [float(r["arms"][primary]["test_slices"][sg][sk]["acc"]) for r in records],
                [float(r["arms"][rival]["test_slices"][sg][sk]["acc"]) for r in records],
                higher_is_better=True,
            )
            for sg, sk in CORE_SLICES
        }
        tc_cmp = _paired_comparison(p_tc, r_tc, higher_is_better=True)
        vc_cmp = _paired_comparison(p_vc, r_vc, higher_is_better=True)
        cn_cmp = _paired_comparison(p_cn, r_cn, higher_is_better=False)
        comparisons[rival] = {
            "test_composite": tc_cmp,
            "val_composite": vc_cmp,
            "cal_nll": cn_cmp,
            "by_slice": by_slice,
        }
        log_lines.append(
            f"Pool 1C (Core_88k) IMM-Standard-Core vs {rival}: "
            f"test_comp delta={tc_cmp['mean_diff']:+.6f} p={tc_cmp['p_wilcoxon_2sided']:.6f} | "
            f"cal_nll delta={cn_cmp['mean_diff']:+.6f} p={cn_cmp['p_wilcoxon_2sided']:.6f}"
        )

    return {
        "pool": "1C",
        "tier": "Core_88k",
        "n_seeds": len(records),
        "seeds": SEEDS,
        "exploratory_focal_arm": primary,
        "arms": arm_stats,
        "vs_rivals": comparisons,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="CPU-only exploratory paired Wilcoxon for IMM-Standard.")
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=REPO_ROOT / "scratch" / "v1_37_1_results",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "public" / "data" / "v1_37_1_scaling" / "imm_standard_supplementary_wilcoxon.json",
    )
    parser.add_argument(
        "--log",
        type=Path,
        default=Path("/tmp/imm_1_37_1_closeout.log"),
    )
    args = parser.parse_args()

    log_lines: list[str] = [
        f"=== IMM v1.37.1 IMM-Standard Supplementary Wilcoxon Analysis ({datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}) ===",
        f"Results dir: {args.results_dir}",
    ]

    pools_out: dict[str, Any] = {}
    for pool, tier in BB_POOLS:
        pools_out[pool] = analyze_babilong_pool(args.results_dir, pool, tier, log_lines)
    pools_out["1C"] = analyze_core_pool(args.results_dir, log_lines)

    payload = {
        "schema": "imm_v1_37_1_imm_standard_supplementary_wilcoxon_v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "is_exploratory_supplement": True,
        "preregistered_primary_arm": "IMM-DualSpeed",
        "preregistered_public_beat_claim": False,
        "signed_by_model": SIGNED_BY_MODEL,
        "stat_method": {
            "test": "exact_wilcoxon_two_sided",
            "sign_flip_permutations": 1024,
            "n_seeds": len(SEEDS),
            "seeds": SEEDS,
            "ddof": 1,
            "delta_definition": "IMM-Standard minus rival (or IMM-Standard-Core minus rival for Pool 1C)",
        },
        "pools": pools_out,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")

    log_lines.append(f"Wrote {args.out}")
    args.log.parent.mkdir(parents=True, exist_ok=True)
    with open(args.log, "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines) + "\n")

    for line in log_lines[2:]:
        print(line)


if __name__ == "__main__":
    main()
