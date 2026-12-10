"""Read-only aggregation, Val-only J* selection, ddof=1 stats, & exact Wilcoxon tests for Stage 1.21."""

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
from pathlib import Path
from typing import Any

import numpy as np

from imm_v1_11_1_stress.stats_utils import exact_wilcoxon_two_sided
from imm_v1_19_ext.datasets_1_19 import BABILONG_TASKS, BABILONG_TEST_LENGTHS, STATEBENCH_CONFIGS
from imm_v1_21_snap.models_1_21 import ARMS_1_21_CORE, ARMS_1_21_EXT_ALL

GATES_PATH = Path(__file__).resolve().parent / "gates.json"
REPO_ROOT = Path(__file__).resolve().parents[2]

_STATEBENCH_SPLITS: tuple[str, ...] = ("test_1x", "test_4x", "test_16x")
_EXT_WILCOXON_RIVALS: tuple[str, ...] = (
    "IMM-Analog-v120",
    "GatedDeltaNet-Fair",
    "CausalTF-RoPE-Fair",
    "0p-LastMention",
)

_REPEAT_IGNORE_KEYS = frozenset({
    "samples_ms",
    "min_ms",
    "median_ms",
    "mean_ms",
    "std_ms",
    "ms_per_step",
    "ms_per_q",
    "ms_per_query",
    "queries_per_sec",
    "wall_clock_s",
    "train_wall_s",
    "eval_wall_s",
    "peak_vram_mib",
    "vram_ratio_vs_ctf",
    "ckpt_path",
    "ckpt_sha256",
    "v112_ckpt_path",
    "v114_ckpt_path",
    "v120_ckpt_path",
    "v121_ckpt_path",
    "repeat",
    "smoke",
    "timestamp",
    "device",
    "gpu_name",
    "compute",
    "speedup_vs_eager",
    "speedup_vs_gdn",
    "ratio_vs_ctf",
    "output_path",
    "tokenizer_path",
})


def load_gates() -> dict[str, Any]:
    return json.loads(GATES_PATH.read_text(encoding="utf-8"))


def gate_sha256() -> str:
    return hashlib.sha256(GATES_PATH.read_bytes()).hexdigest()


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


def _mean_std_ddof1(vals: list[float]) -> dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return {"mean": None, "std": None, "n": 0}
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "n": int(arr.size),
    }


def _slice_extract(test_sl: dict[str, Any]) -> dict[str, float]:
    return {
        "S1_all": float(test_sl["S1"]["all"]["acc"]),
        "S1_post_flip": float(test_sl["S1"]["post_flip"]["acc"]),
        "S1_it_probe": float(test_sl["S1"]["it_probe"]["acc"]),
        "S2_all": float(test_sl["S2"]["all"]["acc"]),
        "S2_abelian": float(test_sl["S2"]["abelian"]["acc"]),
        "S2_swap_shift": float(test_sl["S2"]["swap_shift"]["acc"]),
        "S2_irrev": float(test_sl["S2"]["irreversible"]["acc"]),
        "S3_ctx": float(test_sl["S3"]["contextual"]["acc"]),
        "S3_hop8": float(test_sl["S3"]["hop8_core"]["acc"]),
        "S4_query": float(test_sl["S4"]["pytrace_query"]["acc"]),
    }


def _aggregate_core(results_dir: Path, gates: dict[str, Any]) -> dict[str, Any] | None:
    core_seeds = [int(s) for s in gates["core_seeds"]]
    rep_seed = int(gates["repeat_seed"])
    blind_seed = int(gates["blind_seed"])

    paths = [results_dir / f"core_seed_{s}.json" for s in core_seeds]
    if not all(p.exists() for p in paths):
        return None
    recs = [json.loads(p.read_text(encoding="utf-8")) for p in paths]

    rep_diff, rep_path = None, ""
    p_rep = results_dir / f"core_seed_{rep_seed}_repeat.json"
    if p_rep.exists():
        base_r = next(r for r in recs if int(r["seed"]) == rep_seed)
        rep_r = json.loads(p_rep.read_text(encoding="utf-8"))
        rep_diff, rep_path = _max_json_diff(base_r, rep_r)

    arm_summary: dict[str, Any] = {}
    for arm in ARMS_1_21_CORE:
        val_cs = [float(r["stage_1_21_1"][arm]["val_composite"]) for r in recs]
        tst_cs = [float(r["stage_1_21_1"][arm]["test_composite"]) for r in recs]
        sl_dicts = [_slice_extract(r["stage_1_21_1"][arm]["test_slices"]) for r in recs]
        sl_means = {k: float(np.mean([d[k] for d in sl_dicts])) for k in sl_dicts[0]}
        sl_stds = {
            k: (float(np.std([d[k] for d in sl_dicts], ddof=1)) if len(sl_dicts) > 1 else 0.0)
            for k in sl_dicts[0]
        }
        arm_summary[arm] = {
            "val_composite": _mean_std_ddof1(val_cs),
            "test_composite": _mean_std_ddof1(tst_cs),
            "test_slices_mean": sl_means,
            "test_slices_std": sl_stds,
            "min_eig_lam_eff_min": _smallest([r["stage_1_21_1"][arm]["xray"]["min_eig_lam_eff"] for r in recs]),
            "mean_s_t4": _mean_std_ddof1([float(r["stage_1_21_1"][arm]["xray"]["mean_s_t4"]) for r in recs]),
        }

    # Strict Val-only J* selection across J0..J3
    j_star = sorted(ARMS_1_21_CORE, key=lambda a: float(arm_summary[a]["val_composite"]["mean"]))[-1]
    j0_t = np.asarray([float(r["stage_1_21_1"]["J0"]["test_composite"]) for r in recs], dtype=np.float64)
    j1_t = np.asarray([float(r["stage_1_21_1"]["J1"]["test_composite"]) for r in recs], dtype=np.float64)
    j2_t = np.asarray([float(r["stage_1_21_1"]["J2"]["test_composite"]) for r in recs], dtype=np.float64)
    js_t = np.asarray([float(r["stage_1_21_1"][j_star]["test_composite"]) for r in recs], dtype=np.float64)

    wilcoxon_vs = {
        "vs_J0": float(exact_wilcoxon_two_sided(js_t - j0_t)) if j_star != "J0" else 1.0,
        "vs_J1": float(exact_wilcoxon_two_sided(js_t - j1_t)) if j_star != "J1" else 1.0,
        "vs_J2": float(exact_wilcoxon_two_sided(js_t - j2_t)) if j_star != "J2" else 1.0,
    }
    slice_diffs_vs_j0 = {
        k: float(arm_summary[j_star]["test_slices_mean"][k] - arm_summary["J0"]["test_slices_mean"][k])
        for k in arm_summary["J0"]["test_slices_mean"]
    }
    min_4slice_vs_j0 = _smallest([slice_diffs_vs_j0[k] for k in ("S1_all", "S2_all", "S3_ctx", "S4_query")])

    l_sweep_summary: dict[str, dict[str, Any]] = {}
    for l_sil in [str(int(l)) for l in gates.get("l_silent_sweep", [1, 2, 4, 8, 12, 24])]:
        keys_l = list(recs[0]["l_silent_sweep"][l_sil].keys())
        l_sweep_summary[l_sil] = {
            k: _mean_std_ddof1([float(r["l_silent_sweep"][l_sil][k]) for r in recs])
            for k in keys_l
        }

    t2a_summary: dict[str, Any] = {}
    for t_s in [str(int(t)) for t in gates.get("t_sweep", [32, 128, 512, 2048])]:
        keys_t = list(recs[0]["audit_2A_stream_length"][t_s]["arms"].keys())
        t2a_summary[t_s] = {
            ak: {
                "all_acc": _mean_std_ddof1(
                    [float(r["audit_2A_stream_length"][t_s]["arms"][ak]["all_acc"]) for r in recs if ak in r["audit_2A_stream_length"][t_s]["arms"]]
                ),
                "final_quarter_acc": _mean_std_ddof1(
                    [float(r["audit_2A_stream_length"][t_s]["arms"][ak]["final_quarter_acc"]) for r in recs if ak in r["audit_2A_stream_length"][t_s]["arms"]]
                ),
            }
            for ak in keys_t
        }

    blind_core = None
    for b_cand in (results_dir / f"core_seed_{blind_seed}_blind.json", results_dir / f"core_seed_{blind_seed}.json"):
        if b_cand.exists():
            b_rec = json.loads(b_cand.read_text(encoding="utf-8"))
            blind_core = {
                "seed": blind_seed,
                "diff_j_star_vs_j0": float(
                    b_rec["stage_1_21_1"][j_star]["test_composite"] - b_rec["stage_1_21_1"]["J0"]["test_composite"]
                ),
                "diff_j_star_vs_j1": float(
                    b_rec["stage_1_21_1"][j_star]["test_composite"] - b_rec["stage_1_21_1"]["J1"]["test_composite"]
                ),
            }
            break

    return {
        "n_seeds": len(recs),
        "seeds": core_seeds,
        "repeat_diff": float(rep_diff) if rep_diff is not None else None,
        "repeat_worst_path": rep_path,
        "val_selected_j_star": j_star,
        "arm_summary": arm_summary,
        "mean_test_diff_vs_j0": float((js_t - j0_t).mean()),
        "mean_test_diff_vs_j1": float((js_t - j1_t).mean()),
        "mean_test_diff_vs_j2": float((js_t - j2_t).mean()),
        "wilcoxon_p": wilcoxon_vs,
        "min_slice_diff_4slice_vs_j0": min_4slice_vs_j0,
        "slice_diffs_vs_j0": slice_diffs_vs_j0,
        "l_silent_sweep": l_sweep_summary,
        "audit_2A_summary": t2a_summary,
        "blind_seed_summary": blind_core,
    }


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


def _aggregate_ext(results_dir: Path, gates: dict[str, Any]) -> dict[str, Any] | None:
    ext_seeds = [int(s) for s in gates["ext_seeds"]]
    rep_seed = int(gates["repeat_seed"])
    blind_seed = int(gates["blind_seed"])

    tr_paths = [results_dir / f"ext_train_seed_{s}.json" for s in ext_seeds]
    if not all(p.exists() for p in tr_paths):
        return None
    tr_records = [json.loads(p.read_text(encoding="utf-8")) for p in tr_paths]

    repeat_diff_train = None
    p_rep_tr = results_dir / f"ext_train_seed_{rep_seed}_repeat.json"
    if p_rep_tr.exists():
        base_r = next(r for r in tr_records if int(r["seed"]) == rep_seed)
        rep_r = json.loads(p_rep_tr.read_text(encoding="utf-8"))
        d_val, d_path = _max_json_diff(base_r, rep_r)
        repeat_diff_train = {
            "max_diff": float(d_val),
            "path": d_path,
            "exact": d_val <= float(gates["repeat_diff_max"]),
        }

    train_arms: dict[str, Any] = {}
    for arm in ARMS_1_21_EXT_ALL:
        sb_accs = [float(r["results"][arm]["test"]["statebench_1x"]["acc"]) for r in tr_records]
        bb_accs = [float(r["results"][arm]["test"]["babilong_0k"]["acc"]) for r in tr_records]
        train_arms[arm] = {
            "test_statebench_1x_acc": _mean_std_ddof1(sb_accs),
            "test_babilong_0k_acc": _mean_std_ddof1(bb_accs),
        }

    ev_paths = [results_dir / f"ext_eval_seed_{s}.json" for s in ext_seeds]
    eval_section: dict[str, Any] | None = None
    repeat_diff_eval = None
    if all(p.exists() for p in ev_paths):
        ev_records = [json.loads(p.read_text(encoding="utf-8")) for p in ev_paths]
        p_rep_ev = results_dir / f"ext_eval_seed_{rep_seed}_repeat.json"
        if p_rep_ev.exists():
            base_ev = next(r for r in ev_records if int(r["seed"]) == rep_seed)
            rep_ev = json.loads(p_rep_ev.read_text(encoding="utf-8"))
            d_val, d_path = _max_json_diff(base_ev, rep_ev)
            repeat_diff_eval = {
                "max_diff": float(d_val),
                "path": d_path,
                "exact": d_val <= float(gates["repeat_diff_max"]),
            }

        eval_arms: dict[str, Any] = {}
        for arm in ARMS_1_21_EXT_ALL:
            sb_agg = {
                sp: _agg_split_records([r["results"][arm]["statebench"][sp] for r in ev_records], sub_key="statebench")
                for sp in _STATEBENCH_SPLITS
            }
            bb_agg = {
                lt: _agg_split_records([r["results"][arm]["babilong"][lt] for r in ev_records], sub_key="babilong")
                for lt in BABILONG_TEST_LENGTHS
            }
            eval_arms[arm] = {"statebench": sb_agg, "babilong": bb_agg}

        ev_p_vals: dict[str, float | None] = {}
        for sp in _STATEBENCH_SPLITS:
            for rival in _EXT_WILCOXON_RIVALS:
                diffs = [
                    float(r["results"]["IMM-Snap-v121"]["statebench"][sp]["acc"])
                    - float(r["results"][rival]["statebench"][sp]["acc"])
                    for r in ev_records
                    if not bool(r["results"]["IMM-Snap-v121"]["statebench"][sp].get("oom"))
                    and not bool(r["results"][rival]["statebench"][sp].get("oom"))
                    and r["results"]["IMM-Snap-v121"]["statebench"][sp].get("acc") is not None
                    and r["results"][rival]["statebench"][sp].get("acc") is not None
                ]
                ev_p_vals[f"sb_{sp}_vs_{rival}"] = exact_wilcoxon_two_sided(diffs) if diffs else None

        for lt in BABILONG_TEST_LENGTHS:
            for rival in _EXT_WILCOXON_RIVALS:
                diffs = [
                    float(r["results"]["IMM-Snap-v121"]["babilong"][lt]["acc"])
                    - float(r["results"][rival]["babilong"][lt]["acc"])
                    for r in ev_records
                    if not bool(r["results"]["IMM-Snap-v121"]["babilong"][lt].get("oom"))
                    and not bool(r["results"][rival]["babilong"][lt].get("oom"))
                    and r["results"]["IMM-Snap-v121"]["babilong"][lt].get("acc") is not None
                    and r["results"][rival]["babilong"][lt].get("acc") is not None
                ]
                ev_p_vals[f"bb_{lt}_vs_{rival}"] = exact_wilcoxon_two_sided(diffs) if diffs else None

        audits_summary = {
            "max_mean_logit_diff": _largest([float(r["audits"]["max_mean_logit_diff"]) for r in ev_records]),
            "min_acc_diff": _smallest([float(r["audits"]["min_acc_diff"]) for r in ev_records]),
            "future_peek_max": _largest([float(r["audits"]["future_peek_max"]) for r in ev_records]),
            "repeat_gap_cuda_max": _largest([float(r["audits"]["repeat_gap_cuda"]) for r in ev_records]),
            "min_eig_lam_eff_snap_min": _smallest([float(r["audits"]["min_eig_lam_eff_snap"]) for r in ev_records]),
            "nan_inf_count_total": sum(int(r["audits"]["nan_inf_count"]) for r in ev_records),
            "o1_byte_diff_max": _largest_int([
                int(v["byte_diff"]) for r in ev_records for v in r["audits"]["o1_byte_audit"].values()
            ]),
        }

        eval_section = {
            "arms": eval_arms,
            "wilcoxon_p_vs_snap": ev_p_vals,
            "audits_summary": audits_summary,
        }

    blind_ext = None
    for b_cand in (results_dir / f"ext_eval_seed_{blind_seed}_blind.json", results_dir / f"ext_eval_seed_{blind_seed}.json"):
        if b_cand.exists():
            blind_ext = json.loads(b_cand.read_text(encoding="utf-8"))["results"]
            break

    return {
        "n_seeds": len(tr_records),
        "seeds": ext_seeds,
        "repeat_diff_train": repeat_diff_train,
        "repeat_diff_eval": repeat_diff_eval,
        "train_arms": train_arms,
        "eval": eval_section,
        "blind_8": blind_ext,
    }


def aggregate_and_judge(gates: dict[str, Any] | None = None) -> dict[str, Any]:
    """Read-only aggregation over completed Stage 1.21 JSONs -> v1_21_summary.json."""
    if gates is None:
        gates = load_gates()
    results_dir = Path(gates["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    pub_dir = Path(gates.get("public_data_dir", "public/data/v1_21_snap"))
    if not pub_dir.is_absolute():
        pub_dir = REPO_ROOT / pub_dir
    pub_dir.mkdir(parents=True, exist_ok=True)

    core_summary = _aggregate_core(results_dir, gates)
    ext_summary = _aggregate_ext(results_dir, gates)

    bench_files = sorted(results_dir.glob("core_bench_*.json"))
    core_benches = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in bench_files}

    out = {
        "stage": str(gates.get("stage", "v1_21_snap")),
        "gate_sha256": gate_sha256(),
        "public_beat_claim": False,
        "is_general_model": False,
        "core_1_21_1": core_summary,
        "core_benches": core_benches,
        "ext_1_21_2": ext_summary,
    }

    payload = json.dumps(out, indent=2, allow_nan=False) + "\n"
    summary_path = results_dir / "v1_21_summary.json"
    summary_path.write_text(payload, encoding="utf-8")
    (pub_dir / "v1_21_summary.json").write_text(payload, encoding="utf-8")
    out["summary_path"] = str(summary_path)
    return out
