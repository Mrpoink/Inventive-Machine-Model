"""Pool jobs, repeatability diffing, and read-only aggregation for Stage 1.19 External Benchmark."""

from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from imm_v1_11_1_stress.stats_utils import exact_wilcoxon_two_sided
from imm_v1_19_ext.datasets_1_19 import BABILONG_TASKS, BABILONG_TEST_LENGTHS, STATEBENCH_CONFIGS
from imm_v1_19_ext.models_1_19 import ARMS_1_19_ALL
from imm_v1_19_ext.train_1_19 import run_seed_1_19_train

GATES_PATH = Path(__file__).resolve().parent / "gates.json"
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "public" / "data" / "v1_19_ext"
DOCS_DIR = REPO_ROOT / "docs"
NUMBERS_PATH = DOCS_DIR / "v1.19-ext-numbers.json"
VERDICT_PATH = DOCS_DIR / "v1.19-ext-verdict.md"

_STATEBENCH_SPLITS: tuple[str, ...] = ("test_1x", "test_4x", "test_16x")
_WILCOXON_RIVALS: tuple[str, ...] = (
    "IMM-Control",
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
    "ms_per_query",
    "by_split_ms",
    "by_split_vram_mib",
    "cuda_min_ms",
    "eager_min_ms",
    "wall_clock_s",
    "train_wall_s",
    "eval_wall_s",
    "elapsed_ms",
    "total_eval_ms",
    "latency_ms",
    "peak_vram_mib",
    "vram_ratio_vs_ctf",
    "ckpt_path",
    "ckpt_sha256",
    "v119_ckpt_path",
    "eval_ckpt_path",
    "tokenizer_path",
    "dataset_dir",
    "repeat",
    "smoke",
    "compute",
    "speedup_vs_eager",
    "speedup_vs_gdn",
    "ratio_vs_ctf",
    "s_per_iter",
    "steps_per_s",
    "device",
})


def load_gates() -> dict[str, Any]:
    return json.loads(GATES_PATH.read_text(encoding="utf-8"))


def gate_sha256() -> str:
    return hashlib.sha256(GATES_PATH.read_bytes()).hexdigest()


def seed_json_path(seed: int, phase_tag: str = "train", repeat: bool = False, smoke: bool = False) -> Path:
    if smoke:
        return DATA_DIR / f"seed_{int(seed)}_{phase_tag}_smoke.json"
    if repeat:
        return DATA_DIR / f"seed_{int(seed)}_{phase_tag}_repeat.json"
    return DATA_DIR / f"seed_{int(seed)}_{phase_tag}.json"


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


def _pool_worker(args: tuple[int, str, bool, str]) -> dict[str, Any]:
    seed, phase, repeat, device = args
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = "1"
    os.environ["PYTHONHASHSEED"] = "0"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ["TRITON_DEFAULT_FP_FUSION"] = "1"

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    gates = load_gates()
    out_summary: dict[str, Any] = {"seed": int(seed), "phase": phase, "repeat": bool(repeat)}

    if phase in ("train", "all"):
        res_tr = run_seed_1_19_train(seed=seed, repeat=repeat, smoke=False, gates=gates, device_str=device)
        seed_json_path(seed, "train", repeat=repeat, smoke=False).write_text(
            json.dumps(res_tr, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        out_summary["train_wall_s"] = res_tr["wall_clock_s"]

    if phase in ("eval", "all"):
        from imm_v1_19_ext.eval_ext_cuda_1_19 import run_seed_1_19_eval_cuda

        res_ev = run_seed_1_19_eval_cuda(seed=seed, repeat=repeat, smoke=False, gates=gates, device_str=device)
        seed_json_path(seed, "eval", repeat=repeat, smoke=False).write_text(
            json.dumps(res_ev, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        out_summary["eval_wall_s"] = res_ev.get("wall_clock_s", 0.0)

    return out_summary


def run_smoke(phase: str = "train", device: str = "cuda:0") -> dict[str, Any]:
    """Run ONLY single smoke seed (209)."""
    gates = load_gates()
    smoke_seed = int(gates["smoke_seed"])
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out: dict[str, Any] = {}
    if phase in ("train", "all"):
        res_tr = run_seed_1_19_train(seed=smoke_seed, repeat=False, smoke=True, gates=gates, device_str=device)
        seed_json_path(smoke_seed, "train", repeat=False, smoke=True).write_text(
            json.dumps(res_tr, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        out["train"] = res_tr
    if phase in ("eval", "all"):
        from imm_v1_19_ext.eval_ext_cuda_1_19 import run_seed_1_19_eval_cuda

        res_ev = run_seed_1_19_eval_cuda(seed=smoke_seed, repeat=False, smoke=True, gates=gates, device_str=device)
        seed_json_path(smoke_seed, "eval", repeat=False, smoke=True).write_text(
            json.dumps(res_ev, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        out["eval"] = res_ev
    return out


def run_pool(
    phase: str = "train",
    seeds: list[int] | None = None,
    include_repeat: bool = False,
    workers: int = 1,
    device: str = "cuda:0",
) -> list[dict[str, Any]]:
    gates = load_gates()
    seed_list = [int(s) for s in (seeds if seeds is not None else gates["seeds"])]
    jobs: list[tuple[int, str, bool, str]] = [(s, phase, False, device) for s in seed_list]
    if include_repeat:
        jobs.append((int(gates["repeat_seed"]), phase, True, device))

    if int(workers) <= 1 or len(jobs) == 1:
        return [_pool_worker(j) for j in jobs]
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=int(workers), mp_context=ctx) as ex:
        return list(ex.map(_pool_worker, jobs))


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
            f_vals = [float(r["by_family"][fam]["acc"]) for r in valid if "by_family" in r]
            by_fam[fam] = _mean_std_ddof1(f_vals)
        by_cfg: dict[str, Any] = {}
        for cfg in STATEBENCH_CONFIGS:
            c_vals = [float(r["by_config"][cfg]["acc"]) for r in valid if "by_config" in r]
            by_cfg[cfg] = _mean_std_ddof1(c_vals)
        out["by_family"] = by_fam
        out["by_config"] = by_cfg
    elif sub_key == "babilong":
        by_task: dict[str, Any] = {}
        for task in BABILONG_TASKS:
            t_vals = [float(r["by_task"][task]["acc"]) for r in valid if "by_task" in r]
            by_task[task] = _mean_std_ddof1(t_vals)
        out["by_task"] = by_task
    return out


def _fmt_ms(stat: dict[str, Any], fmt: str = ".4f") -> str:
    m, s = stat.get("mean"), stat.get("std")
    if m is None:
        return "OOM"
    if s is None:
        return f"{m:{fmt}}"
    return f"{m:{fmt}} ± {s:{fmt}}"


def _write_verdict_md(out: dict[str, Any]) -> None:
    lines: list[str] = [
        "# Stage 1.19 External Long-Horizon Benchmark Verdict (StateBench + BABILong)",
        "",
        f"- Stage: `{out['stage']}`",
        f"- Main Seeds (`N={len(out['seeds'])}`, `ddof=1`): `{out['seeds']}`",
        f"- `public_beat_claim`: `{out['public_beat_claim']}`",
        f"- `is_general_model`: `{out['is_general_model']}`",
        f"- `v118_status`: `{out['v118_status']}`",
    ]
    if out.get("repeat_diff_train") is not None:
        rt = out["repeat_diff_train"]
        lines.append(f"- Repeat determinism (train): `max_diff={rt['max_diff']:.3e}`, `exact={rt['exact']}`")
    if out.get("repeat_diff_eval") is not None:
        re_d = out["repeat_diff_eval"]
        lines.append(f"- Repeat determinism (eval): `max_diff={re_d['max_diff']:.3e}`, `exact={re_d['exact']}`")

    ev = out.get("eval")
    if ev is None:
        lines.extend([
            "",
            "## Train-Phase 1x/0k Summary (Eval JSONs Pending)",
            "",
            "| Arm | StateBench `test_1x` | BABILong `0k` |",
            "| --- | ---: | ---: |",
        ])
        for arm in ARMS_1_19_ALL:
            a_d = out["arms"][arm]
            lines.append(
                f"| `{arm}` | {_fmt_ms(a_d['test_statebench_1x_acc'])} | {_fmt_ms(a_d['test_babilong_0k_acc'])} |"
            )
        VERDICT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return

    aud = ev["audits_summary"]
    lines.extend([
        f"- CUDA Parity (`IMM-Control`, `IMM-ZeroScaffold`): `max_mean_logit_diff={aud['max_mean_logit_diff']:.3e}` (`<= 1e-4`), "
        f"`min_acc_diff={aud['min_acc_diff']:+.6e}`, `future_peek_max={aud['future_peek_max']:.2e}`, "
        f"`repeat_gap_cuda_max={aud['repeat_gap_cuda_max']:.2e}`, `o1_byte_diff_max={aud['o1_byte_diff_max']}`, "
        f"`min_eig_lam_eff_zs={aud['min_eig_lam_eff_zs_min']:.4f}`",
        "",
        "## StateBench Extrapolation (`1x` -> `4x` -> `16x`, Mean ± SD, `ddof=1`)",
        "",
        "| Arm | `test_1x` | `test_4x` | `test_16x` | `16x` ms/q | `16x` VRAM (MiB) | O(1) Bytes |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for arm in ARMS_1_19_ALL:
        sb = ev["arms"][arm]["statebench"]
        s16 = sb["test_16x"]
        ms16 = "OOM" if s16["ms_per_query"]["mean"] is None else f"{s16['ms_per_query']['mean']:.2f}"
        vr16 = f"{s16['peak_vram_mib']['mean']:.1f}" if s16["peak_vram_mib"]["mean"] is not None else "-"
        ob = str(s16["o1_state_bytes"]) if s16["o1_state_bytes"] is not None else "-"
        lines.append(
            f"| `{arm}` | {_fmt_ms(sb['test_1x']['acc'])} | {_fmt_ms(sb['test_4x']['acc'])} | "
            f"{_fmt_ms(s16['acc'])} | {ms16} | {vr16} | {ob} |"
        )

    lines.extend([
        "",
        "## BABILong Extrapolation (`0k` -> `32k`, Mean ± SD, `ddof=1`)",
        "",
        "| Arm | `0k` | `1k` | `4k` | `16k` | `32k` | `32k` ms/q | `32k` VRAM (MiB) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for arm in ARMS_1_19_ALL:
        bb = ev["arms"][arm]["babilong"]
        b32 = bb["32k"]
        ms32 = "OOM" if b32["ms_per_query"]["mean"] is None else f"{b32['ms_per_query']['mean']:.2f}"
        vr32 = f"{b32['peak_vram_mib']['mean']:.1f}" if b32["peak_vram_mib"]["mean"] is not None else "-"
        lines.append(
            f"| `{arm}` | {_fmt_ms(bb['0k']['acc'])} | {_fmt_ms(bb['1k']['acc'])} | {_fmt_ms(bb['4k']['acc'])} | "
            f"{_fmt_ms(bb['16k']['acc'])} | {_fmt_ms(b32['acc'])} | {ms32} | {vr32} |"
        )

    lines.extend([
        "",
        "## Exact Two-Sided Wilcoxon `p`-values (`IMM-ZeroScaffold` vs Rivals)",
        "",
        "| Split | vs `IMM-Control` | vs `GatedDeltaNet-Fair` | vs `CausalTF-RoPE-Fair` | vs `0p-LastMention` |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    wp = ev["wilcoxon_p"]
    for label, prefix in [
        ("StateBench `test_1x`", "sb_test_1x"),
        ("StateBench `test_4x`", "sb_test_4x"),
        ("StateBench `test_16x`", "sb_test_16x"),
        ("BABILong `0k`", "bb_0k"),
        ("BABILong `1k`", "bb_1k"),
        ("BABILong `4k`", "bb_4k"),
        ("BABILong `16k`", "bb_16k"),
        ("BABILong `32k`", "bb_32k"),
    ]:
        row_vals = []
        for rv in _WILCOXON_RIVALS:
            pv = wp.get(f"{prefix}_vs_{rv}")
            row_vals.append("OOM/NA" if pv is None else f"{pv:.6f}")
        lines.append(f"| {label} | {' | '.join(row_vals)} |")

    if out.get("blind_8", {}).get("eval") is not None:
        b8 = out["blind_8"]["eval"]
        lines.extend([
            "",
            "## Held-Out Blind Seed (`seed=8`, Separated from 6-Seed Pool)",
            "",
            "| Arm | SB `1x` | SB `4x` | SB `16x` | BB `0k` | BB `4k` | BB `32k` |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for arm in ARMS_1_19_ALL:
            r8 = b8[arm]
            def _f8(d: dict[str, Any]) -> str:
                return "OOM" if d.get("oom") or d.get("acc") is None else f"{d['acc']:.4f}"
            lines.append(
                f"| `{arm}` | {_f8(r8['statebench']['test_1x'])} | {_f8(r8['statebench']['test_4x'])} | "
                f"{_f8(r8['statebench']['test_16x'])} | {_f8(r8['babilong']['0k'])} | "
                f"{_f8(r8['babilong']['4k'])} | {_f8(r8['babilong']['32k'])} |"
            )

    VERDICT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def aggregate_and_judge(gates: dict[str, Any] | None = None) -> dict[str, Any]:
    """Read-only aggregation across completed seed JSONs with ddof=1 stats and exact Wilcoxon tests."""
    if gates is None:
        gates = load_gates()
    seeds = [int(s) for s in gates["seeds"]]
    rep_seed = int(gates["repeat_seed"])
    blind_seed = int(gates["blind_seed"])

    tr_records: list[dict[str, Any]] = []
    for s in seeds:
        p = seed_json_path(s, "train", repeat=False, smoke=False)
        if not p.exists():
            raise FileNotFoundError(f"Missing seed train record: {p}")
        tr_records.append(json.loads(p.read_text(encoding="utf-8")))

    repeat_diff_train = None
    p_rep = seed_json_path(rep_seed, "train", repeat=True, smoke=False)
    if p_rep.exists():
        base_r = json.loads(seed_json_path(rep_seed, "train", repeat=False, smoke=False).read_text(encoding="utf-8"))
        rep_r = json.loads(p_rep.read_text(encoding="utf-8"))
        d_val, d_path = _max_json_diff(base_r, rep_r)
        repeat_diff_train = {"max_diff": float(d_val), "path": d_path, "exact": d_val <= float(gates["repeat_tol"])}

    agg_arms: dict[str, Any] = {}
    for arm in ARMS_1_19_ALL:
        sb_accs = [float(r["results"][arm]["test"]["statebench_1x"]["acc"]) for r in tr_records]
        bb_accs = [float(r["results"][arm]["test"]["babilong_0k"]["acc"]) for r in tr_records]
        agg_arms[arm] = {
            "test_statebench_1x_acc": _mean_std_ddof1(sb_accs),
            "test_babilong_0k_acc": _mean_std_ddof1(bb_accs),
        }

    p_vals: dict[str, float] = {}
    zs_sb = [float(r["results"]["IMM-ZeroScaffold"]["test"]["statebench_1x"]["acc"]) for r in tr_records]
    zs_bb = [float(r["results"]["IMM-ZeroScaffold"]["test"]["babilong_0k"]["acc"]) for r in tr_records]
    for rival in ("IMM-Control", "GatedDeltaNet-Fair", "CausalTF-RoPE-Fair"):
        rv_sb = [float(r["results"][rival]["test"]["statebench_1x"]["acc"]) for r in tr_records]
        rv_bb = [float(r["results"][rival]["test"]["babilong_0k"]["acc"]) for r in tr_records]
        p_vals[f"sb_1x_vs_{rival}"] = exact_wilcoxon_two_sided([a - b for a, b in zip(zs_sb, rv_sb)])
        p_vals[f"bb_0k_vs_{rival}"] = exact_wilcoxon_two_sided([a - b for a, b in zip(zs_bb, rv_bb)])

    blind_info: dict[str, Any] = {"seed": blind_seed, "train": None, "eval": None}
    p_blind_tr = seed_json_path(blind_seed, "train", repeat=False, smoke=False)
    if p_blind_tr.exists():
        b_tr = json.loads(p_blind_tr.read_text(encoding="utf-8"))
        blind_info["train"] = {
            arm: {
                "statebench_1x_acc": float(b_tr["results"][arm]["test"]["statebench_1x"]["acc"]),
                "babilong_0k_acc": float(b_tr["results"][arm]["test"]["babilong_0k"]["acc"]),
            }
            for arm in ARMS_1_19_ALL
        }

    # Eval aggregation if all main seeds have eval JSONs
    repeat_diff_eval = None
    eval_section: dict[str, Any] | None = None
    if all(seed_json_path(s, "eval", repeat=False, smoke=False).exists() for s in seeds):
        ev_records = [
            json.loads(seed_json_path(s, "eval", repeat=False, smoke=False).read_text(encoding="utf-8"))
            for s in seeds
        ]
        p_rep_ev = seed_json_path(rep_seed, "eval", repeat=True, smoke=False)
        if p_rep_ev.exists():
            base_ev = json.loads(seed_json_path(rep_seed, "eval", repeat=False, smoke=False).read_text(encoding="utf-8"))
            rep_ev = json.loads(p_rep_ev.read_text(encoding="utf-8"))
            d_val, d_path = _max_json_diff(base_ev, rep_ev)
            repeat_diff_eval = {
                "max_diff": float(d_val),
                "path": d_path,
                "exact": d_val <= float(gates["repeat_tol"]),
            }

        eval_arms: dict[str, Any] = {}
        for arm in ARMS_1_19_ALL:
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
            for rival in _WILCOXON_RIVALS:
                diffs = [
                    float(r["results"]["IMM-ZeroScaffold"]["statebench"][sp]["acc"])
                    - float(r["results"][rival]["statebench"][sp]["acc"])
                    for r in ev_records
                    if not bool(r["results"]["IMM-ZeroScaffold"]["statebench"][sp].get("oom"))
                    and not bool(r["results"][rival]["statebench"][sp].get("oom"))
                    and r["results"]["IMM-ZeroScaffold"]["statebench"][sp].get("acc") is not None
                    and r["results"][rival]["statebench"][sp].get("acc") is not None
                ]
                ev_p_vals[f"sb_{sp}_vs_{rival}"] = exact_wilcoxon_two_sided(diffs) if diffs else None

        for lt in BABILONG_TEST_LENGTHS:
            for rival in _WILCOXON_RIVALS:
                diffs = [
                    float(r["results"]["IMM-ZeroScaffold"]["babilong"][lt]["acc"])
                    - float(r["results"][rival]["babilong"][lt]["acc"])
                    for r in ev_records
                    if not bool(r["results"]["IMM-ZeroScaffold"]["babilong"][lt].get("oom"))
                    and not bool(r["results"][rival]["babilong"][lt].get("oom"))
                    and r["results"]["IMM-ZeroScaffold"]["babilong"][lt].get("acc") is not None
                    and r["results"][rival]["babilong"][lt].get("acc") is not None
                ]
                ev_p_vals[f"bb_{lt}_vs_{rival}"] = exact_wilcoxon_two_sided(diffs) if diffs else None

        audits_summary = {
            "max_mean_logit_diff": max(float(r["audits"]["max_mean_logit_diff"]) for r in ev_records),
            "min_acc_diff": min(float(r["audits"]["min_acc_diff"]) for r in ev_records),
            "future_peek_max": max(float(r["audits"]["future_peek_max"]) for r in ev_records),
            "repeat_gap_cuda_max": max(float(r["audits"]["repeat_gap_cuda"]) for r in ev_records),
            "min_eig_lam_eff_min": min(float(r["audits"]["min_eig_lam_eff"]) for r in ev_records),
            "min_eig_lam_eff_zs_min": min(float(r["audits"]["min_eig_lam_eff_zs"]) for r in ev_records),
            "nan_inf_count_total": sum(int(r["audits"]["nan_inf_count"]) for r in ev_records),
            "o1_byte_diff_max": max(
                int(v["byte_diff"])
                for r in ev_records
                for v in r["audits"]["o1_byte_audit"].values()
            ),
        }

        p_blind_ev = seed_json_path(blind_seed, "eval", repeat=False, smoke=False)
        if p_blind_ev.exists():
            b_ev = json.loads(p_blind_ev.read_text(encoding="utf-8"))
            blind_info["eval"] = b_ev["results"]

        eval_section = {
            "arms": eval_arms,
            "wilcoxon_p": ev_p_vals,
            "audits_summary": audits_summary,
        }

    out = {
        "stage": str(gates["stage"]),
        "gate_sha256": gate_sha256(),
        "seeds": seeds,
        "blind_seed": blind_seed,
        "public_beat_claim": bool(gates["public_beat_claim"]),
        "is_general_model": bool(gates["is_general_model"]),
        "v118_status": str(gates["v118_status"]),
        "repeat_diff_train": repeat_diff_train,
        "repeat_diff_eval": repeat_diff_eval,
        "arms": agg_arms,
        "wilcoxon_p": p_vals,
        "eval": eval_section,
        "blind_8": blind_info,
    }
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    NUMBERS_PATH.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    _write_verdict_md(out)
    return out
