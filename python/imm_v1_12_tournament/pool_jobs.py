"""Pool jobs, 1.12:3 judge, and 1.12:4 promotion hook for Stage 1.12."""

from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from imm_v1_11_1_stress.stats_utils import exact_wilcoxon_two_sided
from imm_v1_12_tournament.tournament import MGR_ORDER_112_2, TRUNK_ORDER, run_seed_tournament, select_and_judge_1_12_3

GATES_PATH = Path(__file__).resolve().parent / "gates.json"
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "public" / "data" / "v1_12_tournament"
VERIFY_112_4_DIR = REPO_ROOT / "public" / "data" / "v1_12_4_prose_verify"
DOCS_DIR = REPO_ROOT / "docs"
NUMBERS_PATH = DOCS_DIR / "v1_12-tournament-numbers.json"
VERDICT_PATH = DOCS_DIR / "v1_12-tournament-verdict.md"


def load_gates() -> dict[str, Any]:
    return json.loads(GATES_PATH.read_text())


def gate_sha256() -> str:
    return hashlib.sha256(GATES_PATH.read_bytes()).hexdigest()


def seed_json_path(seed: int, repeat: bool = False, smoke: bool = False) -> Path:
    if smoke:
        return DATA_DIR / f"seed_{seed}_smoke.json"
    if repeat:
        return DATA_DIR / f"seed_{seed}_repeat.json"
    return DATA_DIR / f"seed_{seed}.json"


def _pool_worker(args: tuple[int, bool, str]) -> dict[str, Any]:
    seed, repeat, device = args
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = "1"
    os.environ["PYTHONHASHSEED"] = "0"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

    res = run_seed_tournament(seed=seed, repeat=repeat, device=device)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    seed_json_path(seed, repeat=repeat, smoke=False).write_text(json.dumps(res, indent=2) + "\n")
    return {
        "seed": int(seed),
        "repeat": bool(repeat),
        "wall_clock_s": res["wall_clock_s"],
        "winner": res["seed_val_winner"],
        "t0_k0_test": res["stage_1_12_2"]["T0"]["K0"]["test_composite"],
        "t4_n7_test": res["stage_1_12_2"]["T4"]["N7"]["test_composite"],
    }


def _stats(xs: list[float]) -> dict[str, float]:
    arr = np.asarray(xs, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def _max_numeric_diff(a: Any, b: Any) -> float:
    """Recursively compute max abs diff over all numeric model/eval fields (ignoring timing/meta)."""
    if isinstance(a, dict) and isinstance(b, dict):
        mx = 0.0
        for k in a:
            if k in ("wall_clock_s", "repeat", "v111_ckpt_path", "compute", "peak_vram_mib"):
                continue
            if k in b:
                mx = max(mx, _max_numeric_diff(a[k], b[k]))
        return mx
    if isinstance(a, list) and isinstance(b, list):
        return max((_max_numeric_diff(x, y) for x, y in zip(a, b)), default=0.0)
    if isinstance(a, (int, float)) and not isinstance(a, bool) and isinstance(b, (int, float)) and not isinstance(b, bool):
        return float(abs(float(a) - float(b)))
    return 0.0


def _summarize_entry_pool(
    entries: list[dict[str, Any]],
    baseline_entries: list[dict[str, Any]],
) -> dict[str, Any]:
    val_c = [float(e["val_composite"]) for e in entries]
    test_c = [float(e["test_composite"]) for e in entries]
    base_c = [float(e["test_composite"]) for e in baseline_entries]
    diffs = [t - b for t, b in zip(test_c, base_c)]

    slice_specs = (
        ("S1_all", "S1", "all"),
        ("S1_post_flip", "S1", "post_flip"),
        ("S1_it_probe", "S1", "it_probe"),
        ("S1_filler", "S1", "filler"),
        ("S2_all", "S2", "all"),
        ("S2_abelian", "S2", "abelian"),
        ("S2_swap_shift", "S2", "swap_shift"),
        ("S2_irreversible", "S2", "irreversible"),
        ("S3_core_all", "S3", "core_all"),
        ("S3_contextual", "S3", "contextual"),
        ("S3_hop8_core", "S3", "hop8_core"),
        ("S4_pytrace_query", "S4", "pytrace_query"),
    )
    slices_stats = {
        k_out: _stats([float(e["test_slices"][sk][sub]["acc"]) for e in entries])
        for k_out, sk, sub in slice_specs
    }

    xray_keys = (
        "blip_false_reset_rate",
        "true_flip_reset_rate",
        "flip_phantom_clone_birth_rate",
        "pronoun_misroute_under_flip_rate",
        "recurring_entity_retention_12_in_8",
        "abelian_swap_err",
        "irreversible_vs_reversible_acc_gap",
        "irreversible_fsm_acc",
        "hop8_core_bleed",
        "pytrace_grad_survival_ratio",
    )
    xray_stats = {xk: _stats([float(e["xray"][xk]) for e in entries]) for xk in xray_keys}
    for ek in ("overall", "epistemic", "aleatoric"):
        xray_stats[f"ece_{ek}"] = _stats([float(e["xray"]["ece_calibration"][ek]) for e in entries])
    xray_stats["hop1_to_hop8_core_curve_mean"] = [
        float(np.mean([float(e["xray"]["hop1_to_hop8_core_curve"][hi]) for e in entries]))
        for hi in range(8)
    ]

    return {
        "val_composite": _stats(val_c),
        "val_composite_mean": float(np.mean(val_c)),
        "test_composite": _stats(test_c),
        "test_composite_mean": float(np.mean(test_c)),
        "vs_baseline": {
            "mean_diff": float(np.mean(diffs)),
            "std_diff": float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0,
            "p_two_sided": exact_wilcoxon_two_sided(diffs),
            "wins": int(sum(1 for d in diffs if d > 0)),
        },
        "slices": slices_stats,
        "xray": xray_stats,
    }


def aggregate_and_judge(gates: dict[str, Any]) -> dict[str, Any]:
    """Read-only 12-seed aggregation over locked seed JSONs -> docs/v1_12-tournament-{numbers.json,verdict.md}."""
    seeds = [int(s) for s in gates["seeds"]]
    records = [json.loads(seed_json_path(s).read_text()) for s in seeds]
    rep = json.loads(seed_json_path(int(gates["repeat_seed"]), repeat=True).read_text())
    base = json.loads(seed_json_path(int(gates["repeat_seed"]), repeat=False).read_text())
    blind = json.loads(seed_json_path(int(gates["blind_seed"]), repeat=False).read_text())

    pool_meta_path = DATA_DIR / "pool_meta.json"
    pool_meta = json.loads(pool_meta_path.read_text()) if pool_meta_path.exists() else {}

    rep_gap = _max_numeric_diff(base, rep)
    future_peek_max = max(float(r["future_peek_max"]) for r in records + [rep, blind])
    scramble_gap_max = max(float(r["y_test_scramble_gap"]) for r in records + [rep, blind])
    peak_vram_mib_max = max(float(r.get("peak_vram_mib", 0.0)) for r in records + [rep, blind])

    verdict_112_3 = select_and_judge_1_12_3(records, gates)

    k0_entries = [r["stage_1_12_1"]["K0"] for r in records]
    summary_112_1 = {
        cfg: _summarize_entry_pool([r["stage_1_12_1"][cfg] for r in records], k0_entries)
        for cfg in records[0]["stage_1_12_1"]
    }

    t0_k0_entries = [r["stage_1_12_2"]["T0"]["K0"] for r in records]
    summary_112_2: dict[str, Any] = {}
    for t_n in TRUNK_ORDER:
        summary_112_2[t_n] = {}
        for m_n in MGR_ORDER_112_2:
            summary_112_2[t_n][m_n] = _summarize_entry_pool(
                [r["stage_1_12_2"][t_n][m_n] for r in records], t0_k0_entries
            )

    extra_probes: dict[str, Any] = {}
    for t_n in TRUNK_ORDER:
        inv_g = [float(r["trunk_probes"][t_n]["involution_step1_grad_norm"]) for r in records]
        tor_f = [float(r["trunk_probes"][t_n]["torus_vs_root_alpha_frac"]) for r in records]
        root_f = [1.0 - x for x in tor_f]
        irrev_a = [float(r["trunk_probes"][t_n]["irreversible_fsm_acc"]) for r in records]
        extra_probes[t_n] = {
            "involution_step1_grad_norm": _stats(inv_g),
            "torus_alpha_frac": _stats(tor_f),
            "root_alpha_frac": _stats(root_f),
            "irreversible_fsm_acc": _stats(irrev_a),
            "erasure_rho_mean": None,
        }

    sb_gaps = [float(r["streaming_vs_buffered_gap"]) for r in records]
    state_bytes_audit = records[0]["state_bytes_audit"]
    for t_n, sb in state_bytes_audit.items():
        assert all(
            r["state_bytes_audit"][t_n]["invariant"]
            and r["state_bytes_audit"][t_n]["state_bytes_T12"] == sb["state_bytes_T12"]
            for r in records
        )

    t_star = verdict_112_3["val_selected"]["trunk"]
    m_star = verdict_112_3["val_selected"]["manager"]

    blind_112_1 = {
        cfg: {
            "val_composite": float(blind["stage_1_12_1"][cfg]["val_composite"]),
            "test_composite": float(blind["stage_1_12_1"][cfg]["test_composite"]),
            "S1_all": float(blind["stage_1_12_1"][cfg]["test_slices"]["S1"]["all"]["acc"]),
            "S2_all": float(blind["stage_1_12_1"][cfg]["test_slices"]["S2"]["all"]["acc"]),
            "S3_contextual": float(blind["stage_1_12_1"][cfg]["test_slices"]["S3"]["contextual"]["acc"]),
            "S4_pytrace_query": float(blind["stage_1_12_1"][cfg]["test_slices"]["S4"]["pytrace_query"]["acc"]),
            "ece_overall": float(blind["stage_1_12_1"][cfg]["xray"]["ece_calibration"]["overall"]),
        }
        for cfg in blind["stage_1_12_1"]
    }
    blind_112_2 = {
        t_n: {
            m_n: {
                "val_composite": float(blind["stage_1_12_2"][t_n][m_n]["val_composite"]),
                "test_composite": float(blind["stage_1_12_2"][t_n][m_n]["test_composite"]),
                "S1_all": float(blind["stage_1_12_2"][t_n][m_n]["test_slices"]["S1"]["all"]["acc"]),
                "S2_all": float(blind["stage_1_12_2"][t_n][m_n]["test_slices"]["S2"]["all"]["acc"]),
                "S2_irreversible": float(blind["stage_1_12_2"][t_n][m_n]["test_slices"]["S2"]["irreversible"]["acc"]),
                "S3_contextual": float(blind["stage_1_12_2"][t_n][m_n]["test_slices"]["S3"]["contextual"]["acc"]),
                "S4_pytrace_query": float(blind["stage_1_12_2"][t_n][m_n]["test_slices"]["S4"]["pytrace_query"]["acc"]),
                "ece_overall": float(blind["stage_1_12_2"][t_n][m_n]["xray"]["ece_calibration"]["overall"]),
            }
            for m_n in MGR_ORDER_112_2
        }
        for t_n in TRUNK_ORDER
    }

    numbers = {
        "stage": gates["stage"],
        "gate_hash": gate_sha256(),
        "public_beat_claim": False,
        "is_general_model": False,
        "n_main_seeds": len(seeds),
        "seeds": seeds,
        "repeat_seed": int(gates["repeat_seed"]),
        "blind_seed": int(gates["blind_seed"]),
        "pool_wall_seconds": float(pool_meta.get("wall_clock_seconds", 0.0)),
        "peak_vram_mib_max": peak_vram_mib_max,
        "repeat_gap": float(rep_gap),
        "future_peek_max": float(future_peek_max),
        "y_test_scramble_gap": float(scramble_gap_max),
        "params": records[0]["params"],
        "state_bytes_audit": state_bytes_audit,
        "streaming_vs_buffered_gap": _stats(sb_gaps),
        "extra_probes": extra_probes,
        "stage_1_12_1_summary": summary_112_1,
        "stage_1_12_2_summary": summary_112_2,
        "stage_1_12_3_verdict": verdict_112_3,
        "blind_seed_8_t0_k0": float(blind["stage_1_12_2"]["T0"]["K0"]["test_composite"]),
        "blind_seed_8_winner": float(blind["stage_1_12_2"][t_star][m_star]["test_composite"]),
        "blind_seed_8": {
            "t0_k0_test_composite": float(blind["stage_1_12_2"]["T0"]["K0"]["test_composite"]),
            "winner_test_composite": float(blind["stage_1_12_2"][t_star][m_star]["test_composite"]),
            "winner_diff": float(blind["stage_1_12_2"][t_star][m_star]["test_composite"] - blind["stage_1_12_2"]["T0"]["K0"]["test_composite"]),
            "stage_1_12_1": blind_112_1,
            "stage_1_12_2": blind_112_2,
        },
    }
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    NUMBERS_PATH.write_text(json.dumps(numbers, indent=2) + "\n")

    def _pm(d: dict[str, float]) -> str:
        return f"`{d['mean']:.4f} ± {d['std']:.4f}`"

    htc = verdict_112_3["held_test_comparison"]
    md = [
        "# Stage 1.12 Knockout & NatParam/Cartan-Lie/Napkin Tournament Verdict",
        "",
        f"- **Stage:** `{gates['stage']}`",
        f"- **Gate Hash:** `{gate_sha256()}`",
        f"- **Flags:** `public_beat_claim = false`, `is_general_model = false`",
        f"- **Compute & Audit (`12` runs: seeds `51..60`, `51_repeat`, blind `8`):** `pool_wall_seconds = {numbers['pool_wall_seconds']:.2f} s`, `peak_vram_mib_max = {peak_vram_mib_max:.2f} MiB`, `repeat_gap = {rep_gap:.1e}`, `future_peek_max = {future_peek_max:.1e}`, `y_test_scramble_gap = {scramble_gap_max:.1e}`.",
        f"- **`1.12:3` Decision:** **`{verdict_112_3['decision']}`** (`Val`-selected `{t_star} + {m_star}`: `Val = {verdict_112_3['val_selected']['val_composite_mean']:.4f}`, `Held-Test = {htc['candidate_mean']:.4f}` vs `T0+K0 = {htc['baseline_mean']:.4f}`, **`{htc['mean_diff']:+.4f}`**, Wilcoxon `p = {htc['wilcoxon_p']:.8f}`, `min_slice_diff = {htc['min_slice_diff']:+.4f}`, `is_true_O1 = {htc['is_true_O1']}`, `patches_eliminated = {htc['patches_eliminated']}`).",
        f"- **Blind Seed `8` (`{t_star}+{m_star}` vs `T0+K0`):** `{numbers['blind_seed_8_winner']:.4f}` vs `{numbers['blind_seed_8_t0_k0']:.4f}` (`{numbers['blind_seed_8']['winner_diff']:+.4f}`).",
        "",
        "## 1. `1.12:1` Zero-Retrain Inference-Manager Knockout & NatParam + Napkin (`T0`, `51..60`)",
        "",
        "| Config | `Val Comp` | `Test Comp` | `p vs K0` | `S1` | `S2` | `S3_ctx` | `S4_q` | `BlipFPR` | `ECE_all` |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for cfg in records[0]["stage_1_12_1"]:
        s = summary_112_1[cfg]
        p_str = "—" if cfg == "K0" else f"`{s['vs_baseline']['p_two_sided']:.5f}` (`{s['vs_baseline']['mean_diff']:+.4f}`)"
        md.append(
            f"| `{cfg}` | {_pm(s['val_composite'])} | {_pm(s['test_composite'])} | {p_str} | "
            f"{_pm(s['slices']['S1_all'])} | {_pm(s['slices']['S2_all'])} | {_pm(s['slices']['S3_contextual'])} | "
            f"{_pm(s['slices']['S4_pytrace_query'])} | {_pm(s['xray']['blip_false_reset_rate'])} | {_pm(s['xray']['ece_overall'])} |"
        )

    md.extend([
        "",
        "## 2. `1.12:2` Core Motion & Strict `O(1)` Streaming Tournament (`6 x 3`, `51..60`)",
        "",
        f"- **Streaming vs Buffered (`T1 - T0` under `K0`):** `{numbers['streaming_vs_buffered_gap']['mean']:+.4f} ± {numbers['streaming_vs_buffered_gap']['std']:.4f}`",
        "- **`O(1)` State Bytes Invariant (`T=12 == T=48`):** "
        + ", ".join(f"`{t}`={state_bytes_audit[t]['state_bytes_T12']}B" for t in ("T1", "T2", "T3", "T3b", "T4")),
        "",
        "| Trunk + Mgr | `Val Comp` | `Test Comp` | `p vs T0+K0` | `S1` | `S2_all` | `S2_irrev` | `S3_ctx` | `S4_q` | `ECE_all` |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for t_n in TRUNK_ORDER:
        for m_n in MGR_ORDER_112_2:
            s = summary_112_2[t_n][m_n]
            p_str = "—" if (t_n == "T0" and m_n == "K0") else f"`{s['vs_baseline']['p_two_sided']:.5f}` (`{s['vs_baseline']['mean_diff']:+.4f}`)"
            md.append(
                f"| `{t_n}+{m_n}` | {_pm(s['val_composite'])} | {_pm(s['test_composite'])} | {p_str} | "
                f"{_pm(s['slices']['S1_all'])} | {_pm(s['slices']['S2_all'])} | {_pm(s['slices']['S2_irreversible'])} | "
                f"{_pm(s['slices']['S3_contextual'])} | {_pm(s['slices']['S4_pytrace_query'])} | {_pm(s['xray']['ece_overall'])} |"
            )

    md.extend([
        "",
        "## 3. Extra `1.12:2` Trunk Probes (`51..60`)",
        "",
        "| Trunk | `involution_step1_grad_norm` | `torus_alpha_frac` | `root_alpha_frac` | `irreversible_fsm_acc (N7)` |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for t_n in TRUNK_ORDER:
        ep = extra_probes[t_n]
        md.append(
            f"| `{t_n}` | {_pm(ep['involution_step1_grad_norm'])} | {_pm(ep['torus_alpha_frac'])} | "
            f"{_pm(ep['root_alpha_frac'])} | {_pm(ep['irreversible_fsm_acc'])} |"
        )

    VERDICT_PATH.write_text("\n".join(md) + "\n")
    return numbers


def run_pool(workers: int = 4, device: str = "cuda:0") -> dict[str, Any]:
    gates = load_gates()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    jobs = [(int(s), False, device) for s in gates["seeds"]] + [(int(gates["repeat_seed"]), True, device), (int(gates["blind_seed"]), False, device)]
    t0 = time.perf_counter()
    ctx = mp.get_context("spawn")
    results = []
    with ProcessPoolExecutor(max_workers=int(workers), mp_context=ctx) as ex:
        for out in ex.map(_pool_worker, jobs):
            print(json.dumps({"pool_done": out}), flush=True)
            results.append(out)
    wall = float(time.perf_counter() - t0)
    (DATA_DIR / "pool_meta.json").write_text(json.dumps({"wall_clock_seconds": wall, "results": results}, indent=2) + "\n")
    return {"pool_wall_seconds": wall, "numbers": aggregate_and_judge(gates)}


def _worker_1_12_4(args: tuple[int, bool, str]) -> dict[str, Any]:
    seed, repeat, device = args
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = "1"
    os.environ["PYTHONHASHSEED"] = "0"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

    from imm_v1_12_tournament.prose_1_12_4 import run_seed_1_12_4

    res = run_seed_1_12_4(seed=seed, repeat=repeat, device_str=device)
    VERIFY_112_4_DIR.mkdir(parents=True, exist_ok=True)
    suf = "_repeat" if repeat else ""
    out_p = VERIFY_112_4_DIR / f"seed_{int(seed)}{suf}.json"
    out_p.write_text(json.dumps(res, indent=2) + "\n")
    return {
        "seed": int(seed),
        "repeat": bool(repeat),
        "wall_clock_s": res["wall_clock_s"],
        "t4n7_p1_acc": res["tasks_p1_p2"]["1.12-Qwen3-T4N7-Hybrid"]["p1"]["text_acc"],
        "t4n7_p2_acc": res["tasks_p1_p2"]["1.12-Qwen3-T4N7-Hybrid"]["p2"]["text_acc"],
        "p3_held_acc": res["task_p3_propara"]["held_acc"],
        "p3_mdl_auroc": res["task_p3_propara"]["mdl_auroc"],
    }


def run_smoke_1_12_4(device: str = "cuda:0") -> dict[str, Any]:
    """Run ONLY seed=209 smoke check for Stage 1.12:4 and save to public/data/v1_12_4_prose_verify/seed_209_smoke.json."""
    from imm_v1_12_tournament.prose_1_12_4 import run_seed_1_12_4

    gates = load_gates()
    s = int(gates["smoke_seed"])
    res = run_seed_1_12_4(seed=s, repeat=False, device_str=device)
    VERIFY_112_4_DIR.mkdir(parents=True, exist_ok=True)
    out_p = VERIFY_112_4_DIR / f"seed_{s}_smoke.json"
    out_p.write_text(json.dumps(res, indent=2) + "\n")
    return {
        "smoke_seed": s,
        "out_path": str(out_p),
        "wall_clock_s": res["wall_clock_s"],
        "t4n7_params": res["tasks_p1_p2"]["1.12-Qwen3-T4N7-Hybrid"]["params"],
        "p3_params": res["task_p3_propara"]["params"],
        "o1_state_bytes_per_entity": res["tasks_p1_p2"]["1.12-Qwen3-T4N7-Hybrid"]["o1_state_bytes_per_entity"],
        "t4n7_p1": res["tasks_p1_p2"]["1.12-Qwen3-T4N7-Hybrid"]["p1"],
        "t4n7_p2": res["tasks_p1_p2"]["1.12-Qwen3-T4N7-Hybrid"]["p2"],
        "p3": res["task_p3_propara"],
        "xray_diagnostics": res["xray_diagnostics"],
    }


def run_1_12_4_promotion_hook(device: str = "cuda:0", workers: int = 1) -> dict[str, Any]:
    """CLI hook for Phase 3 (`--run-1-12-4`): inspect 1.12:3 decision and run 12-seed 1.12:4 verification if triggered."""
    if not NUMBERS_PATH.exists():
        return {"status": "NO_POOL_RESULTS", "detail": f"Run 1.12 pool before --run-1-12-4 ({NUMBERS_PATH} missing)"}
    numbers = json.loads(NUMBERS_PATH.read_text())
    verdict = numbers["stage_1_12_3_verdict"]
    if verdict["decision"] != "PROMOTE_CANDIDATE":
        return {
            "status": verdict["decision"],
            "val_selected": verdict["val_selected"],
            "held_test_comparison": verdict["held_test_comparison"],
            "device": device,
            "public_beat_claim": False,
            "is_general_model": False,
        }

    from imm_v1_12_tournament.prose_1_12_4 import aggregate_and_judge_1_12_4

    gates = load_gates()
    seeds = [int(s) for s in gates["seeds"]]
    VERIFY_112_4_DIR.mkdir(parents=True, exist_ok=True)
    jobs = [(int(s), False, device) for s in seeds] + [
        (int(gates["repeat_seed"]), True, device),
        (int(gates["blind_seed"]), False, device),
    ]
    t0 = time.perf_counter()
    ctx = mp.get_context("spawn")
    results = []
    with ProcessPoolExecutor(max_workers=int(workers), mp_context=ctx) as ex:
        for out in ex.map(_worker_1_12_4, jobs):
            print(json.dumps({"pool_1_12_4_done": out}), flush=True)
            results.append(out)
    wall = float(time.perf_counter() - t0)
    (VERIFY_112_4_DIR / "pool_meta.json").write_text(json.dumps({"wall_clock_seconds": wall, "workers": int(workers), "results": results}, indent=2) + "\n")
    summary = aggregate_and_judge_1_12_4(
        verify_dir=VERIFY_112_4_DIR,
        docs_dir=DOCS_DIR,
        seeds=seeds,
        repeat_seed=int(gates["repeat_seed"]),
        blind_seed=int(gates["blind_seed"]),
        pool_wall_seconds=wall,
    )
    return {
        "status": "PROMOTE_CANDIDATE_VERIFIED_1_12_4",
        "pool_wall_seconds": wall,
        "numbers": summary,
        "public_beat_claim": False,
        "is_general_model": False,
    }
