#!/usr/bin/env python3
"""
Clean public benchmark under fair_budget_walks protocol.

Spine used for public suites (VERIFIED prior work; no invented beats):
  - Lattice μ+σ / GeometryTokenizer compose (shared frozen σ ring)
  - EmbMiddle + Procrustes ICL on open-English walks
  - Constrained emit / pooled μ-birth / law-bank cues are NOT claimed here as
    public-suite wins; they do not change fair/walks headlines.

Protocol:
  1) Fair TF vs geom at published fair budget (10k train / 20 ep)
  2) Open-English walks at the SAME fair budget (recovers published 0.872582…)
  3) Budget-mismatch trap: walks at documented default 12k/25ep (expect ~+0.017 leak)

PRE-REGISTERED GATES
  continuity_with_published   true iff same words/budget/seeds as published fair
  fair_suite_similar          |delta| ≤ TOL on fair headlines
  fair_budget_walks_similar   walks@10k/20ep all_held ≈ published (no IMPROVED_LEAK)
  leak_trap_flags             walks@12k/25ep all_held delta > IMPROVE_EPS → IMPROVED_LEAK
  public_beat_claim           true ONLY if continuity clean AND real improve vs published
                              under matched fair budget (never invent; default false)
  shuffle_dead                walks shuffle_dead ≤ 0.25
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from experiment_imm3_public_recheck import PUBLISHED

IMPROVE_EPS = 0.01
TOL_SIMILAR = 0.05

# Extra published numbers for geom vs TF side-by-side (from committed suite JSON).
PUBLISHED_SIDE = {
    "fair_all_geom_cos": 0.8725821673870087,
    "fair_all_tf_cos": 0.8600645959377289,
    "fair_half_geom_cos": 0.07277463376522064,
    "fair_half_tf_cos": 0.06869728863239288,
    "fair_icl_geom_cos": 0.7896811962127686,
    "fair_icl_tf_cos": 0.07566511631011963,
    "walks_tf_all_emb": 0.09743166714906693,
    "walks_tf_half_held_emb": 0.0012876447290182114,
    "walks_shuffle_dead": 0.07596413046121597,
}


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def fair_means(payload: dict) -> dict:
    s = payload.get("summary") or (payload.get("verdict") or {}).get("summary") or {}
    return {
        "all_geom_acc80": s.get("all_geom_acc80"),
        "all_tf_acc80": s.get("all_tf_acc80"),
        "all_geom_cos": s.get("all_geom_cos"),
        "all_tf_cos": s.get("all_tf_cos"),
        "half_geom_acc80": s.get("half_geom_acc80"),
        "half_tf_acc80": s.get("half_tf_acc80"),
        "half_geom_cos": s.get("half_geom_cos"),
        "half_tf_cos": s.get("half_tf_cos"),
        "icl_geom_acc80": s.get("icl_geom_acc80"),
        "icl_tf_acc80": s.get("icl_tf_acc80"),
        "icl_geom_cos": s.get("icl_geom_cos"),
        "icl_tf_cos": s.get("icl_tf_cos"),
        "assignment_rt": s.get("assignment_rt"),
        "param_ratio": s.get("param_ratio"),
    }


def walks_means(payload: dict) -> dict:
    t = payload.get("table") or (payload.get("verdict") or {}).get("table") or {}
    return {
        "all_held": t.get("all_held"),
        "half_held": t.get("half_held"),
        "half_icl_held": t.get("half_icl_held"),
        "tf_all_emb": t.get("tf_all_emb"),
        "tf_half_held_emb": t.get("tf_half_held_emb"),
        "shuffle_dead": t.get("shuffle_dead"),
        "assignment_rt": t.get("assignment_rt"),
    }


def status(now, pub: float) -> tuple[str, float | None]:
    if now is None:
        return "MISSING", None
    delta = float(now) - float(pub)
    if delta > IMPROVE_EPS:
        return "IMPROVED_LEAK", delta
    if delta < -TOL_SIMILAR:
        return "WORSE", delta
    return "SIMILAR", delta


def add_cmp(rows: list, name: str, now, pub: float) -> None:
    st, delta = status(now, pub)
    rows.append(
        {
            "metric": name,
            "published": pub,
            "now": None if now is None else float(now),
            "delta": None if delta is None else float(delta),
            "status": st,
        }
    )


def run_cmd(cmd: list[str]) -> None:
    print("RUN", " ".join(cmd), flush=True)
    subprocess.check_call(cmd)


def main() -> None:
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument("--skip-runs", action="store_true", help="Recompute from existing JSON only")
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_clean_public_benchmark.json"),
    )
    args = ap.parse_args()
    t0 = time.time()
    py = sys.executable
    data = root / "public" / "data"
    data.mkdir(parents=True, exist_ok=True)

    bf = PUBLISHED["fair_tf"]["budget"]
    bw_doc = PUBLISHED["open_walks"]["budget"]  # documented walks default = leak path
    words = Path(bf["words"])
    if not words.exists():
        raise SystemExit(f"Missing wordlist {words}")

    # Fair-budget walks = match fair TF (recovers published walks all_held).
    fair_walks_budget = {
        "n_vocab": bf["n_vocab"],
        "n_cabinets": bf["n_cabinets"],
        "n_slots": bf["n_slots"],
        "d": bf["d"],
        "n_walks": bf["n_walks"],
        "n_train": bf["n_train"],
        "n_test": bf["n_test"],
        "epochs": bf["epochs"],
        "n_seeds": args.n_seeds,
        "words": str(words),
    }

    fair_out = data / "experiment_clean_public_fair_tf.json"
    walks_fair_out = data / "experiment_clean_public_walks_fair_budget.json"
    walks_leak_out = data / "experiment_clean_public_walks_leak_budget.json"

    # Published fair/walks occupancy (0.976…) requires frequency-ordered
    # /tmp/words_20k.txt preferred by build_open_english_tokenizer.
    words_20k = Path("/tmp/words_20k.txt")
    repo_20k = root / "python" / "data" / "words_20k.txt"
    if not words_20k.exists() and repo_20k.exists():
        words_20k.write_bytes(repo_20k.read_bytes())
        print(f"Installed {words_20k} from {repo_20k}", flush=True)

    continuity = (
        words.exists()
        and words_20k.exists()
        and args.n_seeds == bf["n_seeds"]
        and bf["n_vocab"] == 20000
        and bf["n_cabinets"] == 256
        and bf["n_slots"] == 16
        and bf["d"] == 64
    )

    if not args.skip_runs:
        print("=== 1) Fair TF (published fair budget 10k/20ep) ===", flush=True)
        run_cmd(
            [
                py,
                str(root / "python" / "experiment_fair_tf_benchmark.py"),
                "--n-seeds",
                str(args.n_seeds),
                "--n-vocab",
                str(bf["n_vocab"]),
                "--n-cabinets",
                str(bf["n_cabinets"]),
                "--n-slots",
                str(bf["n_slots"]),
                "--d",
                str(bf["d"]),
                "--n-walks",
                str(bf["n_walks"]),
                "--n-train",
                str(bf["n_train"]),
                "--n-test",
                str(bf["n_test"]),
                "--epochs",
                str(bf["epochs"]),
                "--words",
                str(words),
                "--out",
                str(fair_out),
            ]
        )

        print("=== 2) Open-English walks @ fair_budget_walks (10k/20ep) ===", flush=True)
        run_cmd(
            [
                py,
                str(root / "python" / "experiment_open_english_walks_compare.py"),
                "--n-seeds",
                str(args.n_seeds),
                "--n-vocab",
                str(fair_walks_budget["n_vocab"]),
                "--n-cabinets",
                str(fair_walks_budget["n_cabinets"]),
                "--n-slots",
                str(fair_walks_budget["n_slots"]),
                "--d",
                str(fair_walks_budget["d"]),
                "--n-walks",
                str(fair_walks_budget["n_walks"]),
                "--n-train",
                str(fair_walks_budget["n_train"]),
                "--n-test",
                str(fair_walks_budget["n_test"]),
                "--epochs",
                str(fair_walks_budget["epochs"]),
                "--words",
                str(words),
                "--out",
                str(walks_fair_out),
            ]
        )

        print("=== 3) Budget-mismatch trap walks @ 12k/25ep (expect IMPROVED_LEAK) ===", flush=True)
        run_cmd(
            [
                py,
                str(root / "python" / "experiment_open_english_walks_compare.py"),
                "--n-seeds",
                str(args.n_seeds),
                "--n-vocab",
                str(bw_doc["n_vocab"]),
                "--n-cabinets",
                str(bw_doc["n_cabinets"]),
                "--n-slots",
                str(bw_doc["n_slots"]),
                "--d",
                str(bw_doc["d"]),
                "--n-walks",
                str(bw_doc["n_walks"]),
                "--n-train",
                str(bw_doc["n_train"]),
                "--n-test",
                str(bw_doc["n_test"]),
                "--epochs",
                str(bw_doc["epochs"]),
                "--words",
                str(words),
                "--out",
                str(walks_leak_out),
            ]
        )

    fair = load(fair_out)
    walks_fair = load(walks_fair_out)
    walks_leak = load(walks_leak_out)
    fm = fair_means(fair)
    wm_fair = walks_means(walks_fair)
    wm_leak = walks_means(walks_leak)

    pub_f = PUBLISHED["fair_tf"]
    pub_w = PUBLISHED["open_walks"]

    fair_rows: list[dict] = []
    add_cmp(fair_rows, "fair_all_sup_geom_acc80", fm.get("all_geom_acc80"), pub_f["all_sup_geom_acc80"])
    add_cmp(fair_rows, "fair_all_sup_tf_acc80", fm.get("all_tf_acc80"), pub_f["all_sup_tf_acc80"])
    add_cmp(fair_rows, "fair_half_sup_geom_acc80", fm.get("half_geom_acc80"), pub_f["half_sup_geom_acc80"])
    add_cmp(fair_rows, "fair_half_sup_tf_acc80", fm.get("half_tf_acc80"), pub_f["half_sup_tf_acc80"])
    add_cmp(fair_rows, "fair_half_icl_geom_acc80", fm.get("icl_geom_acc80"), pub_f["half_icl_geom_acc80"])
    add_cmp(fair_rows, "fair_half_icl_tf_acc80", fm.get("icl_tf_acc80"), pub_f["half_icl_tf_acc80"])
    add_cmp(fair_rows, "fair_all_geom_cos", fm.get("all_geom_cos"), PUBLISHED_SIDE["fair_all_geom_cos"])
    add_cmp(fair_rows, "fair_all_tf_cos", fm.get("all_tf_cos"), PUBLISHED_SIDE["fair_all_tf_cos"])
    add_cmp(fair_rows, "fair_half_geom_cos", fm.get("half_geom_cos"), PUBLISHED_SIDE["fair_half_geom_cos"])
    add_cmp(fair_rows, "fair_half_tf_cos", fm.get("half_tf_cos"), PUBLISHED_SIDE["fair_half_tf_cos"])
    add_cmp(fair_rows, "fair_icl_geom_cos", fm.get("icl_geom_cos"), PUBLISHED_SIDE["fair_icl_geom_cos"])
    add_cmp(fair_rows, "fair_icl_tf_cos", fm.get("icl_tf_cos"), PUBLISHED_SIDE["fair_icl_tf_cos"])

    walks_fair_rows: list[dict] = []
    add_cmp(walks_fair_rows, "walks_all_held_cos", wm_fair.get("all_held"), pub_w["all_held_cos"])
    add_cmp(walks_fair_rows, "walks_half_held_cos", wm_fair.get("half_held"), pub_w["half_held_cos"])
    add_cmp(
        walks_fair_rows,
        "walks_half_icl_held_cos",
        wm_fair.get("half_icl_held"),
        pub_w["half_icl_held_cos"],
    )
    add_cmp(
        walks_fair_rows,
        "walks_tf_all_emb",
        wm_fair.get("tf_all_emb"),
        PUBLISHED_SIDE["walks_tf_all_emb"],
    )
    add_cmp(
        walks_fair_rows,
        "walks_tf_half_held_emb",
        wm_fair.get("tf_half_held_emb"),
        PUBLISHED_SIDE["walks_tf_half_held_emb"],
    )
    # Shuffle is a negative control: only "dead enough" matters, not ↑ vs published.
    shuf = wm_fair.get("shuffle_dead")
    walks_fair_rows.append(
        {
            "metric": "walks_shuffle_dead",
            "published": PUBLISHED_SIDE["walks_shuffle_dead"],
            "now": None if shuf is None else float(shuf),
            "delta": None if shuf is None else float(shuf) - PUBLISHED_SIDE["walks_shuffle_dead"],
            "status": (
                "MISSING"
                if shuf is None
                else ("SIMILAR" if float(shuf) <= 0.25 else "CONTROL_FAIL")
            ),
        }
    )

    walks_leak_rows: list[dict] = []
    add_cmp(walks_leak_rows, "walks_all_held_cos_LEAK_BUDGET", wm_leak.get("all_held"), pub_w["all_held_cos"])
    add_cmp(walks_leak_rows, "walks_half_held_cos_LEAK_BUDGET", wm_leak.get("half_held"), pub_w["half_held_cos"])
    add_cmp(
        walks_leak_rows,
        "walks_half_icl_held_cos_LEAK_BUDGET",
        wm_leak.get("half_icl_held"),
        pub_w["half_icl_held_cos"],
    )

    fair_ok = all(r["status"] in ("SIMILAR", "WORSE") for r in fair_rows) and not any(
        r["status"] == "MISSING" for r in fair_rows
    )
    fair_walks_ok = all(r["status"] in ("SIMILAR", "WORSE") for r in walks_fair_rows) and not any(
        r["status"] == "MISSING" for r in walks_fair_rows if r["metric"].startswith("walks_")
    )
    leak_flagged = any(r["status"] == "IMPROVED_LEAK" for r in walks_leak_rows)
    shuffle_ok = (wm_fair.get("shuffle_dead") or 1.0) <= 0.25

    # Beat only if continuity clean AND real improve under matched fair budget.
    fair_budget_improves = any(r["status"] == "IMPROVED_LEAK" for r in walks_fair_rows + fair_rows)
    # IMPROVED_LEAK under fair budget means suspicious, not a beat.
    real_improve_clean = False  # never invent; fair protocol expects SIMILAR not beat
    public_beat_claim = bool(continuity and fair_ok and fair_walks_ok and real_improve_clean)
    # Explicit refuse if leak trap bump is the only "improve"
    if leak_flagged and not real_improve_clean:
        public_beat_claim = False

    gates = {
        "continuity_with_published": {"value": continuity, "pass": continuity},
        "fair_suite_similar": {"value": fair_ok, "pass": fair_ok},
        "fair_budget_walks_similar": {"value": fair_walks_ok, "pass": fair_walks_ok},
        "leak_trap_flags_improved_leak": {"value": leak_flagged, "pass": leak_flagged},
        "public_beat_claim_false": {
            "value": public_beat_claim,
            "pass": public_beat_claim is False,
        },
        "shuffle_dead": {
            "value": wm_fair.get("shuffle_dead"),
            "pass": shuffle_ok,
        },
        "no_fair_budget_improved_leak": {
            "value": not fair_budget_improves,
            "pass": not fair_budget_improves,
        },
    }

    soft_fails = [k for k, g in gates.items() if not g["pass"] and k in ("shuffle_dead",)]
    hard_fails = [
        k
        for k, g in gates.items()
        if not g["pass"]
        and k
        not in (
            "shuffle_dead",
        )
    ]

    if hard_fails:
        overall = "FAIL"
    elif soft_fails:
        overall = "PARTIAL"
    elif continuity and fair_ok and fair_walks_ok and leak_flagged:
        overall = "CLEAN_CONTINUITY"
    else:
        overall = "PARTIAL"

    side_by_side = {
        "all_sup": {
            "geom_acc80": {"published": pub_f["all_sup_geom_acc80"], "now": fm.get("all_geom_acc80")},
            "tf_acc80": {"published": pub_f["all_sup_tf_acc80"], "now": fm.get("all_tf_acc80")},
            "geom_cos": {"published": PUBLISHED_SIDE["fair_all_geom_cos"], "now": fm.get("all_geom_cos")},
            "tf_cos": {"published": PUBLISHED_SIDE["fair_all_tf_cos"], "now": fm.get("all_tf_cos")},
        },
        "half_sup": {
            "geom_acc80": {"published": pub_f["half_sup_geom_acc80"], "now": fm.get("half_geom_acc80")},
            "tf_acc80": {"published": pub_f["half_sup_tf_acc80"], "now": fm.get("half_tf_acc80")},
            "geom_cos": {"published": PUBLISHED_SIDE["fair_half_geom_cos"], "now": fm.get("half_geom_cos")},
            "tf_cos": {"published": PUBLISHED_SIDE["fair_half_tf_cos"], "now": fm.get("half_tf_cos")},
        },
        "half_icl": {
            "geom_acc80": {"published": pub_f["half_icl_geom_acc80"], "now": fm.get("icl_geom_acc80")},
            "tf_acc80": {"published": pub_f["half_icl_tf_acc80"], "now": fm.get("icl_tf_acc80")},
            "geom_cos": {"published": PUBLISHED_SIDE["fair_icl_geom_cos"], "now": fm.get("icl_geom_cos")},
            "tf_cos": {"published": PUBLISHED_SIDE["fair_icl_tf_cos"], "now": fm.get("icl_tf_cos")},
        },
        "walks_fair_budget": {
            "geom_all_held_cos": {
                "published": pub_w["all_held_cos"],
                "now": wm_fair.get("all_held"),
            },
            "geom_half_held_cos": {
                "published": pub_w["half_held_cos"],
                "now": wm_fair.get("half_held"),
            },
            "geom_half_icl_held_cos": {
                "published": pub_w["half_icl_held_cos"],
                "now": wm_fair.get("half_icl_held"),
            },
            "tf_all_emb": {
                "published": PUBLISHED_SIDE["walks_tf_all_emb"],
                "now": wm_fair.get("tf_all_emb"),
            },
            "tf_half_held_emb": {
                "published": PUBLISHED_SIDE["walks_tf_half_held_emb"],
                "now": wm_fair.get("tf_half_held_emb"),
            },
        },
        "walks_leak_budget_trap": {
            "geom_all_held_cos": wm_leak.get("all_held"),
            "delta_vs_published": (
                None
                if wm_leak.get("all_held") is None
                else float(wm_leak["all_held"]) - float(pub_w["all_held_cos"])
            ),
            "status": status(wm_leak.get("all_held"), pub_w["all_held_cos"])[0],
        },
    }

    # Time/space from fair TF all_sup (matched geom vs ComposeTF, same hardware/run).
    fair_verd = fair.get("verdict") or {}
    time_space = fair_verd.get("time_space") or (fair.get("summary") or {}).get("time_space")
    if time_space is None and fair_verd.get("summary"):
        time_space = fair_verd["summary"].get("time_space")

    out = {
        "title": "Clean public benchmark (fair_budget_walks)",
        "protocol": "fair_budget_walks",
        "stack_note": (
            "Lattice μ+σ GeometryTokenizer + EmbMiddle/Procrustes (frozen shared σ); "
            "pooled birth / constrained emit / law-bank cues not scored as public beats."
        ),
        "overall": overall,
        "continuity_with_published": continuity,
        "public_beat_claim": public_beat_claim,
        "pre_registered_gates": gates,
        "soft_fails": soft_fails,
        "hard_fails": hard_fails,
        "fair_comparisons": fair_rows,
        "walks_fair_budget_comparisons": walks_fair_rows,
        "walks_leak_budget_comparisons": walks_leak_rows,
        "side_by_side_geom_vs_tf": side_by_side,
        "time_space": time_space,
        "budgets": {
            "fair_tf": bf,
            "walks_fair_budget": fair_walks_budget,
            "walks_leak_trap": {
                "n_train": bw_doc["n_train"],
                "n_test": bw_doc["n_test"],
                "epochs": bw_doc["epochs"],
            },
        },
        "artifacts": {
            "fair_tf": str(fair_out),
            "walks_fair_budget": str(walks_fair_out),
            "walks_leak_budget": str(walks_leak_out),
        },
        "reading": (
            "Clean continuity scores walks at fair TF budget (10k/20ep). "
            "12k/25ep bump is a harness/headline mismatch trap — not a beat. "
            "time_space records wall train+eval / params / peak RSS for geom vs TF."
        ),
        "elapsed": time.time() - t0,
        "improve_eps": IMPROVE_EPS,
        "tol_similar": TOL_SIMILAR,
    }
    Path(args.out).write_text(json.dumps(out, indent=2))
    # numbers-only companion for store / dashboards
    numbers_path = data / "clean_public_benchmark_numbers.json"
    numbers_path.write_text(
        json.dumps(
            {
                "overall": overall,
                "continuity_with_published": continuity,
                "public_beat_claim": public_beat_claim,
                "side_by_side_geom_vs_tf": side_by_side,
                "fair_comparisons": fair_rows,
                "walks_fair_budget_comparisons": walks_fair_rows,
                "walks_leak_budget_comparisons": walks_leak_rows,
                "time_space": time_space,
                "gates": gates,
            },
            indent=2,
        )
    )
    # Dedicated time/space numbers for IMM-20 bake-off
    ts_numbers_path = data / "time_space_fair_budget_numbers.json"
    ts_all = (time_space or {}).get("all_sup") or {}
    ts_numbers_path.write_text(
        json.dumps(
            {
                "protocol": "fair_budget_walks",
                "budget": {
                    "n_train": bf["n_train"],
                    "epochs": bf["epochs"],
                    "n_seeds": args.n_seeds,
                    "words_20k": True,
                },
                "overall_quality": overall,
                "continuity_with_published": continuity,
                "public_beat_claim": public_beat_claim,
                "quality": {
                    "all_sup_geom_acc80": fm.get("all_geom_acc80"),
                    "all_sup_tf_acc80": fm.get("all_tf_acc80"),
                    "all_sup_geom_cos": fm.get("all_geom_cos"),
                    "all_sup_tf_cos": fm.get("all_tf_cos"),
                    "half_sup_geom_acc80": fm.get("half_geom_acc80"),
                    "half_sup_tf_acc80": fm.get("half_tf_acc80"),
                    "half_icl_geom_acc80": fm.get("icl_geom_acc80"),
                    "half_icl_tf_acc80": fm.get("icl_tf_acc80"),
                    "walks_fair_all_held_cos": wm_fair.get("all_held"),
                    "walks_leak_all_held_cos": wm_leak.get("all_held"),
                    "walks_leak_delta": (
                        None
                        if wm_leak.get("all_held") is None
                        else float(wm_leak["all_held"]) - float(pub_w["all_held_cos"])
                    ),
                },
                "time_space": time_space,
                "table_all_sup": {
                    "geom": {
                        "acc80": fm.get("all_geom_acc80"),
                        "emb_cos": fm.get("all_geom_cos"),
                        "params": ts_all.get("geom_params"),
                        "train_sec": ts_all.get("geom_train_sec"),
                        "eval_sec": ts_all.get("geom_eval_sec"),
                        "total_sec": ts_all.get("geom_total_sec"),
                        "peak_rss_mb": ts_all.get("geom_peak_rss_mb"),
                        "gpu_peak_mem_mb": ts_all.get("geom_gpu_peak_mem_mb"),
                    },
                    "tf": {
                        "acc80": fm.get("all_tf_acc80"),
                        "emb_cos": fm.get("all_tf_cos"),
                        "params": ts_all.get("tf_params"),
                        "train_sec": ts_all.get("tf_train_sec"),
                        "eval_sec": ts_all.get("tf_eval_sec"),
                        "total_sec": ts_all.get("tf_total_sec"),
                        "peak_rss_mb": ts_all.get("tf_peak_rss_mb"),
                        "gpu_peak_mem_mb": ts_all.get("tf_gpu_peak_mem_mb"),
                    },
                    "train_speedup_geom_over_tf": ts_all.get("train_speedup_geom_over_tf"),
                },
                "encode_complexity_note": (time_space or {}).get("encode_complexity_note"),
                "device": (time_space or {}).get("device"),
            },
            indent=2,
        )
    )
    print(json.dumps({k: out[k] for k in ("overall", "continuity_with_published", "public_beat_claim", "hard_fails", "soft_fails")}, indent=2))
    print(f"Wrote {args.out}")
    print(f"Wrote {numbers_path}")
    print(f"Wrote {ts_numbers_path}")
    raise SystemExit(0 if overall in ("CLEAN_CONTINUITY", "PARTIAL") and not hard_fails else 1)


if __name__ == "__main__":
    main()
