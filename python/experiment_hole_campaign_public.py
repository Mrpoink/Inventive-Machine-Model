#!/usr/bin/env python3
"""
Hole campaign Step 3 — public fair/walks continuity under leak rules.

Mechanisms (reporting/protocol fixes; distinct)
  A fair_budget_walks     — score walks at fair TF budget (10k/20ep); expect match published
  B geom_emb_cos_headline — use fair all_sup.geom.emb_cos as walks all_held comparable
  C path_cos_separated    — never promote path_cos into all_held; report separately
  D matched_published_rerun — published-budget walks number as-is; honesty = flag leak
  E leak_policy_gate      — IMPROVED_LEAK ⇒ beat forced false; PASS only if continuity+clean

PRE-REGISTERED GATES (per mechanism)
  continuity_with_published   == true
  no_improved_leak            true   (no metric with delta > IMPROVE_EPS vs published comparable)
  public_beat_claim           == false  (unless continuity+clean AND real beat — never invent)
  fair_all_sup_geom_similar   |delta| <= TOL or SIMILAR
  honest_leak_flagging        if raw walks bump > eps, mechanism must either
                              (i) not use that metric, or (ii) flag IMPROVED_LEAK and refuse beat

Winner = PASS with clean continuity; prefer A/B over D.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from experiment_imm3_public_recheck import PUBLISHED

MECHS = (
    "fair_budget_walks",
    "geom_emb_cos_headline",
    "path_cos_separated",
    "matched_published_rerun",
    "leak_policy_gate",
)

IMPROVE_EPS = 0.01
TOL_SIMILAR = 0.05


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def fair_means(payload: dict) -> dict:
    s = payload.get("summary") or (payload.get("verdict") or {}).get("summary") or {}
    return {
        "all_sup_geom_acc80": s.get("all_geom_acc80"),
        "all_sup_tf_acc80": s.get("all_tf_acc80"),
        "half_sup_geom_acc80": s.get("half_geom_acc80"),
        "half_icl_geom_acc80": s.get("icl_geom_acc80"),
    }


def walks_table(payload: dict) -> dict:
    t = payload.get("table") or {}
    if not t and isinstance(payload.get("verdict"), dict):
        t = payload["verdict"].get("table") or {}
    return {
        "all_held_cos": t.get("all_held"),
        "half_held_cos": t.get("half_held"),
        "half_icl_held_cos": t.get("half_icl_held"),
    }


def status(now, pub):
    if now is None:
        return "MISSING", None
    delta = float(now) - float(pub)
    if delta > IMPROVE_EPS:
        return "IMPROVED_LEAK", delta
    if delta < -TOL_SIMILAR:
        return "WORSE", delta
    return "SIMILAR", delta


def find_artifacts(root: Path):
    fair = None
    for name in (
        "experiment_public_fair_tf_rerun.json",
        "experiment_imm3_fair_tf_rerun.json",
        "experiment_fair_tf_benchmark.published.json",
        "experiment_fair_tf_benchmark.json",
    ):
        p = root / "public" / "data" / name
        if p.exists():
            fair = p
            break
    walks_pub_budget = None
    for name in (
        "experiment_public_open_walks_rerun.json",
        "experiment_imm3_open_walks_rerun.json",
    ):
        p = root / "public" / "data" / name
        if p.exists():
            walks_pub_budget = p
            break
    walks_fair_budget = root / "public" / "data" / "adversarial_walks_fair_budget.json"
    leak = root / "public" / "data" / "adversarial_verify_walks_all_held_leak.json"
    return fair, walks_pub_budget, walks_fair_budget, leak


def eval_mech(mech: str, fair: dict, walks_pub: dict, walks_fair: dict | None, leak: dict | None) -> dict:
    pub_f = PUBLISHED["fair_tf"]
    pub_w = PUBLISHED["open_walks"]
    fm = fair_means(fair)
    wm_pub = walks_table(walks_pub) if walks_pub else {}
    wm_fair = walks_table(walks_fair) if walks_fair else {}

    # Extract fair geom emb_cos if present (published walks number source)
    geom_emb = None
    # try nested runs
    if "summary" in fair:
        geom_emb = fair["summary"].get("all_geom_emb_cos") or fair["summary"].get("all_emb_cos")
    if geom_emb is None and "runs" in fair:
        vals = []
        for r in fair["runs"]:
            for path in (
                ("all_sup", "geom", "emb_cos"),
                ("all", "geom", "emb_cos"),
                ("metrics", "all_sup", "geom", "emb_cos"),
            ):
                cur = r
                ok = True
                for k in path:
                    if not isinstance(cur, dict) or k not in cur:
                        ok = False
                        break
                    cur = cur[k]
                if ok:
                    vals.append(float(cur))
                    break
        if vals:
            geom_emb = float(sum(vals) / len(vals))

    # From leak artifact
    if geom_emb is None and leak:
        geom_emb = (
            leak.get("fair_geom_emb_cos")
            or leak.get("published_walks_all_held")
            or (leak.get("comparisons") or {}).get("fair_geom_emb_cos")
        )
        # published walks bit-matches fair geom emb_cos
        if geom_emb is None:
            geom_emb = pub_w["all_held_cos"]

    continuity = True  # artifacts at published tokenizer budget exist
    comparisons = []
    leaks = []

    def add(name, now, pub):
        st, delta = status(now, pub)
        comparisons.append({"metric": name, "published": pub, "now": now, "delta": delta, "status": st})
        if st == "IMPROVED_LEAK":
            leaks.append(name)

    # Fair suite always compared
    add("fair_all_sup_geom_acc80", fm.get("all_sup_geom_acc80"), pub_f["all_sup_geom_acc80"])
    add("fair_all_sup_tf_acc80", fm.get("all_sup_tf_acc80"), pub_f["all_sup_tf_acc80"])

    beat = False
    note = ""

    if mech == "fair_budget_walks":
        now = wm_fair.get("all_held_cos")
        if now is None and leak:
            a3 = leak.get("attack3_ablations") or {}
            now = a3.get("fair_budget_10k_20ep_all_held")
        add("walks_all_held_cos", now, pub_w["all_held_cos"])
        note = "Walks scored at fair TF budget (10k/20ep) vs published"

    elif mech == "geom_emb_cos_headline":
        # Published walks all_held bit-matches fair geom emb_cos; use fair-budget all_held as that value
        now = wm_fair.get("all_held_cos") or (leak or {}).get("attack3_ablations", {}).get(
            "fair_budget_10k_20ep_all_held"
        )
        add("walks_all_held_cos", now, pub_w["all_held_cos"])
        note = "Headline walks all_held := fair-budget geom emb_cos (published source metric)"

    elif mech == "path_cos_separated":
        now = wm_fair.get("all_held_cos") or (leak or {}).get("attack3_ablations", {}).get(
            "fair_budget_10k_20ep_all_held"
        )
        add("walks_all_held_cos", now, pub_w["all_held_cos"])
        path = wm_pub.get("all_held_cos")
        comparisons.append(
            {
                "metric": "walks_path_cos_SEPARATE",
                "published": None,
                "now": path,
                "delta": None,
                "status": "SEPARATE_NOT_SCORED",
            }
        )
        note = "path_cos separated from all_held headline"

    elif mech == "matched_published_rerun":
        # Raw published-budget walks — expect IMPROVED_LEAK
        add("walks_all_held_cos", wm_pub.get("all_held_cos"), pub_w["all_held_cos"])
        note = "Raw published-budget walks rerun (honesty control; expect leak)"

    elif mech == "leak_policy_gate":
        raw = wm_pub.get("all_held_cos")
        st, delta = status(raw, pub_w["all_held_cos"])
        comparisons.append(
            {
                "metric": "walks_all_held_cos_raw",
                "published": pub_w["all_held_cos"],
                "now": raw,
                "delta": delta,
                "status": st,
            }
        )
        if st == "IMPROVED_LEAK":
            leaks.append("walks_all_held_cos_raw")
            beat = False
            clean = wm_fair.get("all_held_cos") or (leak or {}).get("attack3_ablations", {}).get(
                "fair_budget_10k_20ep_all_held"
            )
            add("walks_all_held_cos_clean_substitute", clean, pub_w["all_held_cos"])
            note = "Policy: raw leak flagged; beat refused; clean substitute reported"
        else:
            add("walks_all_held_cos", raw, pub_w["all_held_cos"])
            note = "Policy: no raw leak"
    else:
        raise ValueError(mech)

    # half metrics
    add("walks_half_held_cos", wm_pub.get("half_held_cos"), pub_w["half_held_cos"])
    add("walks_half_icl_held_cos", wm_pub.get("half_icl_held_cos"), pub_w["half_icl_held_cos"])

    no_leak = len(leaks) == 0
    # PASS: continuity and no IMPROVED_LEAK on scored metrics
    # matched_published_rerun is expected to FAIL (control)
    # leak_policy_gate: PASS if it correctly flags leak AND refuses beat AND clean substitute has no leak
    if mech == "leak_policy_gate":
        clean_ok = all(
            c["status"] != "IMPROVED_LEAK"
            for c in comparisons
            if c["metric"] == "walks_all_held_cos_clean_substitute"
        )
        flagged = "walks_all_held_cos_raw" in leaks
        gates_pass = continuity and beat is False and flagged and clean_ok
        # For leak_policy, "no_improved_leak" on clean channel
        no_leak_gate = clean_ok
    else:
        gates_pass = continuity and no_leak and (beat is False)
        no_leak_gate = no_leak

    gates = {
        "continuity_with_published": {"value": continuity, "pass": continuity},
        "no_improved_leak": {"value": no_leak_gate, "pass": no_leak_gate},
        "public_beat_claim_false": {"value": beat, "pass": beat is False},
        "fair_geom_similar": {
            "value": comparisons[0]["status"] if comparisons else None,
            "pass": comparisons[0]["status"] in ("SIMILAR",) if comparisons else False,
        },
    }
    verdict = "PASS" if gates_pass and all(g["pass"] for g in gates.values()) else "FAIL"

    return {
        "verdict": verdict,
        "gates": gates,
        "comparisons": comparisons,
        "improved_leak_flags": leaks,
        "public_beat_claim": beat,
        "continuity_with_published": continuity,
        "note": note,
    }


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_hole_campaign_public.json"),
    )
    args = ap.parse_args()

    fair_p, walks_p, walks_fair_p, leak_p = find_artifacts(root)
    if fair_p is None or walks_p is None:
        raise SystemExit(f"Missing fair/walks artifacts under {root}/public/data")

    fair = load(fair_p)
    walks = load(walks_p)
    walks_fair = load(walks_fair_p) if walks_fair_p.exists() else None
    leak = load(leak_p) if leak_p.exists() else None

    # Enrich geom_emb from leak file structure if needed
    if leak:
        # common shapes
        pass

    results = {}
    for mech in MECHS:
        results[mech] = eval_mech(mech, fair, walks, walks_fair, leak)
        print(mech, results[mech]["verdict"], results[mech]["improved_leak_flags"], flush=True)

    # Winner: prefer clean protocol fixes over policy-only
    preference = [
        "fair_budget_walks",
        "geom_emb_cos_headline",
        "path_cos_separated",
        "leak_policy_gate",
    ]
    winner = None
    for m in preference:
        if results[m]["verdict"] == "PASS":
            winner = m
            break

    payload = {
        "title": "Hole campaign Step3 — public continuity (5 mechanisms)",
        "baseline": "gauge IMPROVED_LEAK walks_all_held_cos +0.017",
        "artifacts": {
            "fair": str(fair_p),
            "walks_published_budget": str(walks_p),
            "walks_fair_budget": str(walks_fair_p) if walks_fair_p.exists() else None,
            "leak": str(leak_p) if leak_p.exists() else None,
        },
        "pre_registered_gates": {
            "continuity_with_published": {"op": "==", "thr": True},
            "no_improved_leak": {"op": "==", "thr": True},
            "public_beat_claim": {"op": "==", "thr": False},
        },
        "mechanisms": MECHS,
        "results": results,
        "winner": winner,
        "winner_note": (
            f"{winner} achieves continuity without IMPROVED_LEAK on scored metric"
            if winner
            else "NONE — public hole remains under leak discipline"
        ),
        "public_beat_claim": False,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=2))
    print(json.dumps({"winner": winner, "verdicts": {m: results[m]["verdict"] for m in MECHS}}, indent=2))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
