#!/usr/bin/env python3
"""Collect every claim verdict, gate value and mutation-test outcome into summary.json; print the doc tables."""

from __future__ import annotations

import json

from paths import out_path

EXPERIMENTS = {
    "half_icl": "half_icl_honest.json",
    "tf_icl": "tf_icl_peers.json",
    "fused": "fused_nrls.json",
    "spectral": "spectral_householder.json",
    "ces": "ces_lawid_fair.json",
    "gorilla": "gorilla_full_x.json",
}


def fmt(v) -> str:
    if v is None:
        return "none"
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, int):
        return str(v)
    v = float(v)
    if v == 0.0:
        return "0"
    if abs(v) < 1e-3 or abs(v) >= 1e4:
        return f"{v:.2g}"
    return f"{v:.3f}"


def gate_cell(g: dict) -> str:
    vals = " / ".join(fmt(g["values"][s]) for s in g["values"])
    return f'{g["gid"]} {g["metric"]} {g["op"]} {fmt(g["thr"])}: {vals}{"" if g["pass"] else " ✗"}'


def main() -> None:
    out: dict = {"experiments": {}, "claims": {}}
    for exp, name in EXPERIMENTS.items():
        j = json.loads(out_path(name).read_text())["judgement"]
        out["experiments"][exp] = {
            "void_because": j["void_because"],
            "gates": [{k: g[k] for k in ("gid", "kind", "claim_id", "metric", "op", "thr", "values", "pass")} for g in j["gates"]],
        }
        for cid, c in j["claims"].items():
            out["claims"][cid] = {"experiment": exp, "claim": c["claim"], "verdict": c["verdict"], "gates": c["gates"], "claim_gates_pass": c["all_pass"]}
    v = json.loads(out_path("verify_mechanism_claim_fixes.json").read_text())
    keys = ("experiment", "mutation", "gates", "baseline_pass", "mutated", "informative_gates", "informative", "detected")
    out["mutation_tests"] = [{k: r[k] for k in keys} for r in v["mutation_tests"]]
    out["all_mutations_detected"] = v["all_mutations_detected"]
    out["uninformative_mutations"] = v["uninformative_mutations"]
    out["rechecks"] = v["rechecks"]
    out_path("summary.json").write_text(json.dumps(out, indent=1, default=float))

    gates = {g["gid"]: g for e in out["experiments"].values() for g in e["gates"]}
    print("| Claim | Gates: pooled 0–3 / blind 2–3 | Verdict |\n|---|---|---|")
    for cid, c in out["claims"].items():
        cells = "<br>".join(gate_cell(gates[g]) for g in c["gates"])
        print(f'| {cid} | {cells} | **{c["verdict"]}** |')
    print()
    for exp, e in out["experiments"].items():
        pf = [g for g in e["gates"] if g["kind"] != "claim"]
        print(f'{exp}: {sum(g["pass"] for g in pf)}/{len(pf)} protocol+fix gates pass; void_because={e["void_because"]}')
    print("\n| Experiment | Re-injected defect | Gate: saved → mutated (pooled / blind) | Detected |\n|---|---|---|---|")
    for r in out["mutation_tests"]:
        cells = "<br>".join(
            f'{g} {"PASS" if r["baseline_pass"][g] else "FAIL"} → {"PASS" if r["mutated"][g]["pass"] else "FAIL"} ({" / ".join(fmt(x) for x in r["mutated"][g]["values"].values())})'
            for g in r["gates"]
        )
        print(f'| {r["experiment"]} | {r["mutation"]} | {cells} | {"yes" if r["detected"] else "**no**"} |')
    print("\nall mutations detected:", out["all_mutations_detected"], "| uninformative:", out["uninformative_mutations"])


if __name__ == "__main__":
    main()
