"""Run the query-cue decompose experiment.

    cd python && python3 -m imm_query_cue_decompose.run --print-gates
    cd python && python3 -m imm_query_cue_decompose.run --debug
    cd python && python3 -m imm_query_cue_decompose.run --preregister PATH [--numbers-out PATH]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from imm_query_cue_decompose.chooser import train_chooser
from imm_query_cue_decompose.features import (
    arm_features,
    decode_lattice,
    fit_law_axes,
    fit_standardizer,
)
from imm_query_cue_decompose.gates import (
    CHOOSER_ARMS,
    ELIGIBLE,
    GATES,
    LAW_NAMES,
    N_LAWS,
    WORLDS,
    gate_blob,
    gate_hash,
)
from imm_query_cue_decompose.world import (
    Split,
    World,
    apply_law,
    build_world,
    rollout,
    sample_split,
    with_occupancy,
)

ROOT = Path(__file__).resolve().parents[2]
OUT_JSON = ROOT / "public" / "data" / "experiment_query_cue_decompose.json"
OUT_MD = ROOT / "RESULTS_QUERY_CUE_DECOMPOSE.md"

NEIGHBOR_ARMS = ("neighbor_jump", "decompose_both")
TRAPS = ("shuffle", "zero", "label_shuffle", "wrong_vocab")


def _sha(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr, dtype=np.int16).tobytes()).hexdigest()


def _path_hits(world: World, split: Split, k_hat: np.ndarray, steps: int) -> np.ndarray:
    hc, hs = rollout(world, split.c, split.s, k_hat, steps)
    gc, gs = rollout(world, split.c, split.s, split.k, steps)
    return (hc == gc) & (hs == gs)


def _confusion(k: np.ndarray, k_hat: np.ndarray) -> list[list[int]]:
    table = np.zeros((N_LAWS, N_LAWS), dtype=np.int64)
    np.add.at(table, (k, k_hat), 1)
    return table.tolist()


def _score(world: World, split: Split, k_hat: np.ndarray) -> dict[str, object]:
    steps = int(GATES["path_steps"])
    return {
        "n": int(len(k_hat)),
        "k_hits": int((k_hat == split.k).sum()),
        "t1_hits": int(_path_hits(world, split, k_hat, 1).sum()),
        "t4_hits": int(_path_hits(world, split, k_hat, steps).sum()),
        "confusion": _confusion(split.k, k_hat),
        "pred_sha": _sha(k_hat),
    }


def _wrong_vocab(world: World) -> World:
    other = build_world(world.name, world.seed + int(GATES["wrong_vocab_salt"]))
    return with_occupancy(world, other.occupied)


def _plugin_mi(addr: np.ndarray, k: np.ndarray, n_addr: int) -> float:
    joint = np.zeros((n_addr, N_LAWS))
    np.add.at(joint, (addr, k), 1.0)
    joint /= joint.sum()
    pa = joint.sum(axis=1, keepdims=True)
    pk = joint.sum(axis=0, keepdims=True)
    nz = joint > 0
    return float((joint[nz] * np.log2(joint[nz] / (pa @ pk)[nz])).sum())


def run_world_seed(name: str, seed: int) -> dict[str, object]:
    world = build_world(name, seed)
    rng = np.random.default_rng(seed * 104729 + (0 if name == "canonical" else 1))
    train = sample_split(world, world.train_cabs, int(GATES["train_reps"]), rng)
    test = sample_split(world, world.held_cabs, int(GATES["test_reps"]), rng)
    axes = fit_law_axes(world)
    trap_rng = np.random.default_rng(seed * 31 + int(GATES["trap_salt"]))
    perm_test = trap_rng.permutation(len(test.k))
    perm_label = trap_rng.permutation(len(train.k))
    wrong = _wrong_vocab(world)

    dc, ds = decode_lattice(world, test.x)
    gc, gs = apply_law(world, test.c, test.s, test.k)
    tc, ts = decode_lattice(world, np.concatenate((world.mu[gc], world.sigma[gs]), axis=1))
    clean_decode = bool(np.all(dc == test.c) and np.all(ds == test.s) and np.all(tc == gc) and np.all(ts == gs))

    arms: dict[str, dict[str, object]] = {}
    for i, arm in enumerate(CHOOSER_ARMS):
        f_tr = arm_features(arm, world, axes, train.x)
        f_te = arm_features(arm, world, axes, test.x)
        std = fit_standardizer(f_tr)
        model_seed = seed * 1000 + i
        model = train_chooser(std(f_tr), train.k, model_seed)
        k_hat = model.predict(std(f_te))
        rec = _score(world, test, k_hat)
        rec["train_k_acc"] = float((model.predict(std(f_tr)) == train.k).mean())
        rec["feature_dim"] = int(f_tr.shape[1])
        traps: dict[str, dict[str, object]] = {
            "shuffle": _score(world, test, model.predict(std(f_te)[perm_test])),
            "zero": _score(world, test, model.predict(np.zeros_like(f_te))),
        }
        shuffled = train_chooser(std(f_tr), train.k[perm_label], model_seed + 500)
        traps["label_shuffle"] = _score(world, test, shuffled.predict(std(f_te)))
        if arm in NEIGHBOR_ARMS:
            f_wrong = arm_features(arm, wrong, axes, test.x)
            traps["wrong_vocab"] = _score(world, test, model.predict(std(f_wrong)))
        rec["traps"] = traps
        arms[arm] = rec

    counts = np.bincount(train.k, minlength=N_LAWS)
    prior_k = int(counts.argmax())
    arms["constant_prior"] = _score(world, test, np.full(len(test.k), prior_k, dtype=np.int64))
    arms["constant_prior"]["law"] = LAW_NAMES[prior_k]
    bayes_hat = test.posterior.argmax(axis=1).astype(np.int64)
    arms["bayes_ceiling"] = _score(world, test, bayes_hat)
    arms["bayes_ceiling"]["expected_k_acc"] = float(test.posterior.max(axis=1).mean())
    arms["oracle_rebuild"] = _score(world, test, test.k.copy())

    wrong_law = (test.k + 1 + trap_rng.integers(0, N_LAWS - 1, size=len(test.k))) % N_LAWS
    addr = (test.c - world.held_cabs[0]) * world.n_slots + test.s
    n_addr = len(world.held_cabs) * world.n_slots
    mi = _plugin_mi(addr, test.k, n_addr)
    mi_rng = np.random.default_rng(seed + 9001)
    mi_shuf = [_plugin_mi(addr, mi_rng.permutation(test.k), n_addr) for _ in range(int(GATES["n_mi_shuffles"]))]

    return {
        "world": name,
        "seed": seed,
        "n_train": int(len(train.k)),
        "n_test": int(len(test.k)),
        "vocab_size": int(world.occupied.sum()),
        "held_fill": float(world.occupied[world.held_cabs].mean()),
        "clean_decode": clean_decode,
        "wrong_law_t1_hits": int(_path_hits(world, test, wrong_law, 1).sum()),
        "label_counts_test": np.bincount(test.k, minlength=N_LAWS).tolist(),
        "mi_bits": mi,
        "mi_shuffle_mean_bits": float(np.mean(mi_shuf)),
        "arms": arms,
    }


def _wilson_lower(hits: int, n: int, z: float = 1.96) -> float:
    if n == 0:
        return 0.0
    p = hits / n
    denom = 1 + z * z / n
    centre = p + z * z / (2 * n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centre - half) / denom


def _rates(recs: list[dict[str, object]]) -> dict[str, float]:
    n = sum(int(r["n"]) for r in recs)
    k = sum(int(r["k_hits"]) for r in recs)
    return {
        "n": n,
        "k_acc": k / n,
        "k_wilson_lower": _wilson_lower(k, n),
        "t1": sum(int(r["t1_hits"]) for r in recs) / n,
        "t4": sum(int(r["t4_hits"]) for r in recs) / n,
    }


def _pool(records: list[dict[str, object]], world: str, seeds: list[int]) -> dict[str, object]:
    group = [r for r in records if r["world"] == world and r["seed"] in seeds]
    out: dict[str, object] = {"seeds": seeds}
    n_test = sum(int(r["n_test"]) for r in group)
    out["wrong_law_t1"] = sum(int(r["wrong_law_t1_hits"]) for r in group) / n_test
    out["bayes_expected_k"] = sum(float(r["arms"]["bayes_ceiling"]["expected_k_acc"]) * int(r["n_test"]) for r in group) / n_test
    out["clean_decode"] = all(bool(r["clean_decode"]) for r in group)
    out["mi_gap_bits"] = float(np.mean([float(r["mi_bits"]) - float(r["mi_shuffle_mean_bits"]) for r in group]))
    arm_rates: dict[str, dict[str, object]] = {}
    for arm in (*CHOOSER_ARMS, "constant_prior", "bayes_ceiling", "oracle_rebuild"):
        recs = [r["arms"][arm] for r in group]
        rates: dict[str, object] = dict(_rates(recs))
        if arm in CHOOSER_ARMS:
            rates["train_k_acc"] = float(np.mean([float(x["train_k_acc"]) for x in recs]))
            trap_rates = {}
            for trap in TRAPS:
                if trap in recs[0]["traps"]:
                    trap_rates[trap] = _rates([x["traps"][trap] for x in recs])["k_acc"]
            rates["traps"] = trap_rates
            conf = np.sum([np.array(x["confusion"]) for x in recs], axis=0)
            rates["confusion"] = conf.tolist()
            rates["pred_sha"] = [x["pred_sha"] for x in recs]
        arm_rates[arm] = rates
    out["arms"] = arm_rates
    return out


def _primary_pass(rates: dict[str, object], bayes: float) -> dict[str, object]:
    traps = rates["traps"]
    checks = {
        "k_min": rates["k_acc"] >= float(GATES["primary_k_min"]),
        "wilson_above_chance": rates["k_wilson_lower"] > float(GATES["primary_wilson_lower_gt"]),
        "traps": all(float(v) <= float(GATES["primary_trap_k_max"]) for v in traps.values()),
        "under_bayes": rates["k_acc"] <= bayes + float(GATES["bayes_slack"]),
    }
    return {"pass": all(checks.values()), "checks": checks}


def _secondary_pass(rates: dict[str, object], prior: float, bayes: float) -> dict[str, object]:
    traps = rates["traps"]
    lift = bayes - prior
    frac = (rates["k_acc"] - prior) / lift if lift > 1e-9 else 0.0
    checks = {
        "lift_over_prior": rates["k_acc"] >= prior + float(GATES["secondary_lift_over_prior_min"]),
        "bayes_lift_fraction": frac >= float(GATES["secondary_bayes_lift_fraction_min"]),
        "traps": all(float(v) <= prior + float(GATES["secondary_trap_over_prior_max"]) for v in traps.values()),
        "under_bayes": rates["k_acc"] <= bayes + float(GATES["bayes_slack"]),
    }
    return {"pass": all(checks.values()), "checks": checks, "bayes_lift_fraction": frac}


def judge(records: list[dict[str, object]]) -> dict[str, object]:
    seeds = list(GATES["seeds"])
    fresh = [int(GATES["fresh_seed"])]
    pooled = {w: _pool(records, w, seeds) for w in WORLDS}
    fresh_pool = {w: _pool(records, w, fresh) for w in WORLDS}

    can = pooled["canonical"]
    void_reasons = []
    for w in WORLDS:
        for split_name, pool in (("pooled", pooled[w]), ("fresh", fresh_pool[w])):
            if not pool["clean_decode"]:
                void_reasons.append(f"{w}/{split_name}: clean decode not exact")
            if pool["arms"]["oracle_rebuild"]["t1"] < float(GATES["oracle_t1_min"]):
                void_reasons.append(f"{w}/{split_name}: oracle t1 below 1.0")
    if can["arms"]["constant_prior"]["k_acc"] > float(GATES["constant_prior_canonical_max"]):
        void_reasons.append("canonical constant prior above 0.25")
    if can["mi_gap_bits"] > float(GATES["mi_gap_max_bits"]):
        void_reasons.append("canonical MI gap above 0.05 bits")

    primary: dict[str, dict[str, object]] = {}
    secondary: dict[str, dict[str, object]] = {}
    for arm in CHOOSER_ARMS:
        p_pool = _primary_pass(pooled["canonical"]["arms"][arm], pooled["canonical"]["bayes_expected_k"])
        p_fresh = _primary_pass(fresh_pool["canonical"]["arms"][arm], fresh_pool["canonical"]["bayes_expected_k"])
        primary[arm] = {
            "verdict": "PASS" if (p_pool["pass"] and p_fresh["pass"]) else "FAIL",
            "pooled": p_pool,
            "fresh": p_fresh,
            "over_bayes": not (p_pool["checks"]["under_bayes"] and p_fresh["checks"]["under_bayes"]),
        }
        s_pool = _secondary_pass(
            pooled["cued"]["arms"][arm],
            pooled["cued"]["arms"]["constant_prior"]["k_acc"],
            pooled["cued"]["bayes_expected_k"],
        )
        s_fresh = _secondary_pass(
            fresh_pool["cued"]["arms"][arm],
            fresh_pool["cued"]["arms"]["constant_prior"]["k_acc"],
            fresh_pool["cued"]["bayes_expected_k"],
        )
        secondary[arm] = {
            "verdict": "SURVIVE" if (s_pool["pass"] and s_fresh["pass"]) else "FALSIFIED",
            "pooled": s_pool,
            "fresh": s_fresh,
        }
    if any(primary[a]["over_bayes"] for a in ELIGIBLE):
        void_reasons.append("an eligible arm beat the Bayes ceiling on canonical (leak)")

    passing = [a for a in ELIGIBLE if primary[a]["verdict"] == "PASS"]
    if void_reasons:
        overall, winner = "VOID", "NONE"
    elif passing:
        overall = "PASS"
        winner = max(passing, key=lambda a: pooled["canonical"]["arms"][a]["k_acc"])
    else:
        overall, winner = "FAIL", "NONE"
    return {
        "overall": overall,
        "winner": winner,
        "hole_closed": overall == "PASS",
        "is_general_model": False,
        "void_reasons": void_reasons,
        "primary_canonical": primary,
        "secondary_cued": secondary,
        "positive_control_survivors": [a for a in ELIGIBLE if secondary[a]["verdict"] == "SURVIVE"],
        "pooled": pooled,
        "fresh": fresh_pool,
    }


def _f(x: float) -> str:
    return f"{x:.3f}"


def results_markdown(payload: dict[str, object]) -> str:
    j = payload["judge"]
    lines = [
        "# Query-cue decompose — results",
        "",
        f"Overall: **{j['overall']}**. Winner: **{j['winner']}**. Hole closed: **{str(j['hole_closed']).lower()}**.",
        f"Gate hash `{payload['gate_hash']}`. Seeds {GATES['seeds']} pooled, fresh seed {GATES['fresh_seed']}. "
        "Eval on held-out cabinets, x only: no after-state, no mode bits, no demos.",
        "",
    ]
    for world, title in (("canonical", "Canonical world (k independent of address) — primary gate"),
                         ("cued", "Cued world (only laws whose jump lands are asked) — positive control")):
        pool = j["pooled"][world]
        fresh = j["fresh"][world]
        lines += [
            f"## {title}",
            "",
            f"Bayes ceiling k: pooled {_f(pool['bayes_expected_k'])}, fresh {_f(fresh['bayes_expected_k'])}. "
            f"Constant prior k: pooled {_f(pool['arms']['constant_prior']['k_acc'])}. MI gap {pool['mi_gap_bits']:.3f} bits.",
            "",
            "| Arm | Verdict | k pooled | k fresh | Wilson low | t1 | t4 | train k | shuffle | zero | label shuf | wrong vocab |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        verdicts = j["primary_canonical"] if world == "canonical" else j["secondary_cued"]
        for arm in CHOOSER_ARMS:
            r = pool["arms"][arm]
            t = r["traps"]
            wv = _f(t["wrong_vocab"]) if "wrong_vocab" in t else "—"
            lines.append(
                f"| {arm} | {verdicts[arm]['verdict']} | {_f(r['k_acc'])} | {_f(fresh['arms'][arm]['k_acc'])} | "
                f"{_f(r['k_wilson_lower'])} | {_f(r['t1'])} | {_f(r['t4'])} | {_f(r['train_k_acc'])} | "
                f"{_f(t['shuffle'])} | {_f(t['zero'])} | {_f(t['label_shuffle'])} | {wv} |"
            )
        for arm in ("constant_prior", "bayes_ceiling", "oracle_rebuild"):
            r = pool["arms"][arm]
            lines.append(f"| {arm} | control | {_f(r['k_acc'])} | {_f(fresh['arms'][arm]['k_acc'])} | — | {_f(r['t1'])} | {_f(r['t4'])} | — | — | — | — | — |")
        lines.append("")
    if j["void_reasons"]:
        lines += ["## Void reasons", ""] + [f"- {v}" for v in j["void_reasons"]] + [""]
    lines += [
        "## Code",
        "",
        "- `python/imm_query_cue_decompose/` (new package; no imports from earlier experiment code)",
        "- `public/data/experiment_query_cue_decompose.json`",
        "",
    ]
    return "\n".join(lines)


def read_preregister_hash(path: Path) -> str:
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("gate_hash:"):
            return line.split("`")[1]
    raise ValueError(f"no gate_hash line in {path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--print-gates", action="store_true")
    ap.add_argument("--debug", action="store_true", help="run excluded debug seed only; writes nothing")
    ap.add_argument("--preregister", type=Path)
    ap.add_argument("--numbers-out", type=Path)
    args = ap.parse_args()

    if args.print_gates:
        print(gate_hash())
        print(gate_blob())
        return
    if args.debug:
        seed = int(GATES["debug_seed_excluded"])
        recs = [run_world_seed(w, seed) for w in WORLDS]
        for r in recs:
            summary = {a: round(r["arms"][a]["k_hits"] / r["arms"][a]["n"], 3) for a in r["arms"]}
            traps = {a: {t: round(v["k_hits"] / v["n"], 3) for t, v in r["arms"][a]["traps"].items()} for a in CHOOSER_ARMS}
            print(r["world"], "bayes", round(r["arms"]["bayes_ceiling"]["expected_k_acc"], 3), summary)
            print("  traps", traps, "clean_decode", r["clean_decode"])
        return
    if args.preregister is None:
        raise SystemExit("--preregister is required for a scored run")
    if read_preregister_hash(args.preregister) != gate_hash():
        raise SystemExit("pre-register gate hash does not match the code; refusing to score")

    seeds = [*GATES["seeds"], int(GATES["fresh_seed"])]
    records = [run_world_seed(w, s) for w in WORLDS for s in seeds]
    payload = {
        "experiment": "query_cue_decompose",
        "gate_hash": gate_hash(),
        "gates": GATES,
        "judge": judge(records),
        "records": records,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=1, sort_keys=True), encoding="utf-8")
    OUT_MD.write_text(results_markdown(payload), encoding="utf-8")
    if args.numbers_out is not None:
        numbers = {k: v for k, v in payload.items() if k != "records"}
        args.numbers_out.write_text(json.dumps(numbers, indent=1, sort_keys=True), encoding="utf-8")
    j = payload["judge"]
    print(json.dumps({"overall": j["overall"], "winner": j["winner"], "survivors": j["positive_control_survivors"],
                      "void": j["void_reasons"]}, indent=1))


if __name__ == "__main__":
    main()
