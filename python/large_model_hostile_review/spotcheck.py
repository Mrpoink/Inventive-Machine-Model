#!/usr/bin/env python3
"""Store-vs-repo float spot-check + a rule-based law decoder for the e2e window task."""

from __future__ import annotations

import hashlib
import json

import numpy as np

from paths import AUDIT_DIR, CES_DIR, PUB_DIR, out_path

from experiment_contractive_es_emit import (  # noqa: E402
    LAWS,
    OrthoNormLattice,
    make_parent,
    make_unlabeled_windows,
)
from experiment_contractive_es_emit import make_law_batch as committed_make_law_batch  # noqa: E402

AUD = AUDIT_DIR / "public" / "data"
PUB = PUB_DIR / "public" / "data"
CES = CES_DIR / "public" / "data"


def get(d, path):
    for p in path.split("."):
        d = d[p]
    return d


def spot() -> list[dict]:
    pub_fair = json.loads((PUB / "experiment_public_best_method_fair.json").read_text())["summary"]
    nums = json.loads((PUB / "public_best_method_benchmark_numbers.json").read_text())
    rls = json.loads((AUD / "experiment_shared_rls_delta_layer.json").read_text())["aggregate"]
    spec = json.loads((AUD / "experiment_spectral_stability_ces_optional.json").read_text())["aggregate"]
    ces = json.loads((CES / "experiment_contractive_es_emit.json").read_text())
    free = ces["emit_results"]["free_yhat_nn_snap"]["judgment"]["mean"]
    rows = [
        ("public all_sup geom acc80", 0.941, pub_fair["all_geom_acc80"]),
        ("public all_sup TF acc80", 0.918, pub_fair["all_tf_acc80"]),
        ("public half_icl ridge acc80", 0.727, pub_fair["icl_ridge_acc80"]),
        ("public half_icl procrustes acc80", 0.555, pub_fair["icl_geom_acc80"]),
        ("public half_icl delta-LMS acc80", 0.633, pub_fair["icl_delta_lms_acc80"]),
        ("public half_icl seq-delta acc80", 0.609, pub_fair["icl_seq_delta_acc80"]),
        ("public half_icl TF acc80", 0.0, pub_fair["icl_tf_acc80"]),
        ("fused half_icl acc80", 0.734, get(rls, "half_icl.mean.fused_sm_delta.acc_cos80")),
        ("sm_rls half_icl acc80", 0.727, get(rls, "half_icl.mean.sm_rls_1pass.acc_cos80")),
        ("fused nest", 0.961, get(rls, "coding.fused.nest_depth")),
        ("fused state", 0.905, get(rls, "coding.fused.state_tracking")),
        ("fused bracket", 0.949, get(rls, "coding.fused.bracket_valid")),
        ("fused polarity (NOT in verdict)", None, get(rls, "coding.fused.polarity")),
        ("spectral max unit beta<=2 opnorm", 1.0, get(spec, "spectral.mean.max_opnorm_unit_beta02")),
        ("spectral stable t4 path cos", 0.987, get(spec, "unseen_rollout.stable.t4_path_cos")),
        ("spectral stable t4 addr", 0.958, get(spec, "unseen_rollout.stable.t4_addr")),
        ("spectral beta3 t4 cos", 0.052, get(spec, "unseen_rollout.unstable_beta3.t4_path_cos")),
        ("spectral nonunit t4 cos", 0.303, get(spec, "unseen_rollout.unstable_nonunit.t4_path_cos")),
        ("CES free t1 addr", 1.0, free["t1_addr"]),
        ("CES free t4 addr", 0.871, free["t4_addr"]),
        ("CES cold query k", 0.155, ces["honesty"]["cold_query_k"]["value"]),
        ("CES e2e unlabeled k", 0.883, ces["honesty"]["e2e_unlabeled_k"]["value"]),
        ("CES gorilla", 1.0, ces["honesty"]["shared_cab_prior_gorilla"]["value"]),
        ("walks leak delta", 0.0172, nums["walks_leak_budget_comparisons"][0]["delta"]),
    ]
    out = []
    for name, claimed, val in rows:
        v = float(val)
        out.append({"metric": name, "store_claim": claimed, "repo_json": v,
                    "match_at_3dp": None if claimed is None else abs(round(v, 3) - claimed) < 1.5e-3})
    out.append({"metric": "fused - ridge (episodes of 128)",
                "repo_json": (get(rls, "half_icl.mean.fused_sm_delta.acc_cos80") - get(rls, "half_icl.mean.ridge.acc_cos80")) * 128})
    return out


def rule_decoder(seed: int, n: int = 4000) -> dict:
    """Decode the law from a 4-state unlabeled window with 5 hand rules (no learning)."""
    rng = np.random.default_rng(seed)
    lat = OrthoNormLattice(32, 16, 64, seed)
    parent = make_parent(32)
    ducks, slots = np.arange(24), np.arange(14)
    ctx, _q, laws = make_unlabeled_windows(lat, ducks, slots, parent, n, 4, rng)
    ok = 0
    for i in range(n):
        _a, c, s = lat.encode(ctx[i])
        ds = [(int(s[t + 1]) - int(s[t])) % 16 for t in range(3)]
        cab_change = any(int(c[t + 1]) != int(c[t]) for t in range(3))
        if cab_change:
            pred = LAWS.index("hypernym_move")
        elif all(d == 1 for d in ds):
            pred = LAWS.index("plus1")
        elif all(d == 3 for d in ds):
            pred = LAWS.index("plus3")
        elif all(d == 0 for d in ds):
            pred = LAWS.index("synonym_stay")
        else:
            pred = LAWS.index("mirror")
        ok += int(pred == int(laws[i]))
    return {"seed": seed, "rule_decoder_k_acc": ok / n, "n": n}


def imm44_provenance() -> dict:
    """Does IMM-44's committed make_law_batch (feeds point middle, cold-k, emit head) run at all?"""
    rel = "python/experiment_contractive_es_emit.py"
    md5 = {name: hashlib.md5((root / rel).read_bytes()).hexdigest()[:12]
           for name, root in (("imm44_branch", CES_DIR), ("audit_branch", AUDIT_DIR), ("public_best_branch", PUB_DIR))}
    lat = OrthoNormLattice(32, 16, 64, 0)
    try:
        committed_make_law_batch(lat, np.arange(24), np.arange(14), 4, make_parent(32), np.random.default_rng(0))
        error = None
    except TypeError as e:
        error = f"TypeError: {e}"
    return {"file_md5": md5, "committed_make_law_batch_error": error}


def main() -> None:
    out = {
        "spotcheck": spot(),
        "rule_decoder": [rule_decoder(0), rule_decoder(1)],
        "imm44_provenance": imm44_provenance(),
    }
    out_path("spotcheck.json").write_text(json.dumps(out, indent=2, default=str))
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
