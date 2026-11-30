"""Recompute the verdict from saved records and rerun the fresh seed bit-for-bit.

    cd python && python3 -m imm_query_cue_decompose.verify
"""

from __future__ import annotations

import json
from pathlib import Path

from imm_query_cue_decompose.gates import CHOOSER_ARMS, GATES, WORLDS, gate_hash
from imm_query_cue_decompose.run import OUT_JSON, judge, run_world_seed

VERIFY_JSON = OUT_JSON.parent / "verify_query_cue_decompose.json"


def _strip(j: dict[str, object]) -> str:
    return json.dumps(j, sort_keys=True)


def main() -> None:
    payload = json.loads(Path(OUT_JSON).read_text(encoding="utf-8"))
    checks: dict[str, bool] = {}
    checks["gate_hash_matches_code"] = payload["gate_hash"] == gate_hash()
    rejudged = json.loads(json.dumps(judge(payload["records"])))
    checks["judge_recompute_matches"] = _strip(rejudged) == _strip(payload["judge"])

    fresh = int(GATES["fresh_seed"])
    mismatches = []
    for world in WORLDS:
        saved = next(r for r in payload["records"] if r["world"] == world and r["seed"] == fresh)
        again = json.loads(json.dumps(run_world_seed(world, fresh)))
        for arm in CHOOSER_ARMS:
            if saved["arms"][arm]["pred_sha"] != again["arms"][arm]["pred_sha"]:
                mismatches.append(f"{world}/{arm}")
            for trap, rec in saved["arms"][arm]["traps"].items():
                if rec["pred_sha"] != again["arms"][arm]["traps"][trap]["pred_sha"]:
                    mismatches.append(f"{world}/{arm}/{trap}")
    checks["fresh_rerun_pred_sha_match"] = not mismatches

    j = payload["judge"]
    can = j["pooled"]["canonical"]["arms"]
    checks["canonical_eligible_under_bayes"] = all(
        can[a]["k_acc"] <= j["pooled"]["canonical"]["bayes_expected_k"] + float(GATES["bayes_slack"])
        for a in ("law_axis_projection", "neighbor_jump", "decompose_both")
    )
    verdict = "VERIFIED" if all(checks.values()) else "NOT_VERIFIED"
    out = {"verdict": verdict, "checks": checks, "mismatches": mismatches, "overall": j["overall"], "winner": j["winner"]}
    VERIFY_JSON.write_text(json.dumps(out, indent=1, sort_keys=True), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
