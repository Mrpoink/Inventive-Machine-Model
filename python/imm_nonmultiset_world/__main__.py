"""Run Stage 2-World audits. Does not train an encoder or IMM."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from imm_nonmultiset_world.audits import load_gates, run_all_audits
from imm_nonmultiset_world.lockfile import gates_hash


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    out_path = None
    seed = int(load_gates()["plumbing_seed"])
    for i, arg in enumerate(argv):
        if arg == "--out" and i + 1 < len(argv):
            out_path = Path(argv[i + 1])
        if arg == "--seed" and i + 1 < len(argv):
            seed = int(argv[i + 1])

    gates = load_gates()
    print(f"gates_hash={gates_hash(gates)}")
    print("scope=world+harness_only train_encoder=false")
    report = run_all_audits(seed=seed)
    text = json.dumps(report, indent=2, sort_keys=True)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text + "\n", encoding="utf-8")
        print(f"wrote {out_path}")
    else:
        print(text)
    if not report["all_pass"]:
        print(f"FAILED: {report['failed']}", file=sys.stderr)
        return 1
    print("ALL_AUDITS_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
