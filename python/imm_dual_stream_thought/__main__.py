"""Run the pre-registered dual-stream bakeoff.

The gate hash is checked before any seed. The ring enumeration is checked
before any seed. Official seeds are 31, 32, 33, 34, 37. Seed 101 is plumbing
and is not an official result.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from imm_dual_stream_thought.campaign import assert_ring, evaluate, run_seed
from imm_dual_stream_thought.lattice import LAWS

# SHA-256 of the compact sorted gates.json object. Locked before scored seeds.
EXPECTED_GATE_HASH = "af3a6f4098dee59d87d77c870c4c4f3c9d306a3e62a05a27ac3aa4aba5fedb44"


def gate_hash(gates: dict) -> str:
    blob = json.dumps(gates, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()


def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (np.floating, float)):
        number = float(value)
        if not np.isfinite(number):
            raise ValueError("non-finite number in the report")
        return number
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, str):
        return value
    if value is None:
        return None
    raise TypeError(f"cannot serialize {type(value)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Dual-stream thought lattice bakeoff")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--seeds", type=int, nargs="*", default=None)
    parser.add_argument("--self-check-only", action="store_true")
    args = parser.parse_args()
    gates_path = Path(__file__).with_name("gates.json")
    gates = json.loads(gates_path.read_text())
    if list(gates["laws"]) != list(LAWS):
        raise SystemExit("gates.json law order does not match the package")
    digest = gate_hash(gates)
    if EXPECTED_GATE_HASH == "PENDING":
        if not args.self_check_only:
            raise SystemExit(f"gate hash is not locked yet: {digest}")
    elif digest != EXPECTED_GATE_HASH:
        raise SystemExit(f"gate hash drifted: {digest}")
    assert_ring(gates)
    if args.self_check_only:
        print(json.dumps({"ring": "ok", "gate_hash": digest}))
        return
    official = [int(seed) for seed in gates["seeds"]]
    seeds = official if not args.seeds else [int(seed) for seed in args.seeds]
    if seeds != official and any(seed in official for seed in seeds):
        raise SystemExit("refusing a partial official seed list")
    first = run_seed(seeds[0], gates)
    second = run_seed(seeds[0], gates)
    bitwise = first["digest"] == second["digest"]
    ran = [first]
    for seed in seeds[1:]:
        ran.append(run_seed(seed, gates))
    report = evaluate(ran, gates, bitwise)
    report["campaign"] = "dual-stream-thought-lattice"
    report["gate_hash"] = digest
    report["seeds"] = seeds
    report["official"] = seeds == official
    report["primary_steps"] = list(gates["primary_steps"])
    text = json.dumps(_jsonable(report), indent=2, sort_keys=True)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    print(
        json.dumps(
            {
                "overall": report["overall"],
                "official": report["official"],
                "voids": report["voids"],
                "survive_misses": report["survive_misses"],
                "pooled_primary": report["pooled"]["unsnapped_primary"],
            }
        )
    )


if __name__ == "__main__":
    main()
