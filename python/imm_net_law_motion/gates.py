"""Load the locked gate blob and refuse to run if it drifted."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
GATE_PATH = HERE / "gates.json"
GATE_HASH = "d2640080c7cddca566aeb53ea845baa9e4a10e5c259e0e8327e8e87a71321e48"


def gate_hash(gates: dict) -> str:
    blob = json.dumps(gates, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def load_gates(check: bool = True) -> dict:
    gates = json.loads(GATE_PATH.read_text(encoding="utf-8"))
    found = gate_hash(gates)
    if check and found != GATE_HASH:
        raise RuntimeError(f"gate hash {found} does not match the pre-registered {GATE_HASH}")
    return gates
