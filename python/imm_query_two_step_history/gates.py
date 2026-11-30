"""Load the locked gate blob and refuse to run if it drifted from the pre-registered hash."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

GATES_PATH = Path(__file__).with_name("gates.json")
EXPECTED_GATE_HASH = "be1069446f3b8fe685afd439c33965a9af5c47b8167bb243b34e672a5b134c79"


def gate_hash(gates: dict) -> str:
    blob = json.dumps(gates, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def load_gates(check: bool = True) -> dict:
    gates = json.loads(GATES_PATH.read_text(encoding="utf-8"))
    if check and gate_hash(gates) != EXPECTED_GATE_HASH:
        raise RuntimeError(
            f"gate hash {gate_hash(gates)} does not match the pre-registered {EXPECTED_GATE_HASH}"
        )
    return gates
