"""Load a locked gate blob and refuse to run if it drifted from its pre-registered hash."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).parent
GATE_FILES = {
    "run1": (HERE / "gates.json", "be1069446f3b8fe685afd439c33965a9af5c47b8167bb243b34e672a5b134c79"),
    "amend1": (HERE / "gates_amend1.json", "8350209e6a75aaa42d4e518f2067a0989c5565a09984030889c4c5c37b62b105"),
}


def gate_hash(gates: dict) -> str:
    blob = json.dumps(gates, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def load_gates(name: str = "run1", check: bool = True) -> dict:
    path, expected = GATE_FILES[name]
    gates = json.loads(path.read_text(encoding="utf-8"))
    if check and gate_hash(gates) != expected:
        raise RuntimeError(f"gate hash {gate_hash(gates)} does not match the pre-registered {expected}")
    return gates
