"""SHA-256 lockfile helpers for Stage 2 model runs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


PACKAGE_DIR = Path(__file__).resolve().parent


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def compact_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def gates_hash(gates: dict) -> str:
    return sha256_text(compact_json(gates))


def package_lockfile(gates: dict) -> dict[str, str]:
    """Exact SHA-256 lock set for Stage 2 model runs."""
    world_path = PACKAGE_DIR / "world.py"
    probes_path = PACKAGE_DIR / "probes.py"
    audits_path = PACKAGE_DIR / "audits.py"
    gates_path = PACKAGE_DIR / "gates.json"
    return {
        "gates_json": gates_hash(gates),
        "gates_file": sha256_file(gates_path) if gates_path.exists() else "",
        "world_py": sha256_file(world_path),
        "probes_py": sha256_file(probes_path),
        "audits_py": sha256_file(audits_path),
    }


def assert_lockfile_stable(gates: dict, repeats: int = 3) -> dict[str, str]:
    first = package_lockfile(gates)
    for _ in range(repeats - 1):
        again = package_lockfile(gates)
        if again != first:
            raise AssertionError(f"lockfile drift: {first} vs {again}")
    return first
