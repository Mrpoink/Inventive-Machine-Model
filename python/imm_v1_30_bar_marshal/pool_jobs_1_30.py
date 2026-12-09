"""CLI & Pool Job Dispatcher for Stage 1.30 (True +1 Headcount Clicker + Bar Sink; Stage 0 probes only here)."""

from __future__ import annotations

import os

for _env_k in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_env_k, "1")
os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import argparse
from typing import Any

from imm_v1_30_bar_marshal.diagnostics_1_30 import _REPEAT_IGNORE_KEYS
from imm_v1_30_bar_marshal.micro_pools_1_30 import load_gates
from imm_v1_30_bar_marshal.napkin_probes_1_30 import run_probe5a_core_val, run_probe5b_s250k_val


def run_single_job(
    stage: str,
    seed: int = 209,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Dispatch a single Stage 1.30 job (Stage-0 single-seed val-only probes)."""
    for k in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[k] = "1"
    os.environ["PYTHONHASHSEED"] = "0"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ["TRITON_DEFAULT_FP_FUSION"] = "1"

    from imm_v1_11_1_stress.stats_utils import set_device

    gates = load_gates()
    dev = set_device(device)
    if stage == "probe5a":
        assert int(seed) == 209
        return run_probe5a_core_val(gates, dev)
    if stage == "probe5b":
        assert int(seed) == 209
        return run_probe5b_s250k_val(gates, dev)
    raise ValueError(f"Stage-1 pools locked until Stage-0 unlock; unsupported stage={stage!r}")


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 1.30 Dispatcher")
    p.add_argument("--stage", required=True, choices=("probe5a", "probe5b"))
    p.add_argument("--seed", type=int, default=209)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    out = run_single_job(args.stage, seed=int(args.seed), device=args.device)
    print(f"[1.30-{args.stage} seed={args.seed}] passed={out.get('passed')}")


__all__ = ["_REPEAT_IGNORE_KEYS", "main", "run_single_job"]

if __name__ == "__main__":
    main()
