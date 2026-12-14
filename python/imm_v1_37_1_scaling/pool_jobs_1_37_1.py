"""CLI & Frozen Pool Job Dispatcher for Stage 1.37.1 (Stage 0 probes + Stage-1 1A/1B/1C + Stage-2 2A/2B)."""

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

from imm_v1_37_1_scaling.diagnostics_1_37_1 import _REPEAT_IGNORE_KEYS
from imm_v1_37_1_scaling.micro_pools_1_37_1 import (
    aggregate_pool,
    load_gates,
    run_pool_seed,
)
from imm_v1_37_1_scaling.napkin_probes_1_37_1 import (
    run_probe3_parity_o1_and_32k,
    run_probe5a_core_val,
    run_probe5b_s250k_val,
)


def run_single_job(
    stage: str,
    seed: int | None = None,
    device: str = "cuda:0",
    repeat: bool = False,
    smoke: bool = False,
) -> dict[str, Any]:
    """Dispatch a single Stage 1.37.1 job (Stage-0 probe3/5a/5b or frozen Stage-1/2 pools pinned to fixed GPU)."""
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
    if stage == "probe3":
        use_seed = 209 if seed is None else int(seed)
        assert use_seed == 209
        return run_probe3_parity_o1_and_32k(gates, dev)
    if stage == "probe5a":
        use_seed = 209 if seed is None else int(seed)
        assert use_seed == 209
        return run_probe5a_core_val(gates, dev)
    if stage == "probe5b":
        use_seed = 209 if seed is None else int(seed)
        assert use_seed == 209
        return run_probe5b_s250k_val(gates, dev)
    if stage in ("1A", "1B", "1C", "2A", "2B"):
        rep_default = int(gates.get("repeat_seed_stage2", 51) if stage in ("2A", "2B") else gates.get("repeat_seed_stage1", 51))
        use_seed = rep_default if seed is None else int(seed)
        if use_seed == 209:
            raise ValueError("seed=209 is Stage-0 VAL-ONLY dev seed; NEVER evaluate held-out pools on seed=209")
        return run_pool_seed(stage, seed=use_seed, repeat=bool(repeat), smoke=bool(smoke), gates=gates, device_str=device)
    if stage in ("agg_1A", "agg_1B", "agg_1C", "agg_2A", "agg_2B"):
        return aggregate_pool(stage.split("_", 1)[1], gates=gates, smoke=bool(smoke))
    raise ValueError(f"Unsupported Stage 1.37.1 job stage={stage!r}")


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 1.37.1 Frozen Job Dispatcher")
    p.add_argument(
        "--stage",
        required=True,
        choices=("probe3", "probe5a", "probe5b", "1A", "1B", "1C", "2A", "2B", "agg_1A", "agg_1B", "agg_1C", "agg_2A", "agg_2B"),
    )
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--repeat", action="store_true")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    out = run_single_job(args.stage, seed=args.seed, device=args.device, repeat=bool(args.repeat), smoke=bool(args.smoke))
    print(f"[1.37.1-{args.stage} seed={args.seed}] passed={out.get('passed', out.get('output_path'))}")


__all__ = ["_REPEAT_IGNORE_KEYS", "main", "run_single_job"]

if __name__ == "__main__":
    main()
