"""Unified CLI & Job Dispatcher for Stage 1.27 (Pool 1A/1B/1C + Stage-2 4-Tier Bridge)."""

from __future__ import annotations

import os

for _env_k in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_env_k] = "1"
os.environ["PYTHONHASHSEED"] = "0"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["TRITON_DEFAULT_FP_FUSION"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import argparse
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from typing import Any

from imm_v1_27_single.datasets_1_27 import load_v1_27_datasets
from imm_v1_27_single.micro_pools_1_27 import (
    _REPEAT_IGNORE_KEYS,
    aggregate_bridge,
    aggregate_pool,
    load_gates,
    run_bridge_eval_tier_seed,
    run_bridge_train_tier_seed,
    run_pool_seed,
)


def _pin_env() -> None:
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
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"


def run_single_job(
    stage: str,
    target: str,
    seed: int,
    repeat: bool = False,
    smoke: bool = False,
    device: str = "cuda:0",
    ds: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Dispatch one Stage 1.27 job for (stage, target=pool|tier, seed, flags)."""
    _pin_env()
    gates = load_gates()
    if stage == "pool_aggregate":
        pools = ("1A", "1B", "1C") if target == "all" else (target,)
        return {pn: aggregate_pool(pn, gates=gates, smoke=bool(smoke)) for pn in pools}
    if stage == "bridge_aggregate":
        return aggregate_bridge(gates=gates, smoke=bool(smoke))

    if stage == "pool":
        pools = ("1A", "1B", "1C") if target == "all" else (target,)
        if ds is None and any(pn in ("1A", "1B") for pn in pools):
            ds = load_v1_27_datasets(gates)
        outs: dict[str, Any] = {}
        for pn in pools:
            outs[pn] = run_pool_seed(
                pool_name=pn,
                seed=int(seed),
                repeat=bool(repeat),
                smoke=bool(smoke),
                gates=gates,
                device_str=device,
                ds=ds,
            )
        return outs if len(pools) > 1 else outs[pools[0]]

    tiers = list(gates.get("tier_order", ["S_250k", "M_1M", "L_4M", "XL_10M"])) if target == "all" else [target]
    if ds is None:
        ds = load_v1_27_datasets(gates)

    outs_b: dict[str, Any] = {}
    for tn in tiers:
        if stage == "bridge_train":
            outs_b[tn] = run_bridge_train_tier_seed(
                tier_name=tn,
                seed=int(seed),
                repeat=bool(repeat),
                smoke=bool(smoke),
                gates=gates,
                device_str=device,
                ds=ds,
            )
        elif stage == "bridge_eval":
            outs_b[tn] = run_bridge_eval_tier_seed(
                tier_name=tn,
                seed=int(seed),
                repeat=bool(repeat),
                smoke=bool(smoke),
                gates=gates,
                device_str=device,
                ds=ds,
            )
        else:
            raise ValueError(f"Unknown stage: {stage}")
    return outs_b if len(tiers) > 1 else outs_b[tiers[0]]


def _worker_call(args: tuple[str, str, int, bool, bool, str]) -> dict[str, Any]:
    return run_single_job(*args)


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 1.27 Pool & Bridge Job Dispatcher")
    p.add_argument(
        "--stage",
        required=True,
        choices=("pool", "pool_aggregate", "bridge_train", "bridge_eval", "bridge_aggregate"),
    )
    p.add_argument("--pool", default="all", choices=("1A", "1B", "1C", "all"))
    p.add_argument("--tier", default="all", choices=("S_250k", "M_1M", "L_4M", "XL_10M", "all"))
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--seeds", nargs="+", type=int, default=None)
    p.add_argument("--repeat", action="store_true")
    p.add_argument("--include-repeat", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()

    gates = load_gates()
    target = args.pool if args.stage.startswith("pool") else args.tier

    if args.stage in ("pool_aggregate", "bridge_aggregate"):
        out = run_single_job(args.stage, target, int(gates["smoke_seed"]), smoke=bool(args.smoke))
        print(f"[1.27-{args.stage}] completed -> {out.get('output_path', 'ok')}")
        return

    if args.smoke:
        seed = int(args.seed) if args.seed is not None else int(gates["smoke_seed"])
        out = run_single_job(args.stage, target, seed, repeat=False, smoke=True, device=args.device)
        print(f"[1.27-{args.stage}-smoke target={target} seed={seed}] -> {out.get('output_path', 'ok')}")
        return

    default_seeds = gates["funnel_seeds"] if args.stage == "pool" else gates["bridge_seeds"]
    seeds = args.seeds if args.seeds is not None else ([int(args.seed)] if args.seed is not None else [int(s) for s in default_seeds])
    jobs: list[tuple[str, str, int, bool, bool, str]] = [
        (args.stage, target, int(s), bool(args.repeat), False, args.device) for s in seeds
    ]
    if args.include_repeat:
        rep_key = "repeat_seed_stage1" if args.stage == "pool" else "repeat_seed_stage2"
        jobs.append((args.stage, target, int(gates[rep_key]), True, False, args.device))

    if int(args.workers) <= 1 or len(jobs) <= 1:
        outs = [_worker_call(j) for j in jobs]
    else:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=int(args.workers), mp_context=ctx) as ex:
            outs = list(ex.map(_worker_call, jobs))
    print(f"[1.27-{args.stage} target={target}] completed {len(outs)} jobs")


__all__ = ["_REPEAT_IGNORE_KEYS", "main", "run_single_job"]

if __name__ == "__main__":
    main()
