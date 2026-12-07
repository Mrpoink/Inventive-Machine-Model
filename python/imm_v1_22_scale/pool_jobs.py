"""CLI & Pool Job Dispatcher for Stage 1.22 (train, eval, aggregate across S_250k..XL_10M)."""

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

import argparse
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from typing import Any

from imm_v1_22_scale.aggregate_1_22 import aggregate_and_judge, load_gates
from imm_v1_22_scale.datasets_1_22 import load_v1_22_datasets
from imm_v1_22_scale.eval_1_22 import run_eval_tier_seed
from imm_v1_22_scale.train_1_22 import run_train_tier_seed


def run_single_job(
    stage: str,
    tier: str,
    seed: int,
    repeat: bool = False,
    blind: bool = False,
    smoke: bool = False,
    device: str = "cuda:0",
    ds: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Dispatch a single Stage 1.22 job for (stage, tier, seed, flags)."""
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

    gates = load_gates()
    if stage == "aggregate":
        return aggregate_and_judge(gates, smoke=bool(smoke))

    tiers = list(gates["tier_order"]) if tier == "all" else [tier]
    if ds is None:
        ds = load_v1_22_datasets(gates)

    outs: dict[str, Any] = {}
    for t_name in tiers:
        if stage == "train":
            outs[t_name] = run_train_tier_seed(
                tier_name=t_name,
                seed=int(seed),
                repeat=bool(repeat),
                blind=bool(blind),
                smoke=bool(smoke),
                gates=gates,
                device_str=device,
                ds=ds,
            )
        elif stage == "eval":
            outs[t_name] = run_eval_tier_seed(
                tier_name=t_name,
                seed=int(seed),
                repeat=bool(repeat),
                blind=bool(blind),
                smoke=bool(smoke),
                gates=gates,
                device_str=device,
                ds=ds,
            )
        else:
            raise ValueError(f"Unknown stage: {stage}")
    return outs if len(tiers) > 1 else outs[tiers[0]]


def _pool_worker(args: tuple[str, str, int, bool, bool, bool, str]) -> dict[str, Any]:
    return run_single_job(*args)


def run_pool(
    stage: str,
    tier: str,
    seeds: list[int],
    repeat: bool = False,
    blind: bool = False,
    smoke: bool = False,
    workers: int = 1,
    device: str = "cuda:0",
) -> list[dict[str, Any]]:
    jobs: list[tuple[str, str, int, bool, bool, bool, str]] = [
        (stage, tier, int(s), bool(repeat), bool(blind), bool(smoke), device) for s in seeds
    ]
    if int(workers) <= 1 or len(jobs) <= 1:
        return [_pool_worker(j) for j in jobs]
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=int(workers), mp_context=ctx) as ex:
        return list(ex.map(_pool_worker, jobs))


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 1.22 Multi-Tier Scaling Law Runner")
    p.add_argument("--stage", required=True, choices=("train", "eval", "aggregate"))
    p.add_argument("--tier", default="all", choices=("S_250k", "M_1M", "L_4M", "XL_10M", "all"))
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--seeds", nargs="+", type=int, default=None)
    p.add_argument("--repeat", action="store_true")
    p.add_argument("--blind", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()

    gates = load_gates()
    if args.stage == "aggregate":
        out = aggregate_and_judge(gates, smoke=bool(args.smoke))
        print(f"[1.22-aggregate smoke={bool(args.smoke)}] saved -> {out['summary_path']}")
        return

    if args.smoke:
        seed = int(args.seed) if args.seed is not None else int(gates["smoke_seed"])
        out = run_single_job(
            args.stage,
            args.tier,
            seed,
            repeat=False,
            blind=False,
            smoke=True,
            device=args.device,
        )
        path_info = out.get("output_path", f"{args.tier} ok") if isinstance(out, dict) else "ok"
        print(f"[1.22-{args.stage}-smoke tier={args.tier} seed={seed}] -> {path_info}")
        return

    if args.seeds is not None:
        outs = run_pool(
            args.stage,
            args.tier,
            args.seeds,
            repeat=bool(args.repeat),
            blind=bool(args.blind),
            smoke=False,
            workers=int(args.workers),
            device=args.device,
        )
        print(f"[1.22-{args.stage} tier={args.tier}] completed {len(outs)} jobs")
        return

    seed = int(args.seed) if args.seed is not None else int(gates["smoke_seed"])
    out = run_single_job(
        args.stage,
        args.tier,
        seed,
        repeat=bool(args.repeat),
        blind=bool(args.blind),
        smoke=False,
        device=args.device,
    )
    path_info = out.get("output_path", f"{args.tier} ok") if isinstance(out, dict) else "ok"
    print(f"[1.22-{args.stage} tier={args.tier} seed={seed}] -> {path_info}")


if __name__ == "__main__":
    main()
