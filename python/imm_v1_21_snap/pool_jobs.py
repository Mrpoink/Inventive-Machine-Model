"""CLI & Pool Job Dispatcher for Stage 1.21 (core, core_bench, ext_train, ext_eval, aggregate)."""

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

import argparse
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from typing import Any

from imm_v1_21_snap.aggregate_1_21 import aggregate_and_judge, load_gates
from imm_v1_21_snap.core_1_21_1 import run_core_hardware_bench, run_seed_1_21_core
from imm_v1_21_snap.ext_1_21_2 import run_ext_eval_seed, run_ext_train_seed


def run_single_job(
    stage: str,
    seed: int,
    repeat: bool = False,
    blind: bool = False,
    smoke: bool = False,
    device: str = "cuda:0",
    gpu_tag: str | None = None,
) -> dict[str, Any]:
    """Dispatch a single Stage 1.21 job for (stage, seed, flags)."""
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
    if stage == "core":
        return run_seed_1_21_core(
            seed=int(seed), repeat=bool(repeat), blind=bool(blind), smoke=bool(smoke), gates=gates, device_str=device
        )
    if stage == "core_bench":
        return run_core_hardware_bench(
            seed=int(seed), gates=gates, device_str=device, gpu_tag=gpu_tag
        )
    if stage == "ext_train":
        return run_ext_train_seed(
            seed=int(seed), repeat=bool(repeat), blind=bool(blind), smoke=bool(smoke), gates=gates, device_str=device
        )
    if stage == "ext_eval":
        return run_ext_eval_seed(
            seed=int(seed), repeat=bool(repeat), blind=bool(blind), smoke=bool(smoke), gates=gates, device_str=device
        )
    if stage == "aggregate":
        return aggregate_and_judge(gates)
    raise ValueError(f"Unknown stage: {stage}")


def _pool_worker(args: tuple[str, int, bool, bool, bool, str, str | None]) -> dict[str, Any]:
    return run_single_job(*args)


def run_pool(
    stage: str,
    seeds: list[int],
    repeat: bool = False,
    blind: bool = False,
    smoke: bool = False,
    workers: int = 1,
    device: str = "cuda:0",
    gpu_tag: str | None = None,
) -> list[dict[str, Any]]:
    jobs: list[tuple[str, int, bool, bool, bool, str, str | None]] = [
        (stage, int(s), bool(repeat), bool(blind), bool(smoke), device, gpu_tag) for s in seeds
    ]
    if int(workers) <= 1 or len(jobs) <= 1:
        return [_pool_worker(j) for j in jobs]
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=int(workers), mp_context=ctx) as ex:
        return list(ex.map(_pool_worker, jobs))


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 1.21 Snap & Algebra Runner")
    p.add_argument(
        "--stage",
        required=True,
        choices=("core", "core_bench", "ext_train", "ext_eval", "aggregate"),
    )
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--seeds", nargs="+", type=int, default=None)
    p.add_argument("--repeat", action="store_true")
    p.add_argument("--blind", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--gpu-tag", default=None)
    args = p.parse_args()

    gates = load_gates()
    if args.stage == "aggregate":
        out = aggregate_and_judge(gates)
        print(f"[1.21-aggregate] saved -> {out['summary_path']}")
        return

    if args.smoke:
        seed = int(args.seed) if args.seed is not None else int(gates["smoke_seed"])
        out = run_single_job(
            args.stage, seed, repeat=False, blind=False, smoke=True, device=args.device, gpu_tag=args.gpu_tag
        )
        print(f"[1.21-{args.stage}-smoke seed={seed}] saved -> {out.get('output_path', 'ok')}")
        return

    if args.seeds is not None:
        outs = run_pool(
            args.stage,
            args.seeds,
            repeat=bool(args.repeat),
            blind=bool(args.blind),
            smoke=False,
            workers=int(args.workers),
            device=args.device,
            gpu_tag=args.gpu_tag,
        )
        print(f"[1.21-{args.stage}] completed {len(outs)} jobs")
        return

    seed = int(args.seed) if args.seed is not None else int(gates["smoke_seed"])
    out = run_single_job(
        args.stage,
        seed,
        repeat=bool(args.repeat),
        blind=bool(args.blind),
        smoke=False,
        device=args.device,
        gpu_tag=args.gpu_tag,
    )
    print(f"[1.21-{args.stage} seed={seed}] saved -> {out.get('output_path', 'ok')}")


if __name__ == "__main__":
    main()
