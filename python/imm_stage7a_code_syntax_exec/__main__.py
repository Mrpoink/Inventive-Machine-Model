"""CLI entrypoint for imm_stage7a_code_syntax_exec."""

from __future__ import annotations

import argparse
import json
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch

from imm_stage7a_code_syntax_exec.campaign import (
    gate_sha256,
    judge_scorecard,
    load_gates,
    run_plumbing,
)
from imm_stage7a_code_syntax_exec.models import MODEL_NAMES, build_model, device_report, set_device
from imm_stage7a_code_syntax_exec.pool_jobs import run_pool
from imm_stage7a_code_syntax_exec.worlds import (
    DYCK_PAD,
    DYCK_VOCAB_SIZE,
    PY_MOD,
    PY_PAD,
    PY_VOCAB_SIZE,
    assert_world_sha,
)


def main() -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.set_num_threads(1)

    parser = argparse.ArgumentParser(prog="imm_stage7a_code_syntax_exec")
    sub = parser.add_subparsers(dest="cmd", required=True)
    for c in ("selfcheck", "plumbing", "pool", "judge"):
        sub.add_parser(c)
    args = parser.parse_args()

    gates = load_gates()
    world_sha = assert_world_sha(gates["world_sha"])
    set_device("cuda:0")

    if args.cmd == "selfcheck":
        params = {}
        for m in MODEL_NAMES:
            md = build_model(m, DYCK_VOCAB_SIZE, DYCK_VOCAB_SIZE, pad_id=DYCK_PAD)
            mp_m = build_model(m, PY_VOCAB_SIZE, PY_MOD, pad_id=PY_PAD)
            params[m] = {"dyck": md.param_breakdown(), "pytrace": mp_m.param_breakdown()}
        print(
            json.dumps(
                {
                    "selfcheck": "ok",
                    "gate_hash": gate_sha256(),
                    "world_sha": world_sha,
                    "params": params,
                    "compute": device_report(),
                },
                indent=2,
            )
        )
    elif args.cmd == "plumbing":
        print(json.dumps(run_plumbing(), indent=2))
    elif args.cmd == "pool":
        print(json.dumps(run_pool(), indent=2))
    elif args.cmd == "judge":
        sc = judge_scorecard()
        print(
            json.dumps(
                {
                    "judge": "ok",
                    "repeat_gap": sc["repeat_gap"],
                    "peak_vram_mib": sc["peak_vram_mib"],
                    "wall_clock_seconds": sc["wall_clock_seconds"],
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
