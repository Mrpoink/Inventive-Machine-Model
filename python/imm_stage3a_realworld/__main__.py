"""Runner for Stage-3a Real-World ProPara.

Threads are 1. Torch is 2.15.0+cu132 on CUDA_VISIBLE_DEVICES=1 (RTX 3060).
Multi-seed pool uses multiprocessing spawn with max_workers=2.
Scored seeds need the preregister hash. Seed 209 is plumbing only.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ.setdefault("IMM_DEVICE", "cuda:0")

import numpy as np
import torch

torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

from imm_stage3a_realworld.audit import audit_sources
from imm_stage3a_realworld.campaign import (
    ARMS,
    PREREG_PATH,
    PUBLIC_PATH,
    SEED_DIR,
    assemble_from_disk,
    gate_hash,
    load_gates,
    require_preregistered,
    run_seed,
)
from imm_stage3a_realworld.dataset import load_propara
from imm_stage3a_realworld.model import (
    arm_param_report,
    device_report,
    fit_arm,
    get_device,
    note_peak_vram,
    param_count,
    predict_arm,
    reset_peak_vram,
    set_device,
    wait_for_vram,
)
from imm_stage3a_realworld.pool_jobs import score_seed_job


def cmd_selfcheck() -> None:
    gates = load_gates()
    report = {
        "gate_hash": gate_hash(gates),
        "prereg_exists": PREREG_PATH.exists(),
        "prereg_has_hash": False,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "audit": audit_sources(),
    }
    if PREREG_PATH.exists():
        report["prereg_has_hash"] = gate_hash(gates) in PREREG_PATH.read_text()
    set_device(gates.get("torch_device", "cuda:0"))
    report["device"] = device_report()
    bundle = load_propara(strict_sha=True)
    report["dataset_sha"] = bundle.dataset_sha
    report["counts"] = bundle.meta["counts"]
    report["params"] = arm_param_report(bundle.vocab_size)
    report["dataset_fallback"] = False
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report["device"].get("cuda_available", report["device"].get("is_cuda")):
        raise SystemExit("selfcheck failed: CUDA required")
    if report["device"]["gpu_name"] != gates["gpu_name"]:
        raise SystemExit(f"selfcheck failed: gpu_name {report['device']['gpu_name']!r}")


def cmd_plumbing() -> None:
    """Seed 209: shape/grad/CUDA/param checks only. No scored accuracy."""
    gates = load_gates()
    wait_for_vram(float(gates["min_free_vram_gb"]), float(gates["vram_retry_sleep_s"]))
    set_device(gates.get("torch_device", "cuda:0"))
    if not torch.cuda.is_available() or get_device().type != "cuda":
        raise SystemExit("plumbing failed: CUDA required")
    compute = device_report()
    if compute["gpu_name"] != gates["gpu_name"]:
        raise SystemExit(f"plumbing failed: expected {gates['gpu_name']}, got {compute['gpu_name']}")
    if torch.__version__ != gates["torch_version"]:
        raise SystemExit(f"plumbing failed: torch {torch.__version__} != {gates['torch_version']}")

    bundle = load_propara(strict_sha=True)
    params = arm_param_report(bundle.vocab_size)
    for arm, counts in params.items():
        lo, hi = gates["non_emb_band"]
        if not (lo <= counts["non_emb"] <= hi):
            raise SystemExit(f"plumbing failed: {arm} non-emb {counts['non_emb']} outside band")

    reset_peak_vram()
    # One short epoch per arm on CUDA; accuracy not computed as a claim.
    arm_reports = {}
    for name in ARMS:
        wait_for_vram(float(gates["min_free_vram_gb"]), float(gates["vram_retry_sleep_s"]))
        fitted = fit_arm(
            name,
            bundle,
            int(gates["plumbing_seed"]),
            epochs=1,
            batch_size=int(gates["fit"]["batch_size"]),
        )
        if not next(fitted["encoder"].parameters()).is_cuda:
            raise SystemExit(f"plumbing failed: {name} not on CUDA")
        rows = [r for r in bundle.dev[:32]]
        payload = dict(fitted)
        if name == "causal_tf":
            from imm_stage3a_realworld.campaign import _para_index

            payload["para_index"] = _para_index(rows)
        preds = predict_arm(name, payload, rows, bundle.vocab)
        if not np.isfinite(preds["state_logits"]).all():
            raise SystemExit(f"plumbing failed: non-finite logits for {name}")
        hist = fitted["fit"].get("loss_history") or []
        arm_reports[name] = {
            "params_total": fitted["params_total"],
            "params_non_emb": fitted["params_non_emb"],
            "fit_loss_last": hist[-1] if hist else None,
            "is_cuda": True,
            "accuracy": "not computed",
        }
        fitted.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    out = {
        "plumbing_seed": int(gates["plumbing_seed"]),
        "plumbing_excluded": True,
        "accuracy_computed": False,
        "gate_hash": gate_hash(gates),
        "dataset_sha": bundle.dataset_sha,
        "dataset_fallback": False,
        "raw_shas": bundle.raw_shas,
        "counts": bundle.meta["counts"],
        "params": params,
        "arms": arm_reports,
        "compute": {**device_report(), "peak_vram_gb": note_peak_vram(), "max_workers": gates["max_workers"]},
        "public_beat_claim": False,
        "is_general_model": False,
    }
    SEED_DIR.mkdir(parents=True, exist_ok=True)
    path = SEED_DIR / "plumbing_209.json"
    path.write_text(json.dumps(out, indent=2, sort_keys=True, default=str))
    print(json.dumps(out, indent=2, sort_keys=True, default=str))


def cmd_seed(seed: int, *, repeat: bool = False) -> None:
    gates = require_preregistered()
    SEED_DIR.mkdir(parents=True, exist_ok=True)
    name = f"seed_{int(seed)}_repeat.json" if repeat else f"seed_{int(seed)}.json"
    path = SEED_DIR / name
    started = time.time()
    record = run_seed(int(seed), gates, scored=True)
    record["repeat"] = bool(repeat)
    record["seconds"] = time.time() - started
    path.write_text(json.dumps(record, indent=2, sort_keys=True, default=str))
    print(json.dumps({"path": str(path), "winner": record["winner"], "primary": record["winner_primary"]}, indent=2))


def cmd_pool() -> None:
    gates = require_preregistered()
    jobs = [(int(s), False) for s in gates["scored_seeds"]]
    jobs.append((int(gates["repeat_seed"]), True))
    jobs.append((int(gates["blind_seed"]), False))
    SEED_DIR.mkdir(parents=True, exist_ok=True)
    max_workers = int(gates["max_workers"])
    started = time.time()
    summaries = []
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=max_workers, mp_context=ctx) as pool:
        futs = {pool.submit(score_seed_job, job): job for job in jobs}
        for fut in as_completed(futs):
            summaries.append(fut.result())
    wall = time.time() - started
    print(json.dumps({"n": len(summaries), "wall_clock_s": wall, "summaries": summaries}, indent=2, default=str))


def cmd_judge() -> None:
    gates = require_preregistered()
    payload = assemble_from_disk(gates)
    print(json.dumps({"path": str(PUBLIC_PATH), "judge": payload["judge"], "pooled": payload["pooled"]}, indent=2))


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        raise SystemExit("usage: python -m imm_stage3a_realworld <selfcheck|plumbing|seed|pool|blind|repeat|judge>")
    cmd = argv[0]
    if cmd == "selfcheck":
        cmd_selfcheck()
        return
    if cmd == "plumbing":
        cmd_plumbing()
        return
    if cmd == "seed":
        if len(argv) < 2:
            raise SystemExit("usage: seed <n> [repeat]")
        cmd_seed(int(argv[1]), repeat=len(argv) > 2 and argv[2] == "repeat")
        return
    if cmd == "pool":
        cmd_pool()
        return
    if cmd == "blind":
        cmd_seed(int(load_gates()["blind_seed"]))
        return
    if cmd == "repeat":
        cmd_seed(int(load_gates()["repeat_seed"]), repeat=True)
        return
    if cmd == "judge" or cmd == "assemble":
        cmd_judge()
        return
    raise SystemExit(f"unknown command: {cmd}")


if __name__ == "__main__":
    main()
