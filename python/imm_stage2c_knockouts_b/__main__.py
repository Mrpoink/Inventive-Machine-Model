"""Runner for Stage-2c knockouts K3 / K4.

Threads are 1. Torch is 2.15.0+cu132 on CUDA_VISIBLE_DEVICES=1 (RTX 3060).
Multi-seed pool uses multiprocessing spawn with max_workers=3.
Shares GPU 1 with Worker C — VRAM guard 2.5 GiB before each seed.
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

import numpy as np
import torch

torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

from imm_nonmultiset_world.world import (
    MAX_LEN,
    N_SLOTS,
    VOCAB,
    apply_law,
    contains_held,
    cue_swap_pair,
    lexical_cue_multiset,
    memoryless_mixture,
    role_codes,
    scramble,
    soft_mass,
    train_epoch,
)
from imm_stage2c_knockouts_b.audit import audit_sources
from imm_stage2c_knockouts_b.campaign import (
    PREREG_PATH,
    PUBLIC_PATH,
    SEED_DIR,
    fit_arm,
    gate_hash,
    judge,
    load_gates,
    load_locked_anchors,
    oracle_ok,
    pool_seeds,
    require_preregistered,
    run_seed,
    score_latent,
    world_identity,
)
from imm_stage2c_knockouts_b.episode_cache import verify_precache_equals_streaming
from imm_stage2c_knockouts_b.pool_jobs import score_seed_job
from imm_stage2c_knockouts_b.model import (
    BASIN_TAU,
    FreePrototypeBank,
    NextRoleHead,
    device_report,
    get_device,
    get_device_name,
    set_device,
    SlotDelta,
    SplitTrunkEncoder,
    assert_disjoint_trunks,
    cabinets_with_null,
    embedding_unchanged,
    factored_parts,
    param_count,
    row_norm_report,
    _t,
)

_requested = os.environ.get("IMM_DEVICE", "cuda:0")
set_device(_requested)
print(f"[imm_stage2c_knockouts_b] device={get_device()} name={get_device_name()}", flush=True)


def selfcheck() -> None:
    gates = load_gates()
    mix = memoryless_mixture()
    if abs(mix - 17.0 / 64.0) > 1e-12:
        raise SystemExit(f"mixture {mix}")
    if abs(mix - float(gates["memoryless_mixture"])) > 1e-12:
        raise SystemExit("gates mixture drifted")
    identity = world_identity(gates)
    if not identity["world_matches_gates"]:
        raise SystemExit(f"world identity {identity}")
    oracle = oracle_ok(gates)
    if not oracle["pass"]:
        raise SystemExit(f"oracle {oracle}")
    if abs(float(BASIN_TAU) - 0.0975) > 5e-4:
        raise SystemExit(f"basin tau {BASIN_TAU}")
    probe = train_epoch(51, 0, regime=str(gates["fit"]["train_regime"]))
    if any(contains_held(ep["tokens"]) for ep in probe):
        raise SystemExit("held token in train")
    if audit_sources():
        raise SystemExit(f"audit {audit_sources()}")
    if get_device().type != "cuda" or not torch.cuda.is_available():
        raise SystemExit(f"CUDA required; device={get_device()}")
    split = SplitTrunkEncoder(False).to(get_device())
    assert_disjoint_trunks(split)
    if not next(split.parameters()).is_cuda:
        raise SystemExit("selfcheck encoder not on CUDA")
    if int(split.emb.num_embeddings) != VOCAB:
        raise SystemExit(f"vocab {split.emb.num_embeddings}")
    if int(split.pos.num_embeddings) != MAX_LEN:
        raise SystemExit(f"pos width {split.pos.num_embeddings}")
    bank = cabinets_with_null(51)
    if bank.shape != (25, 48):
        raise SystemExit(f"null bank shape {bank.shape}")
    if int(gates.get("max_workers", 0)) != 3:
        raise SystemExit("max_workers")
    if gates["torch"]["device"] != "cuda:0":
        raise SystemExit("gates device")
    if int(gates["fit"]["epochs"]) != 48:
        raise SystemExit("epochs")
    if gates["eligible"] != ["k3_no_direct_role_sup", "k4_no_fixed_ortho_m"]:
        raise SystemExit("eligible arms")
    if gates["fit"]["train_regime"] != "random_distractor":
        raise SystemExit("train regime")
    if gates["public_beat_claim"] or gates["is_general_model"]:
        raise SystemExit("claim flags")
    if torch.__version__ != gates["torch"]["version"]:
        raise SystemExit(f"torch version {torch.__version__}")
    if device_report()["gpu_name"] != gates["torch"]["gpu_name"]:
        raise SystemExit("gpu_name mismatch")
    digest = gate_hash(gates)
    if not PREREG_PATH.exists() or digest not in PREREG_PATH.read_text():
        # Selfcheck before preregister is written is OK; scored runs refuse.
        print(json.dumps({"selfcheck": "ok_pre_prereg", "gate_hash": digest, "compute": device_report()}, indent=2))
        return
    print(json.dumps({"selfcheck": "ok", "gate_hash": digest, "compute": device_report()}, indent=2))


def _k3_zero_current_role_labels() -> dict:
    """Plumbing: K3 loss must not use current-clause role CE / GT σ-ring."""
    torch.manual_seed(10_000 * 209 + 11)
    torch.cuda.manual_seed_all(10_000 * 209 + 11)
    encoder = SplitTrunkEncoder(False).to(get_device())
    delta = SlotDelta(12, 2).to(get_device())
    head = NextRoleHead(2, N_SLOTS).to(get_device())
    episodes = train_epoch(209, 0, regime="random_distractor")[:16]
    mu_bank = _t(cabinets_with_null(209), dtype=torch.float32)
    sig_bank = _t(role_codes(), dtype=torch.float32)
    parts = factored_parts(
        encoder,
        delta,
        episodes,
        mu_bank,
        sig_bank,
        True,
        synthetic_oov=True,
        synthetic_oov_per_batch=8,
        synthetic_oov_weight=0.25,
        oov_infonce_weight=0.25,
        oov_uniformity_weight=0.05,
        two_view_oov=True,
        oov_twoview_weight=0.25,
        detach_context=False,
        context_regime="random_distractor",
        knockout="k3_no_direct_role_sup",
        role_head=head,
    )
    sigma_zero = float(parts["infonce_sigma"].detach()) == 0.0 and float(parts["commit_sigma"].detach()) == 0.0
    next_ce = float(parts["next_role_ce"].detach())
    if not sigma_zero:
        raise SystemExit(f"K3 current-clause role terms not zero: {parts['infonce_sigma']}, {parts['commit_sigma']}")
    if next_ce <= 0.0:
        raise SystemExit(f"K3 next_role_ce missing: {next_ce}")
    return {
        "infonce_sigma": float(parts["infonce_sigma"].detach()),
        "commit_sigma": float(parts["commit_sigma"].detach()),
        "next_role_ce": next_ce,
        "pass": True,
    }


def _k4_m_moves() -> dict:
    """Plumbing: K4 M receives nonzero grads and moves."""
    torch.manual_seed(10_000 * 209 + 13)
    torch.cuda.manual_seed_all(10_000 * 209 + 13)
    free = FreePrototypeBank(seed=209).to(get_device())
    before = free.raw.detach().clone()
    encoder = SplitTrunkEncoder(False).to(get_device())
    delta = SlotDelta(12, 2).to(get_device())
    episodes = train_epoch(209, 0, regime="random_distractor")[:16]
    mu_bank = free()
    sig_bank = _t(role_codes(), dtype=torch.float32)
    parts = factored_parts(
        encoder,
        delta,
        episodes,
        mu_bank,
        sig_bank,
        True,
        synthetic_oov=True,
        synthetic_oov_per_batch=8,
        synthetic_oov_weight=0.25,
        oov_infonce_weight=0.25,
        oov_uniformity_weight=0.05,
        two_view_oov=True,
        oov_twoview_weight=0.25,
        detach_context=False,
        context_regime="random_distractor",
        knockout="k4_no_fixed_ortho_m",
        role_head=None,
    )
    loss = (
        parts["infonce_mu"]
        + parts["infonce_sigma"]
        + parts["commit_mu"]
        + parts["commit_sigma"]
        + parts["commit_null"]
        + parts["delta"]
        + parts["synthetic_oov"]
        + parts["oov_infonce"]
        + parts["oov_uniformity"]
        + parts["oov_twoview"]
    )
    free.zero_grad(set_to_none=True)
    encoder.zero_grad(set_to_none=True)
    delta.zero_grad(set_to_none=True)
    loss.backward()
    grad = free.raw.grad
    if grad is None or float(grad.abs().max()) <= 0.0:
        raise SystemExit(f"K4 M grads missing: {None if grad is None else float(grad.abs().max())}")
    opt = torch.optim.Adam(list(free.parameters()) + list(encoder.parameters()) + list(delta.parameters()), lr=0.002)
    opt.step()
    free._renorm()
    moved = float((free.raw.detach() - before).abs().max()) > 1e-8
    if not moved:
        raise SystemExit("K4 M did not move after step")
    return {
        "grad_absmax": float(grad.abs().max()),
        "moved": True,
        "delta_absmax": float((free.raw.detach() - before).abs().max()),
        "gram": free.gram_report(),
        "pass": True,
    }


def plumbing() -> None:
    """Seed 209 plumbing: pre-cache==streaming, K3/K4 hard-fails. No accuracy."""
    gates = load_gates()
    if not world_identity(gates)["world_matches_gates"]:
        raise SystemExit("world sha mismatch")
    if torch.__version__ != gates["torch"]["version"]:
        raise SystemExit(f"torch {torch.__version__}")
    if get_device().type != "cuda" or not torch.cuda.is_available():
        raise SystemExit(f"CUDA required; device={get_device()}")
    report = device_report()
    if report["gpu_name"] != gates["torch"]["gpu_name"]:
        raise SystemExit(f"gpu_name {report['gpu_name']} != gates {gates['torch']['gpu_name']}")
    started = time.time()
    precache = verify_precache_equals_streaming(
        seed=209,
        n_epochs=int(gates["fit"]["epochs"]),
        regime=str(gates["fit"]["train_regime"]),
        device=get_device(),
    )
    if not precache["pass"]:
        raise SystemExit(f"pre-cache != streaming: {precache}")
    k3 = _k3_zero_current_role_labels()
    k4 = _k4_m_moves()
    # One-epoch smoke fit both arms on GPU.
    timed = json.loads(json.dumps(gates))
    timed["fit"]["epochs"] = 1
    mu = cabinets_with_null(209)
    sig = role_codes()
    b3 = fit_arm("k3_no_direct_role_sup", 209, timed, mu, sig)
    b4 = fit_arm("k4_no_fixed_ortho_m", 209, timed, mu, sig)
    if not next(b3["encoder"].parameters()).is_cuda:
        raise SystemExit("K3 encoder not on CUDA")
    if not b4.get("free_mu_moved"):
        raise SystemExit("K4 free_mu_moved false after 1 epoch")
    anchors = load_locked_anchors()
    elapsed = time.time() - started
    print(
        json.dumps(
            {
                "seed": 209,
                "precache": precache,
                "k3_zero_current_role": k3,
                "k4_m_moves": k4,
                "k3_one_epoch_loss": float(b3["loss"][0]),
                "k4_one_epoch_loss": float(b4["loss"][0]),
                "k3_n_params": b3["n_params"],
                "k4_n_params": b4["n_params"],
                "k4_m_gram": b4.get("m_gram"),
                "peak_vram_bytes": max(
                    int(b3.get("peak_vram_bytes") or 0),
                    int(b4.get("peak_vram_bytes") or 0),
                ),
                "plumbing_seconds": elapsed,
                "basin_tau": float(BASIN_TAU),
                "anchors": anchors,
                "torch": torch.__version__,
                "threads": torch.get_num_threads(),
                "max_workers": int(gates.get("max_workers", 1)),
                "compute": report,
                "public_beat_claim": False,
                "is_general_model": False,
                "accuracy": "not computed",
            },
            indent=2,
        )
    )


def _seed_path(seed: int, repeat: bool):
    SEED_DIR.mkdir(parents=True, exist_ok=True)
    name = f"seed_{seed}_repeat.json" if repeat else f"seed_{seed}.json"
    return SEED_DIR / name


def _write_seed(seed: int, repeat: bool) -> None:
    path = _seed_path(seed, repeat)
    if path.exists():
        print(f"already saved {path.name}", flush=True)
        return
    gates = require_preregistered()
    started = time.time()
    record = run_seed(seed, gates, scored=True)
    record["repeat"] = repeat
    record["seconds"] = time.time() - started
    path.write_text(json.dumps(record, indent=2, sort_keys=True))
    k3 = record["arms"]["k3_no_direct_role_sup"]
    k4 = record["arms"]["k4_no_fixed_ortho_m"]
    print(
        json.dumps(
            {
                "seed": seed,
                "repeat": repeat,
                "seconds": record["seconds"],
                "peak_vram_bytes": record.get("peak_vram_bytes"),
                "k3_role": k3["held"]["role_acc"],
                "k3_hard_next": k3["held"]["hard_next"],
                "k4_role": k4["held"]["role_acc"],
                "k4_hard_next": k4["held"]["hard_next"],
            }
        ),
        flush=True,
    )


def assemble() -> None:
    gates = require_preregistered()
    records = []
    for seed in gates["scored_seeds"]:
        path = _seed_path(int(seed), False)
        if not path.exists():
            raise SystemExit(f"missing {path}")
        records.append(json.loads(path.read_text()))
    repeat_path = _seed_path(int(gates["repeat_seed"]), True)
    if not repeat_path.exists():
        raise SystemExit(f"missing {repeat_path}")
    repeat = json.loads(repeat_path.read_text())
    blind_path = SEED_DIR / f"seed_{int(gates['blind_seed'])}.json"
    if not blind_path.exists():
        raise SystemExit(f"missing {blind_path}")
    blind = json.loads(blind_path.read_text())
    pooled = pool_seeds(records)
    verdict = judge(pooled, records, gates)
    winner = verdict["winner"]
    # Repeat gap checked on K3 (assignment: seed 51 repeat on K3).
    repeat_arm = str(gates.get("repeat_arm", "k3_no_direct_role_sup"))
    first = [row for row in records if row["seed"] == int(gates["repeat_seed"])][0]
    gap = abs(
        first["arms"][repeat_arm]["held"]["primary"] - repeat["arms"][repeat_arm]["held"]["primary"]
    )
    if gap > 1e-4:
        verdict["hard_fails"] = sorted(set(verdict["hard_fails"] + ["repeat_mismatch"]))
        verdict["overall"] = "FAIL"
    report = device_report()
    peak = max(int(rec.get("peak_vram_bytes") or 0) for rec in records + [repeat, blind])
    wall = sum(float(rec.get("seconds") or 0) for rec in records + [repeat, blind])
    anchors = load_locked_anchors()
    payload = {
        "gate_hash": gate_hash(gates),
        "torch": torch.__version__,
        "torch_wheel": gates["torch"]["wheel"],
        "threads": 1,
        "max_workers": int(gates.get("max_workers", 1)),
        "gpu_name": report["gpu_name"],
        "cuda_version": report["cuda_version"],
        "compute": report,
        "peak_vram_bytes": peak,
        "wall_clock_seconds": wall,
        "basin_tau": float(BASIN_TAU),
        "oracle": oracle_ok(gates),
        "world": world_identity(gates),
        "anchors": anchors,
        "seeds": records,
        "repeat": repeat,
        "repeat_arm": repeat_arm,
        "repeat_gap": gap,
        "blind": blind,
        "pooled": pooled,
        "verdict": verdict,
        "public_beat_claim": False,
        "is_general_model": False,
        "plumbing_excluded": True,
    }
    PUBLIC_PATH.parent.mkdir(parents=True, exist_ok=True)
    PUBLIC_PATH.write_text(json.dumps(payload, indent=2, sort_keys=True))
    print(json.dumps(verdict, indent=2))


def run_pool() -> None:
    """Multi-seed GPU pool after plumbing. Spawn, max_workers=3, VRAM guard."""
    gates = require_preregistered()
    workers = int(gates.get("max_workers", 3))
    jobs = [(int(seed), False) for seed in gates["scored_seeds"]]
    jobs.append((int(gates["repeat_seed"]), True))
    jobs.append((int(gates["blind_seed"]), False))
    pending = []
    for seed, repeat in jobs:
        path = _seed_path(int(seed), bool(repeat))
        if not path.exists():
            pending.append((int(seed), bool(repeat)))
    if not pending:
        print(json.dumps({"pool": "already_complete", "max_workers": workers}))
        return
    ctx = mp.get_context("spawn")
    started = time.time()
    results = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
        futures = {pool.submit(score_seed_job, job): job for job in pending}
        for fut in as_completed(futures):
            job = futures[fut]
            try:
                result = fut.result()
                results.append(result)
                print(json.dumps({"pool_done": result, "job": job}), flush=True)
            except Exception as exc:
                err = {"seed": job[0], "repeat": job[1], "error": f"{type(exc).__name__}: {exc}"}
                results.append(err)
                print(json.dumps({"pool_error": err, "job": job}), flush=True)
    print(
        json.dumps(
            {
                "pool_complete": True,
                "max_workers": workers,
                "n_jobs": len(pending),
                "wall_seconds": time.time() - started,
                "results": results,
            },
            indent=2,
        )
    )


def main() -> None:
    command = sys.argv[1] if len(sys.argv) > 1 else "selfcheck"
    if command == "selfcheck":
        selfcheck()
    elif command == "plumbing":
        plumbing()
    elif command == "seed":
        seed = int(sys.argv[2])
        repeat = len(sys.argv) > 3 and sys.argv[3] == "repeat"
        _write_seed(seed, repeat)
    elif command == "pool":
        run_pool()
    elif command == "blind":
        _write_seed(int(load_gates()["blind_seed"]), False)
    elif command == "repeat":
        _write_seed(int(load_gates()["repeat_seed"]), True)
    elif command == "judge":
        assemble()
    else:
        raise SystemExit(f"unknown {command}")


if __name__ == "__main__":
    main()
