"""Runner for Stage 2e Stable-Matrix Fairness (S1-K5-NoCrutches vs S1-ZeroMeta).

CUDA device 0 (RTX 5070), max_workers=5 spawn, threads=1.
Scored seeds require preregister hash; seed 209 is plumbing only.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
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
    role_codes,
    train_epoch,
)
from imm_stage2e_stable_fairness.audit import audit_sources
from imm_stage2e_stable_fairness.campaign import (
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
    world_identity,
)
from imm_stage2e_stable_fairness.episode_cache import verify_precache_equals_streaming
from imm_stage2e_stable_fairness.model import (
    BASIN_TAU,
    FreePrototypeBank,
    SplitTrunkEncoder,
    assert_disjoint_trunks,
    cabinets_with_null,
    device_report,
    get_device,
    get_device_name,
    param_count,
    set_device,
)
from imm_stage2e_stable_fairness.pool_jobs import score_seed_job
from imm_stage2e_stable_fairness.stable_matrix import (
    StableTransition,
    active_grad_param_count,
    core_inference_params,
    spectral_autopsy,
)
from imm_stage2e_stable_fairness.stable_train import (
    future_peek_delta,
    rollout_stable,
    stable_loss,
    stable_parts,
    train_eval_logits_match,
)

_requested = os.environ.get("IMM_DEVICE", "cuda:0")
set_device(_requested)
print(f"[imm_stage2e_stable_fairness] device={get_device()} name={get_device_name()}", flush=True)


def selfcheck() -> None:
    gates = load_gates()
    if int(gates.get("max_workers", 0)) != 5:
        raise SystemExit("max_workers")
    if gates["cuda_visible_devices"] != "0":
        raise SystemExit("cuda_visible_devices")
    if gates["eligible"] != ["s1_k5_nocrutches", "s1_zerometa"]:
        raise SystemExit("eligible arms")
    if gates["stage"] != "stage2e_stable_fairness":
        raise SystemExit("stage")
    if gates["repeat_arm"] != "s1_zerometa":
        raise SystemExit("repeat_arm")
    identity = world_identity(gates)
    if not identity["world_matches_gates"]:
        raise SystemExit(f"world identity {identity}")
    oracle = oracle_ok(gates)
    if not oracle["pass"]:
        raise SystemExit(f"oracle {oracle}")
    if abs(float(BASIN_TAU) - 0.0975) > 5e-4:
        raise SystemExit(f"basin tau {BASIN_TAU}")
    if audit_sources():
        raise SystemExit(f"audit {audit_sources()}")
    if get_device().type != "cuda" or not torch.cuda.is_available():
        raise SystemExit(f"CUDA required; device={get_device()}")
    split = SplitTrunkEncoder(False).to(get_device())
    assert_disjoint_trunks(split)
    if int(split.emb.num_embeddings) != VOCAB:
        raise SystemExit(f"vocab {split.emb.num_embeddings}")
    if int(split.pos.num_embeddings) != MAX_LEN:
        raise SystemExit(f"pos width {split.pos.num_embeddings}")
    if gates["torch"]["device"] != "cuda:0":
        raise SystemExit("gates device")
    if int(gates["fit"]["epochs"]) != 48:
        raise SystemExit("epochs")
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
        print(json.dumps({"selfcheck": "ok_pre_prereg", "gate_hash": digest, "compute": device_report()}, indent=2))
        return
    print(json.dumps({"selfcheck": "ok", "gate_hash": digest, "compute": device_report()}, indent=2))


def _plumbing_s1_k5_metadata(gates: dict) -> dict:
    """Assertion 2: S1-K5 strips subject_indices, invariant to current-role scramble, M_learned gets grads."""
    seed_val = 10_000 * 209 + 21
    torch.manual_seed(seed_val)
    torch.cuda.manual_seed_all(seed_val)
    encoder = SplitTrunkEncoder(False).to(get_device())
    transition = StableTransition().to(get_device())
    free_mu = FreePrototypeBank(seed=209).to(get_device())
    episodes = train_epoch(209, 0, regime="random_distractor")[:16]
    episodes_scrambled = []
    for ep in episodes:
        clone = dict(ep)
        r = np.asarray(ep["roles"], dtype=np.int64).copy()
        r[0] = (int(r[0]) + 5) % N_SLOTS
        clone["roles"] = r
        clone["subject_indices"] = np.zeros_like(ep["subject_indices"])
        episodes_scrambled.append(clone)
    inv = gates["invariance"]
    cw, uw, iw = float(inv["cross_weight"]), float(inv["uniformity_weight"]), float(inv["isometry_weight"])

    torch.manual_seed(seed_val + 99)
    torch.cuda.manual_seed_all(seed_val + 99)
    parts_off = stable_parts(
        encoder,
        transition,
        episodes,
        free_mu=free_mu,
        arm="s1_k5_nocrutches",
        scramble_current_roles=False,
        scramble_subject_indices=False,
    )
    loss_off = stable_loss(parts_off, cw, uw, iw, arm="s1_k5_nocrutches")
    val_off = float(loss_off.item())

    torch.manual_seed(seed_val + 99)
    torch.cuda.manual_seed_all(seed_val + 99)
    parts_on = stable_parts(
        encoder,
        transition,
        episodes_scrambled,
        free_mu=free_mu,
        arm="s1_k5_nocrutches",
        scramble_current_roles=True,
        scramble_subject_indices=True,
    )
    loss_on = stable_loss(parts_on, cw, uw, iw, arm="s1_k5_nocrutches")
    val_on = float(loss_on.item())

    gap = float(abs(val_off - val_on))
    if gap > 0.0:
        raise SystemExit(f"S1-K5 metadata scramble changed loss: gap={gap}")

    encoder.zero_grad(set_to_none=True)
    transition.zero_grad(set_to_none=True)
    free_mu.zero_grad(set_to_none=True)
    loss_off.backward()
    m_grad = float(free_mu.raw.grad.detach().norm().item()) if free_mu.raw.grad is not None else 0.0
    if not (m_grad > 0.0):
        raise SystemExit(f"S1-K5 M_learned received zero grad: {m_grad}")
    active = active_grad_param_count([encoder, transition, free_mu])
    return {
        "arm": "s1_k5_nocrutches",
        "total_loss_off": val_off,
        "total_loss_on": val_on,
        "total_loss_gap": gap,
        "free_mu_grad_norm": m_grad,
        "active_grad_params": active,
        "pass": True,
    }


def _plumbing_s1_zerometa_parity(gates: dict) -> dict:
    """Assertion 3: S1-ZeroMeta invariant to scrambling current_roles, noun_ids, subject_indices, AND law_ids."""
    seed_val = 10_000 * 209 + 22
    torch.manual_seed(seed_val)
    torch.cuda.manual_seed_all(seed_val)
    encoder = SplitTrunkEncoder(False).to(get_device())
    transition = StableTransition().to(get_device())
    episodes = train_epoch(209, 0, regime="random_distractor")[:16]
    episodes_scrambled = []
    for ep in episodes:
        clone = dict(ep)
        r = np.asarray(ep["roles"], dtype=np.int64).copy()
        r[0] = (int(r[0]) + 5) % N_SLOTS
        clone["roles"] = r
        clone["noun"] = (int(ep["noun"]) + 7) % 24
        clone["subject_indices"] = np.zeros_like(ep["subject_indices"])
        clone["law"] = "stay" if ep.get("law") != "stay" else "mirror"
        episodes_scrambled.append(clone)
    inv = gates["invariance"]
    cw, uw, iw = float(inv["cross_weight"]), float(inv["uniformity_weight"]), float(inv["isometry_weight"])

    torch.manual_seed(seed_val + 99)
    torch.cuda.manual_seed_all(seed_val + 99)
    parts_off = stable_parts(
        encoder,
        transition,
        episodes,
        arm="s1_zerometa",
        scramble_current_roles=False,
        scramble_subject_indices=False,
        scramble_nouns=False,
        scramble_laws=False,
    )
    loss_off = stable_loss(parts_off, cw, uw, iw, arm="s1_zerometa")
    val_off = float(loss_off.item())

    torch.manual_seed(seed_val + 99)
    torch.cuda.manual_seed_all(seed_val + 99)
    parts_on = stable_parts(
        encoder,
        transition,
        episodes_scrambled,
        arm="s1_zerometa",
        scramble_current_roles=True,
        scramble_subject_indices=True,
        scramble_nouns=True,
        scramble_laws=True,
    )
    loss_on = stable_loss(parts_on, cw, uw, iw, arm="s1_zerometa")
    val_on = float(loss_on.item())

    gap = float(abs(val_off - val_on))
    if gap > 0.0:
        raise SystemExit(f"S1-ZeroMeta scramble changed loss: gap={gap}")

    encoder.zero_grad(set_to_none=True)
    transition.zero_grad(set_to_none=True)
    loss_off.backward()
    mu_grad = sum(
        float(p.grad.detach().norm().item())
        for name, p in encoder.named_parameters()
        if ("mu_trunk" in name or name == "w_mu.weight") and p.grad is not None
    )
    if mu_grad != 0.0:
        raise SystemExit(f"S1-ZeroMeta mu_trunk received grad: {mu_grad}")
    active = active_grad_param_count([encoder, transition])
    causal_tf_params = int(gates.get("causal_tf_core_params", 85776))
    if active > causal_tf_params:
        raise SystemExit(f"S1-ZeroMeta active params {active} > Causal TF {causal_tf_params}")
    return {
        "arm": "s1_zerometa",
        "total_loss_off": val_off,
        "total_loss_on": val_on,
        "total_loss_gap": gap,
        "mu_trunk_grad_norm": mu_grad,
        "active_grad_params": active,
        "pass": True,
    }


def plumbing() -> None:
    gates = load_gates()
    if not world_identity(gates)["world_matches_gates"]:
        raise SystemExit("world sha mismatch")
    if torch.__version__ != gates["torch"]["version"]:
        raise SystemExit(f"torch {torch.__version__}")
    report = device_report()
    if report["gpu_name"] != gates["torch"]["gpu_name"]:
        raise SystemExit(f"gpu_name {report['gpu_name']}")
    started = time.time()

    # Assertion 1: Pre-cache == streaming bit-for-bit.
    precache = verify_precache_equals_streaming(
        seed=209,
        n_epochs=int(gates["fit"]["epochs"]),
        regime=str(gates["fit"]["train_regime"]),
        device=get_device(),
    )
    if not precache["pass"]:
        raise SystemExit(f"pre-cache != streaming: {precache}")

    # Assertions 2 & 3: Metadata isolation + M_learned grad + ZeroMeta parity.
    k5_check = _plumbing_s1_k5_metadata(gates)
    zm_check = _plumbing_s1_zerometa_parity(gates)

    # Assertion 4: Readout match, spectral stability, future_peek (init + post 1-ep).
    torch.manual_seed(10_000 * 209 + 3)
    torch.cuda.manual_seed_all(10_000 * 209 + 3)
    encoder = SplitTrunkEncoder(False).to(get_device())
    transition = StableTransition().to(get_device())
    episodes = train_epoch(209, 0, regime="random_distractor")[:8]
    roll_pre = rollout_stable(encoder, transition, episodes)
    mixed_pre = torch.from_numpy(roll_pre["mixed"]).to(get_device(), dtype=torch.float32)
    spec_pre = spectral_autopsy(transition, mixed_sample=mixed_pre)
    transition.bank.assert_stable(mixed=mixed_pre, tol=1e-5)
    peek_init = future_peek_delta(encoder, transition, episodes[0])
    if float(peek_init) > 1e-5:
        raise SystemExit(f"future_peek init {peek_init}")
    match_init = train_eval_logits_match(encoder, transition, episodes, arm="s1_zerometa")
    if match_init != 0.0:
        raise SystemExit(f"train_eval_logits_match init {match_init}")

    timed = json.loads(json.dumps(gates))
    timed["fit"]["epochs"] = 1
    mu = cabinets_with_null(209)
    sig = role_codes()
    b_k5 = fit_arm("s1_k5_nocrutches", 209, timed, mu, sig)
    b_zm = fit_arm("s1_zerometa", 209, timed, mu, sig)

    roll_k5 = rollout_stable(b_k5["encoder"], b_k5["transition"], episodes)
    mixed_k5 = torch.from_numpy(roll_k5["mixed"]).to(get_device(), dtype=torch.float32)
    spec_k5 = spectral_autopsy(b_k5["transition"], mixed_sample=mixed_k5)
    b_k5["transition"].bank.assert_stable(mixed=mixed_k5, tol=1e-5)

    roll_zm = rollout_stable(b_zm["encoder"], b_zm["transition"], episodes)
    mixed_zm = torch.from_numpy(roll_zm["mixed"]).to(get_device(), dtype=torch.float32)
    spec_zm = spectral_autopsy(b_zm["transition"], mixed_sample=mixed_zm)
    b_zm["transition"].bank.assert_stable(mixed=mixed_zm, tol=1e-5)

    match_k5 = train_eval_logits_match(
        b_k5["encoder"], b_k5["transition"], episodes, arm="s1_k5_nocrutches", free_mu=b_k5["free_mu"]
    )
    match_zm = train_eval_logits_match(b_zm["encoder"], b_zm["transition"], episodes, arm="s1_zerometa")
    if match_k5 != 0.0 or match_zm != 0.0:
        raise SystemExit(f"train_eval_logits_match post k5={match_k5} zm={match_zm}")

    peek_k5 = float(b_k5["future_peek"])
    peek_zm = float(b_zm["future_peek"])
    if peek_k5 > 1e-5 or peek_zm > 1e-5:
        raise SystemExit(f"future_peek post k5={peek_k5} zm={peek_zm}")

    # Assertion 5: Log total + active-gradient param counts vs Causal TF-85k.
    causal_tf_params = int(gates.get("causal_tf_core_params", 85776))
    counts = {
        "s1_k5_core": int(b_k5["core_n_params"]),
        "s1_k5_free_mu": int(b_k5["free_mu_n_params"]),
        "s1_k5_total": int(b_k5["total_n_params"]),
        "s1_k5_active_grad": int(b_k5["active_grad_params"]),
        "s1_zerometa_core": int(b_zm["core_n_params"]),
        "s1_zerometa_total": int(b_zm["total_n_params"]),
        "s1_zerometa_active_grad": int(b_zm["active_grad_params"]),
        "causal_tf_85k": causal_tf_params,
    }
    elapsed = time.time() - started
    print(
        json.dumps(
            {
                "seed": 209,
                "precache": precache,
                "s1_k5_metadata_check": k5_check,
                "s1_zerometa_parity_check": zm_check,
                "train_eval_logits_match_init": match_init,
                "train_eval_logits_match_post_k5": match_k5,
                "train_eval_logits_match_post_zerometa": match_zm,
                "spectral_pre": spec_pre,
                "spectral_post_1ep_k5": spec_k5,
                "spectral_post_1ep_zerometa": spec_zm,
                "future_peek_init": float(peek_init),
                "future_peek_post_1ep_k5": peek_k5,
                "future_peek_post_1ep_zerometa": peek_zm,
                "param_counts": counts,
                "s1_k5_one_epoch_loss": float(b_k5["loss"][0]),
                "s1_k5_free_mu_moved": b_k5["free_mu_moved"],
                "s1_zerometa_one_epoch_loss": float(b_zm["loss"][0]),
                "peak_vram_bytes": max(int(b_k5.get("peak_vram_bytes") or 0), int(b_zm.get("peak_vram_bytes") or 0)),
                "plumbing_seconds": elapsed,
                "anchors": load_locked_anchors(),
                "compute": report,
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
    k5 = record["arms"]["s1_k5_nocrutches"]
    zm = record["arms"]["s1_zerometa"]
    print(
        json.dumps(
            {
                "seed": seed,
                "repeat": repeat,
                "seconds": record["seconds"],
                "peak_vram_bytes": record.get("peak_vram_bytes"),
                "s1_k5_hard_next": k5["held"]["hard_next"],
                "s1_zerometa_hard_next": zm["held"]["hard_next"],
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
    repeat_arm = str(gates.get("repeat_arm", "s1_zerometa"))
    first = [row for row in records if row["seed"] == int(gates["repeat_seed"])][0]
    gap = abs(first["arms"][repeat_arm]["held"]["primary"] - repeat["arms"][repeat_arm]["held"]["primary"])
    if gap > 1e-4:
        verdict["hard_fails"] = sorted(set(verdict["hard_fails"] + ["repeat_mismatch"]))
        verdict["overall"] = "FAIL"
    report = device_report()
    peak = max(int(rec.get("peak_vram_bytes") or 0) for rec in records + [repeat, blind])
    wall = sum(float(rec.get("seconds") or 0) for rec in records + [repeat, blind])
    anchors = load_locked_anchors()
    payload = {
        "gate_hash": gate_hash(gates),
        "stage": gates["stage"],
        "torch": torch.__version__,
        "torch_wheel": gates["torch"]["wheel"],
        "threads": 1,
        "max_workers": int(gates.get("max_workers", 5)),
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
    gates = require_preregistered()
    workers = int(gates.get("max_workers", 5))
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
    errors = [r for r in results if isinstance(r, dict) and "error" in r]
    print(
        json.dumps(
            {
                "pool_complete": len(errors) == 0,
                "max_workers": workers,
                "n_jobs": len(pending),
                "n_errors": len(errors),
                "wall_seconds": time.time() - started,
                "results": results,
            },
            indent=2,
        )
    )
    if errors:
        raise SystemExit(1)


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
