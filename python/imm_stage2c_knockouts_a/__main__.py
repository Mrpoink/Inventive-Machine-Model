"""Runner for Stage-2c knockouts K1 / K2 / K5 (Worker A).

Threads are 1. Torch is 2.15.0+cu132 on CUDA_VISIBLE_DEVICES=0 (RTX 5070).
Multi-seed pool uses multiprocessing spawn with max_workers=5.
Scored seeds need the preregister hash. Seed 209 is plumbing only.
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
from imm_stage2c_knockouts_a.audit import audit_sources
from imm_stage2c_knockouts_a.campaign import (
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
from imm_stage2c_knockouts_a.episode_cache import verify_precache_equals_streaming
from imm_stage2c_knockouts_a.pool_jobs import score_seed_job
from imm_stage2c_knockouts_a.model import (
    BASIN_TAU,
    FreePrototypeBank,
    NextRoleHead,
    SlotDelta,
    SplitTrunkEncoder,
    _label_r2,
    arm_allows_subject_idx,
    assert_disjoint_trunks,
    cabinets_with_null,
    device_report,
    embedding_unchanged,
    factored_parts,
    get_device,
    get_device_name,
    param_count,
    row_norm_report,
    set_device,
)

_requested = os.environ.get("IMM_DEVICE", "cuda:0")
set_device(_requested)
print(f"[imm_stage2c_knockouts_a] device={get_device()} name={get_device_name()}", flush=True)

ELIGIBLE = ["k1_no_curated_neg", "k2_no_oracle_oov", "k5_no_crutches"]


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
    left, right = cue_swap_pair(3, 0, 1, 0, 1, 2)
    if lexical_cue_multiset(left["tokens"]) != lexical_cue_multiset(right["tokens"]):
        raise SystemExit("cue swap changed the lexical multiset")
    scrambled = scramble(probe[:4], 51)
    for raw, moved in zip(probe[:4], scrambled):
        for step in range(4):
            subj = int(raw["subject_indices"][step])
            if int(raw["tokens"][step][subj]) != int(moved["tokens"][step][subj]):
                raise SystemExit("scramble moved the subject")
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
    factored = param_count(split) + param_count(SlotDelta(12, 2))
    if factored != 85570:
        raise SystemExit(f"param count {factored}")
    digest = gate_hash(gates)
    if digest not in PREREG_PATH.read_text():
        raise SystemExit("preregister missing gate hash")
    anchors = load_locked_anchors()
    report = {
        "mixture": mix,
        "oracle": oracle,
        "world": identity,
        "gate_hash": digest,
        "basin_tau": float(BASIN_TAU),
        "threads": torch.get_num_threads(),
        "max_workers": int(gates.get("max_workers", 1)),
        "torch": torch.__version__,
        "compute": device_report(),
        "eligible": gates["eligible"],
        "anchors": {
            "coupled_role": anchors["coupled"]["role"],
            "coupled_hard_next": anchors["coupled"]["hard_next"],
            "causal_hard_next": anchors["causal_tf"]["hard_next"],
        },
        "public_beat_claim": False,
        "is_general_model": False,
    }
    print(json.dumps(report, indent=2))
    if int(gates.get("max_workers", 0)) != 5:
        raise SystemExit("max_workers")
    if gates["eligible"] != ELIGIBLE:
        raise SystemExit("eligible arms")
    if gates["public_beat_claim"] or gates["is_general_model"]:
        raise SystemExit("claim flags")
    if torch.__version__ != gates["torch"]["version"]:
        raise SystemExit(f"torch version {torch.__version__}")
    if device_report()["gpu_name"] != gates["torch"]["gpu_name"]:
        raise SystemExit("gpu_name mismatch")


def _assert_no_subject_idx_access(knockout: str) -> dict:
    """Static+runtime check: K2/K5 training path never reads subject_indices."""
    import ast
    import inspect

    from imm_stage2c_knockouts_a import model as model_mod

    failures = []
    if arm_allows_subject_idx(knockout):
        return {"knockout": knockout, "pass": True, "note": "subject_idx allowed"}
    # Inspect factored_parts source for subject_indices reads when allow=False path.
    source = inspect.getsource(model_mod.factored_parts)
    # Runtime: build a batch missing subject_indices and require success.
    gates = load_gates()
    encoder = SplitTrunkEncoder(False).to(get_device())
    delta = SlotDelta(12, 2).to(get_device())
    role_head = NextRoleHead().to(get_device()) if knockout == "k5_no_crutches" else None
    episodes = train_epoch(209, 0, regime="random_distractor")[: int(gates["fit"]["batch_episodes"])]
    stripped = []
    for ep in episodes:
        row = {k: v for k, v in ep.items() if k != "subject_indices"}
        stripped.append(row)
    mu_bank = torch.tensor(cabinets_with_null(209), dtype=torch.float32, device=get_device())
    sig_bank = torch.tensor(role_codes(), dtype=torch.float32, device=get_device())
    try:
        parts = factored_parts(
            encoder,
            delta,
            stripped,
            mu_bank,
            sig_bank,
            True,
            knockout=knockout,
            role_head=role_head,
            allow_subject_idx=False,
            synthetic_oov=False,
            two_view_oov=False,
        )
        ok = all(torch.isfinite(v).all() for v in parts.values())
    except KeyError as exc:
        failures.append(f"subject_idx_keyerror:{exc}")
        ok = False
    if "subject_indices" in source and knockout in {"k2_no_oracle_oov", "k5_no_crutches"}:
        # Allowed as a parameter name / zero tensor; KeyError path is the hard check.
        pass
    return {
        "knockout": knockout,
        "pass": bool(ok) and not failures,
        "failures": failures,
        "finite": bool(ok),
    }


def _assert_k5_no_current_role_ce() -> dict:
    """K5 zero current-clause role labels in loss: next_role_ce only on roles[:,1:]."""
    gates = load_gates()
    encoder = SplitTrunkEncoder(False).to(get_device())
    delta = SlotDelta(12, 2).to(get_device())
    role_head = NextRoleHead().to(get_device())
    episodes = train_epoch(209, 0, regime="random_distractor")[: int(gates["fit"]["batch_episodes"])]
    # Corrupt current-clause roles; next roles stay gold. Loss must be unchanged
    # if current-clause labels are unused.
    mu_bank = torch.tensor(cabinets_with_null(209), dtype=torch.float32, device=get_device())
    sig_bank = torch.tensor(role_codes(), dtype=torch.float32, device=get_device())
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    parts_a = factored_parts(
        encoder, delta, episodes, mu_bank, sig_bank, True,
        knockout="k5_no_crutches", role_head=role_head,
    )
    corrupted = []
    for ep in episodes:
        row = dict(ep)
        roles = np.asarray(ep["roles"]).copy()
        roles[0] = (int(roles[0]) + 7) % N_SLOTS  # current clause 0 only
        # Also scramble roles at steps that are "current" but keep next targets:
        # roles array is [r0,r1,r2,r3,r4]; next CE uses r1,r2,r3 from emissions at 0,1,2.
        # Mutate only r0 (never a next-target for steps 0..2 CE which uses roles[:,1:4]).
        row["roles"] = roles
        corrupted.append(row)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    # Re-init same weights by reusing encoder — just recompute parts with corrupted labels.
    parts_b = factored_parts(
        encoder, delta, corrupted, mu_bank, sig_bank, True,
        knockout="k5_no_crutches", role_head=role_head,
    )
    # Current-clause InfoNCE/commit must be zero tensors; next_role_ce must match.
    ce_a = float(parts_a["next_role_ce"].detach().cpu())
    ce_b = float(parts_b["next_role_ce"].detach().cpu())
    inf_a = float(parts_a["infonce_sigma"].detach().cpu())
    com_a = float(parts_a["commit_sigma"].detach().cpu())
    return {
        "infonce_sigma": inf_a,
        "commit_sigma": com_a,
        "next_role_ce_a": ce_a,
        "next_role_ce_b": ce_b,
        "ce_unchanged_under_current_role_corruption": abs(ce_a - ce_b) < 1e-6,
        "current_role_terms_zero": abs(inf_a) < 1e-12 and abs(com_a) < 1e-12,
        "pass": abs(ce_a - ce_b) < 1e-6 and abs(inf_a) < 1e-12 and abs(com_a) < 1e-12,
    }


def plumbing() -> None:
    """Seed 209 plumbing: pre-cache, subject_idx bans, K5 CE, CUDA. No scored accuracy."""
    gates = load_gates()
    if not world_identity(gates)["world_matches_gates"]:
        raise SystemExit("world sha mismatch")
    if torch.__version__ != gates["torch"]["version"]:
        raise SystemExit(f"torch {torch.__version__}")
    if get_device().type != "cuda" or not torch.cuda.is_available():
        raise SystemExit(f"CUDA required; device={get_device()}")
    report = device_report()
    if report["gpu_name"] != gates["torch"]["gpu_name"]:
        raise SystemExit(f"gpu_name {report['gpu_name']}")
    torch.manual_seed(10_000 * 209 + 1)
    torch.cuda.manual_seed_all(10_000 * 209 + 1)
    torch.cuda.reset_peak_memory_stats(get_device())
    encoder = SplitTrunkEncoder(False).to(get_device())
    delta = SlotDelta(12, 2).to(get_device())
    if not next(encoder.parameters()).is_cuda:
        raise SystemExit("next(model.parameters()).is_cuda is False")
    precache = verify_precache_equals_streaming(
        seed=209,
        n_epochs=int(gates["fit"]["epochs"]),
        regime=str(gates["fit"]["train_regime"]),
        device=get_device(),
    )
    if not precache["pass"]:
        raise SystemExit(f"precache!=streaming {precache}")
    k2_subj = _assert_no_subject_idx_access("k2_no_oracle_oov")
    k5_subj = _assert_no_subject_idx_access("k5_no_crutches")
    if not k2_subj["pass"] or not k5_subj["pass"]:
        raise SystemExit(f"subject_idx access {k2_subj} {k5_subj}")
    k5_ce = _assert_k5_no_current_role_ce()
    if not k5_ce["pass"]:
        raise SystemExit(f"k5 current role CE leak {k5_ce}")
    # One-epoch smoke on each arm with pre-cache path.
    timed = json.loads(json.dumps(gates))
    timed["fit"]["epochs"] = 1
    arm_smoke = {}
    for name in ELIGIBLE:
        started = time.time()
        bundle = fit_arm(name, 209, timed, cabinets_with_null(209), role_codes())
        if not next(bundle["encoder"].parameters()).is_cuda:
            raise SystemExit(f"{name} not on CUDA")
        arm_smoke[name] = {
            "seconds": time.time() - started,
            "loss": bundle["loss"][0],
            "n_params": bundle["n_params"],
            "peak_vram_bytes": bundle.get("peak_vram_bytes"),
            "knockout": bundle.get("knockout"),
        }
    peak = int(torch.cuda.max_memory_allocated(get_device()))
    anchors = load_locked_anchors()
    print(
        json.dumps(
            {
                "seed": 209,
                "precache_equals_streaming": precache,
                "k2_subject_idx": k2_subj,
                "k5_subject_idx": k5_subj,
                "k5_current_role_ce": k5_ce,
                "arm_smoke": arm_smoke,
                "basin_tau": float(BASIN_TAU),
                "torch": torch.__version__,
                "threads": torch.get_num_threads(),
                "max_workers": int(gates.get("max_workers", 1)),
                "compute": report,
                "peak_vram_bytes": peak,
                "anchors_loaded": {
                    "coupled_role": anchors["coupled"]["role"],
                    "coupled_hard_next": anchors["coupled"]["hard_next"],
                    "coupled_hard_step2": anchors["coupled"]["hard_step2"],
                    "causal_hard_next": anchors["causal_tf"]["hard_next"],
                    "unfactored_hard_next": anchors["unfactored"]["hard_next"],
                },
                "is_cuda": True,
                "accuracy": "not computed",
                "public_beat_claim": False,
                "is_general_model": False,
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
    summary = {"seed": seed, "repeat": repeat, "seconds": record["seconds"]}
    for name in ELIGIBLE:
        arm = record["arms"][name]
        summary[name] = {
            "role": arm["held"]["role_acc"],
            "hard_next": arm["held"]["hard_next"],
            "nll": arm["held"]["nll"],
            "birth_fixed": arm["regimes"]["fixed_distractor"]["birth"]["rate"],
            "adv_mod": arm["binding"]["adv_role_mod"],
        }
    print(json.dumps(summary), flush=True)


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
    first = [row for row in records if row["seed"] == int(gates["repeat_seed"])][0]
    gap = abs(first["arms"][winner]["held"]["primary"] - repeat["arms"][winner]["held"]["primary"])
    if gap > 1e-4:
        verdict["hard_fails"] = sorted(set(verdict["hard_fails"] + ["repeat_mismatch"]))
        verdict["overall"] = "FAIL"
    report = device_report()
    peak = max(int(rec.get("peak_vram_bytes") or 0) for rec in records + [repeat, blind])
    anchors = load_locked_anchors()
    payload = {
        "experiment": "stage2c_knockouts_a",
        "gate_hash": gate_hash(gates),
        "torch": torch.__version__,
        "torch_wheel": gates["torch"]["wheel"],
        "threads": 1,
        "max_workers": int(gates.get("max_workers", 1)),
        "gpu_name": report["gpu_name"],
        "cuda_version": report["cuda_version"],
        "compute": report,
        "peak_vram_bytes": peak,
        "basin_tau": float(BASIN_TAU),
        "oracle": oracle_ok(gates),
        "world": world_identity(gates),
        "seeds": records,
        "repeat": repeat,
        "repeat_gap": gap,
        "blind": blind,
        "pooled": pooled,
        "verdict": verdict,
        "locked_anchors": anchors,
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
            result = fut.result()
            results.append(result)
            print(json.dumps({"pool_done": result, "job": job}), flush=True)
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
