"""CLI runner for Stage 3b ProPara RLS Invention (GPU 1, max_workers=3 spawn)."""

from __future__ import annotations

import copy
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

import torch

torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

from imm_stage3a_realworld.dataset import load_propara
from imm_stage3b_propara_rls.campaign import (
    DEFAULT_RAW_DIR,
    PREREG_PATH,
    PUBLIC_PATH,
    SEED_DIR,
    gate_hash,
    load_gates,
    load_locked_stage3a_anchors,
    pool_seeds,
    require_preregistered,
    run_seed,
)
from imm_stage3b_propara_rls.model import (
    AffineStableRLSModel,
    assert_non_emb_band,
    compute_rls_train_loss,
    device_report,
    future_peek_rls,
    get_device,
    group_trajectories,
    seed_torch,
    set_device,
    verify_affine_identity,
    verify_y_test_invariance,
)
from imm_stage3b_propara_rls.pool_jobs import score_seed_job

set_device("cuda:0")
print(f"[imm_stage3b_propara_rls] device={get_device()} rep={device_report()['gpu_name']}", flush=True)


def selfcheck() -> None:
    gates = load_gates()
    assert gates["cuda_visible_devices"] == "1"
    assert int(gates["max_workers"]) == 3
    assert torch.__version__ == gates["torch_version"]
    assert device_report()["gpu_name"] == gates["gpu_name"]
    bundle = load_propara(raw_dir=DEFAULT_RAW_DIR, seed=209, add_negatives=True, strict_sha=True)
    assert bundle.dataset_sha == gates["dataset"]["expected_dataset_sha"]
    m = AffineStableRLSModel(bundle.vocab_size, len(bundle.train_entities), ff=int(gates["ff"]))
    pinfo = assert_non_emb_band(m)
    digest = gate_hash(gates)
    status = "ok" if (PREREG_PATH.exists() and digest in PREREG_PATH.read_text()) else "ok_pre_prereg"
    print(
        json.dumps(
            {
                "selfcheck": status,
                "gate_hash": digest,
                "dataset_sha": bundle.dataset_sha,
                "params": pinfo,
                "compute": device_report(),
            },
            indent=2,
        )
    )


def plumbing() -> None:
    gates = load_gates()
    bundle = load_propara(raw_dir=DEFAULT_RAW_DIR, seed=209, add_negatives=True, strict_sha=True)
    assert bundle.dataset_sha == gates["dataset"]["expected_dataset_sha"]
    device = get_device()
    train_ents = sorted(bundle.train_entities)
    entity_to_id = {e: i for i, e in enumerate(train_ents)}
    seed_torch(10_000 * 209 + int(gates["arm_seed"]))
    model = AffineStableRLSModel(
        bundle.vocab_size,
        len(train_ents),
        ff=int(gates["ff"]),
        d_sigma=int(gates["d_sigma"]),
        d_mu=int(gates["d_mu"]),
        h_dim=int(gates["h_dim"]),
        n_ops=int(gates["n_ops"]),
        s_init=float(gates["s_init"]),
    ).to(device)
    pinfo = assert_non_emb_band(model)
    model.transition.bank.assert_stable(tol=1e-5)

    train_trajs = group_trajectories(bundle.train, entity_to_id)[:16]
    test_trajs = group_trajectories(bundle.test, entity_to_id)
    held_trajs = [tr for tr in test_trajs if not tr["is_seen"] and tr["length"] >= 2]
    probe_traj = held_trajs[0]

    # Assertion 4: exact affine identity check
    affine_err = verify_affine_identity(model, train_trajs, device)
    if affine_err >= 1e-5:
        raise SystemExit(f"affine identity violation: {affine_err}")

    # Assertion 5a: y_t scramble invariance in training loss
    model.train()
    l_off, _ = compute_rls_train_loss(model, train_trajs, device, beta_self_cons=float(gates["fit"]["beta_self_cons"]), scramble_cur_y=False)
    l_on, _ = compute_rls_train_loss(model, train_trajs, device, beta_self_cons=float(gates["fit"]["beta_self_cons"]), scramble_cur_y=True)
    yt_gap = float((l_off - l_on).abs().item())
    if yt_gap != 0.0:
        raise SystemExit(f"cur_y scramble changed training loss: {yt_gap}")

    # Assertion 2: ZERO grad + y_test scramble invariance inside RLS solver
    y_test_gap = verify_y_test_invariance(model, bundle.test, entity_to_id)
    if y_test_gap != 0.0:
        raise SystemExit(f"y_test scramble changed invented m*: {y_test_gap}")

    # Assertion 3: future_peek init
    peek_init = future_peek_rls(model, probe_traj, device)
    if peek_init > 1e-5:
        raise SystemExit(f"future_peek_rls init violation: {peek_init}")

    # 1-epoch end-to-end smoke test
    smoke_gates = copy.deepcopy(gates)
    smoke_gates["fit"]["epochs"] = 1
    smoke_rec = run_seed(209, smoke_gates, scored=False)
    anchors = load_locked_stage3a_anchors(gates["scored_seeds"])
    print(
        json.dumps(
            {
                "seed": 209,
                "dataset_sha": bundle.dataset_sha,
                "params": pinfo,
                "affine_identity_err": affine_err,
                "cur_y_train_scramble_gap": yt_gap,
                "y_test_rls_scramble_gap": y_test_gap,
                "future_peek_init": peek_init,
                "smoke_1ep": {
                    "future_peek": smoke_rec["future_peek"],
                    "spectral": smoke_rec["spectral"],
                    "dev_selection": smoke_rec["dev_selection"],
                    "rls_off_held_acc": smoke_rec["modes"]["rls_off"]["metrics"]["slices"]["held"]["acc"],
                    "rls_ep_held_acc": smoke_rec["modes"]["rls_on_episodic"]["metrics"]["slices"]["held"]["acc"],
                    "rls_per_held_acc": smoke_rec["modes"]["rls_on_persistent"]["metrics"]["slices"]["held"]["acc"],
                    "mdl_auroc_t1": smoke_rec["modes"]["rls_on_persistent"]["mdl"].get("step_t_ge_1_mdl_auroc"),
                },
                "stage3a_anchors_summary": {
                    k: {"non_emb": v["params_non_emb"], "overall": v["slices"]["overall"]["acc"], "held": v["slices"]["held"]["acc"]}
                    for k, v in anchors.items()
                },
                "compute": device_report(),
            },
            indent=2,
        )
    )


def run_pool() -> None:
    gates = require_preregistered()
    workers = int(gates["max_workers"])
    jobs = [(int(s), False) for s in gates["scored_seeds"]]
    jobs.append((int(gates["repeat_seed"]), True))
    jobs.append((int(gates["blind_seed"]), False))
    pending = []
    for s, r in jobs:
        fname = f"seed_{s}_repeat.json" if r else f"seed_{s}.json"
        if not (SEED_DIR / fname).exists():
            pending.append((s, r))
    if not pending:
        print(json.dumps({"pool": "already_complete"}))
        return
    ctx = mp.get_context("spawn")
    started = time.time()
    results = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
        futs = {pool.submit(score_seed_job, j): j for j in pending}
        for fut in as_completed(futs):
            job = futs[fut]
            try:
                res = fut.result()
                results.append(res)
                print(json.dumps({"pool_done": res, "job": job}), flush=True)
            except Exception as exc:
                err = {"seed": job[0], "repeat": job[1], "error": f"{type(exc).__name__}: {exc}"}
                results.append(err)
                print(json.dumps({"pool_error": err, "job": job}), flush=True)
    errors = [r for r in results if isinstance(r, dict) and "error" in r]
    print(json.dumps({"pool_complete": len(errors) == 0, "wall_seconds": time.time() - started, "n_errors": len(errors), "results": results}, indent=2))
    if errors:
        raise SystemExit(1)


def assemble() -> None:
    gates = require_preregistered()
    records = [json.loads((SEED_DIR / f"seed_{int(s)}.json").read_text()) for s in gates["scored_seeds"]]
    repeat = json.loads((SEED_DIR / f"seed_{int(gates['repeat_seed'])}_repeat.json").read_text())
    blind = json.loads((SEED_DIR / f"seed_{int(gates['blind_seed'])}.json").read_text())

    first = [r for r in records if r["seed"] == int(gates["repeat_seed"])][0]
    repeat_gap = abs(
        first["modes"]["rls_on_persistent"]["metrics"]["slices"]["overall"]["acc"]
        - repeat["modes"]["rls_on_persistent"]["metrics"]["slices"]["overall"]["acc"]
    )
    if repeat_gap > float(gates["repeat_gap_max"]):
        raise SystemExit(f"repeat_gap {repeat_gap} > {gates['repeat_gap_max']}")

    pooled = pool_seeds(records, gates)
    peak_vram = max(int(r["peak_vram_bytes"]) for r in records + [repeat, blind])
    wall_sum = sum(float(r["seconds"]) for r in records + [repeat, blind])
    payload = {
        "stage": gates["stage"],
        "gate_hash": gate_hash(gates),
        "dataset_sha": records[0]["dataset_sha"],
        "gpu_name": device_report()["gpu_name"],
        "cuda_version": device_report()["cuda_version"],
        "torch": torch.__version__,
        "max_workers": int(gates["max_workers"]),
        "threads": 1,
        "peak_vram_bytes": peak_vram,
        "peak_vram_mib": peak_vram / (1024**2),
        "wall_clock_seconds": wall_sum,
        "repeat_gap": repeat_gap,
        "pooled": pooled,
        "blind": blind,
        "repeat": repeat,
        "seeds": records,
        "public_beat_claim": False,
        "is_general_model": False,
        "plumbing_excluded": True,
    }
    PUBLIC_PATH.parent.mkdir(parents=True, exist_ok=True)
    PUBLIC_PATH.write_text(json.dumps(payload, indent=2, sort_keys=True))
    print(
        json.dumps(
            {
                "assembled": str(PUBLIC_PATH),
                "repeat_gap": repeat_gap,
                "peak_vram_mib": payload["peak_vram_mib"],
                "wall_clock_seconds": wall_sum,
                "rls_off_held": pooled["modes"]["rls_off"]["slices"]["held"],
                "rls_ep_held": pooled["modes"]["rls_on_episodic"]["slices"]["held"],
                "rls_per_held": pooled["modes"]["rls_on_persistent"]["slices"]["held"],
                "paired_vs_rls_off_held": pooled["paired_vs_rls_off"]["rls_on_persistent"]["held"],
                "mdl_per": pooled["modes"]["rls_on_persistent"]["mdl"],
            },
            indent=2,
        )
    )


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "selfcheck"
    if cmd == "selfcheck":
        selfcheck()
    elif cmd == "plumbing":
        plumbing()
    elif cmd == "pool":
        run_pool()
    elif cmd == "judge":
        assemble()
    else:
        raise SystemExit(f"unknown command {cmd}")


if __name__ == "__main__":
    main()
