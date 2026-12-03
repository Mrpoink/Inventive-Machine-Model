"""CLI runner for Stage 3b ProPara Core Arms (GPU 0, max_workers=4 spawn)."""

from __future__ import annotations

import copy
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

import torch

torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

from imm_stage3a_realworld.dataset import load_propara
from imm_stage3b_propara_core.campaign import (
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
from imm_stage3b_propara_core.model import (
    ProParaStableGatedCoupling,
    ProParaStableZeroMeta,
    assert_non_emb_band,
    compute_batch_loss,
    device_report,
    future_peek_delta,
    get_device,
    group_trajectories,
    seed_torch,
    set_device,
    train_eval_logits_match,
)
from imm_stage3b_propara_core.pool_jobs import score_seed_job

set_device("cuda:0")
print(f"[imm_stage3b_propara_core] device={get_device()} rep={device_report()['gpu_name']}", flush=True)


def selfcheck() -> None:
    gates = load_gates()
    assert gates["cuda_visible_devices"] == "0"
    assert int(gates["max_workers"]) == 4
    assert torch.__version__ == gates["torch_version"]
    assert device_report()["gpu_name"] == gates["gpu_name"]
    bundle = load_propara(raw_dir=DEFAULT_RAW_DIR, seed=209, add_negatives=True, strict_sha=True)
    assert bundle.dataset_sha == gates["dataset"]["expected_dataset_sha"]
    m_zm = ProParaStableZeroMeta(bundle.vocab_size, ff=int(gates["ff"]["zerometa"]))
    m_gc = ProParaStableGatedCoupling(
        bundle.vocab_size,
        ff_sigma=int(gates["ff"]["gated_sigma"]),
        ff_mu=int(gates["ff"]["gated_mu"]),
        mu_grad_scale=float(gates["fit"]["mu_grad_scale"]),
    )
    p_zm = assert_non_emb_band(m_zm, "stable_zerometa")
    p_gc = assert_non_emb_band(m_gc, "stable_gated_coupling")
    digest = gate_hash(gates)
    status = "ok" if (PREREG_PATH.exists() and digest in PREREG_PATH.read_text()) else "ok_pre_prereg"
    print(
        json.dumps(
            {
                "selfcheck": status,
                "gate_hash": digest,
                "dataset_sha": bundle.dataset_sha,
                "params": {"stable_zerometa": p_zm, "stable_gated_coupling": p_gc},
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
    train_trajs = group_trajectories(bundle.train, bundle.vocab, bundle.train_entities)[:16]
    test_trajs = group_trajectories(bundle.test, bundle.vocab, bundle.train_entities)
    held_trajs = [tr for tr in test_trajs if not tr["is_seen"]]
    probe_traj = [tr for tr in held_trajs if tr["length"] >= 2][0]

    checks: dict[str, dict] = {}
    for arm in gates["arms"]:
        seed_torch(10_000 * 209 + int(gates["arm_seeds"][arm]))
        if arm == "stable_zerometa":
            m = ProParaStableZeroMeta(bundle.vocab_size, ff=int(gates["ff"]["zerometa"])).to(device)
        else:
            m = ProParaStableGatedCoupling(
                bundle.vocab_size,
                ff_sigma=int(gates["ff"]["gated_sigma"]),
                ff_mu=int(gates["ff"]["gated_mu"]),
                mu_grad_scale=float(gates["fit"]["mu_grad_scale"]),
            ).to(device)
        pinfo = assert_non_emb_band(m, arm)
        m.transition.bank.assert_stable(tol=1e-5)

        # Assertion 2: scrambling current-step labels y_t leaves loss bit-for-bit identical.
        m.train()
        l_off, fwd_off = compute_batch_loss(m, train_trajs, device, mu_unif_weight=float(gates["fit"]["mu_unif_weight"]), scramble_cur_y=False)
        l_on, _ = compute_batch_loss(m, train_trajs, device, mu_unif_weight=float(gates["fit"]["mu_unif_weight"]), scramble_cur_y=True)
        yt_gap = float((l_off - l_on).abs().item())
        if yt_gap != 0.0:
            raise SystemExit(f"cur_y scramble changed loss arm={arm} gap={yt_gap}")

        # Verify mu_e grad on GatedCoupling & OOV fallback mu_bar == 0 on held trajectory.
        mu_grad_norm = 0.0
        oov_mu_norm = 0.0
        if isinstance(m, ProParaStableGatedCoupling):
            m.zero_grad(set_to_none=True)
            l_off.backward()
            mu_grad_norm = sum(
                float(p.grad.detach().norm().item())
                for n, p in m.named_parameters()
                if ("mu_trunk" in n or n.startswith("w_mu")) and p.grad is not None
            )
            if not (mu_grad_norm > 0.0):
                raise SystemExit(f"GatedCoupling mu_e received zero grad: {mu_grad_norm}")
            with torch.no_grad():
                from imm_stage3b_propara_core.model import _pad_traj_batch
                tok, ent, _ny, _mk, is_seen = _pad_traj_batch([probe_traj], device)
                assert not bool(is_seen[0].item())
                oov_mu_norm = float(m.forward_trajs(tok, ent, is_seen)["mu"].abs().max().item())
                if oov_mu_norm != 0.0:
                    raise SystemExit(f"Held entity mu_bar != 0: {oov_mu_norm}")

        # Assertion 3: readout match + future_peek at init.
        match_init = train_eval_logits_match(m, train_trajs[:8])
        if match_init != 0.0:
            raise SystemExit(f"train_eval_logits_match init arm={arm} gap={match_init}")
        peek_init = future_peek_delta(m, probe_traj)
        if peek_init > 1e-5:
            raise SystemExit(f"future_peek init arm={arm} delta={peek_init}")

        checks[arm] = {
            "params": pinfo,
            "cur_y_scramble_gap": yt_gap,
            "mu_grad_norm": mu_grad_norm,
            "held_oov_mu_absmax": oov_mu_norm,
            "train_eval_logits_match_init": match_init,
            "future_peek_init": peek_init,
        }

    # 1-epoch end-to-end smoke test
    smoke_gates = copy.deepcopy(gates)
    smoke_gates["fit"]["epochs"] = 1
    smoke_rec = run_seed(209, smoke_gates, scored=False)
    for arm in gates["arms"]:
        a = smoke_rec["arms"][arm]
        checks[arm]["smoke_1ep_overall_acc"] = a["metrics"]["slices"]["overall"]["acc"]
        checks[arm]["smoke_1ep_held_acc"] = a["metrics"]["slices"]["held"]["acc"]
        checks[arm]["smoke_1ep_future_peek"] = a["future_peek"]
        checks[arm]["smoke_1ep_max_eig_mag"] = a["spectral"]["max_eig_mag"]
        checks[arm]["smoke_1ep_mixed_max_eig_mag"] = a["spectral"]["mixed_max_eig_mag"]
        checks[arm]["smoke_1ep_active_non_emb"] = a["params"]["active_non_emb"]

    anchors = load_locked_stage3a_anchors(gates["scored_seeds"])
    print(
        json.dumps(
            {
                "seed": 209,
                "dataset_sha": bundle.dataset_sha,
                "checks": checks,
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

    repeat_arm = str(gates["repeat_arm"])
    first = [r for r in records if r["seed"] == int(gates["repeat_seed"])][0]
    repeat_gap = abs(
        first["arms"][repeat_arm]["metrics"]["slices"]["overall"]["acc"]
        - repeat["arms"][repeat_arm]["metrics"]["slices"]["overall"]["acc"]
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
        "repeat_arm": repeat_arm,
        "repeat_gap": repeat_gap,
        "pooled": pooled["arms"],
        "pairwise_zerometa_vs_gated": pooled["pairwise_zerometa_vs_gated"],
        "anchors": pooled["anchors"],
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
                "zerometa_slices": pooled["arms"]["stable_zerometa"]["slices"],
                "gated_slices": pooled["arms"]["stable_gated_coupling"]["slices"],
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
