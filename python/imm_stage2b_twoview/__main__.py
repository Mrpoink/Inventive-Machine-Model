"""Runner for Stage-2b TwoView Coupled vs Detached.

Threads are 1. Torch is 2.15.0+cu132 on CUDA_VISIBLE_DEVICES=0 (RTX 5070).
Multi-seed pool uses multiprocessing spawn with max_workers=4.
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
from imm_stage2b_twoview.audit import audit_sources
from imm_stage2b_twoview.campaign import (
    PREREG_PATH,
    PUBLIC_PATH,
    SEED_DIR,
    fit_arm,
    gate_hash,
    judge,
    load_gates,
    oracle_ok,
    pool_seeds,
    require_preregistered,
    run_seed,
    score_latent,
    world_identity,
)
from imm_stage2b_twoview.model import (
    BASIN_TAU,
    device_report,
    get_device,
    get_device_name,
    set_device,
    SlotDelta,
    SplitTrunkEncoder,
    _label_r2,
    _synthetic_oov_twoview_parts,
    assert_disjoint_trunks,
    cabinets_with_null,
    embedding_unchanged,
    factored_parts,
    param_count,
    row_norm_report,
)

# Default to cuda:0 under CUDA_VISIBLE_DEVICES pin; allow IMM_DEVICE override.
_requested = os.environ.get("IMM_DEVICE", "cuda:0")
set_device(_requested)
print(f"[imm_stage2b_twoview] device={get_device()} name={get_device_name()}", flush=True)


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
    if not isinstance(probe[0]["tokens"], list) or len(probe[0]["tokens"]) != 4:
        raise SystemExit("tokens must be list-of-arrays length 4")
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
    gram = bank @ bank.T
    if float(np.max(np.abs(gram - np.eye(25)))) > 1e-6:
        raise SystemExit("null bank not orthonormal")
    factored = param_count(split) + param_count(SlotDelta(12, 2))
    if factored != 85570:
        raise SystemExit(f"param count {factored}")
    pad_only = torch.zeros((1, 8), dtype=torch.long, device=get_device())
    real = torch.tensor(
        np.asarray(probe[0]["tokens"][0])[None, :], dtype=torch.long, device=get_device()
    )
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    with torch.no_grad():
        mu_pad, sigma_pad, raw_pad = split(pad_only)
        mu, sigma, mu_raw = split(real)
    if not torch.isfinite(mu_pad).all() or not torch.isfinite(mu).all():
        raise SystemExit("nonfinite encode")
    energy = float(mu_raw.pow(2).sum(dim=-1).mean())
    dot = torch.sum(
        torch.cat([mu, torch.zeros_like(sigma)], dim=-1) * torch.cat([torch.zeros_like(mu), sigma], dim=-1),
        dim=-1,
    )
    held_frac = (gates["world"]["n_nouns"] - gates["world"]["held_nouns"][0]) / gates["world"]["n_nouns"]
    norms = split.emb.weight.detach()[1:].norm(dim=1)
    digest = gate_hash(gates)
    if digest not in PREREG_PATH.read_text():
        raise SystemExit("preregister missing gate hash")
    report = {
        "mixture": mix,
        "oracle": oracle,
        "world": identity,
        "train_episodes": len(probe),
        "full_null_params": factored,
        "dot_max": float(dot.abs().max()),
        "energy_mean": energy,
        "basin_tau": float(BASIN_TAU),
        "held_frac": held_frac,
        "row_norm_min": float(norms.min()),
        "row_norm_max": float(norms.max()),
        "gate_hash": digest,
        "n_cabinets_null": int(bank.shape[0]),
        "audit": audit_sources(),
        "threads": torch.get_num_threads(),
        "max_workers": int(gates.get("max_workers", 1)),
        "torch": torch.__version__,
        "torch_wheel": gates["torch"]["wheel"],
        "compute": device_report(),
        "epochs": int(gates["fit"]["epochs"]),
        "tau_perp_clip": gates["birth"]["tau_perp_clip"],
        "isometry_weight": gates["invariance"]["isometry_weight"],
        "eligible": gates["eligible"],
        "train_regime": gates["fit"]["train_regime"],
        "vocab": VOCAB,
        "max_len": MAX_LEN,
        "pad_encode_ok": bool(torch.isfinite(mu_pad).all()),
        "public_beat_claim": False,
        "is_general_model": False,
    }
    print(json.dumps(report, indent=2))
    if held_frac != 0.25:
        raise SystemExit("held fraction")
    if float(dot.abs().max()) > 1e-6:
        raise SystemExit("dot")
    if abs(float(norms.min()) - float(norms.max())) > 1e-5:
        raise SystemExit("row norms are not tied")
    if apply_law("mirror", 0) != 0 or apply_law("plus1", 15) != 0:
        raise SystemExit("law")
    if int(gates["threads"]) != 1 or torch.get_num_threads() != 1:
        raise SystemExit("threads")
    if int(gates.get("max_workers", 0)) != 4:
        raise SystemExit("max_workers")
    if gates["torch"]["device"] != "cuda:0":
        raise SystemExit("gates device")
    if int(gates["fit"]["epochs"]) != 48:
        raise SystemExit("epochs")
    if gates["eligible"] != ["twoview_coupled", "twoview_detached"]:
        raise SystemExit("eligible arms")
    if gates["fit"]["train_regime"] != "random_distractor":
        raise SystemExit("train regime")
    if gates["public_beat_claim"] or gates["is_general_model"]:
        raise SystemExit("claim flags")
    if int(N_SLOTS) != 16:
        raise SystemExit("slots")
    if torch.__version__ != gates["torch"]["version"]:
        raise SystemExit(f"torch version {torch.__version__}")
    if device_report()["gpu_name"] != gates["torch"]["gpu_name"]:
        raise SystemExit("gpu_name mismatch")
    del sigma_pad, raw_pad


def _twoview_only_grads(*, detach_context: bool) -> dict:
    """Backward only the four synthetic-OOV / two-view terms; report emb/pos/w_mu grads."""
    torch.manual_seed(10_000 * 209 + 7)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(10_000 * 209 + 7)
    encoder = SplitTrunkEncoder(False).to(get_device())
    flat = torch.zeros((8, MAX_LEN), dtype=torch.long, device=get_device())
    m_all = torch.tensor(cabinets_with_null(209), dtype=torch.float32, device=get_device())
    proj, nce, unif, pull = _synthetic_oov_twoview_parts(
        encoder,
        flat,
        m_all,
        8,
        detach_context=detach_context,
        context_regime="random_distractor",
    )
    loss = 0.25 * proj + 0.25 * nce + 0.05 * unif + 0.25 * pull
    encoder.zero_grad(set_to_none=True)
    loss.backward()
    emb_g = encoder.emb.weight.grad
    pos_g = encoder.pos.weight.grad
    wmu_g = encoder.w_mu.weight.grad
    trunk_g = None
    for name, param in encoder.named_parameters():
        if "mu_trunk" in name and param.grad is not None:
            val = float(param.grad.abs().max())
            trunk_g = val if trunk_g is None else max(trunk_g, val)
    return {
        "detach_context": bool(detach_context),
        "loss": float(loss.detach()),
        "emb_absmax": 0.0 if emb_g is None else float(emb_g.abs().max()),
        "pos_absmax": 0.0 if pos_g is None else float(pos_g.abs().max()),
        "w_mu_absmax": 0.0 if wmu_g is None else float(wmu_g.abs().max()),
        "mu_trunk_absmax": 0.0 if trunk_g is None else float(trunk_g),
        "emb_nonzero_rows": 0 if emb_g is None else int((emb_g.abs().sum(dim=1) > 0).sum()),
    }


def _nll_log_formula_check() -> dict:
    """Verify 16-way distance-softmax NLL matches Unfactored-85k log formula on seed 209."""
    codes = role_codes()[:, :2]
    temp = 0.25
    emission = codes[3] + np.array([0.01, -0.02], dtype=np.float64)
    nxt = 5
    diffs = codes - emission.reshape(1, -1)
    scores = -(diffs * diffs).sum(axis=1) / float(temp)
    scores = scores - scores.max()
    probs = np.exp(scores)
    probs = probs / probs.sum()
    nll = float(-np.log(max(probs[nxt], 1e-12)))
    # soft_mass hard-next path must agree on argmin distance.
    legacy, pred = soft_mass(emission, nxt, codes, temp)
    # score_latent instrument string contract
    roll = {
        "plane": np.tile(codes[3][None, None, :], (1, 4, 1)),
        "emission": np.tile(emission[None, None, :], (1, 4, 1)),
    }
    episode = {"law": "plus1", "roles": np.array([3, 4, 5, 6, 7], dtype=np.int64)}
    scored = score_latent([episode], roll, role_codes(), 5.3, temp)
    return {
        "nll": nll,
        "prob_true": float(probs[nxt]),
        "soft_mass_legacy": float(legacy),
        "hard_pred": int(pred),
        "instrument": scored["instrument"],
        "formula": "probs = softmax(-(||e - code_k||^2)/temp); nll = -log probs[true]",
        "matches_unfactored85k": scored["instrument"] == "imm_law_softmax_plus_distance16",
    }


def plumbing() -> None:
    """Seed 209 plumbing: shapes, detach grads, NLL log formula. No accuracy / no tuning."""
    gates = load_gates()
    if file_sha_mismatch(gates):
        raise SystemExit("world sha mismatch")
    if torch.__version__ != gates["torch"]["version"]:
        raise SystemExit(f"torch {torch.__version__}")
    if get_device().type != "cuda" or not torch.cuda.is_available():
        raise SystemExit(f"CUDA required for Stage 2b; device={get_device()}")
    report = device_report()
    if report["gpu_name"] != gates["torch"]["gpu_name"]:
        raise SystemExit(f"gpu_name {report['gpu_name']} != gates {gates['torch']['gpu_name']}")
    torch.manual_seed(10_000 * 209 + 1)
    torch.cuda.manual_seed_all(10_000 * 209 + 1)
    encoder = SplitTrunkEncoder(False).to(get_device())
    delta = SlotDelta(12, 2).to(get_device())
    if not next(encoder.parameters()).is_cuda:
        raise SystemExit("next(model.parameters()).is_cuda is False")
    n_params = param_count(encoder) + param_count(delta)
    if n_params != 85570:
        raise SystemExit(f"params {n_params}")
    episodes = train_epoch(209, 0, regime=str(gates["fit"]["train_regime"]))[
        : int(gates["fit"]["batch_episodes"])
    ]
    mu_bank = torch.tensor(cabinets_with_null(209), dtype=torch.float32, device=get_device())
    sig_bank = torch.tensor(role_codes(), dtype=torch.float32, device=get_device())
    parts = factored_parts(
        encoder,
        delta,
        episodes,
        mu_bank,
        sig_bank,
        True,
        synthetic_oov=True,
        synthetic_oov_per_batch=int(gates["fit"]["synthetic_oov_per_batch"]),
        synthetic_oov_weight=float(gates["fit"]["synthetic_oov_weight"]),
        oov_infonce_weight=float(gates["fit"]["oov_infonce_weight"]),
        oov_uniformity_weight=float(gates["fit"]["oov_uniformity_weight"]),
        two_view_oov=True,
        oov_twoview_weight=float(gates["fit"]["oov_twoview_weight"]),
        detach_context=True,
        context_regime=str(gates["fit"]["train_regime"]),
    )
    values = {key: float(value.detach().cpu()) for key, value in parts.items()}
    roles = torch.tensor(np.stack([ep["roles"] for ep in episodes]), dtype=torch.long, device=get_device())
    role_labels = roles[:, :4].reshape(-1)
    noun_labels = torch.tensor([ep["noun"] for ep in episodes], dtype=torch.long, device=get_device())[
        :, None
    ].expand(len(episodes), 4).reshape(-1)
    code = torch.randn(16, 48, device=get_device())
    full_leak = float(_label_r2(code[role_labels % 16], role_labels).detach().cpu())
    noise_leak = float(
        _label_r2(torch.randn(role_labels.shape[0], 48, device=get_device()), role_labels).detach().cpu()
    )
    noun_code = torch.randn(int(noun_labels.max().item()) + 1, 16, device=get_device())
    noun_leak = float(_label_r2(noun_code[noun_labels], noun_labels).detach().cpu())
    coupled_grads = _twoview_only_grads(detach_context=False)
    detached_grads = _twoview_only_grads(detach_context=True)
    if detached_grads["emb_absmax"] != 0.0 or detached_grads["pos_absmax"] != 0.0:
        raise SystemExit(f"detached emb/pos grads not zero: {detached_grads}")
    if detached_grads["w_mu_absmax"] <= 0.0 and detached_grads["mu_trunk_absmax"] <= 0.0:
        raise SystemExit(f"detached mu trunk/w_mu grads missing: {detached_grads}")
    if coupled_grads["emb_absmax"] <= 0.0:
        raise SystemExit(f"coupled emb grads unexpectedly zero: {coupled_grads}")
    nll_check = _nll_log_formula_check()
    if not nll_check["matches_unfactored85k"]:
        raise SystemExit(f"nll instrument {nll_check}")
    started = time.time()
    timed = json.loads(json.dumps(gates))
    timed["fit"]["epochs"] = 1
    bundle = fit_arm("twoview_detached", 209, timed, cabinets_with_null(209), role_codes())
    if not next(bundle["encoder"].parameters()).is_cuda:
        raise SystemExit("fit_arm encoder not on CUDA")
    elapsed = time.time() - started
    print(
        json.dumps(
            {
                "seed": 209,
                "terms": values,
                "n_params": n_params,
                "full_role_leak": full_leak,
                "noise_role": noise_leak,
                "full_noun_leak": noun_leak,
                "coupled_twoview_grads": coupled_grads,
                "detached_twoview_grads": detached_grads,
                "nll_log_formula": nll_check,
                "cross_weight": gates["invariance"]["cross_weight"],
                "uniformity_weight": gates["invariance"]["uniformity_weight"],
                "isometry_weight": gates["invariance"]["isometry_weight"],
                "oov_twoview_weight": gates["fit"]["oov_twoview_weight"],
                "train_regime": gates["fit"]["train_regime"],
                "one_epoch_seconds": elapsed,
                "one_epoch_loss": bundle["loss"][0],
                "basin_tau": float(BASIN_TAU),
                "norms": row_norm_report(bundle["encoder"]),
                "held_frozen": embedding_unchanged(bundle["encoder"], bundle["snapshot"]),
                "architecture": bundle["architecture"],
                "torch": torch.__version__,
                "torch_wheel": gates["torch"]["wheel"],
                "threads": torch.get_num_threads(),
                "max_workers": int(gates.get("max_workers", 1)),
                "compute": report,
                "is_cuda": True,
                "accuracy": "not computed",
                "public_beat_claim": False,
                "is_general_model": False,
            },
            indent=2,
        )
    )


def file_sha_mismatch(gates: dict) -> bool:
    return not world_identity(gates)["world_matches_gates"]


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
    coupled = record["arms"]["twoview_coupled"]
    detached = record["arms"]["twoview_detached"]
    print(
        json.dumps(
            {
                "seed": seed,
                "repeat": repeat,
                "seconds": record["seconds"],
                "compute": record.get("compute"),
                "coupled_role": coupled["held"]["role_acc"],
                "coupled_hard_next": coupled["held"]["hard_next"],
                "coupled_nll": coupled["held"]["nll"],
                "coupled_birth_fixed": coupled["regimes"]["fixed_distractor"]["birth"]["rate"],
                "coupled_adv_mod": coupled["binding"]["adv_role_mod"],
                "detached_role": detached["held"]["role_acc"],
                "detached_hard_next": detached["held"]["hard_next"],
                "detached_nll": detached["held"]["nll"],
                "detached_birth_fixed": detached["regimes"]["fixed_distractor"]["birth"]["rate"],
                "detached_adv_mod": detached["binding"]["adv_role_mod"],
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
    first = [row for row in records if row["seed"] == int(gates["repeat_seed"])][0]
    gap = abs(first["arms"][winner]["held"]["primary"] - repeat["arms"][winner]["held"]["primary"])
    if gap > 1e-4:
        verdict["hard_fails"] = sorted(set(verdict["hard_fails"] + ["repeat_mismatch"]))
        verdict["overall"] = "FAIL"
    report = device_report()
    payload = {
        "gate_hash": gate_hash(gates),
        "torch": torch.__version__,
        "torch_wheel": gates["torch"]["wheel"],
        "threads": 1,
        "max_workers": int(gates.get("max_workers", 1)),
        "gpu_name": report["gpu_name"],
        "cuda_version": report["cuda_version"],
        "compute": report,
        "basin_tau": float(BASIN_TAU),
        "oracle": oracle_ok(gates),
        "world": world_identity(gates),
        "seeds": records,
        "repeat": repeat,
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


def _pool_worker(job: tuple[int, bool]) -> dict:
    """Spawn worker: pin threads + CUDA_VISIBLE_DEVICES=0, then score one seed."""
    seed, repeat = job
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    set_device("cuda:0")
    if not torch.cuda.is_available() or get_device().type != "cuda":
        raise RuntimeError(f"worker seed={seed} not on CUDA")
    _write_seed(int(seed), bool(repeat))
    return {"seed": int(seed), "repeat": bool(repeat), "compute": device_report()}


def run_pool() -> None:
    """Multi-seed GPU pool after plumbing. Spawn, max_workers from gates."""
    gates = require_preregistered()
    workers = int(gates.get("max_workers", 4))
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
        futures = {pool.submit(_pool_worker, job): job for job in pending}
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
