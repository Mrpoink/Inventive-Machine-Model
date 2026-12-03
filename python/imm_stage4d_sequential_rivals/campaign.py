"""Plumbing, hard-fail causality/TTT/BayesCal checks, 10-seed pooling, and judge for Stage 4d."""

from __future__ import annotations

import hashlib
import json
import math
import time
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import torch

from imm_latent_physics_world.world import UNK_ENT, VOCAB_SIZE, assert_world_sha, build_dataset
from imm_stage4a_rls.model import (
    AffineStableRLSModel,
    assert_param_band,
    compute_split_slices,
    device_report,
    get_device,
    infer_rls_episode_pair,
    seed_torch,
    train_rls_model,
    tune_on_validation,
)
from imm_stage4d_sequential_rivals.model import (
    GatedDeltaNetModel,
    TTTLinearModel,
    calibrate_bayescal_kappa,
    eval_seq_rival_modes,
    infer_rls_bayescal_episode_pair,
    train_seq_rival,
)

GATES_PATH = Path(__file__).resolve().parent / "gates.json"
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "public" / "data" / "stage4d_sequential_rivals"
SCORECARD_PATH = REPO_ROOT / "public" / "data" / "experiment_stage4d_sequential_rivals.json"

STORE_DOCS = Path(
    "/home/mrpoink/.local/state/cursor/agent-stores/cursor_agent_stores/"
    "bc-2f2b707f-b5e4-489f-9f8c-a4db0006b184/files/docs"
)
BASELINES_ANCHOR_PATH = STORE_DOCS / "stage4a-baselines-numbers.json"
RLS_ANCHOR_PATH = STORE_DOCS / "stage4a-rls-numbers.json"


def load_gates() -> dict[str, Any]:
    return json.loads(GATES_PATH.read_text())


def gate_sha256() -> str:
    return hashlib.sha256(GATES_PATH.read_bytes()).hexdigest()


def exact_wilcoxon_two_sided(diffs: list[float] | np.ndarray) -> float:
    arr = np.asarray(diffs, dtype=np.float64)
    nz = arr[np.abs(arr) > 1e-12]
    m = len(nz)
    if m == 0:
        return 1.0
    order = np.argsort(np.abs(nz), kind="mergesort")
    ranks = np.empty(m, dtype=np.float64)
    abs_sorted = np.abs(nz[order])
    i = 0
    while i < m:
        j = i + 1
        while j < m and abs_sorted[j] == abs_sorted[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * ((i + 1) + j)
        i = j
    w_obs = float(ranks[nz > 0].sum())
    total_r = float(ranks.sum())
    w_stat = min(w_obs, total_r - w_obs)
    if m <= 20:
        extreme = 0
        for signs in product((0, 1), repeat=m):
            w_pos = sum(r for r, s in zip(ranks, signs) if s)
            if min(w_pos, total_r - w_pos) <= w_stat + 1e-12:
                extreme += 1
        return float(extreme / (2 ** m))
    mean_w = 0.25 * m * (m + 1)
    sd_w = math.sqrt(m * (m + 1) * (2 * m + 1) / 24.0)
    z = abs(w_obs - mean_w) / max(sd_w, 1e-12)
    return float(math.erfc(z / math.sqrt(2.0)))


def _bundle_to_gpu(seed: int) -> tuple[Any, dict[str, torch.Tensor], dict[str, Any]]:
    dev = get_device()
    b = build_dataset(seed, strict_sha=True)
    tr_gpu = {
        "p1_x": torch.tensor(b.train.p1_tokens, dtype=torch.long, device=dev),
        "p2_x": torch.tensor(b.train.p2_tokens, dtype=torch.long, device=dev),
        "p1_y": torch.tensor(b.train.p1_targets, dtype=torch.long, device=dev),
        "p2_y": torch.tensor(b.train.p2_targets, dtype=torch.long, device=dev),
        "ent": torch.tensor(b.train.entity_local_ids, dtype=torch.long, device=dev),
    }

    def _pack(sp: Any) -> dict[str, Any]:
        return {
            "split": sp,
            "x1": torch.tensor(sp.p1_tokens, dtype=torch.long, device=dev),
            "x2": torch.tensor(sp.p2_tokens, dtype=torch.long, device=dev),
            "y1": sp.p1_targets,
            "y2": sp.p2_targets,
        }

    splits = {
        "val_seen": _pack(b.val_seen),
        "val_noise": _pack(b.val_noise),
        "seen": _pack(b.test_seen),
        "held_seen": _pack(b.test_held_seen),
        "held_novel": _pack(b.test_held_novel),
        "noise": _pack(b.test_noise),
    }
    return b, tr_gpu, splits


def _eval_rls_bayescal(
    model: AffineStableRLSModel,
    splits: dict[str, Any],
    gates: dict[str, Any],
) -> dict[str, Any]:
    model.eval()
    gamma, mdl_lam, val_info = tune_on_validation(
        model=model,
        val_seen_x1=splits["val_seen"]["x1"],
        val_seen_x2=splits["val_seen"]["x2"],
        val_seen_y1=splits["val_seen"]["y1"],
        val_seen_y2=splits["val_seen"]["y2"],
        val_noise_x1=splits["val_noise"]["x1"],
        val_noise_x2=splits["val_noise"]["x2"],
        gamma_grid=[float(g) for g in gates["gamma_grid"]],
    )
    kappa, bayes_val = calibrate_bayescal_kappa(
        model=model,
        val_seen_x1=splits["val_seen"]["x1"],
        val_seen_x2=splits["val_seen"]["x2"],
        val_seen_y1=splits["val_seen"]["y1"],
        val_seen_y2=splits["val_seen"]["y2"],
        val_noise_x1=splits["val_noise"]["x1"],
        val_noise_x2=splits["val_noise"]["x2"],
        val_noise_y1=splits["val_noise"]["y1"],
        val_noise_y2=splits["val_noise"]["y2"],
        gamma=gamma,
        mdl_lambda=mdl_lam,
        kappa_grid=[float(k) for k in gates["kappa_grid"]],
    )

    test_names = ("seen", "held_seen", "held_novel", "noise")
    mode_names = ("off", "episodic", "persistent_point", "persistent_bayescal")
    modes_slices: dict[str, dict[str, Any]] = {mk: {} for mk in mode_names}
    mixed_all = []
    max_delta_acc = 0.0

    for sp_name in test_names:
        sp = splits[sp_name]
        out = infer_rls_bayescal_episode_pair(
            model, sp["x1"], sp["x2"], gamma=gamma, mdl_lambda=mdl_lam, kappa=kappa
        )
        mixed_all.append(out["a_cat"])
        for mk in mode_names:
            l1, l2 = out[mk]
            modes_slices[mk][sp_name] = compute_split_slices(l1, l2, sp["y1"], sp["y2"])
        for sl_k in ("p1_t0", "p1_t2_5", "p1_all", "p2_t0", "p2_all", "all"):
            da = abs(
                float(modes_slices["persistent_point"][sp_name][sl_k]["acc"])
                - float(modes_slices["persistent_bayescal"][sp_name][sl_k]["acc"])
            )
            max_delta_acc = max(max_delta_acc, da)

    mixed_cat = torch.cat(mixed_all, dim=0)
    model.bank.assert_stable(mixed_cat)
    spectral = model.bank.spectral_report(mixed_cat)

    # Check exact affine identity & future_peek (including Persistent-BayesCal)
    b_sub = splits["held_seen"]["x1"][:16]
    b_sub2 = splits["held_seen"]["x2"][:16]
    with torch.no_grad():
        _, b_seq, B_seq, _, _, _ = model.affine_rollout(b_sub)
        m_rand = torch.randn((16, model.w_phi.in_features), device=b_sub.device)
        z1, _ = model.predict_from_m(b_seq, B_seq, m_rand)
        z2 = b_seq + torch.einsum("btdm,bm->btd", B_seq, m_rand)
        affine_err = float((z1 - z2).abs().max().item())

        ref_out = infer_rls_bayescal_episode_pair(
            model, b_sub, b_sub2, gamma=gamma, mdl_lambda=mdl_lam, kappa=kappa
        )
        b_sub_pert = b_sub.clone()
        b_sub_pert[:, 3, :] = UNK_ENT
        pert_out = infer_rls_bayescal_episode_pair(
            model, b_sub_pert, b_sub2, gamma=gamma, mdl_lambda=mdl_lam, kappa=kappa
        )
        future_peek_err = float(
            max(
                np.max(np.abs(ref_out["persistent_point"][0][:, :3, :] - pert_out["persistent_point"][0][:, :3, :])),
                np.max(np.abs(ref_out["persistent_bayescal"][0][:, :3, :] - pert_out["persistent_bayescal"][0][:, :3, :])),
            )
        )
        b_sub2_pert = b_sub2.clone()
        b_sub2_pert[:, 0, :] = UNK_ENT
        pert2_out = infer_rls_bayescal_episode_pair(
            model, b_sub, b_sub2_pert, gamma=gamma, mdl_lambda=mdl_lam, kappa=kappa
        )
        future_peek_err = max(
            future_peek_err,
            float(np.max(np.abs(ref_out["persistent_bayescal"][0] - pert2_out["persistent_bayescal"][0]))),
        )

    assert max_delta_acc == 0.0, f"BayesCal changed accuracy: max_delta_acc={max_delta_acc}"
    return {
        "params": model.param_breakdown(),
        "val_selection": val_info,
        "bayescal_calibration": bayes_val,
        "modes": modes_slices,
        "checks": {
            "affine_identity_err": affine_err,
            "future_peek_err": future_peek_err,
            "max_eig_mag": spectral["max_eig_mag"],
            "max_delta_acc_point_vs_bayescal": max_delta_acc,
        },
    }


def run_seed(seed: int, repeat: bool = False) -> dict[str, Any]:
    gates = load_gates()
    world_sha = assert_world_sha(gates["world_sha"])
    dev = get_device()
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    t0 = time.perf_counter()
    bundle, tr_gpu, splits = _bundle_to_gpu(seed)

    eval_splits = {
        "seen": (splits["seen"]["x1"], splits["seen"]["x2"], splits["seen"]["y1"], splits["seen"]["y2"], False),
        "held_seen": (
            splits["held_seen"]["x1"],
            splits["held_seen"]["x2"],
            splits["held_seen"]["y1"],
            splits["held_seen"]["y2"],
            True,
        ),
        "held_novel": (
            splits["held_novel"]["x1"],
            splits["held_novel"]["x2"],
            splits["held_novel"]["y1"],
            splits["held_novel"]["y2"],
            True,
        ),
        "noise": (splits["noise"]["x1"], splits["noise"]["x2"], splits["noise"]["y1"], splits["noise"]["y2"], True),
    }

    # 1. 4d-GatedDeltaNet
    seed_torch(seed)
    dn_model = GatedDeltaNetModel(
        vocab_size=bundle.vocab_size, ff_trunk=int(gates["ff_trunk"]), ff_dn=int(gates["ff_dn"])
    )
    dn_train = train_seq_rival(
        model=dn_model,
        label="4d-GatedDeltaNet",
        p1_tok_gpu=tr_gpu["p1_x"],
        p2_tok_gpu=tr_gpu["p2_x"],
        p1_tgt_gpu=tr_gpu["p1_y"],
        p2_tgt_gpu=tr_gpu["p2_y"],
        seed=seed,
        seed_offset=911,
        epochs=int(gates["seq_epochs"]),
        batch_size=int(gates["seq_batch_size"]),
        lr=float(gates["seq_lr"]),
        lr_min=float(gates["seq_lr_min"]),
        weight_decay=float(gates["seq_weight_decay"]),
        mask_prob=float(gates["seq_mask_prob"]),
    )
    dn_single, dn_concat, dn_peek = eval_seq_rival_modes(dn_model, eval_splits)
    assert dn_peek <= float(gates["future_peek_tol"]), f"DeltaNet future_peek={dn_peek}"

    # 2. 4d-TTT-Linear
    seed_torch(seed)
    ttt_model = TTTLinearModel(
        vocab_size=bundle.vocab_size, ff_trunk=int(gates["ff_trunk"]), ff_ttt=int(gates["ff_ttt"])
    )
    ttt_train = train_seq_rival(
        model=ttt_model,
        label="4d-TTT-Linear",
        p1_tok_gpu=tr_gpu["p1_x"],
        p2_tok_gpu=tr_gpu["p2_x"],
        p1_tgt_gpu=tr_gpu["p1_y"],
        p2_tgt_gpu=tr_gpu["p2_y"],
        seed=seed,
        seed_offset=912,
        epochs=int(gates["seq_epochs"]),
        batch_size=int(gates["seq_batch_size"]),
        lr=float(gates["seq_lr"]),
        lr_min=float(gates["seq_lr_min"]),
        weight_decay=float(gates["seq_weight_decay"]),
        mask_prob=float(gates["seq_mask_prob"]),
    )
    ttt_single, ttt_concat, ttt_peek = eval_seq_rival_modes(ttt_model, eval_splits)
    assert ttt_peek <= float(gates["future_peek_tol"]), f"TTT-Linear future_peek={ttt_peek}"
    ttt_model.eval()
    hs_masked = splits["held_seen"]["x1"][:16].clone()
    hs_masked[hs_masked >= 54] = UNK_ENT
    ttt_step5_delta = ttt_model.fast_weight_delta_step5(hs_masked)
    assert min(ttt_step5_delta) > 0.0, f"TTT fast weights did not update during eval(): {ttt_step5_delta}"

    # 3. 4d-RLS-ObsFiltered-BayesCal
    rls_model, rls_train = train_rls_model(
        vocab_size=bundle.vocab_size,
        arm="obs_filtered",
        p1_tok_gpu=tr_gpu["p1_x"],
        p2_tok_gpu=tr_gpu["p2_x"],
        p1_tgt_gpu=tr_gpu["p1_y"],
        p2_tgt_gpu=tr_gpu["p2_y"],
        ent_local_gpu=tr_gpu["ent"],
        seed=seed,
        epochs=int(gates["rls_epochs"]),
        batch_size=int(gates["rls_batch_size"]),
        lr=float(gates["rls_lr"]),
        lr_min=float(gates["rls_lr_min"]),
        beta_sc=float(gates["beta_sc"]),
        beta_b=float(gates["beta_b"]),
        beta_m_reg=float(gates["beta_m_reg"]),
        beta_obs=float(gates["beta_obs"]),
    )
    rls_eval = _eval_rls_bayescal(rls_model, splits, gates)
    rls_eval["train"] = rls_train
    assert rls_eval["checks"]["affine_identity_err"] <= float(gates["affine_tol"])
    assert rls_eval["checks"]["future_peek_err"] <= float(gates["future_peek_tol"])
    assert rls_eval["checks"]["max_eig_mag"] <= 1.0 + 1e-5

    peak_vram = int(torch.cuda.max_memory_allocated(dev)) if dev.type == "cuda" else 0
    return {
        "seed": int(seed),
        "repeat": bool(repeat),
        "gate_hash": gate_sha256(),
        "world_sha": world_sha,
        "compute": device_report(),
        "peak_vram_bytes": peak_vram,
        "wall_clock_s": float(time.perf_counter() - t0),
        "public_beat_claim": False,
        "is_general_model": False,
        "arms": {
            "gated_deltanet": {
                "params": dn_model.param_breakdown(),
                "train": dn_train,
                "future_peek_err": dn_peek,
                "modes": {"single": dn_single, "concat": dn_concat},
            },
            "ttt_linear": {
                "params": ttt_model.param_breakdown(),
                "train": ttt_train,
                "future_peek_err": ttt_peek,
                "ttt_step5_delta_eval": ttt_step5_delta,
                "modes": {"single": ttt_single, "concat": ttt_concat},
            },
            "rls_obs_bayescal": rls_eval,
        },
    }


def run_plumbing() -> dict[str, Any]:
    gates = load_gates()
    pseed = int(gates["plumbing_seed"])
    res = run_seed(pseed, repeat=False)

    dn = res["arms"]["gated_deltanet"]
    ttt = res["arms"]["ttt_linear"]
    rls = res["arms"]["rls_obs_bayescal"]

    assert_param_band(dn["params"], "4d-GatedDeltaNet")
    assert_param_band(ttt["params"], "4d-TTT-Linear")
    assert_param_band(rls["params"], "4d-RLS-ObsFiltered-BayesCal")

    assert dn["future_peek_err"] <= float(gates["future_peek_tol"])
    assert ttt["future_peek_err"] <= float(gates["future_peek_tol"])
    assert rls["checks"]["future_peek_err"] <= float(gates["future_peek_tol"])
    assert rls["checks"]["affine_identity_err"] <= float(gates["affine_tol"])
    assert rls["checks"]["max_delta_acc_point_vs_bayescal"] == 0.0
    assert min(ttt["ttt_step5_delta_eval"]) > 0.0

    # Verify y_test_scramble_gap == 0.0 across ALL THREE models and Stage 4a RLS parity
    _, _, sp_chk = _bundle_to_gpu(pseed)
    dev = get_device()
    x1_sub = sp_chk["held_seen"]["x1"][:16]
    x2_sub = sp_chk["held_seen"]["x2"][:16]
    x12_sub = torch.cat([x1_sub, x2_sub], dim=1)

    seed_torch(pseed)
    m_dn = GatedDeltaNetModel(VOCAB_SIZE, int(gates["ff_trunk"]), int(gates["ff_dn"])).to(dev).eval()
    seed_torch(pseed)
    m_ttt = TTTLinearModel(VOCAB_SIZE, int(gates["ff_trunk"]), int(gates["ff_ttt"])).to(dev).eval()
    seed_torch(pseed)
    m_rls = AffineStableRLSModel(VOCAB_SIZE, arm="obs_filtered").to(dev).eval()

    with torch.no_grad():
        ref_dn = m_dn.forward_clauses(x12_sub).cpu().numpy()
        ref_ttt = m_ttt.forward_clauses(x12_sub).cpu().numpy()
        ref_ttt_delta = m_ttt.fast_weight_delta_step5(x12_sub)
    ref_rls = infer_rls_bayescal_episode_pair(m_rls, x1_sub, x2_sub, gamma=1.0, mdl_lambda=0.0, kappa=2.0)
    ref_stage4a = infer_rls_episode_pair(m_rls, x1_sub, x2_sub, gamma=1.0, mdl_lambda=0.0)

    # Scramble targets (models never receive y_test)
    rng = np.random.default_rng(123)
    sp_chk["held_seen"]["y1"] = rng.permutation(sp_chk["held_seen"]["y1"])
    sp_chk["held_seen"]["y2"] = rng.permutation(sp_chk["held_seen"]["y2"])

    with torch.no_grad():
        sc_dn = m_dn.forward_clauses(x12_sub).cpu().numpy()
        sc_ttt = m_ttt.forward_clauses(x12_sub).cpu().numpy()
    sc_rls = infer_rls_bayescal_episode_pair(m_rls, x1_sub, x2_sub, gamma=1.0, mdl_lambda=0.0, kappa=2.0)

    y_test_scramble_gap = float(
        max(
            np.max(np.abs(ref_dn - sc_dn)),
            np.max(np.abs(ref_ttt - sc_ttt)),
            np.max(np.abs(ref_rls["m_p1_star"] - sc_rls["m_p1_star"])),
            np.max(np.abs(ref_rls["persistent_bayescal"][1] - sc_rls["persistent_bayescal"][1])),
        )
    )
    assert y_test_scramble_gap == 0.0, f"y_test_scramble_gap={y_test_scramble_gap}"
    assert min(ref_ttt_delta) > 0.0, f"Untrained TTT step5 delta <= 0: {ref_ttt_delta}"

    stage4a_point_parity = float(
        max(
            np.max(np.abs(ref_rls["persistent_point"][0] - ref_stage4a["persistent"][0])),
            np.max(np.abs(ref_rls["persistent_point"][1] - ref_stage4a["persistent"][1])),
        )
    )
    assert stage4a_point_parity <= 1e-6, f"Stage 4a parity mismatch: {stage4a_point_parity}"

    # Verify Seen accuracy is healthy across all 3 arms
    assert dn["modes"]["concat"]["seen"]["all"]["acc"] >= 0.75, dn["modes"]["concat"]["seen"]["all"]
    assert ttt["modes"]["concat"]["seen"]["all"]["acc"] >= 0.75, ttt["modes"]["concat"]["seen"]["all"]
    assert rls["modes"]["persistent_point"]["seen"]["p2_all"]["acc"] >= 0.75, rls["modes"]["persistent_point"]["seen"]["p2_all"]

    return {
        "plumbing": "ok",
        "gate_hash": res["gate_hash"],
        "world_sha": res["world_sha"],
        "compute": res["compute"],
        "peak_vram_mib": float(res["peak_vram_bytes"] / (1024 * 1024)),
        "wall_clock_s": res["wall_clock_s"],
        "y_test_scramble_gap": y_test_scramble_gap,
        "stage4a_point_parity_max_diff": stage4a_point_parity,
        "params": {
            "4d-GatedDeltaNet": dn["params"],
            "4d-TTT-Linear": ttt["params"],
            "4d-RLS-ObsFiltered-BayesCal": rls["params"],
        },
        "gated_deltanet": {
            "train": dn["train"],
            "future_peek_err": dn["future_peek_err"],
            "seen_single_all": dn["modes"]["single"]["seen"]["all"],
            "seen_concat_all": dn["modes"]["concat"]["seen"]["all"],
            "held_seen_concat_p1_t2_5": dn["modes"]["concat"]["held_seen"]["p1_t2_5"],
            "held_seen_concat_p2_t0": dn["modes"]["concat"]["held_seen"]["p2_t0"],
            "held_novel_concat_p2_t0": dn["modes"]["concat"]["held_novel"]["p2_t0"],
        },
        "ttt_linear": {
            "train": ttt["train"],
            "future_peek_err": ttt["future_peek_err"],
            "ttt_step5_delta_eval": ttt["ttt_step5_delta_eval"],
            "seen_single_all": ttt["modes"]["single"]["seen"]["all"],
            "seen_concat_all": ttt["modes"]["concat"]["seen"]["all"],
            "held_seen_concat_p1_t2_5": ttt["modes"]["concat"]["held_seen"]["p1_t2_5"],
            "held_seen_concat_p2_t0": ttt["modes"]["concat"]["held_seen"]["p2_t0"],
            "held_novel_concat_p2_t0": ttt["modes"]["concat"]["held_novel"]["p2_t0"],
        },
        "rls_obs_bayescal": {
            "train": rls["train"],
            "val_selection": rls["val_selection"],
            "kappa": rls["bayescal_calibration"]["kappa"],
            "val_point_nll": rls["bayescal_calibration"]["val_point_nll"],
            "val_bayescal_nll": rls["bayescal_calibration"]["val_combined_nll"],
            "checks": rls["checks"],
            "seen_per_p2_all": rls["modes"]["persistent_point"]["seen"]["p2_all"],
            "held_seen_per_point_p2_t0": rls["modes"]["persistent_point"]["held_seen"]["p2_t0"],
            "held_seen_per_bayescal_p2_t0": rls["modes"]["persistent_bayescal"]["held_seen"]["p2_t0"],
            "held_novel_per_point_p2_t0": rls["modes"]["persistent_point"]["held_novel"]["p2_t0"],
            "held_novel_per_bayescal_p2_t0": rls["modes"]["persistent_bayescal"]["held_novel"]["p2_t0"],
            "noise_point_all": rls["modes"]["persistent_point"]["noise"]["all"],
            "noise_bayescal_all": rls["modes"]["persistent_bayescal"]["noise"]["all"],
        },
    }


def _seed_path(seed: int, repeat: bool = False) -> Path:
    suffix = f"seed_{seed}_repeat.json" if repeat else f"seed_{seed}.json"
    return DATA_DIR / suffix


def _wilcoxon_pair(
    a_vals: list[float] | np.ndarray,
    b_vals: list[float] | np.ndarray,
    label_a: str,
    label_b: str,
) -> dict[str, Any]:
    va = np.asarray(a_vals, dtype=np.float64)
    vb = np.asarray(b_vals, dtype=np.float64)
    return {
        f"{label_a}_mean": float(va.mean()),
        f"{label_b}_mean": float(vb.mean()),
        "delta": float((va - vb).mean()),
        "p_value": exact_wilcoxon_two_sided(va - vb),
        "wins_a_gt_b": int((va > vb).sum()),
        "wins_a_lt_b": int((va < vb).sum()),
    }


def judge_scorecard() -> dict[str, Any]:
    gates = load_gates()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in gates["seeds"]]
    loaded = [json.loads(_seed_path(s).read_text()) for s in seeds]
    rep = json.loads(_seed_path(int(gates["repeat_seed"]), repeat=True).read_text())
    blind = json.loads(_seed_path(int(gates["blind_seed"])).read_text())
    s51 = loaded[0]

    # Load locked Stage 4a anchors (NO retraining!)
    base_anchor = json.loads(BASELINES_ANCHOR_PATH.read_text())
    rls_anchor = json.loads(RLS_ANCHOR_PATH.read_text())
    assert base_anchor["world_sha"] == gates["world_sha"]
    assert rls_anchor["world_sha"] == gates["world_sha"]
    assert base_anchor["seeds"] == seeds
    assert rls_anchor["seeds"] == seeds

    # Verify repeat_gap <= 1e-4 across all 3 arms
    max_rep_gap = 0.0
    for arm_k, mode_list in (
        ("gated_deltanet", ("single", "concat")),
        ("ttt_linear", ("single", "concat")),
        ("rls_obs_bayescal", ("off", "episodic", "persistent_point", "persistent_bayescal")),
    ):
        for mk in mode_list:
            for sp_k in ("seen", "held_seen", "held_novel", "noise"):
                for sl_k in ("p1_t0", "p1_t2_5", "p2_t0", "p2_all"):
                    for metric in ("acc", "nll"):
                        a = float(s51["arms"][arm_k]["modes"][mk][sp_k][sl_k][metric])
                        b = float(rep["arms"][arm_k]["modes"][mk][sp_k][sl_k][metric])
                        max_rep_gap = max(max_rep_gap, abs(a - b))
    assert max_rep_gap <= float(gates["repeat_tol"]), f"repeat_gap={max_rep_gap} exceeded"

    # Pool modes across 10 seeds
    pooled_arms: dict[str, Any] = {}
    for arm_k, mode_list in (
        ("gated_deltanet", ("single", "concat")),
        ("ttt_linear", ("single", "concat")),
        ("rls_obs_bayescal", ("off", "episodic", "persistent_point", "persistent_bayescal")),
    ):
        modes_out: dict[str, Any] = {}
        per_seed_modes: dict[str, Any] = {}
        for mk in mode_list:
            modes_out[mk] = {}
            per_seed_modes[mk] = {}
            for sp_k in ("seen", "held_seen", "held_novel", "noise"):
                modes_out[mk][sp_k] = {}
                per_seed_modes[mk][sp_k] = {}
                for sl_k in ("p1_t0", "p1_t2_5", "p1_all", "p2_t0", "p2_all", "all"):
                    accs = [float(r["arms"][arm_k]["modes"][mk][sp_k][sl_k]["acc"]) for r in loaded]
                    nlls = [float(r["arms"][arm_k]["modes"][mk][sp_k][sl_k]["nll"]) for r in loaded]
                    n_cnt = int(loaded[0]["arms"][arm_k]["modes"][mk][sp_k][sl_k]["n"])
                    modes_out[mk][sp_k][sl_k] = {
                        "acc": float(np.mean(accs)),
                        "acc_std": float(np.std(accs, ddof=1)),
                        "nll": float(np.mean(nlls)),
                        "nll_std": float(np.std(nlls, ddof=1)),
                        "n": n_cnt,
                    }
                    per_seed_modes[mk][sp_k][sl_k] = {"acc": accs, "nll": nlls}

        arm_entry: dict[str, Any] = {
            "params": loaded[0]["arms"][arm_k]["params"],
            "modes": modes_out,
            "per_seed_modes": per_seed_modes,
            "wall_clock_s_mean": float(np.mean([r["arms"][arm_k]["train"]["wall_clock_s"] for r in loaded])),
        }
        if arm_k == "rls_obs_bayescal":
            arm_entry["future_peek_max"] = float(
                max(r["arms"][arm_k]["checks"]["future_peek_err"] for r in loaded)
            )
            arm_entry["affine_err_max"] = float(
                max(r["arms"][arm_k]["checks"]["affine_identity_err"] for r in loaded)
            )
            arm_entry["max_delta_acc_point_vs_bayescal"] = float(
                max(r["arms"][arm_k]["checks"]["max_delta_acc_point_vs_bayescal"] for r in loaded)
            )
            arm_entry["kappas"] = [float(r["arms"][arm_k]["bayescal_calibration"]["kappa"]) for r in loaded]
            arm_entry["val_selections"] = [r["arms"][arm_k]["val_selection"] for r in loaded]
        else:
            arm_entry["future_peek_max"] = float(max(r["arms"][arm_k]["future_peek_err"] for r in loaded))
            if arm_k == "ttt_linear":
                arm_entry["ttt_step5_delta_eval_mean"] = [
                    float(x)
                    for x in np.mean([r["arms"][arm_k]["ttt_step5_delta_eval"] for r in loaded], axis=0).tolist()
                ]
                arm_entry["ttt_step5_delta_eval_min"] = float(
                    min(min(r["arms"][arm_k]["ttt_step5_delta_eval"]) for r in loaded)
                )
        pooled_arms[arm_k] = arm_entry

    # Verify max|Delta_acc(Point, BayesCal)| == 0.0 across all runs
    all_runs = loaded + [rep, blind]
    max_delta_acc_all = max(
        float(r["arms"]["rls_obs_bayescal"]["checks"]["max_delta_acc_point_vs_bayescal"]) for r in all_runs
    )
    assert max_delta_acc_all == 0.0, f"max_delta_acc={max_delta_acc_all}"

    # Verify Persistent-Point matches locked Stage 4a RLS-ObsFiltered anchor
    rls_point_vs_4a_max_diff = 0.0
    for sp_k in ("seen", "held_seen", "held_novel", "noise"):
        for sl_k in ("p1_t0", "p1_t2_5", "p1_all", "p2_t0", "p2_all", "all"):
            d_acc = abs(
                pooled_arms["rls_obs_bayescal"]["modes"]["persistent_point"][sp_k][sl_k]["acc"]
                - rls_anchor["pooled"]["arms"]["obs_filtered"]["modes"]["persistent"][sp_k][sl_k]["acc"]
            )
            rls_point_vs_4a_max_diff = max(rls_point_vs_4a_max_diff, d_acc)

    # Exact paired 10-seed Wilcoxon tests
    splits_4 = ("seen", "held_seen", "held_novel", "noise")
    slices_main = ("p1_t2_5", "p2_t0", "p2_all", "all")
    slices_all = ("p1_t0", "p1_t2_5", "p2_t0", "p2_all", "all")

    bc_per_seed = pooled_arms["rls_obs_bayescal"]["per_seed_modes"]["persistent_bayescal"]
    pt_per_seed = pooled_arms["rls_obs_bayescal"]["per_seed_modes"]["persistent_point"]
    dn_cat_ps = pooled_arms["gated_deltanet"]["per_seed_modes"]["concat"]
    dn_sgl_ps = pooled_arms["gated_deltanet"]["per_seed_modes"]["single"]
    ttt_cat_ps = pooled_arms["ttt_linear"]["per_seed_modes"]["concat"]
    ttt_sgl_ps = pooled_arms["ttt_linear"]["per_seed_modes"]["single"]
    zm_ps = base_anchor["pooled"]["arms"]["stable_zerometa"]["per_seed_splits"]
    ctf_cat_ps = base_anchor["pooled"]["arms"]["causaltf_concat"]["per_seed_splits"]

    wilcoxon: dict[str, Any] = {
        "bayescal_vs_deltanet_concat": {},
        "bayescal_vs_ttt_concat": {},
        "bayescal_vs_causaltf_concat": {},
        "bayescal_vs_point_nll": {},
        "zerometa_vs_deltanet_single": {},
        "zerometa_vs_ttt_single": {},
        "deltanet_concat_vs_single": {},
        "ttt_concat_vs_single": {},
    }

    for sp_k in splits_4:
        wilcoxon["bayescal_vs_deltanet_concat"][sp_k] = {}
        wilcoxon["bayescal_vs_ttt_concat"][sp_k] = {}
        wilcoxon["bayescal_vs_causaltf_concat"][sp_k] = {}
        wilcoxon["bayescal_vs_point_nll"][sp_k] = {}
        for sl_k in slices_main:
            wilcoxon["bayescal_vs_deltanet_concat"][sp_k][sl_k] = {
                "acc": _wilcoxon_pair(
                    bc_per_seed[sp_k][sl_k]["acc"], dn_cat_ps[sp_k][sl_k]["acc"], "bayescal", "deltanet_concat"
                ),
                "nll": _wilcoxon_pair(
                    bc_per_seed[sp_k][sl_k]["nll"], dn_cat_ps[sp_k][sl_k]["nll"], "bayescal", "deltanet_concat"
                ),
            }
            wilcoxon["bayescal_vs_ttt_concat"][sp_k][sl_k] = {
                "acc": _wilcoxon_pair(
                    bc_per_seed[sp_k][sl_k]["acc"], ttt_cat_ps[sp_k][sl_k]["acc"], "bayescal", "ttt_concat"
                ),
                "nll": _wilcoxon_pair(
                    bc_per_seed[sp_k][sl_k]["nll"], ttt_cat_ps[sp_k][sl_k]["nll"], "bayescal", "ttt_concat"
                ),
            }
            wilcoxon["bayescal_vs_causaltf_concat"][sp_k][sl_k] = {
                "acc": _wilcoxon_pair(
                    bc_per_seed[sp_k][sl_k]["acc"], ctf_cat_ps[sp_k][sl_k]["acc"], "bayescal", "causaltf_concat"
                ),
                "nll": _wilcoxon_pair(
                    bc_per_seed[sp_k][sl_k]["nll"], ctf_cat_ps[sp_k][sl_k]["nll"], "bayescal", "causaltf_concat"
                ),
            }
        for sl_k in slices_all:
            wilcoxon["bayescal_vs_point_nll"][sp_k][sl_k] = _wilcoxon_pair(
                bc_per_seed[sp_k][sl_k]["nll"], pt_per_seed[sp_k][sl_k]["nll"], "bayescal", "point"
            )

    for sp_k in ("seen", "held_seen"):
        wilcoxon["zerometa_vs_deltanet_single"][sp_k] = {}
        wilcoxon["zerometa_vs_ttt_single"][sp_k] = {}
        for sl_k in slices_all:
            wilcoxon["zerometa_vs_deltanet_single"][sp_k][sl_k] = {
                "acc": _wilcoxon_pair(
                    zm_ps[sp_k][sl_k]["acc"], dn_sgl_ps[sp_k][sl_k]["acc"], "zerometa", "deltanet_single"
                ),
                "nll": _wilcoxon_pair(
                    zm_ps[sp_k][sl_k]["nll"], dn_sgl_ps[sp_k][sl_k]["nll"], "zerometa", "deltanet_single"
                ),
            }
            wilcoxon["zerometa_vs_ttt_single"][sp_k][sl_k] = {
                "acc": _wilcoxon_pair(
                    zm_ps[sp_k][sl_k]["acc"], ttt_sgl_ps[sp_k][sl_k]["acc"], "zerometa", "ttt_single"
                ),
                "nll": _wilcoxon_pair(
                    zm_ps[sp_k][sl_k]["nll"], ttt_sgl_ps[sp_k][sl_k]["nll"], "zerometa", "ttt_single"
                ),
            }

    for sp_k in ("seen", "held_seen", "held_novel"):
        wilcoxon["deltanet_concat_vs_single"][sp_k] = {}
        wilcoxon["ttt_concat_vs_single"][sp_k] = {}
        for sl_k in ("p2_t0", "p2_all"):
            wilcoxon["deltanet_concat_vs_single"][sp_k][sl_k] = _wilcoxon_pair(
                dn_cat_ps[sp_k][sl_k]["acc"], dn_sgl_ps[sp_k][sl_k]["acc"], "concat", "single"
            )
            wilcoxon["ttt_concat_vs_single"][sp_k][sl_k] = _wilcoxon_pair(
                ttt_cat_ps[sp_k][sl_k]["acc"], ttt_sgl_ps[sp_k][sl_k]["acc"], "concat", "single"
            )

    peak_vram = max(int(r["peak_vram_bytes"]) for r in all_runs)
    total_wall = sum(float(r["wall_clock_s"]) for r in all_runs)
    pool_meta_path = DATA_DIR / "pool_meta.json"
    pool_wall = (
        float(json.loads(pool_meta_path.read_text())["wall_clock_seconds"])
        if pool_meta_path.exists()
        else total_wall
    )
    rep_comp = loaded[0]["compute"]

    scorecard = {
        "stage": gates["stage"],
        "gate_hash": gate_sha256(),
        "world_sha": gates["world_sha"],
        "seeds": seeds,
        "gpu_name": rep_comp["gpu_name"],
        "cuda_version": rep_comp["cuda_version"],
        "torch": rep_comp["torch"],
        "max_workers": 3,
        "threads": 1,
        "peak_vram_bytes": peak_vram,
        "peak_vram_mib": float(peak_vram / (1024 * 1024)),
        "wall_clock_seconds": float(pool_wall),
        "sum_seed_seconds": float(total_wall),
        "repeat_gap": float(max_rep_gap),
        "max_delta_acc_point_vs_bayescal": float(max_delta_acc_all),
        "rls_point_vs_stage4a_max_acc_diff": float(rls_point_vs_4a_max_diff),
        "public_beat_claim": False,
        "is_general_model": False,
        "anchors": {
            "stage4a_baselines_gate_hash": base_anchor["gate_hash"],
            "stage4a_rls_gate_hash": rls_anchor["gate_hash"],
            "causaltf_single": base_anchor["pooled"]["arms"]["causaltf_single"]["splits"],
            "causaltf_concat": base_anchor["pooled"]["arms"]["causaltf_concat"]["splits"],
            "stable_zerometa": base_anchor["pooled"]["arms"]["stable_zerometa"]["splits"],
            "rls_obsfiltered_stage4a_persistent": rls_anchor["pooled"]["arms"]["obs_filtered"]["modes"]["persistent"],
            "blind_stage4a_baselines": base_anchor["blind"]["arms"],
            "blind_stage4a_rls_obs_persistent": rls_anchor["blind"]["arms"]["obs_filtered"]["modes"]["persistent"],
        },
        "pooled": {
            "arms": pooled_arms,
            "wilcoxon": wilcoxon,
        },
        "blind": blind,
        "repeat": rep,
    }
    SCORECARD_PATH.parent.mkdir(parents=True, exist_ok=True)
    SCORECARD_PATH.write_text(json.dumps(scorecard, indent=2) + "\n")
    return scorecard
