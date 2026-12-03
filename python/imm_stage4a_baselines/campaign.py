"""Plumbing, 10-seed pooling, Wilcoxon stats, and verdict builder for Stage 4a Baselines."""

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

from imm_latent_physics_world.world import assert_world_sha, build_dataset
from imm_stage4a_baselines.model import (
    assert_param_band,
    device_report,
    eval_causaltf_modes,
    eval_zerometa,
    get_device,
    set_device,
    train_causaltf,
    train_zerometa,
)

GATES_PATH = Path(__file__).resolve().parent / "gates.json"
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "public" / "data" / "stage4a_baselines"
SCORECARD_PATH = REPO_ROOT / "public" / "data" / "experiment_stage4a_baselines.json"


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
        avg_rank = 0.5 * ((i + 1) + j)
        ranks[order[i:j]] = avg_rank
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
    train_gpu = {
        "p1_x": torch.tensor(b.train.p1_tokens, dtype=torch.long, device=dev),
        "p2_x": torch.tensor(b.train.p2_tokens, dtype=torch.long, device=dev),
        "p1_y": torch.tensor(b.train.p1_targets, dtype=torch.long, device=dev),
        "p2_y": torch.tensor(b.train.p2_targets, dtype=torch.long, device=dev),
    }

    def _pack(sp: Any, mask_ent: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, bool]:
        return (
            torch.tensor(sp.p1_tokens, dtype=torch.long, device=dev),
            torch.tensor(sp.p2_tokens, dtype=torch.long, device=dev),
            torch.tensor(sp.p1_targets, dtype=torch.long, device=dev),
            torch.tensor(sp.p2_targets, dtype=torch.long, device=dev),
            bool(mask_ent),
        )

    eval_splits = {
        "seen": _pack(b.test_seen, mask_ent=False),
        "held_seen": _pack(b.test_held_seen, mask_ent=True),
        "held_novel": _pack(b.test_held_novel, mask_ent=True),
        "noise": _pack(b.test_noise, mask_ent=True),
    }
    return b, train_gpu, eval_splits


def run_seed(seed: int, repeat: bool = False) -> dict[str, Any]:
    gates = load_gates()
    world_sha = assert_world_sha(gates["world_sha"])
    dev = get_device()
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    t0 = time.perf_counter()
    bundle, tr_gpu, ev_gpu = _bundle_to_gpu(seed)

    # Plumbing check: verify GPU pre-cache bit-for-bit equality on seed 209
    if int(seed) == int(gates["plumbing_seed"]):
        b_stream = build_dataset(seed, strict_sha=True)
        assert torch.equal(tr_gpu["p1_x"].cpu(), torch.tensor(b_stream.train.p1_tokens, dtype=torch.long))
        assert torch.equal(ev_gpu["held_novel"][2].cpu(), torch.tensor(b_stream.test_held_novel.p1_targets, dtype=torch.long))

    tf_model, tf_tr = train_causaltf(
        vocab_size=bundle.vocab_size,
        p1_tok_gpu=tr_gpu["p1_x"],
        p2_tok_gpu=tr_gpu["p2_x"],
        p1_tgt_gpu=tr_gpu["p1_y"],
        p2_tgt_gpu=tr_gpu["p2_y"],
        seed=seed,
        epochs=int(gates["epochs"]),
        batch_size=int(gates["batch_size"]),
        lr=float(gates["lr"]),
        lr_min=float(gates["lr_min"]),
        weight_decay=float(gates["weight_decay_tf"]),
        mask_prob=float(gates["train_mask_prob_tf"]),
    )
    tf_single, tf_concat, tf_peek = eval_causaltf_modes(tf_model, ev_gpu)

    zm_model, zm_tr = train_zerometa(
        vocab_size=bundle.vocab_size,
        p1_tok_gpu=tr_gpu["p1_x"],
        p2_tok_gpu=tr_gpu["p2_x"],
        p1_tgt_gpu=tr_gpu["p1_y"],
        p2_tgt_gpu=tr_gpu["p2_y"],
        seed=seed,
        epochs=int(gates["epochs"]),
        batch_size=int(gates["batch_size"]),
        lr=float(gates["lr"]),
        lr_min=float(gates["lr_min"]),
        weight_decay=float(gates["weight_decay_zm"]),
        mask_prob=float(gates["train_mask_prob_zm"]),
    )
    zm_eval, zm_spec, zm_peek = eval_zerometa(zm_model, ev_gpu)

    peak_vram = int(torch.cuda.max_memory_allocated(dev)) if dev.type == "cuda" else 0
    res = {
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
            "causaltf_single": {
                "params": tf_model.param_breakdown(),
                "train": tf_tr,
                "future_peek": float(tf_peek),
                "splits": tf_single,
            },
            "causaltf_concat": {
                "params": tf_model.param_breakdown(),
                "train": tf_tr,
                "future_peek": float(tf_peek),
                "splits": tf_concat,
            },
            "stable_zerometa": {
                "params": zm_model.param_breakdown(),
                "train": zm_tr,
                "future_peek": float(zm_peek),
                "spectral": zm_spec,
                "splits": zm_eval,
            },
        },
    }
    return res


def run_plumbing() -> dict[str, Any]:
    gates = load_gates()
    res = run_seed(int(gates["plumbing_seed"]), repeat=False)
    for arm_name, arm in res["arms"].items():
        assert_param_band(arm["params"], arm_name)
        assert arm["future_peek"] <= float(gates["future_peek_tol"]), (
            f"{arm_name} future_peek={arm['future_peek']}"
        )
    # Check SinglePara is near chance on entity-blind held_seen Para2 t=0, while Seen converges > 0.85
    tf_s = res["arms"]["causaltf_single"]["splits"]
    tf_c = res["arms"]["causaltf_concat"]["splits"]
    zm = res["arms"]["stable_zerometa"]["splits"]
    assert tf_s["seen"]["all"]["acc"] >= 0.85, f"CausalTF Seen low: {tf_s['seen']['all']['acc']}"
    assert zm["seen"]["all"]["acc"] >= 0.85, f"ZeroMeta Seen low: {zm['seen']['all']['acc']}"
    assert tf_s["held_seen"]["p2_t0"]["acc"] <= 0.35, (
        f"CausalTF-SinglePara Para2 t=0 leaked: {tf_s['held_seen']['p2_t0']['acc']}"
    )
    assert zm["held_seen"]["p2_t0"]["acc"] <= 0.35, (
        f"ZeroMeta Para2 t=0 leaked: {zm['held_seen']['p2_t0']['acc']}"
    )
    assert res["arms"]["stable_zerometa"]["spectral"]["max_eig_mag"] <= 1.0 + 1e-5
    return {
        "plumbing": "ok",
        "gate_hash": res["gate_hash"],
        "world_sha": res["world_sha"],
        "compute": res["compute"],
        "peak_vram_mib": float(res["peak_vram_bytes"] / (1024 * 1024)),
        "wall_clock_s": res["wall_clock_s"],
        "causaltf_single_seen_all": tf_s["seen"]["all"]["acc"],
        "causaltf_single_held_seen_p1_t2_5": tf_s["held_seen"]["p1_t2_5"]["acc"],
        "causaltf_single_held_seen_p2_t0": tf_s["held_seen"]["p2_t0"]["acc"],
        "causaltf_concat_held_seen_p2_t0": tf_c["held_seen"]["p2_t0"]["acc"],
        "causaltf_concat_held_novel_p2_t0": tf_c["held_novel"]["p2_t0"]["acc"],
        "zerometa_seen_all": zm["seen"]["all"]["acc"],
        "zerometa_held_seen_p1_t2_5": zm["held_seen"]["p1_t2_5"]["acc"],
        "zerometa_held_novel_p2_t0": zm["held_novel"]["p2_t0"]["acc"],
    }


def _seed_path(seed: int, repeat: bool = False) -> Path:
    suffix = f"seed_{seed}_repeat.json" if repeat else f"seed_{seed}.json"
    return DATA_DIR / suffix


def judge_scorecard() -> dict[str, Any]:
    gates = load_gates()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in gates["seeds"]]
    loaded = [json.loads(_seed_path(s).read_text()) for s in seeds]
    rep = json.loads(_seed_path(int(gates["repeat_seed"]), repeat=True).read_text())
    blind = json.loads(_seed_path(int(gates["blind_seed"])).read_text())
    s51 = loaded[0]

    max_rep_gap = 0.0
    for arm_k in ("causaltf_single", "causaltf_concat", "stable_zerometa"):
        for sp_k in ("seen", "held_seen", "held_novel", "noise"):
            for sl_k in ("p1_t0", "p1_t2_5", "p2_t0", "p2_all"):
                a = float(s51["arms"][arm_k]["splits"][sp_k][sl_k]["acc"])
                b = float(rep["arms"][arm_k]["splits"][sp_k][sl_k]["acc"])
                max_rep_gap = max(max_rep_gap, abs(a - b))
    assert max_rep_gap <= float(gates["repeat_tol"]), f"repeat_gap={max_rep_gap} exceeded"

    pooled_arms: dict[str, Any] = {}
    for arm_k in ("causaltf_single", "causaltf_concat", "stable_zerometa"):
        splits_out: dict[str, Any] = {}
        per_seed_splits: dict[str, Any] = {}
        for sp_k in ("seen", "held_seen", "held_novel", "noise"):
            splits_out[sp_k] = {}
            per_seed_splits[sp_k] = {}
            for sl_k in ("p1_t0", "p1_t2_5", "p1_all", "p2_t0", "p2_all", "all"):
                accs = [float(r["arms"][arm_k]["splits"][sp_k][sl_k]["acc"]) for r in loaded]
                nlls = [float(r["arms"][arm_k]["splits"][sp_k][sl_k]["nll"]) for r in loaded]
                n_cnt = int(loaded[0]["arms"][arm_k]["splits"][sp_k][sl_k]["n"])
                splits_out[sp_k][sl_k] = {
                    "acc": float(np.mean(accs)),
                    "acc_std": float(np.std(accs, ddof=1)),
                    "nll": float(np.mean(nlls)),
                    "nll_std": float(np.std(nlls, ddof=1)),
                    "n": n_cnt,
                }
                per_seed_splits[sp_k][sl_k] = {"acc": accs, "nll": nlls}
        pooled_arms[arm_k] = {
            "params": loaded[0]["arms"][arm_k]["params"],
            "future_peek_max": float(max(r["arms"][arm_k]["future_peek"] for r in loaded)),
            "splits": splits_out,
            "per_seed_splits": per_seed_splits,
            "wall_clock_s_mean": float(np.mean([r["arms"][arm_k]["train"]["wall_clock_s"] for r in loaded])),
        }
        if "spectral" in loaded[0]["arms"][arm_k]:
            spec_keys = [k for k in loaded[0]["arms"][arm_k]["spectral"] if k != "mixing_entropy_by_step"]
            spec_agg = {
                k: float(np.mean([r["arms"][arm_k]["spectral"][k] for r in loaded])) for k in spec_keys
            }
            spec_agg["mixing_entropy_by_step"] = [
                float(x)
                for x in np.mean([r["arms"][arm_k]["spectral"]["mixing_entropy_by_step"] for r in loaded], axis=0).tolist()
            ]
            pooled_arms[arm_k]["spectral"] = spec_agg

    # Paired Wilcoxon tests
    wilcoxon: dict[str, Any] = {}
    for pair_name, a_k, b_k in (
        ("causaltf_concat_vs_single", "causaltf_concat", "causaltf_single"),
        ("causaltf_concat_vs_zerometa", "causaltf_concat", "stable_zerometa"),
        ("causaltf_single_vs_zerometa", "causaltf_single", "stable_zerometa"),
    ):
        wilcoxon[pair_name] = {}
        for sp_k in ("seen", "held_seen", "held_novel"):
            wilcoxon[pair_name][sp_k] = {}
            for sl_k in ("p1_t2_5", "p2_t0", "p2_all"):
                va = np.asarray(pooled_arms[a_k]["per_seed_splits"][sp_k][sl_k]["acc"])
                vb = np.asarray(pooled_arms[b_k]["per_seed_splits"][sp_k][sl_k]["acc"])
                wilcoxon[pair_name][sp_k][sl_k] = {
                    "a_mean": float(va.mean()),
                    "b_mean": float(vb.mean()),
                    "delta": float((va - vb).mean()),
                    "p_value": exact_wilcoxon_two_sided(va - vb),
                    "wins": int((va > vb).sum()),
                }

    all_runs = loaded + [rep, blind]
    peak_vram = max(int(r["peak_vram_bytes"]) for r in all_runs)
    total_wall = sum(float(r["wall_clock_s"]) for r in all_runs)

    # Check if pool meta recorded actual parallel wall clock
    pool_meta_path = DATA_DIR / "pool_meta.json"
    if pool_meta_path.exists():
        pool_wall = float(json.loads(pool_meta_path.read_text())["wall_clock_seconds"])
    else:
        pool_wall = total_wall

    rep_comp = loaded[0]["compute"]
    scorecard = {
        "stage": gates["stage"],
        "gate_hash": gate_sha256(),
        "world_sha": gates["world_sha"],
        "seeds": seeds,
        "gpu_name": rep_comp["gpu_name"],
        "cuda_version": rep_comp["cuda_version"],
        "torch": rep_comp["torch"],
        "max_workers": 4,
        "threads": 1,
        "peak_vram_bytes": peak_vram,
        "peak_vram_mib": float(peak_vram / (1024 * 1024)),
        "wall_clock_seconds": float(pool_wall),
        "sum_seed_seconds": float(total_wall),
        "repeat_gap": float(max_rep_gap),
        "public_beat_claim": False,
        "is_general_model": False,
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
