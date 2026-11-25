#!/usr/bin/env python3
"""
Scale bake-off: EmbMiddle (geom) vs param-matched ComposeTF across capacity.

Fair-budget world held fixed (20k / 256×16 / 10k·20ep / words_20k).
Scale points vary d + matched geom hidden / TF depth-width.

Dual-GPU placement (caller sets CUDA_VISIBLE_DEVICES):
  light  → GPU 1 RTX 3060 (tiny + fair continuity)
  heavy  → GPU 0 RTX 5070 (mid + large)
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from experiment_controlled_emb_loop13_icl_tokenizer import ortho_maps
from experiment_fair_tf_benchmark import (
    ComposeTF,
    build_episodes,
    count_params,
    eval_middle_pred,
    eval_procrustes_episodes,
    eval_tf_icl,
    eval_tf_supervised,
    mean_path,
    oracle_predict,
    profile_train_eval,
    score,
    train_tf_icl,
    train_tf_supervised,
)
from experiment_open_english_walks_compare import (
    EmbMiddle,
    build_open_english_tokenizer,
    make_dataset,
    train_middle,
)

# Fixed fair-budget world (continuity spine).
WORLD = dict(
    n_vocab=20000,
    n_cabinets=256,
    n_slots=16,
    n_walks=8,
    n_train=10000,
    n_test=2500,
    epochs=20,
    n_seeds=2,
    k_icl=32,
    n_icl_eps=256,
    icl_epochs=40,
    n_icl_train_eps=64,
)

# Capacity ladder. Param ratio |TF/geom − 1| ≤ 0.05 at each point.
SCALE_POINTS: dict[str, dict] = {
    "tiny": {
        "tier": "light",
        "d": 32,
        "geom_hidden": 128,
        "tf_layers": 2,
        "tf_heads": 4,
        "tf_ff": 80,
        "full_quality": False,
    },
    "fair": {
        "tier": "light",
        "d": 64,
        "geom_hidden": 256,
        "tf_layers": 2,
        "tf_heads": 4,
        "tf_ff": 192,
        "full_quality": True,  # continuity: half_sup + half_icl
    },
    "mid": {
        "tier": "heavy",
        "d": 128,
        "geom_hidden": 512,
        "tf_layers": 2,
        "tf_heads": 8,
        "tf_ff": 416,
        "full_quality": False,
    },
    "large": {
        "tier": "heavy",
        "d": 256,
        "geom_hidden": 1024,
        "tf_layers": 2,
        "tf_heads": 8,
        "tf_ff": 864,
        "full_quality": False,
    },
}


def physical_gpu_info() -> dict:
    """Map visible CUDA device → physical index/name via env + nvidia-smi."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    phys_idx = None
    if visible.strip() != "":
        # first listed physical id becomes torch cuda:0
        phys_idx = int(visible.split(",")[0].strip())
    name = None
    mem_total = None
    mem_used = None
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,memory.used",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
        rows = [ln.strip() for ln in out.strip().splitlines() if ln.strip()]
        if phys_idx is None and rows:
            phys_idx = 0
        for row in rows:
            parts = [p.strip() for p in row.split(",")]
            if int(parts[0]) == phys_idx:
                name = parts[1]
                mem_total = float(parts[2])
                mem_used = float(parts[3])
                break
    except (subprocess.CalledProcessError, FileNotFoundError, ValueError):
        pass
    torch_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    return {
        "cuda_visible_devices": visible if visible != "" else None,
        "physical_gpu_index": phys_idx,
        "gpu_name": name or torch_name,
        "gpu_mem_total_mib": mem_total,
        "gpu_mem_used_before_mib": mem_used,
        "torch_device": "cuda:0" if torch.cuda.is_available() else "cpu",
        "cuda_available": bool(torch.cuda.is_available()),
    }


def run_point(name: str, cfg: dict, words: str, device: torch.device, gpu_meta: dict) -> dict:
    d = int(cfg["d"])
    hidden = int(cfg["geom_hidden"])
    tf_kw = dict(
        n_layers=int(cfg["tf_layers"]),
        n_heads=int(cfg["tf_heads"]),
        ff=int(cfg["tf_ff"]),
    )
    full_q = bool(cfg["full_quality"])
    seeds = list(range(WORLD["n_seeds"]))
    seed_runs = []

    for seed in seeds:
        print(f"[{name}] seed {seed} d={d} hidden={hidden} tf={tf_kw}", flush=True)
        tok, ameta = build_open_english_tokenizer(
            Path(words),
            WORLD["n_vocab"],
            WORLD["n_cabinets"],
            WORLD["n_slots"],
            d,
            seed,
        )
        n_walks = WORLD["n_walks"]
        maps = ortho_maps(n_walks, d, seed + 7)
        all_w = set(range(n_walks))
        train_w = set(range(0, n_walks, 2))
        held_w = all_w - train_w

        x, y, wid, *_ = make_dataset(
            tok, maps, WORLD["n_train"] + WORLD["n_test"], seed + 2, walk_allow=all_w
        )
        rng = np.random.default_rng(seed + 3)
        perm = rng.permutation(len(x))
        tr = perm[: WORLD["n_train"]]
        te = perm[WORLD["n_train"] : WORLD["n_train"] + WORLD["n_test"]]
        tr_half = tr[np.isin(wid[tr], list(train_w))]
        te_held = te[np.isin(wid[te], list(held_w))]
        te_seen = te[np.isin(wid[te], list(train_w))]

        m_ref = EmbMiddle(d, hidden=hidden)
        tf_ref = ComposeTF(d, **tf_kw)
        params = {
            "emb_middle": count_params(m_ref),
            "compose_tf": count_params(tf_ref),
            "ratio_tf_over_middle": count_params(tf_ref) / max(1, count_params(m_ref)),
        }

        out: dict = {
            "assignment_rt": ameta["roundtrip_factorized"],
            "params": params,
            "n_held": int(len(te_held)),
            "n_seen": int(len(te_seen)),
        }

        # --- all_sup (always; profiled) ---
        torch.manual_seed(seed + 17)
        m_all = EmbMiddle(d, hidden=hidden).to(device)

        def train_g():
            train_middle(m_all, x[tr], y[tr], WORLD["epochs"], seed, device)

        def eval_g():
            nonlocal pred_g
            pred_g = eval_middle_pred(m_all, x[te_held], device)

        pred_g = None
        geom_ts = profile_train_eval(
            name="geom", params=params["emb_middle"], train_fn=train_g, eval_fn=eval_g
        )
        geom_all = score(tok, pred_g, y[te_held])

        torch.manual_seed(seed + 18)
        tf_all = ComposeTF(d, **tf_kw).to(device)

        def train_t():
            train_tf_supervised(tf_all, x[tr], y[tr], WORLD["epochs"], seed, device)

        def eval_t():
            nonlocal pred_t
            pred_t = eval_tf_supervised(tf_all, x[te_held], device)

        pred_t = None
        tf_ts = profile_train_eval(
            name="tf", params=params["compose_tf"], train_fn=train_t, eval_fn=eval_t
        )
        tf_all_s = score(tok, pred_t, y[te_held])

        out["all_sup"] = {
            "geom": geom_all,
            "tf": tf_all_s,
            "geom_time_space": geom_ts,
            "tf_time_space": tf_ts,
        }

        if full_q:
            # half_sup
            torch.manual_seed(seed + 19)
            m_half = EmbMiddle(d, hidden=hidden).to(device)
            train_middle(m_half, x[tr_half], y[tr_half], WORLD["epochs"], seed, device)
            geom_half = score(tok, eval_middle_pred(m_half, x[te_held], device), y[te_held])

            torch.manual_seed(seed + 20)
            tf_half = ComposeTF(d, **tf_kw).to(device)
            train_tf_supervised(tf_half, x[tr_half], y[tr_half], WORLD["epochs"], seed, device)
            tf_half_s = score(tok, eval_tf_supervised(tf_half, x[te_held], device), y[te_held])
            out["half_sup"] = {"geom_held": geom_half, "tf_held": tf_half_s}

            # half_icl
            k = WORLD["k_icl"]
            n_eps = WORLD["n_icl_eps"]
            ep_held = build_episodes(
                x, y, wid, held_w, k, n_eps, np.random.default_rng(seed + 50)
            )
            sx, sy, qx, qy = ep_held
            geom_icl = score(tok, eval_procrustes_episodes(sx, sy, qx), qy)

            torch.manual_seed(seed + 21)
            tf_icl = ComposeTF(d, max_len=2 * k + 1, **tf_kw).to(device)
            train_tf_supervised(
                tf_icl, x[tr_half], y[tr_half], max(5, WORLD["epochs"] // 2), seed, device
            )
            train_tf_icl(
                tf_icl,
                x[tr_half],
                y[tr_half],
                wid[tr_half],
                train_w,
                k,
                WORLD["icl_epochs"],
                WORLD["n_icl_train_eps"],
                seed + 9,
                device,
            )
            tf_icl_s = score(tok, eval_tf_icl(tf_icl, sx, sy, qx, device), qy)
            out["half_icl"] = {"k": k, "geom": geom_icl, "tf": tf_icl_s}

            oracle_held = score(
                tok, oracle_predict(x[te_held], wid[te_held], maps), y[te_held]
            )
            out["oracle_held"] = oracle_held

        print(
            f"  all geom/tf @0.8={geom_all['acc_cos80']:.4f}/{tf_all_s['acc_cos80']:.4f} "
            f"train_s={geom_ts['train_sec']:.3f}/{tf_ts['train_sec']:.3f} "
            f"gpu_mb={geom_ts['gpu_peak_mem_mb']}/{tf_ts['gpu_peak_mem_mb']}",
            flush=True,
        )
        seed_runs.append(out)

        # free VRAM between seeds
        del m_all, tf_all
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def mean_acc(path: str) -> float:
        return mean_path(seed_runs, path)

    def mean_ts(who: str, key: str) -> float | None:
        vals = []
        for r in seed_runs:
            v = r["all_sup"][f"{who}_time_space"].get(key)
            if v is None:
                return None
            vals.append(float(v))
        return float(np.mean(vals))

    summary = {
        "point": name,
        "tier": cfg["tier"],
        "config": {
            "d": d,
            "geom_hidden": hidden,
            "tf_layers": int(cfg["tf_layers"]),
            "tf_heads": int(cfg["tf_heads"]),
            "tf_ff": int(cfg["tf_ff"]),
            "world": WORLD,
        },
        "gpu": gpu_meta,
        "params_geom": mean_acc("params.emb_middle"),
        "params_tf": mean_acc("params.compose_tf"),
        "param_ratio": mean_acc("params.ratio_tf_over_middle"),
        "assignment_rt": mean_acc("assignment_rt"),
        "all_sup": {
            "geom_acc80": mean_acc("all_sup.geom.acc_cos80"),
            "tf_acc80": mean_acc("all_sup.tf.acc_cos80"),
            "geom_cos": mean_acc("all_sup.geom.emb_cos"),
            "tf_cos": mean_acc("all_sup.tf.emb_cos"),
            "geom_train_sec": mean_ts("geom", "train_sec"),
            "tf_train_sec": mean_ts("tf", "train_sec"),
            "geom_eval_sec": mean_ts("geom", "eval_sec"),
            "tf_eval_sec": mean_ts("tf", "eval_sec"),
            "geom_total_sec": mean_ts("geom", "total_sec"),
            "tf_total_sec": mean_ts("tf", "total_sec"),
            "geom_gpu_peak_mem_mb": mean_ts("geom", "gpu_peak_mem_mb"),
            "tf_gpu_peak_mem_mb": mean_ts("tf", "gpu_peak_mem_mb"),
            "geom_peak_rss_mb": mean_ts("geom", "peak_rss_mb"),
            "tf_peak_rss_mb": mean_ts("tf", "peak_rss_mb"),
            "train_speedup_geom_over_tf": (
                mean_ts("tf", "train_sec") / max(1e-9, mean_ts("geom", "train_sec"))
            ),
        },
        "n_seeds": len(seeds),
        "full_quality": full_q,
        "runs": seed_runs,
    }

    if full_q:
        summary["half_sup"] = {
            "geom_acc80": mean_acc("half_sup.geom_held.acc_cos80"),
            "tf_acc80": mean_acc("half_sup.tf_held.acc_cos80"),
        }
        summary["half_icl"] = {
            "geom_acc80": mean_acc("half_icl.geom.acc_cos80"),
            "tf_acc80": mean_acc("half_icl.tf.acc_cos80"),
            "geom_cos": mean_acc("half_icl.geom.emb_cos"),
            "tf_cos": mean_acc("half_icl.tf.emb_cos"),
        }
        summary["oracle_held_acc80"] = mean_acc("oracle_held.acc_cos80")

    return summary


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--words", default="/tmp/words_alpha.txt")
    ap.add_argument(
        "--tier",
        choices=["light", "heavy", "all"],
        default="all",
        help="light=tiny+fair on 3060; heavy=mid+large on 5070",
    )
    ap.add_argument(
        "--points",
        default="",
        help="comma-separated point names (overrides --tier)",
    )
    ap.add_argument(
        "--out",
        default="",
        help="output JSON path",
    )
    args = ap.parse_args()

    if args.points.strip():
        names = [p.strip() for p in args.points.split(",") if p.strip()]
    elif args.tier == "all":
        names = list(SCALE_POINTS.keys())
    else:
        names = [n for n, c in SCALE_POINTS.items() if c["tier"] == args.tier]

    for n in names:
        if n not in SCALE_POINTS:
            raise SystemExit(f"unknown scale point: {n}")

    gpu_meta = physical_gpu_info()
    if not gpu_meta["cuda_available"]:
        raise SystemExit("CUDA required for scale bake-off (set CUDA_VISIBLE_DEVICES)")
    device = torch.device("cuda:0")
    print(json.dumps({"tier": args.tier, "points": names, "gpu": gpu_meta}, indent=2), flush=True)

    t0 = time.time()
    results = []
    for name in names:
        results.append(run_point(name, SCALE_POINTS[name], args.words, device, gpu_meta))

    out_path = Path(
        args.out
        if args.out
        else root / "public" / "data" / f"experiment_scale_bakeoff_{args.tier}.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "title": "Scale bake-off geom vs matched ComposeTF",
        "protocol": "fair_budget_world_scale_capacity",
        "world": WORLD,
        "tier": args.tier,
        "gpu": gpu_meta,
        "elapsed_sec": time.time() - t0,
        "points": results,
        "scale_grid": {k: {kk: vv for kk, vv in v.items()} for k, v in SCALE_POINTS.items()},
    }
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"Wrote {out_path}", flush=True)
    # compact table
    print("\n=== SCALE TABLE ===")
    for r in results:
        a = r["all_sup"]
        print(
            f"{r['point']:6s} tier={r['tier']:5s} gpu={r['gpu'].get('physical_gpu_index')} "
            f"({r['gpu'].get('gpu_name')}) "
            f"acc80 g/tf={a['geom_acc80']:.4f}/{a['tf_acc80']:.4f} "
            f"params g/tf={int(r['params_geom'])}/{int(r['params_tf'])} "
            f"train_s g/tf={a['geom_train_sec']:.3f}/{a['tf_train_sec']:.3f} "
            f"gpu_mb g/tf={a['geom_gpu_peak_mem_mb']}/{a['tf_gpu_peak_mem_mb']} "
            f"speedup={a['train_speedup_geom_over_tf']:.2f}x"
        )


if __name__ == "__main__":
    main()
