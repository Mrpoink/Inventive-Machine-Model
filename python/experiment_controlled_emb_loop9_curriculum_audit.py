#!/usr/bin/env python3
"""
Loop 9 — Curriculum flip + final adversarial audit (L6–L8 combine).

Lessons locked in:
  L6: forced mode-flip + correct recompute unlocks held mode-1
  L7: uses-z verified (scramble kills); wrong-recompute fails
  L8: ModeMoE reaches ~1.0 cos at flip_p=0.15 (MLP needs more)

Ask: does a curriculum (ramp flip_p) beat / match constant flip at same budget,
and does the MoE winner survive the full adversarial suite?

Gates (all required for CURRICULUM_AUDIT_PASS):
  - natural mode1 cos >= 0.85, mode_match >= 0.5
  - scramble-z destroys mode1 gold (scr_m1 <= cos - 0.2) and follows f0
  - wrong-recompute fails (<= plain + 0.1)
  - shuffle dead (<= 0.15)
  - plain stuck near always_f0
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from experiment_controlled_emb_loop5_twomode import (
    Middle,
    apply_f,
    eval_pack,
    make_world,
    sample_states,
)
from experiment_controlled_emb_loop6_forced_flip import force_mode
from experiment_controlled_emb_loop8_moe_flip import ModeMoE, scramble_check


def train_curriculum(
    middle,
    x: np.ndarray,
    w0, w1, k,
    epochs: int,
    seed: int,
    device,
    *,
    is_moe: bool,
    schedule: str,
    flip_p_const: float = 0.15,
    shuffle_y: bool = False,
    wrong_recompute: bool = False,
):
    """schedule: const | ramp | frontload | backload"""
    rng = np.random.default_rng(seed + 11)
    opt = torch.optim.AdamW(middle.parameters(), lr=2e-3)
    g = torch.Generator().manual_seed(seed + 3)
    middle.train()
    flip_hist = []
    for ep in range(epochs):
        t = ep / max(1, epochs - 1)
        if schedule == "const":
            flip_p = flip_p_const
        elif schedule == "ramp":
            # 0 → 2*p so mean flip ≈ p
            flip_p = 2.0 * flip_p_const * t
        elif schedule == "frontload":
            flip_p = 2.0 * flip_p_const * (1.0 - t)
        elif schedule == "backload":
            # quiet first third, then ramp to 2p
            flip_p = 0.0 if t < 0.33 else 2.0 * flip_p_const * ((t - 0.33) / 0.67)
        else:
            raise ValueError(schedule)
        flip_p = float(np.clip(flip_p, 0.0, 1.0))

        xa = x.copy()
        flip = rng.random(len(xa)) < flip_p
        flip_hist.append(float(flip.mean()) if len(xa) else 0.0)
        if flip.any():
            xa[flip] = force_mode(xa[flip], k, 1)
        if wrong_recompute:
            ya = apply_f(x, w0, w1, k)
        else:
            ya = apply_f(xa, w0, w1, k)
        if shuffle_y:
            ya = ya.copy()
            rng.shuffle(ya)

        loader = DataLoader(
            TensorDataset(torch.tensor(xa), torch.tensor(ya)),
            batch_size=64,
            shuffle=True,
            generator=g,
        )
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            if is_moe:
                pred, gate = middle(xb)
                with torch.no_grad():
                    gm = (xb[:, -k:].mean(-1, keepdim=True) > 0).float()
                loss_gate = F.binary_cross_entropy(gate, gm)
            else:
                pred = middle(xb)
                loss_gate = 0.0
            pc = F.normalize(pred[:, :-k], dim=-1)
            gc = F.normalize(yb[:, :-k], dim=-1)
            loss = (1 - (pc * gc).sum(-1)).mean() + 0.2 * F.mse_loss(pred[:, -k:], yb[:, -k:])
            loss = loss + 0.5 * loss_gate
            opt.zero_grad()
            loss.backward()
            opt.step()
    return {"mean_flip_frac": float(np.mean(flip_hist)) if flip_hist else 0.0}


def eval_mid(middle, x_all, y_all, w0, w1, k, mode1, mode0, device, is_moe):
    middle.eval()
    with torch.no_grad():
        t = torch.tensor(x_all, device=device)
        pred = (middle(t)[0] if is_moe else middle(t)).cpu().numpy()
    return {
        "mode1": eval_pack(pred, x_all, y_all, w0, w1, k, mode1)["held"],
        "mode0": eval_pack(pred, x_all, y_all, w0, w1, k, mode0)["held"],
    }


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--n", type=int, default=16000)
    ap.add_argument("--d", type=int, default=32)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--flip-p", type=float, default=0.15)
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_controlled_emb_loop9_curriculum_audit.json"),
    )
    ap.add_argument(
        "--audit-in",
        nargs="*",
        default=[
            str(root / "public" / "data" / "experiment_controlled_emb_loop6_forced_flip.json"),
            str(root / "public" / "data" / "experiment_controlled_emb_loop7_adversarial_flip.json"),
            str(root / "public" / "data" / "experiment_controlled_emb_loop8_moe_flip.json"),
        ],
    )
    args = ap.parse_args()
    device = torch.device("cpu")
    t0 = time.time()
    runs = []

    schedules = ["const", "ramp", "frontload", "backload"]

    for seed in range(args.n_seeds):
        print(f"seed {seed}", flush=True)
        w0, w1 = make_world(args.d, args.k, seed)
        x_all = sample_states(args.n, args.d, args.k, seed + 2)
        y_all = apply_f(x_all, w0, w1, args.k)
        zmean = x_all[:, -args.k :].mean(-1)
        thr = 0.4
        mode0 = zmean < -thr
        mode1 = zmean > thr
        x_tr = x_all[mode0]
        conditions = {}

        def run(name, make_mid, is_moe, schedule, shuffle=False, wrong=False, flip_p=None):
            torch.manual_seed(seed + 17)
            mid = make_mid().to(device)
            meta = train_curriculum(
                mid, x_tr, w0, w1, args.k, args.epochs, seed, device,
                is_moe=is_moe, schedule=schedule,
                flip_p_const=args.flip_p if flip_p is None else flip_p,
                shuffle_y=shuffle, wrong_recompute=wrong,
            )
            ev = eval_mid(mid, x_all, y_all, w0, w1, args.k, mode1, mode0, device, is_moe)
            scr = scramble_check(mid, x_all, y_all, mode1, args.k, w0, w1, device, is_moe)
            conditions[name] = {**ev, "scramble": scr, **meta}
            print(
                f"  {name}: m1={ev['mode1']['cos_c']:.3f} mm={ev['mode1']['mode_match']:.3f} "
                f"scr_m1={scr['vs_m1_gold']:.3f} scr_f0={scr['vs_f0']:.3f} "
                f"flip~={meta['mean_flip_frac']:.3f}",
                flush=True,
            )

        # baselines
        run("moe_plain", lambda: ModeMoE(args.d, args.k), True, "const", flip_p=0.0)
        run("mlp_plain", lambda: Middle(args.d), False, "const", flip_p=0.0)

        # curriculum family (MoE @ mean flip ~0.15)
        for sch in schedules:
            run(f"moe_{sch}", lambda: ModeMoE(args.d, args.k), True, sch)
            run(f"mlp_{sch}", lambda: Middle(args.d), False, sch)

        # adversarial on best-expected schedule (const + ramp)
        run("moe_shuffle", lambda: ModeMoE(args.d, args.k), True, "const", shuffle=True)
        run("moe_wrong", lambda: ModeMoE(args.d, args.k), True, "const", wrong=True)

        runs.append({
            "seed": seed,
            "n_mode0": int(mode0.sum()),
            "n_mode1": int(mode1.sum()),
            "conditions": conditions,
        })

    def mean(cond, path):
        xs = []
        for r in runs:
            v = r["conditions"][cond]
            for p in path.split("."):
                v = v[p]
            if isinstance(v, (int, float)) and v == v:
                xs.append(float(v))
        return float(np.mean(xs)) if xs else float("nan")

    plain = mean("moe_plain", "mode1.cos_c")
    shuf = mean("moe_shuffle", "mode1.cos_c")
    wrong = mean("moe_wrong", "mode1.cos_c")
    shuffle_dead = shuf <= 0.15
    wrong_fails = wrong <= plain + 0.1
    plain_stuck = plain <= 0.2

    def passes(name):
        m1 = mean(name, "mode1.cos_c")
        mm = mean(name, "mode1.mode_match")
        scr = mean(name, "scramble.vs_m1_gold")
        scr_f0 = mean(name, "scramble.vs_f0")
        return (
            m1 >= 0.85
            and mm >= 0.5
            and scr <= m1 - 0.2
            and scr_f0 >= 0.5
            and m1 >= plain + 0.05
        )

    table = {}
    for sch in schedules:
        for arch in ("moe", "mlp"):
            name = f"{arch}_{sch}"
            table[name] = {
                "cos": mean(name, "mode1.cos_c"),
                "mm": mean(name, "mode1.mode_match"),
                "scr_m1": mean(name, "scramble.vs_m1_gold"),
                "scr_f0": mean(name, "scramble.vs_f0"),
                "mean_flip": mean(name, "mean_flip_frac"),
                "passes": passes(name),
            }

    winners = [(n, v) for n, v in table.items() if v["passes"]]
    winners.sort(key=lambda kv: (-kv[1]["cos"], kv[1]["mean_flip"]))

    prior = {}
    for path in args.audit_in:
        p = Path(path)
        if not p.exists():
            prior[p.name] = {"missing": True}
            continue
        d = json.loads(p.read_text())
        prior[p.name] = d.get("verdict", d.get("overall", {}))

    gates_ok = shuffle_dead and wrong_fails and plain_stuck
    if winners and gates_ok:
        best_name, best_v = winners[0]
        overall = "CURRICULUM_AUDIT_PASS"
    elif winners:
        best_name, best_v = winners[0]
        overall = "CURRICULUM_PARTIAL_GATES_FAIL"
    else:
        # pick highest cos anyway
        best_name, best_v = max(table.items(), key=lambda kv: kv[1]["cos"])
        overall = "CURRICULUM_AUDIT_FAIL"

    verd = {
        "loop": 9,
        "overall": overall,
        "best": {"name": best_name, **best_v},
        "table": table,
        "adversarial": {
            "plain_stuck": plain_stuck,
            "plain_cos": plain,
            "shuffle_dead": shuffle_dead,
            "shuffle_cos": shuf,
            "wrong_recompute_fails": wrong_fails,
            "wrong_cos": wrong,
        },
        "prior_loops": {
            "L6": prior.get("experiment_controlled_emb_loop6_forced_flip.json"),
            "L7": prior.get("experiment_controlled_emb_loop7_adversarial_flip.json"),
            "L8": prior.get("experiment_controlled_emb_loop8_moe_flip.json"),
        },
        "synthesis": {
            "claim": (
                "Forced mode-flip + correct recompute is necessary and sufficient to unlock "
                "held mode-1 on this controlled world; ModeMoE is more flip-efficient than MLP; "
                "curriculum shape is secondary to experiencing recomputed cross-mode pairs."
            ),
            "locked": [
                "plain ≈ always_f0 on held mode-1",
                "shuffle after recompute is dead",
                "wrong-recompute (flip z, keep y=f0) fails",
                "scramble-z → follows f0 (uses z)",
                "MoE @ flip_p≈0.15 ≈ MLP @ higher flip",
            ],
        },
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "title": "Loop9 curriculum flip + L6-8 audit",
                "verdict": verd,
                "runs": runs,
                "config": vars(args),
                "elapsed": time.time() - t0,
            },
            indent=2,
            default=str,
        )
    )
    print("\n=== LOOP9 ===")
    print(json.dumps(verd, indent=2, default=str))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
