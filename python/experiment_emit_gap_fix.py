#!/usr/bin/env python3
"""
Close (or measure) emit@gold vs emit@yhat gap.

Arms:
  A_more_train: longer CE on gold y
  B_noise:      CE on y + isotropic noise (σ matched to middle residual)
  C_yhat:       CE on frozen middle ŷ (matched train distribution)
  D_mix:        50/50 gold y and ŷ

All share same middle; emit capacity identical.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from experiment_controlled_emb_loop13_icl_tokenizer import ortho_maps
from experiment_decoder_layers_suite import AddrEmit, eval_ce, train_ce
from experiment_open_english_walks_compare import (
    EmbMiddle,
    build_open_english_tokenizer,
    make_dataset,
    train_middle,
)


def residual_sigma(yhat: np.ndarray, y: np.ndarray) -> float:
    r = yhat - y
    return float(np.sqrt((r * r).mean()))


def train_ce_on(emit, x_in, y_addr, epochs, seed, device, batch=256, lr=1e-3):
    train_ce(emit, x_in, y_addr, epochs, seed, device)


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--words", default="/tmp/words_alpha.txt")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--n-walks", type=int, default=8)
    ap.add_argument("--epochs-middle", type=int, default=25)
    ap.add_argument("--epochs-base", type=int, default=20)
    ap.add_argument("--epochs-more", type=int, default=60)
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_emit_gap_fix.json"),
    )
    args = ap.parse_args()
    device = torch.device("cpu")
    t0 = time.time()
    rng = np.random.default_rng(args.seed)

    tok, ameta = build_open_english_tokenizer(
        Path(args.words), 8000, 256, 16, args.d, args.seed
    )
    maps = ortho_maps(args.n_walks, args.d, args.seed + 7)
    x, y, *_ = make_dataset(
        tok, maps, 10000, args.seed + 2, walk_allow=set(range(args.n_walks))
    )
    addr_y = tok.encode_vec(y, method="factorized")
    perm = rng.permutation(len(x))
    tr, te = perm[:8000], perm[8000:]

    torch.manual_seed(args.seed)
    middle = EmbMiddle(args.d).to(device)
    train_middle(middle, x[tr], y[tr], args.epochs_middle, args.seed, device)
    with torch.no_grad():
        yhat_tr = middle(torch.tensor(x[tr], device=device)).cpu().numpy()
        yhat_te = middle(torch.tensor(x[te], device=device)).cpu().numpy()
    sig = residual_sigma(yhat_tr, y[tr])

    def run_arm(name, train_vecs, epochs, seed_off):
        torch.manual_seed(args.seed + seed_off)
        emit = AddrEmit(args.d, tok.n_addr).to(device)
        train_ce_on(emit, train_vecs, addr_y[tr], epochs, args.seed + seed_off, device)
        return {
            "name": name,
            "epochs": epochs,
            "acc_gold_y": eval_ce(emit, y[te], addr_y[te], device),
            "acc_yhat": eval_ce(emit, yhat_te, addr_y[te], device),
            "acc_zero": eval_ce(emit, np.zeros_like(yhat_te), addr_y[te], device),
            "gap_gold_minus_yhat": None,  # filled below
        }

    # A baseline (same as prior)
    A0 = run_arm("A0_baseline_gold", y[tr], args.epochs_base, 10)
    A = run_arm("A_more_train_gold", y[tr], args.epochs_more, 11)

    # B noise around gold y
    noise = rng.normal(0.0, sig, size=y[tr].shape).astype(np.float32)
    y_noisy = y[tr] + noise
    B = run_arm("B_noise_sigma_resid", y_noisy, args.epochs_base, 12)
    # also 2× residual for stronger robustness
    y_noisy2 = y[tr] + rng.normal(0.0, 2 * sig, size=y[tr].shape).astype(np.float32)
    B2 = run_arm("B2_noise_2x_resid", y_noisy2, args.epochs_base, 13)

    # C train on actual ŷ
    C = run_arm("C_train_on_yhat", yhat_tr, args.epochs_base, 14)

    # D mix
    mix = np.concatenate([y[tr], yhat_tr], axis=0)
    mix_addr = np.concatenate([addr_y[tr], addr_y[tr]], axis=0)
    torch.manual_seed(args.seed + 15)
    emit_d = AddrEmit(args.d, tok.n_addr).to(device)
    # train_ce expects aligned arrays; use half epochs*2 via concatenated
    from experiment_decoder_layers_suite import train_ce as _tr

    _tr(emit_d, mix, mix_addr, args.epochs_base, args.seed + 15, device)
    D = {
        "name": "D_mix_gold_yhat",
        "epochs": args.epochs_base,
        "acc_gold_y": eval_ce(emit_d, y[te], addr_y[te], device),
        "acc_yhat": eval_ce(emit_d, yhat_te, addr_y[te], device),
        "acc_zero": eval_ce(emit_d, np.zeros_like(yhat_te), addr_y[te], device),
        "gap_gold_minus_yhat": None,
    }

    arms = [A0, A, B, B2, C, D]
    for a in arms:
        a["gap_gold_minus_yhat"] = a["acc_gold_y"] - a["acc_yhat"]
        a["ablation_ok"] = a["acc_zero"] < 0.02

    best_yhat = max(arms, key=lambda z: z["acc_yhat"])
    best_gap = min(arms, key=lambda z: z["gap_gold_minus_yhat"])

    # interpretation gates
    more_helps_yhat = A["acc_yhat"] >= A0["acc_yhat"] + 0.03
    noise_helps = max(B["acc_yhat"], B2["acc_yhat"]) >= A0["acc_yhat"] + 0.03
    yhat_train_helps = C["acc_yhat"] >= A0["acc_yhat"] + 0.05
    mix_helps = D["acc_yhat"] >= A0["acc_yhat"] + 0.05

    verd = {
        "overall": "EMIT_GAP_MEASURED",
        "residual_sigma": sig,
        "arms": arms,
        "best_by_yhat_acc": best_yhat["name"],
        "best_by_smallest_gap": best_gap["name"],
        "claims": {
            "more_train_closes_yhat_gap": more_helps_yhat,
            "noise_closes_yhat_gap": noise_helps,
            "train_on_yhat_closes_gap": yhat_train_helps,
            "mix_closes_gap": mix_helps,
        },
        "recommendation": (
            "train_emit_on_yhat_or_mix"
            if (yhat_train_helps or mix_helps)
            else (
                "noise_augmentation"
                if noise_helps
                else (
                    "more_epochs_marginal"
                    if more_helps_yhat
                    else "neither_closes_much_look_elsewhere"
                )
            )
        ),
        "assignment_rt": ameta["roundtrip_factorized"],
        "elapsed": time.time() - t0,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"title": "Emit gap fix", "verdict": verd}, indent=2))
    print(json.dumps({k: verd[k] for k in ("overall", "residual_sigma", "arms", "claims", "recommendation")}, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
