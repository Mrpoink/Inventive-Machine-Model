#!/usr/bin/env python3
"""
Harder Slotform tests addressing audit gaps:

1. LM sequences where repeat-token fails (slot-rotate rule dominates)
2. Report repeat-token + rotate-slot baselines
3. Hungarian cluster accuracy (collapse cannot fake 100%)
4. Deterministic argmax eval (no Gumbel at test)
5. Methods:
   - continuous
   - flat_codebook
   - slotform_supervised (cluster/slot labels) — upper bound on structure
   - slotform_unsupervised (token loss only)
   - slotform_diag_prior (token loss + unsupervised diagonal agreement, no true labels)

Primary question: did we just not go far enough, or does the method fail under stricter tests?
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from baselines import ContinuousEncoder, FeatureTransformerLM, FlatCodebookEncoder
from cluster_position_encoder import (
    ClusterPositionEncoder,
    TokenDecoder,
    cluster_entropy,
    slot_commitment_loss,
)
from eval_utils import (
    diagonal_agreement_loss,
    encode_hard,
    evaluate_slotform_structure,
    make_hard_sequences,
    repeat_token_accuracy,
    rotate_slot_accuracy,
    slot_usage_entropy,
)
from statsutil import mean_ci_95, paired_ttest
from train import make_synthetic_world, sample_feature_batch, set_seed


@dataclass(frozen=True)
class HardScale:
    name: str
    n_clusters: int
    n_slots: int
    feature_dim: int
    hidden_dim: int
    embed_dim: int
    n_axes: int
    n_options: int
    steps: int
    lm_epochs: int
    batch_size: int
    seq_len: int
    noise: float
    lr: float
    n_seq_train: int = 4096
    n_seq_test: int = 1024


SCALES = [
    HardScale("S", 8, 5, 32, 64, 32, 5, 5, 800, 6, 128, 24, 0.12, 2e-3),
    HardScale("M", 24, 5, 64, 128, 64, 5, 5, 1500, 8, 128, 32, 0.15, 2e-3),
    HardScale("M_wide", 24, 5, 64, 256, 128, 5, 5, 1500, 8, 128, 32, 0.15, 1.5e-3),
]

METHODS = [
    "continuous",
    "flat_codebook",
    "slotform_supervised",
    "slotform_unsupervised",
    "slotform_diag_prior",
]


def build_encoder(method: str, cfg: HardScale, n_tokens: int) -> torch.nn.Module:
    if method == "continuous":
        return ContinuousEncoder(cfg.feature_dim, cfg.hidden_dim, cfg.embed_dim)
    if method == "flat_codebook":
        return FlatCodebookEncoder(
            cfg.feature_dim, cfg.hidden_dim, cfg.embed_dim, n_codes=n_tokens
        )
    return ClusterPositionEncoder(
        input_dim=cfg.feature_dim,
        hidden_dim=cfg.hidden_dim,
        n_clusters=cfg.n_clusters,
        n_axes=cfg.n_axes,
        n_options=cfg.n_options,
        embed_dim=cfg.embed_dim,
        n_slots=cfg.n_slots,
    )


def train_one(method: str, cfg: HardScale, seed: int, device: torch.device) -> dict[str, Any]:
    set_seed(seed)
    world = make_synthetic_world(cfg.n_clusters, cfg.n_slots, cfg.feature_dim, seed=seed)
    n_tokens = world["n_tokens"]
    encoder = build_encoder(method, cfg, n_tokens).to(device)
    decoder = TokenDecoder(cfg.embed_dim, n_tokens).to(device)
    opt = torch.optim.AdamW(
        list(encoder.parameters()) + list(decoder.parameters()),
        lr=cfg.lr,
        weight_decay=1e-4,
    )

    encoder.train()
    decoder.train()
    for step in range(1, cfg.steps + 1):
        temp = max(0.4, 1.5 * math.exp(-step / (cfg.steps * 0.45)))
        x, token_ids, true_cluster, true_slot = sample_feature_batch(
            world, cfg.batch_size, noise=cfg.noise, device=device
        )
        out = encoder.encode(x, temperature=temp, hard=False)
        loss = F.cross_entropy(decoder(out.embedding), token_ids)

        if method == "slotform_supervised":
            loss = loss + 0.35 * F.cross_entropy(out.cluster_logits, true_cluster)
            loss = loss + 0.5 * slot_commitment_loss(out.axis_probs, true_slot, cfg.n_axes)
            loss = loss - 0.02 * cluster_entropy(out.cluster_probs)
        elif method == "slotform_unsupervised":
            loss = loss - 0.02 * cluster_entropy(out.cluster_probs)
        elif method == "slotform_diag_prior":
            # No true labels: encourage diagonal geometry + cluster diversity + slot diversity
            loss = loss + 0.25 * diagonal_agreement_loss(out.axis_probs)
            loss = loss - 0.02 * cluster_entropy(out.cluster_probs)
            loss = loss - 0.02 * slot_usage_entropy(out.axis_probs)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0)
        opt.step()

    # Token recovery (fresh noise, deterministic encode)
    encoder.eval()
    decoder.eval()
    with torch.no_grad():
        x, token_ids, _, _ = sample_feature_batch(world, 2048, cfg.noise, device)
        emb = encode_hard(encoder, x)["embedding"]
        token_acc = (decoder(emb).argmax(-1) == token_ids).float().mean().item()

    structure = {
        "cluster_accuracy_hungarian": None,
        "slot_accuracy": None,
        "slot_accuracy_perm": None,
        "diagonal_rate": None,
        "n_clusters_used": None,
    }
    if method.startswith("slotform"):
        structure = evaluate_slotform_structure(encoder, world, device)

    # Hard LM
    train_seq = make_hard_sequences(world, cfg.n_seq_train, cfg.seq_len, seed + 101)
    test_seq = make_hard_sequences(world, cfg.n_seq_test, cfg.seq_len, seed + 707)
    repeat_base = repeat_token_accuracy(test_seq)
    rotate_base = rotate_slot_accuracy(test_seq, cfg.n_slots)

    lm = FeatureTransformerLM(
        encoder=encoder,
        n_tokens=n_tokens,
        embed_dim=cfg.embed_dim,
        input_dim=cfg.feature_dim,
        n_layers=2,
        n_heads=4 if cfg.embed_dim % 4 == 0 else 2,
        max_len=cfg.seq_len,
    ).to(device)
    lm.set_token_features(torch.tensor(world["features"], device=device))
    lm_opt = torch.optim.AdamW(lm.parameters(), lr=cfg.lr * 0.5, weight_decay=1e-4)
    loader = DataLoader(TensorDataset(train_seq), batch_size=64, shuffle=True)

    lm.train()
    for _ in range(cfg.lm_epochs):
        for (batch,) in loader:
            batch = batch.to(device)
            inp, tgt = batch[:, :-1], batch[:, 1:]
            logits = lm(inp, temperature=0.6, hard=False)
            loss = F.cross_entropy(logits.reshape(-1, n_tokens), tgt.reshape(-1))
            lm_opt.zero_grad(set_to_none=True)
            loss.backward()
            lm_opt.step()

    lm.eval()
    with torch.no_grad():
        inp = test_seq[:, :-1].to(device)
        tgt = test_seq[:, 1:].to(device)
        # Deterministic token embeds for LM eval: bypass Gumbel by using encode_hard path
        # FeatureTransformerLM still uses encoder.encode; monkey via hard=True gumbel is noisy.
        # Evaluate by manually embedding with encode_hard:
        b, t = inp.shape
        feats = lm.token_features[inp].reshape(b * t, -1)
        emb = encode_hard(encoder, feats)["embedding"].reshape(b, t, -1)
        positions = torch.arange(t, device=device).unsqueeze(0).expand(b, t)
        attn_mask = torch.nn.Transformer.generate_square_subsequent_mask(
            t, device=device
        )
        h = lm.blocks(emb + lm.pos(positions), mask=attn_mask, is_causal=True)
        logits = lm.head(h)
        lm_acc = (logits.argmax(-1) == tgt).float().mean().item()

    return {
        "method": method,
        "scale": cfg.name,
        "seed": seed,
        "n_tokens": n_tokens,
        "token_recovery_acc": float(token_acc),
        "lm_next_token_acc": float(lm_acc),
        "repeat_token_baseline": float(repeat_base),
        "rotate_slot_baseline": float(rotate_base),
        "lm_minus_repeat": float(lm_acc - repeat_base),
        "lm_minus_rotate": float(lm_acc - rotate_base),
        **structure,
    }


def summarize(runs: list[dict[str, Any]]) -> dict[str, Any]:
    scales = sorted({r["scale"] for r in runs})
    methods = sorted({r["method"] for r in runs})
    metrics = [
        "token_recovery_acc",
        "lm_next_token_acc",
        "lm_minus_repeat",
        "diagonal_rate",
        "cluster_accuracy_hungarian",
        "slot_accuracy_perm",
    ]
    by: dict[tuple[str, str], list] = {}
    for r in runs:
        by.setdefault((r["scale"], r["method"]), []).append(r)

    out: dict[str, Any] = {"by_scale_method": {}, "pairwise_lm": [], "baselines": {}}
    for scale in scales:
        # baselines identical across methods for a seed — average from any method
        reps = [r["repeat_token_baseline"] for r in runs if r["scale"] == scale]
        rots = [r["rotate_slot_baseline"] for r in runs if r["scale"] == scale]
        out["baselines"][scale] = {
            "repeat_token": mean_ci_95(reps),
            "rotate_slot": mean_ci_95(rots),
        }
        for method in methods:
            rows = by.get((scale, method), [])
            if not rows:
                continue
            entry: dict[str, Any] = {"n_seeds": len(rows), "metrics": {}}
            for m in metrics:
                vals = [r[m] for r in rows if r.get(m) is not None]
                if vals:
                    entry["metrics"][m] = mean_ci_95([float(v) for v in vals])
            out["by_scale_method"][f"{scale}/{method}"] = entry

    for scale in scales:
        for treatment in (
            "slotform_supervised",
            "slotform_unsupervised",
            "slotform_diag_prior",
        ):
            t_rows = sorted(by.get((scale, treatment), []), key=lambda r: r["seed"])
            for control in ("continuous", "flat_codebook"):
                c_map = {r["seed"]: r for r in by.get((scale, control), [])}
                paired = [r for r in t_rows if r["seed"] in c_map]
                if len(paired) < 2:
                    continue
                for metric in ("lm_next_token_acc", "token_recovery_acc", "lm_minus_repeat"):
                    a = [float(r[metric]) for r in paired]
                    b = [float(c_map[r["seed"]][metric]) for r in paired]
                    test = paired_ttest(a, b)
                    out["pairwise_lm"].append(
                        {
                            "scale": scale,
                            "treatment": treatment,
                            "control": control,
                            "metric": metric,
                            **test,
                            "treatment_mean": sum(a) / len(a),
                            "control_mean": sum(b) / len(b),
                        }
                    )
    return out


def verdict(summary: dict[str, Any]) -> dict[str, Any]:
    """Interpret whether harder tests show the method working beyond the toy setup."""
    claims = []
    # 1) Does any slotform beat repeat baseline on hard LM?
    beats_repeat = []
    for key, entry in summary["by_scale_method"].items():
        if "slotform" not in key:
            continue
        m = entry["metrics"].get("lm_minus_repeat")
        if m and m["ci95_low"] > 0:
            beats_repeat.append(key)
    claims.append(
        {
            "claim": "Slotform LM beats repeat-token baseline (95% CI)",
            "supported_by": beats_repeat,
            "supported": bool(beats_repeat),
        }
    )
    # 2) Unsupervised / diag_prior discovers diagonal geometry?
    diag = []
    for key, entry in summary["by_scale_method"].items():
        if not any(x in key for x in ("unsupervised", "diag_prior")):
            continue
        d = entry["metrics"].get("diagonal_rate")
        s = entry["metrics"].get("slot_accuracy_perm")
        if d and s and d["mean"] > 0.5 and s["mean"] > 0.5:
            diag.append(key)
    claims.append(
        {
            "claim": "Unsupervised/diag-prior recovers diagonal slots (mean diag>0.5 & slot_perm>0.5)",
            "supported_by": diag,
            "supported": bool(diag),
        }
    )
    # 3) Significant LM win vs continuous on hard task
    wins = [
        f"{r['scale']}/{r['treatment']} vs {r['control']}"
        for r in summary["pairwise_lm"]
        if r["metric"] == "lm_next_token_acc"
        and r["control"] == "continuous"
        and r["significant_0_05"]
        and r["mean_diff"] > 0
    ]
    claims.append(
        {
            "claim": "Significant LM win vs continuous on hard sequences",
            "supported_by": wins,
            "supported": bool(wins),
        }
    )
    # 4) Significant LM win vs flat
    wins_flat = [
        f"{r['scale']}/{r['treatment']} vs {r['control']}"
        for r in summary["pairwise_lm"]
        if r["metric"] == "lm_next_token_acc"
        and r["control"] == "flat_codebook"
        and r["significant_0_05"]
        and r["mean_diff"] > 0
    ]
    claims.append(
        {
            "claim": "Significant LM win vs flat codebook on hard sequences",
            "supported_by": wins_flat,
            "supported": bool(wins_flat),
        }
    )

    supported = sum(1 for c in claims if c["supported"])
    if supported >= 3:
        overall = "HARD_TESTS_SUPPORT_METHOD"
    elif supported >= 1:
        overall = "MIXED_HARD_TESTS"
    else:
        overall = "HARD_TESTS_DO_NOT_SUPPORT_STRONGER_CLAIMS"

    return {
        "overall": overall,
        "claims": claims,
        "reading": (
            "HARD_TESTS_SUPPORT_METHOD: stricter eval backs useful embeddings beyond toy saturation. "
            "MIXED: some stronger claims hold, others do not. "
            "HARD_TESTS_DO_NOT_SUPPORT_STRONGER_CLAIMS: mechanism may still wire up under supervision, "
            "but we still have not shown autonomous discovery / real LM value under hard rules."
        ),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--scales", nargs="+", default=["S", "M", "M_wide"])
    p.add_argument("--methods", nargs="+", default=METHODS)
    p.add_argument("--n-seeds", type=int, default=5)
    p.add_argument("--seed-start", type=int, default=0)
    p.add_argument(
        "--out",
        default=str(
            Path(__file__).resolve().parents[1]
            / "public"
            / "data"
            / "experiment_hard_results.json"
        ),
    )
    p.add_argument("--quick", action="store_true")
    args = p.parse_args()
    if args.quick:
        args.scales = ["S", "M"]
        args.n_seeds = 3
        args.methods = [
            "continuous",
            "flat_codebook",
            "slotform_supervised",
            "slotform_unsupervised",
            "slotform_diag_prior",
        ]

    scales = [s for s in SCALES if s.name in args.scales]
    methods = [m for m in METHODS if m in args.methods]
    seeds = list(range(args.seed_start, args.seed_start + args.n_seeds))
    device = torch.device("cpu")

    print(f"HARD RUN scales={[s.name for s in scales]} methods={methods} seeds={seeds}")
    t0 = time.time()
    runs = []
    for cfg in scales:
        for method in methods:
            for seed in seeds:
                print(f"→ {cfg.name}/{method}/seed={seed}")
                t1 = time.time()
                r = train_one(method, cfg, seed, device)
                r["wall_seconds"] = time.time() - t1
                runs.append(r)
                print(
                    f"  token={r['token_recovery_acc']:.3f} lm={r['lm_next_token_acc']:.3f} "
                    f"Δrep={r['lm_minus_repeat']:+.3f} diag={r.get('diagonal_rate')} "
                    f"({r['wall_seconds']:.1f}s)"
                )

    summary = summarize(runs)
    artifact = {
        "title": "Hard Slotform experiments",
        "config": {
            "scales": [asdict(s) for s in scales],
            "methods": methods,
            "seeds": seeds,
            "sequence_rule": "80% slot+1 same cluster; 12% cluster jump+slot+1; 8% noise",
            "alpha": 0.05,
        },
        "runs": runs,
        "summary": summary,
        "verdict": verdict(summary),
        "elapsed_seconds": time.time() - t0,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(artifact, indent=2))

    print("\n=== BASELINES (hard sequences) ===")
    for scale, b in summary["baselines"].items():
        print(
            f"{scale}: repeat={b['repeat_token']['mean']:.3f}  rotate={b['rotate_slot']['mean']:.3f}"
        )
    print("\n=== MEANS ===")
    for key, entry in summary["by_scale_method"].items():
        lm = entry["metrics"]["lm_next_token_acc"]
        tok = entry["metrics"]["token_recovery_acc"]
        dlt = entry["metrics"].get("lm_minus_repeat", {})
        extra = ""
        if "diagonal_rate" in entry["metrics"]:
            extra = (
                f"  diag={entry['metrics']['diagonal_rate']['mean']:.3f} "
                f"slot_perm={entry['metrics'].get('slot_accuracy_perm', {}).get('mean', float('nan')):.3f} "
                f"clus_H={entry['metrics'].get('cluster_accuracy_hungarian', {}).get('mean', float('nan')):.3f}"
            )
        print(
            f"{key:36s} token {tok['mean']:.3f}  lm {lm['mean']:.3f}  "
            f"Δrep {dlt.get('mean', float('nan')):+.3f}{extra}"
        )
    print("\n=== VERDICT ===")
    print(json.dumps(artifact["verdict"], indent=2))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
