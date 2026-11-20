#!/usr/bin/env python3
"""
Scaled multi-seed Slotform experiments with baselines, size sweeps,
and paired significance tests.

Methods
-------
- continuous: MLP → continuous embedding (no discrete bottleneck)
- flat_codebook: single Gumbel codebook of size n_tokens
- slotform: cluster + shared K×V position codes (the proposed method)
  - structure_loss=True uses weak cluster/slot commitment
  - structure_loss=False is token-ID recovery only (harder / more honest)

Primary metrics: held-out token recovery accuracy, LM next-token accuracy.
Slotform also reports cluster/slot/diagonal recovery when structure is evaluable.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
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
from statsutil import mean_ci_95, paired_ttest
from train import (
    evaluate_encoder,
    make_sequences,
    make_synthetic_world,
    sample_feature_batch,
    set_seed,
)


@dataclass(frozen=True)
class ScaleConfig:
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
    n_seq_train: int = 2048
    n_seq_test: int = 512


# Size variations: small / medium / large, plus a wide-shallow and deep-narrow variant
SCALES: list[ScaleConfig] = [
    ScaleConfig(
        name="S",
        n_clusters=8,
        n_slots=5,
        feature_dim=32,
        hidden_dim=64,
        embed_dim=32,
        n_axes=5,
        n_options=5,
        steps=600,
        lm_epochs=4,
        batch_size=128,
        seq_len=16,
        noise=0.10,
        lr=2e-3,
    ),
    ScaleConfig(
        name="M",
        n_clusters=24,
        n_slots=5,
        feature_dim=64,
        hidden_dim=128,
        embed_dim=64,
        n_axes=5,
        n_options=5,
        steps=1200,
        lm_epochs=6,
        batch_size=128,
        seq_len=24,
        noise=0.12,
        lr=2e-3,
    ),
    ScaleConfig(
        name="L",
        n_clusters=48,
        n_slots=5,
        feature_dim=96,
        hidden_dim=192,
        embed_dim=96,
        n_axes=5,
        n_options=5,
        steps=1800,
        lm_epochs=8,
        batch_size=128,
        seq_len=32,
        noise=0.15,
        lr=1.5e-3,
        n_seq_train=3072,
        n_seq_test=768,
    ),
    ScaleConfig(
        name="M_wide",
        n_clusters=24,
        n_slots=5,
        feature_dim=64,
        hidden_dim=256,
        embed_dim=128,
        n_axes=5,
        n_options=5,
        steps=1200,
        lm_epochs=6,
        batch_size=128,
        seq_len=24,
        noise=0.12,
        lr=1.5e-3,
    ),
    ScaleConfig(
        name="M_axes3",
        n_clusters=24,
        n_slots=5,
        feature_dim=64,
        hidden_dim=128,
        embed_dim=64,
        n_axes=3,
        n_options=5,
        steps=1200,
        lm_epochs=6,
        batch_size=128,
        seq_len=24,
        noise=0.12,
        lr=2e-3,
    ),
]


METHODS = (
    "continuous",
    "flat_codebook",
    "slotform",
    "slotform_unsupervised",
)


def build_encoder(method: str, cfg: ScaleConfig, n_tokens: int) -> torch.nn.Module:
    if method == "continuous":
        return ContinuousEncoder(cfg.feature_dim, cfg.hidden_dim, cfg.embed_dim)
    if method == "flat_codebook":
        return FlatCodebookEncoder(
            cfg.feature_dim, cfg.hidden_dim, cfg.embed_dim, n_codes=n_tokens
        )
    if method in ("slotform", "slotform_unsupervised"):
        return ClusterPositionEncoder(
            input_dim=cfg.feature_dim,
            hidden_dim=cfg.hidden_dim,
            n_clusters=cfg.n_clusters,
            n_axes=cfg.n_axes,
            n_options=cfg.n_options,
            embed_dim=cfg.embed_dim,
            n_slots=cfg.n_slots,
        )
    raise ValueError(method)


def train_one(
    method: str,
    cfg: ScaleConfig,
    seed: int,
    device: torch.device,
    verbose: bool = False,
) -> dict[str, Any]:
    set_seed(seed)
    world = make_synthetic_world(
        n_clusters=cfg.n_clusters,
        n_slots=cfg.n_slots,
        feature_dim=cfg.feature_dim,
        seed=seed,
    )
    n_tokens = world["n_tokens"]
    encoder = build_encoder(method, cfg, n_tokens).to(device)
    decoder = TokenDecoder(cfg.embed_dim, n_tokens).to(device)
    opt = torch.optim.AdamW(
        list(encoder.parameters()) + list(decoder.parameters()),
        lr=cfg.lr,
        weight_decay=1e-4,
    )

    use_structure = method == "slotform"
    encoder.train()
    decoder.train()
    last_token_acc = 0.0

    for step in range(1, cfg.steps + 1):
        temp = max(0.4, 1.5 * math.exp(-step / (cfg.steps * 0.45)))
        x, token_ids, true_cluster, true_slot = sample_feature_batch(
            world, cfg.batch_size, noise=cfg.noise, device=device
        )
        out = encoder.encode(x, temperature=temp, hard=False)
        logits = decoder(out.embedding)
        loss = F.cross_entropy(logits, token_ids)

        if use_structure and hasattr(out, "cluster_logits") and out.cluster_logits is not None:
            loss = loss + 0.35 * F.cross_entropy(out.cluster_logits, true_cluster)
            loss = loss + 0.5 * slot_commitment_loss(
                out.axis_probs, true_slot, cfg.n_axes
            )
            loss = loss - 0.02 * cluster_entropy(out.cluster_probs)
        elif method == "slotform_unsupervised" and hasattr(out, "cluster_probs"):
            # Mild anti-collapse only — no true cluster/slot labels
            loss = loss - 0.02 * cluster_entropy(out.cluster_probs)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0)
        opt.step()

        if step == cfg.steps or (verbose and step % 200 == 0):
            with torch.no_grad():
                last_token_acc = (logits.argmax(-1) == token_ids).float().mean().item()
            if verbose:
                print(
                    f"  [{method}/{cfg.name}/seed{seed}] step {step} "
                    f"token_acc={last_token_acc:.3f}"
                )

    # Held-out token recovery on clean prototypes + noise
    encoder.eval()
    decoder.eval()
    with torch.no_grad():
        x, token_ids, _, _ = sample_feature_batch(
            world, 2048, noise=cfg.noise, device=device
        )
        out = encoder.encode(x, temperature=0.5, hard=True)
        token_acc = (
            (decoder(out.embedding).argmax(-1) == token_ids).float().mean().item()
        )

    structure = {
        "cluster_accuracy": None,
        "slot_accuracy": None,
        "diagonal_rate": None,
    }
    if method in ("slotform", "slotform_unsupervised"):
        ev = evaluate_encoder(encoder, world, device)  # type: ignore[arg-type]
        structure = {
            "cluster_accuracy": ev["cluster_accuracy"],
            "slot_accuracy": ev["slot_accuracy"],
            "diagonal_rate": ev["diagonal_rate"],
        }

    # LM stage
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
    sequences = make_sequences(
        world, n_seq=cfg.n_seq_train, seq_len=cfg.seq_len, seed=seed + 101
    )
    loader = DataLoader(TensorDataset(sequences), batch_size=64, shuffle=True)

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
        test_seq = make_sequences(
            world, n_seq=cfg.n_seq_test, seq_len=cfg.seq_len, seed=seed + 707
        )
        inp = test_seq[:, :-1].to(device)
        tgt = test_seq[:, 1:].to(device)
        logits = lm(inp, temperature=0.5, hard=True)
        lm_acc = (logits.argmax(-1) == tgt).float().mean().item()
        # Chance baseline for this vocab
        chance = 1.0 / n_tokens

    return {
        "method": method,
        "scale": cfg.name,
        "seed": seed,
        "n_tokens": n_tokens,
        "token_recovery_acc": float(token_acc),
        "lm_next_token_acc": float(lm_acc),
        "lm_chance": float(chance),
        "lm_lift_over_chance": float(lm_acc / chance) if chance else float("nan"),
        **structure,
        "final_train_token_acc": float(last_token_acc),
    }


def summarize_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Group by (scale, method) and compute CI + pairwise tests vs continuous/flat."""
    scales = sorted({r["scale"] for r in runs})
    methods = sorted({r["method"] for r in runs})
    metrics = ["token_recovery_acc", "lm_next_token_acc"]

    by_key: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in runs:
        by_key.setdefault((r["scale"], r["method"]), []).append(r)

    summary: dict[str, Any] = {"by_scale_method": {}, "pairwise": []}

    for scale in scales:
        for method in methods:
            rows = by_key.get((scale, method), [])
            if not rows:
                continue
            entry: dict[str, Any] = {"n_seeds": len(rows), "metrics": {}}
            for m in metrics:
                vals = [float(r[m]) for r in rows]
                entry["metrics"][m] = mean_ci_95(vals)
            # structure metrics if present
            for m in ("cluster_accuracy", "slot_accuracy", "diagonal_rate"):
                vals = [r[m] for r in rows if r.get(m) is not None]
                if vals:
                    entry["metrics"][m] = mean_ci_95([float(v) for v in vals])
            summary["by_scale_method"][f"{scale}/{method}"] = entry

    # Pairwise: slotform* vs continuous and vs flat_codebook, per scale, on lm + token
    for scale in scales:
        for treatment in ("slotform", "slotform_unsupervised"):
            t_rows = sorted(by_key.get((scale, treatment), []), key=lambda r: r["seed"])
            if not t_rows:
                continue
            seeds = [r["seed"] for r in t_rows]
            for control in ("continuous", "flat_codebook"):
                c_rows = {
                    r["seed"]: r for r in by_key.get((scale, control), [])
                }
                paired_t = [r for r in t_rows if r["seed"] in c_rows]
                if len(paired_t) < 2:
                    continue
                for metric in metrics:
                    a = [float(r[metric]) for r in paired_t]
                    b = [float(c_rows[r["seed"]][metric]) for r in paired_t]
                    test = paired_ttest(a, b)
                    summary["pairwise"].append(
                        {
                            "scale": scale,
                            "treatment": treatment,
                            "control": control,
                            "metric": metric,
                            "seeds": seeds,
                            **test,
                            "treatment_mean": float(sum(a) / len(a)),
                            "control_mean": float(sum(b) / len(b)),
                        }
                    )

    # Best scale for slotform by mean LM acc
    slot_lm = []
    for scale in scales:
        key = f"{scale}/slotform"
        if key in summary["by_scale_method"]:
            m = summary["by_scale_method"][key]["metrics"]["lm_next_token_acc"]["mean"]
            slot_lm.append((scale, m))
    summary["best_slotform_scale_by_lm"] = (
        max(slot_lm, key=lambda x: x[1])[0] if slot_lm else None
    )
    return summary


def novelty_statement() -> dict[str, Any]:
    return {
        "short_answer": (
            "Partly novel as a specific design, not as a wholly new family. "
            "It sits in the discrete latent / vector-quantization lineage, with a "
            "distinctive shared within-cluster diagonal code constraint."
        ),
        "related_work": [
            {
                "name": "VQ-VAE / VQ-VAE-2",
                "relation": "Learned discrete codes via codebook + straight-through / commitment.",
            },
            {
                "name": "Product quantization / Residual VQ",
                "relation": "Factor codes into multiple smaller codebooks (similar to multi-axis funnel).",
            },
            {
                "name": "Hierarchical VQ / multi-level discrete latents",
                "relation": "Coarse then fine discrete choices — analogous to cluster then slot.",
            },
            {
                "name": "Softmax / Gumbel-Softmax bottlenecks",
                "relation": "Nondeterministic discrete selection during training.",
            },
        ],
        "what_is_distinctive": [
            "The same within-cluster position codes are shared by ALL clusters.",
            "Canonical diagonal slot layout (s,s,…,s) as a global geometry, not per-cluster free embeddings.",
            "Explicit capacity rule: each cluster holds at most n_slots tokens at fixed global positions.",
            "Designed so new clusters reuse slot geometry instead of allocating a flat vocab entry.",
        ],
        "honest_claim": (
            "Do not claim a brand-new ML paradigm. Claim a structured discrete embedding prior "
            "(cluster × shared slot codes) that can invent embeddings without a pretrained tokenizer, "
            "and test it against continuous and flat-codebook baselines across scales/seeds."
        ),
    }


def run_experiments(args: argparse.Namespace) -> dict[str, Any]:
    device = torch.device("cpu")
    scales = [s for s in SCALES if s.name in args.scales]
    methods = [m for m in METHODS if m in args.methods]
    seeds = list(range(args.seed_start, args.seed_start + args.n_seeds))

    print(
        f"Running scales={ [s.name for s in scales] } methods={methods} "
        f"seeds={seeds} on {device}"
    )
    t0 = time.time()
    runs: list[dict[str, Any]] = []

    for cfg in scales:
        for method in methods:
            for seed in seeds:
                t1 = time.time()
                print(f"→ {cfg.name}/{method}/seed={seed} (tokens={cfg.n_clusters*cfg.n_slots})")
                result = train_one(
                    method, cfg, seed, device, verbose=args.verbose
                )
                result["wall_seconds"] = time.time() - t1
                runs.append(result)
                print(
                    f"  token={result['token_recovery_acc']:.3f}  "
                    f"lm={result['lm_next_token_acc']:.3f}  "
                    f"({result['wall_seconds']:.1f}s)"
                )

    summary = summarize_runs(runs)
    artifact = {
        "title": "Slotform scaled multi-seed experiments",
        "novelty": novelty_statement(),
        "config": {
            "scales": [asdict(s) for s in scales],
            "methods": methods,
            "seeds": seeds,
            "device": str(device),
            "alpha": 0.05,
            "ci": "95% Student-t",
            "tests": "paired two-sided t-test across matched seeds",
        },
        "runs": runs,
        "summary": summary,
        "elapsed_seconds": time.time() - t0,
        "verdict": _verdict(summary),
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(artifact, indent=2))
    _print_report(artifact)
    print(f"\nWrote {out}")
    return artifact


def _verdict(summary: dict[str, Any]) -> dict[str, Any]:
    """Compact claim based on pairwise tests involving slotform LM accuracy."""
    wins = []
    loses = []
    for row in summary.get("pairwise", []):
        if row["treatment"] != "slotform" or row["metric"] != "lm_next_token_acc":
            continue
        key = f"{row['scale']}: vs {row['control']}"
        if row["significant_0_05"] and row["mean_diff"] > 0:
            wins.append(key)
        elif row["significant_0_05"] and row["mean_diff"] < 0:
            loses.append(key)
    return {
        "slotform_lm_significant_wins": wins,
        "slotform_lm_significant_losses": loses,
        "best_scale": summary.get("best_slotform_scale_by_lm"),
        "note": (
            "Significance at α=0.05, paired across seeds. "
            "A win means Slotform LM acc > control with p<0.05."
        ),
    }


def _print_report(artifact: dict[str, Any]) -> None:
    print("\n=== SUMMARY (mean ± 95% CI) ===")
    for key, entry in artifact["summary"]["by_scale_method"].items():
        tok = entry["metrics"]["token_recovery_acc"]
        lm = entry["metrics"]["lm_next_token_acc"]
        print(
            f"{key:28s}  token {tok['mean']:.3f} [{tok['ci95_low']:.3f},{tok['ci95_high']:.3f}]  "
            f"lm {lm['mean']:.3f} [{lm['ci95_low']:.3f},{lm['ci95_high']:.3f}]  n={entry['n_seeds']}"
        )
    print("\n=== PAIRWISE (Slotform family vs controls) ===")
    for row in artifact["summary"]["pairwise"]:
        sig = "YES" if row["significant_0_05"] else "no"
        print(
            f"{row['scale']}/{row['treatment']} vs {row['control']}  {row['metric']}: "
            f"Δ={row['mean_diff']:+.3f}  p={row['p_value']:.4f}  d={row['cohens_d']:.2f}  sig={sig}"
        )
    print("\n=== NOVELTY ===")
    print(artifact["novelty"]["short_answer"])
    print("\n=== VERDICT ===")
    print(json.dumps(artifact["verdict"], indent=2))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--scales",
        nargs="+",
        default=["S", "M", "M_wide", "M_axes3"],
        help="Which size configs to run (S M L M_wide M_axes3). L is slower.",
    )
    p.add_argument(
        "--methods",
        nargs="+",
        default=list(METHODS),
    )
    p.add_argument("--n-seeds", type=int, default=5)
    p.add_argument("--seed-start", type=int, default=0)
    p.add_argument("--verbose", action="store_true")
    p.add_argument(
        "--out",
        type=str,
        default=str(
            Path(__file__).resolve().parents[1]
            / "public"
            / "data"
            / "experiment_results.json"
        ),
    )
    p.add_argument(
        "--quick",
        action="store_true",
        help="Faster smoke: S+M only, 3 seeds, fewer methods",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.quick:
        args.scales = ["S", "M"]
        args.methods = ["continuous", "flat_codebook", "slotform"]
        args.n_seeds = 3
    run_experiments(args)
