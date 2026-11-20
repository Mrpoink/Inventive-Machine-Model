#!/usr/bin/env python3
"""
OOD / compositional test for unsupervised Slotform clustering.

Question
--------
Can early layers form clusters / embeddings for tokens (cluster×slot pairs)
never seen in training?

Protocol
--------
1. Build full synthetic world of C clusters × S slots.
2. Hold out a fraction of (c,s) pairs entirely from training.
3. Train unsupervised Slotform (and continuous / flat controls) ONLY on seen pairs,
   with token-id recovery among the *seen* vocab (no true cluster/slot labels).
4. Evaluate:
   a) Inductive: recover held-out token identity from noisy features
      (decoder extended / similarity to frozen class prototypes in embed space)
   b) Cluster generalization: do held-out tokens land in coherent clusters
      under Hungarian matching on the full set?
   c) Compositional: for held-out (c,s), is embedding ≈ cluster_embed[c] + slot_embed[s]
      geometry measurable via nearest seen neighbors sharing c or s?

This directly targets unsupervised embedding creation for unseen tokens.
"""

from __future__ import annotations

import argparse
import json
import math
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
)
from eval_utils import encode_hard, hungarian_cluster_accuracy, make_hard_sequences
from statsutil import mean_ci_95, paired_ttest
from train import make_synthetic_world, set_seed


@dataclass(frozen=True)
class Cfg:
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
    holdout_frac: float
    noise: float
    lr: float
    batch_size: int = 128
    seq_len: int = 24


CFGS = [
    Cfg("S", 8, 5, 32, 64, 32, 5, 5, 1000, 6, 0.25, 0.12, 2e-3),
    Cfg("M", 24, 5, 64, 128, 64, 5, 5, 1600, 8, 0.25, 0.15, 2e-3),
]


def split_tokens(world: dict, holdout_frac: float, seed: int) -> dict:
    rng = np.random.default_rng(seed + 99)
    n_tokens = world["n_tokens"]
    n_hold = max(1, int(round(n_tokens * holdout_frac)))
    # Hold out whole (c,s) cells uniformly
    all_ids = np.arange(n_tokens)
    hold = np.array(sorted(rng.choice(all_ids, size=n_hold, replace=False)))
    seen = np.array(sorted(set(all_ids.tolist()) - set(hold.tolist())))
    return {
        "seen_ids": seen,
        "hold_ids": hold,
        "n_seen": int(len(seen)),
        "n_hold": int(len(hold)),
    }


def sample_seen_batch(
    world: dict,
    seen_ids: np.ndarray,
    batch_size: int,
    noise: float,
    device: torch.device,
):
    idx = torch.randint(0, len(seen_ids), (batch_size,), device=device)
    # local labels 0..n_seen-1 for decoder
    local = idx
    global_ids = torch.tensor(seen_ids, device=device)[local]
    feats = torch.tensor(world["features"], device=device)[global_ids]
    x = F.normalize(feats + noise * torch.randn_like(feats), dim=-1)
    n_slots = world["n_slots"]
    true_cluster = global_ids // n_slots
    true_slot = global_ids % n_slots
    return x, local, global_ids, true_cluster, true_slot


def build_encoder(method: str, cfg: Cfg, n_codes: int) -> torch.nn.Module:
    if method == "continuous":
        return ContinuousEncoder(cfg.feature_dim, cfg.hidden_dim, cfg.embed_dim)
    if method == "flat_codebook":
        # codebook sized to SEEN vocab only (fair)
        return FlatCodebookEncoder(
            cfg.feature_dim, cfg.hidden_dim, cfg.embed_dim, n_codes=n_codes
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


@torch.no_grad()
def embed_all(encoder, world, device):
    feats = torch.tensor(world["features"], device=device)
    return encode_hard(encoder, feats)["embedding"]


@torch.no_grad()
def nearest_neighbor_acc(
    emb: torch.Tensor, query_ids: np.ndarray, gallery_ids: np.ndarray, labels: np.ndarray
) -> float:
    """Classify query by nearest gallery embedding; labels are true global token ids or attributes."""
    q = F.normalize(emb[torch.tensor(query_ids, device=emb.device)], dim=-1)
    g = F.normalize(emb[torch.tensor(gallery_ids, device=emb.device)], dim=-1)
    sim = q @ g.T
    nn = sim.argmax(-1).cpu().numpy()
    pred = labels[gallery_ids][nn] if False else None
    # labels aligned to full vocab
    gallery_labels = labels[gallery_ids]
    query_labels = labels[query_ids]
    pred_labels = gallery_labels[nn]
    return float((pred_labels == query_labels).mean())


@torch.no_grad()
def attribute_nn_acc(
    emb: torch.Tensor,
    query_ids: np.ndarray,
    gallery_ids: np.ndarray,
    attr: np.ndarray,
) -> float:
    q = F.normalize(emb[torch.tensor(query_ids, device=emb.device)], dim=-1)
    g = F.normalize(emb[torch.tensor(gallery_ids, device=emb.device)], dim=-1)
    nn = (q @ g.T).argmax(-1).cpu().numpy()
    return float((attr[gallery_ids][nn] == attr[query_ids]).mean())


@torch.no_grad()
def compositional_score(
    emb: torch.Tensor,
    world: dict,
    hold_ids: np.ndarray,
    seen_ids: np.ndarray,
) -> dict:
    """
    For each held-out token (c,s), check whether its nearest seen neighbor
    shares cluster c and/or slot s more often than chance.
    """
    n_slots = world["n_slots"]
    clusters = np.array([t["true_cluster"] for t in world["tokens"]])
    slots = np.array([t["true_slot"] for t in world["tokens"]])
    share_c = attribute_nn_acc(emb, hold_ids, seen_ids, clusters)
    share_s = attribute_nn_acc(emb, hold_ids, seen_ids, slots)
    # chance
    chance_c = 1.0 / world["n_clusters"]
    chance_s = 1.0 / n_slots
    return {
        "nn_share_cluster": share_c,
        "nn_share_slot": share_s,
        "chance_cluster": chance_c,
        "chance_slot": chance_s,
        "lift_cluster": share_c / chance_c,
        "lift_slot": share_s / chance_s,
    }


def train_one(method: str, cfg: Cfg, seed: int, device: torch.device) -> dict[str, Any]:
    set_seed(seed)
    world = make_synthetic_world(cfg.n_clusters, cfg.n_slots, cfg.feature_dim, seed=seed)
    split = split_tokens(world, cfg.holdout_frac, seed)
    seen_ids = split["seen_ids"]
    hold_ids = split["hold_ids"]
    n_seen = split["n_seen"]

    # Map global->local for seen decoder
    global_to_local = {int(g): i for i, g in enumerate(seen_ids.tolist())}

    encoder = build_encoder(method, cfg, n_codes=n_seen).to(device)
    decoder = TokenDecoder(cfg.embed_dim, n_seen).to(device)
    opt = torch.optim.AdamW(
        list(encoder.parameters()) + list(decoder.parameters()),
        lr=cfg.lr,
        weight_decay=1e-4,
    )

    encoder.train()
    decoder.train()
    for step in range(1, cfg.steps + 1):
        temp = max(0.4, 1.5 * math.exp(-step / (cfg.steps * 0.45)))
        x, local, global_ids, _, _ = sample_seen_batch(
            world, seen_ids, cfg.batch_size, cfg.noise, device
        )
        out = encoder.encode(x, temperature=temp, hard=False)
        loss = F.cross_entropy(decoder(out.embedding), local)
        if method == "slotform_unsupervised" and hasattr(out, "cluster_probs"):
            loss = loss - 0.02 * cluster_entropy(out.cluster_probs)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0)
        opt.step()

    encoder.eval()
    decoder.eval()
    emb = embed_all(encoder, world, device)

    # Seen token recovery (local decoder)
    with torch.no_grad():
        x, local, _, _, _ = sample_seen_batch(world, seen_ids, 2048, cfg.noise, device)
        e = encode_hard(encoder, x)["embedding"]
        seen_token_acc = (decoder(e).argmax(-1) == local).float().mean().item()

    clusters = np.array([t["true_cluster"] for t in world["tokens"]])
    slots = np.array([t["true_slot"] for t in world["tokens"]])

    # Held-out: cannot use seen-only decoder. Use NN in embedding space among ALL
    # embeddings... but hold embeddings weren't trained as classes. Fair OOD test:
    # nearest SEEN neighbor predicting cluster/slot attributes, and prototype completion.
    comp = compositional_score(emb, world, hold_ids, seen_ids)

    # Cluster coherence on FULL set via predicted clusters (slotform only)
    structure = {
        "cluster_acc_hungarian_full": None,
        "cluster_acc_hungarian_holdout": None,
        "n_clusters_used": None,
        "diagonal_rate_full": None,
    }
    if method.startswith("slotform"):
        out = encode_hard(encoder, torch.tensor(world["features"], device=device))
        pred_c = out["cluster_ids"].cpu().numpy()
        pred_axes = out["axis_ids"].cpu().numpy()
        structure["cluster_acc_hungarian_full"] = hungarian_cluster_accuracy(
            clusters, pred_c, cfg.n_clusters
        )
        structure["cluster_acc_hungarian_holdout"] = hungarian_cluster_accuracy(
            clusters[hold_ids], pred_c[hold_ids], cfg.n_clusters
        )
        structure["n_clusters_used"] = int(len(set(pred_c.tolist())))
        on_diag = (pred_axes == pred_axes[:, :1]).all(axis=1)
        structure["diagonal_rate_full"] = float(on_diag.mean())
        structure["diagonal_rate_holdout"] = float(on_diag[hold_ids].mean())

    # Prototype arithmetic test for held-out (c,s):
    # find mean emb of seen with cluster c, mean emb of seen with slot s,
    # score cosine(hold_emb, cluster_mean + slot_mean - global_mean)
    with torch.no_grad():
        E = emb.cpu()
        gmean = E[torch.tensor(seen_ids)].mean(0)
        arith_hits = 0
        for hid in hold_ids.tolist():
            c = clusters[hid]
            s = slots[hid]
            seen_c = [i for i in seen_ids.tolist() if clusters[i] == c]
            seen_s = [i for i in seen_ids.tolist() if slots[i] == s]
            if not seen_c or not seen_s:
                continue
            proto = E[torch.tensor(seen_c)].mean(0) + E[torch.tensor(seen_s)].mean(0) - gmean
            # rank held-out among all hold_ids by cosine to proto — or vs all tokens
            # Simpler: is true hold embedding closer to this proto than to random protos?
            true = F.cosine_similarity(E[hid].unsqueeze(0), proto.unsqueeze(0)).item()
            # compare to proto built from wrong slot
            wrong_s = (s + 1) % cfg.n_slots
            seen_ws = [i for i in seen_ids.tolist() if slots[i] == wrong_s]
            if not seen_ws:
                continue
            wrong = E[torch.tensor(seen_c)].mean(0) + E[torch.tensor(seen_ws)].mean(0) - gmean
            wrong_sc = F.cosine_similarity(E[hid].unsqueeze(0), wrong.unsqueeze(0)).item()
            if true > wrong_sc:
                arith_hits += 1
        arith_acc = float(arith_hits / max(len(hold_ids), 1))

    # LM only on sequences composed of SEEN tokens; then evaluate next-token among seen
    # Filter hard sequences to seen-only vocab by remapping generation
    def make_seen_sequences(n_seq, seq_len, seed_seq):
        rng = np.random.default_rng(seed_seq)
        # sample only from seen global ids
        seqs = np.zeros((n_seq, seq_len), dtype=np.int64)
        seen_list = seen_ids.tolist()
        # Prefer slot-rotate when possible within seen set
        by_c = {}
        for gid in seen_list:
            by_c.setdefault(int(clusters[gid]), []).append(int(gid))
        for i in range(n_seq):
            gid = int(rng.choice(seen_list))
            for t in range(seq_len):
                seqs[i, t] = gid
                c = int(clusters[gid])
                s = int(slots[gid])
                nxt_s = (s + 1) % cfg.n_slots
                cand = c * cfg.n_slots + nxt_s
                r = rng.random()
                if r < 0.8 and cand in global_to_local:
                    gid = cand
                elif r < 0.92:
                    # jump cluster to another seen token
                    gid = int(rng.choice(seen_list))
                else:
                    gid = int(rng.choice(seen_list))
        return torch.tensor(seqs)

    train_seq = make_seen_sequences(2048, cfg.seq_len, seed + 101)
    test_seq = make_seen_sequences(512, cfg.seq_len, seed + 707)

    # Local-id LM head over seen vocab
    # Remap sequences to local ids for LM
    def to_local(seq: torch.Tensor) -> torch.Tensor:
        flat = seq.reshape(-1).tolist()
        loc = [global_to_local[int(g)] for g in flat]
        return torch.tensor(loc, dtype=torch.long).reshape(seq.shape)

    train_local = to_local(train_seq)
    test_local = to_local(test_seq)

    # Feature table for seen tokens only (rows = local id)
    seen_feats = torch.tensor(world["features"][seen_ids], device=device)
    lm = FeatureTransformerLM(
        encoder=encoder,
        n_tokens=n_seen,
        embed_dim=cfg.embed_dim,
        input_dim=cfg.feature_dim,
        n_layers=2,
        n_heads=4 if cfg.embed_dim % 4 == 0 else 2,
        max_len=cfg.seq_len,
    ).to(device)
    lm.set_token_features(seen_feats)
    lm_opt = torch.optim.AdamW(lm.parameters(), lr=cfg.lr * 0.5, weight_decay=1e-4)
    loader = DataLoader(TensorDataset(train_local), batch_size=64, shuffle=True)
    lm.train()
    for _ in range(cfg.lm_epochs):
        for (batch,) in loader:
            batch = batch.to(device)
            inp, tgt = batch[:, :-1], batch[:, 1:]
            logits = lm(inp, temperature=0.6, hard=False)
            loss = F.cross_entropy(logits.reshape(-1, n_seen), tgt.reshape(-1))
            lm_opt.zero_grad(set_to_none=True)
            loss.backward()
            lm_opt.step()
    lm.eval()
    with torch.no_grad():
        inp = test_local[:, :-1].to(device)
        tgt = test_local[:, 1:].to(device)
        b, t = inp.shape
        feats = lm.token_features[inp].reshape(b * t, -1)
        e = encode_hard(encoder, feats)["embedding"].reshape(b, t, -1)
        pos = torch.arange(t, device=device).unsqueeze(0).expand(b, t)
        attn_mask = torch.nn.Transformer.generate_square_subsequent_mask(
            t, device=device
        )
        logits = lm.head(lm.blocks(e + lm.pos(pos), mask=attn_mask, is_causal=True))
        lm_acc = (logits.argmax(-1) == tgt).float().mean().item()

    return {
        "method": method,
        "scale": cfg.name,
        "seed": seed,
        "n_seen": n_seen,
        "n_hold": split["n_hold"],
        "seen_token_acc": float(seen_token_acc),
        "holdout_nn_share_cluster": float(comp["nn_share_cluster"]),
        "holdout_nn_share_slot": float(comp["nn_share_slot"]),
        "holdout_lift_cluster": float(comp["lift_cluster"]),
        "holdout_lift_slot": float(comp["lift_slot"]),
        "holdout_arith_acc": float(arith_acc),
        "lm_seen_acc": float(lm_acc),
        **structure,
    }


def summarize(runs: list[dict[str, Any]]) -> dict[str, Any]:
    scales = sorted({r["scale"] for r in runs})
    methods = sorted({r["method"] for r in runs})
    metrics = [
        "seen_token_acc",
        "holdout_nn_share_cluster",
        "holdout_nn_share_slot",
        "holdout_lift_cluster",
        "holdout_lift_slot",
        "holdout_arith_acc",
        "lm_seen_acc",
        "cluster_acc_hungarian_full",
        "cluster_acc_hungarian_holdout",
        "diagonal_rate_full",
    ]
    by: dict[tuple[str, str], list] = {}
    for r in runs:
        by.setdefault((r["scale"], r["method"]), []).append(r)
    out = {"by_scale_method": {}, "pairwise": []}
    for scale in scales:
        for method in methods:
            rows = by.get((scale, method), [])
            if not rows:
                continue
            entry = {"n_seeds": len(rows), "metrics": {}}
            for m in metrics:
                vals = [r[m] for r in rows if r.get(m) is not None]
                if vals:
                    entry["metrics"][m] = mean_ci_95([float(v) for v in vals])
            out["by_scale_method"][f"{scale}/{method}"] = entry

    for scale in scales:
        t_rows = sorted(
            by.get((scale, "slotform_unsupervised"), []), key=lambda r: r["seed"]
        )
        for control in ("continuous", "flat_codebook"):
            cmap = {r["seed"]: r for r in by.get((scale, control), [])}
            paired = [r for r in t_rows if r["seed"] in cmap]
            if len(paired) < 2:
                continue
            for metric in (
                "holdout_nn_share_cluster",
                "holdout_nn_share_slot",
                "holdout_arith_acc",
            ):
                a = [float(r[metric]) for r in paired]
                b = [float(cmap[r["seed"]][metric]) for r in paired]
                out["pairwise"].append(
                    {
                        "scale": scale,
                        "treatment": "slotform_unsupervised",
                        "control": control,
                        "metric": metric,
                        **paired_ttest(a, b),
                        "treatment_mean": sum(a) / len(a),
                        "control_mean": sum(b) / len(b),
                    }
                )
    return out


def verdict(summary: dict[str, Any], cfgs: list[Cfg]) -> dict[str, Any]:
    claims = []
    # Cluster lift > 1.5 with CI above chance-ish
    cluster_gen = []
    for key, entry in summary["by_scale_method"].items():
        if "slotform_unsupervised" not in key:
            continue
        m = entry["metrics"].get("holdout_nn_share_cluster")
        # chance depends on scale; use lift metric
        lift = entry["metrics"].get("holdout_lift_cluster")
        if lift and lift["ci95_low"] > 1.0:
            cluster_gen.append(key)
    claims.append(
        {
            "claim": "Unsupervised Slotform: held-out tokens NN-match true cluster above chance (lift CI>1)",
            "supported": bool(cluster_gen),
            "supported_by": cluster_gen,
        }
    )
    slot_gen = []
    for key, entry in summary["by_scale_method"].items():
        if "slotform_unsupervised" not in key:
            continue
        lift = entry["metrics"].get("holdout_lift_slot")
        if lift and lift["ci95_low"] > 1.0:
            slot_gen.append(key)
    claims.append(
        {
            "claim": "Unsupervised Slotform: held-out tokens NN-match true slot above chance (lift CI>1)",
            "supported": bool(slot_gen),
            "supported_by": slot_gen,
        }
    )
    arith = []
    for key, entry in summary["by_scale_method"].items():
        if "slotform_unsupervised" not in key:
            continue
        m = entry["metrics"].get("holdout_arith_acc")
        if m and m["ci95_low"] > 0.55:  # > slightly above coin-flip between true/wrong slot
            arith.append(key)
    claims.append(
        {
            "claim": "Held-out compositional arithmetic (cluster+slot proto) prefers true slot (CI>0.55)",
            "supported": bool(arith),
            "supported_by": arith,
        }
    )
    # Better than continuous on holdout cluster share?
    wins = [
        f"{r['scale']} vs {r['control']}"
        for r in summary["pairwise"]
        if r["metric"] == "holdout_nn_share_cluster"
        and r["significant_0_05"]
        and r["mean_diff"] > 0
    ]
    claims.append(
        {
            "claim": "Significant holdout-cluster NN win vs continuous/flat",
            "supported": bool(wins),
            "supported_by": wins,
        }
    )
    n_yes = sum(1 for c in claims if c["supported"])
    if n_yes >= 3:
        overall = "UNSUPERVISED_OOD_SUPPORTED"
    elif n_yes >= 1:
        overall = "UNSUPERVISED_OOD_MIXED"
    else:
        overall = "UNSUPERVISED_OOD_NOT_SUPPORTED"
    return {
        "overall": overall,
        "claims": claims,
        "note": (
            "This tests whether unsupervised early layers organize held-out tokens by "
            "cluster/slot structure — i.e. invent usable structure for unseen (c,s) pairs."
        ),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scales", nargs="+", default=["S", "M"])
    ap.add_argument(
        "--methods",
        nargs="+",
        default=["continuous", "flat_codebook", "slotform_unsupervised"],
    )
    ap.add_argument("--n-seeds", type=int, default=5)
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument(
        "--out",
        default=str(
            Path(__file__).resolve().parents[1]
            / "public"
            / "data"
            / "experiment_ood_results.json"
        ),
    )
    args = ap.parse_args()
    if args.quick:
        args.scales = ["S", "M"]
        args.n_seeds = 3

    scales = [c for c in CFGS if c.name in args.scales]
    methods = args.methods
    seeds = list(range(args.seed_start, args.seed_start + args.n_seeds))
    device = torch.device("cpu")

    print(f"OOD RUN scales={[s.name for s in scales]} methods={methods} seeds={seeds}")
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
                    f"  seen={r['seen_token_acc']:.3f} hold_c={r['holdout_nn_share_cluster']:.3f} "
                    f"hold_s={r['holdout_nn_share_slot']:.3f} arith={r['holdout_arith_acc']:.3f} "
                    f"clusH_hold={r.get('cluster_acc_hungarian_holdout')} ({r['wall_seconds']:.1f}s)"
                )

    summary = summarize(runs)
    artifact = {
        "title": "Unsupervised OOD / compositional Slotform test",
        "question": (
            "Can early layers develop clusters/embeddings for tokens "
            "(cluster×slot pairs) never seen in training?"
        ),
        "config": {
            "scales": [asdict(s) for s in scales],
            "methods": methods,
            "seeds": seeds,
            "holdout": "25% of (c,s) pairs never trained as classes",
        },
        "runs": runs,
        "summary": summary,
        "verdict": verdict(summary, scales),
        "elapsed_seconds": time.time() - t0,
        "clarification": {
            "prior_statement": (
                "Earlier 'unsupervised failed' meant: failed to learn the intended "
                "diagonal shared-slot codes — NOT that it created no embeddings at all."
            ),
            "embeddings_vs_geometry": (
                "Unsupervised Slotform still invents discrete embeddings that recover "
                "seen tokens; the open question is whether early clustering generalizes "
                "to unseen (c,s) combinations."
            ),
        },
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(artifact, indent=2))

    print("\n=== MEANS ===")
    for key, entry in summary["by_scale_method"].items():
        hc = entry["metrics"]["holdout_nn_share_cluster"]
        hs = entry["metrics"]["holdout_nn_share_slot"]
        ar = entry["metrics"]["holdout_arith_acc"]
        print(
            f"{key:32s} hold_c {hc['mean']:.3f} [{hc['ci95_low']:.3f},{hc['ci95_high']:.3f}]  "
            f"hold_s {hs['mean']:.3f}  arith {ar['mean']:.3f}"
        )
    print("\n=== VERDICT ===")
    print(json.dumps(artifact["verdict"], indent=2))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
