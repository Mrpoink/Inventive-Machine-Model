#!/usr/bin/env python3
"""
Re-run the HARD LM suite (slot-rotate sequences, Hungarian structure,
repeat/rotate baselines) using shared-slot tokenizers:

  - radial
  - residual_vq
  - hybrid (radial + residual direction)

Plus continuous / flat_codebook baselines for head-to-head comparison
with the previous Slotform hard test.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from baselines import ContinuousEncoder, FeatureTransformerLM, FlatCodebookEncoder, SimpleEncodeResult
from cluster_position_encoder import TokenDecoder
from eval_utils import (
    encode_hard,
    hungarian_cluster_accuracy,
    make_hard_sequences,
    repeat_token_accuracy,
    rotate_slot_accuracy,
)
from shared_slot_tokenizers import (
    HybridRadialResidualTokenizer,
    RadialSlotTokenizer,
    ResidualVQTokenizer,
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
    steps: int
    lm_epochs: int
    batch_size: int
    seq_len: int
    noise: float
    lr: float
    n_seq_train: int = 4096
    n_seq_test: int = 1024
    # hybrid factors (radial shells × direction codes); product ≈ n_slots when equal
    n_radial: int = 5
    n_dir: int = 5


SCALES = [
    HardScale("S", 8, 5, 32, 64, 32, 800, 6, 128, 24, 0.12, 2e-3),
    HardScale("M", 24, 5, 64, 128, 64, 1500, 8, 128, 32, 0.15, 2e-3),
    HardScale("M_wide", 24, 5, 64, 256, 128, 1500, 8, 128, 32, 0.15, 1.5e-3),
]

TOKENIZER_METHODS = ("radial", "residual_vq", "hybrid")
BASELINE_METHODS = ("continuous", "flat_codebook")
METHODS = TOKENIZER_METHODS + BASELINE_METHODS


class SharedSlotTorchEncoder(nn.Module):
    """
    Frozen shared-slot tokenizer + learnable projection to embed_dim.
    Fits on numpy samples; encode() matches FeatureTransformerLM interface.
    """

    def __init__(
        self,
        method: str,
        n_clusters: int,
        n_slots: int,
        feature_dim: int,
        hidden_dim: int,
        embed_dim: int,
        n_radial: int = 5,
        n_dir: int = 5,
    ):
        super().__init__()
        self.method = method
        self.n_clusters = n_clusters
        self.n_slots = n_slots
        self.feature_dim = feature_dim
        self.embed_dim = embed_dim
        self.n_radial = n_radial
        self.n_dir = n_dir
        self.tokenizer: Any = None
        self.proj = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embed_dim),
        )

    def fit_tokenizer(self, x_np: np.ndarray, seed: int = 0) -> None:
        if self.method == "radial":
            self.tokenizer = RadialSlotTokenizer(self.n_clusters, self.n_slots).fit(
                x_np, seed=seed
            )
        elif self.method == "residual_vq":
            self.tokenizer = ResidualVQTokenizer(self.n_clusters, self.n_slots).fit(
                x_np, seed=seed
            )
        elif self.method == "hybrid":
            self.tokenizer = HybridRadialResidualTokenizer(
                self.n_clusters, self.n_radial, self.n_dir
            ).fit(x_np, seed=seed)
            self.n_slots = self.tokenizer.n_slots
        else:
            raise ValueError(self.method)

    def _compose_np(self, x_np: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        assert self.tokenizer is not None
        enc = self.tokenizer.encode(x_np)
        if self.method == "hybrid":
            return enc.embedding, enc.cluster, enc.direction  # direction ≈ true slot proxy
        return enc.embedding, enc.cluster, enc.slot

    def encode(
        self, x: torch.Tensor, temperature: float = 1.0, hard: bool = False
    ) -> SimpleEncodeResult:
        del temperature, hard
        assert self.tokenizer is not None
        x_np = x.detach().cpu().numpy().astype(np.float32)
        composed, clusters, slots = self._compose_np(x_np)
        composed_t = torch.tensor(composed, device=x.device, dtype=x.dtype)
        emb = self.proj(composed_t)
        cluster_ids = torch.tensor(clusters, device=x.device, dtype=torch.long)
        slot_ids = torch.tensor(slots, device=x.device, dtype=torch.long)
        return SimpleEncodeResult(
            embedding=emb,
            cluster_ids=cluster_ids,
            code_ids=slot_ids,
        )

    def forward(
        self, x: torch.Tensor, temperature: float = 1.0, hard: bool = False
    ) -> SimpleEncodeResult:
        return self.encode(x, temperature=temperature, hard=hard)


def fit_data_from_world(world: dict, noise: float, seed: int, n_per: int = 20) -> np.ndarray:
    rng = np.random.default_rng(seed)
    feats = world["features"]
    xs = []
    for tid in range(world["n_tokens"]):
        base = feats[tid]
        for _ in range(n_per):
            x = base + noise * rng.normal(0, 1, size=base.shape).astype(np.float32)
            x = (x / (np.linalg.norm(x) + 1e-8)).astype(np.float32)
            xs.append(x)
    return np.stack(xs)


def structure_from_tokenizer(encoder: SharedSlotTorchEncoder, world: dict) -> dict[str, Any]:
    feats = world["features"].astype(np.float32)
    assert encoder.tokenizer is not None
    enc = encoder.tokenizer.encode(feats)
    if encoder.method == "hybrid":
        pred_c = enc.cluster
        # Use direction code as slot proxy (true world slots are directional)
        pred_s = enc.direction
        n_slot_codes = encoder.n_dir
    else:
        pred_c = enc.cluster
        pred_s = enc.slot
        n_slot_codes = encoder.n_slots
    true_c = np.array([t["true_cluster"] for t in world["tokens"]])
    true_s = np.array([t["true_slot"] for t in world["tokens"]])
    cluster_acc = hungarian_cluster_accuracy(true_c, pred_c, world["n_clusters"])

    # Permutation slot accuracy
    mapping: dict[int, int] = {}
    for s in range(world["n_slots"]):
        mask = true_s == s
        if mask.any():
            votes = pred_s[mask]
            mapping[s] = int(Counter(votes.tolist()).most_common(1)[0][0])
    mapped_ok = sum(
        1 for i, s in enumerate(true_s) if mapping.get(int(s), -999) == int(pred_s[i])
    )
    slot_perm = float(mapped_ok / len(true_s))
    raw = float((pred_s == true_s).mean()) if n_slot_codes == world["n_slots"] else float("nan")
    return {
        "cluster_accuracy_hungarian": float(cluster_acc),
        "slot_accuracy": raw,
        "slot_accuracy_perm": slot_perm,
        "n_clusters_used": int(len(set(pred_c.tolist()))),
        "n_slots_used": int(len(set(pred_s.tolist()))),
    }


def build_encoder(method: str, cfg: HardScale, n_tokens: int) -> nn.Module:
    if method == "continuous":
        return ContinuousEncoder(cfg.feature_dim, cfg.hidden_dim, cfg.embed_dim)
    if method == "flat_codebook":
        return FlatCodebookEncoder(
            cfg.feature_dim, cfg.hidden_dim, cfg.embed_dim, n_codes=n_tokens
        )
    return SharedSlotTorchEncoder(
        method=method,
        n_clusters=cfg.n_clusters,
        n_slots=cfg.n_slots,
        feature_dim=cfg.feature_dim,
        hidden_dim=cfg.hidden_dim,
        embed_dim=cfg.embed_dim,
        n_radial=cfg.n_radial,
        n_dir=cfg.n_dir,
    )


@torch.no_grad()
def encode_for_eval(encoder: nn.Module, x: torch.Tensor) -> dict:
    if isinstance(encoder, SharedSlotTorchEncoder):
        out = encoder.encode(x)
        return {
            "embedding": out.embedding,
            "cluster_ids": out.cluster_ids,
            "code_ids": out.code_ids,
        }
    return encode_hard(encoder, x)


def train_one(method: str, cfg: HardScale, seed: int, device: torch.device) -> dict[str, Any]:
    set_seed(seed)
    world = make_synthetic_world(cfg.n_clusters, cfg.n_slots, cfg.feature_dim, seed=seed)
    n_tokens = world["n_tokens"]
    encoder = build_encoder(method, cfg, n_tokens).to(device)

    if isinstance(encoder, SharedSlotTorchEncoder):
        x_fit = fit_data_from_world(world, cfg.noise, seed=seed, n_per=20)
        encoder.fit_tokenizer(x_fit, seed=seed)

    decoder = TokenDecoder(cfg.embed_dim, n_tokens).to(device)
    params = list(encoder.parameters()) + list(decoder.parameters())
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=1e-4)

    encoder.train()
    decoder.train()
    for step in range(1, cfg.steps + 1):
        temp = max(0.4, 1.5 * math.exp(-step / (cfg.steps * 0.45)))
        x, token_ids, _, _ = sample_feature_batch(world, cfg.batch_size, cfg.noise, device)
        if isinstance(encoder, SharedSlotTorchEncoder):
            out = encoder.encode(x)
        else:
            out = encoder.encode(x, temperature=temp, hard=False)
        loss = F.cross_entropy(decoder(out.embedding), token_ids)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0)
        opt.step()

    encoder.eval()
    decoder.eval()
    with torch.no_grad():
        x, token_ids, _, _ = sample_feature_batch(world, 2048, cfg.noise, device)
        emb = encode_for_eval(encoder, x)["embedding"]
        token_acc = (decoder(emb).argmax(-1) == token_ids).float().mean().item()

    if isinstance(encoder, SharedSlotTorchEncoder):
        structure = structure_from_tokenizer(encoder, world)
    else:
        structure = {
            "cluster_accuracy_hungarian": None,
            "slot_accuracy": None,
            "slot_accuracy_perm": None,
            "n_clusters_used": None,
            "n_slots_used": None,
        }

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
            # Soft encode during train for learned encoders; shared-slot is deterministic
            logits = lm(inp, temperature=0.6, hard=False)
            loss = F.cross_entropy(logits.reshape(-1, n_tokens), tgt.reshape(-1))
            lm_opt.zero_grad(set_to_none=True)
            loss.backward()
            lm_opt.step()

    lm.eval()
    with torch.no_grad():
        inp = test_seq[:, :-1].to(device)
        tgt = test_seq[:, 1:].to(device)
        b, t = inp.shape
        feats = lm.token_features[inp].reshape(b * t, -1)
        emb = encode_for_eval(encoder, feats)["embedding"].reshape(b, t, -1)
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
        "lm_minus_rotate",
        "cluster_accuracy_hungarian",
        "slot_accuracy_perm",
    ]
    by: dict[tuple[str, str], list] = {}
    for r in runs:
        by.setdefault((r["scale"], r["method"]), []).append(r)

    out: dict[str, Any] = {"by_scale_method": {}, "pairwise_lm": [], "baselines": {}}
    for scale in scales:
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
                vals = [r[m] for r in rows if r.get(m) is not None and r[m] == r[m]]
                if vals:
                    entry["metrics"][m] = mean_ci_95([float(v) for v in vals])
            out["by_scale_method"][f"{scale}/{method}"] = entry

    for scale in scales:
        for treatment in TOKENIZER_METHODS:
            t_rows = sorted(by.get((scale, treatment), []), key=lambda r: r["seed"])
            for control in ("continuous", "flat_codebook"):
                c_map = {r["seed"]: r for r in by.get((scale, control), [])}
                paired = [r for r in t_rows if r["seed"] in c_map]
                if len(paired) < 2:
                    continue
                for metric in ("lm_next_token_acc", "token_recovery_acc", "lm_minus_repeat"):
                    a = [float(r[metric]) for r in paired]
                    b = [float(c_map[r["seed"]][metric]) for r in paired]
                    out["pairwise_lm"].append(
                        {
                            "scale": scale,
                            "treatment": treatment,
                            "control": control,
                            "metric": metric,
                            **paired_ttest(a, b),
                            "treatment_mean": sum(a) / len(a),
                            "control_mean": sum(b) / len(b),
                        }
                    )
    return out


def verdict(summary: dict[str, Any]) -> dict[str, Any]:
    claims = []
    for method in TOKENIZER_METHODS:
        beats_repeat = []
        beats_flat = []
        matches_cont = []
        struct_ok = []
        for key, entry in summary["by_scale_method"].items():
            if not key.endswith("/" + method):
                continue
            m = entry["metrics"].get("lm_minus_repeat")
            if m and m["ci95_low"] > 0:
                beats_repeat.append(key)
            m2 = entry["metrics"].get("slot_accuracy_perm")
            c2 = entry["metrics"].get("cluster_accuracy_hungarian")
            if m2 and c2 and m2["mean"] > 0.5 and c2["mean"] > 0.5:
                struct_ok.append(key)
        for p in summary["pairwise_lm"]:
            if p["treatment"] != method or p["metric"] != "lm_next_token_acc":
                continue
            if (
                p["control"] == "flat_codebook"
                and p.get("significant_0_05")
                and p["treatment_mean"] > p["control_mean"]
            ):
                beats_flat.append(f"{p['scale']}/{method}")
            if p["control"] == "continuous":
                # match if not significantly worse
                if not (
                    p.get("significant_0_05")
                    and p["treatment_mean"] < p["control_mean"]
                ):
                    matches_cont.append(f"{p['scale']}/{method}")
        claims.append({"claim": f"{method} LM beats repeat", "supported": bool(beats_repeat), "supported_by": beats_repeat})
        claims.append({"claim": f"{method} LM beats flat (sig)", "supported": bool(beats_flat), "supported_by": beats_flat})
        claims.append({"claim": f"{method} LM not significantly worse than continuous", "supported": bool(matches_cont), "supported_by": matches_cont})
        claims.append({"claim": f"{method} recovers structure (clus+slot_perm >0.5)", "supported": bool(struct_ok), "supported_by": struct_ok})

    # Require beating the rotate/Bayes ceiling on at least one scale, else MIXED max
    beats_rotate = []
    for key, entry in summary["by_scale_method"].items():
        if not any(key.endswith("/" + m) for m in TOKENIZER_METHODS):
            continue
        m = entry["metrics"].get("lm_minus_rotate")
        if m and m["ci95_low"] > 0:
            beats_rotate.append(key)
    claims.append(
        {
            "claim": "tokenizer LM beats rotate/Bayes ceiling (CI_low>0)",
            "supported": bool(beats_rotate),
            "supported_by": beats_rotate,
        }
    )
    n = sum(1 for c in claims if c["supported"])
    # Never auto-PASS without beating rotate ceiling (audit)
    if n >= 10 and beats_rotate:
        overall = "SHARED_SLOTS_PASS_HARD_LM"
    elif n >= 5:
        overall = "SHARED_SLOTS_MIXED_HARD_LM"
    else:
        overall = "SHARED_SLOTS_FAIL_HARD_LM"
    return {"overall": overall, "n_supported": n, "n_claims": len(claims), "claims": claims}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scales", nargs="+", default=["S", "M", "M_wide"])
    ap.add_argument("--methods", nargs="+", default=list(METHODS))
    ap.add_argument("--n-seeds", type=int, default=5)
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument(
        "--out",
        default=str(
            Path(__file__).resolve().parents[1]
            / "public"
            / "data"
            / "experiment_hard_shared.json"
        ),
    )
    args = ap.parse_args()
    if args.quick:
        args.scales = ["S", "M"]
        args.n_seeds = 2
        # shorten via temporary scale copies
        scales = []
        for s in SCALES:
            if s.name in args.scales:
                scales.append(
                    HardScale(
                        s.name,
                        s.n_clusters,
                        s.n_slots,
                        s.feature_dim,
                        s.hidden_dim,
                        s.embed_dim,
                        steps=max(200, s.steps // 4),
                        lm_epochs=max(2, s.lm_epochs // 2),
                        batch_size=s.batch_size,
                        seq_len=s.seq_len,
                        noise=s.noise,
                        lr=s.lr,
                        n_seq_train=1024,
                        n_seq_test=256,
                        n_radial=s.n_radial,
                        n_dir=s.n_dir,
                    )
                )
    else:
        scales = [s for s in SCALES if s.name in args.scales]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = list(range(args.seed_start, args.seed_start + args.n_seeds))
    print(f"HARD-SHARED RUN device={device} scales={[s.name for s in scales]} methods={args.methods} seeds={seeds}")
    t0 = time.time()
    runs = []
    for cfg in scales:
        for method in args.methods:
            for seed in seeds:
                print(f"→ {cfg.name}/{method}/seed={seed}")
                r = train_one(method, cfg, seed, device)
                runs.append(r)
                print(
                    f"  token={r['token_recovery_acc']:.3f} lm={r['lm_next_token_acc']:.3f} "
                    f"Δrep={r['lm_minus_repeat']:.3f} clusH={r.get('cluster_accuracy_hungarian')} "
                    f"slotP={r.get('slot_accuracy_perm')}"
                )

    summary = summarize(runs)
    artifact = {
        "title": "Hard LM suite on shared-slot tokenizers (radial / residual_vq / hybrid)",
        "previous_test": "Same hard sequences as experiment_hard.py (80% slot+1)",
        "config": {
            "scales": [asdict(s) for s in scales],
            "methods": args.methods,
            "seeds": seeds,
            "device": str(device),
        },
        "runs": runs,
        "summary": summary,
        "verdict": verdict(summary),
        "elapsed_seconds": time.time() - t0,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(artifact, indent=2))

    print("\n=== MEANS ===")
    for key, entry in summary["by_scale_method"].items():
        def g(m):
            return entry["metrics"].get(m, {})

        print(
            f"{key:28s} token={g('token_recovery_acc').get('mean', float('nan')):.3f} "
            f"lm={g('lm_next_token_acc').get('mean', float('nan')):.3f} "
            f"Δrep={g('lm_minus_repeat').get('mean', float('nan')):.3f} "
            f"clusH={g('cluster_accuracy_hungarian').get('mean', float('nan')):.3f} "
            f"slotP={g('slot_accuracy_perm').get('mean', float('nan')):.3f}"
        )
    print("\n=== VERDICT ===")
    print(json.dumps(artifact["verdict"], indent=2))
    print(f"\nWrote {out} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
