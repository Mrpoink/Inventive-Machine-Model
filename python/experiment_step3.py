#!/usr/bin/env python3
"""
Step 3 — Idea-language sequences for the horizontal LM.

Machine language:
  (c, p) serialized as e = μ_c + σ_p
  Encoder: joint codebook on noisy features → e_t
  LM input: e_t (Idea language), vs raw tok features, vs oracle e from clean (c,p)

Token IDs are **codebook-native** (NN into fitted lattice), so cluster/slot
permutation from unsupervised fit does not fake-fail recovery.

```bash
cd python && python3 experiment_step3.py --scales S M --n-seeds 5
```
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from experiment_ideas import SCALES, make_sequences, make_world
from ideas.codebook import IdeaPositionCodebook
from ideas.discovery import hungarian_accuracy
from statsutil import mean_ci_95

WORLDS = ["additive", "slot_dominates", "additive_hi_sep"]


def _cosine_np(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    an = np.linalg.norm(a, axis=1) + 1e-8
    bn = np.linalg.norm(b, axis=1) + 1e-8
    return (a * b).sum(axis=1) / (an * bn)


class TinySeqLM(nn.Module):
    def __init__(self, dim: int, n_tokens: int, hidden: int = 128, n_layers: int = 2):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=4,
            dim_feedforward=hidden * 2,
            batch_first=True,
            dropout=0.1,
        )
        self.in_proj = nn.Linear(dim, hidden)
        self.pos = nn.Embedding(256, hidden)
        self.blocks = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.out = nn.Linear(hidden, n_tokens)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        h = self.in_proj(x) + self.pos(
            torch.arange(t, device=x.device).unsqueeze(0).expand(b, -1)
        )
        mask = nn.Transformer.generate_square_subsequent_mask(t, device=x.device)
        h = self.blocks(h, mask=mask, is_causal=True)
        return self.out(h)


def train_lm(
    train_x: np.ndarray,
    train_y: np.ndarray,
    n_tokens: int,
    epochs: int,
    seed: int,
    device: torch.device,
) -> TinySeqLM:
    torch.manual_seed(seed)
    model = TinySeqLM(train_x.shape[-1], n_tokens).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    ds = TensorDataset(
        torch.tensor(train_x, dtype=torch.float32),
        torch.tensor(train_y, dtype=torch.long),
    )
    loader = DataLoader(ds, batch_size=64, shuffle=True)
    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb[:, :-1])
            loss = F.cross_entropy(logits.reshape(-1, n_tokens), yb[:, 1:].reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    return model


@torch.no_grad()
def eval_lm(
    model: TinySeqLM, test_x: np.ndarray, test_y: np.ndarray, device: torch.device
) -> float:
    model.eval()
    xb = torch.tensor(test_x, dtype=torch.float32, device=device)
    yb = torch.tensor(test_y, dtype=torch.long, device=device)
    pred = model(xb[:, :-1]).argmax(-1)
    return float((pred == yb[:, 1:]).float().mean().cpu())


def lattice_table(cb: IdeaPositionCodebook) -> np.ndarray:
    assert cb.mu is not None and cb.sigma is not None
    rows = []
    for c in range(cb.n_ideas):
        for s in range(cb.n_slots):
            rows.append(cb.mu[c] + cb.sigma[s])
    return np.stack(rows).astype(np.float32)


def nn_ids(emb: np.ndarray, table: np.ndarray) -> np.ndarray:
    shape = emb.shape
    flat = emb.reshape(-1, shape[-1])
    fn = flat / (np.linalg.norm(flat, axis=1, keepdims=True) + 1e-8)
    tn = table / (np.linalg.norm(table, axis=1, keepdims=True) + 1e-8)
    return (fn @ tn.T).argmax(axis=1).reshape(shape[:-1])


def run_one(scale_name: str, world: str, seed: int, device: torch.device) -> dict[str, Any]:
    scale = SCALES[scale_name]
    w = make_world(world, scale, seed)
    n_ideas, n_slots = w["n_ideas"], w["n_slots"]
    n_tokens = n_ideas * n_slots

    cb = IdeaPositionCodebook(n_ideas, n_slots).fit(
        w["prototypes"], seed=seed, peel="auto"
    )
    table = lattice_table(cb)

    # World token ids on sequences; map each world tid → codebook tid via clean proto
    world_ids, seq_feats = make_sequences(w, n_seq=512, seq_len=24, seed=seed + 9)
    proto = w["prototypes"]  # rows laid out as world tid = c*S+s
    clean_enc = cb.encode(proto)
    world_to_cb = clean_enc.cluster * n_slots + clean_enc.slot  # [n_tokens]
    gold_cb = world_to_cb[world_ids]  # codebook-native gold sequence

    # Encode noisy features → Idea language e
    flat = seq_feats.reshape(-1, seq_feats.shape[-1])
    enc = cb.encode(flat)
    e_seq = enc.embedding.reshape(seq_feats.shape)
    pred_cb = nn_ids(e_seq, table)

    token_acc = float((pred_cb == gold_cb).mean())
    idea_h = hungarian_accuracy(
        enc.cluster, gold_cb.reshape(-1) // n_slots, n_ideas
    )
    roundtrip_cos = float(_cosine_np(flat, enc.embedding).mean())

    # Oracle e: compose from gold codebook (c,p)
    gc = gold_cb // n_slots
    gs = gold_cb % n_slots
    oracle_e = cb.compose(gc.reshape(-1), gs.reshape(-1)).reshape(e_seq.shape)

    channels = {
        "idea_e": e_seq,
        "oracle_e": oracle_e,
        "raw": seq_feats,
    }

    n = world_ids.shape[0]
    n_train = int(0.8 * n)
    epochs = 12 if scale_name == "S" else 10
    lm_acc: dict[str, float] = {}
    for name, xchan in channels.items():
        model = train_lm(
            xchan[:n_train],
            gold_cb[:n_train],
            n_tokens,
            epochs=epochs,
            seed=seed,
            device=device,
        )
        lm_acc[name] = eval_lm(model, xchan[n_train:], gold_cb[n_train:], device)

    # World-space rotate mapped into codebook ids (audit fix).
    prev_w = world_ids[n_train:][:, :-1]
    gold = gold_cb[n_train:][:, 1:]
    rotate_w = (prev_w // n_slots) * n_slots + ((prev_w % n_slots + 1) % n_slots)
    rotate_acc = float((world_to_cb[rotate_w] == gold).mean())

    return {
        "scale": scale_name,
        "world": world,
        "seed": seed,
        "n_slots": n_slots,
        "encode_token_acc": token_acc,
        "encode_idea_hungarian": idea_h,
        "roundtrip_cosine": roundtrip_cos,
        "lm_idea_e": lm_acc["idea_e"],
        "lm_oracle_e": lm_acc["oracle_e"],
        "lm_raw": lm_acc["raw"],
        "lm_idea_minus_raw": lm_acc["idea_e"] - lm_acc["raw"],
        "lm_idea_minus_rotate": lm_acc["idea_e"] - rotate_acc,
        "lm_oracle_minus_raw": lm_acc["oracle_e"] - lm_acc["raw"],
        "rotate_acc": rotate_acc,
        "clean_proto_token_acc": float(
            (
                (clean_enc.cluster * n_slots + clean_enc.slot)
                == np.arange(n_tokens)  # not meaningful; report self-NN
            ).mean()
        ),
        "clean_self_nn_acc": float(
            (nn_ids(clean_enc.embedding, table) == (clean_enc.cluster * n_slots + clean_enc.slot)).mean()
        ),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scales", nargs="+", default=["S", "M"])
    ap.add_argument("--worlds", nargs="+", default=WORLDS)
    ap.add_argument("--n-seeds", type=int, default=5)
    ap.add_argument(
        "--out",
        default=str(
            Path(__file__).resolve().parents[1]
            / "public"
            / "data"
            / "experiment_step3.json"
        ),
    )
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = list(range(args.n_seeds))
    print(
        f"STEP3 e=μ+σ language device={device} scales={args.scales} "
        f"worlds={args.worlds} seeds={seeds}"
    )
    t0 = time.time()
    runs: list[dict[str, Any]] = []
    for sn in args.scales:
        for world in args.worlds:
            for seed in seeds:
                r = run_one(sn, world, seed, device)
                print(
                    f"→ {sn}/{world}/s{seed}  "
                    f"tok={r['encode_token_acc']:.3f} "
                    f"rt={r['roundtrip_cosine']:.3f} "
                    f"lm_e={r['lm_idea_e']:.3f} "
                    f"lm_raw={r['lm_raw']:.3f} "
                    f"lm_orc={r['lm_oracle_e']:.3f} "
                    f"Δraw={r['lm_idea_minus_raw']:+.3f} "
                    f"rot={r['rotate_acc']:.3f}",
                    flush=True,
                )
                runs.append(r)

    by: dict[str, list] = {}
    for r in runs:
        by.setdefault(f"{r['scale']}/{r['world']}", []).append(r)
    metrics = [
        "encode_token_acc",
        "encode_idea_hungarian",
        "roundtrip_cosine",
        "lm_idea_e",
        "lm_oracle_e",
        "lm_raw",
        "lm_idea_minus_raw",
        "lm_oracle_minus_raw",
        "lm_idea_minus_rotate",
        "rotate_acc",
        "clean_self_nn_acc",
    ]
    summary = {
        key: {m: mean_ci_95([float(x[m]) for x in rs]) for m in metrics}
        for key, rs in sorted(by.items())
    }

    claims = []
    for world in ("additive", "slot_dominates"):
        good = [
            f"{sn}/{world}"
            for sn in args.scales
            if f"{sn}/{world}" in summary
            and summary[f"{sn}/{world}"]["encode_token_acc"]["ci95_low"] > 0.85
        ]
        claims.append(
            {
                "claim": f"encode token acc CI_low>0.85 on {world}",
                "supported": bool(good),
                "supported_by": good,
            }
        )
    beat_raw = [
        k
        for k, e in summary.items()
        if e["lm_idea_minus_raw"]["mean"] > 0.03
        or e["lm_oracle_minus_raw"]["mean"] > 0.03
    ]
    claims.append(
        {
            "claim": "Idea-language LM (idea_e or oracle_e) beats raw by >0.03 mean",
            "supported": bool(beat_raw),
            "supported_by": beat_raw,
        }
    )
    close = [
        k
        for k, e in summary.items()
        if abs(e["lm_oracle_e"]["mean"] - e["lm_idea_e"]["mean"]) < 0.1
    ]
    claims.append(
        {
            "claim": "LM idea_e within 0.1 of oracle_e on most keys",
            "supported": len(close) >= max(1, len(summary) // 2),
            "supported_by": close,
        }
    )
    rt_ok = [
        k
        for k, e in summary.items()
        if e["roundtrip_cosine"]["ci95_low"] > 0.85
    ]
    claims.append(
        {
            "claim": "roundtrip cosine CI_low>0.85 somewhere",
            "supported": bool(rt_ok),
            "supported_by": rt_ok,
        }
    )

    n = sum(1 for c in claims if c["supported"])
    verd = {
        "overall": "STEP3_PASS" if n >= 3 else "STEP3_MIXED",
        "n_supported": n,
        "n_claims": len(claims),
        "claims": claims,
        "language": "e = mu_c + sigma_p",
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "title": "Step 3 — Idea-language e=μ+σ for LM input",
                "design": (
                    "(c,p)→e=μ+σ deterministic serialize; joint encode; "
                    "LM on e vs raw vs oracle e; codebook-native token ids"
                ),
                "config": {
                    "scales": args.scales,
                    "worlds": args.worlds,
                    "seeds": seeds,
                    "device": str(device),
                },
                "runs": runs,
                "summary": summary,
                "verdict": verd,
                "elapsed_seconds": time.time() - t0,
            },
            indent=2,
        )
    )
    print("\n=== VERDICT ===")
    print(json.dumps(verd, indent=2))
    print("\n=== means ===")
    for key, e in summary.items():
        print(
            f"{key:28s} tok={e['encode_token_acc']['mean']:.3f} "
            f"rt={e['roundtrip_cosine']['mean']:.3f} "
            f"lm_e={e['lm_idea_e']['mean']:.3f} "
            f"lm_raw={e['lm_raw']['mean']:.3f} "
            f"lm_orc={e['lm_oracle_e']['mean']:.3f} "
            f"Δraw={e['lm_idea_minus_raw']['mean']:+.3f}"
        )
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
