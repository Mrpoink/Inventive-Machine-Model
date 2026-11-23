#!/usr/bin/env python3
"""
Loop 2 — Invent embeddings with NO gold token, then emb↔idea↔emb.

Applies Loop1: new cabinet spawn gives seamless recon when a vector exists.
Here we *create* new vectors from the lattice itself:
  I1 unused (c,s) compose as invented emb
  I2 new μ on sphere / residual direction + slot → compose
Then verify encode→compose recovers them among an extended table
(real vocab composes + invented).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from experiment_dynamics_ablation import l2_nn_ids
from experiment_emb_idea_emb_loop1 import cos_row, encode_joint
from experiment_phase1_real_emb import load_glove
from experiment_phase2_text import build_vocab_glove, read_wikitext
from ideas.codebook import IdeaPositionCodebook


def main() -> None:
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--glove", default=str(root / "data" / "glove" / "glove.6B.50d.txt"))
    ap.add_argument("--wikitext-dir", default=str(root / "data" / "wikitext-2-raw"))
    ap.add_argument("--max-vocab", type=int, default=1000)
    ap.add_argument("--glove-max", type=int, default=40000)
    ap.add_argument("--min-freq", type=int, default=5)
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument("--fixed-cs", default="256,16")
    ap.add_argument("--n-invent", type=int, default=50)
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_emb_idea_emb_loop2.json"),
    )
    args = ap.parse_args()
    print("LOOP2 invent-from-lattice + emb↔idea↔emb", flush=True)
    t0 = time.time()
    ni, ns = map(int, args.fixed_cs.split(","))

    g_words, g_emb = load_glove(Path(args.glove), args.glove_max)
    train_toks = read_wikitext(Path(args.wikitext_dir) / "wiki.train.raw")
    words, emb, _ = build_vocab_glove(
        train_toks, g_words, g_emb, args.max_vocab, args.min_freq
    )

    # load loop1 verdict if present
    p1 = root / "public" / "data" / "experiment_emb_idea_emb_loop1.json"
    loop1 = json.loads(p1.read_text())["verdict"] if p1.exists() else {}

    runs = []
    for seed in range(args.n_seeds):
        rng = np.random.default_rng(seed)
        cb = IdeaPositionCodebook(ni, ns).fit(emb, seed=seed, peel="auto")
        assert cb.mu is not None and cb.sigma is not None
        mu, sigma = cb.mu, cb.sigma
        enc = cb.encode(emb)
        used = set(zip(enc.cluster.tolist(), enc.slot.tolist()))
        # unused addresses
        unused = [(c, s) for c in range(len(mu)) for s in range(len(sigma)) if (c, s) not in used]
        rng.shuffle(unused)
        take = unused[: args.n_invent]
        if len(take) < args.n_invent:
            # invent extra cabinets
            extra = args.n_invent - len(take)
            for j in range(extra):
                direction = rng.normal(size=mu.shape[1]).astype(np.float32)
                direction /= np.linalg.norm(direction) + 1e-8
                scale = float(np.linalg.norm(mu, axis=1).mean())
                mu_new = direction * scale
                s = int(rng.integers(0, len(sigma)))
                c = len(mu)  # will append
                # temporarily store as compose with new mu
                take.append(("new", c + j, s, mu_new))

        invented = []
        meta = []
        mu_ext = mu.copy()
        for item in take:
            if isinstance(item[0], str) and item[0] == "new":
                _, c, s, mu_new = item
                mu_ext = np.concatenate([mu_ext, mu_new[None, :]], axis=0)
                vec = mu_new + sigma[s]
                meta.append({"kind": "new_mu", "c": int(len(mu_ext) - 1), "s": int(s)})
            else:
                c, s = item
                vec = mu[c] + sigma[s]
                meta.append({"kind": "unused_cs", "c": int(c), "s": int(s)})
            invented.append(vec.astype(np.float32))
        invented = np.stack(invented, axis=0)

        # Extended emb table: original emb + invented as new "tokens"
        table = np.concatenate([emb.astype(np.float32), invented], axis=0)
        # True identities for invented block
        inv_ids = np.arange(len(emb), len(table))

        # Encode invented on extended μ lattice
        c_i, s_i, comp_i = encode_joint(invented, mu_ext, sigma)
        recon_cos = float(cos_row(invented, comp_i).mean())

        # Roundtrip: invent emb → encode → compose → NN in extended table should hit invent id
        pred = l2_nn_ids(comp_i, table)
        hit = float((pred == inv_ids).mean())
        # Also: compose should NN among invented only
        pred_inv = l2_nn_ids(comp_i, invented)
        hit_inv = float((pred_inv == np.arange(len(invented))).mean())

        # Real vocab still OK on original μ
        c_r, s_r, comp_r = encode_joint(emb, mu, sigma)
        real_cos = float(cos_row(emb, comp_r).mean())
        pred_r = l2_nn_ids(comp_r, emb)
        real_tok_hit = float((pred_r == np.arange(len(emb))).mean())

        row = {
            "seed": seed,
            "n_invent": float(len(invented)),
            "n_unused_used": float(sum(1 for m in meta if m["kind"] == "unused_cs")),
            "n_new_mu": float(sum(1 for m in meta if m["kind"] == "new_mu")),
            "invent_recon_cos": recon_cos,
            "invent_nn_hit_ext_table": hit,
            "invent_nn_hit_among_invented": hit_inv,
            "real_recon_cos": real_cos,
            "real_token_nn_hit": real_tok_hit,
        }
        print(
            f"seed {seed}: invent_recon={recon_cos:.3f} "
            f"hit_ext={hit:.3f} hit_inv={hit_inv:.3f} real_cos={real_cos:.3f}",
            flush=True,
        )
        runs.append(row)

    def m(k: str) -> float:
        return float(np.mean([r[k] for r in runs]))

    ok = m("invent_recon_cos") >= 0.99 and m("invent_nn_hit_among_invented") >= 0.95
    overall = "LOOP2_INVENT_TRANSLATE_OK" if ok else "LOOP2_INVENT_PARTIAL"
    verd = {
        "loop": 2,
        "overall": overall,
        "from_loop1": loop1,
        "invent_recon_cos": m("invent_recon_cos"),
        "invent_nn_hit_among_invented": m("invent_nn_hit_among_invented"),
        "invent_nn_hit_ext_table": m("invent_nn_hit_ext_table"),
        "real_recon_cos": m("real_recon_cos"),
        "next": (
            "Loop3: make compose the canonical embedding for ALL tokens "
            "(quantize table); invent batch; seamless encoder/decoder share one space"
        ),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "title": "Loop2 invent embeddings from lattice",
                "verdict": verd,
                "runs": runs,
                "config": vars(args),
                "elapsed": time.time() - t0,
            },
            indent=2,
            default=str,
        )
    )
    print("\n=== LOOP2 VERDICT ===")
    print(json.dumps(verd, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
