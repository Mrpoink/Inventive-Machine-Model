#!/usr/bin/env python3
"""
Loop 12 — Toy English-under-synthetic + graded confidence + in-context learning.

Path A (idea-first):
  - Lattice compose x = μ_c + σ_s + ε (only motion space)
  - English words live in drawers on addresses (lexicon we assign)
  - Encoder: word-id → address; Decoder: address/x → word-id
  - Round-trip gates before claiming English works

Graded confidence (vs hard refuse):
  - Soft conf ∈ (0,1); evaluate calibration bins, not only binary abstain
  - Soft policy: weight prediction by conf; hard policy: replace with "IDK" token when conf < thr
  - Ask: does soft retain partial credit on ambiguous band vs hard wipe?

In-context learning:
  - Duck-only pretrained middle
  - At eval, condition on K gorilla (x→y) support demos via attention (no SGD)
  - Compare to no-context and to train-time sparse demos

Adversarial: shuffle support labels should kill ICL unlock.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from experiment_controlled_emb_loop5_twomode import apply_f, cos_c, make_world, sample_states
from experiment_controlled_emb_loop6_forced_flip import force_mode
from experiment_controlled_emb_loop11_uncertainty_abstain import ConfidentMoE, train_conf


# --- Tiny English lexicon on a lattice (Path A) ---------------------------------

# Cabinets ≈ coarse ideas; slots ≈ variants; drawers = English surface forms.
CABINET_WORDS = {
    0: ["duck", "mallard", "drake"],
    1: ["gorilla", "ape", "silverback"],
    2: ["walk", "step", "stride"],
    3: ["breathe", "inhale", "exhale"],
    4: ["hand", "palm", "fist"],
    5: ["foot", "paw", "sole"],
    6: ["water", "pond", "lake"],
    7: ["tree", "canopy", "branch"],
}

N_CAB = 8
N_SLOT = 4  # 32 addresses


def build_lexicon(seed: int = 0):
    """One canonical English surface per address (+ optional drawer synonym)."""
    word_to_addr: dict[str, int] = {}
    addr_to_words: dict[int, list[str]] = {a: [] for a in range(N_CAB * N_SLOT)}
    addr_to_canonical: dict[int, str] = {}
    vocab = []
    for c, words in CABINET_WORDS.items():
        for s in range(N_SLOT):
            a = c * N_SLOT + s
            # unique surface per address (cabinet_slot) so decode is well-posed
            w = f"{words[0]}_{s}" if s < len(words) else f"cab{c}_s{s}"
            # prefer natural word when slot maps cleanly
            if s < len(words):
                w = f"{words[s]}"
                # disambiguate collisions across cabinets
                if w in word_to_addr:
                    w = f"{words[s]}_c{c}"
            else:
                w = f"cab{c}_s{s}"
            vocab.append(w)
            word_to_addr[w] = a
            addr_to_words[a].append(w)
            addr_to_canonical[a] = w
            # drawer synonym
            if s < len(words) - 1:
                alt = f"{words[(s + 1) % len(words)]}_syn{a}"
                vocab.append(alt)
                word_to_addr[alt] = a
                addr_to_words[a].append(alt)
    vocab = sorted(set(vocab))
    word_to_id = {w: i for i, w in enumerate(vocab)}
    id_to_word = {i: w for w, i in word_to_id.items()}
    can_ids = {a: word_to_id[addr_to_canonical[a]] for a in addr_to_canonical}
    return {
        "vocab": vocab,
        "word_to_id": word_to_id,
        "id_to_word": id_to_word,
        "word_to_addr": word_to_addr,
        "addr_to_words": addr_to_words,
        "addr_to_canonical": addr_to_canonical,
        "canonical_id": can_ids,
        "n_addr": N_CAB * N_SLOT,
        "rng_seed": seed,
    }


def make_lattice(d: int, seed: int):
    rng = np.random.default_rng(seed)
    mu = rng.normal(0, 1, size=(N_CAB, d)).astype(np.float32)
    mu /= np.linalg.norm(mu, axis=1, keepdims=True) + 1e-8
    sigma = rng.normal(0, 0.35, size=(N_SLOT, d)).astype(np.float32)
    catalog = np.zeros((N_CAB * N_SLOT, d), dtype=np.float32)
    for c in range(N_CAB):
        for s in range(N_SLOT):
            catalog[c * N_SLOT + s] = mu[c] + sigma[s]
    return mu, sigma, catalog


def compose(addr: np.ndarray, catalog: np.ndarray, noise: float, rng: np.random.Generator):
    x = catalog[addr].copy()
    if noise > 0:
        x = x + rng.normal(0, noise, size=x.shape).astype(np.float32)
    return x


def encode_nn(x: np.ndarray, catalog: np.ndarray) -> np.ndarray:
    # x: (N,d) → nearest address
    # ||x-c||^2 = ||x||^2 + ||c||^2 - 2 x·c
    x2 = (x ** 2).sum(-1, keepdims=True)
    c2 = (catalog ** 2).sum(-1)[None, :]
    dots = x @ catalog.T
    dist = x2 + c2 - 2 * dots
    return dist.argmin(-1)


class WordEncoder(nn.Module):
    def __init__(self, n_vocab: int, n_addr: int, d: int):
        super().__init__()
        self.emb = nn.Embedding(n_vocab, d)
        self.to_addr = nn.Linear(d, n_addr)

    def forward(self, wid):
        h = self.emb(wid)
        return self.to_addr(h), h


class WordDecoder(nn.Module):
    """Decode compose → address → canonical word (two-step, well-posed)."""

    def __init__(self, d: int, n_addr: int, n_vocab: int):
        super().__init__()
        self.to_addr = nn.Sequential(nn.Linear(d, 128), nn.GELU(), nn.Linear(128, n_addr))
        self.n_vocab = n_vocab

    def forward(self, x):
        return self.to_addr(x)  # address logits

    def word_logits_from_addr(self, addr_logits, canonical_id_table: torch.Tensor):
        """Map addr distribution to vocab one-hot via canonical ids (for CE on words optional)."""
        return addr_logits


class ICLMiddle(nn.Module):
    """Query x attends to support (x_i, y_i) pairs; predicts next."""

    def __init__(self, d: int, hidden: int = 96):
        super().__init__()
        self.q = nn.Linear(d, hidden)
        self.k = nn.Linear(d, hidden)
        self.v = nn.Linear(d * 2, hidden)  # concat(x,y)
        self.out = nn.Sequential(nn.Linear(hidden + d, hidden), nn.GELU(), nn.Linear(hidden, d))

    def forward(self, query, support_x, support_y):
        """
        query: (B, d)
        support_x/y: (B, K, d) or (K, d) broadcast
        """
        if support_x.dim() == 2:
            support_x = support_x.unsqueeze(0).expand(query.size(0), -1, -1)
            support_y = support_y.unsqueeze(0).expand(query.size(0), -1, -1)
        q = self.q(query).unsqueeze(1)  # (B,1,H)
        k = self.k(support_x)  # (B,K,H)
        v = self.v(torch.cat([support_x, support_y], dim=-1))
        attn = torch.softmax((q * k).sum(-1) / (k.size(-1) ** 0.5), dim=-1)  # (B,K)
        ctx = (attn.unsqueeze(-1) * v).sum(1)
        return self.out(torch.cat([ctx, query], dim=-1)), attn


def train_english(enc, dec, lex, catalog, epochs, device, seed):
    opt = torch.optim.AdamW(list(enc.parameters()) + list(dec.parameters()), lr=2e-3)
    rng = np.random.default_rng(seed + 3)
    words = lex["vocab"]
    wids = torch.tensor([lex["word_to_id"][w] for w in words], device=device)
    addrs = torch.tensor([lex["word_to_addr"][w] for w in words], device=device)
    addr_all = torch.arange(lex["n_addr"], device=device)
    enc.train(); dec.train()
    for _ in range(epochs):
        logits, _ = enc(wids)
        loss_addr = F.cross_entropy(logits, addrs)
        a_np = np.arange(lex["n_addr"])
        x_noise = compose(a_np, catalog, 0.05, rng)
        loss_dec = F.cross_entropy(dec(torch.tensor(x_noise, device=device)), addr_all)
        loss_dec2 = F.cross_entropy(dec(torch.tensor(catalog, device=device)), addr_all)
        loss = loss_addr + loss_dec + loss_dec2
        opt.zero_grad(); loss.backward(); opt.step()


@torch.no_grad()
def eval_english_roundtrip(enc, dec, lex, catalog, device):
    enc.eval(); dec.eval()
    words = lex["vocab"]
    wids = torch.tensor([lex["word_to_id"][w] for w in words], device=device)
    gold_addr = np.array([lex["word_to_addr"][w] for w in words])
    logits, _ = enc(wids)
    pred_addr = logits.argmax(-1).cpu().numpy()
    en_to_addr = float((pred_addr == gold_addr).mean())

    # compose → address; English = canonical word for that address
    cat_t = torch.tensor(catalog, device=device)
    pred_a = dec(cat_t).argmax(-1).cpu().numpy()
    addr_to_en = float((pred_a == np.arange(lex["n_addr"])).mean())

    ok2 = 0
    for i, w in enumerate(words):
        a = int(pred_addr[i])
        # decode catalog[a] → addr → must match gold
        da = int(dec(cat_t[a : a + 1]).argmax(-1).cpu().numpy()[0])
        ok2 += int(da == gold_addr[i])
    en_round = ok2 / len(words)
    # also NN encode catalog (geometry gate)
    nn_addr = encode_nn(catalog, catalog)
    geom = float((nn_addr == np.arange(lex["n_addr"])).mean())
    return {
        "en_to_addr": en_to_addr,
        "addr_to_en": addr_to_en,
        "en_roundtrip": en_round,
        "catalog_nn_id": geom,
    }


def mask_query_z(x: np.ndarray, k: int) -> np.ndarray:
    """Hide mode cue on query so ICL must read support labels."""
    out = x.copy()
    out[..., -k:] = 0.0
    return out


def train_icl_meta(model, x_all, w0, w1, k, mode0, epochs, seed, device, k_ctx: int):
    """
    Meta-train ICL to *use* support: each episode samples a mode (0 or forced-1),
    builds K demos + queries under that mode's true f.
    Query z is masked to 0 so the map cannot be read from the query alone.
    """
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    rng = np.random.default_rng(seed + 11)
    base = x_all[mode0]
    n = len(base)
    model.train()
    for _ in range(epochs):
        for _step in range(max(1, n // 64)):
            use_gorilla = rng.random() < 0.5
            idx = rng.choice(n, size=min(64 + k_ctx, n), replace=False)
            pool = base[idx].copy()
            if use_gorilla:
                pool = force_mode(pool, k, 1)
            else:
                pool = force_mode(pool, k, 0)
            y_pool = apply_f(pool, w0, w1, k)
            sidx = rng.choice(len(pool), size=k_ctx, replace=False)
            qidx = rng.choice(len(pool), size=min(64, len(pool)), replace=False)
            sx_np = pool[sidx]
            sy_np = y_pool[sidx].copy()
            # 25%: corrupt support labels → fall back to duck (mode0) target on queries
            if rng.random() < 0.25:
                sy_np = rng.normal(0, 1, size=sy_np.shape).astype(np.float32)
                y_tgt = apply_f(force_mode(pool[qidx].copy(), k, 0), w0, w1, k)
            else:
                y_tgt = y_pool[qidx]
            sx = torch.tensor(sx_np, device=device)
            sy = torch.tensor(sy_np, device=device)
            q = torch.tensor(mask_query_z(pool[qidx], k), device=device)
            y = torch.tensor(y_tgt, device=device)
            pred, _ = model(q, sx, sy)
            pc = F.normalize(pred, dim=-1)
            gc = F.normalize(y, dim=-1)
            loss = (1 - (pc * gc).sum(-1)).mean()
            opt.zero_grad(); loss.backward(); opt.step()


@torch.no_grad()
def eval_icl(model, x_q, y_q, x_sup, y_sup, k_dim, device):
    model.eval()
    # batch queries with shared support
    pred, attn = model(
        torch.tensor(x_q, device=device),
        torch.tensor(x_sup, device=device),
        torch.tensor(y_sup, device=device),
    )
    pred = pred.cpu().numpy()
    return {
        "cos_c": cos_c(pred, y_q, k_dim) if k_dim else float(
            (F.normalize(torch.tensor(pred), dim=-1) * F.normalize(torch.tensor(y_q), dim=-1)).sum(-1).mean()
        ),
        "attn_entropy": float((-(attn.clamp_min(1e-8).log() * attn).sum(-1).mean()).cpu()),
    }


def graded_confidence_study(conf, pred, y, k, mode_mask, thr_hard):
    """Soft vs hard abstain metrics on a slice."""
    conf = conf[mode_mask]
    pred = pred[mode_mask]
    y = y[mode_mask]
    if len(conf) == 0:
        return {}
    # hard: only score where conf >= thr; else cos=0 contribution / IDK
    hard_keep = conf >= thr_hard
    if hard_keep.any():
        hard_cos = cos_c(pred[hard_keep], y[hard_keep], k)
    else:
        hard_cos = float("nan")
    # coverage: fraction answered
    hard_cov = float(hard_keep.mean())
    # soft: weight cos by conf (partial credit)
    p = pred[..., :-k]
    g = y[..., :-k]
    p = p / (np.linalg.norm(p, axis=-1, keepdims=True) + 1e-8)
    g = g / (np.linalg.norm(g, axis=-1, keepdims=True) + 1e-8)
    per = (p * g).sum(-1)
    soft_cos = float((per * conf).sum() / (conf.sum() + 1e-8))
    # calibration: |conf - correctness| where correctness = per>0.7
    correct = (per > 0.7).astype(np.float32)
    ece_proxy = float(np.abs(conf - correct).mean())
    return {
        "hard_cos_on_answered": hard_cos,
        "hard_coverage": hard_cov,
        "soft_weighted_cos": soft_cos,
        "mean_conf": float(conf.mean()),
        "ece_proxy": ece_proxy,
        "n": int(len(conf)),
    }


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--n", type=int, default=12000)
    ap.add_argument("--d", type=int, default=32)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--icl-k", type=int, default=8)
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_controlled_emb_loop12_english_icl_conf.json"),
    )
    args = ap.parse_args()
    device = torch.device("cpu")
    t0 = time.time()
    runs = []

    for seed in range(args.n_seeds):
        print(f"seed {seed}", flush=True)
        lex = build_lexicon(seed)
        mu, sigma, catalog = make_lattice(args.d, seed + 1)
        enc = WordEncoder(len(lex["vocab"]), lex["n_addr"], args.d).to(device)
        dec = WordDecoder(args.d, lex["n_addr"], len(lex["vocab"])).to(device)
        train_english(enc, dec, lex, catalog, args.epochs, device, seed)
        en = eval_english_roundtrip(enc, dec, lex, catalog, device)
        print(f"  english RT: {en}", flush=True)

        # --- two-mode world (same as prior loops) for conf + ICL ---
        w0, w1 = make_world(args.d, args.k, seed)
        x_all = sample_states(args.n, args.d, args.k, seed + 2)
        y_all = apply_f(x_all, w0, w1, args.k)
        zmean = x_all[:, -args.k :].mean(-1)
        mode0 = zmean < -0.4
        mode1 = zmean > 0.4
        rng = np.random.default_rng(seed + 30)

        # ConfidentMoE duck-only with OOD labels
        x0 = x_all[mode0]
        y0 = apply_f(x0, w0, w1, args.k)
        n_ood = min(len(x0) // 4, int(mode1.sum()))
        ood = rng.choice(np.where(mode1)[0], n_ood, replace=False)
        xa = np.concatenate([x0, x_all[ood]])
        ya = np.concatenate([y0, apply_f(x_all[ood], w0, w1, args.k)])
        known = np.concatenate([np.ones(len(x0), np.float32), np.zeros(n_ood, np.float32)])
        torch.manual_seed(seed + 17)
        conf_m = ConfidentMoE(args.d, args.k).to(device)
        train_conf(conf_m, xa, ya, args.epochs, seed, device, args.k, conf_known=known)
        conf_m.eval()
        with torch.no_grad():
            pred, _, conf = conf_m(torch.tensor(x_all, device=device))
            pred = pred.cpu().numpy()
            conf = conf.cpu().numpy()
        thr = float(conf[mode0].mean() * 0.85)
        graded = {
            "mode0": graded_confidence_study(conf, pred, y_all, args.k, mode0, thr),
            "mode1": graded_confidence_study(conf, pred, y_all, args.k, mode1, thr),
            "ambig": graded_confidence_study(conf, pred, y_all, args.k, ~(mode0 | mode1), thr),
        }
        print(
            f"  graded m1: soft={graded['mode1'].get('soft_weighted_cos', float('nan')):.3f} "
            f"hard_cov={graded['mode1'].get('hard_coverage', float('nan')):.3f} "
            f"ece={graded['mode1'].get('ece_proxy', float('nan')):.3f}",
            flush=True,
        )

        # --- ICL: meta-train to use support (duck vs forced-gorilla episodes); eval natural mode1 ---
        icl = ICLMiddle(args.d).to(device)
        train_icl_meta(icl, x_all, w0, w1, args.k, mode0, args.epochs, seed, device, args.icl_k)

        m1_idx = np.where(mode1)[0]
        # hold out supports from query
        pick = rng.choice(m1_idx, size=min(args.icl_k, len(m1_idx)), replace=False)
        query_mask = mode1.copy()
        query_mask[pick] = False
        # natural mode1 targets; query z masked so support must carry the mode
        x_q_raw, y_q = x_all[query_mask], y_all[query_mask]
        x_q = mask_query_z(x_q_raw, args.k)
        x_sup = x_all[pick]
        y_sup = apply_f(x_sup, w0, w1, args.k)
        y_sup_wrong = apply_f(force_mode(x_sup.copy(), args.k, 0), w0, w1, args.k)
        y_sup_noise = rng.normal(0, 1, size=y_sup.shape).astype(np.float32)

        x_sup0 = x0[rng.choice(len(x0), size=args.icl_k, replace=False)]
        y_sup0 = apply_f(x_sup0, w0, w1, args.k)

        icl_res = {
            "wrong_mode_ctx": eval_icl(icl, x_q, y_q, x_sup0, y_sup0, args.k, device),
            "gorilla_ctx": eval_icl(icl, x_q, y_q, x_sup, y_sup, args.k, device),
            "wrong_recompute_ctx": eval_icl(icl, x_q, y_q, x_sup, y_sup_wrong, args.k, device),
            "noise_ctx": eval_icl(icl, x_q, y_q, x_sup, y_sup_noise, args.k, device),
        }
        icl_res["no_icl_moe_cos"] = cos_c(pred[query_mask], y_q, args.k)
        print(
            f"  icl: wrong_mode={icl_res['wrong_mode_ctx']['cos_c']:.3f} "
            f"gorilla={icl_res['gorilla_ctx']['cos_c']:.3f} "
            f"wrong_y={icl_res['wrong_recompute_ctx']['cos_c']:.3f} "
            f"noise={icl_res['noise_ctx']['cos_c']:.3f}",
            flush=True,
        )

        runs.append({
            "seed": seed,
            "english": en,
            "graded": graded,
            "icl": icl_res,
            "n_vocab": len(lex["vocab"]),
            "n_addr": lex["n_addr"],
        })

    def avg(getter):
        xs = []
        for r in runs:
            v = getter(r)
            if isinstance(v, (int, float)) and v == v:
                xs.append(float(v))
        return float(np.mean(xs)) if xs else float("nan")

    en_rt = avg(lambda r: r["english"]["en_roundtrip"])
    en_a = avg(lambda r: r["english"]["en_to_addr"])
    en_d = avg(lambda r: r["english"]["addr_to_en"])
    english_pass = en_rt >= 0.85 and en_a >= 0.85 and en_d >= 0.85

    m1_soft = avg(lambda r: r["graded"]["mode1"]["soft_weighted_cos"])
    m1_hard_cov = avg(lambda r: r["graded"]["mode1"]["hard_coverage"])
    m1_ece = avg(lambda r: r["graded"]["mode1"]["ece_proxy"])
    m0_hard_cov = avg(lambda r: r["graded"]["mode0"]["hard_coverage"])
    # "knows confidence" = low coverage on m1, high on m0, soft not pretending high quality on m1
    knows_conf = m1_hard_cov <= 0.3 and m0_hard_cov >= 0.7 and m1_soft <= 0.25

    icl_g = avg(lambda r: r["icl"]["gorilla_ctx"]["cos_c"])
    icl_w = avg(lambda r: r["icl"]["wrong_mode_ctx"]["cos_c"])
    icl_wrong_y = avg(lambda r: r["icl"]["wrong_recompute_ctx"]["cos_c"])
    icl_noise = avg(lambda r: r["icl"]["noise_ctx"]["cos_c"])
    # must beat wrong-mode ctx AND use support labels (wrong_y / noise kill)
    icl_pass = (
        icl_g >= 0.5
        and icl_g >= icl_w + 0.15
        and icl_wrong_y <= icl_g - 0.2
        and icl_noise <= icl_g - 0.2
    )

    parts = []
    if english_pass:
        parts.append("ENGLISH_RT_PASS")
    else:
        parts.append("ENGLISH_RT_FAIL")
    if knows_conf:
        parts.append("GRADED_CONF_OK")
    else:
        parts.append("GRADED_CONF_WEAK")
    if icl_pass:
        parts.append("ICL_PASS")
    else:
        parts.append("ICL_FAIL")
    overall = "+".join(parts)

    verd = {
        "loop": 12,
        "overall": overall,
        "english": {
            "en_to_addr": en_a,
            "addr_to_en": en_d,
            "en_roundtrip": en_rt,
            "passes": english_pass,
            "note": "Toy lexicon on lattice — not Wiki. Path A only.",
        },
        "graded_confidence": {
            "mode1_soft": m1_soft,
            "mode1_hard_coverage": m1_hard_cov,
            "mode0_hard_coverage": m0_hard_cov,
            "mode1_ece_proxy": m1_ece,
            "knows_conf_not_just_hard_refuse": knows_conf,
            "reading": (
                "Hard refuse = coverage≈0 on gorillas. Soft = conf-weighted score. "
                "Knows conf if it withholds on m1 but keeps answering m0; soft stays low on m1."
            ),
        },
        "icl": {
            "wrong_mode_ctx": icl_w,
            "gorilla_ctx": icl_g,
            "wrong_recompute_ctx": icl_wrong_y,
            "noise_ctx": icl_noise,
            "passes": icl_pass,
            "reading": (
                "Attention over K gorilla demos at eval (no SGD). "
                "Wrong-recompute/noise support must kill lift — else model ignores demo labels."
            ),
        },
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {"title": "Loop12 English + graded conf + ICL", "verdict": verd, "runs": runs,
             "config": vars(args), "elapsed": time.time() - t0},
            indent=2,
            default=str,
        )
    )
    print("\n=== LOOP12 ===")
    print(json.dumps(verd, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
