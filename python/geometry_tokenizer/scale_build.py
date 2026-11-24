"""Build open-English GeometryTokenizer lexicons at scale (v1: freq/hash → (c,s))."""

from __future__ import annotations

import hashlib
import resource
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from geometry_tokenizer.tokenizer import GeometryTokenizer


def rss_mb() -> float:
    # Linux: ru_maxrss is KB
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def load_words(path: str | Path, max_words: int | None = None) -> list[str]:
    words: list[str] = []
    seen: set[str] = set()
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            w = line.strip().lower()
            if not w or not w.isalpha():
                continue
            if w in seen:
                continue
            seen.add(w)
            words.append(w)
            if max_words and len(words) >= max_words:
                break
    return words


def pad_to_vocab(words: list[str], target: int, seed: int = 0) -> list[str]:
    """Pad with synthetic forms if word list is short of target."""
    if len(words) >= target:
        return words[:target]
    rng = np.random.default_rng(seed)
    out = list(words)
    seen = set(out)
    i = 0
    while len(out) < target:
        # morph-ish synthetic tokens
        base = words[i % len(words)] if words else "w"
        suf = rng.choice(["", "s", "ed", "ing", "ly", "ness", "er"])
        cand = f"{base}{suf}{i}"
        if cand not in seen:
            seen.add(cand)
            out.append(cand)
        i += 1
    return out


def assign_cs(word: str, n_cabinets: int, n_slots: int) -> tuple[int, int]:
    """Deterministic v1 assignment: hash → (c,s)."""
    h = hashlib.blake2b(word.encode("utf-8"), digest_size=8).digest()
    x = int.from_bytes(h, "little")
    c = x % n_cabinets
    s = (x // n_cabinets) % n_slots
    return c, s


@dataclass
class ScaleConfig:
    name: str
    n_vocab: int
    n_cabinets: int
    n_slots: int
    d: int
    noise: float = 0.05
    materialize_catalog: bool = True
    seed: int = 0


def build_scaled_tokenizer(
    words: list[str],
    cfg: ScaleConfig,
) -> tuple[GeometryTokenizer, dict]:
    """
    Build tokenizer with external vocab. Avoids DEFAULT tiny cabinets.
    For large CS, can skip materializing full catalog (factorized-only).
    """
    t0 = time.perf_counter()
    rss0 = rss_mb()
    words = words[: cfg.n_vocab]
    # empty lexicon spec — we'll register manually
    tok = object.__new__(GeometryTokenizer)
    tok.d = cfg.d
    tok.n_slots = cfg.n_slots
    tok.n_cabinets = cfg.n_cabinets
    tok.noise = cfg.noise
    tok.seed = cfg.seed
    tok.n_addr = cfg.n_cabinets * cfg.n_slots
    tok.lexicon_spec = None

    rng = np.random.default_rng(cfg.seed)
    tok.mu = rng.normal(0, 1, size=(cfg.n_cabinets, cfg.d)).astype(np.float32)
    tok.mu /= np.linalg.norm(tok.mu, axis=1, keepdims=True) + 1e-8
    tok.sigma = rng.normal(0, 0.35, size=(cfg.n_slots, cfg.d)).astype(np.float32)

    if cfg.materialize_catalog and tok.n_addr <= 2_000_000:
        # Cap: 2M * d * 4 bytes; caller should set materialize False when huge
        tok.catalog = np.zeros((tok.n_addr, cfg.d), dtype=np.float32)
        # vectorized compose
        for c in range(cfg.n_cabinets):
            sl = slice(c * cfg.n_slots, (c + 1) * cfg.n_slots)
            tok.catalog[sl] = tok.mu[c] + tok.sigma
    else:
        tok.catalog = None  # type: ignore

    tok.word_to_addr = {}
    tok.addr_to_words = {}
    tok.addr_to_canonical = {}

    drawer_counts = np.zeros(tok.n_addr, dtype=np.int32)
    for w in words:
        c, s = assign_cs(w, cfg.n_cabinets, cfg.n_slots)
        a = c * cfg.n_slots + s
        tok.word_to_addr[w] = a
        if a not in tok.addr_to_words:
            tok.addr_to_words[a] = []
        tok.addr_to_words[a].append(w)
        if a not in tok.addr_to_canonical:
            tok.addr_to_canonical[a] = w
        drawer_counts[a] += 1

    # Do NOT pre-register spare words for empty addrs (would blow RAM at large CS).
    # invent()/compose still work for any (c,s); decode uses placeholder only when asked.
    empty = int(tok.n_addr - (drawer_counts > 0).sum())

    build_s = time.perf_counter() - t0
    rss1 = rss_mb()
    occupied = int((drawer_counts > 0).sum())
    meta = {
        "build_s": build_s,
        "rss_delta_mb": rss1 - rss0,
        "rss_after_mb": rss1,
        "n_vocab": len(words),
        "n_addr": tok.n_addr,
        "occupied_addrs": occupied,
        "occupancy": occupied / max(1, tok.n_addr),
        "max_drawer": int(drawer_counts.max()) if len(drawer_counts) else 0,
        "mean_drawer": float(drawer_counts[drawer_counts > 0].mean()) if occupied else 0.0,
        "empty_addrs": empty,
        "catalog_materialized": tok.catalog is not None,
        "mu_sigma_mb": (tok.mu.nbytes + tok.sigma.nbytes) / 1e6,
        "catalog_mb": (tok.catalog.nbytes / 1e6) if tok.catalog is not None else 0.0,
    }
    return tok, meta


def bench_encode(tok: GeometryTokenizer, n: int = 5000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    # sample random addresses via invent/compose without full catalog if needed
    addrs = rng.integers(0, tok.n_addr, size=n)
    if tok.catalog is not None:
        x = tok.catalog[addrs].copy()
    else:
        c = addrs // tok.n_slots
        s = addrs % tok.n_slots
        x = tok.mu[c] + tok.sigma[s]
    x = x + rng.normal(0, tok.noise, size=x.shape).astype(np.float32)

    t0 = time.perf_counter()
    pred_f = tok.encode_vec(x, method="factorized")
    t_fac = time.perf_counter() - t0
    fac_hit = float((pred_f == addrs).mean())

    cat_hit = None
    t_cat = None
    agree = None
    if tok.catalog is not None and tok.n_addr <= 500_000:
        t0 = time.perf_counter()
        pred_c = tok.encode_vec(x, method="catalog")
        t_cat = time.perf_counter() - t0
        cat_hit = float((pred_c == addrs).mean())
        agree = float((pred_f == pred_c).mean())
    elif tok.catalog is not None:
        # sample subset catalog NN only
        sub = min(2000, n)
        t0 = time.perf_counter()
        pred_c = tok.encode_vec(x[:sub], method="catalog")
        t_cat = (time.perf_counter() - t0) * (n / sub)
        cat_hit = float((pred_c == addrs[:sub]).mean())
        agree = float((pred_f[:sub] == pred_c).mean())

    # word roundtrip sample
    vocab = list(tok.word_to_addr.keys())
    sample = vocab[: min(5000, len(vocab))]
    w_addrs = np.array([tok.word_to_addr[w] for w in sample])
    if tok.catalog is not None:
        xw = tok.catalog[w_addrs]
    else:
        c = w_addrs // tok.n_slots
        s = w_addrs % tok.n_slots
        xw = tok.mu[c] + tok.sigma[s]
    xw = xw + rng.normal(0, tok.noise, size=xw.shape).astype(np.float32)
    wr = float((tok.encode_vec(xw, method="factorized") == w_addrs).mean())

    return {
        "n": n,
        "factorized_hit": fac_hit,
        "factorized_s": t_fac,
        "factorized_tok_per_s": n / t_fac if t_fac > 0 else float("inf"),
        "catalog_hit": cat_hit,
        "catalog_s": t_cat,
        "factorized_catalog_agree": agree,
        "word_noise_roundtrip": wr,
        "us_per_tok_factorized": (t_fac / n) * 1e6,
    }


def adversarial_scale_gates(tok: GeometryTokenizer, meta: dict, bench: dict) -> dict:
    rng = np.random.default_rng(tok.seed + 9)
    # unknown rejected
    junk = tok.encode_text("xqztplorg zzqqxx")
    unknown_ok = all(a is None for a in junk)
    # shuffle word→addr mapping destroy roundtrip (copy tok maps)
    words = list(tok.word_to_addr.keys())[:2000]
    addrs = [tok.word_to_addr[w] for w in words]
    shuf = list(addrs)
    rng.shuffle(shuf)
    # build fake x from true compose, encode should NOT match shuffled labels as a "hit rate"
    # (sanity: true assignment hits; shuffled labels vs encode is ~chance)
    if tok.catalog is not None:
        x = tok.catalog[np.array(addrs)]
    else:
        aa = np.array(addrs)
        x = tok.mu[aa // tok.n_slots] + tok.sigma[aa % tok.n_slots]
    pred = tok.encode_vec(x, method="factorized")
    true_hit = float((pred == np.array(addrs)).mean())
    shuf_hit = float((pred == np.array(shuf)).mean())
    shuffle_dead = shuf_hit < true_hit - 0.3

    # drawer imbalance warning
    max_d = meta["max_drawer"]
    mean_d = meta["mean_drawer"]

    fac_ok = bench["factorized_hit"] >= 0.90
    wr_ok = bench["word_noise_roundtrip"] >= 0.90
    agree = bench.get("factorized_catalog_agree")
    agree_ok = True if agree is None else agree >= 0.85

    # collapse flags
    collapses = []
    if bench["factorized_hit"] < 0.90:
        collapses.append("factorized_hit_below_0.90")
    if agree is not None and agree < 0.85:
        collapses.append("factorized_catalog_disagree")
    if meta["max_drawer"] > max(50, 10 * meta["mean_drawer"]):
        collapses.append("drawer_skew")
    if meta.get("catalog_mb", 0) > 500:
        collapses.append("catalog_ram_heavy")
    if bench["us_per_tok_factorized"] > 2000:
        collapses.append("encode_slow_gt_2ms")

    passes = unknown_ok and shuffle_dead and fac_ok and wr_ok and agree_ok
    return {
        "unknown_rejected": unknown_ok,
        "true_compose_hit": true_hit,
        "shuffled_label_hit": shuf_hit,
        "shuffle_dead": shuffle_dead,
        "factorized_ok": fac_ok,
        "word_rt_ok": wr_ok,
        "agree_ok": agree_ok,
        "max_drawer": max_d,
        "mean_drawer": mean_d,
        "collapses": collapses,
        "passes": passes,
    }
