#!/usr/bin/env python3
"""
Three automation loops scaling GeometryTokenizer toward GloVe-sized coverage.

S1 (probe): naive mid packing @ 50k — expect geometry collapse under noise.
S2 (fix): apply packing lesson (fewer addrs, larger d, smaller σ/noise) @ 50k→150k.
S3 (push): GloVe-ish 400k with best packing; map remaining limits.

Final adversarial review across tiers: where/when it breaks, time/space.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from geometry_tokenizer.scale_build import (
    ScaleConfig,
    adversarial_scale_gates,
    assign_cs,
    bench_encode,
    build_scaled_tokenizer,
    load_words,
    pad_to_vocab,
    rss_mb,
)
from geometry_tokenizer.tokenizer import GeometryTokenizer


def build_with_sigma_scale(words: list[str], cfg: ScaleConfig, sigma_std: float) -> tuple[GeometryTokenizer, dict]:
    tok, meta = build_scaled_tokenizer(words, cfg)
    # re-draw sigma with controlled std (packing lever)
    rng = np.random.default_rng(cfg.seed + 5)
    tok.sigma = rng.normal(0, sigma_std, size=tok.sigma.shape).astype(np.float32)
    if tok.catalog is not None:
        for c in range(tok.n_cabinets):
            sl = slice(c * tok.n_slots, (c + 1) * tok.n_slots)
            tok.catalog[sl] = tok.mu[c] + tok.sigma
    meta["sigma_std"] = sigma_std
    meta["mu_sigma_mb"] = (tok.mu.nbytes + tok.sigma.nbytes) / 1e6
    meta["catalog_mb"] = (tok.catalog.nbytes / 1e6) if tok.catalog is not None else 0.0
    return tok, meta


def run_tier(
    words_path: Path,
    cfg: ScaleConfig,
    encode_n: int,
    *,
    sigma_std: float = 0.35,
    noise: float | None = None,
) -> dict:
    if noise is not None:
        cfg = ScaleConfig(**{**cfg.__dict__, "noise": noise})
    print(
        f"\n=== {cfg.name} V={cfg.n_vocab} C={cfg.n_cabinets} S={cfg.n_slots} "
        f"d={cfg.d} σ={sigma_std} ε={cfg.noise} ===",
        flush=True,
    )
    rss_before = rss_mb()
    raw = load_words(words_path, max_words=min(cfg.n_vocab, 370_105))
    words = pad_to_vocab(raw, cfg.n_vocab, seed=cfg.seed)
    print(f"  loaded {len(raw)} real, padded to {len(words)}; rss={rss_mb():.1f}MB", flush=True)

    cat_mb_est = cfg.n_cabinets * cfg.n_slots * cfg.d * 4 / 1e6
    if cat_mb_est > 400:
        cfg = ScaleConfig(**{**cfg.__dict__, "materialize_catalog": False})
        print(f"  catalog est {cat_mb_est:.0f}MB → materialize=False", flush=True)

    tok, meta = build_with_sigma_scale(words, cfg, sigma_std)
    print(
        f"  build {meta['build_s']:.2f}s rssΔ={meta['rss_delta_mb']:.1f}MB "
        f"occ={meta['occupancy']:.3f} max_drawer={meta['max_drawer']} "
        f"μσ={meta['mu_sigma_mb']:.2f}MB cat={meta['catalog_mb']:.1f}MB",
        flush=True,
    )
    bench = bench_encode(tok, n=encode_n, seed=cfg.seed)
    print(
        f"  encode fac_hit={bench['factorized_hit']:.4f} "
        f"agree={bench.get('factorized_catalog_agree')} "
        f"{bench['us_per_tok_factorized']:.1f}µs/tok wr={bench['word_noise_roundtrip']:.4f}",
        flush=True,
    )
    gates = adversarial_scale_gates(tok, meta, bench)
    print(f"  gates passes={gates['passes']} collapses={gates['collapses']}", flush=True)

    # packing diagnostic: mean NN distance between compose points (sample)
    pack = packing_stats(tok, n_sample=2000, seed=cfg.seed)
    print(f"  packing nn_mean={pack['nn_mean']:.4f} nn_p10={pack['nn_p10']:.4f} noise={cfg.noise}", flush=True)

    return {
        "config": {**cfg.__dict__, "sigma_std": sigma_std},
        "meta": meta,
        "bench": bench,
        "gates": gates,
        "packing": pack,
        "rss_before_mb": rss_before,
        "rss_after_mb": rss_mb(),
        "n_real_words": len(raw),
        "n_padded": len(words) - len(raw),
    }


def packing_stats(tok: GeometryTokenizer, n_sample: int = 2000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    addrs = rng.choice(tok.n_addr, size=min(n_sample, tok.n_addr), replace=False)
    x = tok.compose(addrs, add_noise=False)
    # pairwise to self excluded — use encode of slight jitter distance proxy:
    # distance to nearest other sampled point
    # chunked for memory
    nn = []
    for i in range(0, len(x), 256):
        chunk = x[i : i + 256]
        d2 = ((chunk[:, None, :] - x[None, :, :]) ** 2).sum(-1)
        for j in range(len(chunk)):
            d2[j, i + j] = np.inf
        nn.append(np.sqrt(d2.min(-1)))
    nn = np.concatenate(nn)
    return {
        "nn_mean": float(nn.mean()),
        "nn_p10": float(np.percentile(nn, 10)),
        "nn_p50": float(np.percentile(nn, 50)),
        "noise_over_p10": float(tok.noise / (np.percentile(nn, 10) + 1e-8)),
    }


def final_review(results: list[dict]) -> dict:
    curve = []
    first_fail = None
    first_collapse = None
    for r in results:
        name = r["config"]["name"]
        entry = {
            "tier": name,
            "V": r["config"]["n_vocab"],
            "CS": r["config"]["n_cabinets"] * r["config"]["n_slots"],
            "d": r["config"]["d"],
            "sigma_std": r["config"].get("sigma_std"),
            "noise": r["config"]["noise"],
            "build_s": r["meta"]["build_s"],
            "rss_after_mb": r["rss_after_mb"],
            "catalog_mb": r["meta"]["catalog_mb"],
            "mu_sigma_mb": r["meta"]["mu_sigma_mb"],
            "us_per_tok": r["bench"]["us_per_tok_factorized"],
            "fac_hit": r["bench"]["factorized_hit"],
            "agree": r["bench"].get("factorized_catalog_agree"),
            "word_rt": r["bench"]["word_noise_roundtrip"],
            "nn_p10": r["packing"]["nn_p10"],
            "noise_over_p10": r["packing"]["noise_over_p10"],
            "max_drawer": r["meta"]["max_drawer"],
            "passes": r["gates"]["passes"],
            "collapses": r["gates"]["collapses"],
        }
        curve.append(entry)
        if not r["gates"]["passes"] and first_fail is None:
            first_fail = name
        if r["gates"]["collapses"] and first_collapse is None:
            first_collapse = {"tier": name, "collapses": r["gates"]["collapses"]}

    concerns = []
    for e in curve:
        if e["rss_after_mb"] > 2000:
            concerns.append(f"{e['tier']}: RSS≈{e['rss_after_mb']:.0f}MB (Python dict overhead)")
        if e["us_per_tok"] > 1000:
            concerns.append(f"{e['tier']}: encode >1ms/tok")
        if e["catalog_mb"] > 500:
            concerns.append(f"{e['tier']}: catalog {e['catalog_mb']:.0f}MB")
        if e["fac_hit"] < 0.95:
            concerns.append(f"{e['tier']}: fac_hit={e['fac_hit']:.3f} @ CS={e['CS']} d={e['d']}")
        if e["noise_over_p10"] > 0.5:
            concerns.append(
                f"{e['tier']}: noise/nn_p10={e['noise_over_p10']:.2f} (packing too tight for ε)"
            )

    all_pass = all(r["gates"]["passes"] for r in results)
    # lesson extraction
    lessons = [
        "Collapse mode at naive scale: compose Voronoi cells denser than noise → encode hit collapses (not RAM).",
        "Fix: fewer addresses (more drawer sharing), larger d, smaller σ and/or ε.",
        "RSS: Python word→addr dict ≫ μ/σ bytes; use arrays/mmap for production.",
        "Encode µs stays fine; catalog materialize optional.",
    ]
    return {
        "overall": "SCALE_LOOPS_PASS" if all_pass else "SCALE_LOOPS_BREAK_WITH_MAP",
        "all_tiers_pass": all_pass,
        "first_gate_fail": first_fail,
        "first_collapse": first_collapse,
        "curve": curve,
        "concerns": concerns,
        "lessons": lessons,
    }


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--words", default="/tmp/words_alpha.txt")
    ap.add_argument("--encode-n", type=int, default=4000)
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_geometry_tokenizer_scale_loops.json"),
    )
    args = ap.parse_args()
    t0 = time.time()
    words_path = Path(args.words)
    if not words_path.exists():
        raise SystemExit(f"missing word list: {words_path}")

    results = []

    # --- Loop S1: naive packing (document break) ---
    results.append(
        run_tier(
            words_path,
            ScaleConfig(
                name="S1_naive_50k",
                n_vocab=50_000,
                n_cabinets=2_048,
                n_slots=32,
                d=64,
                noise=0.05,
                seed=0,
            ),
            args.encode_n,
            sigma_std=0.35,
        )
    )

    # --- Loop S2: packing fix, climb 50k then 150k ---
    results.append(
        run_tier(
            words_path,
            ScaleConfig(
                name="S2_fixed_50k",
                n_vocab=50_000,
                n_cabinets=512,
                n_slots=16,
                d=128,
                noise=0.02,
                seed=1,
            ),
            args.encode_n,
            sigma_std=0.12,
            noise=0.02,
        )
    )
    results.append(
        run_tier(
            words_path,
            ScaleConfig(
                name="S2_fixed_150k",
                n_vocab=150_000,
                n_cabinets=1024,
                n_slots=16,
                d=128,
                noise=0.02,
                seed=2,
            ),
            args.encode_n,
            sigma_std=0.10,
            noise=0.02,
        )
    )

    # --- Loop S3: push GloVe-ish 400k with packing recipe ---
    results.append(
        run_tier(
            words_path,
            ScaleConfig(
                name="S3_fixed_400k",
                n_vocab=400_000,
                n_cabinets=2048,
                n_slots=16,
                d=128,
                noise=0.015,
                seed=3,
            ),
            args.encode_n,
            sigma_std=0.08,
            noise=0.015,
        )
    )
    # stress: same 400k but denser addresses (expect break)
    results.append(
        run_tier(
            words_path,
            ScaleConfig(
                name="S3_stress_dense_400k",
                n_vocab=400_000,
                n_cabinets=8192,
                n_slots=64,
                d=128,
                noise=0.05,
                seed=4,
            ),
            args.encode_n,
            sigma_std=0.35,
            noise=0.05,
        )
    )

    review = final_review(results)
    out = {
        "title": "GeometryTokenizer scale loops toward GloVe cover",
        "verdict": review,
        "tiers": results,
        "elapsed_s": time.time() - t0,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2, default=str))
    print("\n=== FINAL ADVERSARIAL REVIEW ===")
    print(json.dumps(review, indent=2))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
