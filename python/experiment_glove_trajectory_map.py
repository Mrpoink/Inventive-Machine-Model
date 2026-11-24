#!/usr/bin/env python3
"""
GloVe embedding sequence trajectories on grammatical English sentences.

Question: does the path x_1 → x_2 → … → x_T in embedding space show
deterministic structure (shared angles, velocities, grammar-aligned turns),
or mush / stock-chart noise?

Outputs:
  - per-sentence PCA-2D paths + consecutive Δ stats
  - cross-sentence pattern tests (POS-ish role buckets via closed word lists,
    mean turn angle, velocity autocorrelation, shuffle null)
  - JSON + SVG-ish ASCII summary; matplotlib PNG if available
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiment_phase1_real_emb import load_glove

# Closed-ish role buckets (not a tagger — coarse, honest labels for pattern probes)
DETS = {"the", "a", "an", "this", "that", "these", "those"}
PREPS = {"over", "under", "on", "in", "at", "to", "from", "with", "by", "for", "of", "into", "across"}
AUX = {"is", "are", "was", "were", "be", "been", "have", "has", "had", "will", "would", "can", "could"}
PRONS = {"he", "she", "it", "they", "we", "i", "you", "him", "her", "them", "us"}


SENTENCES = [
    "the fox jumped over the hare",
    "the dog chased the cat across the yard",
    "a bird flew over the lake at dawn",
    "the child opened the door with care",
    "she placed the book on the table",
    "the storm moved across the valley quickly",
    "he wrote a letter to his friend",
    "the river flows under the old bridge",
    "they built a house near the forest",
    "the teacher asked the student a question",
    "a wolf howled at the moon last night",
    "the chef cooked the meal in the kitchen",
    "we walked from the station to the park",
    "the boat sailed across the wide ocean",
    "she gave the gift to her sister",
    "the horse jumped over the wooden fence",
    "he put the keys on the counter",
    "the sun rose over the quiet hills",
    "they carried the box into the garage",
    "the cat slept under the warm blanket",
]


def role_of(w: str) -> str:
    w = w.lower()
    if w in DETS:
        return "DET"
    if w in PREPS:
        return "PREP"
    if w in AUX:
        return "AUX"
    if w in PRONS:
        return "PRON"
    # crude: -ed/-ing → VERB-ish, else NOUN-ish content
    if w.endswith("ed") or w.endswith("ing") or w.endswith("s") and len(w) > 3:
        # still ambiguous; mark CONTENT
        return "CONTENT"
    return "CONTENT"


def tokenize(s: str) -> list[str]:
    return [t for t in s.lower().replace(".", "").replace(",", "").split() if t]


def consecutive_stats(emb: np.ndarray) -> dict:
    """emb (T,d)."""
    if len(emb) < 2:
        return {}
    d = emb[1:] - emb[:-1]
    speeds = np.linalg.norm(d, axis=1)
    # cosine between consecutive embeddings
    a = emb[:-1] / (np.linalg.norm(emb[:-1], axis=1, keepdims=True) + 1e-8)
    b = emb[1:] / (np.linalg.norm(emb[1:], axis=1, keepdims=True) + 1e-8)
    step_cos = (a * b).sum(axis=1)
    # turn angles between Δ_t and Δ_{t+1}
    turns = []
    for i in range(len(d) - 1):
        u, v = d[i], d[i + 1]
        nu, nv = np.linalg.norm(u), np.linalg.norm(v)
        if nu < 1e-8 or nv < 1e-8:
            turns.append(float("nan"))
            continue
        c = float(np.clip((u @ v) / (nu * nv), -1, 1))
        turns.append(math.degrees(math.acos(c)))
    turns = np.array(turns, dtype=np.float64)
    # direction of each vector from origin (angle in PCA later)
    return {
        "mean_speed": float(speeds.mean()),
        "std_speed": float(speeds.std()),
        "mean_step_cos": float(step_cos.mean()),
        "std_step_cos": float(step_cos.std()),
        "mean_turn_deg": float(np.nanmean(turns)) if len(turns) else float("nan"),
        "std_turn_deg": float(np.nanstd(turns)) if len(turns) else float("nan"),
        "speeds": speeds.tolist(),
        "step_cos": step_cos.tolist(),
        "turns_deg": [None if t != t else float(t) for t in turns.tolist()],
    }


def pca_fit_transform(x: np.ndarray, k: int = 2) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simple PCA via SVD. Returns (proj, components (k,d), mean)."""
    mu = x.mean(axis=0)
    xc = x - mu
    # economy SVD
    _, _, vt = np.linalg.svd(xc, full_matrices=False)
    comp = vt[:k]
    proj = xc @ comp.T
    return proj, comp, mu


def project(x: np.ndarray, comp: np.ndarray, mu: np.ndarray) -> np.ndarray:
    return (x - mu) @ comp.T


def velocity_autocorr(speeds: np.ndarray, lag: int = 1) -> float:
    if len(speeds) <= lag:
        return float("nan")
    a, b = speeds[:-lag], speeds[lag:]
    if a.std() < 1e-12 or b.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def svg_paths(paths: list[dict], out: Path, title: str) -> None:
    """Write a simple SVG of PCA trajectories (no matplotlib required)."""
    w, h = 900, 700
    # bounds
    pts = np.concatenate([np.array(p["pca2"]) for p in paths if p["pca2"]], axis=0)
    mn, mx = pts.min(axis=0), pts.max(axis=0)
    pad = 0.08 * (mx - mn + 1e-6)

    def xy(p):
        x = (p[0] - mn[0] + pad[0]) / (mx[0] - mn[0] + 2 * pad[0]) * (w - 80) + 40
        y = (1 - (p[1] - mn[1] + pad[1]) / (mx[1] - mn[1] + 2 * pad[1])) * (h - 80) + 40
        return x, y

    colors = [
        "#c0392b", "#2980b9", "#27ae60", "#8e44ad", "#d35400",
        "#16a085", "#2c3e50", "#e67e22", "#1abc9c", "#7f8c8d",
    ]
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}">',
        f'<rect width="100%" height="100%" fill="#f7f4ef"/>',
        f'<text x="20" y="28" font-family="Georgia, serif" font-size="18">{title}</text>',
    ]
    for i, path in enumerate(paths):
        col = colors[i % len(colors)]
        coords = [xy(p) for p in path["pca2"]]
        if len(coords) < 2:
            continue
        d = "M " + " L ".join(f"{x:.1f},{y:.1f}" for x, y in coords)
        parts.append(f'<path d="{d}" fill="none" stroke="{col}" stroke-width="2" opacity="0.75"/>')
        # start / end markers
        parts.append(
            f'<circle cx="{coords[0][0]:.1f}" cy="{coords[0][1]:.1f}" r="4" fill="{col}"/>'
        )
        parts.append(
            f'<circle cx="{coords[-1][0]:.1f}" cy="{coords[-1][1]:.1f}" r="4" fill="white" stroke="{col}" stroke-width="2"/>'
        )
        # first sentence labels
        if i < 3:
            for tok, (x, y) in zip(path["tokens"], coords):
                parts.append(
                    f'<text x="{x+5:.1f}" y="{y-5:.1f}" font-size="9" fill="#333" font-family="sans-serif">{tok}</text>'
                )
    parts.append("</svg>")
    out.write_text("\n".join(parts))


def main() -> None:
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--glove", default=str(root / "data" / "glove" / "glove.6B.50d.txt"))
    ap.add_argument("--glove-max", type=int, default=40000)
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_glove_trajectory_map.json"),
    )
    ap.add_argument(
        "--svg",
        default=str(root / "public" / "data" / "glove_trajectory_paths.svg"),
    )
    args = ap.parse_args()
    t0 = time.time()

    words, emb = load_glove(Path(args.glove), args.glove_max)
    stoi = {w: i for i, w in enumerate(words)}

    # collect all OOV-free sentences
    seqs = []
    skipped = []
    for s in SENTENCES:
        toks = tokenize(s)
        if all(t in stoi for t in toks):
            ids = [stoi[t] for t in toks]
            seqs.append({"text": s, "tokens": toks, "ids": ids, "roles": [role_of(t) for t in toks]})
        else:
            missing = [t for t in toks if t not in stoi]
            skipped.append({"text": s, "missing": missing})

    all_emb = np.stack([emb[i] for s in seqs for i in s["ids"]])
    # global PCA for shared map
    pca2, comp2, mu = pca_fit_transform(all_emb, k=2)
    # also 3 for variance explained
    pca3, comp3, _ = pca_fit_transform(all_emb, k=3)
    xc = all_emb - mu
    total_var = float((xc ** 2).sum())
    var2 = float(((xc @ comp2.T) ** 2).sum()) / total_var
    var3 = float(((xc @ comp3.T) ** 2).sum()) / total_var

    paths = []
    role_deltas = defaultdict(list)  # (role_i, role_{i+1}) -> step cos
    role_turns = defaultdict(list)
    all_speeds = []
    all_step_cos = []
    all_turns = []
    autocorr = []

    offset = 0
    for s in seqs:
        e = emb[np.array(s["ids"])]
        st = consecutive_stats(e)
        proj = project(e, comp2, mu)
        paths.append(
            {
                "text": s["text"],
                "tokens": s["tokens"],
                "roles": s["roles"],
                "pca2": proj.tolist(),
                "stats": {k: v for k, v in st.items() if k not in ("speeds", "step_cos", "turns_deg")},
                "speeds": st.get("speeds", []),
                "step_cos": st.get("step_cos", []),
                "turns_deg": st.get("turns_deg", []),
            }
        )
        all_speeds.extend(st.get("speeds", []))
        all_step_cos.extend(st.get("step_cos", []))
        turns = [t for t in st.get("turns_deg", []) if t is not None]
        all_turns.extend(turns)
        if st.get("speeds"):
            autocorr.append(velocity_autocorr(np.array(st["speeds"])))
        # role-pair transitions
        for i in range(len(s["tokens"]) - 1):
            key = f"{s['roles'][i]}->{s['roles'][i+1]}"
            role_deltas[key].append(st["step_cos"][i])
        for i in range(len(s["tokens"]) - 2):
            key = f"{s['roles'][i]}->{s['roles'][i+1]}->{s['roles'][i+2]}"
            if st["turns_deg"][i] is not None:
                role_turns[key].append(st["turns_deg"][i])
        offset += len(s["ids"])

    # null: shuffle tokens within each sentence, recompute mean step cos / turn
    rng = np.random.default_rng(0)
    null_step, null_turn = [], []
    for _ in range(200):
        sc, tn = [], []
        for s in seqs:
            ids = np.array(s["ids"])
            rng.shuffle(ids)
            st = consecutive_stats(emb[ids])
            sc.append(st["mean_step_cos"])
            if st["mean_turn_deg"] == st["mean_turn_deg"]:
                tn.append(st["mean_turn_deg"])
        null_step.append(float(np.mean(sc)))
        null_turn.append(float(np.mean(tn)))

    real_step = float(np.mean(all_step_cos))
    real_turn = float(np.mean(all_turns)) if all_turns else float("nan")
    null_step_m, null_step_s = float(np.mean(null_step)), float(np.std(null_step))
    null_turn_m, null_turn_s = float(np.mean(null_turn)), float(np.std(null_turn))
    step_z = (real_step - null_step_m) / (null_step_s + 1e-8)
    turn_z = (real_turn - null_turn_m) / (null_turn_s + 1e-8)

    # direction clustering probe: unit vectors — how peaked is angular structure?
    units = all_emb / (np.linalg.norm(all_emb, axis=1, keepdims=True) + 1e-8)
    # pairwise cos among successive vs random pairs
    succ_cos = float(np.mean(all_step_cos))
    rng2 = np.random.default_rng(1)
    rand_pairs = []
    for _ in range(min(500, len(units) * 2)):
        i, j = rng2.integers(0, len(units), size=2)
        if i != j:
            rand_pairs.append(float(units[i] @ units[j]))
    rand_cos = float(np.mean(rand_pairs))

    role_summary = {
        k: {
            "n": len(v),
            "mean_step_cos": float(np.mean(v)),
            "std": float(np.std(v)),
        }
        for k, v in sorted(role_deltas.items(), key=lambda kv: -len(kv[1]))
        if len(v) >= 3
    }

    # fox sentence detail
    fox = next(p for p in paths if "fox" in p["text"])

    # Verdict rules
    # If step_cos ≈ shuffle null and turn ≈ null → MUSH
    # If |step_z| > 2 or role pairs separate strongly → STRUCTURE
    role_sep = 0.0
    if len(role_summary) >= 2:
        means = [v["mean_step_cos"] for v in role_summary.values()]
        role_sep = float(max(means) - min(means))

    if abs(step_z) < 1.5 and abs(turn_z) < 1.5 and role_sep < 0.08:
        verdict = "TRAJECTORY_MUSH"
    elif abs(step_z) >= 2.5 or role_sep >= 0.15:
        verdict = "TRAJECTORY_STRUCTURE"
    else:
        verdict = "TRAJECTORY_WEAK_STRUCTURE"

    out = {
        "title": "GloVe sequence trajectory map",
        "verdict": {
            "overall": verdict,
            "pca_var_explained_2d": var2,
            "pca_var_explained_3d": var3,
            "mean_step_cos": real_step,
            "shuffle_null_step_cos": null_step_m,
            "step_cos_z_vs_shuffle": step_z,
            "mean_turn_deg": real_turn,
            "shuffle_null_turn_deg": null_turn_m,
            "turn_z_vs_shuffle": turn_z,
            "succ_vs_rand_unit_cos": {"succ": succ_cos, "rand": rand_cos},
            "mean_speed": float(np.mean(all_speeds)),
            "velocity_autocorr_mean": float(np.nanmean(autocorr)),
            "role_pair_separation": role_sep,
            "interpretation": (
                "MUSH => GloVe co-occurrence geometry lacks deterministic sentence paths; "
                "good for local similarity / next-token-ish proximity, bad for idea motion. "
                "STRUCTURE => shared grammar-aligned trajectories worth modeling as dynamics."
            ),
        },
        "fox_sentence": fox,
        "role_pair_step_cos": role_summary,
        "n_sentences": len(seqs),
        "skipped": skipped,
        "paths": paths,
        "elapsed": time.time() - t0,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    svg_paths(paths, Path(args.svg), "GloVe PCA-2D sentence trajectories (dot=start, ring=end)")

    print("=== GLOVE TRAJECTORY MAP ===")
    print(json.dumps(out["verdict"], indent=2))
    print(f"\nFox: {fox['text']}")
    print(f"  tokens: {fox['tokens']}")
    print(f"  step_cos: {[round(x, 3) for x in fox['step_cos']]}")
    print(f"  speeds:   {[round(x, 3) for x in fox['speeds']]}")
    print(f"  turns°:   {fox['turns_deg']}")
    print(f"\nWrote {out_path}")
    print(f"Wrote {args.svg}")


if __name__ == "__main__":
    main()
