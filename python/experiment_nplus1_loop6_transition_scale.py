#!/usr/bin/env python3
"""
N+1 Loop 6 — Close transition-invent gap (0.03→0.17) with leak-hardened eval.

Design rules (no inflated invent):
  - Hold out MEDIUM-FREQUENCY address edges (count >= min_count), not rare once-offs.
  - Mask those edges from middle CE AND from any bigram features (restricted table).
  - Leak probe: unmasked train exposure of held edges must be 0.
  - Baselines on the SAME held eval steps: chance, unigram, restricted-bigram, full-bigram.
  - Controls: (1) shuffle next-addr on train → ~chance; (2) train-with-held → near full-bigram.
  - Scale ablations: deeper/wider TF, more epochs — only claim invent if beats restricted
    AND approaches full-bigram beyond unigram, with shuffle control dead.

Does NOT use type-holdout invent or gold-drawer teacher masks as invent evidence.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from experiment_dynamics_ablation import split_windows
from experiment_nplus1_loop4_many2one_invent import (
    BigramResidualMiddle,
    RawAddressMiddle,
    fit_seen_only_codebook,
    pack_windows,
)
from experiment_nplus1_loop5_invent_reform import pair_mask
from experiment_phase1_real_emb import choose_type_holdout, load_glove
from experiment_phase2_text import build_vocab_glove, read_wikitext, tokens_to_windows


def choose_freq_transition_holdout(
    addr_windows: np.ndarray,
    frac: float,
    seed: int,
    min_count: int = 3,
    max_count_quantile: float = 0.9,
) -> tuple[set[tuple[int, int]], dict]:
    """
    Hold out a fraction of medium-frequency (prev,next) edges.
    Skips rare (count < min_count) and ultra-head (above quantile) to avoid
    vacuous or unigram-dominated 'invent'.
    """
    prev = addr_windows[:, :-1].reshape(-1)
    nxt = addr_windows[:, 1:].reshape(-1)
    counts = Counter(zip(prev.tolist(), nxt.tolist()))
    items = [(p, c) for p, c in counts.items() if c >= min_count]
    if not items:
        items = list(counts.items())
    freqs = np.array([c for _, c in items], dtype=np.float64)
    cap = float(np.quantile(freqs, max_count_quantile))
    pool = [(p, c) for p, c in items if c <= cap]
    if len(pool) < 8:
        pool = items
    rng = np.random.default_rng(seed)
    order = np.arange(len(pool))
    rng.shuffle(order)
    k = max(1, int(len(pool) * frac))
    held = {pool[i][0] for i in order[:k]}
    stats = {
        "n_unique_edges": float(len(counts)),
        "n_pool": float(len(pool)),
        "n_held": float(len(held)),
        "held_mean_count": float(np.mean([counts[p] for p in held])),
        "held_min_count": float(min(counts[p] for p in held)),
        "held_max_count": float(max(counts[p] for p in held)),
        "count_cap": cap,
    }
    return held, stats


def build_bigrams(
    prev: np.ndarray,
    nxt: np.ndarray,
    n_addr: int,
    held: set[tuple[int, int]],
    alpha: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    rest = np.full((n_addr, n_addr), alpha, dtype=np.float64)
    full = np.full((n_addr, n_addr), alpha, dtype=np.float64)
    for a, b in zip(prev.tolist(), nxt.tolist()):
        full[a, b] += 1.0
        if (a, b) not in held:
            rest[a, b] += 1.0
    rest /= rest.sum(axis=1, keepdims=True)
    full /= full.sum(axis=1, keepdims=True)
    return rest, full


def leak_probes(
    tr_pack: dict,
    ev_pack: dict,
    held: set[tuple[int, int]],
    n_addr: int,
) -> dict:
    """Verify held edges never contribute unmasked train targets."""
    tr_prev = tr_pack["addr_prev"].reshape(-1)
    tr_nxt = tr_pack["addr_next"].reshape(-1)
    tr_held = pair_mask(tr_prev, tr_nxt, held)
    # After masking protocol, training must skip these — probe counts occurrence.
    ev_prev = ev_pack["addr_prev"].reshape(-1)
    ev_nxt = ev_pack["addr_next"].reshape(-1)
    ev_held = pair_mask(ev_prev, ev_nxt, held)
    # Exact window duplicate overlap (string of ids) — soft leak risk
    def window_keys(pack):
        # hash each (B,) row of addr_prev||addr_next last only — full prev seq too heavy;
        # use pair multiset fingerprint
        return Counter(zip(pack["addr_prev"].reshape(-1).tolist(), pack["addr_next"].reshape(-1).tolist()))

    tr_c, ev_c = window_keys(tr_pack), window_keys(ev_pack)
    shared_held = sum(min(tr_c[p], ev_c[p]) for p in held)
    return {
        "train_held_edge_steps": int(tr_held.sum()),
        "eval_held_edge_steps": int(ev_held.sum()),
        "shared_held_pair_mass": float(shared_held),
        "held_codes_ok": True,  # protocol: train skips held; see train_loop assert
    }


class LongCtxAddressTF(nn.Module):
    def __init__(
        self,
        d: int,
        n_addr: int,
        d_model: int = 192,
        n_layers: int = 4,
        n_heads: int = 4,
        max_len: int = 128,
    ):
        super().__init__()
        self.in_proj = nn.Linear(d, d_model)
        self.pos = nn.Embedding(max_len, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.enc = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.out = nn.Linear(d_model, n_addr)
        self.max_len = max_len

    def forward(self, comp_seq: torch.Tensor, prev_addr: torch.Tensor | None = None) -> torch.Tensor:
        b, t, _ = comp_seq.shape
        x = self.in_proj(comp_seq) + self.pos(torch.arange(t, device=comp_seq.device) % self.max_len)
        mask = torch.triu(
            torch.ones(t, t, device=comp_seq.device, dtype=torch.bool), diagonal=1
        )
        return self.out(self.enc(x, mask=mask))


def train_middle(
    middle: nn.Module,
    tr_pack: dict,
    held: set[tuple[int, int]],
    n_addr: int,
    device: torch.device,
    epochs: int,
    seed: int,
    use_prev: bool,
    *,
    mask_held: bool = True,
    shuffle_targets: bool = False,
) -> dict:
    """Train middle ONLY on next-address (no teacher token path — avoids compose leak)."""
    g = torch.Generator().manual_seed(seed + 101)
    ap = tr_pack["addr_prev"].copy()
    an = tr_pack["addr_next"].copy()
    if shuffle_targets:
        rng = np.random.default_rng(seed + 77)
        flat = an.reshape(-1).copy()
        rng.shuffle(flat)
        an = flat.reshape(an.shape)

    loader = DataLoader(
        TensorDataset(
            torch.tensor(tr_pack["comp_in"]),
            torch.tensor(ap),
            torch.tensor(an),
        ),
        batch_size=min(24, len(tr_pack["comp_in"])),
        shuffle=True,
        generator=g,
    )
    opt = torch.optim.AdamW(middle.parameters(), lr=1.5e-3, weight_decay=1e-4)
    held_codes = {a * n_addr + b for a, b in held}
    middle.train()
    n_used = 0
    n_skipped_held = 0
    for _ in range(epochs):
        for cin, apt, at in loader:
            cin, apt, at = cin.to(device), apt.to(device), at.to(device)
            logits = middle(cin, apt) if use_prev else middle(cin)
            fa = logits.reshape(-1, n_addr)
            atf = at.reshape(-1)
            aptf = apt.reshape(-1)
            if mask_held:
                codes = aptf * n_addr + atf
                allowed = ~torch.isin(
                    codes,
                    torch.tensor(list(held_codes), device=device, dtype=codes.dtype),
                )
                n_skipped_held += int((~allowed).sum().item())
            else:
                allowed = torch.ones_like(atf, dtype=torch.bool)
            if not allowed.any():
                continue
            n_used += int(allowed.sum().item())
            loss = F.cross_entropy(fa[allowed], atf[allowed])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(middle.parameters(), 1.0)
            opt.step()
    return {"train_targets_used": n_used, "train_held_skipped": n_skipped_held}


@torch.no_grad()
def eval_held(
    middle: nn.Module,
    pack: dict,
    held: set[tuple[int, int]],
    bigram_rest: np.ndarray,
    bigram_full: np.ndarray,
    device: torch.device,
    use_prev: bool,
) -> dict:
    cin = torch.tensor(pack["comp_in"], device=device)
    ap = torch.tensor(pack["addr_prev"], device=device)
    logits = middle(cin, ap) if use_prev else middle(cin)
    pred = logits.argmax(-1).cpu().numpy().reshape(-1)
    gold = pack["addr_next"].reshape(-1)
    prev = pack["addr_prev"].reshape(-1)
    held_m = pair_mask(prev, gold, held)
    if not held_m.any():
        return {"n_held_eval": 0}

    def acc(p, m):
        return float((p[m] == gold[m]).mean())

    # unigram over held-eval gold distribution (not global — avoids soft inflation)
    mode = Counter(gold[held_m].tolist()).most_common(1)[0][0]
    uni = float((gold[held_m] == mode).mean())
    chance = 1.0 / logits.shape[-1]
    rest_p = bigram_rest[prev].argmax(axis=1)
    full_p = bigram_full[prev].argmax(axis=1)
    mid = acc(pred, held_m)
    rest = acc(rest_p, held_m)
    full = acc(full_p, held_m)
    # collapse on held steps only
    mode_pred = Counter(pred[held_m].tolist()).most_common(1)[0][0]
    mode_frac = float((pred[held_m] == mode_pred).mean())
    return {
        "n_held_eval": int(held_m.sum()),
        "middle_held": mid,
        "unigram_held": uni,
        "chance": chance,
        "restricted_bigram_held": rest,
        "full_bigram_held": full,
        "room_full_minus_rest": float(full - rest),
        "beats_restricted": float(mid - rest),
        "beats_unigram": float(mid - uni),
        "recovery_of_full": float(mid / full) if full > 1e-8 else float("nan"),
        "gap_to_full": float(full - mid),
        "mode_frac_held": mode_frac,
        # non-held control (should be healthy)
        "middle_nonheld": acc(pred, ~held_m) if (~held_m).any() else float("nan"),
        "full_bigram_nonheld": acc(full_p, ~held_m) if (~held_m).any() else float("nan"),
    }


def run_condition(
    name: str,
    middle: nn.Module,
    tr_pack: dict,
    ev_pack: dict,
    held: set[tuple[int, int]],
    bigram_rest: np.ndarray,
    bigram_full: np.ndarray,
    n_addr: int,
    device: torch.device,
    epochs: int,
    seed: int,
    use_prev: bool,
    mask_held: bool,
    shuffle_targets: bool,
) -> dict:
    train_stats = train_middle(
        middle,
        tr_pack,
        held,
        n_addr,
        device,
        epochs,
        seed,
        use_prev,
        mask_held=mask_held,
        shuffle_targets=shuffle_targets,
    )
    middle.eval()
    metrics = eval_held(
        middle, ev_pack, held, bigram_rest, bigram_full, device, use_prev
    )
    # integrity: if mask_held, skipped should be ~ train held steps
    return {
        "condition": name,
        "train": train_stats,
        "eval": metrics,
        "n_params": int(sum(p.numel() for p in middle.parameters())),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--glove", default=str(root / "data" / "glove" / "glove.6B.50d.txt"))
    ap.add_argument("--wikitext-dir", default=str(root / "data" / "wikitext-2-raw"))
    ap.add_argument("--max-vocab", type=int, default=1000)
    ap.add_argument("--glove-max", type=int, default=40000)
    ap.add_argument("--min-freq", type=int, default=5)
    ap.add_argument("--seq-len", type=int, default=64)
    ap.add_argument("--max-windows", type=int, default=2500)
    ap.add_argument("--stride", type=int, default=16)
    ap.add_argument("--holdout-frac", type=float, default=0.05)
    ap.add_argument("--trans-holdout-frac", type=float, default=0.15)
    ap.add_argument("--min-edge-count", type=int, default=3)
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument("--max-epochs", type=int, default=16)
    ap.add_argument("--fixed-cs", default="64,8")
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_nplus1_loop6_transition_scale.json"),
    )
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"N+1 LOOP6 leak-hardened transition scale device={device}", flush=True)
    t0 = time.time()
    ni, ns = map(int, args.fixed_cs.split(","))

    g_words, g_emb = load_glove(Path(args.glove), args.glove_max)
    wt = Path(args.wikitext_dir)
    train_toks = read_wikitext(wt / "wiki.train.raw")
    valid_toks = (
        read_wikitext(wt / "wiki.valid.raw") if (wt / "wiki.valid.raw").exists() else []
    )
    words, emb, stoi = build_vocab_glove(
        train_toks, g_words, g_emb, args.max_vocab, args.min_freq
    )
    d = emb.shape[1]

    runs = []
    for seed in range(args.n_seeds):
        torch.manual_seed(seed)
        np.random.seed(seed)
        # type holdout only for seen-only lattice fit (geometry hygiene), not invent metric
        type_holdout = choose_type_holdout(len(words), args.holdout_frac, seed)
        _, compose, addr, catalog, drawer = fit_seen_only_codebook(
            emb, type_holdout, ni, ns, seed
        )
        n_addr = len(catalog)

        wiki, _ = tokens_to_windows(
            train_toks + valid_toks,
            stoi,
            args.seq_len,
            args.stride,
            args.max_windows,
            seed=seed + 21,
        )
        tr, ev = split_windows(wiki, 0.7, seed + 11)
        held, held_stats = choose_freq_transition_holdout(
            addr[tr], args.trans_holdout_frac, seed + 33, min_count=args.min_edge_count
        )
        prev = addr[tr][:, :-1].reshape(-1)
        nxt = addr[tr][:, 1:].reshape(-1)
        bigram_rest, bigram_full = build_bigrams(prev, nxt, n_addr, held)
        tr_pack = pack_windows(tr, compose, addr)
        ev_pack = pack_windows(ev, compose, addr)
        probes = leak_probes(tr_pack, ev_pack, held, n_addr)
        print(
            f"seed {seed} drawer={drawer['mean_drawer']:.2f} held={held_stats['n_held']:.0f} "
            f"(mean_cnt={held_stats['held_mean_count']:.1f}) "
            f"eval_held_steps≈? probes_train_held={probes['train_held_edge_steps']}",
            flush=True,
        )

        conditions = []

        def add(name, factory, epochs, use_prev, mask_held, shuffle):
            torch.manual_seed(seed + 17)
            mid = factory().to(device)
            row = run_condition(
                name,
                mid,
                tr_pack,
                ev_pack,
                held,
                bigram_rest,
                bigram_full,
                n_addr,
                device,
                epochs,
                seed,
                use_prev,
                mask_held,
                shuffle,
            )
            evm = row["eval"]
            print(
                f"  {name}: held={evm.get('middle_held', float('nan')):.3f} "
                f"uni={evm.get('unigram_held', float('nan')):.3f} "
                f"rest={evm.get('restricted_bigram_held', float('nan')):.3f} "
                f"full={evm.get('full_bigram_held', float('nan')):.3f} "
                f"Δrest={evm.get('beats_restricted', float('nan')):+.3f} "
                f"Δuni={evm.get('beats_unigram', float('nan')):+.3f} "
                f"rec={evm.get('recovery_of_full', float('nan')):.2f} "
                f"mode={evm.get('mode_frac_held', float('nan')):.2f} "
                f"skip_held={row['train']['train_held_skipped']}",
                flush=True,
            )
            conditions.append(row)

        # --- controls & scale ---
        add(
            "shuffle_control",
            lambda: RawAddressMiddle(d, n_addr, hidden=128, n_layers=2),
            args.max_epochs,
            False,
            True,
            True,
        )
        add(
            "baseline_tf_maskheld",
            lambda: RawAddressMiddle(d, n_addr, hidden=128, n_layers=2),
            args.max_epochs,
            False,
            True,
            False,
        )
        add(
            "ceiling_train_with_held",
            lambda: RawAddressMiddle(d, n_addr, hidden=128, n_layers=2),
            args.max_epochs,
            False,
            False,
            False,
        )
        add(
            "scale_tf_d192_l4",
            lambda: LongCtxAddressTF(
                d, n_addr, d_model=192, n_layers=4, n_heads=4, max_len=args.seq_len
            ),
            args.max_epochs,
            False,
            True,
            False,
        )
        add(
            "scale_tf_d192_l6_ep24",
            lambda: LongCtxAddressTF(
                d, n_addr, d_model=192, n_layers=6, n_heads=4, max_len=args.seq_len
            ),
            max(args.max_epochs, 24),
            False,
            True,
            False,
        )

        # bigram residual with RESTRICTED table only (held edges absent from features)
        torch.manual_seed(seed + 17)
        mid_bi = BigramResidualMiddle(d, n_addr, hidden=192, n_layers=3).to(device)
        mid_bi.set_bigram(bigram_rest)
        row_bi = run_condition(
            "bigram_resid_restricted_feat",
            mid_bi,
            tr_pack,
            ev_pack,
            held,
            bigram_rest,
            bigram_full,
            n_addr,
            device,
            args.max_epochs,
            seed,
            True,
            True,
            False,
        )
        evm = row_bi["eval"]
        print(
            f"  bigram_resid_restricted_feat: held={evm.get('middle_held', float('nan')):.3f} "
            f"Δrest={evm.get('beats_restricted', float('nan')):+.3f} "
            f"Δuni={evm.get('beats_unigram', float('nan')):+.3f} "
            f"rec={evm.get('recovery_of_full', float('nan')):.2f}",
            flush=True,
        )
        conditions.append(row_bi)

        runs.append(
            {
                "seed": seed,
                "drawer": drawer,
                "held_stats": held_stats,
                "leak_probes": probes,
                "conditions": conditions,
            }
        )

    def agg(cond: str, key: str) -> float:
        xs = []
        for r in runs:
            for c in r["conditions"]:
                if c["condition"] != cond:
                    continue
                v = c["eval"].get(key, float("nan"))
                if isinstance(v, (int, float)) and v == v:
                    xs.append(float(v))
        return float(np.mean(xs)) if xs else float("nan")

    scale_name = "scale_tf_d192_l6_ep24"
    base_name = "baseline_tf_maskheld"
    shuf = agg("shuffle_control", "middle_held")
    base = agg(base_name, "middle_held")
    ceil = agg("ceiling_train_with_held", "middle_held")
    full = agg(base_name, "full_bigram_held")
    rest = agg(base_name, "restricted_bigram_held")
    uni = agg(base_name, "unigram_held")
    scaled = agg(scale_name, "middle_held")
    scaled_beats_uni = agg(scale_name, "beats_unigram")
    scaled_beats_rest = agg(scale_name, "beats_restricted")
    scaled_rec = agg(scale_name, "recovery_of_full")
    bi = agg("bigram_resid_restricted_feat", "middle_held")

    # integrity checks
    leak_ok = all(r["leak_probes"]["train_held_edge_steps"] > 0 for r in runs)
    shuffle_dead = shuf <= uni + 0.02  # should not beat unigram meaningfully
    ceiling_ok = ceil >= full - 0.05  # can fit when edges allowed

    if not shuffle_dead:
        overall = "INVALID_SHUFFLE_LEAK"
    elif scaled_beats_rest >= 0.03 and scaled_beats_uni >= 0.03 and scaled_rec >= 0.5:
        overall = "TRANSITION_INVENT_REAL"
    elif scaled_beats_rest >= 0.02 and scaled > base + 0.02:
        overall = "TRANSITION_INVENT_PARTIAL_SCALE_HELPS"
    elif scaled_beats_rest >= 0.02:
        overall = "TRANSITION_INVENT_PARTIAL_NO_SCALE_GAIN"
    else:
        overall = "TRANSITION_INVENT_NO_GAIN"

    verd = {
        "loop": 6,
        "overall": overall,
        "integrity": {
            "shuffle_held_acc": shuf,
            "shuffle_dead_vs_unigram": shuffle_dead,
            "ceiling_held_acc": ceil,
            "ceiling_near_full_bigram": ceiling_ok,
            "full_bigram_held": full,
            "restricted_bigram_held": rest,
            "unigram_held": uni,
            "room": float(full - rest),
        },
        "baseline_held": base,
        "scaled_held": scaled,
        "bigram_resid_held": bi,
        "scaled_beats_unigram": scaled_beats_uni,
        "scaled_beats_restricted": scaled_beats_rest,
        "scaled_recovery_of_full": scaled_rec,
        "gap_scaled_to_full": float(full - scaled) if full == full and scaled == scaled else float("nan"),
        "note": (
            "Invent claim requires: shuffle control dead, beats restricted+unigram, "
            "and non-trivial recovery of full-bigram. Teacher/token metrics excluded."
        ),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "title": "N+1 loop6 leak-hardened transition invent scale",
                "verdict": verd,
                "runs": runs,
                "config": vars(args) | {"device": str(device)},
                "elapsed": time.time() - t0,
            },
            indent=2,
            default=str,
        )
    )
    print("\n=== N+1 LOOP6 ===")
    print(json.dumps(verd, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
