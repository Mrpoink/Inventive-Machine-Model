#!/usr/bin/env python3
"""
Phase 2.5 — fixed lexical acquisition (post-audit controls).
See PHASE2_FIXED.md and AUDIT_PHASE2_ACQUIRE.md.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from experiment_phase1_real_emb import (
    DistHead,
    FlatUntied,
    TiedCE,
    _peak_mem_mb,
    _reset_peak_mem,
    _train_lattice_A,
    addr_logits_to_token_logits,
    choose_type_holdout,
    dist_logits,
    fit_codebook_grid,
    load_glove,
    train_ce_model,
    train_dist_model,
)
from experiment_phase2_acquire import blind_holdout_rows, filter_windows_without
from experiment_phase2_text import build_vocab_glove, read_wikitext, tokens_to_windows
from ideas.codebook import IdeaPositionCodebook
from statsutil import mean_ci_95

# Word appears as INPUT; model must predict the continuation (teaches the row via context).
DEFINE_INPUT_TEMPLATES = [
    "a {w} is a kind of thing",
    "the {w} was used by people",
    "people use the {w} for this",
    "this {w} is very important here",
    "one {w} can help with that",
    "every {w} has some use",
    "their {w} was not the same",
    "such a {w} is hard to find",
]


def _pad_left(ids: list[int], seq_len: int, pad_id: int) -> list[int]:
    if len(ids) >= seq_len:
        return ids[-seq_len:]
    return [pad_id] * (seq_len - len(ids)) + ids


def build_define_input_support(
    word_id: int,
    word_str: str,
    stoi: dict[str, int],
    seq_len: int,
    k: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Synthetic windows with {w} as an input token (not only final target)."""
    pad = stoi.get("the", next(iter(stoi.values())))
    rows: list[list[int]] = []
    templates = list(DEFINE_INPUT_TEMPLATES)
    rng.shuffle(templates)
    for tmpl in templates:
        toks = tmpl.format(w=word_str).split()
        ids: list[int] = []
        ok = True
        for t in toks:
            if t == word_str:
                ids.append(word_id)
            elif t in stoi:
                ids.append(stoi[t])
            else:
                ok = False
                break
        if not ok or word_id not in ids[:-1]:
            # require word somewhere before the last token so it is an input for some predicts
            continue
        rows.append(_pad_left(ids, seq_len, pad))
        if len(rows) >= k:
            break
    while 0 < len(rows) < k:
        base = list(rows[len(rows) % max(len(rows), 1)])
        rows.append(_pad_left([pad] + base, seq_len, pad))
    if not rows:
        return np.zeros((0, seq_len), dtype=np.int64)
    return np.asarray(rows[:k], dtype=np.int64)


def split_disjoint_target(
    seq: np.ndarray,
    word: int,
    support_k: int,
    query_q: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Disjoint support/query from windows where gold next == word (no shared row indices)."""
    mask = (seq[:, 1:] == word).any(axis=1)
    idx = np.where(mask)[0]
    if len(idx) < 2:
        empty = np.zeros((0, seq.shape[1]), dtype=np.int64)
        return empty, empty
    rng.shuffle(idx)
    n_sup = min(support_k, max(1, len(idx) // 2))
    n_q = min(query_q, len(idx) - n_sup)
    if n_q < 1:
        empty = np.zeros((0, seq.shape[1]), dtype=np.int64)
        return empty, empty
    return seq[idx[:n_sup]], seq[idx[n_sup : n_sup + n_q]]


def token_addresses(codebook: IdeaPositionCodebook, emb: np.ndarray) -> np.ndarray:
    enc = codebook.encode(emb)
    return (enc.cluster * codebook.n_slots + enc.slot).astype(np.int64)


def pretrain_arm(
    arm: str,
    emb: np.ndarray,
    seq: np.ndarray,
    device: torch.device,
    epochs: int,
    seed: int,
    temp: float,
    ce_weight: float,
    codebook: IdeaPositionCodebook | None,
) -> nn.Module:
    empty_hold: set[int] = set()
    dim = emb.shape[1]
    v = emb.shape[0]
    if arm == "flat_untied":
        model: nn.Module = FlatUntied(dim, v)
        return train_ce_model(model, emb[seq], seq, empty_hold, epochs, seed, device)
    if arm == "tied_ce":
        model = TiedCE(dim, emb)
        return train_ce_model(model, emb[seq], seq, empty_hold, epochs, seed, device)
    if arm == "raw_dist":
        model = DistHead(dim, dim, emb)
        return train_dist_model(
            model, emb[seq], seq, empty_hold, epochs, seed, device, temp, ce_weight, False
        )
    assert codebook is not None
    flat = emb[seq.reshape(-1)]
    enc = codebook.encode(flat)
    x = enc.embedding.reshape(*seq.shape, -1)
    addr_y = (enc.cluster * codebook.n_slots + enc.slot).reshape(seq.shape)
    L = codebook.composed_catalog()
    model = DistHead(dim, dim, L)
    return _train_lattice_A(
        model, x, addr_y, seq, empty_hold, epochs, seed, device, temp, ce_weight
    )


def _inputs(
    arm: str,
    seq: np.ndarray,
    emb: np.ndarray,
    codebook: IdeaPositionCodebook | None,
) -> torch.Tensor:
    if arm == "lattice_A":
        assert codebook is not None
        flat = emb[seq.reshape(-1)]
        enc = codebook.encode(flat)
        x = enc.embedding.reshape(*seq.shape, -1)
    else:
        x = emb[seq]
    return torch.tensor(x, dtype=torch.float32)


@torch.no_grad()
def forward_logits(
    arm: str,
    model: nn.Module,
    emb: np.ndarray,
    wins: np.ndarray,
    device: torch.device,
    temp: float,
    codebook: IdeaPositionCodebook | None,
    token_addr: np.ndarray | None = None,
) -> np.ndarray:
    model.eval()
    xb = _inputs(arm, wins[:, :-1], emb, codebook).to(device)
    emb_t = torch.tensor(emb, dtype=torch.float32, device=device)
    if arm == "flat_untied":
        return model(xb).cpu().numpy()
    if arm == "tied_ce":
        assert isinstance(model, TiedCE)
        model.E.copy_(emb_t)
        return model(xb).cpu().numpy()
    if arm == "raw_dist":
        assert isinstance(model, DistHead)
        model.E.copy_(emb_t)
        return model(xb, temp).cpu().numpy()
    # lattice trained mode: address logits + secondary raw-E distance to break drawer ties
    assert isinstance(model, DistHead) and codebook is not None
    e_hat = model.forward_e(xb)
    addr_lg = dist_logits(e_hat, model.E, temp)
    ta = token_addr if token_addr is not None else token_addresses(codebook, emb)
    tok = addr_logits_to_token_logits(addr_lg.cpu().numpy(), ta)
    # Small distance bonus so tokens sharing an address are not pure ties
    sec = dist_logits(e_hat, emb_t, temp).cpu().numpy()
    return tok + 0.05 * sec


def recall_on_word(logits: np.ndarray, gold: np.ndarray, word: int) -> float:
    mask = gold == word
    if int(mask.sum()) == 0:
        return float("nan")
    return float((logits[mask].argmax(-1) == word).mean())


def fp_rate(logits: np.ndarray, word: int) -> float:
    return float((logits.argmax(-1) == word).mean())


def seen_acc(logits: np.ndarray, gold: np.ndarray) -> float:
    return float((logits.argmax(-1) == gold).mean())


def adapt_sgd(
    arm: str,
    model: nn.Module,
    emb_work: np.ndarray,
    word: int,
    support: np.ndarray,
    device: torch.device,
    temp: float,
    steps: int,
    lr: float,
    codebook: IdeaPositionCodebook | None,
    token_addr: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Adam on emb row (+ flat out/bias). Lattice: bind word → nearest L address from mean ê."""
    if len(support) == 0:
        return emb_work, token_addr
    # Lattice cannot backprop through codebook encode; acquire = address bind from ê.
    if arm == "lattice_A":
        assert codebook is not None and token_addr is not None and isinstance(model, DistHead)
        ta = token_addr.copy()
        xb = _inputs(arm, support[:, :-1], emb_work, codebook).to(device)
        gold = support[:, 1:]
        mask = torch.tensor(gold == word, device=device)
        with torch.no_grad():
            e_hat = model.forward_e(xb)
            if int(mask.sum()) == 0:
                vec = e_hat.reshape(-1, e_hat.shape[-1]).mean(dim=0)
            else:
                vec = e_hat[mask].mean(dim=0)
            # nearest composed lattice address
            L = model.E
            d = torch.sqrt(((vec.unsqueeze(0) - L) ** 2).sum(-1).clamp(min=0))
            ta[word] = int(d.argmin().item())
            out = emb_work.copy()
            out[word] = F.normalize(vec, dim=0).cpu().numpy()
        return out, ta

    emb_t = torch.tensor(emb_work, dtype=torch.float32, device=device)
    row = nn.Parameter(emb_t[word].clone())
    params: list[nn.Parameter] = [row]
    out_row = out_bias = None
    if arm == "flat_untied":
        assert isinstance(model, FlatUntied)
        out_row = nn.Parameter(model.out.weight[word].detach().clone())
        out_bias = nn.Parameter(model.out.bias[word].detach().clone())
        params.extend([out_row, out_bias])
    opt = torch.optim.Adam(params, lr=lr)
    model.eval()
    for _ in range(steps):
        idx = np.random.randint(0, len(support), size=min(16, len(support)))
        yb = torch.tensor(support[idx], dtype=torch.long, device=device)
        E = emb_t.detach().clone()
        E[word] = F.normalize(row, dim=0)
        if arm == "flat_untied":
            assert isinstance(model, FlatUntied) and out_row is not None and out_bias is not None
            xb = E[yb[:, :-1]]
            h = model.trunk(xb)
            W = model.out.weight.detach().clone()
            W[word] = out_row
            b = model.out.bias.detach().clone()
            b[word] = out_bias
            logits = F.linear(h, W, b)
        elif arm == "tied_ce":
            assert isinstance(model, TiedCE)
            xb = E[yb[:, :-1]]
            h = F.normalize(model.to_e(model.trunk(xb)), dim=-1)
            logits = h @ E.T
        elif arm == "raw_dist":
            assert isinstance(model, DistHead)
            xb = E[yb[:, :-1]]
            e_hat = model.forward_e(xb)
            logits = dist_logits(e_hat, E, temp)
        else:
            raise ValueError(arm)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), yb[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    out = emb_work.copy()
    with torch.no_grad():
        out[word] = F.normalize(row, dim=0).cpu().numpy()
        if arm == "flat_untied" and out_row is not None and out_bias is not None:
            assert isinstance(model, FlatUntied)
            model.out.weight.data[word] = out_row.detach()
            model.out.bias.data[word] = out_bias.detach()
    return out, token_addr


@torch.no_grad()
def proto_from_wiki(
    arm: str,
    model: nn.Module,
    emb_work: np.ndarray,
    word: int,
    support: np.ndarray,
    device: torch.device,
    codebook: IdeaPositionCodebook | None,
    token_addr: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Place decode vector (or lattice address) from mean ê on wiki support."""
    if len(support) == 0:
        return emb_work, token_addr
    out = emb_work.copy()
    xb = _inputs(arm, support[:, :-1], emb_work, codebook).to(device)
    gold = support[:, 1:]
    mask = torch.tensor(gold == word, device=device)
    if int(mask.sum()) == 0:
        return out, token_addr
    if arm == "flat_untied":
        assert isinstance(model, FlatUntied)
        h = model.trunk(xb)
        vec = h[mask].mean(dim=0)
        other = torch.ones(model.out.weight.shape[0], dtype=torch.bool, device=device)
        other[word] = False
        nrm = model.out.weight.data[other].norm(dim=1).median().clamp(min=1e-3)
        model.out.weight.data[word] = vec / (vec.norm() + 1e-8) * nrm
        model.out.bias.data[word] = model.out.bias.data[other].median()
        return out, token_addr
    if arm == "tied_ce":
        assert isinstance(model, TiedCE)
        e_hat = F.normalize(model.to_e(model.trunk(xb)), dim=-1)
        vec = e_hat[mask].mean(dim=0)
        out[word] = F.normalize(vec, dim=0).cpu().numpy()
        return out, token_addr
    if arm == "raw_dist":
        assert isinstance(model, DistHead)
        e_hat = model.forward_e(xb)
        vec = e_hat[mask].mean(dim=0)
        out[word] = F.normalize(vec, dim=0).cpu().numpy()
        return out, token_addr
    # lattice: bind to nearest L address; also store vector for diagnostics
    assert isinstance(model, DistHead) and codebook is not None and token_addr is not None
    e_hat = model.forward_e(xb)
    vec = e_hat[mask].mean(dim=0)
    L = model.E
    d = torch.sqrt(((vec.unsqueeze(0) - L) ** 2).sum(-1).clamp(min=0))
    ta = token_addr.copy()
    ta[word] = int(d.argmin().item())
    out[word] = F.normalize(vec, dim=0).cpu().numpy()
    return out, ta


def passes_strict(m: dict[str, float]) -> bool:
    return (
        m.get("recall", 0) >= 0.2
        and m.get("fp", 1) <= 0.05
        and m.get("swap", 1) <= m.get("recall", 0) - 0.1
        and m.get("multi_recall", 0) >= 0.5 * m.get("recall", 0)
        and m.get("seen_after", 0) >= m.get("seen_before", 0) - 0.05
    )


def run_arm(
    arm: str,
    model: nn.Module,
    emb_blind: np.ndarray,
    acquire_words: list[int],
    words: list[str],
    stoi: dict[str, int],
    seq: np.ndarray,
    clean_probe: np.ndarray,
    device: torch.device,
    temp: float,
    support_k: int,
    query_q: int,
    adapt_steps: int,
    adapt_lr: float,
    seq_len: int,
    codebook: IdeaPositionCodebook | None,
    rng: np.random.Generator,
) -> dict[str, Any]:
    model.eval()
    base_ta = token_addresses(codebook, emb_blind) if arm == "lattice_A" and codebook is not None else None
    lg0 = forward_logits(arm, model, emb_blind, clean_probe, device, temp, codebook, base_ta)
    seen_before = seen_acc(lg0, clean_probe[:, 1:])

    # Collect per-word packages
    packs: list[dict[str, Any]] = []
    for w in acquire_words:
        wiki_sup, query = split_disjoint_target(seq, w, support_k, query_q, rng)
        define_sup = build_define_input_support(w, words[w], stoi, seq_len, support_k, rng)
        if len(wiki_sup) == 0 or len(query) == 0 or len(define_sup) == 0:
            continue
        packs.append(
            {"word": w, "wiki_sup": wiki_sup, "define_sup": define_sup, "query": query}
        )
    if not packs:
        return {"arm": arm, "n_words": 0.0, "error": "no_packs"}

    modes = {
        "none": [],
        "sgd_define": [],
        "sgd_wiki": [],
        "proto_wiki": [],
    }

    # Per-word single install: (word, model, emb, token_addr|None)
    installed: dict[str, list[tuple[int, nn.Module, np.ndarray, np.ndarray | None]]] = {
        "sgd_define": [],
        "sgd_wiki": [],
        "proto_wiki": [],
    }

    for p in packs:
        w = p["word"]
        q = p["query"]
        gold = q[:, 1:]

        # none
        lg = forward_logits(arm, model, emb_blind, q, device, temp, codebook, base_ta)
        modes["none"].append(
            {
                "recall": recall_on_word(lg, gold, w),
                "fp": fp_rate(
                    forward_logits(
                        arm, model, emb_blind, clean_probe, device, temp, codebook, base_ta
                    ),
                    w,
                ),
            }
        )

        for mode, support in (
            ("sgd_define", p["define_sup"]),
            ("sgd_wiki", p["wiki_sup"]),
            ("proto_wiki", p["wiki_sup"]),
        ):
            m2 = copy.deepcopy(model)
            ta0 = None if base_ta is None else base_ta.copy()
            if mode.startswith("sgd"):
                E2, ta2 = adapt_sgd(
                    arm,
                    m2,
                    emb_blind.copy(),
                    w,
                    support,
                    device,
                    temp,
                    adapt_steps,
                    adapt_lr,
                    codebook,
                    ta0,
                )
            else:
                E2, ta2 = proto_from_wiki(
                    arm, m2, emb_blind.copy(), w, support, device, codebook, ta0
                )
            lg_q = forward_logits(arm, m2, E2, q, device, temp, codebook, ta2)
            lg_c = forward_logits(arm, m2, E2, clean_probe, device, temp, codebook, ta2)
            modes[mode].append(
                {
                    "recall": recall_on_word(lg_q, gold, w),
                    "fp": fp_rate(lg_c, w),
                    "seen_after": seen_acc(lg_c, clean_probe[:, 1:]),
                }
            )
            installed[mode].append((w, m2, E2, ta2))

    def avg_key(rows: list[dict], key: str) -> float:
        xs = [r[key] for r in rows if r.get(key) == r.get(key)]
        return float(np.mean(xs)) if xs else float("nan")

    out: dict[str, Any] = {
        "arm": arm,
        "n_words": float(len(packs)),
        "seen_before": seen_before,
        "none_recall": avg_key(modes["none"], "recall"),
        "none_fp": avg_key(modes["none"], "fp"),
    }

    for mode in ("sgd_define", "sgd_wiki", "proto_wiki"):
        out[f"{mode}_recall"] = avg_key(modes[mode], "recall")
        out[f"{mode}_fp"] = avg_key(modes[mode], "fp")
        out[f"{mode}_seen_after"] = avg_key(modes[mode], "seen_after")

        # swap: install word A's binding into B, score on B's query
        swaps = []
        items = installed[mode]
        for i, (wb, _mb, _eb, _tb) in enumerate(items):
            wa, ma, ea, ta_a = items[(i + 1) % len(items)]
            E3 = emb_blind.copy()
            m3 = copy.deepcopy(model)
            ta3 = None if base_ta is None else base_ta.copy()
            if arm == "flat_untied":
                m3.out.weight.data[wb] = ma.out.weight.data[wa].clone()
                m3.out.bias.data[wb] = ma.out.bias.data[wa].clone()
            elif arm == "lattice_A":
                assert ta3 is not None and ta_a is not None
                ta3[wb] = ta_a[wa]
                E3[wb] = ea[wa]
            else:
                E3[wb] = ea[wa]
            qb = packs[i]["query"]
            lg = forward_logits(arm, m3, E3, qb, device, temp, codebook, ta3)
            swaps.append(recall_on_word(lg, qb[:, 1:], wb))
        out[f"{mode}_swap"] = float(np.mean(swaps)) if swaps else float("nan")

        # multi-word simultaneous install
        E4 = emb_blind.copy()
        m4 = copy.deepcopy(model)
        ta4 = None if base_ta is None else base_ta.copy()
        for w, mw, ew, tw in items:
            if arm == "flat_untied":
                m4.out.weight.data[w] = mw.out.weight.data[w].clone()
                m4.out.bias.data[w] = mw.out.bias.data[w].clone()
            elif arm == "lattice_A":
                assert ta4 is not None and tw is not None
                ta4[w] = tw[w]
                E4[w] = ew[w]
            else:
                E4[w] = ew[w]
        multi = []
        for i, (w, _, _, _) in enumerate(items):
            q = packs[i]["query"]
            lg = forward_logits(arm, m4, E4, q, device, temp, codebook, ta4)
            multi.append(recall_on_word(lg, q[:, 1:], w))
        lg_c = forward_logits(arm, m4, E4, clean_probe, device, temp, codebook, ta4)
        out[f"{mode}_multi_recall"] = float(np.mean(multi)) if multi else float("nan")
        out[f"{mode}_multi_seen_after"] = seen_acc(lg_c, clean_probe[:, 1:])
        out[f"{mode}_multi_fp_mean"] = float(
            np.mean([fp_rate(lg_c, w) for w, _, _, _ in items])
        )

        check = {
            "recall": out[f"{mode}_recall"],
            "fp": out[f"{mode}_fp"],
            "swap": out[f"{mode}_swap"],
            "multi_recall": out[f"{mode}_multi_recall"],
            "seen_before": seen_before,
            "seen_after": out[f"{mode}_seen_after"],
        }
        out[f"{mode}_pass"] = bool(passes_strict(check))

    out["any_pass"] = bool(
        out["sgd_define_pass"] or out["sgd_wiki_pass"] or out["proto_wiki_pass"]
    )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--glove", default=str(root / "data" / "glove" / "glove.6B.50d.txt"))
    ap.add_argument("--wikitext-dir", default=str(root / "data" / "wikitext-2-raw"))
    ap.add_argument("--max-vocab", type=int, default=2000)
    ap.add_argument("--glove-max", type=int, default=40000)
    ap.add_argument("--min-freq", type=int, default=5)
    ap.add_argument("--seq-len", type=int, default=32)
    ap.add_argument("--stride", type=int, default=16)
    ap.add_argument("--max-windows", type=int, default=6000)
    ap.add_argument("--holdout-frac", type=float, default=0.05)
    ap.add_argument("--n-acquire", type=int, default=30)
    ap.add_argument("--support-k", type=int, default=8)
    ap.add_argument("--query-q", type=int, default=16)
    ap.add_argument("--adapt-steps", type=int, default=80)
    ap.add_argument("--adapt-lr", type=float, default=5e-2)
    ap.add_argument("--pretrain-epochs", type=int, default=30)
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument("--temp", type=float, default=0.3)
    ap.add_argument("--ce-weight", type=float, default=0.25)
    ap.add_argument(
        "--arms",
        nargs="+",
        default=["flat_untied", "tied_ce", "raw_dist", "lattice_A"],
    )
    ap.add_argument("--fixed-cs", default="512,8")
    ap.add_argument("--clean-probe", type=int, default=400)
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_phase2_fixed.json"),
    )
    args = ap.parse_args()

    glove_path = Path(args.glove)
    wt = Path(args.wikitext_dir)
    if not glove_path.exists():
        raise SystemExit("Run phase1_download_glove.py")
    if not (wt / "wiki.train.raw").exists():
        raise SystemExit("Run phase2_download_wikitext.py")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"PHASE2 FIXED device={device} arms={args.arms}", flush=True)
    t0 = time.time()

    g_words, g_emb = load_glove(glove_path, args.glove_max)
    train_toks = read_wikitext(wt / "wiki.train.raw")
    valid_toks = read_wikitext(wt / "wiki.valid.raw") if (wt / "wiki.valid.raw").exists() else []
    words, emb_oracle, stoi = build_vocab_glove(
        train_toks, g_words, g_emb, args.max_vocab, args.min_freq
    )
    print(f"vocab={len(words)}", flush=True)

    a, b = args.fixed_cs.split(",")
    fixed_cs = (int(a), int(b))

    all_runs: list[dict[str, Any]] = []
    for seed in range(args.n_seeds):
        holdout = choose_type_holdout(len(words), args.holdout_frac, seed)
        rng = np.random.default_rng(seed + 3)
        acquire_words = [
            int(x)
            for x in rng.choice(
                sorted(holdout), size=min(args.n_acquire, len(holdout)), replace=False
            )
        ]
        # Blind BEFORE codebook fit (no oracle holdout geometry in L)
        emb_blind, _ = blind_holdout_rows(emb_oracle, holdout, seed=seed + 7)
        cb, meta = fit_codebook_grid(
            emb_blind, seed=seed, grid=[fixed_cs], pick="coverage", fixed_cs=fixed_cs
        )
        print(
            f"seed {seed}: holdout={len(holdout)} acquire={len(acquire_words)} "
            f"codebook C={meta['chosen_C']} S={meta['chosen_S']} cov={meta['coverage']:.3f}",
            flush=True,
        )

        stream = train_toks + valid_toks
        seq, text_meta = tokens_to_windows(
            stream, stoi, args.seq_len, args.stride, args.max_windows, seed=seed + 21
        )
        pretrain_seq = filter_windows_without(seq, holdout)
        # clean probe: pretrain windows only (never contain acquire types)
        prng = np.random.default_rng(seed + 55)
        if len(pretrain_seq) > args.clean_probe:
            clean_probe = pretrain_seq[
                prng.choice(len(pretrain_seq), size=args.clean_probe, replace=False)
            ]
        else:
            clean_probe = pretrain_seq
        print(
            f"  windows={len(seq)} pretrain={len(pretrain_seq)} bigram={text_meta['bigram_acc']:.3f}",
            flush=True,
        )

        for arm in args.arms:
            print(f"  pretrain {arm}…", flush=True)
            _reset_peak_mem(device)
            t1 = time.perf_counter()
            model = pretrain_arm(
                arm,
                emb_blind,
                pretrain_seq,
                device,
                args.pretrain_epochs,
                seed,
                args.temp,
                args.ce_weight,
                cb if arm == "lattice_A" else None,
            )
            pretrain_s = time.perf_counter() - t1
            mem = _peak_mem_mb(device)
            row = run_arm(
                arm,
                model,
                emb_blind,
                acquire_words,
                words,
                stoi,
                seq,
                clean_probe,
                device,
                args.temp,
                args.support_k,
                args.query_q,
                args.adapt_steps,
                args.adapt_lr,
                args.seq_len,
                cb if arm == "lattice_A" else None,
                np.random.default_rng(seed + 99),
            )
            row.update(
                {
                    "seed": seed,
                    "pretrain_seconds": pretrain_s,
                    "peak_alloc_mb": mem["peak_alloc_mb"],
                    "catalog_coverage": meta["coverage"],
                }
            )
            print(
                f"→ s{seed}/{arm:12s} "
                f"sgd_def r={row.get('sgd_define_recall', float('nan')):.3f} "
                f"fp={row.get('sgd_define_fp', float('nan')):.3f} "
                f"swap={row.get('sgd_define_swap', float('nan')):.3f} "
                f"multi={row.get('sgd_define_multi_recall', float('nan')):.3f} "
                f"pass={row.get('sgd_define_pass')} | "
                f"proto_wiki r={row.get('proto_wiki_recall', float('nan')):.3f} "
                f"fp={row.get('proto_wiki_fp', float('nan')):.3f} "
                f"pass={row.get('proto_wiki_pass')}",
                flush=True,
            )
            all_runs.append(row)

    by: dict[str, list] = {}
    for r in all_runs:
        by.setdefault(r["arm"], []).append(r)

    metric_keys = [
        k
        for k in all_runs[0].keys()
        if k
        not in (
            "arm",
            "seed",
            "error",
            "sgd_define_pass",
            "sgd_wiki_pass",
            "proto_wiki_pass",
            "any_pass",
        )
        and isinstance(all_runs[0][k], (int, float))
    ]
    summary = {
        a: {
            m: mean_ci_95([float(x[m]) for x in rs if x.get(m) == x.get(m)])
            for m in metric_keys
            if any(x.get(m) == x.get(m) for x in rs)
        }
        for a, rs in sorted(by.items())
    }

    # Verdict from per-run pass flags (any seed)
    arm_pass = {
        a: any(bool(r.get("any_pass")) for r in rs) for a, rs in by.items()
    }
    lattice_ok = bool(arm_pass.get("lattice_A"))
    any_ok = any(arm_pass.values())
    if not any_ok:
        overall = "P25_NO_ACQUIRE"
    elif lattice_ok:
        overall = "P25_IDEAS_OK"
    else:
        overall = "P25_ACQUIRE_OK"

    verd = {
        "overall": overall,
        "arm_pass": arm_pass,
        "strict_rule": {
            "recall>=0.2": True,
            "fp<=0.05": True,
            "swap<=recall-0.1": True,
            "multi>=0.5*recall": True,
            "seen_after>=seen_before-0.05": True,
        },
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "title": "Phase 2.5 fixed acquisition (post-audit)",
                "config": vars(args) | {"device": str(device)},
                "verdict": verd,
                "summary": summary,
                "runs": all_runs,
                "elapsed_seconds": time.time() - t0,
            },
            indent=2,
            default=str,
        )
    )
    print("\n=== VERDICT ===")
    print(json.dumps(verd, indent=2))
    print("=== means (key) ===")
    for a, e in summary.items():
        def g(k: str) -> str:
            return f"{e[k]['mean']:.3f}" if k in e else "nan"

        print(
            f"{a:12s} seen0={g('seen_before')} | "
            f"sgd_def r/fp/swap/multi={g('sgd_define_recall')}/{g('sgd_define_fp')}/"
            f"{g('sgd_define_swap')}/{g('sgd_define_multi_recall')} | "
            f"proto_wiki r/fp/swap/multi={g('proto_wiki_recall')}/{g('proto_wiki_fp')}/"
            f"{g('proto_wiki_swap')}/{g('proto_wiki_multi_recall')}"
        )
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
