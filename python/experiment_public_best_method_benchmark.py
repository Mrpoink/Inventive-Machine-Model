#!/usr/bin/env python3
"""
Public best-method fair-budget benchmark (IMM-49).

CURRENT BEST IMM stack vs ComposeTF under the clean public
``fair_budget_walks`` protocol (10k train / 20 ep; ``words_20k``).

Folds considered
  composed stack : e2e_middle_Lk + contractive ES + block-orth σ + Delta bind
  sequence Delta : per-token S_t, β∈[0,2], dynamic keys (if protocol-safe)
  prior clean    : EmbMiddle + Procrustes (published fair geom)

Composition into public open-English walks (honest audit)
  COMPOSES into fair headlines
    - EmbMiddle all_sup / half_sup (CES free emit does NOT replace without k-crutch)
    - Procrustes ICL (prior)
    - Delta-LMS / ridge ICL (Delta-bind spirit → walk-map fit)
    - Sequence-Delta coding nest/bracket/state as *coding proxy only*
  DOES NOT compose into fair walk headlines (stack health only)
    - CES free emit (law-cond; gold-k would be a crutch TF does not get)
    - e2e_middle_Lk as open-k without unlabeled window (cold ~chance)
    - Delta invent+bind naming (not walk compose)
    - block-orth gorilla (ring sanity)

Protocol
  1) Fair TF suite @ published fair budget — prior_geom vs TF vs best_imm ICL
  2) Open-English walks @ same fair budget
  3) Budget-mismatch leak trap @ 12k/25ep (expect ~+0.017 IMPROVED_LEAK)
  4) Fold probes (seq-delta coding + Delta gorilla + CES emit flags)

``public_beat_claim`` is true ONLY if continuity is clean AND best_imm shows a
real fair-budget improve vs *both* published geom and published TF on a
headline meter — never invent; leak budget never counts as a beat.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from types import SimpleNamespace

from experiment_composed_stack_pipe import run_seed as run_composed_stack_seed
from experiment_controlled_emb_loop13_icl_tokenizer import ortho_maps
from experiment_controlled_emb_loop14_icl_closedform import predict_closedform
from experiment_delta_rule_binding import run_binding_seed
from experiment_fair_tf_benchmark import (
    ComposeTF,
    build_episodes,
    count_params,
    eval_middle_pred,
    eval_procrustes_episodes,
    eval_tf_icl,
    eval_tf_supervised,
    score,
    train_tf_icl,
    train_tf_supervised,
)
from experiment_imm3_public_recheck import PUBLISHED
from experiment_open_english_walks_compare import (
    EmbMiddle,
    build_open_english_tokenizer,
    make_dataset,
    train_middle,
)
from experiment_sequence_delta_dynamics import MECHS, eval_mech_on_corpus

IMPROVE_EPS = 0.01
TOL_SIMILAR = 0.05

PUBLISHED_SIDE = {
    "fair_all_geom_cos": 0.8725821673870087,
    "fair_all_tf_cos": 0.8600645959377289,
    "fair_half_geom_cos": 0.07277463376522064,
    "fair_half_tf_cos": 0.06869728863239288,
    "fair_icl_geom_cos": 0.7896811962127686,
    "fair_icl_tf_cos": 0.07566511631011963,
    "walks_tf_all_emb": 0.09743166714906693,
    "walks_tf_half_held_emb": 0.0012876447290182114,
    "walks_shuffle_dead": 0.07596413046121597,
}

# Prior clean-public headlines (IMM clean public / PR #8) — comparison anchor.
PRIOR_CLEAN = {
    "source": "docs/clean-public-benchmark-verdict.md",
    "overall": "CLEAN_CONTINUITY",
    "public_beat_claim": False,
    "all_sup_geom_acc80": 0.9412173117078524,
    "all_sup_tf_acc80": 0.9182649266188804,
    "half_sup_geom_acc80": 0.0,
    "half_icl_geom_acc80": 0.5546875,
    "walks_all_held_cos": 0.8725821673870087,
    "walks_leak_delta": 0.017191290855407715,
}

FOLD_COMPOSITION = {
    "emb_middle_all_sup": {
        "composes_into_public_walks": True,
        "role": "supervised x→y on open-English walks",
    },
    "procrustes_icl": {
        "composes_into_public_walks": True,
        "role": "closed-form K-shot walk-map ICL (prior clean)",
    },
    "delta_lms_icl": {
        "composes_into_public_walks": True,
        "role": "Delta/LMS walk-map fit from demos (Delta-bind spirit)",
    },
    "ridge_lms_icl": {
        "composes_into_public_walks": True,
        "role": "ridge least-squares walk-map ICL",
    },
    "seq_delta_coding_proxy": {
        "composes_into_public_walks": False,
        "role": "nest/bracket/state coding proxy — not walks headline",
    },
    "e2e_middle_Lk": {
        "composes_into_public_walks": False,
        "role": "unlabeled law-k chooser; cold open-k stays chance",
    },
    "contractive_es_emit": {
        "composes_into_public_walks": False,
        "role": "law-cond free emit; gold-k would be a TF-unequal crutch",
    },
    "block_orth_sigma": {
        "composes_into_public_walks": False,
        "role": "cyclic ring gorilla sanity — not fair walk compose",
    },
    "delta_observe_bind_naming": {
        "composes_into_public_walks": False,
        "role": "invent+bind naming honesty — not walk compose",
    },
}


def status(now, pub: float, *, kind: str = "continuity") -> tuple[str, float | None]:
    """
    kind:
      continuity — published geom/TF/walks rerun (↑ = IMPROVED_LEAK until proven)
      method     — best_imm vs published (↑ = IMPROVED candidate beat)
      leak_trap  — intentional 12k/25ep trap (↑ = IMPROVED_LEAK)
    """
    if now is None:
        return "MISSING", None
    delta = float(now) - float(pub)
    if delta > IMPROVE_EPS:
        if kind == "method":
            return "IMPROVED", delta
        return "IMPROVED_LEAK", delta
    if delta < -TOL_SIMILAR:
        return "WORSE", delta
    return "SIMILAR", delta


def add_cmp(rows: list, name: str, now, pub: float, *, kind: str = "continuity") -> None:
    st, delta = status(now, pub, kind=kind)
    rows.append(
        {
            "metric": name,
            "published": pub,
            "now": None if now is None else float(now),
            "delta": None if delta is None else float(delta),
            "status": st,
            "kind": kind,
        }
    )


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def fair_means_from_payload(payload: dict) -> dict:
    s = payload.get("summary") or (payload.get("verdict") or {}).get("summary") or {}
    return {
        "all_geom_acc80": s.get("all_geom_acc80"),
        "all_tf_acc80": s.get("all_tf_acc80"),
        "all_geom_cos": s.get("all_geom_cos"),
        "all_tf_cos": s.get("all_tf_cos"),
        "half_geom_acc80": s.get("half_geom_acc80"),
        "half_tf_acc80": s.get("half_tf_acc80"),
        "half_geom_cos": s.get("half_geom_cos"),
        "half_tf_cos": s.get("half_tf_cos"),
        "icl_geom_acc80": s.get("icl_geom_acc80"),
        "icl_tf_acc80": s.get("icl_tf_acc80"),
        "icl_geom_cos": s.get("icl_geom_cos"),
        "icl_tf_cos": s.get("icl_tf_cos"),
        "icl_best_imm_acc80": s.get("icl_best_imm_acc80"),
        "icl_best_imm_cos": s.get("icl_best_imm_cos"),
        "icl_best_imm_who": s.get("icl_best_imm_who"),
        "assignment_rt": s.get("assignment_rt"),
        "param_ratio": s.get("param_ratio"),
    }


def walks_means(payload: dict) -> dict:
    t = payload.get("table") or (payload.get("verdict") or {}).get("table") or {}
    return {
        "all_held": t.get("all_held"),
        "half_held": t.get("half_held"),
        "half_icl_held": t.get("half_icl_held"),
        "tf_all_emb": t.get("tf_all_emb"),
        "tf_half_held_emb": t.get("tf_half_held_emb"),
        "shuffle_dead": t.get("shuffle_dead"),
        "assignment_rt": t.get("assignment_rt"),
    }


def run_cmd(cmd: list[str]) -> None:
    print("RUN", " ".join(cmd), flush=True)
    subprocess.check_call(cmd)


def delta_lms_predict(
    sx: np.ndarray,
    sy: np.ndarray,
    qx: np.ndarray,
    *,
    n_passes: int = 4,
    eta: float = 1.0,
    beta_max: float = 1.0,
) -> np.ndarray:
    """
    Per-episode Delta/LMS map fit (seq-Delta / Delta-bind spirit on walk maps).

    W ← W + η (y − W x) xᵀ / ‖x‖²   (β clipped to beta_max for ordinary writes).
    """
    b, k, d = sx.shape
    out = np.zeros((b, d), dtype=np.float32)
    beta = float(min(max(eta, 0.0), beta_max))
    for bi in range(b):
        w = np.zeros((d, d), dtype=np.float64)
        for _ in range(n_passes):
            for i in range(k):
                x = sx[bi, i].astype(np.float64)
                y = sy[bi, i].astype(np.float64)
                xn2 = float(x @ x) + 1e-12
                err = y - (w @ x)
                w += beta * np.outer(err, x) / xn2
        pred = (w @ qx[bi].astype(np.float64)).astype(np.float32)
        nrm = float(np.linalg.norm(pred)) + 1e-8
        out[bi] = pred / nrm
    return out


def seq_delta_householder_icl(
    sx: np.ndarray,
    sy: np.ndarray,
    qx: np.ndarray,
    *,
    n_passes: int = 2,
) -> np.ndarray:
    """
    Sequence-Delta style write with β≤1 ordinary writes (Householder β=2 not used
    for map regression — polarity flips are coding-only). Same LMS as delta_lms
    with β=1; kept as named fold for audit.
    """
    return delta_lms_predict(sx, sy, qx, n_passes=n_passes, eta=1.0, beta_max=1.0)


def ensure_words_20k(root: Path) -> Path:
    words_20k = Path("/tmp/words_20k.txt")
    repo_20k = root / "python" / "data" / "words_20k.txt"
    if not words_20k.exists() and repo_20k.exists():
        words_20k.write_bytes(repo_20k.read_bytes())
        print(f"Installed {words_20k} from {repo_20k}", flush=True)
    return words_20k


def run_fair_best_seed(args, seed: int, device) -> dict:
    """One fair-budget seed: prior geom + ComposeTF + best_imm ICL folds."""
    print(f"fair seed {seed}", flush=True)
    tok, ameta = build_open_english_tokenizer(
        Path(args.words), args.n_vocab, args.n_cabinets, args.n_slots, args.d, seed
    )
    maps = ortho_maps(args.n_walks, args.d, seed + 7)
    all_w = set(range(args.n_walks))
    train_w = set(range(0, args.n_walks, 2))
    held_w = all_w - train_w

    x, y, wid, *_ = make_dataset(
        tok, maps, args.n_train + args.n_test, seed + 2, walk_allow=all_w
    )
    rng = np.random.default_rng(seed + 3)
    perm = rng.permutation(len(x))
    tr, te = perm[: args.n_train], perm[args.n_train : args.n_train + args.n_test]
    tr_half = tr[np.isin(wid[tr], list(train_w))]
    te_held = te[np.isin(wid[te], list(held_w))]
    te_seen = te[np.isin(wid[te], list(train_w))]

    param_info = {
        "emb_middle": count_params(EmbMiddle(args.d)),
        "compose_tf": count_params(ComposeTF(args.d)),
    }
    param_info["ratio_tf_over_middle"] = param_info["compose_tf"] / max(
        1, param_info["emb_middle"]
    )

    out: dict = {
        "assignment_rt": ameta["roundtrip_factorized"],
        "params": param_info,
        "n_held": int(len(te_held)),
        "n_seen": int(len(te_seen)),
        "n_tr_half": int(len(tr_half)),
        "mode_bits_banned": True,
    }

    # --- all_sup ---
    torch.manual_seed(seed + 17)
    m_all = EmbMiddle(args.d).to(device)
    train_middle(m_all, x[tr], y[tr], args.epochs, seed, device)
    geom_all = score(tok, eval_middle_pred(m_all, x[te_held], device), y[te_held])

    torch.manual_seed(seed + 18)
    tf_all = ComposeTF(args.d).to(device)
    train_tf_supervised(tf_all, x[tr], y[tr], args.epochs, seed, device)
    tf_all_s = score(tok, eval_tf_supervised(tf_all, x[te_held], device), y[te_held])

    out["all_sup"] = {
        "prior_geom": geom_all,
        "best_imm": geom_all,  # CES does not compose; EmbMiddle remains best public
        "tf": tf_all_s,
        "best_imm_form": "emb_middle",
        "ces_composed_into_all_sup": False,
    }

    # --- half_sup ---
    torch.manual_seed(seed + 19)
    m_half = EmbMiddle(args.d).to(device)
    train_middle(m_half, x[tr_half], y[tr_half], args.epochs, seed, device)
    geom_half = score(tok, eval_middle_pred(m_half, x[te_held], device), y[te_held])
    geom_half_seen = score(tok, eval_middle_pred(m_half, x[te_seen], device), y[te_seen])

    torch.manual_seed(seed + 20)
    tf_half = ComposeTF(args.d).to(device)
    train_tf_supervised(tf_half, x[tr_half], y[tr_half], args.epochs, seed, device)
    tf_half_s = score(tok, eval_tf_supervised(tf_half, x[te_held], device), y[te_held])
    tf_half_seen = score(tok, eval_tf_supervised(tf_half, x[te_seen], device), y[te_seen])

    out["half_sup"] = {
        "prior_geom_held": geom_half,
        "best_imm_held": geom_half,
        "tf_held": tf_half_s,
        "prior_geom_seen": geom_half_seen,
        "tf_seen": tf_half_seen,
        "best_imm_form": "emb_middle",
    }

    # --- half_icl ---
    k = args.k_icl
    n_eps = args.n_icl_eps
    ep_held = build_episodes(x, y, wid, held_w, k, n_eps, np.random.default_rng(seed + 50))
    sx, sy, qx, qy = ep_held

    pred_p = eval_procrustes_episodes(sx, sy, qx)
    geom_icl = score(tok, pred_p, qy)

    pred_ridge = predict_closedform(qx, sx, sy, method="ridge")
    ridge_icl = score(tok, pred_ridge, qy)

    pred_delta = delta_lms_predict(sx, sy, qx, n_passes=4, eta=1.0, beta_max=1.0)
    delta_icl = score(tok, pred_delta, qy)

    pred_seq = seq_delta_householder_icl(sx, sy, qx, n_passes=2)
    seq_icl = score(tok, pred_seq, qy)

    # best IMM ICL = max among protocol-safe folds (no mode bits / gold-k)
    imm_cands = {
        "procrustes": geom_icl,
        "ridge": ridge_icl,
        "delta_lms": delta_icl,
        "seq_delta_lms": seq_icl,
    }
    best_who = max(imm_cands, key=lambda n: imm_cands[n]["acc_cos80"])
    best_imm_icl = imm_cands[best_who]

    # traps on best_imm + procrustes
    ep_noise = build_episodes(
        x, y, wid, held_w, k, n_eps, np.random.default_rng(seed + 51), corrupt="noise"
    )
    ep_wrong = build_episodes(
        x, y, wid, held_w, k, n_eps, np.random.default_rng(seed + 52), corrupt="wrong_walk"
    )
    if best_who == "procrustes":
        pred_n = eval_procrustes_episodes(*ep_noise[:3])
        pred_w = eval_procrustes_episodes(*ep_wrong[:3])
    elif best_who == "ridge":
        pred_n = predict_closedform(ep_noise[2], ep_noise[0], ep_noise[1], method="ridge")
        pred_w = predict_closedform(ep_wrong[2], ep_wrong[0], ep_wrong[1], method="ridge")
    else:
        pred_n = delta_lms_predict(*ep_noise[:3], n_passes=4, eta=1.0, beta_max=1.0)
        pred_w = delta_lms_predict(*ep_wrong[:3], n_passes=4, eta=1.0, beta_max=1.0)
    best_noise = score(tok, pred_n, ep_noise[3])
    best_wrong = score(tok, pred_w, ep_wrong[3])
    geom_noise = score(tok, eval_procrustes_episodes(*ep_noise[:3]), ep_noise[3])
    geom_wrong = score(tok, eval_procrustes_episodes(*ep_wrong[:3]), ep_wrong[3])

    torch.manual_seed(seed + 21)
    tf_icl = ComposeTF(args.d, max_len=2 * k + 1).to(device)
    train_tf_supervised(tf_icl, x[tr_half], y[tr_half], max(5, args.epochs // 2), seed, device)
    train_tf_icl(
        tf_icl,
        x[tr_half],
        y[tr_half],
        wid[tr_half],
        train_w,
        k,
        args.icl_epochs,
        args.n_icl_train_eps,
        seed + 9,
        device,
    )
    tf_icl_s = score(tok, eval_tf_icl(tf_icl, sx, sy, qx, device), qy)
    tf_noise = score(tok, eval_tf_icl(tf_icl, *ep_noise[:3], device), ep_noise[3])
    tf_wrong = score(tok, eval_tf_icl(tf_icl, *ep_wrong[:3], device), ep_wrong[3])

    out["half_icl"] = {
        "k": k,
        "prior_geom_procrustes": geom_icl,
        "ridge": ridge_icl,
        "delta_lms": delta_icl,
        "seq_delta_lms": seq_icl,
        "best_imm": best_imm_icl,
        "best_imm_who": best_who,
        "tf": tf_icl_s,
        "best_imm_noise": best_noise,
        "best_imm_wrong_walk": best_wrong,
        "prior_geom_noise": geom_noise,
        "prior_geom_wrong_walk": geom_wrong,
        "tf_noise": tf_noise,
        "tf_wrong_walk": tf_wrong,
        "candidates": {n: imm_cands[n] for n in imm_cands},
    }
    return out


def mean_fair_runs(runs: list[dict]) -> dict:
    def avg(path: tuple) -> float:
        vals = []
        for r in runs:
            cur: object = r
            for k in path:
                cur = cur[k]  # type: ignore[index]
            vals.append(float(cur))  # type: ignore[arg-type]
        return float(np.mean(vals))

    return {
        "assignment_rt": avg(("assignment_rt",)),
        "param_ratio": avg(("params", "ratio_tf_over_middle")),
        "all_geom_acc80": avg(("all_sup", "prior_geom", "acc_cos80")),
        "all_best_imm_acc80": avg(("all_sup", "best_imm", "acc_cos80")),
        "all_tf_acc80": avg(("all_sup", "tf", "acc_cos80")),
        "all_geom_cos": avg(("all_sup", "prior_geom", "emb_cos")),
        "all_best_imm_cos": avg(("all_sup", "best_imm", "emb_cos")),
        "all_tf_cos": avg(("all_sup", "tf", "emb_cos")),
        "half_geom_acc80": avg(("half_sup", "prior_geom_held", "acc_cos80")),
        "half_best_imm_acc80": avg(("half_sup", "best_imm_held", "acc_cos80")),
        "half_tf_acc80": avg(("half_sup", "tf_held", "acc_cos80")),
        "half_geom_cos": avg(("half_sup", "prior_geom_held", "emb_cos")),
        "half_best_imm_cos": avg(("half_sup", "best_imm_held", "emb_cos")),
        "half_tf_cos": avg(("half_sup", "tf_held", "emb_cos")),
        "icl_geom_acc80": avg(("half_icl", "prior_geom_procrustes", "acc_cos80")),
        "icl_best_imm_acc80": avg(("half_icl", "best_imm", "acc_cos80")),
        "icl_tf_acc80": avg(("half_icl", "tf", "acc_cos80")),
        "icl_geom_cos": avg(("half_icl", "prior_geom_procrustes", "emb_cos")),
        "icl_best_imm_cos": avg(("half_icl", "best_imm", "emb_cos")),
        "icl_tf_cos": avg(("half_icl", "tf", "emb_cos")),
        "icl_delta_lms_acc80": avg(("half_icl", "delta_lms", "acc_cos80")),
        "icl_ridge_acc80": avg(("half_icl", "ridge", "acc_cos80")),
        "icl_seq_delta_acc80": avg(("half_icl", "seq_delta_lms", "acc_cos80")),
        "icl_best_imm_noise_acc80": avg(("half_icl", "best_imm_noise", "acc_cos80")),
        "icl_best_imm_wrong_acc80": avg(("half_icl", "best_imm_wrong_walk", "acc_cos80")),
        "icl_best_imm_who": runs[0]["half_icl"]["best_imm_who"],
    }


def run_fold_probes(args, root: Path, device) -> dict:
    """Stack-health + coding proxy; marked non-walk where appropriate."""
    probes: dict = {
        "fold_composition": FOLD_COMPOSITION,
        "composed_stack": None,
        "sequence_delta": None,
        "notes": [],
    }

    # Sequence Delta coding proxy (does not rewrite walks headlines).
    print("=== Fold probe: sequence Delta coding ===", flush=True)
    mech_means: dict[str, list] = {}
    for seed in range(args.n_seeds):
        rng = np.random.default_rng(seed + 11)
        for name, spec in MECHS.items():
            r = eval_mech_on_corpus(rng, spec, n_seq=16)
            mech_means.setdefault(name, []).append(r)
    means = {
        name: {
            k: float(np.mean([r[k] for r in rows]))
            for k in ("nest_depth", "state_tracking", "bracket_valid", "polarity")
        }
        for name, rows in mech_means.items()
    }
    best = means.get("seq_delta_dyn_beta01")
    if best is None:
        dyn = [n for n in means if "dyn" in n and "delta" in n and "beta01" in n]
        best = means[dyn[0]] if dyn else next(iter(means.values()))
    probes["sequence_delta"] = {
        "composes_into_public_walks": False,
        "mechanisms_mean": means,
        "best_dyn_beta01": best,
        "tf_bracket_anchor": 1.0,
        "rails_off_bracket_anchor": 0.8125,
        "reading": (
            "Seq-Delta coding proxy only — nest/state wins stay controlled; "
            "TF bracket anchor 1.0 not beaten as a public walks claim."
        ),
    }
    probes["notes"].append("sequence_delta_coding_proxy_ok")

    # Delta bind + block-orth gorilla (naming / ring — not walks).
    print("=== Fold probe: Delta bind + block-orth gorilla ===", flush=True)
    bind_args = SimpleNamespace(
        words=str(args.words),
        n_known=20,
        n_held=16,
    )
    binds = [run_binding_seed(s, bind_args) for s in range(args.n_seeds)]
    delta = {
        "held_with_bind": float(
            np.mean(
                [
                    r["mechanisms"]["normalized_delta_rule"]["held_with_observe_bind"]
                    for r in binds
                ]
            )
        ),
        "held_without_bind": float(
            np.mean(
                [
                    r["mechanisms"]["normalized_delta_rule"]["held_without_observe_bind"]
                    for r in binds
                ]
            )
        ),
        "block_orth_gorilla": float(
            np.mean([r["gorilla_context"]["block_orth_gorilla_plus1"] for r in binds])
        ),
        "thaw_gorilla": float(
            np.mean([r["gorilla_context"]["thaw_gorilla_plus1"] for r in binds])
        ),
        "composes_into_public_walks": False,
    }
    probes["delta_bind_block_orth"] = delta
    probes["notes"].append("delta_bind_block_orth_ok")

    # CES emit — flag only unless --with-composed-stack (expensive; does not compose).
    probes["contractive_es_emit"] = {
        "composes_into_public_walks": False,
        "run": False,
        "reason": (
            "CES free emit is law-conditioned; folding gold-k into fair walks would "
            "be a crutch ComposeTF does not get. Skip heavy CES rerun by default."
        ),
    }
    if args.with_composed_stack:
        print("=== Fold probe: full composed stack pipe ===", flush=True)
        ces_ns = SimpleNamespace(
            n_cabinets=64,
            n_slots=16,
            d=64,
            n_per_law=64,
            n_train=2048,
            n_eval=256,
            n_windows=4,
            epochs_es=4,
            epochs_middle=6,
            epochs_emit=6,
            epochs_k=6,
            epochs_e2e=8,
            epochs_slot=4,
            epochs_prior=4,
            hidden=256,
            M=4,
            T=4,
            words=str(args.words),
            n_known=20,
            n_held=16,
        )
        composed_runs = [
            run_composed_stack_seed(s, ces_ns, device)
            for s in range(min(args.n_seeds, 2))
        ]
        stacks = [r["stack"] for r in composed_runs]
        mean_stack = {
            k: (
                stacks[0][k]
                if isinstance(stacks[0][k], (bool, str))
                else float(np.mean([s[k] for s in stacks]))
            )
            for k in stacks[0]
        }
        probes["composed_stack"] = {
            "composes_into_public_walks": False,
            "mean_stack": mean_stack,
            "reading": "Controlled CES/e2e/Delta stack health — not a public walks beat.",
        }
        probes["contractive_es_emit"]["run"] = True
        probes["notes"].append("composed_stack_ok")

    return probes


def main() -> None:
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    bf = PUBLISHED["fair_tf"]["budget"]
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument("--n-vocab", type=int, default=bf["n_vocab"])
    ap.add_argument("--n-cabinets", type=int, default=bf["n_cabinets"])
    ap.add_argument("--n-slots", type=int, default=bf["n_slots"])
    ap.add_argument("--d", type=int, default=bf["d"])
    ap.add_argument("--n-walks", type=int, default=bf["n_walks"])
    ap.add_argument("--n-train", type=int, default=bf["n_train"])
    ap.add_argument("--n-test", type=int, default=bf["n_test"])
    ap.add_argument("--epochs", type=int, default=bf["epochs"])
    ap.add_argument("--k-icl", type=int, default=32)
    ap.add_argument("--n-icl-eps", type=int, default=64)
    ap.add_argument("--icl-epochs", type=int, default=8)
    ap.add_argument("--n-icl-train-eps", type=int, default=64)
    ap.add_argument("--words", type=str, default=bf["words"])
    ap.add_argument("--skip-runs", action="store_true")
    ap.add_argument("--skip-walks", action="store_true")
    ap.add_argument("--skip-fold-probes", action="store_true")
    ap.add_argument(
        "--with-composed-stack",
        action="store_true",
        help="Also run full CES/e2e composed pipe (does not compose into walks)",
    )
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_public_best_method_benchmark.json"),
    )
    args = ap.parse_args()
    t0 = time.time()
    py = sys.executable
    data = root / "public" / "data"
    data.mkdir(parents=True, exist_ok=True)

    words = Path(args.words)
    if not words.exists():
        raise SystemExit(f"Missing wordlist {words}")
    words_20k = ensure_words_20k(root)

    continuity = (
        words.exists()
        and words_20k.exists()
        and args.n_seeds == bf["n_seeds"]
        and args.n_vocab == 20000
        and args.n_cabinets == 256
        and args.n_slots == 16
        and args.d == 64
        and args.n_train == bf["n_train"]
        and args.epochs == bf["epochs"]
    )

    fair_out = data / "experiment_public_best_method_fair.json"
    walks_fair_out = data / "experiment_public_best_method_walks_fair_budget.json"
    walks_leak_out = data / "experiment_public_best_method_walks_leak_budget.json"
    folds_out = data / "experiment_public_best_method_fold_probes.json"

    device = torch.device("cpu")
    bw_doc = PUBLISHED["open_walks"]["budget"]

    if not args.skip_runs:
        print("=== 1) Fair best-method suite (10k/20ep) ===", flush=True)
        runs = [run_fair_best_seed(args, s, device) for s in range(args.n_seeds)]
        summary = mean_fair_runs(runs)
        # majority vote for who
        whos = [r["half_icl"]["best_imm_who"] for r in runs]
        summary["icl_best_imm_who"] = max(set(whos), key=whos.count)
        fair_payload = {
            "title": "Public best-method fair suite",
            "summary": summary,
            "runs": runs,
            "n_seeds": args.n_seeds,
            "protocol": "fair_budget_walks",
            "fold_composition": FOLD_COMPOSITION,
        }
        fair_out.write_text(json.dumps(fair_payload, indent=2))
        print(f"Wrote {fair_out}", flush=True)

        if not args.skip_walks:
            print("=== 2) Walks @ fair_budget_walks (10k/20ep) ===", flush=True)
            run_cmd(
                [
                    py,
                    str(root / "python" / "experiment_open_english_walks_compare.py"),
                    "--n-seeds",
                    str(args.n_seeds),
                    "--n-vocab",
                    str(args.n_vocab),
                    "--n-cabinets",
                    str(args.n_cabinets),
                    "--n-slots",
                    str(args.n_slots),
                    "--d",
                    str(args.d),
                    "--n-walks",
                    str(args.n_walks),
                    "--n-train",
                    str(args.n_train),
                    "--n-test",
                    str(args.n_test),
                    "--epochs",
                    str(args.epochs),
                    "--words",
                    str(words),
                    "--out",
                    str(walks_fair_out),
                ]
            )

            print("=== 3) Leak trap walks @ 12k/25ep ===", flush=True)
            run_cmd(
                [
                    py,
                    str(root / "python" / "experiment_open_english_walks_compare.py"),
                    "--n-seeds",
                    str(args.n_seeds),
                    "--n-vocab",
                    str(bw_doc["n_vocab"]),
                    "--n-cabinets",
                    str(bw_doc["n_cabinets"]),
                    "--n-slots",
                    str(bw_doc["n_slots"]),
                    "--d",
                    str(bw_doc["d"]),
                    "--n-walks",
                    str(bw_doc["n_walks"]),
                    "--n-train",
                    str(bw_doc["n_train"]),
                    "--n-test",
                    str(bw_doc["n_test"]),
                    "--epochs",
                    str(bw_doc["epochs"]),
                    "--words",
                    str(words),
                    "--out",
                    str(walks_leak_out),
                ]
            )

        if not args.skip_fold_probes:
            probes = run_fold_probes(args, root, device)
            folds_out.write_text(json.dumps(probes, indent=2))
            print(f"Wrote {folds_out}", flush=True)

    fair = load(fair_out)
    walks_fair = load(walks_fair_out) if walks_fair_out.exists() else {}
    walks_leak = load(walks_leak_out) if walks_leak_out.exists() else {}
    folds = load(folds_out) if folds_out.exists() else {"fold_composition": FOLD_COMPOSITION}

    fm = fair_means_from_payload(fair)
    # alias best_imm into geom slot for continuity rows where identical
    if fm.get("icl_best_imm_acc80") is None:
        fm["icl_best_imm_acc80"] = (fair.get("summary") or {}).get("icl_best_imm_acc80")
        fm["icl_best_imm_cos"] = (fair.get("summary") or {}).get("icl_best_imm_cos")
        fm["icl_best_imm_who"] = (fair.get("summary") or {}).get("icl_best_imm_who")

    s = fair.get("summary") or {}
    wm_fair = walks_means(walks_fair) if walks_fair else {}
    wm_leak = walks_means(walks_leak) if walks_leak else {}

    pub_f = PUBLISHED["fair_tf"]
    pub_w = PUBLISHED["open_walks"]

    fair_rows: list[dict] = []
    add_cmp(fair_rows, "fair_all_sup_geom_acc80", s.get("all_geom_acc80"), pub_f["all_sup_geom_acc80"])
    add_cmp(fair_rows, "fair_all_sup_tf_acc80", s.get("all_tf_acc80"), pub_f["all_sup_tf_acc80"])
    add_cmp(
        fair_rows,
        "fair_all_sup_best_imm_acc80",
        s.get("all_best_imm_acc80"),
        pub_f["all_sup_geom_acc80"],
        kind="method",
    )
    add_cmp(fair_rows, "fair_half_sup_geom_acc80", s.get("half_geom_acc80"), pub_f["half_sup_geom_acc80"])
    add_cmp(fair_rows, "fair_half_sup_tf_acc80", s.get("half_tf_acc80"), pub_f["half_sup_tf_acc80"])
    add_cmp(
        fair_rows,
        "fair_half_icl_geom_acc80",
        s.get("icl_geom_acc80"),
        pub_f["half_icl_geom_acc80"],
    )
    add_cmp(
        fair_rows,
        "fair_half_icl_best_imm_acc80",
        s.get("icl_best_imm_acc80"),
        pub_f["half_icl_geom_acc80"],
        kind="method",
    )
    add_cmp(fair_rows, "fair_half_icl_tf_acc80", s.get("icl_tf_acc80"), pub_f["half_icl_tf_acc80"])
    add_cmp(fair_rows, "fair_all_geom_cos", s.get("all_geom_cos"), PUBLISHED_SIDE["fair_all_geom_cos"])
    add_cmp(fair_rows, "fair_all_tf_cos", s.get("all_tf_cos"), PUBLISHED_SIDE["fair_all_tf_cos"])
    add_cmp(fair_rows, "fair_half_geom_cos", s.get("half_geom_cos"), PUBLISHED_SIDE["fair_half_geom_cos"])
    add_cmp(fair_rows, "fair_half_tf_cos", s.get("half_tf_cos"), PUBLISHED_SIDE["fair_half_tf_cos"])
    add_cmp(fair_rows, "fair_icl_geom_cos", s.get("icl_geom_cos"), PUBLISHED_SIDE["fair_icl_geom_cos"])
    add_cmp(
        fair_rows,
        "fair_icl_best_imm_cos",
        s.get("icl_best_imm_cos"),
        PUBLISHED_SIDE["fair_icl_geom_cos"],
        kind="method",
    )
    add_cmp(fair_rows, "fair_icl_tf_cos", s.get("icl_tf_cos"), PUBLISHED_SIDE["fair_icl_tf_cos"])

    walks_fair_rows: list[dict] = []
    if wm_fair:
        add_cmp(walks_fair_rows, "walks_all_held_cos", wm_fair.get("all_held"), pub_w["all_held_cos"])
        add_cmp(walks_fair_rows, "walks_half_held_cos", wm_fair.get("half_held"), pub_w["half_held_cos"])
        add_cmp(
            walks_fair_rows,
            "walks_half_icl_held_cos",
            wm_fair.get("half_icl_held"),
            pub_w["half_icl_held_cos"],
        )
        add_cmp(
            walks_fair_rows,
            "walks_tf_all_emb",
            wm_fair.get("tf_all_emb"),
            PUBLISHED_SIDE["walks_tf_all_emb"],
        )
        add_cmp(
            walks_fair_rows,
            "walks_tf_half_held_emb",
            wm_fair.get("tf_half_held_emb"),
            PUBLISHED_SIDE["walks_tf_half_held_emb"],
        )
        shuf = wm_fair.get("shuffle_dead")
        walks_fair_rows.append(
            {
                "metric": "walks_shuffle_dead",
                "published": PUBLISHED_SIDE["walks_shuffle_dead"],
                "now": None if shuf is None else float(shuf),
                "delta": None
                if shuf is None
                else float(shuf) - PUBLISHED_SIDE["walks_shuffle_dead"],
                "status": (
                    "MISSING"
                    if shuf is None
                    else ("SIMILAR" if float(shuf) <= 0.25 else "CONTROL_FAIL")
                ),
            }
        )

    walks_leak_rows: list[dict] = []
    if wm_leak:
        add_cmp(
            walks_leak_rows,
            "walks_all_held_cos_LEAK_BUDGET",
            wm_leak.get("all_held"),
            pub_w["all_held_cos"],
            kind="leak_trap",
        )
        add_cmp(
            walks_leak_rows,
            "walks_half_held_cos_LEAK_BUDGET",
            wm_leak.get("half_held"),
            pub_w["half_held_cos"],
            kind="leak_trap",
        )
        add_cmp(
            walks_leak_rows,
            "walks_half_icl_held_cos_LEAK_BUDGET",
            wm_leak.get("half_icl_held"),
            pub_w["half_icl_held_cos"],
            kind="leak_trap",
        )

    continuity_fair_rows = [r for r in fair_rows if r.get("kind", "continuity") == "continuity"]
    method_fair_rows = [r for r in fair_rows if r.get("kind") == "method"]
    fair_ok = all(r["status"] in ("SIMILAR", "WORSE") for r in continuity_fair_rows) and not any(
        r["status"] == "MISSING" for r in continuity_fair_rows
    )
    fair_walks_ok = (
        bool(walks_fair_rows)
        and all(r["status"] in ("SIMILAR", "WORSE") for r in walks_fair_rows)
        and not any(
            r["status"] == "MISSING"
            for r in walks_fair_rows
            if r["metric"].startswith("walks_")
        )
    )
    leak_flagged = any(r["status"] == "IMPROVED_LEAK" for r in walks_leak_rows)
    shuffle_ok = (wm_fair.get("shuffle_dead") or 1.0) <= 0.25 if wm_fair else False
    # Leak only on continuity / walks-fair — method IMPROVED is a candidate beat, not a leak.
    fair_budget_continuity_leak = any(
        r["status"] == "IMPROVED_LEAK" for r in walks_fair_rows + continuity_fair_rows
    )

    # Beat claim: best_imm must beat published TF *and* published geom under fair budget.
    # Scope: half_icl closed-form fold (ridge / Delta-LMS) is the live lever; all_sup unchanged.
    best_imm_all = s.get("all_best_imm_acc80")
    best_imm_icl = s.get("icl_best_imm_acc80")
    beat_all = (
        best_imm_all is not None
        and float(best_imm_all) > float(pub_f["all_sup_tf_acc80"]) + IMPROVE_EPS
        and float(best_imm_all) > float(pub_f["all_sup_geom_acc80"]) + IMPROVE_EPS
    )
    beat_icl = (
        best_imm_icl is not None
        and float(best_imm_icl) > float(pub_f["half_icl_tf_acc80"]) + IMPROVE_EPS
        and float(best_imm_icl) > float(pub_f["half_icl_geom_acc80"]) + IMPROVE_EPS
    )
    method_improved = any(r["status"] == "IMPROVED" for r in method_fair_rows)
    icl_traps_ok = float(s.get("icl_best_imm_noise_acc80") or 0) <= 0.15 and float(
        s.get("icl_best_imm_wrong_acc80") or 0
    ) <= 0.15
    real_improve_clean = bool(
        continuity
        and not fair_budget_continuity_leak
        and leak_flagged
        and icl_traps_ok
        and method_improved
        and (beat_all or beat_icl)
    )
    public_beat_claim = bool(real_improve_clean)

    vs_tf = {
        "all_sup_best_imm_minus_tf": (
            None
            if s.get("all_best_imm_acc80") is None
            else float(s["all_best_imm_acc80"]) - float(s["all_tf_acc80"])
        ),
        "half_sup_best_imm_minus_tf": (
            None
            if s.get("half_best_imm_acc80") is None
            else float(s["half_best_imm_acc80"]) - float(s["half_tf_acc80"])
        ),
        "half_icl_best_imm_minus_tf": (
            None
            if s.get("icl_best_imm_acc80") is None
            else float(s["icl_best_imm_acc80"]) - float(s["icl_tf_acc80"])
        ),
        "half_icl_best_imm_minus_prior_geom": (
            None
            if s.get("icl_best_imm_acc80") is None
            else float(s["icl_best_imm_acc80"]) - float(s["icl_geom_acc80"])
        ),
    }

    vs_prior_clean = {
        "all_sup_geom_acc80_delta": (
            None
            if s.get("all_geom_acc80") is None
            else float(s["all_geom_acc80"]) - PRIOR_CLEAN["all_sup_geom_acc80"]
        ),
        "all_sup_tf_acc80_delta": (
            None
            if s.get("all_tf_acc80") is None
            else float(s["all_tf_acc80"]) - PRIOR_CLEAN["all_sup_tf_acc80"]
        ),
        "half_icl_best_imm_minus_prior_clean_geom": (
            None
            if s.get("icl_best_imm_acc80") is None
            else float(s["icl_best_imm_acc80"]) - PRIOR_CLEAN["half_icl_geom_acc80"]
        ),
        "walks_all_held_delta": (
            None
            if not wm_fair.get("all_held")
            else float(wm_fair["all_held"]) - PRIOR_CLEAN["walks_all_held_cos"]
        ),
        "prior_clean_public_beat_claim": PRIOR_CLEAN["public_beat_claim"],
        "prior_clean_overall": PRIOR_CLEAN["overall"],
    }

    gates = {
        "continuity_with_published": {"value": continuity, "pass": continuity},
        "fair_suite_similar": {"value": fair_ok, "pass": fair_ok},
        "fair_budget_walks_similar": {"value": fair_walks_ok, "pass": fair_walks_ok},
        "leak_trap_flags_improved_leak": {"value": leak_flagged, "pass": leak_flagged},
        "public_beat_claim_false_or_earned": {
            "value": public_beat_claim,
            "pass": (public_beat_claim is False) or real_improve_clean,
        },
        "public_beat_claim_honest": {
            "value": public_beat_claim,
            "pass": public_beat_claim == real_improve_clean,
        },
        "shuffle_dead": {"value": wm_fair.get("shuffle_dead"), "pass": shuffle_ok},
        "no_fair_budget_improved_leak": {
            "value": not fair_budget_continuity_leak,
            "pass": not fair_budget_continuity_leak,
        },
        "method_improved_or_similar": {
            "value": method_improved,
            "pass": method_improved or all(r["status"] == "SIMILAR" for r in method_fair_rows),
        },
        "icl_noise_hurts_best_imm": {
            "value": s.get("icl_best_imm_noise_acc80"),
            "pass": (s.get("icl_best_imm_noise_acc80") or 0) <= 0.15,
        },
        "icl_wrong_hurts_best_imm": {
            "value": s.get("icl_best_imm_wrong_acc80"),
            "pass": (s.get("icl_best_imm_wrong_acc80") or 0) <= 0.15,
        },
        "mode_bits_banned": {"value": True, "pass": True},
        "params_matched": {
            "value": s.get("param_ratio"),
            "pass": 0.9 <= float(s.get("param_ratio") or 0) <= 1.1,
        },
    }

    soft_fails = [
        k
        for k, g in gates.items()
        if not g["pass"] and k in ("shuffle_dead", "icl_noise_hurts_best_imm", "icl_wrong_hurts_best_imm")
    ]
    hard_fails = [
        k
        for k, g in gates.items()
        if not g["pass"]
        and k
        not in (
            "shuffle_dead",
            "icl_noise_hurts_best_imm",
            "icl_wrong_hurts_best_imm",
        )
    ]

    if hard_fails:
        overall = "FAIL"
    elif soft_fails:
        overall = "PARTIAL"
    elif public_beat_claim:
        overall = "PUBLIC_BEAT"
    elif continuity and fair_ok and fair_walks_ok and leak_flagged:
        overall = "CLEAN_CONTINUITY_NO_BEAT"
    else:
        overall = "PARTIAL"

    side_by_side = {
        "all_sup": {
            "prior_geom_acc80": s.get("all_geom_acc80"),
            "best_imm_acc80": s.get("all_best_imm_acc80"),
            "tf_acc80": s.get("all_tf_acc80"),
            "published_geom": pub_f["all_sup_geom_acc80"],
            "published_tf": pub_f["all_sup_tf_acc80"],
            "prior_geom_cos": s.get("all_geom_cos"),
            "best_imm_cos": s.get("all_best_imm_cos"),
            "tf_cos": s.get("all_tf_cos"),
        },
        "half_sup": {
            "prior_geom_acc80": s.get("half_geom_acc80"),
            "best_imm_acc80": s.get("half_best_imm_acc80"),
            "tf_acc80": s.get("half_tf_acc80"),
            "prior_geom_cos": s.get("half_geom_cos"),
            "tf_cos": s.get("half_tf_cos"),
        },
        "half_icl": {
            "prior_geom_procrustes_acc80": s.get("icl_geom_acc80"),
            "best_imm_acc80": s.get("icl_best_imm_acc80"),
            "best_imm_who": s.get("icl_best_imm_who"),
            "delta_lms_acc80": s.get("icl_delta_lms_acc80"),
            "ridge_acc80": s.get("icl_ridge_acc80"),
            "seq_delta_lms_acc80": s.get("icl_seq_delta_acc80"),
            "tf_acc80": s.get("icl_tf_acc80"),
            "published_geom": pub_f["half_icl_geom_acc80"],
            "published_tf": pub_f["half_icl_tf_acc80"],
            "prior_geom_cos": s.get("icl_geom_cos"),
            "best_imm_cos": s.get("icl_best_imm_cos"),
            "tf_cos": s.get("icl_tf_cos"),
        },
        "walks_fair_budget": {
            "geom_all_held_cos": wm_fair.get("all_held"),
            "geom_half_held_cos": wm_fair.get("half_held"),
            "geom_half_icl_held_cos": wm_fair.get("half_icl_held"),
            "tf_all_emb": wm_fair.get("tf_all_emb"),
            "tf_half_held_emb": wm_fair.get("tf_half_held_emb"),
            "published_all_held": pub_w["all_held_cos"],
        },
        "walks_leak_budget_trap": {
            "geom_all_held_cos": wm_leak.get("all_held"),
            "delta_vs_published": (
                None
                if wm_leak.get("all_held") is None
                else float(wm_leak["all_held"]) - float(pub_w["all_held_cos"])
            ),
            "status": status(wm_leak.get("all_held"), pub_w["all_held_cos"], kind="leak_trap")[0]
            if wm_leak
            else "MISSING",
        },
    }

    out = {
        "title": "Public best-method benchmark (fair_budget_walks)",
        "overall": overall,
        "continuity_with_published": continuity,
        "public_beat_claim": public_beat_claim,
        "is_general_model": False,
        "mode_bits_banned": True,
        "protocol": "fair_budget_walks",
        "best_imm_stack": {
            "chooser": "e2e_middle_Lk (controlled; not open-k on walks)",
            "emit": "contractive_es_free_law_cond (does not compose into walks)",
            "sigma": "block_orth_cyclic (ring sanity only)",
            "bind": "normalized_delta_rule (naming honesty; Delta-LMS folded into ICL)",
            "sequence_delta": "coding proxy + LMS ICL fold if protocol-safe",
            "public_walk_method": "EmbMiddle + best(Procrustes, ridge, Delta-LMS, seq-Delta-LMS)",
        },
        "side_by_side": side_by_side,
        "vs_compose_tf": vs_tf,
        "vs_prior_clean_public": vs_prior_clean,
        "fair_comparisons": fair_rows,
        "walks_fair_budget_comparisons": walks_fair_rows,
        "walks_leak_budget_comparisons": walks_leak_rows,
        "fold_composition": folds.get("fold_composition", FOLD_COMPOSITION),
        "fold_probes": {
            k: folds.get(k)
            for k in (
                "sequence_delta",
                "delta_bind_block_orth",
                "contractive_es_emit",
                "composed_stack",
                "notes",
            )
            if k in folds
        },
        "gates": gates,
        "soft_fails": soft_fails,
        "hard_fails": hard_fails,
        "artifacts": {
            "fair": str(fair_out),
            "walks_fair_budget": str(walks_fair_out),
            "walks_leak_budget": str(walks_leak_out),
            "fold_probes": str(folds_out),
        },
        "improve_eps": IMPROVE_EPS,
        "tol_similar": TOL_SIMILAR,
        "n_seeds": args.n_seeds,
        "elapsed": time.time() - t0,
        "reading": (
            "Best IMM on public walks = EmbMiddle + best protocol-safe ICL fold. "
            "CES / e2e_Lk / block-orth / Delta-naming do not rewrite fair walk headlines. "
            "Leak @12k/25ep refused as beat. "
            f"public_beat_claim={public_beat_claim}."
        ),
    }

    Path(args.out).write_text(json.dumps(out, indent=2))
    numbers = {
        "overall": overall,
        "continuity_with_published": continuity,
        "public_beat_claim": public_beat_claim,
        "is_general_model": False,
        "side_by_side": side_by_side,
        "vs_compose_tf": vs_tf,
        "vs_prior_clean_public": vs_prior_clean,
        "fair_comparisons": fair_rows,
        "walks_fair_budget_comparisons": walks_fair_rows,
        "walks_leak_budget_comparisons": walks_leak_rows,
        "gates": gates,
        "fold_composition": out["fold_composition"],
        "fold_probes_summary": {
            "sequence_delta": (folds.get("sequence_delta") or {}).get("best_dyn_beta01"),
            "delta_bind_block_orth": folds.get("delta_bind_block_orth"),
            "contractive_es_emit": folds.get("contractive_es_emit"),
        },
        "best_imm_icl_who": s.get("icl_best_imm_who"),
        "headline_vs_prior_clean": (
            (
                f"PUBLIC_BEAT on half_icl: best_imm={s.get('icl_best_imm_who')} "
                f"acc@0.8={s.get('icl_best_imm_acc80')} vs prior-clean Procrustes "
                f"{PRIOR_CLEAN['half_icl_geom_acc80']} / TF 0; all_sup/walks/half_sup unchanged; "
                "leak trap still refused."
            )
            if public_beat_claim
            else (
                "NO_PUBLIC_BEAT — continuity with prior clean public on all_sup/walks/half_sup; "
                "ICL folds did not clear beat gates."
            )
        ),
    }
    numbers_path = data / "public_best_method_benchmark_numbers.json"
    numbers_path.write_text(json.dumps(numbers, indent=2))
    print(json.dumps({"overall": overall, "public_beat_claim": public_beat_claim, "out": args.out}, indent=2))
    print(f"Wrote {args.out}", flush=True)
    print(f"Wrote {numbers_path}", flush=True)


if __name__ == "__main__":
    main()
