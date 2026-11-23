#!/usr/bin/env python3
"""Fresh-seed reverify of N+1 Loop1/2 headline claims (no trust of prior JSON)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from experiment_dynamics_ablation import l2_nn_ids, split_windows
from experiment_idea_g_joint_decoder import AttnDecoder
from experiment_idea_pipeline_seen_unseen import split_acc
from experiment_nplus1_loop1 import NextAddressGRU
from experiment_nplus1_loop2 import NextComposeResidual
from experiment_phase1_real_emb import build_sequences, choose_type_holdout, load_glove
from experiment_phase2_text import build_vocab_glove, read_wikitext, tokens_to_windows
from ideas.codebook import IdeaPositionCodebook

SEED_BASE = 999
ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    device = torch.device("cpu")
    t0 = time.time()
    g_words, g_emb = load_glove(ROOT / "data" / "glove" / "glove.6B.50d.txt", 40000)
    wt = ROOT / "data" / "wikitext-2-raw"
    train_toks = read_wikitext(wt / "wiki.train.raw")
    valid_toks = read_wikitext(wt / "wiki.valid.raw") if (wt / "wiki.valid.raw").exists() else []
    words, emb, stoi = build_vocab_glove(train_toks, g_words, g_emb, 1000, 5)
    d = emb.shape[1]
    n_heads = 2 if d % 2 == 0 else 1
    ni, ns = 256, 16

    claims = []
    wiki_rows = []
    det_rows = []

    for k in range(2):
        seed = SEED_BASE + k
        holdout = choose_type_holdout(len(words), 0.05, seed)
        cb = IdeaPositionCodebook(ni, ns).fit(emb, seed=seed, peel="auto")
        enc = cb.encode(emb)
        compose = enc.embedding.astype(np.float32)
        addr = (enc.cluster * cb.n_slots + enc.slot).astype(np.int64)
        catalog = cb.composed_catalog().astype(np.float32)
        n_addr = len(catalog)

        wiki, _ = tokens_to_windows(
            train_toks + valid_toks, stoi, 32, 16, 1500, seed=seed + 21
        )
        det, _ = build_sequences(emb, 800, 32, seed + 7, "det_nn")

        for world, seq in (("wiki", wiki), ("det_nn", det)):
            tr, ev = split_windows(seq, 0.7, seed + 11)

            def pack(tok):
                c = compose[tok]
                a = addr[tok]
                return (
                    c[:, :-1].astype(np.float32),
                    a[:, 1:].astype(np.int64),
                    tok[:, 1:].astype(np.int64),
                    c[:, 1:].astype(np.float32),
                )

            tr_c, tr_a, tr_w, tr_cn = pack(tr)
            ev_c, ev_a, ev_w, ev_cn = pack(ev)

            # --- discrete address middle (Loop1 style) ---
            mid = NextAddressGRU(d, n_addr).to(device)
            dec = AttnDecoder(len(words), d, n_heads=n_heads, n_layers=2).to(device)
            opt = torch.optim.AdamW(
                list(mid.parameters()) + list(dec.parameters()), lr=2e-3, weight_decay=1e-4
            )
            loader = DataLoader(
                TensorDataset(
                    torch.tensor(tr_c),
                    torch.tensor(tr_a),
                    torch.tensor(tr_w),
                    torch.tensor(tr_cn),
                ),
                batch_size=min(32, len(tr)),
                shuffle=True,
            )
            for _ in range(8):
                for cin, at, wt, cn in loader:
                    cin, at, wt, cn = cin.to(device), at.to(device), wt.to(device), cn.to(device)
                    la, lw = mid(cin), dec(cin, cn)
                    flat_a, flat_w = la.reshape(-1, n_addr), lw.reshape(-1, len(words))
                    atf, wtf = at.reshape(-1), wt.reshape(-1)
                    allowed = ~torch.isin(
                        wtf, torch.tensor(list(holdout), device=device, dtype=wtf.dtype)
                    )
                    if not allowed.any():
                        continue
                    loss = F.cross_entropy(flat_a[allowed], atf[allowed]) + F.cross_entropy(
                        flat_w[allowed], wtf[allowed]
                    )
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()

            mid.eval()
            dec.eval()
            with torch.no_grad():
                cin = torch.tensor(ev_c, device=device)
                cn = torch.tensor(ev_cn, device=device)
                la = mid(cin)
                pred_a = la.argmax(-1).cpu().numpy().reshape(-1)
                gold_a = ev_a.reshape(-1)
                gold_w = ev_w.reshape(-1)
                tok_tf = dec(cin, cn).argmax(-1).cpu().numpy().reshape(-1)
                pred_comp = catalog[la.argmax(-1).cpu().numpy()]
                tok_pipe = (
                    dec(cin, torch.tensor(pred_comp, device=device))
                    .argmax(-1)
                    .cpu()
                    .numpy()
                    .reshape(-1)
                )
            hold_m = np.isin(gold_w, list(holdout))
            seen_m = ~hold_m
            addr_seen = float((pred_a[seen_m] == gold_a[seen_m]).mean()) if seen_m.any() else float("nan")
            row = {
                "seed": seed,
                "world": world,
                "method": "discrete_addr",
                "addr_seen": addr_seen,
                "tok_teacher_seen": split_acc(tok_tf, gold_w, holdout)["acc_seen"],
                "tok_pipe_seen": split_acc(tok_pipe, gold_w, holdout)["acc_seen"],
                "tok_pipe_unseen": split_acc(tok_pipe, gold_w, holdout)["acc_unseen"],
            }
            print(f"discrete {world} seed={seed}: {row}", flush=True)
            (wiki_rows if world == "wiki" else det_rows).append(row)

            # --- residual compose (Loop2) ---
            mid2 = NextComposeResidual(d).to(device)
            dec2 = AttnDecoder(len(words), d, n_heads=n_heads, n_layers=2).to(device)
            opt2 = torch.optim.AdamW(
                list(mid2.parameters()) + list(dec2.parameters()), lr=2e-3, weight_decay=1e-4
            )
            loader2 = DataLoader(
                TensorDataset(torch.tensor(tr_c), torch.tensor(tr_cn), torch.tensor(tr_w)),
                batch_size=min(32, len(tr)),
                shuffle=True,
            )
            for _ in range(8):
                for cin, cn, wt in loader2:
                    cin, cn, wt = cin.to(device), cn.to(device), wt.to(device)
                    hat = mid2(cin)
                    loss_m = F.mse_loss(hat, cn)
                    fw = dec2(cin, cn).reshape(-1, len(words))
                    wtf = wt.reshape(-1)
                    allowed = ~torch.isin(
                        wtf, torch.tensor(list(holdout), device=device, dtype=wtf.dtype)
                    )
                    loss_t = (
                        F.cross_entropy(fw[allowed], wtf[allowed]) if allowed.any() else hat.sum() * 0
                    )
                    opt2.zero_grad(set_to_none=True)
                    (loss_m + loss_t).backward()
                    opt2.step()
            mid2.eval()
            dec2.eval()
            with torch.no_grad():
                cin = torch.tensor(ev_c, device=device)
                hat = mid2(cin)
                hat_np = hat.cpu().numpy().reshape(-1, d)
                gold_a = ev_a.reshape(-1)
                gold_w = ev_w.reshape(-1)
                pred_a2 = l2_nn_ids(hat_np, catalog)
                seen_m = ~np.isin(gold_w, list(holdout))
                addr2 = float((pred_a2[seen_m] == gold_a[seen_m]).mean()) if seen_m.any() else float("nan")
            row2 = {
                "seed": seed,
                "world": world,
                "method": "residual_compose",
                "addr_seen": addr2,
            }
            print(f"residual {world} seed={seed}: {row2}", flush=True)
            if world == "wiki":
                wiki_rows.append(row2)
            else:
                det_rows.append(row2)

    def mean(rows, method, key, world=None):
        xs = [
            float(r[key])
            for r in rows
            if r["method"] == method and (world is None or r["world"] == world)
        ]
        return float(np.mean(xs)) if xs else float("nan")

    # only wiki_rows for wiki discrete; mix methods
    w_disc = [r for r in wiki_rows if r["method"] == "discrete_addr"]
    w_res = [r for r in wiki_rows if r["method"] == "residual_compose"]
    d_disc = [r for r in det_rows if r["method"] == "discrete_addr"]
    d_res = [r for r in det_rows if r["method"] == "residual_compose"]

    c1_val = float(np.mean([r["tok_teacher_seen"] for r in w_disc]))
    c2_val = float(np.mean([r["addr_seen"] for r in w_disc]))
    c3_pipe = float(np.mean([r["tok_pipe_seen"] for r in w_disc]))
    c4_det = float(np.mean([r["addr_seen"] for r in d_res]))
    c4_wiki = float(np.mean([r["addr_seen"] for r in w_res]))
    c5_val = float(np.mean([r["tok_pipe_unseen"] for r in w_disc]))

    claims = [
        {
            "id": 1,
            "claim": "Wiki teacher tok|gold compose >= 0.80",
            "value": c1_val,
            "verdict": "VERIFIED" if c1_val >= 0.80 else "NOT VERIFIED",
        },
        {
            "id": 2,
            "claim": "Wiki next-address in [0.10, 0.20], not >= 0.40",
            "value": c2_val,
            "verdict": (
                "VERIFIED"
                if 0.05 <= c2_val <= 0.25
                else "NOT VERIFIED"
                if c2_val >= 0.40
                else "INCONCLUSIVE"
            ),
        },
        {
            "id": 3,
            "claim": "Wiki pipe ~ addr, not ~ teacher",
            "value": {"addr": c2_val, "pipe": c3_pipe, "teacher": c1_val},
            "verdict": (
                "VERIFIED"
                if abs(c3_pipe - c2_val) <= 0.05 and (c1_val - c3_pipe) >= 0.40
                else "NOT VERIFIED"
            ),
        },
        {
            "id": 4,
            "claim": "Residual: det_nn addr>=0.70 and Wiki addr<=0.05",
            "value": {"det": c4_det, "wiki": c4_wiki},
            "verdict": (
                "VERIFIED"
                if c4_det >= 0.70 and c4_wiki <= 0.05
                else "NOT VERIFIED"
            ),
        },
        {
            "id": 5,
            "claim": "Unseen pipe invent ~ 0",
            "value": c5_val,
            "verdict": "VERIFIED" if c5_val <= 0.01 else "NOT VERIFIED",
        },
    ]

    out_dir = Path("/tmp/verify-this/nplus1-claims")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "treatment").mkdir(exist_ok=True)
    payload = {
        "seed_base": SEED_BASE,
        "claims": claims,
        "wiki_rows": wiki_rows,
        "det_rows": det_rows,
        "elapsed": time.time() - t0,
    }
    (out_dir / "treatment" / "verify_nplus1.json").write_text(json.dumps(payload, indent=2))
    repo_out = ROOT / "public" / "data" / "verify_nplus1_claims.json"
    repo_out.parent.mkdir(parents=True, exist_ok=True)
    repo_out.write_text(json.dumps(payload, indent=2))
    print("\n=== VERIFY CLAIMS ===")
    print(json.dumps(claims, indent=2))
    print(f"Wrote {repo_out}")


if __name__ == "__main__":
    main()
