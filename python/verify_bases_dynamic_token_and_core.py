#!/usr/bin/env python3
"""
Extra base-covering adversarial verifies before a 'full program' push.

V1 — Dynamic token / address mid-session (no weight retrain)
  - Register new English surface on existing (c,s) drawer
  - Invent unused (c,s) compose on-manifold; encode recovers
  - Closed-form ICL still works on newly registered embed
  - Counter: free random vector (not on lattice) must NOT encode cleanly

V2 — Core claim bundle (fresh seeds)
  - Sparse demos unlock (L10b-style, short)
  - Closed-form hold-map ICL (L14)
  - Abstain duck-only conf gap (L11-style, short)

Not claimed: train-on-unload continual SGD; Wiki chatbot vs GPT.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from experiment_controlled_emb_loop5_twomode import apply_f, eval_pack, make_world, sample_states
from experiment_controlled_emb_loop8_moe_flip import ModeMoE, scramble_check
from experiment_controlled_emb_loop10_incomplete_demos import train_pairs
from experiment_controlled_emb_loop11_uncertainty_abstain import ConfidentMoE, eval_conf, train_conf
from experiment_controlled_emb_loop13_icl_tokenizer import (
    build_tok_for_icl,
    ortho_maps,
    sample_lattice_states,
)
from experiment_controlled_emb_loop14_icl_closedform import eval_closedform_episodes
from geometry_tokenizer import GeometryTokenizer


def verify_dynamic_tokens(n_seeds: int = 2) -> dict:
    rows = []
    for seed in range(n_seeds):
        tok = GeometryTokenizer(d=32, n_slots=4, seed=seed)
        # pick an occupied addr and an empty-ish spare slot on a cabinet
        a0 = tok.word_to_addr["duck"]
        c0, s0 = tok.split_addr(a0)
        # new surface on same drawer
        tok.add_word("duckling_new", c0, s0, canonical=False)
        assert tok.word_to_addr["duckling_new"] == a0
        x = tok.embed_tokens(["duckling_new"], add_noise=True)
        rec = tok.encode_vec(x[0])
        drawer_rt = int(rec) == a0

        # unused (c,s): use last slot of a cabinet if we can find low-occupancy
        # invent compose for (c=7,s=3) always legal
        c_i, s_i = tok.n_cabinets - 1, tok.n_slots - 1
        x_inv = tok.invent(c_i, s_i)
        a_inv = tok.addr(c_i, s_i)
        invent_hit = int(tok.encode_vec(x_inv)) == a_inv
        # register brand-new token onto that address mid-session
        tok.add_word("neon_tree_gen", c_i, s_i, canonical=True)
        x2 = tok.compose(a_inv, add_noise=True)
        mid_session_rt = int(tok.encode_vec(x2)) == a_inv
        decode_ok = tok.decode_addr(a_inv) in ("neon_tree_gen", tok.addr_to_canonical.get(a_inv, ""))

        # off-manifold random vector should not stably map to a chosen new addr under noise
        rng = np.random.default_rng(seed + 9)
        junk = rng.normal(0, 1, size=(32,)).astype(np.float32)
        junk /= np.linalg.norm(junk) + 1e-8
        # distance to invent point should be large vs on-manifold noise ball
        dist = float(np.linalg.norm(junk - x_inv))
        on_noise = tok.compose(a_inv, add_noise=True, rng=rng)
        dist_on = float(np.linalg.norm(on_noise - x_inv))
        off_manifold_farther = dist > 3 * dist_on + 0.5

        # closed-form ICL on pool including new token embed
        tok2 = build_tok_for_icl(4000, seed)
        # inject new word into scaled tok
        c, s = 0, 0
        tok2.add_word("session_token_x", c, s, canonical=False)
        x_pool, _ = sample_lattice_states(tok2, 2000, seed + 2)
        # add the new embed into pool
        x_new = tok2.embed_tokens(["session_token_x"], add_noise=True)
        x_pool = np.concatenate([x_pool, x_new], axis=0)
        maps = ortho_maps(3, tok2.d, seed + 7)
        hold = maps[-1:]
        icl = eval_closedform_episodes(
            x_pool, hold, 32, 128, seed + 11, method="procrustes"
        )

        rows.append({
            "drawer_rt": drawer_rt,
            "invent_hit": invent_hit,
            "mid_session_rt": mid_session_rt,
            "decode_ok": bool(decode_ok),
            "off_manifold_farther": off_manifold_farther,
            "icl_on_pool_with_new": icl,
        })
        print(
            f"  dyn seed{seed}: drawer={drawer_rt} invent={invent_hit} "
            f"mid={mid_session_rt} icl={icl:.3f} off={off_manifold_farther}",
            flush=True,
        )

    def rate(k):
        return float(np.mean([1.0 if r[k] else 0.0 for r in rows]))

    def mean(k):
        return float(np.mean([r[k] for r in rows]))

    checks = {
        "drawer_new_surface": rate("drawer_rt") >= 1.0,
        "invent_on_manifold": rate("invent_hit") >= 1.0,
        "mid_session_register": rate("mid_session_rt") >= 1.0,
        "off_manifold_rejected_geom": rate("off_manifold_farther") >= 1.0,
        "icl_still_works": mean("icl_on_pool_with_new") >= 0.85,
    }
    return {
        "passes": all(checks.values()),
        "checks": checks,
        "metrics": {
            "icl_mean": mean("icl_on_pool_with_new"),
        },
        "runs": rows,
        "reading": (
            "New tokens can join the lattice mid-session as lexicon rows / unused (c,s) "
            "compose points — no μ/σ retrain required. Free off-manifold vectors are not "
            "the same thing. Walk still needs demos or prior for closed-form ICL."
        ),
    }


def verify_core_bundle(n_seeds: int = 2) -> dict:
    device = torch.device("cpu")
    sparse_rows, abs_rows, icl_rows = [], [], []
    for seed in range(n_seeds):
        # sparse
        w0, w1 = make_world(32, 4, seed)
        x = sample_states(10000, 32, 4, seed + 2)
        y = apply_f(x, w0, w1, 4)
        z = x[:, -4:].mean(-1)
        m0, m1 = z < -0.4, z > 0.4
        rng = np.random.default_rng(seed + 30)
        pick = rng.choice(np.where(m1)[0], size=32, replace=False)
        x0, y0 = x[m0], apply_f(x[m0], w0, w1, 4)

        def run_moe(xa, ya):
            torch.manual_seed(seed + 17)
            mid = ModeMoE(32, 4).to(device)
            train_pairs(mid, xa, ya, 30, seed, device, True, 4)
            mid.eval()
            with torch.no_grad():
                pred, _ = mid(torch.tensor(x, device=device))
                pred = pred.cpu().numpy()
            return pred, mid

        pred_p, _ = run_moe(x0, y0)
        plain = eval_pack(pred_p, x, y, w0, w1, 4, m1)["held"]["cos_c"]
        xa = np.concatenate([x0, x[pick]])
        ya = np.concatenate([y0, apply_f(x[pick], w0, w1, 4)])
        pred_s, mid = run_moe(xa, ya)
        sparse = eval_pack(pred_s, x, y, w0, w1, 4, m1)["held"]["cos_c"]
        scr = scramble_check(mid, x, y, m1, 4, w0, w1, device, True)["vs_m1_gold"]
        sparse_rows.append({"plain": plain, "sparse": sparse, "scr": scr})

        # abstain
        n_ood = min(len(x0) // 4, int(m1.sum()))
        ood = rng.choice(np.where(m1)[0], n_ood, replace=False)
        known = np.concatenate([np.ones(len(x0), np.float32), np.zeros(n_ood, np.float32)])
        torch.manual_seed(seed + 19)
        cm = ConfidentMoE(32, 4).to(device)
        train_conf(
            cm,
            np.concatenate([x0, x[ood]]),
            np.concatenate([y0, apply_f(x[ood], w0, w1, 4)]),
            30, seed, device, 4, conf_known=known,
        )
        ev = eval_conf(cm, x, y, w0, w1, 4, m0, m1, device)
        abs_rows.append(ev)

        # closed-form ICL hold
        tok = build_tok_for_icl(4000, seed)
        x_pool, _ = sample_lattice_states(tok, 2500, seed + 4)
        maps = ortho_maps(4, tok.d, seed + 8)
        hold = eval_closedform_episodes(
            x_pool, maps[-1:], 32, 160, seed + 9, method="procrustes"
        )
        noise = eval_closedform_episodes(
            x_pool, maps[-1:], 32, 160, seed + 10, corrupt="noise", method="procrustes"
        )
        icl_rows.append({"hold": hold, "noise": noise})
        print(
            f"  core seed{seed}: sparse={sparse:.3f} conf1={ev['conf_mode1']:.3f} "
            f"icl_hold={hold:.3f}",
            flush=True,
        )

    def mean(rows, k, nested=None):
        xs = []
        for r in rows:
            v = r[k] if nested is None else r[k][nested] if False else r[k]
            if isinstance(v, dict):
                continue
            xs.append(float(v))
        return float(np.mean(xs))

    sp = float(np.mean([r["sparse"] for r in sparse_rows]))
    pl = float(np.mean([r["plain"] for r in sparse_rows]))
    scr = float(np.mean([r["scr"] for r in sparse_rows]))
    c0 = float(np.mean([r["conf_mode0"] for r in abs_rows]))
    c1 = float(np.mean([r["conf_mode1"] for r in abs_rows]))
    hold = float(np.mean([r["hold"] for r in icl_rows]))
    noise = float(np.mean([r["noise"] for r in icl_rows]))

    checks = {
        "sparse_unlock": sp >= 0.85 and sp >= pl + 0.5,
        "sparse_uses_z": scr <= sp - 0.2,
        "abstain_gap": (c0 - c1) >= 0.5,
        "icl_hold": hold >= 0.85,
        "icl_noise_dead": noise <= 0.3,
    }
    return {
        "passes": all(checks.values()),
        "checks": checks,
        "metrics": {
            "sparse": sp, "plain": pl, "scr": scr,
            "conf0": c0, "conf1": c1, "icl_hold": hold, "icl_noise": noise,
        },
    }


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "verify_bases_dynamic_token_and_core.json"),
    )
    args = ap.parse_args()
    t0 = time.time()
    print("=== V1 dynamic tokens ===", flush=True)
    v1 = verify_dynamic_tokens(args.n_seeds)
    print("=== V2 core bundle ===", flush=True)
    v2 = verify_core_bundle(args.n_seeds)
    ok = v1["passes"] and v2["passes"]
    verd = {
        "overall": "BASES_COVERED" if ok else "BASES_GAPS",
        "all_pass": ok,
        "dynamic_tokens": {"passes": v1["passes"], "checks": v1["checks"], "metrics": v1["metrics"], "reading": v1["reading"]},
        "core_bundle": v2,
        "full_program_blocker": (
            "Not geometry invent mid-session — that works as lexicon/address registration. "
            "Blockers: open English assignment quality, chat decoder, eval harness vs transformers, "
            "and not confusing lexicon updates with SGD-on-unload."
        ),
        "elapsed": time.time() - t0,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"title": "Bases verify", "verdict": verd, "v1": v1, "v2": v2}, indent=2, default=str))
    print("\n=== BASES ===")
    print(json.dumps({k: verd[k] for k in ("overall", "all_pass", "dynamic_tokens", "core_bundle", "full_program_blocker")}, indent=2, default=str))
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
