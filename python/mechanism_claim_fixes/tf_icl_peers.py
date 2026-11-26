#!/usr/bin/env python3
"""Fair Transformer peers for half_icl (fix: TF ICL fairness).

IMM-49 scored ComposeTF after 8 AdamW ICL steps on the 4 fixed train-walk maps
and reported acc@0.8 = 0.0 as "TF cannot do half_icl". Here every peer is
meta-trained on train-split rows of train walks only, then scored on the same
episode sets as the closed forms (half_icl_world):

  lsa3_fresh          3-layer linear self-attention, param-matched (primary peer)
  lsa3_fixed4         same, trained on the 4 fixed train maps (task-diversity control)
  composetf_fresh     IMM-49 ComposeTF on fresh maps W = 0.75Q + 0.25I, 12k steps
  softmax_deep_fresh  deeper softmax Transformer (d=128, 4 layers), 4k steps
  composetf_published IMM-49 recipe, for continuity
  gd_T*               T steps of in-context GD from W=0 (a construction, not a peer)

  python tf_icl_peers.py --seeds 0 1 2 3      # one JSON per seed
  python tf_icl_peers.py --combine            # pooled/blind metrics and TF gates
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from gates import POOLED, PROTOCOL, SEEDS, judge
from half_icl_world import BF, K, build_world, episode_sets, fresh_maps, per_item, summarize
from paths import out_path
from stats import mcnemar, rate

from experiment_fair_tf_benchmark import ComposeTF, count_params, episodes_to_seq, train_tf_icl, train_tf_supervised

P = PROTOCOL["tf_icl"]
D = BF["d"]
PEERS = ("lsa3_fresh", "lsa3_fixed4", "composetf_fresh", "softmax_deep_fresh")


class LinearSelfAttention(nn.Module):
    """Residual linear self-attention on [x; y] tokens; the query token starts as [x_q; 0]."""

    def __init__(self, d: int = D, n_layers: int = 3, init_std: float = 0.02):
        super().__init__()
        dt = 2 * d
        self.d = d
        self.kq = nn.ParameterList([nn.Parameter(torch.randn(dt, dt) * init_std) for _ in range(n_layers)])
        self.pv = nn.ParameterList([nn.Parameter(torch.randn(dt, dt) * init_std) for _ in range(n_layers)])

    def forward(self, e: torch.Tensor) -> torch.Tensor:
        k = e.shape[1] - 1
        for kq, pv in zip(self.kq, self.pv):
            ctx = e[:, :k]
            scores = torch.einsum("bid,de,bje->bij", ctx, kq, e)
            e = e + torch.einsum("bij,bid->bjd", scores, ctx @ pv.T) / k
        return e[:, -1, self.d :]


class ConcatSoftmax(nn.Module):
    """Softmax Transformer on [x; y] tokens; prediction is the y-half of the query output."""

    def __init__(self, d: int = D, n_layers: int = 4, n_heads: int = 4, ff: int = 512):
        super().__init__()
        self.d = d
        self.tf = ComposeTF(2 * d, n_layers=n_layers, n_heads=n_heads, ff=ff, max_len=K + 1)

    def forward(self, e: torch.Tensor) -> torch.Tensor:
        return self.tf(e)[:, -1, self.d :]


class InterleavedComposeTF(nn.Module):
    def __init__(self):
        super().__init__()
        self.tf = ComposeTF(D, max_len=2 * K + 1)

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        return self.tf(seq)[:, -1]


def concat_tokens(sx: np.ndarray, sy: np.ndarray, qx: np.ndarray) -> np.ndarray:
    b = sx.shape[0]
    e = np.zeros((b, K + 1, 2 * D), dtype=np.float32)
    e[:, :K, :D] = sx
    e[:, :K, D:] = sy
    e[:, K, :D] = qx
    return e


def model_input(name: str, sx, sy, qx) -> torch.Tensor:
    if name.startswith("composetf"):
        return torch.tensor(episodes_to_seq(sx, sy, qx))
    return torch.tensor(concat_tokens(sx, sy, qx))


def make_peer(name: str) -> nn.Module:
    if name.startswith("lsa3"):
        return LinearSelfAttention(init_std=P["optim"]["lsa_init_std"])
    if name == "composetf_fresh":
        return InterleavedComposeTF()
    if name == "softmax_deep_fresh":
        return ConcatSoftmax()
    raise ValueError(name)


class TrainSampler:
    """Episodes drawn from train-split rows of train walks only; records every row it hands out."""

    def __init__(self, w: dict, fresh: bool, rng: np.random.Generator):
        self.w, self.fresh, self.rng = w, fresh, rng
        self.walks = sorted(w["train_w"])
        self.pools = {t: w["tr_half"][w["wid"][w["tr_half"]] == t] for t in self.walks}
        self.used = np.zeros(len(w["x"]), dtype=bool)

    def batch(self, bsz: int):
        x = self.w["x"]
        ws = fresh_maps(self.rng, bsz, D) if self.fresh else None
        sx = np.zeros((bsz, K, D), dtype=np.float32)
        sy = np.zeros_like(sx)
        qx = np.zeros((bsz, D), dtype=np.float32)
        qy = np.zeros_like(qx)
        for b in range(bsz):
            t = int(self.rng.choice(self.walks))
            idx = self.rng.choice(self.pools[t], size=K + 1, replace=False)
            self.used[idx] = True
            W = ws[b] if self.fresh else self.w["maps"][t]
            xs = x[idx]
            ys = xs @ W.T
            ys /= np.linalg.norm(ys, axis=-1, keepdims=True) + 1e-8
            sx[b], sy[b], qx[b], qy[b] = xs[:K], ys[:K], xs[K], ys[K]
        return sx, sy, qx, qy


def train_peer(name: str, model: nn.Module, w: dict, steps: int, seed: int) -> dict:
    opt_cfg = P["optim"]
    sampler = TrainSampler(w, fresh=name.endswith("fresh"), rng=np.random.default_rng(seed + 9))
    opt = torch.optim.AdamW(model.parameters(), lr=opt_cfg["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps))
    curve = []
    model.train()
    t0 = time.time()
    for step in range(steps):
        sx, sy, qx, qy = sampler.batch(opt_cfg["batch"])
        pred = model(model_input(name, sx, sy, qx))
        loss = (1 - (F.normalize(pred, dim=-1) * F.normalize(torch.tensor(qy), dim=-1)).sum(-1)).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), opt_cfg["clip"])
        opt.step()
        sched.step()
        if step % 500 == 0 or step == steps - 1:
            curve.append([step, loss.item()])
    return {
        "train_sec": time.time() - t0,
        "loss_curve": curve,
        "held_rows_in_training": int(sampler.used[w["held_rows"]].sum()),
        "rows_touched": int(sampler.used.sum()),
    }


@torch.no_grad()
def predict(name: str, model: nn.Module, ep: dict) -> np.ndarray:
    model.eval()
    return model(model_input(name, ep["sx"], ep["sy"], ep["qx"])).numpy()


def gd_predict(sx: np.ndarray, sy: np.ndarray, qx: np.ndarray, T: int, eta: float) -> np.ndarray:
    W = np.zeros((sx.shape[0], sy.shape[2], sx.shape[2]))
    for _ in range(T):
        R = sy - np.einsum("bkd,bod->bko", sx, W)
        W = W + eta * np.einsum("bko,bkd->bod", R, sx)
    return np.einsum("bod,bd->bo", W, qx).astype(np.float32)


def gd_eta(w: dict) -> float:
    s = TrainSampler(w, fresh=False, rng=np.random.default_rng(w["seed"] + 31))
    lam = 0.0
    for _ in range(4):
        sx, _sy, _qx, _qy = s.batch(64)
        lam = max(lam, max(np.linalg.eigvalsh(e.T.astype(np.float64) @ e)[-1] for e in sx))
    return 1.0 / (1.05 * lam)


def score_all(tok, preds: dict, sets: dict) -> dict:
    return {s: per_item(tok, preds[s], sets[s]["qy"]) for s in preds}


def run_seed(seed: int, steps_scale: float, threads: int) -> dict:
    torch.set_num_threads(threads)
    w = build_world(seed)
    sets = episode_sets(w)
    tok = w["tok"]
    out = {"seed": seed, "arms": {}, "train": {}, "params": {}, "torch_threads": threads, "torch_version": torch.__version__}

    def record(name: str, preds: dict) -> None:
        items = score_all(tok, preds, sets)
        out["arms"][name] = {s: {"summary": summarize(it), "ok80": it["ok80"].tolist(), "ok_addr": it["ok_addr"].tolist()} for s, it in items.items()}
        print(seed, name, {s: round(v["summary"]["acc_cos80"], 4) for s, v in out["arms"][name].items()}, flush=True)

    eta = gd_eta(w)
    out["gd_eta"] = eta
    for T in P["references"]["gd_steps"]:
        record(f"gd_T{T}", {s: gd_predict(ep["sx"], ep["sy"], ep["qx"], T, eta) for s, ep in sets.items()})

    torch.manual_seed(seed + 21)
    pub = ComposeTF(D, max_len=2 * K + 1)
    tr = w["tr_half"]
    train_tf_supervised(pub, w["x"][tr], w["y"][tr], max(5, BF["epochs"] // 2), seed, torch.device("cpu"))
    train_tf_icl(pub, w["x"][tr], w["y"][tr], w["wid"][tr], w["train_w"], K, 8, 64, seed + 9, torch.device("cpu"))
    out["params"]["composetf_published"] = count_params(pub)
    out["train"]["composetf_published"] = {"held_rows_in_training": int(np.isin(tr, w["held_rows"]).sum())}
    pub_wrapped = InterleavedComposeTF()
    pub_wrapped.tf = pub
    record("composetf_published", {s: predict("composetf_published", pub_wrapped, ep) for s, ep in sets.items()})

    for name in PEERS:
        torch.manual_seed(seed + 21)
        model = make_peer(name)
        out["params"][name] = count_params(model)
        steps = max(1, int(P["peers"][name]["steps"] * steps_scale))
        out["train"][name] = train_peer(name, model, w, steps, seed)
        out["train"][name]["steps"] = steps
        record(name, {s: predict(name, model, ep) for s, ep in sets.items()})
    return out


def metrics(runs: list[dict]) -> dict:
    def cat(arm: str, s: str, key: str = "ok80") -> np.ndarray:
        return np.concatenate([np.asarray(r["arms"][arm][s][key], dtype=bool) for r in runs])

    val = {p: cat(p, "val").mean() for p in PEERS}
    best = max(PEERS, key=lambda p: val[p])
    primary = P["primary_peer"]
    composetf_params = runs[0]["params"]["composetf_published"]
    return {
        "tf_held_rows_in_training": int(sum(r["train"][a]["held_rows_in_training"] for r in runs for a in r["train"])),
        "tf_primary_param_ratio_abs_dev": abs(runs[0]["params"][primary] / composetf_params - 1.0),
        "tf_primary_minus_gd_t1_acc80": float(cat(primary, "honest").mean() - cat("gd_T1", "honest").mean()),
        "tf_primary_acc80_noise_demos": float(cat(primary, "noise").mean()),
        "best_fair_tf": best,
        "best_fair_tf_acc80": float(cat(best, "honest").mean()),
        "val_acc80": {p: float(v) for p, v in val.items()},
        "honest": {a: {"acc_cos80": rate(cat(a, "honest")), "addr_acc": rate(cat(a, "honest", "ok_addr"))} for a in runs[0]["arms"]},
        "primary_vs_gd": {f"gd_T{T}": mcnemar(cat(primary, "honest"), cat(f"gd_T{T}", "honest")) for T in P["references"]["gd_steps"]},
    }


def combine() -> dict:
    runs = {s: json.loads(out_path(f"tf_icl_peers_seed{s}.json").read_text()) for s in POOLED}
    pooled = metrics([runs[s] for s in POOLED])
    blind = metrics([runs[s] for s in SEEDS["blind"]])
    published = {"repro_composetf_published_acc80": max(runs[s]["arms"]["composetf_published"]["published"]["summary"]["acc_cos80"] for s in SEEDS["published"])}
    payload = {
        "title": "Fair Transformer peers on half_icl",
        "protocol": PROTOCOL["tf_icl"],
        "pooled": pooled,
        "blind": blind,
        "published": published,
        "judgement": judge("tf_icl", {"pooled": pooled, "blind": blind, "published": published}),
        "per_seed": {s: {"params": r["params"], "train": {a: {k: v for k, v in t.items() if k != "loss_curve"} for a, t in r["train"].items()}, "arms": {a: {e: v["summary"] for e, v in sets.items()} for a, sets in r["arms"].items()}} for s, r in runs.items()},
    }
    out_path("tf_icl_peers.json").write_text(json.dumps(payload, indent=1, default=float))
    return payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=[])
    ap.add_argument("--steps-scale", type=float, default=1.0)
    ap.add_argument("--combine", action="store_true")
    ap.add_argument("--threads", type=int, default=3)
    args = ap.parse_args()
    for s in args.seeds:
        r = run_seed(s, args.steps_scale, args.threads)
        name = f"tf_icl_peers_seed{s}.json" if args.steps_scale == 1.0 else f"dev_tf_icl_peers_seed{s}.json"
        out_path(name).write_text(json.dumps(r, default=float))
    if args.combine:
        p = combine()
        print(json.dumps(p["judgement"]["claims"], indent=1))


if __name__ == "__main__":
    main()
