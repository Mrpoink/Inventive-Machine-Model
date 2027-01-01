"""Phase D1: Trajectory Kinematics Probe (G1) & Static vs Velocity Graft Probe (G2)."""

from __future__ import annotations

from datetime import datetime, timezone
import gc
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from imm_v1_11_1_stress.models import _init_weights
from imm_v1_11_1_stress.stats_utils import configure_determinism
from imm_v1_19_ext.datasets_1_19 import DEFAULT_DATASET_DIR, PAD_ID, ROOMS, VOCAB_SIZE
from imm_v1_36_scaling.micro_pools_1_36 import compute_aux_mse_v136, compute_beta_sparsity_loss_v136
from imm_v1_38_precursor.models_1_38 import (
    IMMDualSpeedTokenLayerV138,
    V138_TIERS,
    _Wave5ParallelIMMDualBaseLM,
    _build_wave5_l1_role,
    build_v138_model,
    enforce_strict_fp32,
    load_v136_gates,
)
from imm_v1_38_precursor.probes_1_38 import _build_p1_dataset, _collate_p1
from imm_v1_38_precursor.run_multiday_pure_lm_campaign import (
    CAMPAIGN_ARMS,
    PG19_CORPUS_DIR,
    S3_STATES,
    _build_s2_episode,
    _build_s3_episode,
    _load_pg19_memmaps,
)
from imm_v1_38_precursor.telemetry_1_38 import mean_std_ddof1
from imm_v1_38_stage_d import SIGNED_BY_MODEL
from imm_v1_38_stage_d.pretrained_loader import (
    STAGE_B_DIR,
    atomic_write_json,
    load_pretrained_stage_c_checkpoint,
)
from imm_v1_38_stage_d.session_persistence import build_stage_d_optimizer


@torch.no_grad()
def extract_hidden_trajectory(model: nn.Module, input_ids: torch.Tensor) -> torch.Tensor:
    """Extract per-token hidden trajectory [B, T, D] from IMM, GDN, or CausalTF without modifying weights."""
    enforce_strict_fp32()
    valid = input_ids != PAD_ID
    if isinstance(model, _Wave5ParallelIMMDualBaseLM):
        _, aux = model.forward_lm(input_ids)
        return model.ln_out(aux["h_out"])
    h = model.emb(input_ids) * valid.unsqueeze(-1).to(dtype=model.emb.weight.dtype)
    if hasattr(model, "blocks"):
        for blk in model.blocks:
            out = blk(h, valid)
            h = out[0] if isinstance(out, tuple) else out
    if hasattr(model, "ln_out"):
        h = model.ln_out(h)
    return h


@torch.no_grad()
def compute_trajectory_kinematics_g1(
    model: nn.Module,
    input_ids: torch.Tensor,
    fact_mask: torch.Tensor,
) -> dict[str, float]:
    """Probe G1: step-to-step linear/orthogonal R^2, turning curvature, and entity-update velocity SNR."""
    h = extract_hidden_trajectory(model, input_ids).to(dtype=torch.float64)
    b, t_len, d = h.shape
    half = b // 2
    if half < 1:
        half = 1

    h_prev = h[:, :-1, :].reshape(-1, d)
    h_next = h[:, 1:, :].reshape(-1, d)
    n_tr = half * (t_len - 1)
    x_tr, y_tr = h_prev[:n_tr], h_next[:n_tr]
    x_ev = h_prev[n_tr:] if n_tr < h_prev.shape[0] else x_tr
    y_ev = h_next[n_tr:] if n_tr < h_next.shape[0] else y_tr

    # Linear operator W_lin via ridge regression
    xtx = torch.matmul(x_tr.T, x_tr) + 1e-4 * torch.eye(d, dtype=torch.float64, device=h.device)
    xty = torch.matmul(x_tr.T, y_tr)
    w_lin = torch.linalg.solve(xtx, xty)
    y_hat_lin = torch.matmul(x_ev, w_lin)
    ss_res_lin = ((y_ev - y_hat_lin) ** 2).sum()
    ss_tot = ((y_ev - y_ev.mean(dim=0, keepdim=True)) ** 2).sum() + 1e-8
    r2_linear = float((1.0 - ss_res_lin / ss_tot).item())

    # Orthogonal operator Q_orth via Procrustes SVD + optimal scalar scale
    u_svd, _, vh_svd = torch.linalg.svd(xty, full_matrices=False)
    q_orth = torch.matmul(u_svd, vh_svd)
    y_proj_orth = torch.matmul(x_ev, q_orth)
    alpha_orth = (y_ev * y_proj_orth).sum() / ((y_proj_orth ** 2).sum() + 1e-8)
    ss_res_orth = ((y_ev - alpha_orth * y_proj_orth) ** 2).sum()
    r2_orth = float((1.0 - ss_res_orth / ss_tot).item())

    # Discrete turning curvature between consecutive velocities v_t = h_t - h_{t-1}
    vel = h[:, 1:, :] - h[:, :-1, :]
    v1 = vel[:, :-1, :]
    v2 = vel[:, 1:, :]
    cos_ang = F.cosine_similarity(v1, v2, dim=-1, eps=1e-6) * 0.9999
    turning_rad = torch.acos(cos_ang)
    mean_curvature_rad = float(turning_rad.mean().item())

    # Entity-update velocity SNR: fact positions vs non-fact positions
    v_norm2 = (vel ** 2).sum(dim=-1)
    fm = fact_mask[:, 1:].to(dtype=torch.bool)
    n_f = fm.sum().to(dtype=torch.float64) + 1e-8
    n_bg = (~fm).sum().to(dtype=torch.float64) + 1e-8
    e_fact = (v_norm2 * fm.to(dtype=torch.float64)).sum() / n_f
    e_bg = (v_norm2 * (~fm).to(dtype=torch.float64)).sum() / n_bg
    snr_linear = float((e_fact / (e_bg + 1e-8)).item())
    snr_db = float(10.0 * math.log10(snr_linear + 1e-8))

    return {
        "r2_linear": r2_linear,
        "r2_orthogonal": r2_orth,
        "turning_curvature_rad": mean_curvature_rad,
        "entity_velocity_snr": snr_linear,
        "entity_velocity_snr_db": snr_db,
    }


class CausalTFIMMVelocityGraft(nn.Module):
    """Probe G2: Frozen CausalTF hidden states grafted into an IMM L1 cabinet (Static vs Velocity)."""

    def __init__(
        self,
        frozen_tf: nn.Module,
        tier_name: str = "S_250k",
        use_velocity: bool = True,
        ema_alpha: float = 0.25,
        n_classes: int = VOCAB_SIZE,
    ) -> None:
        super().__init__()
        self.frozen_tf = frozen_tf
        for p in self.frozen_tf.parameters():
            p.requires_grad_(False)
        self.frozen_tf.eval()

        self.tier_name = str(tier_name)
        self.use_velocity = bool(use_velocity)
        self.ema_alpha = float(ema_alpha)
        tcfg = V138_TIERS[self.tier_name]
        self.d_model = int(tcfg["d_model"])
        self.h_cab = int(tcfg["H_cab"])
        in_dim = self.d_model * 3 if self.use_velocity else self.d_model
        self.proj = nn.Linear(in_dim, self.d_model, bias=False)
        self.ln_in = nn.LayerNorm(self.d_model)
        g = load_v136_gates()
        role_l1 = _build_wave5_l1_role(g, c_marshal=7.2, b_open=0.55, b_bar=-0.50, beta_sparsity=1e-3)
        self.layers = nn.ModuleList(
            [
                IMMDualSpeedTokenLayerV138(
                    d_model=self.d_model,
                    h_cab=self.h_cab,
                    ff_dim=int(tcfg["ff_cab_w5"]),
                    role_cfg=role_l1,
                    k_stages=int(g.get("k_stages", 10)),
                    k_cab=int(g.get("k_cab", 8)),
                    d_key=int(g.get("d_key", 16)),
                    d_val=int(g.get("d_val", 32)),
                    temp_r=6.0,
                    ckpt_stride=16,
                )
            ]
        )
        _init_weights(self.layers[0])
        self.layers[0].post_init_layer()
        with torch.no_grad():
            self.layers[0].out_proj_lie.weight.mul_(0.75)
            self.layers[0].out_proj_kv.weight.mul_(0.75)
            if self.layers[0].ff2 is not None:
                self.layers[0].ff2.weight.mul_(0.75)
        self.ln_out = nn.LayerNorm(self.d_model)
        self.readout = nn.Linear(self.d_model, int(n_classes), bias=False)

    def _compute_kinematic_features(self, h: torch.Tensor) -> torch.Tensor:
        if not self.use_velocity:
            return h
        b, t_len, d = h.shape
        h_shift = torch.cat([torch.zeros(b, 1, d, device=h.device, dtype=h.dtype), h[:, :-1, :]], dim=1)
        vel = h - h_shift
        ema_list: list[torch.Tensor] = []
        ema_cur = torch.zeros(b, d, device=h.device, dtype=h.dtype)
        a = self.ema_alpha
        for ti in range(t_len):
            ema_cur = (1.0 - a) * ema_cur + a * h[:, ti, :]
            ema_list.append(ema_cur)
        h_ema = torch.stack(ema_list, dim=1)
        innov = h - h_ema
        return torch.cat([h, vel, innov], dim=-1)

    def forward_lm(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, dict[str, Any]]:
        enforce_strict_fp32()
        valid = input_ids != PAD_ID
        with torch.no_grad():
            h_tf = extract_hidden_trajectory(self.frozen_tf, input_ids)
        feats = self._compute_kinematic_features(h_tf)
        h_cab_in = self.ln_in(self.proj(feats)) * valid.unsqueeze(-1).to(dtype=feats.dtype)
        h_l1, st = self.layers[0](h_cab_in, valid, init_state=None, eager_reference=False)
        logits = self.readout(self.ln_out(h_l1))
        return logits, {"h_out": h_l1, "next_states": [st]}


def _train_eval_probe_p1(
    model: nn.Module,
    p1_exs: list[Any],
    n_steps: int,
    lr_base: float,
    dev: torch.device,
    seed: int,
) -> dict[str, Any]:
    configure_determinism(seed)
    opt = build_stage_d_optimizer(model, lr_base=lr_base, weight_decay=0.01, fix_l0_ff2_mup=True)
    n_half = len(p1_exs) // 2
    tr_exs = p1_exs[:n_half]
    ev_exs = p1_exs[n_half:]
    rng = np.random.default_rng(int(seed) * 41 + 3)

    model.train()
    bs = 4
    for _ in range(int(n_steps)):
        idxs = rng.integers(0, len(tr_exs), size=bs)
        batch = [tr_exs[int(i)] for i in idxs]
        x, t_pos, tgt = _collate_p1(batch, dev)
        opt.zero_grad(set_to_none=True)
        lg, _ = model.forward_lm(x)
        lg_pos = lg[torch.arange(bs, device=dev), t_pos]
        loss = F.cross_entropy(lg_pos, tgt)
        loss = loss + compute_aux_mse_v136(model, 0.15, 0.0) + compute_beta_sparsity_loss_v136(model)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    model.eval()
    by_lag: dict[str, list[float]] = {}
    with torch.no_grad():
        x_ev, t_pos_ev, tgt_ev = _collate_p1(ev_exs, dev)
        lg_ev, _ = model.forward_lm(x_ev)
        ev_rows = torch.arange(len(ev_exs), device=dev)
        preds = lg_ev[ev_rows, t_pos_ev].topk(1, dim=-1).indices.squeeze(-1)
        for bi, ex in enumerate(ev_exs):
            lag_k = str(int(ex.lag_d))
            hit = 1.0 if int(preds[bi].item()) == int(tgt_ev[bi].item()) else 0.0
            by_lag.setdefault(lag_k, []).append(hit)
    lag_acc = {k: float(sum(v) / len(v)) for k, v in sorted(by_lag.items(), key=lambda kv: int(kv[0]))}
    mean_acc = float(sum(lag_acc.values()) / len(lag_acc)) if lag_acc else 0.0
    return {"p1_mean_acc": mean_acc, "p1_by_lag": lag_acc}


def _train_eval_s2_s3(
    model: nn.Module,
    tok: Tokenizer,
    pg_mms: dict[str, np.memmap],
    n_steps: int,
    n_eval: int,
    lr_base: float,
    dev: torch.device,
    seed: int,
    ctx_len: int = 128,
) -> dict[str, float]:
    configure_determinism(seed)
    opt = build_stage_d_optimizer(model, lr_base=lr_base, weight_decay=0.01, fix_l0_ff2_mup=True)
    room_ids = [int(tok.encode(" " + r).ids[0]) for r in ROOMS]
    state_ids = [int(tok.encode(" " + s).ids[0]) for s in S3_STATES]
    rng = np.random.default_rng(int(seed) * 73 + 9)
    tr_eps = [
        (_build_s2_episode if (i % 2 == 0) else _build_s3_episode)(tok, pg_mms["train"], int(ctx_len), rng)
        for i in range(n_steps * 2)
    ]

    model.train()
    bs = 2
    for st in range(int(n_steps)):
        batch = tr_eps[st * bs : (st + 1) * bs]
        mlen = 0
        for ep in batch:
            if len(ep["full_ids"]) > mlen:
                mlen = len(ep["full_ids"])
        arr = np.full((bs, mlen), PAD_ID, dtype=np.int64)
        am = np.zeros((bs, mlen), dtype=bool)
        for bi, ep in enumerate(batch):
            n = len(ep["full_ids"])
            arr[bi, :n] = ep["full_ids"]
            am[bi, :n] = ep["ans_tok_mask"]
        inp = torch.from_numpy(arr).to(dev)
        ans_m = torch.from_numpy(am).to(dev)
        opt.zero_grad(set_to_none=True)
        lg, _ = model.forward_lm(inp)
        pred = lg[:, :-1, :].reshape(-1, lg.shape[-1])
        tgt = inp[:, 1:].reshape(-1)
        m = ans_m[:, 1:].reshape(-1) & (tgt != PAD_ID)
        loss = F.cross_entropy(pred[m], tgt[m])
        loss = loss + compute_aux_mse_v136(model, 0.15, 0.0) + compute_beta_sparsity_loss_v136(model)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    model.eval()
    scores: dict[str, float] = {}
    with torch.no_grad():
        for name, bld, cids, kidx in [
            ("s2_acc", _build_s2_episode, room_ids, "target_room_idx"),
            ("s3_acc", _build_s3_episode, state_ids, "target_state_idx"),
        ]:
            hits = 0
            for _ in range(int(n_eval)):
                ex = bld(tok, pg_mms["test"], int(ctx_len), rng)
                pt = torch.tensor(ex["prompt_ids"], dtype=torch.long, device=dev).unsqueeze(0)
                lg, _ = model.forward_lm(pt)
                pred_idx = int(lg[0, -1, cids].topk(1, dim=-1).indices.item())
                if pred_idx == int(ex[kidx]):
                    hits += 1
            scores[name] = float(hits / float(n_eval))
    return scores


def run_phase_d1(
    out_dir: Path,
    dev: torch.device,
    smoke: bool = False,
    tier: str = "S_250k",
    seeds: tuple[int, ...] = (101, 102, 103),
    stageb_dir: Path | None = None,
    *,
    require_pretrained: bool = False,
) -> dict[str, Any]:
    """Execute Phase D1: Probe G1 (Trajectory Kinematics) & Probe G2 (Static vs Velocity Graft vs Native)."""
    t0 = time.perf_counter()
    tok = Tokenizer.from_file(str(DEFAULT_DATASET_DIR / "tokenizer_1_19.json"))
    pg_mms = _load_pg19_memmaps(PG19_CORPUS_DIR)
    if smoke:
        tier = "XS_125k"
        seeds = (101,)
        g1_n = 2
        p1_steps = 1
        s2_steps = 1
        s2_eval = 1
        p1_lags = (1, 2, 4, 6)
        p1_n_per_lag = 1
        s2_ctx = 32
        g1_arms = (
            ("IMM-PureLM", "arch5_dft64_2rot1stat_bbarneg_par_l1_tied_p1"),
            ("CausalTF-RoPE-Fair-LM", "causal_tf_rope_fair_lm"),
        )
    else:
        g1_n = 16
        p1_steps = 40
        s2_steps = 64
        s2_eval = 32
        p1_lags = (1, 2, 4, 6, 9, 12, 15, 16, 17, 24)
        p1_n_per_lag = 6
        s2_ctx = 128
        g1_arms = CAMPAIGN_ARMS

    rng = np.random.default_rng(7711)
    s2_eps = [_build_s2_episode(tok, pg_mms["val"], s2_ctx, rng) for _ in range(g1_n)]
    mlen = 0
    for ep in s2_eps:
        if len(ep["prompt_ids"]) > mlen:
            mlen = len(ep["prompt_ids"])
    arr = np.full((g1_n, mlen), PAD_ID, dtype=np.int64)
    fm = np.zeros((g1_n, mlen), dtype=bool)
    for bi, ep in enumerate(s2_eps):
        n = len(ep["prompt_ids"])
        arr[bi, :n] = ep["prompt_ids"]
        fm[bi, :n] = ep["fact_tok_mask"]
    g1_ids = torch.from_numpy(arr).to(dev)
    g1_fmask = torch.from_numpy(fm).to(dev)

    g1_results: dict[str, Any] = {}
    for arm, cand in g1_arms:
        mod = build_v138_model(cand, tier_name=tier, device=dev)
        if require_pretrained or stageb_dir is not None:
            load_pretrained_stage_c_checkpoint(
                mod, tier, arm, seeds[0], stageb_dir, dev, require_pretrained=require_pretrained
            )
        mod.eval()
        g1_results[arm] = compute_trajectory_kinematics_g1(mod, g1_ids, g1_fmask)

    lr_base = float(V138_TIERS[tier]["lr_base"])
    g2_by_arm: dict[str, list[dict[str, Any]]] = {"StaticGraft": [], "VelocityGraft": [], "Native-IMM-PureLM": []}
    for seed in seeds:
        p1_exs = _build_p1_dataset(
            lags_d=list(p1_lags),
            phases=[0] if smoke else [0, 1, 7, 14, 15],
            seed=int(seed),
            n_per_pair=p1_n_per_lag,
            n_single_block_lt16=0 if smoke else 4,
        )
        frozen_tf = build_v138_model("causal_tf_rope_fair_lm", tier_name=tier, device=dev)
        if require_pretrained or stageb_dir is not None:
            load_pretrained_stage_c_checkpoint(
                frozen_tf,
                tier,
                "CausalTF-RoPE-Fair-LM",
                seed,
                stageb_dir,
                dev,
                require_pretrained=require_pretrained,
            )
        static_m = CausalTFIMMVelocityGraft(frozen_tf, tier_name=tier, use_velocity=False).to(dev)
        vel_m = CausalTFIMMVelocityGraft(frozen_tf, tier_name=tier, use_velocity=True).to(dev)
        native_m = build_v138_model("arch5_dft64_2rot1stat_bbarneg_par_l1_tied_p1", tier_name=tier, device=dev)
        if require_pretrained or stageb_dir is not None:
            load_pretrained_stage_c_checkpoint(
                native_m,
                tier,
                "IMM-PureLM",
                seed,
                stageb_dir,
                dev,
                require_pretrained=require_pretrained,
            )

        for name, mod in [
            ("StaticGraft", static_m),
            ("VelocityGraft", vel_m),
            ("Native-IMM-PureLM", native_m),
        ]:
            p1_r = _train_eval_probe_p1(mod, p1_exs, p1_steps, lr_base, dev, seed)
            s23_r = _train_eval_s2_s3(mod, tok, pg_mms, s2_steps, s2_eval, lr_base, dev, seed, ctx_len=s2_ctx)
            g2_by_arm[name].append({"seed": int(seed), **p1_r, **s23_r})

    g2_summary: dict[str, Any] = {}
    for arm_n, rows in g2_by_arm.items():
        g2_summary[arm_n] = {
            "p1_mean_acc": mean_std_ddof1([r["p1_mean_acc"] for r in rows]),
            "s2_acc": mean_std_ddof1([r["s2_acc"] for r in rows]),
            "s3_acc": mean_std_ddof1([r["s3_acc"] for r in rows]),
        }

    report = {
        "schema": "imm_v1_38_stage_d_d1_kinematics_v1",
        "signed_by_model": SIGNED_BY_MODEL,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "smoke": bool(smoke),
        "tier": tier,
        "wall_s": float(time.perf_counter() - t0),
        "probe_g1_trajectory_kinematics": g1_results,
        "probe_g2_graft_vs_native": {"summary_ddof1": g2_summary, "per_seed": g2_by_arm},
    }
    out_p = out_dir / "phase_d1_report.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def run_phase_d1_v2_pretrained(
    out_dir: Path,
    dev: torch.device,
    *,
    stageb_dir: Path = STAGE_B_DIR,
    require_pretrained: bool = True,
    tiers: tuple[str, ...] = ("M_1M", "L_4M", "XL_10M"),
    seeds: tuple[int, ...] = (101, 102, 103),
    verify_pg19: bool = True,
) -> dict[str, Any]:
    """Execute warm-started Phase D1_v2 across Stage-C checkpoints (M_1M, L_4M, XL_10M x N=3)."""
    enforce_strict_fp32()
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_p = out_dir / "phase_d1_v2_pretrained_report.json"

    tok = Tokenizer.from_file(str(DEFAULT_DATASET_DIR / "tokenizer_1_19.json"))
    pg_mms = _load_pg19_memmaps(PG19_CORPUS_DIR)

    g1_n = 16
    p1_steps = 40
    s2_steps = 64
    s2_eval = 32
    p1_lags = (1, 2, 4, 6, 9, 12, 15, 16, 17, 24)
    p1_n_per_lag = 6
    s2_ctx = 128

    rng = np.random.default_rng(7711)
    s2_eps = [_build_s2_episode(tok, pg_mms["val"], s2_ctx, rng) for _ in range(g1_n)]
    mlen = 0
    for ep in s2_eps:
        if len(ep["prompt_ids"]) > mlen:
            mlen = len(ep["prompt_ids"])
    arr = np.full((g1_n, mlen), PAD_ID, dtype=np.int64)
    fm = np.zeros((g1_n, mlen), dtype=bool)
    for bi, ep in enumerate(s2_eps):
        n = len(ep["prompt_ids"])
        arr[bi, :n] = ep["prompt_ids"]
        fm[bi, :n] = ep["fact_tok_mask"]
    g1_ids = torch.from_numpy(arr).to(dev)
    g1_fmask = torch.from_numpy(fm).to(dev)

    g1_per_tier: dict[str, Any] = {}
    g1_summary: dict[str, Any] = {}
    g2_per_tier: dict[str, Any] = {}
    g2_summary: dict[str, Any] = {}

    for tier in tiers:
        lr_base = float(V138_TIERS[tier]["lr_base"])
        g1_tier_rows: list[dict[str, Any]] = []
        for arm, cand in CAMPAIGN_ARMS:
            for seed in seeds:
                configure_determinism(seed)
                mod = build_v138_model(cand, tier_name=tier, device=dev)
                ckpt_meta = load_pretrained_stage_c_checkpoint(
                    mod,
                    tier,
                    arm,
                    seed,
                    stageb_dir,
                    dev,
                    require_pretrained=require_pretrained,
                    pg_mms=(pg_mms if verify_pg19 else None),
                )
                mod.eval()
                g1_m = compute_trajectory_kinematics_g1(mod, g1_ids, g1_fmask)
                g1_tier_rows.append(
                    {
                        "tier": tier,
                        "arm": arm,
                        "seed": int(seed),
                        "ckpt_meta": ckpt_meta,
                        **g1_m,
                    }
                )
                del mod
                gc.collect()
                if dev.type == "cuda":
                    torch.cuda.empty_cache()

        g1_per_tier[tier] = g1_tier_rows
        g1_summary[tier] = {}
        for arm, _ in CAMPAIGN_ARMS:
            arows = [r for r in g1_tier_rows if r["arm"] == arm]
            g1_summary[tier][arm] = {
                "r2_linear": mean_std_ddof1([r["r2_linear"] for r in arows]),
                "r2_orthogonal": mean_std_ddof1([r["r2_orthogonal"] for r in arows]),
                "turning_curvature_rad": mean_std_ddof1([r["turning_curvature_rad"] for r in arows]),
                "entity_velocity_snr_db": mean_std_ddof1([r["entity_velocity_snr_db"] for r in arows]),
            }

        g2_by_arm: dict[str, list[dict[str, Any]]] = {
            "StaticGraft": [],
            "VelocityGraft": [],
            "Native-IMM-PureLM": [],
        }
        for seed in seeds:
            p1_exs = _build_p1_dataset(
                lags_d=list(p1_lags),
                phases=[0, 1, 7, 14, 15],
                seed=int(seed),
                n_per_pair=p1_n_per_lag,
                n_single_block_lt16=4,
            )
            frozen_tf = build_v138_model("causal_tf_rope_fair_lm", tier_name=tier, device=dev)
            tf_ckpt_meta = load_pretrained_stage_c_checkpoint(
                frozen_tf,
                tier,
                "CausalTF-RoPE-Fair-LM",
                seed,
                stageb_dir,
                dev,
                require_pretrained=require_pretrained,
            )
            static_m_p1 = CausalTFIMMVelocityGraft(frozen_tf, tier_name=tier, use_velocity=False).to(dev)
            static_m_s2 = CausalTFIMMVelocityGraft(frozen_tf, tier_name=tier, use_velocity=False).to(dev)
            vel_m_p1 = CausalTFIMMVelocityGraft(frozen_tf, tier_name=tier, use_velocity=True).to(dev)
            vel_m_s2 = CausalTFIMMVelocityGraft(frozen_tf, tier_name=tier, use_velocity=True).to(dev)

            native_m_p1 = build_v138_model("arch5_dft64_2rot1stat_bbarneg_par_l1_tied_p1", tier_name=tier, device=dev)
            imm_ckpt_meta = load_pretrained_stage_c_checkpoint(
                native_m_p1,
                tier,
                "IMM-PureLM",
                seed,
                stageb_dir,
                dev,
                require_pretrained=require_pretrained,
            )
            native_m_s2 = build_v138_model("arch5_dft64_2rot1stat_bbarneg_par_l1_tied_p1", tier_name=tier, device=dev)
            load_pretrained_stage_c_checkpoint(
                native_m_s2,
                tier,
                "IMM-PureLM",
                seed,
                stageb_dir,
                dev,
                require_pretrained=require_pretrained,
            )

            for name, m_p1, m_s2, c_meta in [
                ("StaticGraft", static_m_p1, static_m_s2, tf_ckpt_meta),
                ("VelocityGraft", vel_m_p1, vel_m_s2, tf_ckpt_meta),
                ("Native-IMM-PureLM", native_m_p1, native_m_s2, imm_ckpt_meta),
            ]:
                p1_r = _train_eval_probe_p1(m_p1, p1_exs, p1_steps, lr_base, dev, seed)
                s23_r = _train_eval_s2_s3(m_s2, tok, pg_mms, s2_steps, s2_eval, lr_base, dev, seed, ctx_len=s2_ctx)
                g2_by_arm[name].append({"seed": int(seed), "ckpt_meta": c_meta, **p1_r, **s23_r})

            del frozen_tf, static_m_p1, static_m_s2, vel_m_p1, vel_m_s2, native_m_p1, native_m_s2
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()

        g2_per_tier[tier] = g2_by_arm
        g2_summary[tier] = {}
        for arm_n, rows in g2_by_arm.items():
            g2_summary[tier][arm_n] = {
                "p1_mean_acc": mean_std_ddof1([r["p1_mean_acc"] for r in rows]),
                "s2_acc": mean_std_ddof1([r["s2_acc"] for r in rows]),
                "s3_acc": mean_std_ddof1([r["s3_acc"] for r in rows]),
            }

        partial = {
            "schema": "imm_v1_38_stage_d_d1_kinematics_v1",
            "label": "PRETRAINED_CONFIRMATORY",
            "signed_by_model": SIGNED_BY_MODEL,
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "require_pretrained": bool(require_pretrained),
            "tiers": list(tiers),
            "tiers_completed": list(g1_summary.keys()),
            "wall_s": float(time.perf_counter() - t0),
            "probe_g1_summary_ddof1": g1_summary,
            "probe_g1_per_tier": g1_per_tier,
            "probe_g2_summary_ddof1": g2_summary,
            "probe_g2_per_tier": g2_per_tier,
        }
        atomic_write_json(out_p, partial)

    report = {
        "schema": "imm_v1_38_stage_d_d1_kinematics_v1",
        "label": "PRETRAINED_CONFIRMATORY",
        "signed_by_model": SIGNED_BY_MODEL,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "require_pretrained": bool(require_pretrained),
        "tiers": list(tiers),
        "tiers_completed": list(g1_summary.keys()),
        "wall_s": float(time.perf_counter() - t0),
        "probe_g1_summary_ddof1": g1_summary,
        "probe_g1_per_tier": g1_per_tier,
        "probe_g2_summary_ddof1": g2_summary,
        "probe_g2_per_tier": g2_per_tier,
    }
    atomic_write_json(out_p, report)
    return report
