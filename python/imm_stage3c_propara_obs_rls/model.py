"""Stage 3c E_obs-Filtered Affine StableMatrix RLS Model & Prequential MDL on ProPara."""

from __future__ import annotations

import os
import time
from collections import defaultdict
from typing import Any, Literal

import numpy as np
import torch
from torch import nn

from imm_stage3a_realworld.dataset import (
    ENT,
    MAX_LEN,
    N_STATE,
    PAD,
    SEP,
    STATE_ABSENT,
    UNK,
    ProParaBundle,
)
from imm_stage3a_realworld.score import accuracy, auroc, macro_f1, nll_from_logits, score_predictions
from imm_stage3b_propara_rls.model import (
    D_MODEL,
    D_MU,
    D_SIGMA,
    EMB_STD,
    H_DIM,
    NON_EMB_HI,
    NON_EMB_LO,
    N_OPS,
    OTHER_STD,
    S_INIT,
    StableTransition,
    Trunk,
    bind_row_norm,
    device_report,
    get_device,
    group_trajectories,
    restore_row_norm,
    seed_torch,
    set_device,
)

Arm3cName = Literal["obs_rls", "obs_rls_entmasked"]

FF_SIGMA = 168
FF_OBS = 64


def mask_entity_prefix_tokens(tokens: torch.Tensor) -> torch.Tensor:
    """Mask ONLY <entity> tokens strictly between [ENT] (pos 0) and first [SEP] token."""
    sep_pos = (tokens == SEP).to(torch.long).argmax(dim=-1, keepdim=True)  # [..., 1]
    pos_idx = torch.arange(tokens.shape[-1], device=tokens.device).view(*([1] * (tokens.dim() - 1)), -1)
    prefix_mask = (pos_idx > 0) & (pos_idx < sep_pos) & (tokens != PAD)
    return torch.where(prefix_mask, torch.full_like(tokens, UNK), tokens)


class ObsFilteredProParaRLSModel(nn.Module):
    """Affine-in-m StableMatrix with full-clause E_obs observation filtering on ProPara."""

    def __init__(
        self,
        vocab_size: int,
        n_train_entities: int,
        *,
        ent_masked_sigma: bool = False,
        ff_sigma: int = FF_SIGMA,
        ff_obs: int = FF_OBS,
        d_sigma: int = D_SIGMA,
        d_mu: int = D_MU,
        h_dim: int = H_DIM,
        n_ops: int = N_OPS,
        s_init: float = S_INIT,
    ) -> None:
        super().__init__()
        self.d_sigma = int(d_sigma)
        self.d_mu = int(d_mu)
        self.ent_masked_sigma = bool(ent_masked_sigma)

        self.emb = nn.Embedding(int(vocab_size), D_MODEL, padding_idx=PAD)
        self.pos = nn.Embedding(MAX_LEN, D_MODEL)

        self.sigma_trunk = Trunk(ff=ff_sigma)
        self.w_sigma = nn.Linear(D_MODEL, self.d_sigma, bias=False)
        self.ln_sigma = nn.LayerNorm(self.d_sigma)

        self.obs_trunk = Trunk(ff=ff_obs)
        self.w_obs = nn.Linear(D_MODEL, self.d_sigma, bias=False)
        self.ln_obs = nn.LayerNorm(self.d_sigma)

        self.w_g = nn.Linear(self.d_sigma, self.d_sigma, bias=True)
        self.w_phi = nn.Linear(self.d_mu, self.d_sigma, bias=False)
        self.transition = StableTransition(
            d_sigma=self.d_sigma, h_dim=h_dim, n_ops=n_ops, n_classes=N_STATE, s_init=s_init
        )
        # Unconstrained entity vectors (free norm, initialized std=0.2)
        self.entity_bank = nn.Embedding(int(n_train_entities), self.d_mu)

        for name, param in self.named_parameters():
            if name.endswith(".s") or name == "s":
                continue
            if "ln_" in name:
                if name.endswith("weight"):
                    nn.init.ones_(param)
                else:
                    nn.init.zeros_(param)
                continue
            if ".emb." in name or name.startswith("emb.") or ".pos." in name or name.startswith("pos.") or "entity_bank" in name:
                if param.dim() >= 2:
                    nn.init.normal_(param, mean=0.0, std=EMB_STD)
                else:
                    nn.init.zeros_(param)
            else:
                if param.dim() >= 2:
                    nn.init.normal_(param, mean=0.0, std=OTHER_STD)
                else:
                    nn.init.zeros_(param)
        bind_row_norm(self)

    def encode_sigma(self, tokens_flat: torch.Tensor) -> torch.Tensor:
        inp = mask_entity_prefix_tokens(tokens_flat) if self.ent_masked_sigma else tokens_flat
        pad_mask = inp.eq(PAD)
        pos = torch.arange(inp.shape[1], device=inp.device).clamp(max=MAX_LEN - 1)
        hidden = self.emb(inp) + self.pos(pos)
        return self.ln_sigma(self.w_sigma(self.sigma_trunk(hidden, pad_mask)))

    def encode_obs_full(self, tokens_flat: torch.Tensor) -> torch.Tensor:
        """Full-clause E_obs encoder receiving ALL tokens with zero span/prefix masks."""
        pad_mask = tokens_flat.eq(PAD)
        pos = torch.arange(tokens_flat.shape[1], device=tokens_flat.device).clamp(max=MAX_LEN - 1)
        hidden = self.emb(tokens_flat) + self.pos(pos)
        return self.ln_obs(self.w_obs(self.obs_trunk(hidden, pad_mask)))

    def affine_parts(self, tokens: torch.Tensor) -> dict[str, torch.Tensor]:
        b, t_len, length = tokens.shape
        flat_tok = tokens.reshape(b * t_len, length)
        sigma = self.encode_sigma(flat_tok).view(b, t_len, self.d_sigma)
        obs_q = self.encode_obs_full(flat_tok).view(b, t_len, self.d_sigma)
        g_t = torch.sigmoid(self.w_g(sigma))
        ops = self.transition.bank.operators()
        w_phi = self.w_phi.weight

        h = torch.zeros(b, self.transition.h_dim, device=tokens.device, dtype=sigma.dtype)
        b_prev = torch.zeros(b, self.d_sigma, device=tokens.device, dtype=sigma.dtype)
        b_list, B_list, alpha_list, mixed_list = [], [], [], []
        for t in range(t_len):
            s_t = sigma[:, t, :]
            h = self.transition.gru(torch.cat([s_t, s_t - b_prev], dim=-1), h)
            alpha = torch.softmax(self.transition.w_alpha(h), dim=-1)
            mixed = torch.einsum("br,rij->bij", alpha, ops)
            b_t = torch.bmm(mixed, s_t.unsqueeze(-1)).squeeze(-1)
            scaled_phi = g_t[:, t, :].unsqueeze(-1) * w_phi.unsqueeze(0)
            B_t = torch.bmm(mixed, scaled_phi)
            b_prev = b_t
            b_list.append(b_t)
            B_list.append(B_t)
            alpha_list.append(alpha)
            mixed_list.append(mixed)

        return {
            "sigma": sigma,
            "obs_q": obs_q,
            "b": torch.stack(b_list, dim=1),
            "B": torch.stack(B_list, dim=1),
            "alphas": torch.stack(alpha_list, dim=1),
            "mixed": torch.stack(mixed_list, dim=1),
        }

    def predict_with_m(self, b_t: torch.Tensor, B_t: torch.Tensor, m: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        sigma_hat = b_t + torch.einsum("...ij,...j->...i", B_t, m)
        logits = self.transition.readout(sigma_hat)
        return sigma_hat, logits


def param_breakdown(model: ObsFilteredProParaRLSModel) -> dict[str, int]:
    total = emb = ent_bank = non_emb = 0
    for name, p in model.named_parameters():
        n = int(p.numel())
        total += n
        if name.endswith("emb.weight") or name.endswith("pos.weight"):
            emb += n
        elif "entity_bank" in name:
            ent_bank += n
        else:
            non_emb += n
    return {"total": total, "emb": emb, "entity_bank": ent_bank, "non_emb": non_emb}


def assert_non_emb_band(model: ObsFilteredProParaRLSModel) -> dict[str, int]:
    rep = param_breakdown(model)
    if not (NON_EMB_LO <= rep["non_emb"] <= NON_EMB_HI):
        raise RuntimeError(f"3c non_emb={rep['non_emb']} outside [{NON_EMB_LO}, {NON_EMB_HI}]")
    return rep


def precache_trajs_gpu(trajs: list[dict[str, Any]], device: torch.device) -> dict[str, torch.Tensor]:
    n = len(trajs)
    t_max = max(tr["length"] for tr in trajs)
    tokens = np.full((n, t_max, MAX_LEN), PAD, dtype=np.int64)
    next_y = np.full((n, t_max), -100, dtype=np.int64)
    cur_y = np.full((n, t_max), -100, dtype=np.int64)
    mask = np.zeros((n, t_max), dtype=bool)
    ent_ids = np.asarray([tr["ent_id"] for tr in trajs], dtype=np.int64)
    for i, tr in enumerate(trajs):
        t = tr["length"]
        tokens[i, :t] = tr["tokens"]
        next_y[i, :t] = tr["next_y"]
        cur_y[i, :t] = tr["cur_y"]
        mask[i, :t] = True
    return {
        "tokens": torch.tensor(tokens, dtype=torch.long, device=device),
        "next_y": torch.tensor(next_y, dtype=torch.long, device=device),
        "cur_y": torch.tensor(cur_y, dtype=torch.long, device=device),
        "mask": torch.tensor(mask, dtype=torch.bool, device=device),
        "ent_ids": torch.tensor(ent_ids, dtype=torch.long, device=device),
    }


def compute_loss_cached(
    model: ObsFilteredProParaRLSModel,
    tokens: torch.Tensor,
    next_y: torch.Tensor,
    cur_y: torch.Tensor,
    mask: torch.Tensor,
    ent_ids: torch.Tensor,
    *,
    fit: dict[str, Any],
    use_nuc: bool,
    scramble_cur_y: bool = False,
) -> torch.Tensor:
    if scramble_cur_y:
        _ = (cur_y + 1) % N_STATE
    parts = model.affine_parts(tokens)
    m_e = model.entity_bank(ent_ids)
    m_seq = m_e.unsqueeze(1).expand(-1, tokens.shape[1], -1)
    z_hat, logits_m = model.predict_with_m(parts["b"], parts["B"], m_seq)
    logits_b = model.transition.readout(parts["b"])

    ce_m = nn.functional.cross_entropy(logits_m.reshape(-1, N_STATE), next_y.reshape(-1), ignore_index=-100)
    ce_b = nn.functional.cross_entropy(logits_b.reshape(-1, N_STATE), next_y.reshape(-1), ignore_index=-100)

    valid_pair = mask[:, :-1] & mask[:, 1:]
    if tokens.shape[1] >= 2 and bool(valid_pair.any()):
        pred_next = z_hat[:, :-1, :][valid_pair]
        target_q = parts["obs_q"][:, 1:, :][valid_pair]
        sc_mse = nn.functional.mse_loss(pred_next, target_q.detach())
        obs_logits = model.transition.readout(target_q)
        # Sentence t+1's realized state IS next_y[t] (zero current-step labels!)
        obs_tgt = next_y[:, :-1][valid_pair]
        ce_obs = nn.functional.cross_entropy(obs_logits, obs_tgt)
    else:
        sc_mse = torch.zeros((), device=tokens.device, dtype=ce_m.dtype)
        ce_obs = torch.zeros((), device=tokens.device, dtype=ce_m.dtype)

    reg_m = (m_e ** 2).mean()
    loss = (
        ce_m
        + float(fit["beta_b"]) * ce_b
        + float(fit["beta_obs"]) * ce_obs
        + float(fit["beta_sc"]) * sc_mse
        + float(fit["beta_m_reg"]) * reg_m
    )
    if use_nuc:
        nuc = float(fit["lambda_nuc"]) * (
            torch.linalg.svdvals(model.entity_bank.weight).sum()
            + torch.linalg.svdvals(model.w_phi.weight).sum()
        )
        loss = loss + nuc
    return loss


def train_arm_3c(
    bundle: ProParaBundle,
    arm: Arm3cName,
    gates: dict[str, Any],
    seed: int,
) -> tuple[ObsFilteredProParaRLSModel, dict[str, int], dict[str, Any]]:
    device = get_device()
    fit = gates["fit"]
    arm_seed = int(gates["arm_seed"]) + (0 if arm == "obs_rls" else 1000)
    seed_torch(10_000 * int(seed) + arm_seed)

    train_ents = sorted(bundle.train_entities)
    entity_to_id = {e: i for i, e in enumerate(train_ents)}
    model = ObsFilteredProParaRLSModel(
        bundle.vocab_size,
        len(train_ents),
        ent_masked_sigma=(arm == "obs_rls_entmasked"),
        ff_sigma=int(gates["ff_sigma"]),
        ff_obs=int(gates["ff_obs"]),
        d_sigma=int(gates["d_sigma"]),
        d_mu=int(gates["d_mu"]),
        h_dim=int(gates["h_dim"]),
        n_ops=int(gates["n_ops"]),
        s_init=float(gates["s_init"]),
    ).to(device)
    pinfo = assert_non_emb_band(model)

    train_trajs = group_trajectories(bundle.train, entity_to_id)
    cached = precache_trajs_gpu(train_trajs, device)
    n_trajs = cached["tokens"].shape[0]

    opt = torch.optim.Adam(
        model.parameters(),
        lr=float(fit["lr"]),
        betas=tuple(fit["betas"]),
        eps=float(fit["eps"]),
    )
    gen = torch.Generator(device="cpu").manual_seed(int(seed) * 100 + arm_seed)
    epochs = int(fit["epochs"])
    batch_trajs = int(fit["batch_trajs"])
    clip = float(fit["clip"])

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    losses: list[float] = []
    for _ep in range(epochs):
        model.train()
        order = torch.randperm(n_trajs, generator=gen).to(device)
        ep_total = torch.zeros((), device=device)
        steps = 0
        for start in range(0, n_trajs, batch_trajs):
            idx = order[start : start + batch_trajs]
            t_max_b = int(cached["mask"][idx].sum(dim=1).max().item())
            tok_b = cached["tokens"][idx, :t_max_b]
            ny_b = cached["next_y"][idx, :t_max_b]
            cy_b = cached["cur_y"][idx, :t_max_b]
            mk_b = cached["mask"][idx, :t_max_b]
            eid_b = cached["ent_ids"][idx]

            loss = compute_loss_cached(
                model,
                tok_b,
                ny_b,
                cy_b,
                mk_b,
                eid_b,
                fit=fit,
                use_nuc=(arm == "obs_rls_entmasked"),
            )
            if not torch.isfinite(loss):
                raise RuntimeError(f"nonfinite loss 3c arm={arm} seed={seed}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
            restore_row_norm(model)
            ep_total = ep_total + loss.detach()
            steps += 1
        losses.append(float(ep_total.detach() / max(steps, 1)))

    wall_s = float(time.perf_counter() - t0)
    peak_bytes = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
    model.transition.bank.assert_stable(tol=1e-5)
    return model, entity_to_id, {
        "loss_history": losses,
        "wall_clock_s": wall_s,
        "peak_vram_bytes": peak_bytes,
        "params": pinfo,
        "n_train_entities": len(train_ents),
    }


def _solve_ridge_np(G: np.ndarray, u: np.ndarray, gamma: float, clip_norm: float | None) -> np.ndarray:
    d = G.shape[0]
    m = np.linalg.solve(G + float(gamma) * np.eye(d, dtype=np.float64), u)
    if clip_norm is not None:
        nrm = float(np.linalg.norm(m))
        if nrm > float(clip_norm):
            m = m * (float(clip_norm) / max(nrm, 1e-12))
    return m


def _log_softmax_1d(logits: np.ndarray) -> np.ndarray:
    mx = float(np.max(logits))
    ex = np.exp(logits - mx)
    return (logits - mx) - np.log(float(np.sum(ex)))


@torch.no_grad()
def extract_affine_trajs_3c(
    model: ObsFilteredProParaRLSModel,
    rows: list[dict[str, Any]],
    entity_to_id: dict[str, int],
    batch_trajs: int = 32,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    model.eval()
    device = next(model.parameters()).device
    trajs = group_trajectories(rows, entity_to_id)
    cached = precache_trajs_gpu(trajs, device)
    mixed_all = []
    ent_by_step: dict[int, list[float]] = defaultdict(list)

    out_trajs: list[dict[str, Any]] = []
    for start in range(0, len(trajs), int(batch_trajs)):
        end = min(start + int(batch_trajs), len(trajs))
        batch = trajs[start:end]
        t_max_b = max(tr["length"] for tr in batch)
        tokens = cached["tokens"][start:end, :t_max_b]
        parts = model.affine_parts(tokens)
        sg = parts["sigma"].cpu().numpy().astype(np.float64)
        oq = parts["obs_q"].cpu().numpy().astype(np.float64)
        bt = parts["b"].cpu().numpy().astype(np.float64)
        Bt = parts["B"].cpu().numpy().astype(np.float64)
        al = parts["alphas"].clamp_min(1e-12)
        ent = -(al * al.log()).sum(dim=-1).cpu().numpy()
        mx = parts["mixed"]

        for i, tr in enumerate(batch):
            t_len = tr["length"]
            clone = dict(tr)
            clone["sigma"] = sg[i, :t_len]
            clone["obs_q"] = oq[i, :t_len]
            clone["b"] = bt[i, :t_len]
            clone["B"] = Bt[i, :t_len]
            clone["cur_states"] = [int(rows[idx]["state"]) for idx in tr["orig_indices"]]
            out_trajs.append(clone)
            for t in range(t_len):
                ent_by_step[t].append(float(ent[i, t]))
            mixed_all.append(mx[i, :t_len])

    mixed_cat = torch.cat(mixed_all, dim=0) if mixed_all else torch.empty(0, D_SIGMA, D_SIGMA, device=device)
    model.transition.bank.assert_stable(mixed=mixed_cat, tol=1e-5)
    spectral = model.transition.bank.spectral_report(mixed=mixed_cat)
    max_t = min(max(ent_by_step.keys()) + 1, 6) if ent_by_step else 0
    spectral["mixing_entropy_by_step"] = [
        float(np.mean(ent_by_step[t])) if ent_by_step[t] else float("nan") for t in range(max_t)
    ]
    spectral["mixing_entropy_mean"] = (
        float(np.mean([v for vals in ent_by_step.values() for v in vals])) if ent_by_step else float("nan")
    )
    return out_trajs, spectral


@torch.no_grad()
def run_rls_inference_3c(
    model: ObsFilteredProParaRLSModel,
    rows: list[dict[str, Any]],
    trajs: list[dict[str, Any]],
    *,
    mode: str,
    gamma: float,
    clip_norm: float | None,
    mdl_lambda: float = 0.0,
) -> dict[str, Any]:
    assert mode in ("rls_off", "rls_on_episodic", "rls_on_persistent")
    model.eval()
    w_ro = model.transition.readout.weight.detach().cpu().numpy().astype(np.float64)
    b_ro = model.transition.readout.bias.detach().cpu().numpy().astype(np.float64)
    train_bank = model.entity_bank.weight.detach().cpu().numpy().astype(np.float64)

    n_rows = len(rows)
    logits_out = np.zeros((n_rows, N_STATE), dtype=np.float64)
    next_y = np.asarray([int(r["next_state"]) for r in rows], dtype=np.int64)
    cur_y = np.asarray([int(r["state"]) for r in rows], dtype=np.int64)
    trans_y = np.asarray([int(r["action_id"]) for r in rows], dtype=np.int64)

    persist: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    seen_para_counts: dict[str, int] = defaultdict(int)
    para2_plus_held_indices: list[int] = []
    held_t_ge_1_indices: list[int] = []

    step_mdl_records: list[dict[str, Any]] = []
    para_mdl_records: list[dict[str, Any]] = []
    final_m_by_held: dict[str, np.ndarray] = {}

    for tr in trajs:
        t_len = tr["length"]
        ent = tr["entity"]
        is_seen = tr["is_seen"]
        obs_q = tr["obs_q"]
        b = tr["b"]
        B = tr["B"]
        cur_states = tr["cur_states"]

        if not is_seen:
            seen_para_counts[ent] += 1
            if seen_para_counts[ent] >= 2:
                para2_plus_held_indices.extend(tr["orig_indices"])
            if t_len >= 2:
                held_t_ge_1_indices.extend(tr["orig_indices"][1:])

        if is_seen:
            m_fixed = train_bank[tr["ent_id"]]
            for t, orig_idx in enumerate(tr["orig_indices"]):
                s_hat = b[t] + B[t] @ m_fixed
                logits_out[orig_idx] = w_ro @ s_hat + b_ro

            if mode != "rls_off" and t_len >= 2:
                G_sh = np.zeros((D_MU, D_MU), dtype=np.float64)
                u_sh = np.zeros(D_MU, dtype=np.float64)
                m_sh = np.zeros(D_MU, dtype=np.float64)
                for t in range(1, t_len):
                    # Observation-filtered causal residual and label-free proxy MDL
                    s_obs_t = int(np.argmax(w_ro @ obs_q[t] + b_ro))
                    lp_null = _log_softmax_1d(w_ro @ b[t - 1] + b_ro)
                    lp_rls = _log_softmax_1d(w_ro @ (b[t - 1] + B[t - 1] @ m_sh) + b_ro)
                    delta_mdl = float(lp_rls[s_obs_t] - lp_null[s_obs_t])

                    err_null = float(np.sum((obs_q[t] - b[t - 1]) ** 2))
                    err_m = float(np.sum((obs_q[t] - (b[t - 1] + B[t - 1] @ m_sh)) ** 2))
                    res_gain = err_null - err_m

                    r_prev = obs_q[t] - b[t - 1]
                    G_sh = G_sh + B[t - 1].T @ B[t - 1]
                    u_sh = u_sh + B[t - 1].T @ r_prev
                    m_sh = _solve_ridge_np(G_sh, u_sh, gamma, clip_norm)
                    if int(cur_states[t]) == int(STATE_ABSENT):
                        step_mdl_records.append(
                            {
                                "t": int(t),
                                "delta_mdl": delta_mdl,
                                "res_gain": res_gain,
                                "is_absent": True,
                                "is_held": False,
                            }
                        )
            continue

        if mode == "rls_off":
            m_zero = np.zeros(D_MU, dtype=np.float64)
            for t, orig_idx in enumerate(tr["orig_indices"]):
                logits_out[orig_idx] = w_ro @ (b[t] + B[t] @ m_zero) + b_ro
            continue

        if mode == "rls_on_persistent" and ent in persist:
            G_cur, u_cur, m_cur = persist[ent][0].copy(), persist[ent][1].copy(), persist[ent][2].copy()
        else:
            G_cur = np.zeros((D_MU, D_MU), dtype=np.float64)
            u_cur = np.zeros(D_MU, dtype=np.float64)
            m_cur = np.zeros(D_MU, dtype=np.float64)

        para_mdls: list[float] = []
        para_has_present = False
        for t, orig_idx in enumerate(tr["orig_indices"]):
            if t >= 1:
                s_obs_t = int(np.argmax(w_ro @ obs_q[t] + b_ro))
                lp_null = _log_softmax_1d(w_ro @ b[t - 1] + b_ro)
                lp_rls = _log_softmax_1d(w_ro @ (b[t - 1] + B[t - 1] @ m_cur) + b_ro)
                delta_mdl = float(lp_rls[s_obs_t] - lp_null[s_obs_t])

                err_null = float(np.sum((obs_q[t] - b[t - 1]) ** 2))
                err_m = float(np.sum((obs_q[t] - (b[t - 1] + B[t - 1] @ m_cur)) ** 2))
                res_gain = err_null - err_m

                r_prev = obs_q[t] - b[t - 1]
                G_cur = G_cur + B[t - 1].T @ B[t - 1]
                u_cur = u_cur + B[t - 1].T @ r_prev
                m_cur = _solve_ridge_np(G_cur, u_cur, gamma, clip_norm)

                is_absent = int(cur_states[t]) == int(STATE_ABSENT)
                if not is_absent:
                    para_has_present = True
                para_mdls.append(delta_mdl)
                step_mdl_records.append(
                    {
                        "t": int(t),
                        "delta_mdl": delta_mdl,
                        "res_gain": res_gain,
                        "is_absent": is_absent,
                        "is_held": True,
                    }
                )
            else:
                if int(cur_states[0]) != int(STATE_ABSENT):
                    para_has_present = True

            s_hat = b[t] + B[t] @ m_cur
            logits_out[orig_idx] = w_ro @ s_hat + b_ro

        if para_mdls:
            mean_mdl = float(np.mean(para_mdls))
            para_mdl_records.append({"entity": ent, "mean_mdl": mean_mdl, "has_present": para_has_present})
            if mode == "rls_on_persistent" and mean_mdl > float(mdl_lambda):
                persist[ent] = (G_cur, u_cur, m_cur)
        if float(np.linalg.norm(m_cur)) > 0.0:
            final_m_by_held[ent] = m_cur.copy()

    preds = {
        "state_logits": logits_out,
        "next_state_target": next_y,
        "state_target": cur_y,
        "trans_pred": np.zeros(n_rows, dtype=np.int64),
        "trans_target": trans_y,
    }
    scored = score_predictions(rows, preds)

    for sl_name, idxs in (("held_t_ge_1", held_t_ge_1_indices), ("held_para2_plus", para2_plus_held_indices)):
        if idxs:
            idx = np.asarray(idxs, dtype=np.int64)
            pr = np.argmax(logits_out[idx], axis=1).astype(np.int64)
            scored["slices"][sl_name] = {
                "acc": accuracy(pr, next_y[idx]),
                "macro_f1": macro_f1(pr, next_y[idx], N_STATE),
                "nll": nll_from_logits(logits_out[idx], next_y[idx]),
                "n": int(len(idx)),
            }
        else:
            scored["slices"][sl_name] = {"acc": float("nan"), "macro_f1": float("nan"), "nll": float("nan"), "n": 0}

    m_norms = [float(np.linalg.norm(v)) for v in final_m_by_held.values()]
    mdl_stats: dict[str, Any] = {
        "n_multi_para_held_entities": int(sum(1 for c in seen_para_counts.values() if c >= 2)),
        "n_para2_plus_trajs": int(sum(max(0, c - 1) for c in seen_para_counts.values())),
        "n_persisted_entities": int(len(persist)),
        "mean_m_norm": float(np.mean(m_norms)) if m_norms else 0.0,
        "max_m_norm": float(np.max(m_norms)) if m_norms else 0.0,
    }
    if step_mdl_records:
        s1 = np.asarray([r["delta_mdl"] for r in step_mdl_records], dtype=np.float64)
        rg1 = np.asarray([r["res_gain"] for r in step_mdl_records], dtype=np.float64)
        y1 = np.asarray([0 if r["is_absent"] else 1 for r in step_mdl_records], dtype=np.int64)
        mdl_stats["step_t_ge_1_mdl_auroc"] = auroc(s1, y1)
        mdl_stats["step_t_ge_1_res_auroc"] = auroc(rg1, y1)
        mdl_stats["n_step_t_ge_1_present"] = int(np.sum(y1 == 1))
        mdl_stats["n_step_t_ge_1_absent"] = int(np.sum(y1 == 0))

        h_recs = [r for r in step_mdl_records if r.get("is_held", True)]
        if h_recs:
            sh = np.asarray([r["delta_mdl"] for r in h_recs], dtype=np.float64)
            yh = np.asarray([0 if r["is_absent"] else 1 for r in h_recs], dtype=np.int64)
            mdl_stats["held_only_t_ge_1_mdl_auroc"] = auroc(sh, yh) if (np.any(yh == 1) and np.any(yh == 0)) else float("nan")

        pos_s = s1[y1 == 1]
        neg_s = s1[y1 == 0]
        mdl_stats["birth_rate_at_lambda"] = float(np.mean(pos_s > float(mdl_lambda))) if pos_s.size else float("nan")
        mdl_stats["fp_rate_at_lambda"] = float(np.mean(neg_s > float(mdl_lambda))) if neg_s.size else float("nan")

    if para_mdl_records:
        pm = np.asarray([r["mean_mdl"] for r in para_mdl_records], dtype=np.float64)
        py = np.asarray([1 if r["has_present"] else 0 for r in para_mdl_records], dtype=np.int64)
        mdl_stats["para_mean_mdl_auroc"] = auroc(pm, py) if (np.any(py == 1) and np.any(py == 0)) else float("nan")
        mdl_stats["para_birth_rate_at_lambda"] = float(np.mean(pm > float(mdl_lambda)))

    return {
        "metrics": scored,
        "mdl": mdl_stats,
        "final_m_by_held": final_m_by_held,
        "step_mdl_records": step_mdl_records,
    }


def select_rls_on_dev_3c(
    model: ObsFilteredProParaRLSModel,
    dev_rows: list[dict[str, Any]],
    entity_to_id: dict[str, int],
    gates: dict[str, Any],
) -> dict[str, Any]:
    dev_trajs, _ = extract_affine_trajs_3c(model, dev_rows, entity_to_id)
    grid = gates["rls_grid"]
    best = None
    for gamma in grid["gammas"]:
        for c in grid["clip_norms"]:
            res = run_rls_inference_3c(
                model,
                dev_rows,
                dev_trajs,
                mode="rls_on_episodic",
                gamma=float(gamma),
                clip_norm=float(c) if c is not None else None,
                mdl_lambda=0.0,
            )
            held_sl = res["metrics"]["slices"]["held"]
            score = (float(held_sl["acc"]), -float(held_sl["nll"]))
            if best is None or score > best[0]:
                best = (score, float(gamma), float(c) if c is not None else None, res)
    assert best is not None
    _, best_gamma, best_clip, best_res = best

    recs = best_res["step_mdl_records"]
    best_lam = 0.0
    if recs:
        vals = np.asarray([r["delta_mdl"] for r in recs], dtype=np.float64)
        ys = np.asarray([0 if r["is_absent"] else 1 for r in recs], dtype=np.int64)
        if np.any(ys == 1) and np.any(ys == 0):
            cands = np.quantile(vals, np.linspace(0.1, 0.9, 17))
            best_j = -1.0
            for lam in cands:
                tpr = float(np.mean(vals[ys == 1] > lam))
                fpr = float(np.mean(vals[ys == 0] > lam))
                j = tpr - fpr
                if j > best_j:
                    best_j = j
                    best_lam = float(lam)
    return {
        "gamma": best_gamma,
        "clip_norm": best_clip,
        "mdl_lambda": best_lam,
        "dev_held_acc": float(best_res["metrics"]["slices"]["held"]["acc"]),
        "dev_held_nll": float(best_res["metrics"]["slices"]["held"]["nll"]),
    }


def semantic_gist_check_3c(
    model: ObsFilteredProParaRLSModel,
    entity_to_id: dict[str, int],
    final_m_by_held: dict[str, np.ndarray],
    top_n_entities: int = 10,
    top_k_neighbors: int = 3,
) -> list[dict[str, Any]]:
    id_to_ent = {i: e for e, i in entity_to_id.items()}
    bank = model.entity_bank.weight.detach().cpu().numpy().astype(np.float64)
    bank_u = bank / np.maximum(np.linalg.norm(bank, axis=-1, keepdims=True), 1e-8)
    items = sorted(final_m_by_held.items(), key=lambda kv: (-float(np.linalg.norm(kv[1])), kv[0]))[: int(top_n_entities)]
    out = []
    for ent, m_vec in items:
        nrm = float(np.linalg.norm(m_vec))
        m_u = m_vec / max(nrm, 1e-8)
        sims = bank_u @ m_u
        top_idx = np.argsort(-sims)[: int(top_k_neighbors)]
        out.append(
            {
                "held_entity": ent,
                "m_norm": nrm,
                "top_train_neighbors": [
                    {"entity": id_to_ent[int(idx)], "cosine": float(sims[int(idx)])}
                    for idx in top_idx
                ],
            }
        )
    return out
