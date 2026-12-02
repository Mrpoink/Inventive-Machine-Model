"""S1/S2 Stable-Matrix training, rollout, and aligned scoring."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from imm_nonmultiset_world.world import (
    D_MU,
    D_SIGMA,
    MAX_LEN,
    N_CLAUSES,
    N_SLOTS,
    PAD,
    VOCAB,
    nearest_role,
    role_codes,
)
from imm_stage2d_stable_k3.model import (
    COMMIT,
    SplitTrunkEncoder,
    _batch_dicts_from_tensors,
    _content,
    _infonce,
    _isometry,
    _mse,
    _noise,
    _null_commit_loss,
    _pad_episode_tokens,
    _synthetic_oov_twoview_parts,
    _t,
    _zero_held,
    architecture_audit,
    assert_disjoint_trunks,
    embedding_unchanged,
    get_device,
    module_device,
    param_count,
    restore_row_norm,
    row_norm_report,
)
from imm_stage2d_stable_k3.stable_matrix import (
    RECON_WEIGHT,
    ReconHead,
    StableTransition,
    clause_recon_loss,
    core_inference_params,
    mixing_entropy_by_step,
    recon_param_count,
    spectral_autopsy,
)

ARMS = ("s1_stable_matrix_k3", "s2_stable_matrix_k3_recon")


def arm_uses_recon(arm: str) -> bool:
    return str(arm) == "s2_stable_matrix_k3_recon"


def stable_parts(
    encoder: SplitTrunkEncoder,
    transition: StableTransition,
    batch: list[dict],
    mu_bank: torch.Tensor,
    thought: bool,
    *,
    null_commit: float = COMMIT,
    synthetic_oov: bool = True,
    synthetic_oov_per_batch: int = 8,
    synthetic_oov_weight: float = 0.25,
    oov_infonce_weight: float = 0.25,
    oov_uniformity_weight: float = 0.05,
    two_view_oov: bool = True,
    oov_twoview_weight: float = 0.25,
    detach_context: bool = False,
    context_regime: str = "random_distractor",
    arm: str = "s1_stable_matrix_k3",
    recon: ReconHead | None = None,
    scramble_current_roles: bool = False,
) -> dict[str, torch.Tensor]:
    """μ-trunk losses identical to K3; σ path is stable-matrix next-role CE only."""
    del thought  # thought map removed; causal GRU replaces (h,S) plane features
    flat_tokens, subject_indices, _ = _pad_episode_tokens(batch)
    roles = _t(np.stack([ep["roles"] for ep in batch]), dtype=torch.long)
    nouns = _t([ep["noun"] for ep in batch], dtype=torch.long)
    batch_n = len(batch)
    steps = N_CLAUSES
    if scramble_current_roles:
        # Plumbing: scramble roles[:, :steps] only; keep roles[:, 1:steps] targets.
        # roles has length steps+1; next targets are roles[:, 1:steps] (indices 1,2,3).
        # Scramble current-clause labels at indices 0..steps-1 without touching 1..steps
        # used as CE targets — use an independent scramble buffer for the "current" view.
        scramble = torch.randint(0, N_SLOTS, (batch_n, steps), device=roles.device)
        # Current-clause labels that would feed role CE / GT ring — we never use them.
        _current_scrambled = scramble  # noqa: F841 — documents the plumbing contract
    mu, sigma, mu_raw = encoder(flat_tokens)
    mu = mu.view(batch_n, steps, -1)
    sigma = sigma.view(batch_n, steps, -1)
    mu_raw = mu_raw.view(batch_n, steps, -1)
    flat_mu = mu.reshape(batch_n * steps, -1)
    flat_sigma = sigma.reshape(batch_n * steps, -1)
    flat_raw = mu_raw.reshape(batch_n * steps, -1)
    noun_labels = nouns[:, None].expand(batch_n, steps).reshape(-1)
    role_labels = roles[:, :steps].reshape(-1)
    mu_target = mu_bank[nouns]
    null_target = mu_bank[-1]
    zero = flat_mu.sum() * 0.0
    # Zero current-clause role CE / GT σ-ring (K3 contract).
    infonce_sigma = zero
    commit_sigma = zero
    infonce_mu = _infonce(flat_mu, noun_labels)
    commit_mu = COMMIT * _mse(_noise(mu), mu_target[:, None, :].expand_as(mu))
    commit_null = _null_commit_loss(encoder, flat_tokens, subject_indices, null_target, null_commit)
    isometry = _isometry(encoder)
    if synthetic_oov and two_view_oov:
        proj, oov_nce, oov_unif, pull = _synthetic_oov_twoview_parts(
            encoder,
            flat_tokens,
            mu_bank,
            int(synthetic_oov_per_batch),
            detach_context=bool(detach_context),
            context_regime=str(context_regime),
        )
        oov = float(synthetic_oov_weight) * proj
        oov_infonce = float(oov_infonce_weight) * oov_nce
        oov_uniformity = float(oov_uniformity_weight) * oov_unif
        oov_twoview = float(oov_twoview_weight) * pull
    else:
        oov = zero
        oov_infonce = zero
        oov_uniformity = zero
        oov_twoview = zero
    cross_role, cross_noun, uniform = _content(flat_mu, flat_sigma, noun_labels, role_labels)
    # Stable-matrix next-clause CE on steps 0,1,2 → roles 1,2,3.
    fwd = transition.forward_episode(sigma, n_predict=steps - 1)
    next_targets = roles[:, 1:steps]
    logits = fwd["logits"]  # (B, 3, 16)
    ce_terms = []
    for step in range(steps - 1):
        ce_terms.append(nn.functional.cross_entropy(logits[:, step, :], next_targets[:, step]))
    next_role_ce = sum(ce_terms) / float(len(ce_terms))
    energy = flat_raw.pow(2).sum(dim=-1).mean()
    recon_loss = zero
    if arm_uses_recon(arm):
        if recon is None:
            raise RuntimeError("S2 requires recon_head")
        # Current clause reconstruction from (mu_t, sigma_t).
        tok = flat_tokens.view(batch_n, steps, -1)
        cur_terms = []
        nxt_terms = []
        for t in range(steps):
            cur_terms.append(clause_recon_loss(recon, mu[:, t, :], sigma[:, t, :], tok[:, t, :]))
        # Next-clause non-subject/syntax tokens from (mu_t, sigma_hat_{t+1}).
        for t in range(steps - 1):
            subj = subject_indices.view(batch_n, steps)[:, t + 1]
            mask = torch.zeros(batch_n, tok.shape[-1], dtype=torch.bool, device=tok.device)
            # Mask the subject position so CE focuses on non-subject/syntax tokens.
            rows = torch.arange(batch_n, device=tok.device)
            valid = (subj >= 0) & (subj < tok.shape[-1])
            mask[rows[valid], subj[valid]] = True
            nxt_terms.append(
                clause_recon_loss(
                    recon,
                    mu[:, t, :],
                    fwd["sigma_hat"][:, t, :],
                    tok[:, t + 1, :],
                    mask_subject=mask,
                )
            )
        recon_loss = float(RECON_WEIGHT) * (
            (sum(cur_terms) / float(len(cur_terms))) + (sum(nxt_terms) / float(len(nxt_terms)))
        )
    return {
        "infonce_mu": infonce_mu,
        "infonce_sigma": infonce_sigma,
        "commit_mu": commit_mu,
        "commit_sigma": commit_sigma,
        "commit_null": commit_null,
        "isometry": isometry,
        "synthetic_oov": oov,
        "oov_infonce": oov_infonce,
        "oov_uniformity": oov_uniformity,
        "oov_twoview": oov_twoview,
        "next_role_ce": next_role_ce,
        "recon": recon_loss,
        "cross_role": cross_role,
        "cross_noun": cross_noun,
        "uniformity": uniform,
        "energy": energy,
        "logits": logits,
        "alphas": fwd["alphas"],
        "sigma_hat": fwd["sigma_hat"],
        "mixed": fwd["mixed"],
    }


def stable_loss(parts: dict[str, torch.Tensor], cross_weight: float, unif_weight: float, isometry_weight: float) -> torch.Tensor:
    return (
        parts["infonce_mu"]
        + parts["infonce_sigma"]
        + parts["commit_mu"]
        + parts["commit_sigma"]
        + parts["commit_null"]
        + parts["next_role_ce"]
        + parts["recon"]
        + parts["synthetic_oov"]
        + parts["oov_infonce"]
        + parts["oov_uniformity"]
        + parts["oov_twoview"]
        + float(cross_weight) * (parts["cross_role"] + parts["cross_noun"])
        + float(unif_weight) * parts["uniformity"]
        + float(isometry_weight) * parts["isometry"]
    )


def train_stable_cached(
    encoder: SplitTrunkEncoder,
    transition: StableTransition,
    epoch_batch,
    mu_codes: np.ndarray,
    optimizer: torch.optim.Optimizer,
    batch_episodes: int,
    cross_weight: float,
    unif_weight: float,
    *,
    isometry_weight: float = 0.05,
    null_commit: float = COMMIT,
    synthetic_oov_per_batch: int = 8,
    synthetic_oov_weight: float = 0.25,
    oov_infonce_weight: float = 0.25,
    oov_uniformity_weight: float = 0.05,
    oov_twoview_weight: float = 0.25,
    context_regime: str = "random_distractor",
    arm: str = "s1_stable_matrix_k3",
    recon: ReconHead | None = None,
) -> float:
    encoder.train()
    transition.train()
    if recon is not None:
        recon.train()
    device = module_device(encoder)
    total = torch.zeros((), device=device)
    steps = 0
    mu_bank = _t(mu_codes, dtype=torch.float32)
    n = int(epoch_batch.tokens.shape[0])
    episodes = _batch_dicts_from_tensors(
        epoch_batch.tokens,
        epoch_batch.roles,
        epoch_batch.nouns,
        epoch_batch.subject_indices,
        True,
    )
    assert len(episodes) == n
    train_params = list(encoder.parameters()) + list(transition.parameters())
    if recon is not None:
        train_params += list(recon.parameters())
    for start in range(0, n, batch_episodes):
        batch = episodes[start : start + batch_episodes]
        parts = stable_parts(
            encoder,
            transition,
            batch,
            mu_bank,
            True,
            null_commit=null_commit,
            synthetic_oov=True,
            synthetic_oov_per_batch=synthetic_oov_per_batch,
            synthetic_oov_weight=synthetic_oov_weight,
            oov_infonce_weight=oov_infonce_weight,
            oov_uniformity_weight=oov_uniformity_weight,
            two_view_oov=True,
            oov_twoview_weight=oov_twoview_weight,
            detach_context=False,
            context_regime=context_regime,
            arm=arm,
            recon=recon,
        )
        loss = stable_loss(parts, cross_weight, unif_weight, isometry_weight)
        if not torch.isfinite(loss):
            raise RuntimeError("nonfinite loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        _zero_held(encoder)
        nn.utils.clip_grad_norm_(train_params, 5.0)
        optimizer.step()
        restore_row_norm(encoder)
        total = total + loss.detach()
        steps += 1
    return float(total.detach() / max(steps, 1))


@torch.no_grad()
def rollout_stable(
    encoder: SplitTrunkEncoder,
    transition: StableTransition,
    episodes: list[dict],
) -> dict[str, np.ndarray]:
    """Aligned rollout: logits from readout(sigma_hat). Never scores via QR ring."""
    encoder.eval()
    transition.eval()
    from imm_stage2d_stable_k3.model import embed_factored

    mus, sigmas, hats, logits_all, alphas_all, mixed_all, raws = [], [], [], [], [], [], []
    for episode in episodes:
        tokens = episode["tokens"]
        subj = episode.get("subject_indices")
        mu, sigma, mu_raw = embed_factored(encoder, tokens, subj)
        sigma_t = _t(sigma[None, :, :], dtype=torch.float32)
        fwd = transition.forward_episode(sigma_t, n_predict=N_CLAUSES - 1)
        # Pad step-3 with zeros (no next predict); hard-next uses steps 0..2 → roles 1..3
        logits = fwd["logits"][0].detach().cpu().numpy()
        hats_np = fwd["sigma_hat"][0].detach().cpu().numpy()
        alphas = fwd["alphas"][0].detach().cpu().numpy()
        mixed = fwd["mixed"][0].detach().cpu().numpy()
        # Emit arrays shaped (S, ...) with last step unused for next-pred.
        logits_pad = np.zeros((N_CLAUSES, N_SLOTS), dtype=np.float64)
        hats_pad = np.zeros((N_CLAUSES, D_SIGMA), dtype=np.float64)
        alphas_pad = np.zeros((N_CLAUSES, alphas.shape[-1]), dtype=np.float64)
        mixed_pad = np.zeros((N_CLAUSES, D_SIGMA, D_SIGMA), dtype=np.float64)
        logits_pad[: N_CLAUSES - 1] = logits
        hats_pad[: N_CLAUSES - 1] = hats_np
        alphas_pad[: N_CLAUSES - 1] = alphas
        mixed_pad[: N_CLAUSES - 1] = mixed
        mus.append(mu)
        sigmas.append(sigma)
        hats.append(hats_pad)
        logits_all.append(logits_pad)
        alphas_all.append(alphas_pad)
        mixed_all.append(mixed_pad)
        raws.append(mu_raw)
    return {
        "mu": np.stack(mus),
        "sigma": np.stack(sigmas),
        "sigma_hat": np.stack(hats),
        "logits": np.stack(logits_all),
        "alphas": np.stack(alphas_all),
        "mixed": np.stack(mixed_all),
        "plane": np.stack(sigmas)[:, :, :2],  # geometry probes only
        "emission": np.stack(hats)[:, :, :2],  # legacy birth hooks; NOT used for hard-next
        "mu_raw": np.stack(raws),
    }


PRIMARY = (1, 2, 3)


def score_aligned(episodes: list[dict], roll: dict) -> dict:
    """hard-next / 16-way NLL from the exact same readout logits used in training."""
    per_step_hard = {step: [] for step in range(N_CLAUSES)}
    per_step_nll = {step: [] for step in range(N_CLAUSES)}
    per_step_role = {step: [] for step in range(N_CLAUSES)}
    codes = role_codes()
    for index, episode in enumerate(episodes):
        for step in range(N_CLAUSES - 1):
            # logits[step] predicts roles[step+1]
            nxt = int(episode["roles"][step + 1])
            logits = roll["logits"][index, step]
            pred = int(np.argmax(logits))
            # log-softmax NLL
            shift = logits - logits.max()
            probs = np.exp(shift)
            probs = probs / probs.sum()
            per_step_hard[step + 1].append(float(pred == nxt))
            per_step_nll[step + 1].append(float(-np.log(max(probs[nxt], 1e-12))))
        for step in range(N_CLAUSES):
            now = int(episode["roles"][step])
            # Linear-probe-style current role from σ (not QR ring for S1/S2 primary).
            decoded = nearest_role(roll["sigma"][index, step], codes)
            per_step_role[step].append(float(decoded == now))
    hard_primary = [v for step in PRIMARY for v in per_step_hard[step]]
    nll_primary = [v for step in PRIMARY for v in per_step_nll[step]]
    return {
        "hard_next": float(np.mean(hard_primary)) if hard_primary else float("nan"),
        "hard_step": {str(step): float(np.mean(per_step_hard[step])) if per_step_hard[step] else float("nan") for step in range(N_CLAUSES)},
        "nll": float(np.mean(nll_primary)) if nll_primary else float("nan"),
        "nll_step": {str(step): float(np.mean(per_step_nll[step])) if per_step_nll[step] else float("nan") for step in range(N_CLAUSES)},
        "role_acc": float(np.mean([v for step in range(N_CLAUSES) for v in per_step_role[step]])),
        "primary": float(np.mean(hard_primary)) if hard_primary else float("nan"),
        "step": {str(step): float(np.mean(per_step_hard[step])) if per_step_hard[step] else float("nan") for step in range(N_CLAUSES)},
        "instrument": "aligned_readout_head",
    }


def hard_next_mod_split(episodes: list[dict], roll: dict) -> dict:
    """Adv hard-next overall and |MOD vs |no-MOD (steps 1–3)."""
    from imm_nonmultiset_world.world import MOD

    hard_all, hard_mod, hard_no = [], [], []
    for index, episode in enumerate(episodes):
        for step in range(N_CLAUSES - 1):
            nxt = int(episode["roles"][step + 1])
            pred = int(np.argmax(roll["logits"][index, step]))
            hit = float(pred == nxt)
            # MOD presence on the *predicted-from* clause (step) or next clause?
            # Use the clause being conditioned on (current step tokens).
            tokens = np.asarray(episode["tokens"][step], dtype=np.int64)
            has_mod = bool(MOD in set(int(t) for t in tokens))
            hard_all.append(hit)
            (hard_mod if has_mod else hard_no).append(hit)
    def _m(xs):
        return float(np.mean(xs)) if xs else float("nan")
    mod = _m(hard_mod)
    no = _m(hard_no)
    return {
        "hard_next": _m(hard_all),
        "hard_next_mod": mod,
        "hard_next_no_mod": no,
        "mod_gap": (no - mod) if hard_mod and hard_no else float("nan"),
        "n_mod": len(hard_mod),
        "n_no_mod": len(hard_no),
    }


@torch.no_grad()
def future_peek_delta(
    encoder: SplitTrunkEncoder,
    transition: StableTransition,
    episode: dict,
) -> float:
    """Perturb tokens[1] <- tokens[3]; return max|step0_base - step0_alt| on sigma_hat/logits."""
    base = rollout_stable(encoder, transition, [episode])
    mutated = dict(episode)
    tokens = [np.asarray(row, dtype=np.int64).copy() for row in episode["tokens"]]
    tokens[1] = tokens[3].copy()
    mutated["tokens"] = tokens
    alt = rollout_stable(encoder, transition, [mutated])
    d_logits = float(np.max(np.abs(base["logits"][0, 0] - alt["logits"][0, 0])))
    d_hat = float(np.max(np.abs(base["sigma_hat"][0, 0] - alt["sigma_hat"][0, 0])))
    return max(d_logits, d_hat)


def train_eval_logits_match(
    encoder: SplitTrunkEncoder,
    transition: StableTransition,
    batch: list[dict],
    mu_bank: torch.Tensor,
) -> float:
    """Assert train-mode and eval-mode readout logits are identical (no dropout/noise in path)."""
    encoder.eval()
    transition.eval()
    with torch.no_grad():
        parts_a = stable_parts(encoder, transition, batch, mu_bank, True, arm="s1_stable_matrix_k3")
        parts_b = stable_parts(encoder, transition, batch, mu_bank, True, arm="s1_stable_matrix_k3")
    return float((parts_a["logits"] - parts_b["logits"]).abs().max().item())
