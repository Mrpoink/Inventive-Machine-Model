"""S1/S2 Stable-Matrix training, rollout, and aligned scoring."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from imm_nonmultiset_world.world import (
    D_SIGMA,
    MOD,
    N_CLAUSES,
    N_SLOTS,
    nearest_role,
    role_codes,
)
from imm_stage2d_stable_k3.model import (
    COMMIT,
    SplitTrunkEncoder,
    _infonce,
    _isometry,
    _label_r2,
    _mse,
    _noise,
    _null_commit_loss,
    _pad_episode_tokens,
    _synthetic_oov_twoview_parts,
    _t,
    _uniformity,
    _zero_held,
    module_device,
    restore_row_norm,
)
from imm_stage2d_stable_k3.stable_matrix import (
    RECON_WEIGHT,
    ReconHead,
    StableTransition,
    clause_recon_loss,
)

ARMS = ("s1_stable_matrix_k3", "s2_stable_matrix_k3_recon")
PRIMARY = (1, 2, 3)


def arm_uses_recon(arm: str) -> bool:
    return str(arm) == "s2_stable_matrix_k3_recon"


def stable_parts_tensors(
    encoder: SplitTrunkEncoder,
    transition: StableTransition,
    tokens: torch.Tensor,
    next_roles: torch.Tensor,
    nouns: torch.Tensor,
    subject_indices: torch.Tensor,
    mu_bank: torch.Tensor,
    *,
    current_roles: torch.Tensor | None = None,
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
) -> dict[str, torch.Tensor]:
    """μ-trunk losses from K3; σ path is strictly next-role CE (zero current-clause role labels)."""
    # current_roles is accepted only to document/test invariance — it MUST NEVER enter any loss.
    del current_roles
    batch_n, steps, length = tokens.shape
    flat_tokens = tokens.reshape(batch_n * steps, length)
    flat_subjects = subject_indices.reshape(batch_n * steps)
    mu, sigma, mu_raw = encoder(flat_tokens)
    mu = mu.view(batch_n, steps, -1)
    sigma = sigma.view(batch_n, steps, -1)
    mu_raw = mu_raw.view(batch_n, steps, -1)
    flat_mu = mu.reshape(batch_n * steps, -1)
    flat_sigma = sigma.reshape(batch_n * steps, -1)
    flat_raw = mu_raw.reshape(batch_n * steps, -1)
    noun_labels = nouns[:, None].expand(batch_n, steps).reshape(-1)
    mu_target = mu_bank[nouns]
    null_target = mu_bank[-1]
    zero = flat_mu.sum() * 0.0

    # Zero current-clause role CE / GT σ-ring / current-role R^2 (strict equal-sup contract).
    infonce_sigma = zero
    commit_sigma = zero
    cross_role = zero

    # Unchanged μ-trunk losses + noun-invariance on σ (no current-clause role labels).
    infonce_mu = _infonce(flat_mu, noun_labels)
    commit_mu = COMMIT * _mse(_noise(mu), mu_target[:, None, :].expand_as(mu))
    commit_null = _null_commit_loss(encoder, flat_tokens, flat_subjects, null_target, null_commit)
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
    cross_noun = _label_r2(flat_sigma, noun_labels)
    uniform = _uniformity(flat_mu, noun_labels)

    # Stable-matrix next-clause 16-way CE on steps t = 0..steps-1 predicting roles[:, t+1]
    # (exact same target budget as Causal TF-85k: roles[:, 1:]).
    fwd = transition.forward_episode(sigma, n_predict=steps)
    logits = fwd["logits"]  # (B, steps, 16)
    next_role_ce = nn.functional.cross_entropy(
        logits.reshape(-1, N_SLOTS),
        next_roles.reshape(-1),
    )
    energy = flat_raw.pow(2).sum(dim=-1).mean()

    recon_loss = zero
    if arm_uses_recon(arm):
        if recon is None:
            raise RuntimeError("S2 requires recon_head")
        cur_terms = []
        nxt_terms = []
        for t in range(steps):
            cur_terms.append(clause_recon_loss(recon, mu[:, t, :], sigma[:, t, :], tokens[:, t, :]))
        for t in range(steps - 1):
            subj = subject_indices[:, t + 1]
            mask = torch.zeros(batch_n, length, dtype=torch.bool, device=tokens.device)
            rows = torch.arange(batch_n, device=tokens.device)
            valid = (subj >= 0) & (subj < length)
            mask[rows[valid], subj[valid]] = True
            nxt_terms.append(
                clause_recon_loss(
                    recon,
                    mu[:, t, :],
                    fwd["sigma_hat"][:, t, :],
                    tokens[:, t + 1, :],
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
    """Episode-list wrapper around stable_parts_tensors."""
    del thought
    flat_tokens, flat_subjects, _ = _pad_episode_tokens(batch)
    roles = _t(np.stack([ep["roles"] for ep in batch]), dtype=torch.long)
    nouns = _t([ep["noun"] for ep in batch], dtype=torch.long)
    batch_n = len(batch)
    steps = N_CLAUSES
    tokens = flat_tokens.view(batch_n, steps, -1)
    subject_indices = flat_subjects.view(batch_n, steps)
    next_roles = roles[:, 1 : steps + 1]
    if scramble_current_roles:
        current_roles = (roles[:, :steps] + 7) % N_SLOTS
    else:
        current_roles = roles[:, :steps]
    return stable_parts_tensors(
        encoder,
        transition,
        tokens,
        next_roles,
        nouns,
        subject_indices,
        mu_bank,
        current_roles=current_roles,
        null_commit=null_commit,
        synthetic_oov=synthetic_oov,
        synthetic_oov_per_batch=synthetic_oov_per_batch,
        synthetic_oov_weight=synthetic_oov_weight,
        oov_infonce_weight=oov_infonce_weight,
        oov_uniformity_weight=oov_uniformity_weight,
        two_view_oov=two_view_oov,
        oov_twoview_weight=oov_twoview_weight,
        detach_context=detach_context,
        context_regime=context_regime,
        arm=arm,
        recon=recon,
    )


def stable_loss(
    parts: dict[str, torch.Tensor],
    cross_weight: float,
    unif_weight: float,
    isometry_weight: float,
) -> torch.Tensor:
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
    train_params = list(encoder.parameters()) + list(transition.parameters())
    if recon is not None:
        train_params += list(recon.parameters())
    for start in range(0, n, batch_episodes):
        end = min(start + batch_episodes, n)
        parts = stable_parts_tensors(
            encoder,
            transition,
            epoch_batch.tokens[start:end],
            epoch_batch.roles[start:end, 1 : N_CLAUSES + 1],
            epoch_batch.nouns[start:end],
            epoch_batch.subject_indices[start:end],
            mu_bank,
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
    batch_size: int = 64,
) -> dict[str, np.ndarray]:
    """Aligned rollout: logits from readout(sigma_hat) over all N_CLAUSES steps."""
    encoder.eval()
    transition.eval()
    mus, sigmas, hats, logits_all, alphas_all, mixed_all, raws = [], [], [], [], [], [], []
    n = len(episodes)
    for start in range(0, n, int(batch_size)):
        chunk = episodes[start : start + int(batch_size)]
        b = len(chunk)
        flat_tokens, _, _ = _pad_episode_tokens(chunk)
        mu, sigma, mu_raw = encoder(flat_tokens)
        mu = mu.view(b, N_CLAUSES, -1)
        sigma = sigma.view(b, N_CLAUSES, -1)
        mu_raw = mu_raw.view(b, N_CLAUSES, -1)
        fwd = transition.forward_episode(sigma, n_predict=N_CLAUSES)
        mus.append(mu.detach().cpu().numpy().astype(np.float64))
        sigmas.append(sigma.detach().cpu().numpy().astype(np.float64))
        hats.append(fwd["sigma_hat"].detach().cpu().numpy().astype(np.float64))
        logits_all.append(fwd["logits"].detach().cpu().numpy().astype(np.float64))
        alphas_all.append(fwd["alphas"].detach().cpu().numpy().astype(np.float64))
        mixed_all.append(fwd["mixed"].detach().cpu().numpy().astype(np.float64))
        raws.append(mu_raw.detach().cpu().numpy().astype(np.float64))
    mu_arr = np.concatenate(mus, axis=0)
    sig_arr = np.concatenate(sigmas, axis=0)
    hat_arr = np.concatenate(hats, axis=0)
    return {
        "mu": mu_arr,
        "sigma": sig_arr,
        "sigma_hat": hat_arr,
        "logits": np.concatenate(logits_all, axis=0),
        "alphas": np.concatenate(alphas_all, axis=0),
        "mixed": np.concatenate(mixed_all, axis=0),
        "plane": sig_arr[:, :, :2],  # geometry probes only
        "emission": hat_arr[:, :, :2],  # legacy birth hooks; NOT used for hard-next
        "mu_raw": np.concatenate(raws, axis=0),
    }


def score_aligned(episodes: list[dict], roll: dict) -> dict:
    """hard-next / 16-way NLL from the exact same readout logits used in training.

    For each step t in 0..N_CLAUSES-1, logits[t] predicts roles[t+1].
    PRIMARY = (1, 2, 3) averages steps 1, 2, 3 (roles[2..4]); Step-2 is step 2 (roles[3]);
    step 0 (roles[1]) is the step0_law trap — exact match to Causal TF-85k & Stage 2b/2c.
    """
    per_step_hard = {step: [] for step in range(N_CLAUSES)}
    per_step_nll = {step: [] for step in range(N_CLAUSES)}
    per_step_role = {step: [] for step in range(N_CLAUSES)}
    codes = role_codes()
    for index, episode in enumerate(episodes):
        for step in range(N_CLAUSES):
            now = int(episode["roles"][step])
            nxt = int(episode["roles"][step + 1])
            logits = roll["logits"][index, step]
            pred = int(np.argmax(logits))
            shift = logits - logits.max()
            probs = np.exp(shift)
            probs = probs / probs.sum()
            per_step_hard[step].append(float(pred == nxt))
            per_step_nll[step].append(float(-np.log(max(probs[nxt], 1e-12))))
            decoded = nearest_role(roll["plane"][index, step], codes)
            per_step_role[step].append(float(decoded == now))
    hard_primary = [v for step in PRIMARY for v in per_step_hard[step]]
    nll_primary = [v for step in PRIMARY for v in per_step_nll[step]]
    return {
        "hard_next": float(np.mean(hard_primary)) if hard_primary else float("nan"),
        "hard_step": {
            str(step): float(np.mean(per_step_hard[step])) if per_step_hard[step] else float("nan")
            for step in range(N_CLAUSES)
        },
        "nll": float(np.mean(nll_primary)) if nll_primary else float("nan"),
        "nll_step": {
            str(step): float(np.mean(per_step_nll[step])) if per_step_nll[step] else float("nan")
            for step in range(N_CLAUSES)
        },
        "role_acc": float(np.mean([v for step in range(N_CLAUSES) for v in per_step_role[step]])),
        "primary": float(np.mean(hard_primary)) if hard_primary else float("nan"),
        "step": {
            str(step): float(np.mean(per_step_hard[step])) if per_step_hard[step] else float("nan")
            for step in range(N_CLAUSES)
        },
        "instrument": "aligned_readout_head",
    }


def hard_next_mod_split(episodes: list[dict], roll: dict) -> dict:
    """hard-next overall and |MOD vs |no-MOD restricted to primary steps 1–3 (PR #81 parity)."""
    hard_all, hard_mod, hard_no = [], [], []
    for index, episode in enumerate(episodes):
        for step in PRIMARY:
            nxt = int(episode["roles"][step + 1])
            pred = int(np.argmax(roll["logits"][index, step]))
            hit = float(pred == nxt)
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
    base = rollout_stable(encoder, transition, [episode], batch_size=1)
    mutated = dict(episode)
    tokens = [np.asarray(row, dtype=np.int64).copy() for row in episode["tokens"]]
    tokens[1] = tokens[3].copy()
    mutated["tokens"] = tokens
    alt = rollout_stable(encoder, transition, [mutated], batch_size=1)
    d_logits = float(np.max(np.abs(base["logits"][0, 0] - alt["logits"][0, 0])))
    d_hat = float(np.max(np.abs(base["sigma_hat"][0, 0] - alt["sigma_hat"][0, 0])))
    return max(d_logits, d_hat)


def train_eval_logits_match(
    encoder: SplitTrunkEncoder,
    transition: StableTransition,
    batch: list[dict],
    mu_bank: torch.Tensor,
) -> float:
    """Assert train-path stable_parts logits and eval-path rollout_stable logits match == 0.0."""
    encoder.train()
    transition.train()
    parts = stable_parts(encoder, transition, batch, mu_bank, True, arm="s1_stable_matrix_k3")
    train_logits = parts["logits"].detach().cpu().numpy().astype(np.float64)
    roll = rollout_stable(encoder, transition, batch, batch_size=len(batch))
    eval_logits = roll["logits"]
    return float(np.max(np.abs(train_logits - eval_logits)))
