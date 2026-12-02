"""Stage 2e Stable-Matrix Fairness training, rollout, and aligned scoring.

Two arms on the identical Stage 2d StableMatrix architecture:
- s1_k5_nocrutches: removes K1 (pad-only μ∅), K2 (no syn OOV / subject_idx),
  K3 (no current-clause role CE / GT σ-ring / cross_role), K4 (free learned unit-norm M).
- s1_zerometa: strict 100% equal-information vs Causal TF-85k — total loss is
  ONLY next-clause 16-way CE on roles[:, 1:] through AlignedReadoutHead.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from imm_nonmultiset_world.world import (
    MOD,
    N_CLAUSES,
    N_SLOTS,
    nearest_role,
    role_codes,
)
from imm_stage2e_stable_fairness.model import (
    COMMIT,
    FreePrototypeBank,
    SplitTrunkEncoder,
    _infonce,
    _isometry,
    _label_r2,
    _mse,
    _noise,
    _pad_episode_tokens,
    _pad_only_null_commit,
    _t,
    _uniformity,
    _zero_held,
    module_device,
    restore_row_norm,
)
from imm_stage2e_stable_fairness.stable_matrix import (
    StableTransition,
    active_grad_param_count,
)

ARMS = ("s1_k5_nocrutches", "s1_zerometa")
PRIMARY = (1, 2, 3)


def arm_uses_free_mu(arm: str) -> bool:
    return str(arm) == "s1_k5_nocrutches"


def arm_is_zerometa(arm: str) -> bool:
    return str(arm) == "s1_zerometa"


def stable_parts_tensors(
    encoder: SplitTrunkEncoder,
    transition: StableTransition,
    tokens: torch.Tensor,
    next_roles: torch.Tensor,
    *,
    nouns: torch.Tensor | None = None,
    subject_indices: torch.Tensor | None = None,
    current_roles: torch.Tensor | None = None,
    law_ids: torch.Tensor | None = None,
    free_mu: FreePrototypeBank | None = None,
    null_commit: float = COMMIT,
    arm: str = "s1_zerometa",
) -> dict[str, torch.Tensor]:
    """Compute Stage 2e loss parts with strict metadata isolation per arm."""
    # Neither arm EVER reads subject_indices, current_roles, or law_ids.
    del subject_indices, current_roles, law_ids
    batch_n, steps, length = tokens.shape
    flat_tokens = tokens.reshape(batch_n * steps, length)
    mu, sigma, mu_raw = encoder(flat_tokens)
    mu = mu.view(batch_n, steps, -1)
    sigma = sigma.view(batch_n, steps, -1)
    mu_raw = mu_raw.view(batch_n, steps, -1)
    flat_mu = mu.reshape(batch_n * steps, -1)
    flat_sigma = sigma.reshape(batch_n * steps, -1)
    flat_raw = mu_raw.reshape(batch_n * steps, -1)

    # Strictly detached zero tensor so unused branches never attach mu_trunk to autograd.
    zero = torch.zeros((), device=tokens.device, dtype=sigma.dtype)

    # Stable-matrix next-clause 16-way CE on steps t = 0..steps-1 predicting roles[:, t+1]
    # (exact 1:1 target budget as Causal TF-85k: roles[:, 1:]).
    fwd = transition.forward_episode(sigma, n_predict=steps)
    logits = fwd["logits"]  # (B, steps, 16)
    next_role_ce = nn.functional.cross_entropy(
        logits.reshape(-1, N_SLOTS),
        next_roles.reshape(-1),
    )
    energy = flat_raw.detach().pow(2).sum(dim=-1).mean()

    if arm_is_zerometa(arm):
        # Strict 100% equal-information vs Causal TF-85k: zero noun_ids, zero μ losses, zero σ noun-R².
        del nouns, free_mu, null_commit
        return {
            "infonce_mu": zero,
            "infonce_sigma": zero,
            "commit_mu": zero,
            "commit_sigma": zero,
            "commit_null": zero,
            "isometry": zero,
            "synthetic_oov": zero,
            "oov_infonce": zero,
            "oov_uniformity": zero,
            "oov_twoview": zero,
            "next_role_ce": next_role_ce,
            "cross_role": zero,
            "cross_noun": zero,
            "uniformity": zero,
            "energy": energy,
            "logits": logits,
            "alphas": fwd["alphas"],
            "sigma_hat": fwd["sigma_hat"],
            "mixed": fwd["mixed"],
        }

    if str(arm) != "s1_k5_nocrutches":
        raise ValueError(f"unknown arm: {arm}")
    if free_mu is None:
        raise RuntimeError("s1_k5_nocrutches requires FreePrototypeBank")
    if nouns is None:
        raise RuntimeError("s1_k5_nocrutches requires nouns")

    # K4 off: free learned unit-norm prototypes + frozen μ∅.
    mu_bank = free_mu()
    noun_labels = nouns[:, None].expand(batch_n, steps).reshape(-1)
    mu_target = mu_bank[nouns]
    null_target = mu_bank[-1]

    # K3 off: zero current-clause role CE / GT σ-ring / current-role R².
    infonce_sigma = zero
    commit_sigma = zero
    cross_role = zero

    # K1 off: pad-only μ∅ (no curated negatives, no subject_indices).
    commit_null = _pad_only_null_commit(
        encoder,
        flat_tokens.shape[0],
        flat_tokens.shape[1],
        null_target,
        null_commit,
    )

    # K2 off: zero synthetic OOV / two-view injection (no subject_indices).
    oov = zero
    oov_infonce = zero
    oov_uniformity = zero
    oov_twoview = zero

    # Remaining non-role μ-cabinet and σ noun-invariance losses (exact Stage 2c K5 parity).
    infonce_mu = _infonce(flat_mu, noun_labels)
    commit_mu = COMMIT * _mse(_noise(mu), mu_target[:, None, :].expand_as(mu))
    isometry = _isometry(encoder)
    cross_noun = _label_r2(flat_sigma, noun_labels)
    uniform = _uniformity(flat_mu, noun_labels)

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
    *,
    free_mu: FreePrototypeBank | None = None,
    null_commit: float = COMMIT,
    arm: str = "s1_zerometa",
    scramble_current_roles: bool = False,
    scramble_subject_indices: bool = False,
    scramble_nouns: bool = False,
    scramble_laws: bool = False,
) -> dict[str, torch.Tensor]:
    """Episode-list wrapper around stable_parts_tensors (supports metadata scramble plumbing)."""
    flat_tokens, flat_subjects, _ = _pad_episode_tokens(batch)
    roles = _t(np.stack([ep["roles"] for ep in batch]), dtype=torch.long)
    nouns = _t([ep["noun"] for ep in batch], dtype=torch.long)
    batch_n = len(batch)
    steps = N_CLAUSES
    tokens = flat_tokens.view(batch_n, steps, -1)
    subject_indices = flat_subjects.view(batch_n, steps)
    next_roles = roles[:, 1 : steps + 1]
    current_roles = (roles[:, :steps] + 7) % N_SLOTS if scramble_current_roles else roles[:, :steps]
    if scramble_subject_indices:
        subject_indices = (subject_indices + 3) % tokens.shape[-1]
    if scramble_nouns:
        nouns = (nouns + 5) % 24
    law_ids = _t([hash(str(ep.get("law", ""))) % 4 for ep in batch], dtype=torch.long)
    if scramble_laws:
        law_ids = (law_ids + 1) % 4
    return stable_parts_tensors(
        encoder,
        transition,
        tokens,
        next_roles,
        nouns=nouns,
        subject_indices=subject_indices,
        current_roles=current_roles,
        law_ids=law_ids,
        free_mu=free_mu,
        null_commit=null_commit,
        arm=arm,
    )


def stable_loss(
    parts: dict[str, torch.Tensor],
    cross_weight: float,
    unif_weight: float,
    isometry_weight: float,
    *,
    arm: str = "s1_zerometa",
) -> torch.Tensor:
    if arm_is_zerometa(arm):
        return parts["next_role_ce"]
    return (
        parts["infonce_mu"]
        + parts["infonce_sigma"]
        + parts["commit_mu"]
        + parts["commit_sigma"]
        + parts["commit_null"]
        + parts["next_role_ce"]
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
    optimizer: torch.optim.Optimizer,
    batch_episodes: int,
    cross_weight: float,
    unif_weight: float,
    *,
    isometry_weight: float = 0.05,
    null_commit: float = COMMIT,
    arm: str = "s1_zerometa",
    free_mu: FreePrototypeBank | None = None,
    record_active_grads: bool = False,
) -> tuple[float, int | None]:
    encoder.train()
    transition.train()
    if free_mu is not None:
        free_mu.train()
    device = module_device(encoder)
    total = torch.zeros((), device=device)
    steps = 0
    n = int(epoch_batch.tokens.shape[0])
    train_params = list(encoder.parameters()) + list(transition.parameters())
    if free_mu is not None:
        train_params += list(free_mu.parameters())
    active_params: int | None = None
    for start in range(0, n, batch_episodes):
        end = min(start + batch_episodes, n)
        parts = stable_parts_tensors(
            encoder,
            transition,
            epoch_batch.tokens[start:end],
            epoch_batch.roles[start:end, 1 : N_CLAUSES + 1],
            nouns=None if arm_is_zerometa(arm) else epoch_batch.nouns[start:end],
            subject_indices=None,
            free_mu=free_mu,
            null_commit=null_commit,
            arm=arm,
        )
        loss = stable_loss(parts, cross_weight, unif_weight, isometry_weight, arm=arm)
        if not torch.isfinite(loss):
            raise RuntimeError("nonfinite loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        _zero_held(encoder)
        if record_active_grads and active_params is None:
            mods = [encoder, transition] + ([free_mu] if free_mu is not None else [])
            active_params = active_grad_param_count(mods)
        nn.utils.clip_grad_norm_(train_params, 5.0)
        optimizer.step()
        restore_row_norm(encoder)
        if free_mu is not None:
            free_mu._renorm()
        total = total + loss.detach()
        steps += 1
    return float(total.detach() / max(steps, 1)), active_params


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
        "plane": sig_arr[:, :, :2],
        "emission": hat_arr[:, :, :2],
        "mu_raw": np.concatenate(raws, axis=0),
    }


def score_aligned(episodes: list[dict], roll: dict) -> dict:
    """hard-next / 16-way NLL from the exact same readout logits used in training."""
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
    *,
    arm: str = "s1_zerometa",
    free_mu: FreePrototypeBank | None = None,
) -> float:
    """Assert train-path stable_parts logits and eval-path rollout_stable logits match == 0.0."""
    encoder.train()
    transition.train()
    parts = stable_parts(encoder, transition, batch, free_mu=free_mu, arm=arm)
    train_logits = parts["logits"].detach().cpu().numpy().astype(np.float64)
    roll = rollout_stable(encoder, transition, batch, batch_size=len(batch))
    eval_logits = roll["logits"]
    return float(np.max(np.abs(train_logits - eval_logits)))
