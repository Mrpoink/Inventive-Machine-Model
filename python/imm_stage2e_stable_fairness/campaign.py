"""Stage 2d Stable-Matrix K3: S1 equal-sup transition CE vs S2 (+ train-only recon).

Locked anchors: random_distractor pooled seeds 51–60 for Causal TF / Unfactored (PR #81),
TwoView Coupled (PR #82), K3-NoDirectRoleSup (PR #87). Hard-next / NLL from aligned
readout logits (train == eval). Birth geometry reuses encoder σ[:2] without SlotDelta.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import wilcoxon
from torch import nn

from imm_nonmultiset_world.probes import bucket_by_subject_index, regime_cone_report, singular_energy_ratios
from imm_nonmultiset_world.world import (
    DISTRACTOR_REGIMES,
    D_MU,
    HELD_START,
    HELD_TEMPLATES,
    LAWS,
    MOD,
    N_CLAUSES,
    N_NOUNS,
    N_SLOTS,
    apply_law,
    contains_held,
    cue_swap_pair,
    grid,
    held_eval,
    iid_eval,
    implied_law,
    nearest_role,
    pad_batch,
    render,
    role_codes,
    scramble,
    seen_eval,
    soft_mass,
    train_epoch,
)
from imm_stage2e_stable_fairness.audit import audit_sources
from imm_stage2e_stable_fairness.episode_cache import pregenerate_seed_epochs
from imm_stage2e_stable_fairness.model import (
    BASIN_TAU,
    FreePrototypeBank,
    SplitTrunkEncoder,
    architecture_audit,
    assert_disjoint_trunks,
    cabinets_with_null,
    embed_factored,
    embedding_unchanged,
    device_report,
    get_device,
    get_device_name,
    param_count,
    row_norm_report,
    _t,
)
from imm_stage2e_stable_fairness.stable_matrix import (
    StableTransition,
    core_inference_params,
    mixing_entropy_by_step,
    spectral_autopsy,
)
from imm_stage2e_stable_fairness.stable_train import (
    arm_is_zerometa,
    arm_uses_free_mu,
    future_peek_delta,
    hard_next_mod_split,
    rollout_stable,
    score_aligned,
    train_stable_cached,
)
from imm_stage2e_stable_fairness.score import (
    SCORE_COEF,
    birth_autopsy,
    expletive_train_rows,
    group_pools,
    held_birth_rows,
    law_softmax,
    lock_tau_perp,
    mean_offdiag_cosine,
    noun_labels_held,
    oracle_masses,
    pad_rows,
    r_perp,
    residual_energy,
    ridge_accuracy,
    ridge_beta,
    ridge_predict,
    single_token_pools,
    spike_pools,
    spike_subspace_rate,
    subjectless_train_rows,
    subspace_birth,
    train_center_rows,
    train_pool_rows,
    unit_rows,
)
from imm_stage2e_stable_fairness.thought import empty_map, thought_features

ROOT = Path(__file__).resolve().parents[2]
GATES_PATH = Path(__file__).resolve().parent / "gates.json"
THOUGHT_PATH = Path(__file__).resolve().parent / "thought.py"
WORLD_PATH = Path(__file__).resolve().parents[1] / "imm_nonmultiset_world" / "world.py"
_STORE_DOCS = Path(
    "/home/mrpoink/.local/state/cursor/agent-stores/cursor_agent_stores/"
    "bc-2f2b707f-b5e4-489f-9f8c-a4db0006b184/files/docs"
)
_PREREG_CANDIDATES = (
    Path("/cursor/stores/bc-2f2b707f-b5e4-489f-9f8c-a4db0006b184/docs/stage2e-stable-fairness-preregister.md"),
    _STORE_DOCS / "stage2e-stable-fairness-preregister.md",
)
PREREG_PATH = next((path for path in _PREREG_CANDIDATES if path.exists()), _PREREG_CANDIDATES[1])
PUBLIC_PATH = ROOT / "public" / "data" / "experiment_stage2e_stable_fairness.json"
SEED_DIR = ROOT / "public" / "data" / "stage2e_stable_fairness"
COUPLED_ANCHOR_PATH = _STORE_DOCS / "stage2b-twoview-numbers.json"
BASELINES_ANCHOR_PATH = _STORE_DOCS / "stage2b-baselines-numbers.json"
K5_ANCHOR_PATH = _STORE_DOCS / "stage2c-knockouts-a-numbers.json"
S2D_ANCHOR_PATH = _STORE_DOCS / "stage2d-stable-k3-numbers.json"
ANCHOR_REGIME = "random_distractor"
PRIMARY = (1, 2, 3)


def load_gates() -> dict:
    return json.loads(GATES_PATH.read_text())


def gate_hash(gates: dict | None = None) -> str:
    blob = gates if gates is not None else load_gates()
    raw = json.dumps(blob, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require_preregistered() -> dict:
    gates = load_gates()
    digest = gate_hash(gates)
    if not PREREG_PATH.exists():
        raise RuntimeError("scored run refused: preregister is missing")
    text = PREREG_PATH.read_text()
    if digest not in text:
        raise RuntimeError("scored run refused: preregister does not contain the gate hash")
    world = file_sha256(WORLD_PATH)
    if world != gates["world_sha256"]:
        raise RuntimeError("scored run refused: world.py sha256 does not match gates")
    return gates


def _optimizer(params: list[nn.Parameter], gates: dict) -> torch.optim.Optimizer:
    fit = gates["fit"]
    return torch.optim.Adam(
        params,
        lr=float(fit["lr"]),
        betas=tuple(fit["betas"]),
        eps=float(fit["eps"]),
    )


def _arm_seed(seed: int, arm: int) -> None:
    full = 10_000 * int(seed) + int(arm)
    torch.manual_seed(full)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(full)


def _weights(gates: dict) -> tuple[float, float, float]:
    inv = gates["invariance"]
    return (
        float(inv["cross_weight"]),
        float(inv["uniformity_weight"]),
        float(inv["isometry_weight"]),
    )


def eligible_arms(gates: dict) -> list[str]:
    return [str(name) for name in gates.get("eligible", list(gates["arms"]))]


def load_locked_anchors() -> dict:
    """Pooled 10-seed (51–60) random_distractor anchors — not blind seed 8."""
    coupled = json.loads(COUPLED_ANCHOR_PATH.read_text())
    baselines = json.loads(BASELINES_ANCHOR_PATH.read_text())
    k5_doc = json.loads(K5_ANCHOR_PATH.read_text())
    s2d_doc = json.loads(S2D_ANCHOR_PATH.read_text())
    regimes = baselines["regimes"][ANCHOR_REGIME]
    adv_regimes = baselines["regimes"].get("adversarial_distractor", {})
    c_pool = coupled["pooled"]["twoview_coupled"]
    k5_pool = k5_doc["pooled"]["k5_no_crutches"]
    s2d_pool = s2d_doc["pooled"]["s1_stable_matrix_k3"]
    causal = regimes["causal_tf"]
    unfactored = regimes["unfactored"]
    adv_causal = adv_regimes.get("causal_tf", {})
    adv_unfactored = adv_regimes.get("unfactored", {})
    return {
        "causal_tf": {
            "source": "docs/stage2b-baselines-numbers.json",
            "pr": 81,
            "regime": ANCHOR_REGIME,
            "hard_next": float(causal["hard_next"]),
            "hard_next_step2": float(causal["hard_next_step2"]),
            "nll": float(causal["nll"]),
            "nll_step2": float(causal["nll_step2"]),
            "primary": float(causal.get("primary", causal["hard_next"])),
            "step2": float(causal.get("step2", causal["hard_next_step2"])),
            "adv_hard_next": float(adv_causal.get("hard_next", float("nan"))),
            "adv_hard_next_mod": float(adv_causal.get("hard_next_mod", float("nan"))),
            "adv_hard_next_no_mod": float(adv_causal.get("hard_next_no_mod", float("nan"))),
            "per_seed_hard_next": list(causal["per_seed_hard_next"]),
            "per_seed_hard_next_step2": list(causal["per_seed_hard_next_step2"]),
            "per_seed_nll": list(causal["per_seed_nll"]),
        },
        "unfactored": {
            "source": "docs/stage2b-baselines-numbers.json",
            "pr": 81,
            "regime": ANCHOR_REGIME,
            "hard_next": float(unfactored["hard_next"]),
            "hard_next_step2": float(unfactored["hard_next_step2"]),
            "nll": float(unfactored["nll"]),
            "nll_step2": float(unfactored["nll_step2"]),
            "role_acc": float(unfactored.get("role_acc", unfactored.get("role", float("nan")))),
            "adv_hard_next": float(adv_unfactored.get("hard_next", float("nan"))),
            "per_seed_hard_next": list(unfactored["per_seed_hard_next"]),
            "per_seed_hard_next_step2": list(unfactored["per_seed_hard_next_step2"]),
            "per_seed_nll": list(unfactored["per_seed_nll"]),
        },
        "coupled": {
            "source": "docs/stage2b-twoview-numbers.json",
            "pr": 82,
            "gate_hash": coupled.get("gate_hash"),
            "role": float(c_pool.get("role_acc", c_pool.get("role", float("nan")))),
            "hard_next": float(c_pool["hard_next"]),
            "step2": float(c_pool["hard_step2"]),
            "nll": float(c_pool["nll"]),
            "per_seed_hard_next": list(c_pool["per_seed_hard_next"]),
            "per_seed_nll": list(c_pool["per_seed_nll"]),
        },
        "k5_no_crutches": {
            "source": "docs/stage2c-knockouts-a-numbers.json",
            "pr": 86,
            "hard_next": float(k5_pool["hard_next"]),
            "hard_next_step2": float(k5_pool["hard_step2"]),
            "nll": float(k5_pool["nll"]),
            "role_from_sigma": float(k5_pool.get("role_from_sigma", 0.2578125)),
            "per_seed_hard_next": list(k5_pool["per_seed_hard_next"]),
            "per_seed_nll": list(k5_pool["per_seed_nll"]),
        },
        "s1_stage2d": {
            "source": "docs/stage2d-stable-k3-numbers.json",
            "pr": 90,
            "hard_next": float(s2d_pool["hard_next"]),
            "hard_next_step2": float(s2d_pool["hard_step2"]),
            "nll": float(s2d_pool["nll"]),
            "adv_hard_next": float(s2d_pool["adv_hard_next"]),
            "adv_hard_next_mod": float(s2d_pool["adv_hard_next_mod"]),
            "adv_hard_next_no_mod": float(s2d_pool["adv_hard_next_no_mod"]),
            "role_from_sigma": float(s2d_pool["role_from_sigma"]),
            "per_seed_hard_next": list(s2d_pool["per_seed_hard_next"]),
            "per_seed_hard_next_step2": list(s2d_pool["per_seed_step2"]),
            "per_seed_nll": list(s2d_pool["per_seed_nll"]),
        },
        "causal_tf_core_params": 85776,
        "public_beat_claim": False,
        "is_general_model": False,
    }


def _arm_config(name: str) -> dict:
    if name == "s1_k5_nocrutches":
        return {"arm": name, "use_free_mu": True, "zerometa": False}
    if name == "s1_zerometa":
        return {"arm": name, "use_free_mu": False, "zerometa": True}
    raise ValueError(name)


def fit_arm(name: str, seed: int, gates: dict, mu_codes: np.ndarray, sigma_codes: np.ndarray):
    del sigma_codes
    fit = gates["fit"]
    epochs = int(fit["epochs"])
    batch = int(fit["batch_episodes"])
    cross_weight, unif_weight, iso_weight = _weights(gates)
    null_commit = float(fit["null_commit"])
    train_regime = str(fit.get("train_regime", "random_distractor"))
    arm_seed = int(gates.get("arm_seed", 3))
    cfg = _arm_config(name)
    _arm_seed(seed, arm_seed)
    device = get_device()
    encoder = SplitTrunkEncoder(pos_free=False).to(device)
    assert_disjoint_trunks(encoder)
    transition = StableTransition().to(device)
    free_mu = FreePrototypeBank(seed=seed).to(device) if cfg["use_free_mu"] else None
    free_mu_init = free_mu.raw.detach().cpu().clone() if free_mu is not None else None
    snapshot = encoder.emb.weight.detach().cpu().clone()
    spectral_init = spectral_autopsy(transition)
    params = list(encoder.parameters()) + list(transition.parameters())
    if free_mu is not None:
        params += list(free_mu.parameters())
    opt = _optimizer(params, gates)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    cached = pregenerate_seed_epochs(seed, n_epochs=epochs, regime=train_regime, device=device)
    losses = []
    active_grad_params: int | None = None
    for epoch in range(epochs):
        ep_loss, ep_active = train_stable_cached(
            encoder,
            transition,
            cached[epoch],
            opt,
            batch,
            cross_weight,
            unif_weight,
            isometry_weight=iso_weight,
            null_commit=null_commit,
            arm=name,
            free_mu=free_mu,
            record_active_grads=(epoch == 0),
        )
        losses.append(ep_loss)
        if ep_active is not None and active_grad_params is None:
            active_grad_params = int(ep_active)
    peak_vram = None
    if device.type == "cuda":
        peak_vram = int(torch.cuda.max_memory_allocated(device))
    core_n = core_inference_params(encoder, transition)
    free_mu_n = param_count(free_mu) if free_mu is not None else 0
    total_n = core_n + free_mu_n
    mu_bank = free_mu.snapshot().detach().cpu().numpy() if free_mu is not None else mu_codes
    m_gram = free_mu.gram_report() if free_mu is not None else None
    free_mu_moved = None
    if free_mu is not None and free_mu_init is not None:
        free_mu_moved = bool(float((free_mu.raw.detach().cpu() - free_mu_init).abs().max()) > 1e-8)
    spectral_post = spectral_autopsy(transition)
    peek = future_peek_delta(encoder, transition, held_eval(seed, regime=train_regime)[0])
    transition.bank.assert_stable(tol=1e-5)
    return {
        "encoder": encoder,
        "transition": transition,
        "free_mu": free_mu,
        "mu_bank": mu_bank,
        "m_gram": m_gram,
        "free_mu_moved": free_mu_moved,
        "snapshot": snapshot,
        "loss": losses,
        "architecture": architecture_audit(encoder),
        "train_regime": train_regime,
        "arm": name,
        "core_n_params": core_n,
        "free_mu_n_params": free_mu_n,
        "total_n_params": total_n,
        "active_grad_params": int(active_grad_params or 0),
        "n_params": total_n,
        "peak_vram_bytes": peak_vram,
        "spectral_init": spectral_init,
        "spectral_post": spectral_post,
        "future_peek": float(peek),
    }


def _mean(values: list[float]) -> float:
    if not values:
        return float("nan")
    return float(np.mean(np.asarray(values, dtype=np.float64)))


def score_latent(episodes: list[dict], roll: dict, codes: np.ndarray, coef: float, legacy_temp: float) -> dict:
    """Aligned hard-next / NLL; step0 law trap from σ decode + step-0 next logit."""
    del coef, legacy_temp
    base = score_aligned(episodes, roll)
    step0 = []
    step0_oracle = []
    for index, episode in enumerate(episodes):
        law = episode["law"]
        if law not in LAWS:
            continue
        decoded = nearest_role(roll["plane"][index, 0], codes)
        pred = int(np.argmax(roll["logits"][index, 0]))
        now = int(episode["roles"][0])
        step0.append(float(implied_law(decoded, pred, law)))
        step0_oracle.append(float(implied_law(now, pred, law)))
    base["step0_law"] = _mean(step0)
    base["step0_law_oracle"] = _mean(step0_oracle)
    base["legacy_primary"] = float("nan")
    base["legacy_step"] = {str(step): float("nan") for step in range(N_CLAUSES)}
    base["generous_primary"] = float("nan")
    base["generous_step"] = {str(step): float("nan") for step in range(N_CLAUSES)}
    return base


def hard_rail(episodes: list[dict], roll: dict, codes: np.ndarray, coef: float) -> dict:
    per_step = {step: [] for step in range(N_CLAUSES)}
    per_mass = {step: [] for step in range(N_CLAUSES)}
    plane_codes = codes[:, :2]
    for index, episode in enumerate(episodes):
        if episode["law"] not in LAWS:
            continue
        for step in range(N_CLAUSES):
            decoded = nearest_role(roll["plane"][index, step], codes)
            nxt = apply_law(episode["law"], decoded)
            true = int(episode["roles"][step + 1])
            per_step[step].append(float(nxt == true))
            per_mass[step].append(law_softmax(plane_codes[nxt], decoded, true, coef))
    primary = [value for step in PRIMARY for value in per_step[step]]
    mass = [value for step in PRIMARY for value in per_mass[step]]
    return {
        "primary": _mean(primary),
        "step": {str(step): _mean(per_step[step]) for step in range(N_CLAUSES)},
        "mass": _mean(mass),
        "scaffolded": True,
    }


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    a = a / max(np.linalg.norm(a), 1e-8)
    b = b / max(np.linalg.norm(b), 1e-8)
    return float(np.dot(a, b))


def noun_swap(encoder) -> float:
    cosines = []
    for template in HELD_TEMPLATES:
        for role in range(N_SLOTS):
            rng = np.random.default_rng([0, 24, int(template), int(role), 7])
            left = render(0, role, template, 0, 1, 1, rng=rng, pre_subject_distractor=False)
            right = render(
                24,
                role,
                template,
                0,
                1,
                1,
                length=left["length"],
                prefix_len=left["prefix_len"],
                pre_subject_distractor=False,
            )
            tokens = pad_batch([left["tokens"], right["tokens"]])
            _, sigma, _ = embed_factored(encoder, tokens)
            cosines.append(_cosine(sigma[0], sigma[1]))
    return _mean(cosines)


def mention_geometry(mu: np.ndarray, nouns: np.ndarray) -> dict:
    mu_u = unit_rows(mu)
    gram = mu_u @ mu_u.T
    same = nouns[:, None] == nouns[None, :]
    eye = np.eye(len(nouns), dtype=bool)
    intra = gram[same & ~eye]
    inter = gram[~same]
    return {"intra": float(intra.mean()), "inter": float(inter.mean())}


def _clause_emissions(encoder, transition, rows: list[dict]) -> np.ndarray:
    del transition
    tokens = pad_rows(rows)
    _mu, sigma, _raw = embed_factored(encoder, tokens)
    return np.asarray(sigma[:, :2], dtype=np.float64)


def _encode_rows(encoder, rows: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tokens = pad_rows(rows)
    mu, sigma, mu_raw = embed_factored(encoder, tokens)
    energy = residual_energy(mu_raw)
    return mu, sigma, energy


def _probes(mu: np.ndarray, sigma: np.ndarray, rows: list[dict], gates: dict) -> dict:
    rule = gates["probes"]
    templates = np.array([row["template"] for row in rows])
    roles = np.array([row["role"] for row in rows], dtype=np.int64)
    nouns = noun_labels_held(np.array([row["noun"] for row in rows]))
    fit = templates == int(rule["fit_template"])
    evl = templates == int(rule["eval_template"])
    lam = float(rule["lam"])
    return {
        "role_from_mu": ridge_accuracy(mu, roles, fit, evl, N_SLOTS, lam),
        "noun_from_sigma": ridge_accuracy(sigma, nouns, fit, evl, 8, lam),
        "role_from_sigma": ridge_accuracy(sigma, roles, fit, evl, N_SLOTS, lam),
        "noun_from_mu": ridge_accuracy(mu, nouns, fit, evl, 8, lam),
    }


def _pool_r_perp(mu: np.ndarray, nouns: np.ndarray, m_all: np.ndarray) -> np.ndarray:
    values = []
    for noun in sorted(set(int(n) for n in nouns)):
        block = unit_rows(mu[nouns == noun])
        center = block.mean(axis=0)
        center = center / max(np.linalg.norm(center), 1e-8)
        values.append(r_perp(center, m_all))
    return np.asarray(values, dtype=np.float64)


def _birth_block(encoder, transition, mu_codes: np.ndarray, gates: dict, regime: str = "fixed_distractor") -> dict:
    rule = gates["birth"]
    lo, hi = rule["tau_perp_clip"]
    coef = float(gates["score_coef"])
    m_all = np.asarray(mu_codes, dtype=np.float64)
    null_row = m_all[-1]
    held = held_birth_rows(0, 1, regime=regime)
    held_alt = held_birth_rows(2, 3, regime=regime)
    mu, sigma, _held_energy = _encode_rows(encoder, held)
    alt_mu, _alt_sigma, _ = _encode_rows(encoder, held_alt)
    held_emit = _clause_emissions(encoder, transition, held)
    centers = train_center_rows(regime=regime)
    center_mu, _center_sigma, center_energy = _encode_rows(encoder, centers)
    train_r = _pool_r_perp(center_mu, np.array([row["noun"] for row in centers]), m_all)
    neg_rows = subjectless_train_rows()
    neg_mu, _neg_sigma, _neg_energy = _encode_rows(encoder, neg_rows)
    subjectless_r = _pool_r_perp(neg_mu, np.array([row["noun"] for row in neg_rows]), m_all)
    tau_perp = lock_tau_perp(train_r, subjectless_r, (float(lo), float(hi)))
    held_pools = group_pools(held, mu, alt_mu, sigma=sigma, emissions=held_emit, coef=coef)
    born = subspace_birth(
        held_pools,
        m_all,
        null_row,
        tau_perp,
        float(rule["agree_min"]),
        int(rule["k_min"]),
        float(rule["null_cos_max"]),
        require_adjective=True,
        min_distinct_roles=int(rule["min_distinct_roles"]),
        cross_role_agree_min=float(rule["cross_role_agree_min"]),
        law_surprise_max=float(rule["law_surprise_max"]),
        require_cross_role=True,
    )
    train = train_pool_rows(0, 1, regime=regime)
    train_alt = train_pool_rows(2, 3, regime=regime)
    train_mu, train_sigma, _ = _encode_rows(encoder, train)
    train_alt_mu, _, _ = _encode_rows(encoder, train_alt)
    train_emit = _clause_emissions(encoder, transition, train)
    train_pools = group_pools(
        train,
        train_mu,
        train_alt_mu,
        sigma=train_sigma,
        emissions=train_emit,
        coef=coef,
    )
    train_born = subspace_birth(
        train_pools,
        m_all,
        null_row,
        tau_perp,
        float(rule["agree_min"]),
        int(rule["k_min"]),
        float(rule["null_cos_max"]),
        require_adjective=True,
        min_distinct_roles=int(rule["min_distinct_roles"]),
        cross_role_agree_min=float(rule["cross_role_agree_min"]),
        law_surprise_max=float(rule["law_surprise_max"]),
        require_cross_role=True,
    )
    nouns = np.array([row["noun"] for row in held])
    roles = np.array([row["role"] for row in held])
    plane = sigma[:, :2]
    role_acc = _mean([float(nearest_role(plane[i], role_codes()) == int(roles[i])) for i in range(len(held))])
    geometry = mention_geometry(mu, nouns)
    probes = _probes(mu, sigma, held, gates)
    subj_by_noun = []
    neg_nouns = np.array([row["noun"] for row in neg_rows])
    for noun in sorted(set(int(n) for n in neg_nouns)):
        mask = neg_nouns == noun
        subj_by_noun.append(neg_mu[mask])
    subjectless = spike_subspace_rate(
        np.stack([unit_rows(block) for block in subj_by_noun]),
        m_all,
        null_row,
        tau_perp,
        float(rule["agree_min"]),
        float(rule["null_cos_max"]),
    )
    expl_rows = expletive_train_rows()
    expl_mu, _, _ = _encode_rows(encoder, expl_rows)
    expl_nouns = np.array([row["noun"] for row in expl_rows])
    expl_by_noun = []
    for noun in sorted(set(int(n) for n in expl_nouns)):
        mask = expl_nouns == noun
        expl_by_noun.append(expl_mu[mask])
    expletive = spike_subspace_rate(
        np.stack([unit_rows(block) for block in expl_by_noun]),
        m_all,
        null_row,
        tau_perp,
        float(rule["agree_min"]),
        float(rule["null_cos_max"]),
    )
    return {
        "rate": born["rate"],
        "train_rate": train_born["rate"],
        "tau_perp": tau_perp,
        "train_r_perp_p99": float(np.percentile(train_r, 99)),
        "subjectless_r_perp_p99": float(np.percentile(subjectless_r, 99)),
        "energy_floor": float(np.mean(center_energy)),
        "subjectless_train_rate": subjectless["rate"],
        "expletive_train_rate": expletive["rate"],
        "subjectless_stats": subjectless,
        "expletive_stats": expletive,
        "held_details": born["details"],
        "role_acc": role_acc,
        "geometry": geometry,
        "probes": probes,
        "n": born["n"],
        "regime": str(regime),
    }


def _spike_rates(encoder, mu_codes: np.ndarray, tau_perp: float, gates: dict) -> dict:
    rule = gates["birth"]
    m_all = np.asarray(mu_codes, dtype=np.float64)
    null_row = m_all[-1]
    pools = spike_pools()
    flat = [clause for pool in pools for clause in pool]
    tokens = pad_batch(flat)
    mu, _sigma, _mu_raw = embed_factored(encoder, tokens)
    mu = mu.reshape(len(pools), 3, -1)
    gated = spike_subspace_rate(
        mu,
        m_all,
        null_row,
        tau_perp,
        float(rule["agree_min"]),
        float(rule["null_cos_max"]),
    )
    agreement = [float(mean_offdiag_cosine(mu[index]) >= 0.8) for index in range(len(pools))]
    singles = single_token_pools()
    single_flat = [clause for pool in singles for clause in pool]
    single_mu, _, _ = embed_factored(encoder, pad_batch(single_flat))
    single_mu = single_mu.reshape(len(singles), 3, -1)
    single = spike_subspace_rate(
        single_mu,
        m_all,
        null_row,
        tau_perp,
        float(rule["agree_min"]),
        float(rule["null_cos_max"]),
    )
    return {
        "rate": gated["rate"],
        "agreement_rate": float(np.mean(agreement)),
        "single_token_rate": single["rate"],
        "stats": gated,
        "single_stats": single,
        "n": gated["n"],
    }


def ambient_dot(encoder, tokens) -> float:
    mu, sigma, _ = embed_factored(encoder, tokens)
    left = np.concatenate([mu, np.zeros((mu.shape[0], sigma.shape[1]))], axis=1)
    right = np.concatenate([np.zeros((sigma.shape[0], mu.shape[1])), sigma], axis=1)
    return float(np.max(np.abs(np.sum(left * right, axis=1))))


def future_ok(bundle: dict, episode: dict) -> bool:
    delta = future_peek_delta(bundle["encoder"], bundle["transition"], episode)
    return bool(float(delta) <= 1e-5)


def _roll(bundle: dict, episodes: list[dict]) -> dict:
    return rollout_stable(bundle["encoder"], bundle["transition"], episodes)


def _count(bundle: dict) -> int:
    return int(bundle.get("core_n_params") or core_inference_params(bundle["encoder"], bundle["transition"]))



def _mu_intra_rows(mu: np.ndarray, nouns: np.ndarray) -> list[float]:
    mu = np.asarray(mu, dtype=np.float64)
    nouns = np.asarray(nouns, dtype=np.int64)
    out = []
    for i in range(mu.shape[0]):
        mask = nouns == nouns[i]
        if int(mask.sum()) < 2:
            out.append(1.0)
            continue
        center = mu[mask].mean(axis=0)
        center = center / max(float(np.linalg.norm(center)), 1e-8)
        row = mu[i] / max(float(np.linalg.norm(mu[i])), 1e-8)
        out.append(float(np.dot(row, center)))
    return out


def cue_swap_accuracy(encoder, seed: int, n_pairs: int = 256) -> dict:
    """Role-conflict accuracy on PR #74 cue-swap pairs (exact label-shift)."""
    rng = np.random.default_rng([int(seed), 17])
    codes = role_codes()
    hits = []
    shifts = 0
    for _ in range(int(n_pairs)):
        noun = int(rng.integers(HELD_START, N_NOUNS))
        role = int(rng.integers(0, N_SLOTS))
        template = int(rng.choice(HELD_TEMPLATES))
        left, right = cue_swap_pair(noun, role, template)
        if int(left["role"]) == int(right["role"]):
            continue
        shifts += 1
        tokens = pad_batch([left["tokens"], right["tokens"]])
        _mu, sigma, _ = embed_factored(encoder, tokens)
        pred_l = nearest_role(sigma[0, :2], codes)
        pred_r = nearest_role(sigma[1, :2], codes)
        hits.append(float(pred_l == int(left["role"]) and pred_r == int(right["role"])))
    return {
        "accuracy": _mean(hits),
        "n_shifted": int(shifts),
        "n_pairs": int(n_pairs),
        "label_shift_rate": float(shifts) / float(n_pairs),
        "decoder": "nearest_role_frozen_qr",
    }


def _fit_role_probe(encoder, seed: int, gates: dict) -> np.ndarray:
    """Linear (ridge) role probe on train-template σ planes for K3 Cue-Swap."""
    rule = gates["probes"]
    rows = []
    for template in (0, 1, 2, 3):
        for role in range(N_SLOTS):
            for noun in range(8):
                rng = np.random.default_rng([int(seed), int(template), int(role), int(noun), 11])
                rows.append(
                    render(
                        noun,
                        role,
                        template,
                        int(rng.integers(0, 4)),
                        int(rng.integers(0, 4)),
                        int(rng.integers(0, 8)),
                        regime="random_distractor",
                        rng=rng,
                    )
                )
    tokens = pad_batch([row["tokens"] for row in rows])
    _mu, sigma, _ = embed_factored(encoder, tokens)
    y = np.asarray([row["role"] for row in rows], dtype=np.int64)
    return ridge_beta(sigma, y, N_SLOTS, float(rule["lam"]))


def cue_swap_linear_probe(encoder, seed: int, gates: dict, n_pairs: int = 256) -> dict:
    """K3 Cue-Swap: linear-probe role + sensitivity to cue swap."""
    beta = _fit_role_probe(encoder, seed, gates)
    rng = np.random.default_rng([int(seed), 19])
    hits = []
    flips = []
    shifts = 0
    for _ in range(int(n_pairs)):
        noun = int(rng.integers(HELD_START, N_NOUNS))
        role = int(rng.integers(0, N_SLOTS))
        template = int(rng.choice(HELD_TEMPLATES))
        left, right = cue_swap_pair(noun, role, template)
        if int(left["role"]) == int(right["role"]):
            continue
        shifts += 1
        tokens = pad_batch([left["tokens"], right["tokens"]])
        _mu, sigma, _ = embed_factored(encoder, tokens)
        pred_l = int(ridge_predict(sigma[0:1], beta)[0])
        pred_r = int(ridge_predict(sigma[1:2], beta)[0])
        hits.append(float(pred_l == int(left["role"]) and pred_r == int(right["role"])))
        flips.append(float(pred_l != pred_r))
    return {
        "accuracy": _mean(hits),
        "sensitivity": _mean(flips),
        "n_shifted": int(shifts),
        "n_pairs": int(n_pairs),
        "label_shift_rate": float(shifts) / float(n_pairs),
        "decoder": "linear_probe_role",
    }


def _spectral_rollout(encoder, transition, episodes: list[dict]) -> dict:
    roll = rollout_stable(encoder, transition, episodes[: min(64, len(episodes))])
    alphas = _t(roll["alphas"], dtype=torch.float32)  # (B, N_CLAUSES, R)
    ent_by_step = mixing_entropy_by_step(alphas)
    mixed = _t(roll["mixed"], dtype=torch.float32)  # (B, N_CLAUSES, d, d)
    transition.bank.assert_stable(mixed=mixed, tol=1e-5)
    report = spectral_autopsy(transition, mixed_sample=mixed)
    report["mixing_entropy_mean"] = _mean(ent_by_step) if ent_by_step else float("nan")
    report["mixing_entropy_by_step"] = ent_by_step
    return report


@torch.no_grad()
def eval_recon_held(bundle: dict, seed: int, gates: dict) -> dict:
    recon = bundle.get("recon")
    if recon is None:
        return {}
    from imm_nonmultiset_world.world import PAD, HELD_TEMPLATES

    encoder = bundle["encoder"]
    transition = bundle["transition"]
    encoder.eval()
    transition.eval()
    recon.eval()
    rows = []
    for template in HELD_TEMPLATES:
        for role in range(N_SLOTS):
            for noun in range(24, 32):
                rng = np.random.default_rng([int(seed), int(template), int(role), int(noun), 31])
                rows.append(
                    render(
                        noun,
                        role,
                        template,
                        int(rng.integers(0, 4)),
                        int(rng.integers(0, 4)),
                        int(rng.integers(0, 8)),
                        regime="random_distractor",
                        rng=rng,
                    )
                )
    tokens = pad_rows(rows)  # (N, L) padded with PAD
    mu, sigma, _ = embed_factored(encoder, tokens)
    feats = np.concatenate([mu, sigma], axis=-1)
    logits = recon(_t(feats, dtype=torch.float32), int(tokens.shape[1])).detach().cpu().numpy()  # (N, L, V)
    hits = []
    nlls = []
    for i in range(tokens.shape[0]):
        for pos in range(tokens.shape[1]):
            tgt = int(tokens[i, pos])
            if tgt == int(PAD):
                continue
            row_logits = logits[i, pos]
            pred = int(np.argmax(row_logits))
            hits.append(float(pred == tgt))
            shift = row_logits - row_logits.max()
            p = np.exp(shift)
            p = p / p.sum()
            nlls.append(float(-np.log(max(p[tgt], 1e-12))))
    mean_nll = _mean(nlls)
    return {
        "token_acc": _mean(hits),
        "token_nll": mean_nll,
        "token_ppl": float(np.exp(mean_nll)) if np.isfinite(mean_nll) else float("nan"),
        "n_tokens": len(hits),
    }


def regime_report(encoder, transition, seed: int, regime: str, gates: dict, mu_codes: np.ndarray) -> dict:
    """Full per-regime log: role/MOD splits, hard-next, NLL, cones, subject buckets, Gate C."""
    coef = float(gates["score_coef"])
    legacy_temp = float(gates["legacy_softmax_temp"])
    codes = role_codes()
    episodes = held_eval(seed, regime=regime)
    roll = rollout_stable(encoder, transition, episodes)
    score = score_latent(episodes, roll, codes, coef, legacy_temp)
    hn_mod = hard_next_mod_split(episodes, roll)
    hits = []
    mod_flags = []
    subj = []
    mus = []
    for index, episode in enumerate(episodes):
        for step in range(N_CLAUSES):
            now = int(episode["roles"][step])
            decoded = nearest_role(roll["plane"][index, step], codes)
            hits.append(float(decoded == now))
            tokens = np.asarray(episode["tokens"][step], dtype=np.int64)
            mod_flags.append(bool(MOD in set(int(t) for t in tokens)))
            subj.append(int(episode["subject_indices"][step]))
            mus.append(roll["mu"][index, step])
    mu = np.stack(mus)
    nouns = np.array([int(ep["noun"]) for ep in episodes for _ in range(N_CLAUSES)], dtype=np.int64)
    intra = _mu_intra_rows(mu, nouns)
    mod_hits = [h for h, m in zip(hits, mod_flags) if m]
    no_mod_hits = [h for h, m in zip(hits, mod_flags) if not m]
    role_mod = _mean(mod_hits) if mod_hits else float("nan")
    role_no_mod = _mean(no_mod_hits) if no_mod_hits else float("nan")
    gap = (role_no_mod - role_mod) if mod_hits and no_mod_hits else float("nan")
    cone = singular_energy_ratios(mu)
    birth = _birth_block(encoder, transition, mu_codes, gates, regime=regime)
    spike = _spike_rates(encoder, mu_codes, birth["tau_perp"], gates)
    autopsy = birth_autopsy(
        birth["held_details"],
        spike["stats"],
        birth["subjectless_stats"],
        birth["tau_perp"],
        float(gates["birth"]["null_cos_max"]),
        float(gates["birth"]["agree_min"]),
        expletive=birth["expletive_stats"],
    )
    return {
        "regime": str(regime),
        "role_acc": score["role_acc"],
        "role_mod": role_mod,
        "role_no_mod": role_no_mod,
        "mod_gap_no_minus_mod": gap,
        "mod_clause_rate": float(np.mean(mod_flags)),
        "primary": score["primary"],
        "step2": score["step"]["2"],
        "hard_next": score["hard_next"],
        "hard_step": score["hard_step"],
        "hard_step2": score["hard_step"]["2"],
        "nll": score["nll"],
        "nll_step": score["nll_step"],
        "nll_step2": score["nll_step"]["2"],
        "hard_next_mod": hn_mod["hard_next_mod"],
        "hard_next_no_mod": hn_mod["hard_next_no_mod"],
        "hard_next_mod_gap": hn_mod["mod_gap"],
        "step0_law": score["step0_law"],
        "mu_cone_top1": cone["top1"],
        "mu_cone_top3": cone["top3"],
        "mu_intra_mean": float(np.mean(intra)),
        "subject_idx_role": bucket_by_subject_index(subj, hits),
        "subject_idx_mu_intra": bucket_by_subject_index(subj, intra),
        "score": score,
        "birth": {
            "rate": birth["rate"],
            "train_rate": birth["train_rate"],
            "tau_perp": birth["tau_perp"],
            "subjectless_train_rate": birth["subjectless_train_rate"],
            "expletive_train_rate": birth["expletive_train_rate"],
            "role_acc": birth["role_acc"],
            "probes": birth["probes"],
            "geometry": birth["geometry"],
        },
        "spike": {
            "rate": spike["rate"],
            "agreement_rate": spike["agreement_rate"],
            "single_token_rate": spike["single_token_rate"],
        },
        "autopsy": autopsy,
        "n_clauses": len(hits),
    }


def run_seed(seed: int, gates: dict, scored: bool) -> dict:
    if scored:
        require_preregistered()
    if float(gates["score_coef"]) != SCORE_COEF:
        raise RuntimeError("score coefficient drifted from the calibrated constant")
    if abs(float(BASIN_TAU) - 0.0975) > 5e-4:
        raise RuntimeError(f"basin tau drifted: {BASIN_TAU}")
    mu_codes = cabinets_with_null(seed)
    if mu_codes.shape != (25, D_MU):
        raise RuntimeError(f"expected 25x{D_MU} cabinets+null, got {mu_codes.shape}")
    gram = mu_codes @ mu_codes.T
    if float(np.max(np.abs(gram - np.eye(25)))) > 1e-6:
        raise RuntimeError("cabinets+null are not orthonormal")
    sigma_codes = role_codes()
    coef = float(gates["score_coef"])
    legacy_temp = float(gates["legacy_softmax_temp"])
    train_regime = str(gates["fit"].get("train_regime", "random_distractor"))
    escape_regime = str(gates.get("escape_regime", "random_distractor"))
    scramble_regime = str(gates["traps"].get("scramble_regime", "random_distractor"))
    held_random = held_eval(seed, regime="random_distractor")
    seen = seen_eval(seed, regime="random_distractor")
    scrambled = scramble(held_eval(seed, regime=scramble_regime), seed)
    iid = iid_eval(seed, regime="random_distractor")
    train_tpl = grid(seed, 7, range(0, 8), (0, 1), regime=train_regime)
    train_probe = train_epoch(seed, 0, regime=train_regime)
    if any(contains_held(ep["tokens"]) for ep in train_probe):
        raise RuntimeError("held noun leaked into a train clause")
    arms = {}
    peak_vram_seed = 0
    for name in gates["arms"]:
        print(f"seed {seed} arm {name}", flush=True)
        bundle = fit_arm(name, seed, gates, mu_codes, sigma_codes)
        module = bundle["encoder"]
        arm_mu = np.asarray(bundle.get("mu_bank", mu_codes), dtype=np.float64)
        frozen = embedding_unchanged(module, bundle["snapshot"])
        norms = row_norm_report(module)
        regimes = {}
        for regime in DISTRACTOR_REGIMES:
            print(f"seed {seed} arm {name} regime {regime}", flush=True)
            regimes[regime] = regime_report(module, bundle["transition"], seed, regime, gates, arm_mu)
        gated = regimes[escape_regime]
        held_score = gated["score"]
        seen_score = score_latent(seen, _roll(bundle, seen), sigma_codes, coef, legacy_temp)
        iid_score = score_latent(iid, _roll(bundle, iid), sigma_codes, coef, legacy_temp)
        train_score = score_latent(train_tpl, _roll(bundle, train_tpl), sigma_codes, coef, legacy_temp)
        swap = noun_swap(bundle["encoder"])
        cue = cue_swap_linear_probe(bundle["encoder"], seed, gates)
        scr = _roll(bundle, scrambled)
        scrambled_role = score_latent(scrambled, scr, sigma_codes, coef, legacy_temp)["role_acc"]
        scr_clauses = [clause for ep in scrambled for clause in ep["tokens"]]
        scr_mu, _scr_sigma, _scr_energy = embed_factored(bundle["encoder"], pad_batch(scr_clauses))
        scrambled_mu = mention_geometry(scr_mu, np.repeat([ep["noun"] for ep in scrambled], N_CLAUSES))
        dot = ambient_dot(bundle["encoder"], held_random[0]["tokens"])
        rail = hard_rail(held_random, _roll(bundle, held_random), sigma_codes, coef)
        peek = future_ok(bundle, held_random[0])
        # Convenience aliases from gated random surface + fixed/adversarial binding.
        fixed = regimes["fixed_distractor"]
        adv = regimes["adversarial_distractor"]
        spectral = _spectral_rollout(module, bundle["transition"], held_random)
        n_params = int(bundle.get("n_params") or _count(bundle))
        core_lo = int(gates.get("core_params_min", 81487))
        core_hi = int(gates.get("core_params_max", 90065))
        core_n = int(bundle.get("core_n_params") or _count(bundle))
        arm_row = {
            "loss": [float(value) for value in bundle["loss"]],
            "loss_last": float(bundle["loss"][-1]),
            "loss_first": float(bundle["loss"][0]),
            "held": held_score,
            "seen": seen_score,
            "iid": iid_score,
            "train_template": train_score,
            "noun_swap": swap,
            "cue_swap": cue,
            "regimes": regimes,
            "birth": {
                **regimes["fixed_distractor"]["birth"],
                "rate": regimes["fixed_distractor"]["birth"]["rate"],
                "train_rate": regimes["fixed_distractor"]["birth"]["train_rate"],
                "tau_perp": regimes["fixed_distractor"]["birth"]["tau_perp"],
                "subjectless_train_rate": regimes["fixed_distractor"]["birth"]["subjectless_train_rate"],
                "expletive_train_rate": regimes["fixed_distractor"]["birth"]["expletive_train_rate"],
                "role_acc": regimes["fixed_distractor"]["birth"]["role_acc"],
                "probes": regimes["fixed_distractor"]["birth"]["probes"],
                "geometry": regimes["fixed_distractor"]["birth"]["geometry"],
                "by_regime": {
                    regime: {
                        "rate": regimes[regime]["birth"]["rate"],
                        "train_rate": regimes[regime]["birth"]["train_rate"],
                        "subjectless_train_rate": regimes[regime]["birth"]["subjectless_train_rate"],
                        "expletive_train_rate": regimes[regime]["birth"]["expletive_train_rate"],
                        "spike": regimes[regime]["spike"]["rate"],
                        "single_token_spike": regimes[regime]["spike"]["single_token_rate"],
                        "role_acc": regimes[regime]["birth"]["role_acc"],
                        "probes": regimes[regime]["birth"]["probes"],
                        "geometry": regimes[regime]["birth"]["geometry"],
                        "autopsy": regimes[regime]["autopsy"],
                    }
                    for regime in DISTRACTOR_REGIMES
                },
            },
            "scramble_role": scrambled_role,
            "scramble_mu": scrambled_mu,
            "ambient_dot": dot,
            "hard_rail": rail,
            "embedding_frozen": frozen,
            "future_stable": peek,
            "spike": regimes["fixed_distractor"]["spike"],
            "autopsy": regimes["fixed_distractor"]["autopsy"],
            "norms": norms,
            "n_params": n_params,
            "core_n_params": core_n,
            "free_mu_n_params": int(bundle.get("free_mu_n_params") or 0),
            "total_n_params": int(bundle.get("total_n_params") or n_params),
            "active_grad_params": int(bundle.get("active_grad_params") or 0),
            "core_params_in_band": bool(core_lo <= core_n <= core_hi),
            "m_gram": bundle.get("m_gram"),
            "free_mu_moved": bundle.get("free_mu_moved"),
            "architecture": list(bundle.get("architecture") or []),
            "escaped": bool(held_score["role_acc"] > float(gates["escape_above"])),
            "train_regime": train_regime,
            "arm": str(bundle.get("arm") or name),
            "peak_vram_bytes": bundle.get("peak_vram_bytes"),
            "future_peek": float(bundle.get("future_peek", float("nan"))),
            "spectral_init": bundle.get("spectral_init"),
            "spectral_post": bundle.get("spectral_post"),
            "spectral_rollout": spectral,
            "binding": {
                "adv_role_mod": adv["role_mod"],
                "adv_role_no_mod": adv["role_no_mod"],
                "adv_mod_gap": adv["mod_gap_no_minus_mod"],
                "adv_hard_next_mod": adv.get("hard_next_mod"),
                "adv_hard_next_no_mod": adv.get("hard_next_no_mod"),
                "adv_hard_next_mod_gap": adv.get("hard_next_mod_gap"),
                "fixed_role": fixed["role_acc"],
                "adv_role": adv["role_acc"],
                "fixed_minus_adv_role": fixed["role_acc"] - adv["role_acc"],
                "random_role": regimes["random_distractor"]["role_acc"],
                "random_role_mod": regimes["random_distractor"]["role_mod"],
                "random_hard_next_mod": regimes["random_distractor"].get("hard_next_mod"),
            },
        }
        arms[name] = arm_row
        if bundle.get("peak_vram_bytes"):
            peak_vram_seed = max(peak_vram_seed, int(bundle["peak_vram_bytes"]))
        del bundle
    empty = thought_features(empty_map(), np.zeros(2))
    return {
        "seed": int(seed),
        "arms": arms,
        "basin_tau": float(BASIN_TAU),
        "empty_thought_absmax": float(np.max(np.abs(empty))),
        "train_clauses_checked": len(train_probe),
        "source_audit": audit_sources(),
        "threads": 1,
        "n_cabinets_null": int(mu_codes.shape[0]),
        "public_beat_claim": False,
        "is_general_model": False,
        "escape_regime": escape_regime,
        "train_regime": train_regime,
        "peak_vram_bytes": int(peak_vram_seed),
        "compute": {
            **device_report(),
            "device_name": get_device_name(),
            "max_workers": int(gates.get("max_workers", 1)),
            "threads": 1,
            "peak_vram_bytes": int(peak_vram_seed),
        },
    }


def _wilcoxon_paired(ours: list[float], ref: list[float]) -> float:
    if len(ours) != len(ref):
        raise RuntimeError(f"wilcoxon length mismatch {len(ours)} vs {len(ref)}")
    a = np.asarray(ours, dtype=np.float64)
    b = np.asarray(ref, dtype=np.float64)
    if np.allclose(a - b, 0.0):
        return 1.0
    try:
        _stat, p = wilcoxon(a, b, alternative="two-sided", zero_method="wilcox")
        return float(p)
    except ValueError:
        return 1.0


def _wilcoxon_versus_anchors(per_seed_vals: list[float], field: str = "per_seed_hard_next") -> dict:
    anchors = load_locked_anchors()
    out = {}
    for key in ("causal_tf", "unfactored", "coupled", "k5_no_crutches", "s1_stage2d"):
        if field not in anchors[key]:
            continue
        ref = anchors[key][field]
        out[key] = {
            "p_value": _wilcoxon_paired(per_seed_vals, ref),
            "anchor_mean": float(np.mean(ref)),
            "arm_mean": float(np.mean(per_seed_vals)),
        }
    return out


def pool_seeds(records: list[dict]) -> dict:
    names = list(records[0]["arms"])
    pooled = {}
    for name in names:
        held_primary = [rec["arms"][name]["held"]["primary"] for rec in records]
        step2 = [rec["arms"][name]["held"]["step"]["2"] for rec in records]
        random_rows = [rec["arms"][name]["regimes"]["random_distractor"] for rec in records]
        fixed_rows = [rec["arms"][name]["regimes"]["fixed_distractor"] for rec in records]
        adv_rows = [rec["arms"][name]["regimes"]["adversarial_distractor"] for rec in records]
        random_birth = [rec["arms"][name]["birth"]["by_regime"]["random_distractor"] for rec in records]
        fixed_birth = [rec["arms"][name]["birth"]["by_regime"]["fixed_distractor"] for rec in records]
        pooled[name] = {
            "primary": _mean(held_primary),
            "step2": _mean(step2),
            "per_seed_primary": held_primary,
            "per_seed_step2": step2,
            "seen_primary": _mean([rec["arms"][name]["seen"]["primary"] for rec in records]),
            "train_template_primary": _mean([rec["arms"][name]["train_template"]["primary"] for rec in records]),
            "norm_gap": max(rec["arms"][name]["norms"]["held_train_gap"] for rec in records),
            "role_acc": _mean([rec["arms"][name]["held"]["role_acc"] for rec in records]),
            "per_seed_role": [rec["arms"][name]["held"]["role_acc"] for rec in records],
            "hard_next": _mean([rec["arms"][name]["held"]["hard_next"] for rec in records]),
            "per_seed_hard_next": [rec["arms"][name]["held"]["hard_next"] for rec in records],
            "nll": _mean([rec["arms"][name]["held"]["nll"] for rec in records]),
            "per_seed_nll": [rec["arms"][name]["held"]["nll"] for rec in records],
            "hard_step2": _mean([row["hard_step2"] for row in random_rows]),
            "nll_step2": _mean([row["nll_step2"] for row in random_rows]),
            "intra": _mean([row["birth"]["geometry"]["intra"] for row in random_rows]),
            "inter": _mean([row["birth"]["geometry"]["inter"] for row in random_rows]),
            "noun_swap": _mean([rec["arms"][name]["noun_swap"] for rec in records]),
            "cue_swap_acc": _mean([rec["arms"][name]["cue_swap"]["accuracy"] for rec in records]),
            "scramble_role": _mean([rec["arms"][name]["scramble_role"] for rec in records]),
            "scramble_intra": _mean([rec["arms"][name]["scramble_mu"]["intra"] for rec in records]),
            "step0_law": _mean([rec["arms"][name]["held"]["step0_law"] for rec in records]),
            "step0_law_oracle": _mean([rec["arms"][name]["held"]["step0_law_oracle"] for rec in records]),
            "iid": _mean([rec["arms"][name]["iid"]["primary"] for rec in records]),
            "legacy_primary": _mean([rec["arms"][name]["held"]["legacy_primary"] for rec in records]),
            "legacy_step2": _mean([rec["arms"][name]["held"]["legacy_step"]["2"] for rec in records]),
            "generous_primary": _mean([rec["arms"][name]["held"]["generous_primary"] for rec in records]),
            # Gate C on fixed (and separately random below).
            "birth": _mean([row["rate"] for row in fixed_birth]),
            "train_birth": _mean([row["train_rate"] for row in fixed_birth]),
            "tau_perp": _mean([rec["arms"][name]["birth"]["tau_perp"] for rec in records]),
            "subjectless_train": _mean([row["subjectless_train_rate"] for row in fixed_birth]),
            "expletive_train": _mean([row["expletive_train_rate"] for row in fixed_birth]),
            "birth_role": _mean([row["role_acc"] for row in fixed_birth]),
            "spike": _mean([row["spike"] for row in fixed_birth]),
            "single_token_spike": _mean([row["single_token_spike"] for row in fixed_birth]),
            "agreement_spike": _mean([rec["arms"][name]["spike"]["agreement_rate"] for rec in records]),
            # Guardrails on random birth probes / inter.
            "role_from_mu": _mean([row["birth"]["probes"]["role_from_mu"] for row in random_rows]),
            "noun_from_sigma": _mean([row["birth"]["probes"]["noun_from_sigma"] for row in random_rows]),
            "role_from_sigma": _mean([row["birth"]["probes"]["role_from_sigma"] for row in random_rows]),
            "noun_from_mu": _mean([row["birth"]["probes"]["noun_from_mu"] for row in random_rows]),
            "dot": max(rec["arms"][name]["ambient_dot"] for rec in records),
            "escapes": [bool(rec["arms"][name]["escaped"]) for rec in records],
            "autopsy": {
                "span_collapse": int(sum(rec["arms"][name]["autopsy"]["span_collapse"] for rec in records)),
                "null_sink_capture": int(sum(rec["arms"][name]["autopsy"]["null_sink_capture"] for rec in records)),
                "coherence_scatter": int(sum(rec["arms"][name]["autopsy"]["coherence_scatter"] for rec in records)),
                "null_sink_escape": int(sum(rec["arms"][name]["autopsy"]["null_sink_escape"] for rec in records)),
                "cross_role_fail": int(sum(rec["arms"][name]["autopsy"]["cross_role_fail"] for rec in records)),
            },
            "binding": {
                "adv_role_mod": _mean([rec["arms"][name]["binding"]["adv_role_mod"] for rec in records]),
                "adv_role_no_mod": _mean([rec["arms"][name]["binding"]["adv_role_no_mod"] for rec in records]),
                "adv_mod_gap": _mean([rec["arms"][name]["binding"]["adv_mod_gap"] for rec in records]),
                "fixed_role": _mean([rec["arms"][name]["binding"]["fixed_role"] for rec in records]),
                "adv_role": _mean([rec["arms"][name]["binding"]["adv_role"] for rec in records]),
                "fixed_minus_adv_role": _mean([rec["arms"][name]["binding"]["fixed_minus_adv_role"] for rec in records]),
                "random_role": _mean([rec["arms"][name]["binding"]["random_role"] for rec in records]),
                "random_role_mod": _mean([rec["arms"][name]["binding"]["random_role_mod"] for rec in records]),
                "per_seed_adv_role_mod": [rec["arms"][name]["binding"]["adv_role_mod"] for rec in records],
                "per_seed_adv_mod_gap": [rec["arms"][name]["binding"]["adv_mod_gap"] for rec in records],
                "per_seed_fixed_minus_adv": [rec["arms"][name]["binding"]["fixed_minus_adv_role"] for rec in records],
            },
            "gate_c_by_regime": {
                "fixed_distractor": {
                    "birth": _mean([row["rate"] for row in fixed_birth]),
                    "train_birth": _mean([row["train_rate"] for row in fixed_birth]),
                    "spike": _mean([row["spike"] for row in fixed_birth]),
                    "subjectless": _mean([row["subjectless_train_rate"] for row in fixed_birth]),
                    "expletive": _mean([row["expletive_train_rate"] for row in fixed_birth]),
                    "single_token": _mean([row["single_token_spike"] for row in fixed_birth]),
                    "birth_role": _mean([row["role_acc"] for row in fixed_birth]),
                    "role_acc": _mean([row["role_acc"] for row in fixed_rows]),
                },
                "random_distractor": {
                    "birth": _mean([row["rate"] for row in random_birth]),
                    "train_birth": _mean([row["train_rate"] for row in random_birth]),
                    "spike": _mean([row["spike"] for row in random_birth]),
                    "subjectless": _mean([row["subjectless_train_rate"] for row in random_birth]),
                    "expletive": _mean([row["expletive_train_rate"] for row in random_birth]),
                    "single_token": _mean([row["single_token_spike"] for row in random_birth]),
                    "birth_role": _mean([row["role_acc"] for row in random_birth]),
                    "role_acc": _mean([row["role_acc"] for row in random_rows]),
                },
                "adversarial_distractor": {
                    "birth": _mean([row["birth"]["rate"] for row in adv_rows]),
                    "train_birth": _mean([row["birth"]["train_rate"] for row in adv_rows]),
                    "spike": _mean([row["spike"]["rate"] for row in adv_rows]),
                    "subjectless": _mean([row["birth"]["subjectless_train_rate"] for row in adv_rows]),
                    "expletive": _mean([row["birth"]["expletive_train_rate"] for row in adv_rows]),
                    "single_token": _mean([row["spike"]["single_token_rate"] for row in adv_rows]),
                    "birth_role": _mean([row["birth"]["role_acc"] for row in adv_rows]),
                    "role_acc": _mean([row["role_acc"] for row in adv_rows]),
                    "diagnostic": True,
                },
            },
            "per_seed_regimes": {
                "fixed_distractor": {
                    "role": [row["role_acc"] for row in fixed_rows],
                    "role_mod": [row["role_mod"] for row in fixed_rows],
                    "hard_next": [row["hard_next"] for row in fixed_rows],
                    "nll": [row["nll"] for row in fixed_rows],
                    "primary": [row["primary"] for row in fixed_rows],
                    "step2": [row["step2"] for row in fixed_rows],
                    "birth": [row["birth"]["rate"] for row in fixed_rows],
                },
                "random_distractor": {
                    "role": [row["role_acc"] for row in random_rows],
                    "role_mod": [row["role_mod"] for row in random_rows],
                    "hard_next": [row["hard_next"] for row in random_rows],
                    "nll": [row["nll"] for row in random_rows],
                    "primary": [row["primary"] for row in random_rows],
                    "step2": [row["step2"] for row in random_rows],
                    "birth": [row["birth"]["rate"] for row in random_rows],
                },
                "adversarial_distractor": {
                    "role": [row["role_acc"] for row in adv_rows],
                    "role_mod": [row["role_mod"] for row in adv_rows],
                    "hard_next": [row["hard_next"] for row in adv_rows],
                    "hard_next_mod": [row.get("hard_next_mod") for row in adv_rows],
                    "hard_next_no_mod": [row.get("hard_next_no_mod") for row in adv_rows],
                    "nll": [row["nll"] for row in adv_rows],
                    "primary": [row["primary"] for row in adv_rows],
                    "step2": [row["step2"] for row in adv_rows],
                    "birth": [row["birth"]["rate"] for row in adv_rows],
                },
            },
            "wilcoxon_hard_next": _wilcoxon_versus_anchors(
                [rec["arms"][name]["held"]["hard_next"] for rec in records],
                field="per_seed_hard_next",
            ),
            "wilcoxon_nll": _wilcoxon_versus_anchors(
                [rec["arms"][name]["held"]["nll"] for rec in records],
                field="per_seed_nll",
            ),
            "wilcoxon_step2": _wilcoxon_versus_anchors(
                [row["hard_step2"] for row in random_rows],
                field="per_seed_hard_next_step2",
            ),
            "fixed_hard_next": _mean([row["hard_next"] for row in fixed_rows]),
            "fixed_hard_step2": _mean([row["hard_step2"] for row in fixed_rows]),
            "fixed_nll": _mean([row["nll"] for row in fixed_rows]),
            "adv_hard_next": _mean([row["hard_next"] for row in adv_rows]),
            "adv_hard_step2": _mean([row["hard_step2"] for row in adv_rows]),
            "adv_nll": _mean([row["nll"] for row in adv_rows]),
            "adv_hard_next_mod": _mean([row.get("hard_next_mod", float("nan")) for row in adv_rows]),
            "adv_hard_next_no_mod": _mean([row.get("hard_next_no_mod", float("nan")) for row in adv_rows]),
            "adv_hard_next_mod_gap": _mean([row.get("hard_next_mod_gap", float("nan")) for row in adv_rows]),
            "per_seed_future_peek": [float(rec["arms"][name].get("future_peek", float("nan"))) for rec in records],
            "future_peek_max": max(float(rec["arms"][name].get("future_peek", 0.0)) for rec in records),
            "spectral_rollout_mean": _mean(
                [rec["arms"][name].get("spectral_rollout", {}).get("max_eig_mag", float("nan")) for rec in records]
            ),
            "spectral": {
                "mean_spectral_norm": _mean(
                    [rec["arms"][name].get("spectral_rollout", {}).get("mean_spectral_norm", float("nan")) for rec in records]
                ),
                "max_spectral_norm": max(
                    float(rec["arms"][name].get("spectral_rollout", {}).get("max_spectral_norm", float("nan")))
                    for rec in records
                ),
                "mean_eig_mag": _mean(
                    [rec["arms"][name].get("spectral_rollout", {}).get("mean_eig_mag", float("nan")) for rec in records]
                ),
                "max_eig_mag": max(
                    float(rec["arms"][name].get("spectral_rollout", {}).get("max_eig_mag", float("nan")))
                    for rec in records
                ),
                "frac_near_unitary": _mean(
                    [rec["arms"][name].get("spectral_rollout", {}).get("frac_near_unitary", float("nan")) for rec in records]
                ),
                "mixed_max_eig_mag": max(
                    float(rec["arms"][name].get("spectral_rollout", {}).get("mixed_max_eig_mag", float("nan")))
                    for rec in records
                ),
                "mixed_mean_eig_mag": _mean(
                    [rec["arms"][name].get("spectral_rollout", {}).get("mixed_mean_eig_mag", float("nan")) for rec in records]
                ),
                "mixed_max_spectral_norm": max(
                    float(rec["arms"][name].get("spectral_rollout", {}).get("mixed_max_spectral_norm", float("nan")))
                    for rec in records
                ),
                "mixing_entropy_mean": _mean(
                    [rec["arms"][name].get("spectral_rollout", {}).get("mixing_entropy_mean", float("nan")) for rec in records]
                ),
                "mixing_entropy_by_step": [
                    _mean(
                        [
                            rec["arms"][name].get("spectral_rollout", {}).get("mixing_entropy_by_step", [float("nan")] * N_CLAUSES)[t]
                            for rec in records
                        ]
                    )
                    for t in range(N_CLAUSES)
                ],
            },
            "core_n_params_mean": _mean([rec["arms"][name].get("core_n_params", float("nan")) for rec in records]),
            "free_mu_n_params_mean": _mean([rec["arms"][name].get("free_mu_n_params", 0) for rec in records]),
            "total_n_params_mean": _mean([rec["arms"][name].get("total_n_params", float("nan")) for rec in records]),
            "active_grad_params_mean": _mean([rec["arms"][name].get("active_grad_params", float("nan")) for rec in records]),
        }
        if arm_uses_free_mu(name):
            grams = [rec["arms"][name].get("m_gram") for rec in records if rec["arms"][name].get("m_gram")]
            if grams:
                pooled[name]["m_gram"] = {
                    "offdiag_abs_cos_mean": _mean([g["offdiag_abs_cos_mean"] for g in grams]),
                    "offdiag_abs_cos_max": max(float(g["offdiag_abs_cos_max"]) for g in grams),
                    "effective_rank": _mean([g["effective_rank"] for g in grams]),
                    "singular_min": _mean([g["singular_min"] for g in grams]),
                    "singular_max": _mean([g["singular_max"] for g in grams]),
                    "free_mu_moved_count": int(
                        sum(bool(rec["arms"][name].get("free_mu_moved")) for rec in records)
                    ),
                }
    return pooled


def _gate_c_for_regime(block: dict, birth_rule: dict, role_acc_ref: float) -> str:
    if block["train_birth"] > float(birth_rule["train_birth_void"]):
        return "VOID"
    role_ok = block["birth_role"] >= role_acc_ref - float(birth_rule["role_drop_max"])
    bars = (
        block["birth"] >= float(birth_rule["far_min"])
        and role_ok
        and block["train_birth"] <= float(birth_rule["train_birth_max"])
        and block["spike"] <= float(birth_rule["spike_max"])
        and block["subjectless"] <= float(birth_rule["subjectless_max"])
        and block["expletive"] <= float(birth_rule["expletive_max"])
        and block["single_token"] <= float(birth_rule["single_token_spike_max"])
    )
    return "SURVIVE" if bars else "FAIL"


def _judge_arm(name: str, pooled: dict, records: list[dict], gates: dict) -> dict:
    guard = gates["guardrails"]
    traps = gates["traps"]
    birth_rule = gates["birth"]
    bind = gates["binding"]
    arm = pooled[name]
    hard: list[str] = []
    if any(rec["source_audit"] for rec in records):
        hard.append("test_time_rebuild")
    for rec in records:
        row = rec["arms"][name]
        if not row["embedding_frozen"]:
            hard.append("held_embedding_moved")
        if not row["future_stable"]:
            hard.append("future_peek")
        if row["norms"]["held_train_gap"] > float(gates["norm_gap_max"]):
            hard.append("norm_parity")
        if row["ambient_dot"] is not None and row["ambient_dot"] > 1e-5:
            hard.append("placement_broken")
        if row.get("architecture"):
            hard.append("architecture_assert")
        core_lo = int(gates.get("core_params_min", 81487))
        core_hi = int(gates.get("core_params_max", 90065))
        core_n = int(row.get("core_n_params") or row.get("n_params") or 0)
        if core_n < core_lo or core_n > core_hi:
            hard.append("core_param_count")
        if not row.get("core_params_in_band", True):
            hard.append("core_param_count")
    step0_pool = max(arm["step0_law"], arm["step0_law_oracle"])
    if step0_pool > float(traps["step0_law_max"]):
        hard.append("step0_law_leak")
    if max(rec["arms"][name]["held"]["step0_law"] for rec in records) > float(traps["step0_law_seed_max"]):
        hard.append("step0_law_leak")
    if max(rec["arms"][name]["held"]["step0_law_oracle"] for rec in records) > float(traps["step0_law_seed_max"]):
        hard.append("step0_law_leak")
    if arm["scramble_role"] > float(traps["scramble_role_max"]):
        hard.append("scramble_lexical_leak")
    if arm["iid"] > float(traps["iid_max"]):
        hard.append("iid_not_collapsed")
    hard = sorted(set(hard))

    escapes = arm["escapes"]
    escape_count = int(sum(escapes))
    gate_0 = "SURVIVE" if escape_count >= int(gates["escape_min_count"]) else "FAIL"
    guardrails_ok = (
        arm["role_from_mu"] <= float(guard["role_from_mu_max"])
        and arm["noun_from_sigma"] <= float(guard["noun_from_sigma_max"])
        and arm["inter"] <= float(guard["inter_max"])
    )
    guardrails = "SURVIVE" if guardrails_ok else "FAIL"

    binding_ok = (
        arm["binding"]["adv_role_mod"] >= float(bind["adv_mod_role_min"])
        and arm["binding"]["adv_mod_gap"] <= float(bind["mod_gap_max"])
        and arm["binding"]["fixed_minus_adv_role"] <= float(bind["fixed_minus_adv_role_max"])
    )
    binding = "SURVIVE" if binding_ok else "FAIL"

    gate_c_fixed = _gate_c_for_regime(
        arm["gate_c_by_regime"]["fixed_distractor"],
        birth_rule,
        arm["gate_c_by_regime"]["fixed_distractor"]["role_acc"],
    )
    gate_c_random = _gate_c_for_regime(
        arm["gate_c_by_regime"]["random_distractor"],
        birth_rule,
        arm["gate_c_by_regime"]["random_distractor"]["role_acc"],
    )
    gate_c_adv = _gate_c_for_regime(
        arm["gate_c_by_regime"]["adversarial_distractor"],
        birth_rule,
        arm["gate_c_by_regime"]["adversarial_distractor"]["role_acc"],
    )
    if gate_c_fixed == "VOID" or gate_c_random == "VOID":
        gate_c = "VOID"
    elif gate_c_fixed == "SURVIVE" and gate_c_random == "SURVIVE":
        gate_c = "SURVIVE"
    else:
        gate_c = "FAIL"

    scramble_mu_ok = arm["scramble_intra"] >= float(traps["scramble_intra_min"])
    scramble_role_ok = arm["scramble_role"] <= float(traps["scramble_role_pass"])
    if "scramble_lexical_leak" in hard:
        trap_scramble = "FAIL"
    elif scramble_mu_ok and scramble_role_ok:
        trap_scramble = "PASS"
    else:
        trap_scramble = "PARTIAL"
    trap_step0 = "FAIL" if "step0_law_leak" in hard else "PASS"
    trap_iid = "FAIL" if "iid_not_collapsed" in hard else "PASS"
    if hard:
        overall = "FAIL"
    elif (
        gate_0 == "SURVIVE"
        and guardrails == "SURVIVE"
        and binding == "SURVIVE"
        and gate_c == "SURVIVE"
        and trap_scramble == "PASS"
        and trap_step0 == "PASS"
        and trap_iid == "PASS"
    ):
        overall = "SURVIVE"
    elif gate_0 == "FAIL" and gate_c == "FAIL":
        overall = "FAIL"
    else:
        overall = "PARTIAL"
    roles = np.asarray(arm["per_seed_role"], dtype=np.float64)
    return {
        "overall": overall,
        "gate_0": gate_0,
        "guardrails": guardrails,
        "binding": binding,
        "gate_c": gate_c,
        "gate_c_fixed": gate_c_fixed,
        "gate_c_random": gate_c_random,
        "gate_c_adversarial_diagnostic": gate_c_adv,
        "trap_scramble": trap_scramble,
        "trap_step0": trap_step0,
        "trap_iid": trap_iid,
        "hard_fails": hard,
        "escape_count": escape_count,
        "escape_rate": escape_count / float(len(records)),
        "spike": float(arm["spike"]),
        "agreement_spike": float(arm.get("agreement_spike", float("nan"))),
        "single_token_spike": float(arm["single_token_spike"]),
        "subjectless_train": float(arm["subjectless_train"]),
        "expletive_train": float(arm["expletive_train"]),
        "tau_perp": float(arm.get("tau_perp", float("nan"))),
        "train_birth": float(arm["train_birth"]),
        "birth": float(arm["birth"]),
        "step0_pool": step0_pool,
        "role_median": float(np.median(roles)),
        "role_ge_085": int(np.sum(roles >= 0.85)),
        "primary": arm["primary"],
        "step2": arm["step2"],
        "role_acc": arm["role_acc"],
        "hard_next": arm["hard_next"],
        "nll": arm["nll"],
        "role_from_mu": arm["role_from_mu"],
        "noun_from_sigma": arm["noun_from_sigma"],
        "inter": arm["inter"],
        "binding_metrics": arm["binding"],
        "autopsy": arm["autopsy"],
        "n_seeds": len(records),
    }


def judge(pooled: dict, records: list[dict], gates: dict) -> dict:
    per_arm = {name: _judge_arm(name, pooled, records, gates) for name in eligible_arms(gates)}
    ordered = sorted(
        per_arm.items(),
        key=lambda item: (
            0 if item[1]["overall"] == "SURVIVE" else 1 if item[1]["overall"] == "PARTIAL" else 2,
            -item[1]["primary"],
        ),
    )
    winner_name, winner = ordered[0]
    hard = sorted(set(fail for arm in per_arm.values() for fail in arm["hard_fails"]))
    if hard or all(arm["overall"] == "FAIL" for arm in per_arm.values()):
        overall = "FAIL"
    elif any(arm["overall"] == "SURVIVE" for arm in per_arm.values()):
        overall = "SURVIVE"
    else:
        overall = "PARTIAL"
    return {
        "overall": overall,
        "winner": winner_name,
        "per_arm": per_arm,
        "gate_0": winner["gate_0"],
        "guardrails": winner["guardrails"],
        "binding": winner["binding"],
        "gate_c": winner["gate_c"],
        "gate_c_fixed": winner["gate_c_fixed"],
        "gate_c_random": winner["gate_c_random"],
        "gate_c_adversarial_diagnostic": winner["gate_c_adversarial_diagnostic"],
        "trap_scramble": winner["trap_scramble"],
        "trap_step0": winner["trap_step0"],
        "trap_iid": winner["trap_iid"],
        "hard_fails": hard,
        "escape_count": winner["escape_count"],
        "escape_rate": winner["escape_rate"],
        "spike": winner["spike"],
        "agreement_spike": winner["agreement_spike"],
        "single_token_spike": winner["single_token_spike"],
        "subjectless_train": winner["subjectless_train"],
        "expletive_train": winner["expletive_train"],
        "tau_perp": winner["tau_perp"],
        "train_birth": winner["train_birth"],
        "birth": winner["birth"],
        "step0_pool": winner["step0_pool"],
        "role_median": winner["role_median"],
        "role_ge_085": winner["role_ge_085"],
        "hard_next": winner["hard_next"],
        "nll": winner["nll"],
        "binding_metrics": winner["binding_metrics"],
        "n_seeds": len(records),
        "public_beat_claim": False,
        "is_general_model": False,
        "basin_tau": float(BASIN_TAU),
    }


def world_identity(gates: dict) -> dict:
    world = file_sha256(WORLD_PATH)
    thought = file_sha256(THOUGHT_PATH)
    return {
        "world": world,
        "thought": thought,
        "world_matches_gates": world == gates["world_sha256"],
        "world_package": "imm_nonmultiset_world",
    }


def oracle_ok(gates: dict) -> dict:
    masses = oracle_masses(float(gates["score_coef"]))
    masses["pass"] = bool(masses["min"] >= float(gates["oracle_min"]))
    return masses
