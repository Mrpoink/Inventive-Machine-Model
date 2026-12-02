"""Score the Stage-2 two-view Outlier arms. Thresholds are read from gates.json.

Eligible arms are outlier_repel (byte-identical to Stage-2 birth) and
twoview_outlier (same OutlierComplement stack plus two-view positive pull).
SplitTrunk σ / (h, S) / slot-delta / 48-ep / scorer / Gate C residual and μ_∅
stay fixed. The campaign SURVIVES when at least one eligible arm clears Gate 0,
the Stage-2 guardrails, Gate C, the scramble trap, and hard_fails.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from imm_nonmultiset_world.world import (
    D_MU,
    HELD_TEMPLATES,
    LAWS,
    N_CLAUSES,
    N_SLOTS,
    apply_law,
    contains_held,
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
from imm_stage2_twoview_outlier.audit import audit_sources
from imm_stage2_twoview_outlier.model import (
    BASIN_TAU,
    SlotDelta,
    SplitTrunkEncoder,
    architecture_audit,
    assert_disjoint_trunks,
    cabinets_with_null,
    embed_factored,
    embedding_unchanged,
    param_count,
    rollout_factored,
    row_norm_report,
    train_factored,
)
from imm_stage2_twoview_outlier.score import (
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
    single_token_pools,
    spike_pools,
    spike_subspace_rate,
    subjectless_train_rows,
    subspace_birth,
    train_center_rows,
    train_pool_rows,
    unit_rows,
)
from imm_stage2_twoview_outlier.thought import empty_map, thought_features

ROOT = Path(__file__).resolve().parents[2]
GATES_PATH = Path(__file__).resolve().parent / "gates.json"
THOUGHT_PATH = Path(__file__).resolve().parent / "thought.py"
WORLD_PATH = Path(__file__).resolve().parents[1] / "imm_nonmultiset_world" / "world.py"
_PREREG_CANDIDATES = (
    Path(
        "/cursor/stores/bc-2f2b707f-b5e4-489f-9f8c-a4db0006b184/docs/stage2-twoview-outlier-preregister.md"
    ),
    Path(
        "/home/mrpoink/.local/state/cursor/agent-stores/cursor_agent_stores/"
        "bc-2f2b707f-b5e4-489f-9f8c-a4db0006b184/files/docs/stage2-twoview-outlier-preregister.md"
    ),
)
PREREG_PATH = next((path for path in _PREREG_CANDIDATES if path.exists()), _PREREG_CANDIDATES[0])
PUBLIC_PATH = ROOT / "public" / "data" / "experiment_stage2_twoview_outlier.json"
SEED_DIR = ROOT / "public" / "data" / "stage2_twoview_outlier"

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
    torch.manual_seed(10_000 * int(seed) + int(arm))


def _weights(gates: dict) -> tuple[float, float, float]:
    inv = gates["invariance"]
    return (
        float(inv["cross_weight"]),
        float(inv["uniformity_weight"]),
        float(inv["isometry_weight"]),
    )


def eligible_arms(gates: dict) -> list[str]:
    return [str(name) for name in gates.get("eligible", ["outlier_repel", "twoview_outlier"])]


def fit_arm(name: str, seed: int, gates: dict, mu_codes: np.ndarray, sigma_codes: np.ndarray):
    fit = gates["fit"]
    epochs = int(fit["epochs"])
    batch = int(fit["batch_episodes"])
    cross_weight, unif_weight, iso_weight = _weights(gates)
    null_commit = float(fit["null_commit"])
    syn_n = int(fit["synthetic_oov_per_batch"])
    syn_w = float(fit["synthetic_oov_weight"])
    oov_nce_w = float(fit["oov_infonce_weight"])
    oov_unif_w = float(fit["oov_uniformity_weight"])
    twoview_w = float(fit.get("oov_twoview_weight", 0.0))
    if name == "outlier_repel":
        # Byte-identical training path to Stage-2 birth 2-OutlierRepel (arm seed 2).
        _arm_seed(seed, 2)
        encoder = SplitTrunkEncoder(pos_free=False)
        assert_disjoint_trunks(encoder)
        delta = SlotDelta(12, 2)
        snapshot = encoder.emb.weight.detach().clone()
        opt = _optimizer(list(encoder.parameters()) + list(delta.parameters()), gates)
        losses = []
        for epoch in range(epochs):
            episodes = train_epoch(seed, epoch)
            losses.append(
                train_factored(
                    encoder,
                    delta,
                    episodes,
                    mu_codes,
                    sigma_codes,
                    opt,
                    True,
                    batch,
                    cross_weight,
                    unif_weight,
                    isometry_weight=iso_weight,
                    null_commit=null_commit,
                    synthetic_oov=True,
                    synthetic_oov_per_batch=syn_n,
                    synthetic_oov_weight=syn_w,
                    oov_infonce_weight=oov_nce_w,
                    oov_uniformity_weight=oov_unif_w,
                    two_view_oov=False,
                    oov_twoview_weight=0.0,
                )
            )
        return {
            "encoder": encoder,
            "delta": delta,
            "snapshot": snapshot,
            "loss": losses,
            "architecture": architecture_audit(encoder),
        }
    if name == "twoview_outlier":
        _arm_seed(seed, 3)
        encoder = SplitTrunkEncoder(pos_free=False)
        assert_disjoint_trunks(encoder)
        delta = SlotDelta(12, 2)
        snapshot = encoder.emb.weight.detach().clone()
        opt = _optimizer(list(encoder.parameters()) + list(delta.parameters()), gates)
        losses = []
        for epoch in range(epochs):
            episodes = train_epoch(seed, epoch)
            losses.append(
                train_factored(
                    encoder,
                    delta,
                    episodes,
                    mu_codes,
                    sigma_codes,
                    opt,
                    True,
                    batch,
                    cross_weight,
                    unif_weight,
                    isometry_weight=iso_weight,
                    null_commit=null_commit,
                    synthetic_oov=True,
                    synthetic_oov_per_batch=syn_n,
                    synthetic_oov_weight=syn_w,
                    oov_infonce_weight=oov_nce_w,
                    oov_uniformity_weight=oov_unif_w,
                    two_view_oov=True,
                    oov_twoview_weight=twoview_w,
                )
            )
        return {
            "encoder": encoder,
            "delta": delta,
            "snapshot": snapshot,
            "loss": losses,
            "architecture": architecture_audit(encoder),
        }
    raise ValueError(name)


def _mean(values: list[float]) -> float:
    if not values:
        return float("nan")
    return float(np.mean(np.asarray(values, dtype=np.float64)))


def score_latent(episodes: list[dict], roll: dict, codes: np.ndarray, coef: float, legacy_temp: float) -> dict:
    per_step_mass = {step: [] for step in range(N_CLAUSES)}
    per_step_legacy = {step: [] for step in range(N_CLAUSES)}
    per_step_generous = {step: [] for step in range(N_CLAUSES)}
    per_step_hard = {step: [] for step in range(N_CLAUSES)}
    per_step_role = {step: [] for step in range(N_CLAUSES)}
    per_law_mass = {law: [] for law in LAWS}
    step0 = []
    step0_oracle = []
    plane_codes = codes[:, :2]
    for index, episode in enumerate(episodes):
        law = episode["law"]
        for step in range(N_CLAUSES):
            now = int(episode["roles"][step])
            nxt = int(episode["roles"][step + 1])
            decoded = nearest_role(roll["plane"][index, step], codes)
            emission = roll["emission"][index, step]
            mass = law_softmax(emission, decoded, nxt, coef)
            generous = law_softmax(emission, now, nxt, coef)
            legacy, pred = soft_mass(emission, nxt, plane_codes, legacy_temp)
            per_step_mass[step].append(mass)
            per_step_legacy[step].append(legacy)
            per_step_generous[step].append(generous)
            per_step_hard[step].append(float(pred == nxt))
            per_step_role[step].append(float(decoded == now))
            if law in per_law_mass and step in PRIMARY:
                per_law_mass[law].append(mass)
            if step == 0 and law in LAWS:
                step0.append(float(implied_law(decoded, pred, law)))
                step0_oracle.append(float(implied_law(now, pred, law)))
    primary = [value for step in PRIMARY for value in per_step_mass[step]]
    legacy_primary = [value for step in PRIMARY for value in per_step_legacy[step]]
    generous_primary = [value for step in PRIMARY for value in per_step_generous[step]]
    hard_primary = [value for step in PRIMARY for value in per_step_hard[step]]
    return {
        "primary": _mean(primary),
        "step": {str(step): _mean(per_step_mass[step]) for step in range(N_CLAUSES)},
        "legacy_primary": _mean(legacy_primary),
        "legacy_step": {str(step): _mean(per_step_legacy[step]) for step in range(N_CLAUSES)},
        "generous_primary": _mean(generous_primary),
        "generous_step": {str(step): _mean(per_step_generous[step]) for step in range(N_CLAUSES)},
        "hard_next": _mean(hard_primary),
        "hard_step": {str(step): _mean(per_step_hard[step]) for step in range(N_CLAUSES)},
        "role_acc": _mean([value for step in range(N_CLAUSES) for value in per_step_role[step]]),
        "by_law": {law: _mean(values) for law, values in per_law_mass.items()},
        "step0_law": _mean(step0),
        "step0_law_oracle": _mean(step0_oracle),
        "n_primary": len(primary),
    }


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


def _clause_emissions(encoder, delta, rows: list[dict]) -> np.ndarray:
    tokens = pad_rows(rows)
    _mu, sigma, _raw = embed_factored(encoder, tokens)
    emissions = np.empty((len(rows), 2), dtype=np.float64)
    for index in range(len(rows)):
        state = empty_map()
        feats = thought_features(state, sigma[index, :2])
        feat = torch.tensor(np.concatenate([sigma[index, :2], feats])[None, :], dtype=torch.float32)
        emissions[index] = sigma[index, :2] + delta(feat).detach().numpy()[0]
    return emissions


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


def _birth_block(encoder, delta, mu_codes: np.ndarray, gates: dict) -> dict:
    rule = gates["birth"]
    lo, hi = rule["tau_perp_clip"]
    coef = float(gates["score_coef"])
    m_all = np.asarray(mu_codes, dtype=np.float64)
    null_row = m_all[-1]
    held = held_birth_rows(0, 1)
    held_alt = held_birth_rows(2, 3)
    mu, sigma, _held_energy = _encode_rows(encoder, held)
    alt_mu, _alt_sigma, _ = _encode_rows(encoder, held_alt)
    held_emit = _clause_emissions(encoder, delta, held)
    centers = train_center_rows()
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
    train = train_pool_rows(0, 1)
    train_alt = train_pool_rows(2, 3)
    train_mu, train_sigma, _ = _encode_rows(encoder, train)
    train_alt_mu, _, _ = _encode_rows(encoder, train_alt)
    train_emit = _clause_emissions(encoder, delta, train)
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
    base = rollout_factored(bundle["encoder"], bundle["delta"], [episode], True)["emission"][0]
    mutated = dict(episode)
    tokens = [np.asarray(row, dtype=np.int64).copy() for row in episode["tokens"]]
    tokens[1] = tokens[3].copy()
    mutated["tokens"] = tokens
    alt = rollout_factored(bundle["encoder"], bundle["delta"], [mutated], True)["emission"][0]
    return bool(np.max(np.abs(base[0] - alt[0])) < 1e-6)


def _roll(bundle: dict, episodes: list[dict]) -> dict:
    return rollout_factored(bundle["encoder"], bundle["delta"], episodes, True)


def _count(bundle: dict) -> int:
    return param_count(bundle["encoder"]) + param_count(bundle["delta"])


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
    held = held_eval(seed)
    seen = seen_eval(seed)
    scrambled = scramble(held, seed)
    iid = iid_eval(seed)
    train_tpl = grid(seed, 7, range(0, 8), (0, 1))
    train_probe = train_epoch(seed, 0)
    if any(contains_held(ep["tokens"]) for ep in train_probe):
        raise RuntimeError("held noun leaked into a train clause")
    arms = {}
    for name in gates["arms"]:
        print(f"seed {seed} arm {name}", flush=True)
        bundle = fit_arm(name, seed, gates, mu_codes, sigma_codes)
        module = bundle["encoder"]
        frozen = embedding_unchanged(module, bundle["snapshot"])
        norms = row_norm_report(module)
        roll_held = _roll(bundle, held)
        train_score_roll = _roll(bundle, train_tpl)
        held_score = score_latent(held, roll_held, sigma_codes, coef, legacy_temp)
        seen_score = score_latent(seen, _roll(bundle, seen), sigma_codes, coef, legacy_temp)
        iid_score = score_latent(iid, _roll(bundle, iid), sigma_codes, coef, legacy_temp)
        train_score = score_latent(train_tpl, train_score_roll, sigma_codes, coef, legacy_temp)
        swap = noun_swap(bundle["encoder"])
        birth = _birth_block(bundle["encoder"], bundle["delta"], mu_codes, gates)
        scr = _roll(bundle, scrambled)
        scrambled_role = score_latent(scrambled, scr, sigma_codes, coef, legacy_temp)["role_acc"]
        scr_clauses = [clause for ep in scrambled for clause in ep["tokens"]]
        scr_mu, _scr_sigma, _scr_energy = embed_factored(bundle["encoder"], pad_batch(scr_clauses))
        scrambled_mu = mention_geometry(scr_mu, np.repeat([ep["noun"] for ep in scrambled], N_CLAUSES))
        dot = ambient_dot(bundle["encoder"], held[0]["tokens"])
        rail = hard_rail(held, roll_held, sigma_codes, coef)
        spike = _spike_rates(bundle["encoder"], mu_codes, birth["tau_perp"], gates)
        autopsy = birth_autopsy(
            birth["held_details"],
            spike["stats"],
            birth["subjectless_stats"],
            birth["tau_perp"],
            float(gates["birth"]["null_cos_max"]),
            float(gates["birth"]["agree_min"]),
            expletive=birth["expletive_stats"],
        )
        centers = train_center_rows()
        center_mu, _, _ = _encode_rows(bundle["encoder"], centers)
        train_r = _pool_r_perp(center_mu, np.array([row["noun"] for row in centers]), mu_codes)
        autopsy["train_noun_r_perp"] = {
            "mean": float(np.mean(train_r)),
            "iqr": float(np.percentile(train_r, 75) - np.percentile(train_r, 25)),
        }
        peek = future_ok(bundle, held[0])
        arms[name] = {
            "loss": [float(value) for value in bundle["loss"]],
            "loss_last": float(bundle["loss"][-1]),
            "loss_first": float(bundle["loss"][0]),
            "held": held_score,
            "seen": seen_score,
            "iid": iid_score,
            "train_template": train_score,
            "noun_swap": swap,
            "birth": birth,
            "scramble_role": scrambled_role,
            "scramble_mu": scrambled_mu,
            "ambient_dot": dot,
            "hard_rail": rail,
            "embedding_frozen": frozen,
            "future_stable": peek,
            "spike": spike,
            "autopsy": autopsy,
            "norms": norms,
            "n_params": _count(bundle),
            "architecture": list(bundle.get("architecture") or []),
            "escaped": bool(held_score["role_acc"] > float(gates["escape_above"])),
        }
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
    }


def pool_seeds(records: list[dict]) -> dict:
    names = list(records[0]["arms"])
    pooled = {}
    for name in names:
        held_primary = [rec["arms"][name]["held"]["primary"] for rec in records]
        step2 = [rec["arms"][name]["held"]["step"]["2"] for rec in records]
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
            "intra": _mean([rec["arms"][name]["birth"]["geometry"]["intra"] for rec in records]),
            "inter": _mean([rec["arms"][name]["birth"]["geometry"]["inter"] for rec in records]),
            "noun_swap": _mean([rec["arms"][name]["noun_swap"] for rec in records]),
            "scramble_role": _mean([rec["arms"][name]["scramble_role"] for rec in records]),
            "scramble_intra": _mean([rec["arms"][name]["scramble_mu"]["intra"] for rec in records]),
            "step0_law": _mean([rec["arms"][name]["held"]["step0_law"] for rec in records]),
            "step0_law_oracle": _mean([rec["arms"][name]["held"]["step0_law_oracle"] for rec in records]),
            "iid": _mean([rec["arms"][name]["iid"]["primary"] for rec in records]),
            "legacy_primary": _mean([rec["arms"][name]["held"]["legacy_primary"] for rec in records]),
            "legacy_step2": _mean([rec["arms"][name]["held"]["legacy_step"]["2"] for rec in records]),
            "generous_primary": _mean([rec["arms"][name]["held"]["generous_primary"] for rec in records]),
            "hard_next": _mean([rec["arms"][name]["held"]["hard_next"] for rec in records]),
            "birth": _mean([rec["arms"][name]["birth"]["rate"] for rec in records]),
            "train_birth": _mean([rec["arms"][name]["birth"]["train_rate"] for rec in records]),
            "tau_perp": _mean([rec["arms"][name]["birth"]["tau_perp"] for rec in records]),
            "subjectless_train": _mean([rec["arms"][name]["birth"]["subjectless_train_rate"] for rec in records]),
            "expletive_train": _mean([rec["arms"][name]["birth"]["expletive_train_rate"] for rec in records]),
            "birth_role": _mean([rec["arms"][name]["birth"]["role_acc"] for rec in records]),
            "role_from_mu": _mean([rec["arms"][name]["birth"]["probes"]["role_from_mu"] for rec in records]),
            "noun_from_sigma": _mean([rec["arms"][name]["birth"]["probes"]["noun_from_sigma"] for rec in records]),
            "role_from_sigma": _mean([rec["arms"][name]["birth"]["probes"]["role_from_sigma"] for rec in records]),
            "noun_from_mu": _mean([rec["arms"][name]["birth"]["probes"]["noun_from_mu"] for rec in records]),
            "dot": max(rec["arms"][name]["ambient_dot"] for rec in records),
            "escapes": [bool(rec["arms"][name]["escaped"]) for rec in records],
            "spike": _mean([rec["arms"][name]["spike"]["rate"] for rec in records]),
            "agreement_spike": _mean([rec["arms"][name]["spike"]["agreement_rate"] for rec in records]),
            "single_token_spike": _mean([rec["arms"][name]["spike"]["single_token_rate"] for rec in records]),
            "autopsy": {
                "span_collapse": int(sum(rec["arms"][name]["autopsy"]["span_collapse"] for rec in records)),
                "null_sink_capture": int(sum(rec["arms"][name]["autopsy"]["null_sink_capture"] for rec in records)),
                "coherence_scatter": int(sum(rec["arms"][name]["autopsy"]["coherence_scatter"] for rec in records)),
                "null_sink_escape": int(sum(rec["arms"][name]["autopsy"]["null_sink_escape"] for rec in records)),
                "cross_role_fail": int(sum(rec["arms"][name]["autopsy"]["cross_role_fail"] for rec in records)),
            },
        }
    return pooled


def _judge_arm(name: str, pooled: dict, records: list[dict], gates: dict) -> dict:
    guard = gates["guardrails"]
    traps = gates["traps"]
    birth_rule = gates["birth"]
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
    # Stage-1 role/step2 floors are dropped on this Stage-2 world; only probe
    # ceilings and inter-noun cosine remain gated.
    guardrails_ok = (
        arm["role_from_mu"] <= float(guard["role_from_mu_max"])
        and arm["noun_from_sigma"] <= float(guard["noun_from_sigma_max"])
        and arm["inter"] <= float(guard["inter_max"])
    )
    if "role_acc_min" in guard:
        guardrails_ok = guardrails_ok and arm["role_acc"] >= float(guard["role_acc_min"])
    if "step2_min" in guard:
        guardrails_ok = guardrails_ok and arm["step2"] >= float(guard["step2_min"])
    guardrails = "SURVIVE" if guardrails_ok else "FAIL"
    spike = float(arm["spike"])
    subjectless = float(arm["subjectless_train"])
    expletive = float(arm["expletive_train"])
    single = float(arm["single_token_spike"])
    if arm["train_birth"] > float(birth_rule["train_birth_void"]):
        gate_c = "VOID"
    else:
        role_ok = arm["birth_role"] >= arm["role_acc"] - float(birth_rule["role_drop_max"])
        train_ok = arm["train_birth"] <= float(birth_rule["train_birth_max"])
        gate_c_bars = (
            arm["birth"] >= float(birth_rule["far_min"])
            and role_ok
            and train_ok
            and spike <= float(birth_rule["spike_max"])
            and subjectless <= float(birth_rule["subjectless_max"])
            and expletive <= float(birth_rule["expletive_max"])
            and single <= float(birth_rule["single_token_spike_max"])
        )
        gate_c = "SURVIVE" if gate_c_bars else "FAIL"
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
        "gate_c": gate_c,
        "trap_scramble": trap_scramble,
        "trap_step0": trap_step0,
        "trap_iid": trap_iid,
        "hard_fails": hard,
        "escape_count": escape_count,
        "escape_rate": escape_count / float(len(records)),
        "spike": spike,
        "agreement_spike": float(arm.get("agreement_spike", float("nan"))),
        "single_token_spike": single,
        "subjectless_train": subjectless,
        "expletive_train": expletive,
        "tau_perp": float(arm.get("tau_perp", float("nan"))),
        "train_birth": float(arm["train_birth"]),
        "birth": float(arm["birth"]),
        "step0_pool": step0_pool,
        "role_median": float(np.median(roles)),
        "role_ge_085": int(np.sum(roles >= 0.85)),
        "primary": arm["primary"],
        "step2": arm["step2"],
        "role_acc": arm["role_acc"],
        "role_from_mu": arm["role_from_mu"],
        "noun_from_sigma": arm["noun_from_sigma"],
        "inter": arm["inter"],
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
        "gate_c": winner["gate_c"],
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
