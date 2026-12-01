"""Score the stage-1d arms. Thresholds are read from gates.json. This file does not move them.

Every scored seed enters the pool. A seed that does not escape is not dropped.
Eligible arms are 1d-SplitTrunk and 1d-PosFree. The campaign SURVIVES when at
least one eligible arm clears every gate.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from imm_encoder_bridge_stage1d.audit import audit_sources
from imm_encoder_bridge_stage1d.model import (
    BASIN_TAU,
    SlotDelta,
    SplitTrunkEncoder,
    UnfactoredEncoder,
    architecture_audit,
    assert_disjoint_trunks,
    embed_factored,
    embed_unfactored,
    embedding_unchanged,
    param_count,
    rollout_factored,
    rollout_unfactored,
    row_norm_report,
    train_factored,
    train_unfactored,
)
from imm_encoder_bridge_stage1d.score import (
    SCORE_COEF,
    birth_rate,
    clip_tau_dist,
    cloud_centers,
    energy_spike_rate,
    group_pools,
    held_birth_rows,
    law_softmax,
    legacy_far_birth,
    mean_offdiag_cosine,
    mean_pairwise_cosine_distance,
    noun_labels_held,
    oracle_masses,
    residual_energy,
    ridge_accuracy,
    spike_pools,
    subjectless_negative_rate,
    subjectless_train_rows,
    train_center_rows,
    train_energy_floor,
    train_pool_rows,
    unit_rows,
)
from imm_encoder_bridge_stage1d.thought import empty_map, thought_features
from imm_encoder_bridge_stage1d.world import (
    D_MU,
    HELD_TEMPLATES,
    LAWS,
    N_CLAUSES,
    N_SLOTS,
    apply_law,
    cabinet_codes,
    contains_held,
    fixed_pair,
    grid,
    held_eval,
    iid_eval,
    implied_law,
    memoryless_mixture,
    nearest_role,
    role_codes,
    scramble,
    seen_eval,
    soft_mass,
    spike_clauses,
    train_epoch,
)

ROOT = Path(__file__).resolve().parents[2]
GATES_PATH = Path(__file__).resolve().parent / "gates.json"
WORLD_PATH = Path(__file__).resolve().parent / "world.py"
THOUGHT_PATH = Path(__file__).resolve().parent / "thought.py"
STAGE1_WORLD = Path(__file__).resolve().parents[1] / "imm_encoder_bridge_stage1" / "world.py"
STAGE1_THOUGHT = Path(__file__).resolve().parents[1] / "imm_encoder_bridge_stage1" / "thought.py"
PREREG_PATH = Path(
    "/cursor/stores/bc-2f2b707f-b5e4-489f-9f8c-a4db0006b184/docs/encoder-bridge-stage1d-preregister.md"
)
PUBLIC_PATH = ROOT / "public" / "data" / "experiment_encoder_bridge_stage1d.json"
SEED_DIR = ROOT / "public" / "data" / "encoder_bridge_stage1d"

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


def _weights(gates: dict) -> tuple[float, float]:
    inv = gates["invariance"]
    return float(inv["cross_weight"]), float(inv["uniformity_weight"])


def eligible_arms(gates: dict) -> list[str]:
    return [str(name) for name in gates.get("eligible", ["split_trunk", "pos_free"])]


def fit_arm(name: str, seed: int, gates: dict, mu_codes: np.ndarray, sigma_codes: np.ndarray):
    fit = gates["fit"]
    epochs = int(fit["epochs"])
    batch = int(fit["batch_episodes"])
    cross_weight, unif_weight = _weights(gates)
    if name == "split_trunk":
        _arm_seed(seed, 1)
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
                    encoder, delta, episodes, mu_codes, sigma_codes, opt, True, batch, cross_weight, unif_weight
                )
            )
        return {
            "encoder": encoder,
            "delta": delta,
            "snapshot": snapshot,
            "loss": losses,
            "architecture": architecture_audit(encoder),
        }
    if name == "pos_free":
        _arm_seed(seed, 2)
        encoder = SplitTrunkEncoder(pos_free=True)
        assert_disjoint_trunks(encoder)
        if not encoder.pos_free:
            raise RuntimeError("pos_free flag unset")
        delta = SlotDelta(12, 2)
        snapshot = encoder.emb.weight.detach().clone()
        opt = _optimizer(list(encoder.parameters()) + list(delta.parameters()), gates)
        losses = []
        for epoch in range(epochs):
            episodes = train_epoch(seed, epoch)
            losses.append(
                train_factored(
                    encoder, delta, episodes, mu_codes, sigma_codes, opt, True, batch, cross_weight, unif_weight
                )
            )
        return {
            "encoder": encoder,
            "delta": delta,
            "snapshot": snapshot,
            "loss": losses,
            "architecture": architecture_audit(encoder),
        }
    if name == "unfactored":
        _arm_seed(seed, 3)
        encoder = UnfactoredEncoder()
        delta = SlotDelta(D_MU + 16 + 10, 64)
        snapshot = encoder.emb.weight.detach().clone()
        opt = _optimizer(list(encoder.parameters()) + list(delta.parameters()), gates)
        losses = []
        for epoch in range(epochs):
            episodes = train_epoch(seed, epoch)
            losses.append(
                train_unfactored(
                    encoder, delta, episodes, mu_codes, sigma_codes, opt, batch, cross_weight, unif_weight
                )
            )
        return {"encoder": encoder, "delta": delta, "snapshot": snapshot, "loss": losses, "architecture": []}
    if name == "no_thought":
        # Memoryless control: SplitTrunk encoder, empty thought, same 48-ep budget.
        _arm_seed(seed, 4)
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
                    encoder, delta, episodes, mu_codes, sigma_codes, opt, False, batch, cross_weight, unif_weight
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


def noun_swap(encoder, factored: bool) -> float:
    cosines = []
    for template in HELD_TEMPLATES:
        for role in range(N_SLOTS):
            left, right = fixed_pair(0, 24, template, role)
            tokens = np.stack([left, right])
            if factored:
                _, sigma, _ = embed_factored(encoder, tokens)
            else:
                latent = embed_unfactored(encoder, tokens)
                sigma = latent[:, D_MU:]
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


def _encode_rows(encoder, rows: list[dict], factored: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unit μ, σ, and true ‖μ_raw‖² energy per row."""
    tokens = np.stack([row["tokens"] for row in rows])
    if factored:
        mu, sigma, mu_raw = embed_factored(encoder, tokens)
        energy = residual_energy(mu_raw)
        return mu, sigma, energy
    latent = embed_unfactored(encoder, tokens)
    mu_raw = latent[:, :D_MU]
    energy = residual_energy(mu_raw)
    mu = mu_raw / np.maximum(np.linalg.norm(mu_raw, axis=1, keepdims=True), 1e-8)
    sigma = latent[:, D_MU:]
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


def _birth_block(encoder, factored: bool, mu_codes: np.ndarray, gates: dict) -> dict:
    rule = gates["birth"]
    lo, hi = rule["tau_dist_clip"]
    held = held_birth_rows(0, 1)
    held_alt = held_birth_rows(2, 3)
    mu, sigma, _held_energy = _encode_rows(encoder, held, factored)
    alt_mu, _alt_sigma, _ = _encode_rows(encoder, held_alt, factored)
    centers = train_center_rows()
    center_mu, _center_sigma, center_energy = _encode_rows(encoder, centers, factored)
    clouds = cloud_centers(center_mu, np.array([row["noun"] for row in centers]))
    inter_gap = mean_pairwise_cosine_distance(clouds)
    tau_dist = clip_tau_dist(inter_gap, float(lo), float(hi))
    # center_energy is already ‖μ_raw‖² per row from _encode_rows
    energy_floor = float(np.mean(center_energy))
    held_pools = group_pools(held, mu, alt_mu)
    born = birth_rate(held_pools, clouds, tau_dist, float(rule["agree_min"]), int(rule["k_min"]))
    legacy_born = birth_rate(held_pools, clouds, inter_gap, float(rule["agree_min"]), int(rule["k_min"]))
    train = train_pool_rows(0, 1)
    train_alt = train_pool_rows(2, 3)
    train_mu, train_sigma, _ = _encode_rows(encoder, train, factored)
    train_alt_mu, _, _ = _encode_rows(encoder, train_alt, factored)
    train_pools = group_pools(train, train_mu, train_alt_mu)
    train_born = birth_rate(train_pools, clouds, tau_dist, float(rule["agree_min"]), int(rule["k_min"]))
    nouns = np.array([row["noun"] for row in held])
    templates = np.array([row["template"] for row in held])
    roles = np.array([row["role"] for row in held])
    plane = sigma[:, :2]
    role_acc = _mean([float(nearest_role(plane[i], role_codes()) == int(roles[i])) for i in range(len(held))])
    geometry = mention_geometry(mu, nouns)
    probes = _probes(mu, sigma, held, gates)
    legacy = legacy_far_birth(mu, nouns, templates, mu_codes)
    # Subjectless train negatives under the energy+agreement rule.
    neg_rows = subjectless_train_rows()
    neg_mu, _neg_sigma, neg_energy = _encode_rows(encoder, neg_rows, factored)
    neg = subjectless_negative_rate(
        neg_mu,
        neg_energy,
        np.array([row["noun"] for row in neg_rows]),
        energy_floor,
        float(rule["agree_min"]),
        float(rule["energy_ratio_min"]),
    )
    return {
        "rate": born["rate"],
        "train_rate": train_born["rate"],
        "legacy_rate": legacy,
        "legacy_inter_rate": legacy_born["rate"],
        "cloud_gap": inter_gap,
        "tau_dist": tau_dist,
        "energy_floor": energy_floor,
        "subjectless_train_rate": neg["rate"],
        "role_acc": role_acc,
        "geometry": geometry,
        "probes": probes,
        "n": born["n"],
    }


def _spike_rates(encoder, factored: bool, mu_codes: np.ndarray, energy_floor: float, gates: dict) -> dict:
    rule = gates["birth"]
    pools = spike_pools()
    flat = [clause for pool in pools for clause in pool]
    tokens = np.stack(flat)
    if factored:
        mu, _sigma, mu_raw = embed_factored(encoder, tokens)
        energy = residual_energy(mu_raw)
    else:
        latent = embed_unfactored(encoder, tokens)
        mu_raw = latent[:, :D_MU]
        energy = residual_energy(mu_raw)
        mu = mu_raw
    mu = mu.reshape(len(pools), 3, -1)
    energy = energy.reshape(len(pools), 3)
    gated = energy_spike_rate(
        mu,
        energy,
        energy_floor,
        float(rule["agree_min"]),
        float(rule["energy_ratio_min"]),
    )
    agreement = [float(mean_offdiag_cosine(mu[index]) >= 0.8) for index in range(len(pools))]
    legacy_rows = spike_clauses()
    legacy_tokens = np.stack([row[1] for row in legacy_rows])
    labels = np.array([row[0] for row in legacy_rows])
    if factored:
        legacy_mu, _sigma, _ = embed_factored(encoder, legacy_tokens)
    else:
        latent = embed_unfactored(encoder, legacy_tokens)
        legacy_mu = latent[:, :D_MU]
    legacy = legacy_far_birth(legacy_mu, labels, np.zeros_like(labels), mu_codes)
    return {
        "rate": gated["rate"],
        "agreement_rate": float(np.mean(agreement)),
        "legacy_rate": legacy,
        "n": gated["n"],
    }


def ambient_dot(encoder, tokens: np.ndarray, factored: bool) -> float:
    if factored:
        mu, sigma, _ = embed_factored(encoder, tokens)
    else:
        latent = embed_unfactored(encoder, tokens)
        mu = latent[:, :D_MU]
        sigma = latent[:, D_MU:]
    left = np.concatenate([mu, np.zeros((mu.shape[0], sigma.shape[1]))], axis=1)
    right = np.concatenate([np.zeros((sigma.shape[0], mu.shape[1])), sigma], axis=1)
    return float(np.max(np.abs(np.sum(left * right, axis=1))))


def future_ok(bundle: dict, episode: dict, name: str) -> bool:
    if name == "unfactored":
        base = rollout_unfactored(bundle["encoder"], bundle["delta"], [episode])["emission"][0]
        mutated = dict(episode)
        tokens = episode["tokens"].copy()
        tokens[1] = tokens[3]
        mutated["tokens"] = tokens
        alt = rollout_unfactored(bundle["encoder"], bundle["delta"], [mutated])["emission"][0]
        return bool(np.max(np.abs(base[0] - alt[0])) < 1e-6)
    thought = name != "no_thought"
    base = rollout_factored(bundle["encoder"], bundle["delta"], [episode], thought)["emission"][0]
    mutated = dict(episode)
    tokens = episode["tokens"].copy()
    tokens[1] = tokens[3]
    mutated["tokens"] = tokens
    alt = rollout_factored(bundle["encoder"], bundle["delta"], [mutated], thought)["emission"][0]
    return bool(np.max(np.abs(base[0] - alt[0])) < 1e-6)


def _roll(name: str, bundle: dict, episodes: list[dict]) -> dict:
    if name == "unfactored":
        return rollout_unfactored(bundle["encoder"], bundle["delta"], episodes)
    return rollout_factored(bundle["encoder"], bundle["delta"], episodes, name != "no_thought")


def _count(name: str, bundle: dict) -> int:
    return param_count(bundle["encoder"]) + param_count(bundle["delta"])


def run_seed(seed: int, gates: dict, scored: bool) -> dict:
    if scored:
        require_preregistered()
    if float(gates["score_coef"]) != SCORE_COEF:
        raise RuntimeError("score coefficient drifted from the calibrated constant")
    if abs(float(BASIN_TAU) - 0.0975) > 5e-4:
        raise RuntimeError(f"basin tau drifted: {BASIN_TAU}")
    mu_codes = cabinet_codes(seed)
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
    eligible = set(eligible_arms(gates))
    for name in gates["arms"]:
        print(f"seed {seed} arm {name}", flush=True)
        bundle = fit_arm(name, seed, gates, mu_codes, sigma_codes)
        module = bundle["encoder"]
        frozen = embedding_unchanged(module, bundle["snapshot"])
        norms = row_norm_report(module)
        roll_held = _roll(name, bundle, held)
        train_score_roll = _roll(name, bundle, train_tpl)
        held_score = score_latent(held, roll_held, sigma_codes, coef, legacy_temp)
        seen_score = score_latent(seen, _roll(name, bundle, seen), sigma_codes, coef, legacy_temp)
        iid_score = score_latent(iid, _roll(name, bundle, iid), sigma_codes, coef, legacy_temp)
        train_score = score_latent(train_tpl, train_score_roll, sigma_codes, coef, legacy_temp)
        factored = name != "unfactored"
        swap = noun_swap(bundle["encoder"], factored)
        birth = _birth_block(bundle["encoder"], factored, mu_codes, gates)
        scr = _roll(name, bundle, scrambled)
        scrambled_role = score_latent(scrambled, scr, sigma_codes, coef, legacy_temp)["role_acc"]
        scr_tokens = np.stack([ep["tokens"] for ep in scrambled]).reshape(-1, scrambled[0]["tokens"].shape[-1])
        scr_mu, _scr_sigma, _scr_energy = _encode_rows(
            bundle["encoder"],
            [{"tokens": row} for row in scr_tokens],
            factored,
        )
        scrambled_mu = mention_geometry(scr_mu, np.repeat([ep["noun"] for ep in scrambled], N_CLAUSES))
        dot = ambient_dot(bundle["encoder"], held[0]["tokens"], factored)
        rail = hard_rail(held, roll_held, sigma_codes, coef) if name in eligible else None
        spike = (
            _spike_rates(bundle["encoder"], True, mu_codes, birth["energy_floor"], gates)
            if name in eligible
            else None
        )
        peek = future_ok(bundle, held[0], name)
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
            "norms": norms,
            "n_params": _count(name, bundle),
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
            "legacy_birth": _mean([rec["arms"][name]["birth"]["legacy_rate"] for rec in records]),
            "legacy_inter_birth": _mean([rec["arms"][name]["birth"]["legacy_inter_rate"] for rec in records]),
            "tau_dist": _mean([rec["arms"][name]["birth"]["tau_dist"] for rec in records]),
            "energy_floor": _mean([rec["arms"][name]["birth"]["energy_floor"] for rec in records]),
            "subjectless_train": _mean([rec["arms"][name]["birth"]["subjectless_train_rate"] for rec in records]),
            "birth_role": _mean([rec["arms"][name]["birth"]["role_acc"] for rec in records]),
            "role_from_mu": _mean([rec["arms"][name]["birth"]["probes"]["role_from_mu"] for rec in records]),
            "noun_from_sigma": _mean([rec["arms"][name]["birth"]["probes"]["noun_from_sigma"] for rec in records]),
            "role_from_sigma": _mean([rec["arms"][name]["birth"]["probes"]["role_from_sigma"] for rec in records]),
            "noun_from_mu": _mean([rec["arms"][name]["birth"]["probes"]["noun_from_mu"] for rec in records]),
            "dot": max(rec["arms"][name]["ambient_dot"] for rec in records),
            "escapes": [bool(rec["arms"][name]["escaped"]) for rec in records],
        }
        spike_values = []
        agree_values = []
        legacy_spike = []
        for rec in records:
            spike = rec["arms"][name]["spike"]
            if spike is None:
                continue
            spike_values.append(spike["rate"])
            agree_values.append(spike["agreement_rate"])
            legacy_spike.append(spike["legacy_rate"])
        if spike_values:
            pooled[name]["spike"] = _mean(spike_values)
            pooled[name]["agreement_spike"] = _mean(agree_values)
            pooled[name]["legacy_spike"] = _mean(legacy_spike)
    gaps = {}
    for name in ("split_trunk", "pos_free"):
        if name not in pooled:
            continue
        gaps[name] = {
            "thought": [
                rec["arms"][name]["held"]["primary"] - rec["arms"]["no_thought"]["held"]["primary"]
                for rec in records
            ],
            "unfactored_soft": [
                rec["arms"][name]["held"]["primary"] - rec["arms"]["unfactored"]["held"]["primary"]
                for rec in records
            ],
            "unfactored_role": [
                rec["arms"][name]["held"]["role_acc"] - rec["arms"]["unfactored"]["held"]["role_acc"]
                for rec in records
            ],
        }
    pooled["gaps"] = gaps
    return pooled


def _judge_arm(name: str, pooled: dict, records: list[dict], gates: dict) -> dict:
    rule = gates["survive"]
    traps = gates["traps"]
    birth_rule = gates["birth"]
    probes = gates["probes"]
    arm = pooled[name]
    gaps = pooled["gaps"][name]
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
    role_seeds = sum(gap >= float(rule["role_margin"]) for gap in gaps["unfactored_role"])
    gate_a_bars = (
        arm["role_acc"] >= float(rule["role_acc_min"])
        and arm["intra"] >= float(rule["intra_min"])
        and arm["inter"] <= float(rule["inter_max"])
        and arm["noun_swap"] >= float(rule["noun_swap_min"])
        and role_seeds >= int(rule["min_seeds"])
        and arm["role_from_mu"] <= float(probes["role_from_mu_max"])
        and arm["noun_from_sigma"] <= float(probes["noun_from_sigma_max"])
    )
    gate_a = "SURVIVE" if gate_a_bars else "FAIL"
    soft_seeds = sum(
        gap_t >= float(rule["thought_margin"]) and gap_u >= float(rule["unfactored_soft_margin"])
        for gap_t, gap_u in zip(gaps["thought"], gaps["unfactored_soft"])
    )
    gate_b_bars = (
        arm["primary"] - pooled["no_thought"]["primary"] >= float(rule["thought_margin"])
        and arm["primary"] - pooled["unfactored"]["primary"] >= float(rule["unfactored_soft_margin"])
        and arm["step2"] >= float(rule["step2_min"])
        and soft_seeds >= int(rule["min_seeds"])
    )
    gate_b = "SURVIVE" if gate_b_bars else "FAIL"
    spike = float(arm.get("spike", float("nan")))
    subjectless = float(arm.get("subjectless_train", float("nan")))
    if arm["train_birth"] > float(birth_rule["train_birth_void"]):
        gate_c = "VOID"
    else:
        role_ok = arm["birth_role"] >= arm["role_acc"] - float(birth_rule["role_drop_max"])
        gate_c_bars = (
            arm["birth"] >= float(birth_rule["far_min"])
            and role_ok
            and spike <= float(birth_rule["spike_max"])
            and subjectless <= float(birth_rule["spike_max"])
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
    if hard or (gate_a == "FAIL" and gate_b == "FAIL"):
        overall = "FAIL"
    elif (
        gate_0 == "SURVIVE"
        and gate_a == "SURVIVE"
        and gate_b == "SURVIVE"
        and gate_c == "SURVIVE"
        and trap_scramble == "PASS"
    ):
        overall = "SURVIVE"
    else:
        overall = "PARTIAL"
    roles = np.asarray(arm["per_seed_role"], dtype=np.float64)
    return {
        "overall": overall,
        "gate_0": gate_0,
        "gate_a": gate_a,
        "gate_b": gate_b,
        "gate_c": gate_c,
        "trap_scramble": trap_scramble,
        "trap_step0": trap_step0,
        "trap_iid": trap_iid,
        "hard_fails": hard,
        "escape_count": escape_count,
        "escape_rate": escape_count / float(len(records)),
        "role_seeds": role_seeds,
        "soft_seeds": soft_seeds,
        "spike": spike,
        "agreement_spike": float(arm.get("agreement_spike", float("nan"))),
        "legacy_spike": float(arm.get("legacy_spike", float("nan"))),
        "subjectless_train": subjectless,
        "tau_dist": float(arm.get("tau_dist", float("nan"))),
        "step0_pool": step0_pool,
        "role_median": float(np.median(roles)),
        "role_ge_085": int(np.sum(roles >= 0.85)),
        "primary": arm["primary"],
        "step2": arm["step2"],
        "role_acc": arm["role_acc"],
        "role_from_mu": arm["role_from_mu"],
        "thought_gap": arm["primary"] - pooled["no_thought"]["primary"],
        "unfactored_gap": arm["primary"] - pooled["unfactored"]["primary"],
        "n_seeds": len(records),
    }


def judge(pooled: dict, records: list[dict], gates: dict) -> dict:
    per_arm = {name: _judge_arm(name, pooled, records, gates) for name in eligible_arms(gates)}
    # Winner: prefer SURVIVE, else highest primary among eligible.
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
        "gate_a": winner["gate_a"],
        "gate_b": winner["gate_b"],
        "gate_c": winner["gate_c"],
        "trap_scramble": winner["trap_scramble"],
        "trap_step0": winner["trap_step0"],
        "trap_iid": winner["trap_iid"],
        "hard_fails": hard,
        "escape_count": winner["escape_count"],
        "escape_rate": winner["escape_rate"],
        "role_seeds": winner["role_seeds"],
        "soft_seeds": winner["soft_seeds"],
        "spike": winner["spike"],
        "agreement_spike": winner["agreement_spike"],
        "legacy_spike": winner["legacy_spike"],
        "subjectless_train": winner["subjectless_train"],
        "tau_dist": winner["tau_dist"],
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
        "world_matches_stage1": world == file_sha256(STAGE1_WORLD),
        "thought_matches_stage1": thought == file_sha256(STAGE1_THOUGHT),
        "world_matches_gates": world == gates["world_sha256"],
        "thought_matches_gates": thought == gates["thought_sha256"],
    }


def oracle_ok(gates: dict) -> dict:
    masses = oracle_masses(float(gates["score_coef"]))
    masses["pass"] = bool(masses["min"] >= float(gates["oracle_min"]))
    return masses
