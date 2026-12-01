"""Score the six arms. Thresholds are read from gates.json. This file does not move them.

Every scored seed enters the pool. A seed that does not escape is not dropped.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from imm_encoder_bridge_stage1b.audit import audit_sources
from imm_encoder_bridge_stage1b.model import (
    CausalPeer,
    FactoredEncoder,
    SlotDelta,
    UnfactoredEncoder,
    embed_factored,
    embed_unfactored,
    embedding_unchanged,
    param_count,
    rollout_factored,
    rollout_peer,
    rollout_unfactored,
    row_norm_report,
    train_factored,
    train_peer,
    train_unfactored,
)
from imm_encoder_bridge_stage1b.score import (
    SCORE_COEF,
    birth_rate,
    cloud_centers,
    group_pools,
    held_birth_rows,
    law_softmax,
    legacy_far_birth,
    mean_offdiag_cosine,
    mean_pairwise_cosine_distance,
    noun_labels_held,
    oracle_masses,
    ridge_accuracy,
    spike_pools,
    train_center_rows,
    train_pool_rows,
    unit_rows,
)
from imm_encoder_bridge_stage1b.thought import empty_map, thought_features
from imm_encoder_bridge_stage1b.world import (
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
    "/cursor/stores/bc-2f2b707f-b5e4-489f-9f8c-a4db0006b184/docs/encoder-bridge-stage1b-preregister.md"
)
PUBLIC_PATH = ROOT / "public" / "data" / "experiment_encoder_bridge_stage1b.json"
SEED_DIR = ROOT / "public" / "data" / "encoder_bridge_stage1b"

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


def _freeze_static(encoder: FactoredEncoder) -> None:
    for name, param in encoder.named_parameters():
        if not name.startswith("emb") and not name.startswith("w_mu") and not name.startswith("w_sigma"):
            param.requires_grad_(False)


def _arm_seed(seed: int, arm: int) -> None:
    torch.manual_seed(10_000 * int(seed) + int(arm))


def _weights(gates: dict) -> tuple[float, float]:
    inv = gates["invariance"]
    return float(inv["cross_weight"]), float(inv["uniformity_weight"])


def fit_arm(name: str, seed: int, gates: dict, mu_codes: np.ndarray, sigma_codes: np.ndarray):
    fit = gates["fit"]
    epochs = int(fit["epochs"])
    batch = int(fit["batch_episodes"])
    cross_weight, unif_weight = _weights(gates)
    if name == "orthogonal":
        _arm_seed(seed, 1)
        encoder = FactoredEncoder(static=False)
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
        return {"encoder": encoder, "delta": delta, "snapshot": snapshot, "loss": losses}
    if name == "unfactored":
        _arm_seed(seed, 2)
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
        return {"encoder": encoder, "delta": delta, "snapshot": snapshot, "loss": losses}
    if name == "static":
        _arm_seed(seed, 3)
        encoder = FactoredEncoder(static=True)
        _freeze_static(encoder)
        delta = SlotDelta(12, 2)
        snapshot = encoder.emb.weight.detach().clone()
        opt = _optimizer([p for p in list(encoder.parameters()) + list(delta.parameters()) if p.requires_grad], gates)
        losses = []
        for epoch in range(epochs):
            episodes = train_epoch(seed, epoch)
            losses.append(
                train_factored(
                    encoder, delta, episodes, mu_codes, sigma_codes, opt, True, batch, cross_weight, unif_weight
                )
            )
        return {"encoder": encoder, "delta": delta, "snapshot": snapshot, "loss": losses}
    if name == "no_thought":
        _arm_seed(seed, 4)
        encoder = FactoredEncoder(static=False)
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
        return {"encoder": encoder, "delta": delta, "snapshot": snapshot, "loss": losses}
    if name == "transformer":
        _arm_seed(seed, 5)
        peer = CausalPeer()
        snapshot = peer.emb.weight.detach().clone()
        opt = _optimizer(list(peer.parameters()), gates)
        losses = []
        for epoch in range(epochs):
            episodes = train_epoch(seed, epoch)
            losses.append(train_peer(peer, episodes, opt, batch))
        return {"peer": peer, "snapshot": snapshot, "loss": losses}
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


def score_peer(episodes: list[dict], roll: dict) -> dict:
    per_step_mass = {step: [] for step in range(N_CLAUSES)}
    per_step_acc = {step: [] for step in range(N_CLAUSES)}
    step0 = []
    for index, episode in enumerate(episodes):
        law = episode["law"]
        for step in range(N_CLAUSES):
            nxt = int(episode["roles"][step + 1])
            now = int(episode["roles"][step])
            mass = float(roll["prob"][index, step, nxt])
            pred = int(roll["pred"][index, step])
            per_step_mass[step].append(mass)
            per_step_acc[step].append(float(pred == nxt))
            if step == 0 and law in LAWS:
                step0.append(float(implied_law(now, pred, law)))
    primary = [value for step in PRIMARY for value in per_step_mass[step]]
    return {
        "primary": _mean(primary),
        "step": {str(step): _mean(per_step_mass[step]) for step in range(N_CLAUSES)},
        "hard_next": _mean([value for step in PRIMARY for value in per_step_acc[step]]),
        "step0_law": _mean(step0),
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
                _, sigma = embed_factored(encoder, tokens)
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


def _encode_rows(encoder, rows: list[dict], factored: bool) -> tuple[np.ndarray, np.ndarray]:
    tokens = np.stack([row["tokens"] for row in rows])
    if factored:
        return embed_factored(encoder, tokens)
    latent = embed_unfactored(encoder, tokens)
    mu = latent[:, :D_MU]
    mu = mu / np.maximum(np.linalg.norm(mu, axis=1, keepdims=True), 1e-8)
    sigma = latent[:, D_MU:]
    return mu, sigma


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
    held = held_birth_rows(0, 1)
    held_alt = held_birth_rows(2, 3)
    mu, sigma = _encode_rows(encoder, held, factored)
    alt_mu, _alt_sigma = _encode_rows(encoder, held_alt, factored)
    centers = train_center_rows()
    center_mu, _center_sigma = _encode_rows(encoder, centers, factored)
    clouds = cloud_centers(center_mu, np.array([row["noun"] for row in centers]))
    gap = mean_pairwise_cosine_distance(clouds)
    held_pools = group_pools(held, mu, alt_mu)
    born = birth_rate(held_pools, clouds, gap, float(rule["agree_min"]), int(rule["k_min"]))
    train = train_pool_rows(0, 1)
    train_alt = train_pool_rows(2, 3)
    train_mu, train_sigma = _encode_rows(encoder, train, factored)
    train_alt_mu, _train_alt_sigma = _encode_rows(encoder, train_alt, factored)
    train_pools = group_pools(train, train_mu, train_alt_mu)
    train_born = birth_rate(train_pools, clouds, gap, float(rule["agree_min"]), int(rule["k_min"]))
    nouns = np.array([row["noun"] for row in held])
    templates = np.array([row["template"] for row in held])
    roles = np.array([row["role"] for row in held])
    plane = sigma[:, :2]
    role_acc = _mean([float(nearest_role(plane[i], role_codes()) == int(roles[i])) for i in range(len(held))])
    geometry = mention_geometry(mu, nouns)
    probes = _probes(mu, sigma, held, gates)
    legacy = legacy_far_birth(mu, nouns, templates, mu_codes)
    return {
        "rate": born["rate"],
        "train_rate": train_born["rate"],
        "legacy_rate": legacy,
        "cloud_gap": gap,
        "role_acc": role_acc,
        "geometry": geometry,
        "probes": probes,
        "n": born["n"],
    }


def _spike_rates(encoder, factored: bool, mu_codes: np.ndarray) -> dict:
    pools = spike_pools()
    flat = [clause for pool in pools for clause in pool]
    tokens = np.stack(flat)
    if factored:
        mu, _sigma = embed_factored(encoder, tokens)
    else:
        latent = embed_unfactored(encoder, tokens)
        mu = latent[:, :D_MU]
    mu = mu.reshape(len(pools), 3, -1)
    births = [float(mean_offdiag_cosine(mu[index]) >= 0.8) for index in range(len(pools))]
    legacy_rows = spike_clauses()
    legacy_tokens = np.stack([row[1] for row in legacy_rows])
    labels = np.array([row[0] for row in legacy_rows])
    if factored:
        legacy_mu, _sigma = embed_factored(encoder, legacy_tokens)
    else:
        latent = embed_unfactored(encoder, legacy_tokens)
        legacy_mu = latent[:, :D_MU]
    legacy = legacy_far_birth(legacy_mu, labels, np.zeros_like(labels), mu_codes)
    return {"rate": float(np.mean(births)), "legacy_rate": legacy, "n": len(births)}


def ambient_dot(encoder, tokens: np.ndarray, factored: bool) -> float:
    if factored:
        mu, sigma = embed_factored(encoder, tokens)
    else:
        latent = embed_unfactored(encoder, tokens)
        mu = latent[:, :D_MU]
        sigma = latent[:, D_MU:]
    left = np.concatenate([mu, np.zeros((mu.shape[0], sigma.shape[1]))], axis=1)
    right = np.concatenate([np.zeros((sigma.shape[0], mu.shape[1])), sigma], axis=1)
    return float(np.max(np.abs(np.sum(left * right, axis=1))))


def future_ok(bundle: dict, episode: dict, name: str) -> bool:
    if name == "transformer":
        peer = bundle["peer"]
        peer.eval()
        with torch.no_grad():
            base = peer(torch.tensor(episode["tokens"].reshape(1, -1), dtype=torch.long)).numpy()
            mutated = episode["tokens"].copy()
            mutated[1] = mutated[3]
            alt = peer(torch.tensor(mutated.reshape(1, -1), dtype=torch.long)).numpy()
        return bool(np.max(np.abs(base[0, 0] - alt[0, 0])) < 1e-5)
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
    if name == "transformer":
        return rollout_peer(bundle["peer"], episodes)
    return rollout_factored(bundle["encoder"], bundle["delta"], episodes, name != "no_thought")


def _count(name: str, bundle: dict) -> int:
    if name == "transformer":
        return param_count(bundle["peer"])
    encoder_params = param_count(bundle["encoder"])
    if name == "static":
        encoder_params = int(sum(p.numel() for p in bundle["encoder"].parameters() if p.requires_grad))
    return encoder_params + param_count(bundle["delta"])


def run_seed(seed: int, gates: dict, scored: bool) -> dict:
    if scored:
        require_preregistered()
    if float(gates["score_coef"]) != SCORE_COEF:
        raise RuntimeError("score coefficient drifted from the calibrated constant")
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
    for name in gates["arms"]:
        print(f"seed {seed} arm {name}", flush=True)
        bundle = fit_arm(name, seed, gates, mu_codes, sigma_codes)
        module = bundle.get("encoder", bundle.get("peer"))
        frozen = embedding_unchanged(module, bundle["snapshot"])
        norms = row_norm_report(module)
        roll_held = _roll(name, bundle, held)
        train_score_roll = _roll(name, bundle, train_tpl)
        if name == "transformer":
            held_score = score_peer(held, roll_held)
            seen_score = score_peer(seen, _roll(name, bundle, seen))
            iid_score = score_peer(iid, _roll(name, bundle, iid))
            train_score = score_peer(train_tpl, train_score_roll)
            swap = None
            birth = None
            scrambled_role = None
            scrambled_mu = None
            dot = None
            rail = None
            spike = None
        else:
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
            scr_mu, _scr_sigma = _encode_rows(
                bundle["encoder"],
                [{"tokens": row} for row in scr_tokens],
                factored,
            )
            scrambled_mu = mention_geometry(scr_mu, np.repeat([ep["noun"] for ep in scrambled], N_CLAUSES))
            dot = ambient_dot(bundle["encoder"], held[0]["tokens"], factored)
            rail = hard_rail(held, roll_held, sigma_codes, coef) if name == "orthogonal" else None
            spike = _spike_rates(bundle["encoder"], True, mu_codes) if name == "orthogonal" else None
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
            "escaped": None
            if held_score.get("role_acc") is None
            else bool(held_score["role_acc"] > float(gates["escape_above"])),
        }
        del bundle
    empty = thought_features(empty_map(), np.zeros(2))
    return {
        "seed": int(seed),
        "arms": arms,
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
        }
        if name != "transformer":
            pooled[name]["role_acc"] = _mean([rec["arms"][name]["held"]["role_acc"] for rec in records])
            pooled[name]["per_seed_role"] = [rec["arms"][name]["held"]["role_acc"] for rec in records]
            pooled[name]["intra"] = _mean([rec["arms"][name]["birth"]["geometry"]["intra"] for rec in records])
            pooled[name]["inter"] = _mean([rec["arms"][name]["birth"]["geometry"]["inter"] for rec in records])
            pooled[name]["noun_swap"] = _mean([rec["arms"][name]["noun_swap"] for rec in records])
            pooled[name]["scramble_role"] = _mean([rec["arms"][name]["scramble_role"] for rec in records])
            pooled[name]["scramble_intra"] = _mean(
                [rec["arms"][name]["scramble_mu"]["intra"] for rec in records]
            )
            pooled[name]["step0_law"] = _mean([rec["arms"][name]["held"]["step0_law"] for rec in records])
            pooled[name]["step0_law_oracle"] = _mean(
                [rec["arms"][name]["held"]["step0_law_oracle"] for rec in records]
            )
            pooled[name]["iid"] = _mean([rec["arms"][name]["iid"]["primary"] for rec in records])
            pooled[name]["legacy_primary"] = _mean([rec["arms"][name]["held"]["legacy_primary"] for rec in records])
            pooled[name]["legacy_step2"] = _mean([rec["arms"][name]["held"]["legacy_step"]["2"] for rec in records])
            pooled[name]["generous_primary"] = _mean(
                [rec["arms"][name]["held"]["generous_primary"] for rec in records]
            )
            pooled[name]["hard_next"] = _mean([rec["arms"][name]["held"]["hard_next"] for rec in records])
            pooled[name]["birth"] = _mean([rec["arms"][name]["birth"]["rate"] for rec in records])
            pooled[name]["train_birth"] = _mean([rec["arms"][name]["birth"]["train_rate"] for rec in records])
            pooled[name]["legacy_birth"] = _mean([rec["arms"][name]["birth"]["legacy_rate"] for rec in records])
            pooled[name]["birth_role"] = _mean([rec["arms"][name]["birth"]["role_acc"] for rec in records])
            pooled[name]["role_from_mu"] = _mean(
                [rec["arms"][name]["birth"]["probes"]["role_from_mu"] for rec in records]
            )
            pooled[name]["noun_from_sigma"] = _mean(
                [rec["arms"][name]["birth"]["probes"]["noun_from_sigma"] for rec in records]
            )
            pooled[name]["role_from_sigma"] = _mean(
                [rec["arms"][name]["birth"]["probes"]["role_from_sigma"] for rec in records]
            )
            pooled[name]["noun_from_mu"] = _mean(
                [rec["arms"][name]["birth"]["probes"]["noun_from_mu"] for rec in records]
            )
            pooled[name]["dot"] = max(rec["arms"][name]["ambient_dot"] for rec in records)
            pooled[name]["escapes"] = [bool(rec["arms"][name]["escaped"]) for rec in records]
        else:
            pooled[name]["step0_law"] = _mean([rec["arms"][name]["held"]["step0_law"] for rec in records])
            pooled[name]["iid"] = _mean([rec["arms"][name]["iid"]["primary"] for rec in records])
            pooled[name]["hard_next"] = _mean([rec["arms"][name]["held"]["hard_next"] for rec in records])
    gaps_thought = [
        rec["arms"]["orthogonal"]["held"]["primary"] - rec["arms"]["no_thought"]["held"]["primary"]
        for rec in records
    ]
    gaps_factor = [
        rec["arms"]["orthogonal"]["held"]["primary"] - rec["arms"]["unfactored"]["held"]["primary"]
        for rec in records
    ]
    gaps_role = [
        rec["arms"]["orthogonal"]["held"]["role_acc"] - rec["arms"]["unfactored"]["held"]["role_acc"]
        for rec in records
    ]
    pooled["gaps"] = {
        "thought": gaps_thought,
        "unfactored_soft": gaps_factor,
        "unfactored_role": gaps_role,
    }
    return pooled


def judge(pooled: dict, records: list[dict], gates: dict) -> dict:
    rule = gates["survive"]
    traps = gates["traps"]
    hard: list[str] = []
    if any(rec["source_audit"] for rec in records):
        hard.append("test_time_rebuild")
    for rec in records:
        for name, arm in rec["arms"].items():
            if not arm["embedding_frozen"]:
                hard.append("held_embedding_moved")
            if not arm["future_stable"]:
                hard.append("future_peek")
            if arm["norms"]["held_train_gap"] > float(gates["norm_gap_max"]):
                hard.append("norm_parity")
        ortho_arm = rec["arms"]["orthogonal"]
        if ortho_arm["ambient_dot"] is not None and ortho_arm["ambient_dot"] > 1e-5:
            hard.append("placement_broken")
    ortho = pooled["orthogonal"]
    step0_pool = max(ortho["step0_law"], ortho["step0_law_oracle"])
    if step0_pool > float(traps["step0_law_max"]):
        hard.append("step0_law_leak")
    if max(rec["arms"]["orthogonal"]["held"]["step0_law"] for rec in records) > float(traps["step0_law_seed_max"]):
        hard.append("step0_law_leak")
    if max(rec["arms"]["orthogonal"]["held"]["step0_law_oracle"] for rec in records) > float(
        traps["step0_law_seed_max"]
    ):
        hard.append("step0_law_leak")
    if ortho["scramble_role"] > float(traps["scramble_role_max"]):
        hard.append("scramble_lexical_leak")
    if ortho["iid"] > float(traps["iid_max"]):
        hard.append("iid_not_collapsed")
    hard = sorted(set(hard))

    escapes = ortho["escapes"]
    escape_count = int(sum(escapes))
    gate_0 = "SURVIVE" if escape_count >= int(gates["escape_min_count"]) else "FAIL"
    role_seeds = sum(gap >= float(rule["role_margin"]) for gap in pooled["gaps"]["unfactored_role"])
    probes = gates["probes"]
    gate_a_bars = (
        ortho["role_acc"] >= float(rule["role_acc_min"])
        and ortho["intra"] >= float(rule["intra_min"])
        and ortho["inter"] <= float(rule["inter_max"])
        and ortho["noun_swap"] >= float(rule["noun_swap_min"])
        and role_seeds >= int(rule["min_seeds"])
        and ortho["role_from_mu"] <= float(probes["role_from_mu_max"])
        and ortho["noun_from_sigma"] <= float(probes["noun_from_sigma_max"])
    )
    gate_a = "SURVIVE" if gate_a_bars else "FAIL"
    soft_seeds = sum(
        gap_t >= float(rule["thought_margin"]) and gap_u >= float(rule["unfactored_soft_margin"])
        for gap_t, gap_u in zip(pooled["gaps"]["thought"], pooled["gaps"]["unfactored_soft"])
    )
    gate_b_bars = (
        ortho["primary"] - pooled["no_thought"]["primary"] >= float(rule["thought_margin"])
        and ortho["primary"] - pooled["unfactored"]["primary"] >= float(rule["unfactored_soft_margin"])
        and ortho["step2"] >= float(rule["step2_min"])
        and soft_seeds >= int(rule["min_seeds"])
    )
    gate_b = "SURVIVE" if gate_b_bars else "FAIL"
    birth_rule = gates["birth"]
    spike_values = [rec["arms"]["orthogonal"]["spike"]["rate"] for rec in records]
    spike = _mean(spike_values)
    if ortho["train_birth"] > float(birth_rule["train_birth_void"]):
        gate_c = "VOID"
    else:
        role_ok = ortho["birth_role"] >= ortho["role_acc"] - float(birth_rule["role_drop_max"])
        gate_c_bars = (
            ortho["birth"] >= float(birth_rule["far_min"])
            and role_ok
            and spike <= float(birth_rule["spike_max"])
        )
        gate_c = "SURVIVE" if gate_c_bars else "FAIL"
    scramble_mu_ok = ortho["scramble_intra"] >= float(traps["scramble_intra_min"])
    scramble_role_ok = ortho["scramble_role"] <= float(traps["scramble_role_pass"])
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
    roles = np.asarray(ortho["per_seed_role"], dtype=np.float64)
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
        "legacy_spike": _mean([rec["arms"]["orthogonal"]["spike"]["legacy_rate"] for rec in records]),
        "step0_pool": step0_pool,
        "role_median": float(np.median(roles)),
        "role_ge_085": int(np.sum(roles >= 0.85)),
        "n_seeds": len(records),
        "public_beat_claim": False,
        "is_general_model": False,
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
