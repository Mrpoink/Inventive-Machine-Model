"""Score the six arms. Thresholds are read from gates.json. This file does not move them."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from imm_encoder_bridge_stage1.audit import audit_sources
from imm_encoder_bridge_stage1.model import (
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
    train_factored,
    train_peer,
    train_unfactored,
)
from imm_encoder_bridge_stage1.thought import thought_features, empty_map
from imm_encoder_bridge_stage1.world import (
    D_MU,
    HELD_START,
    HELD_TEMPLATES,
    LAWS,
    N_CLAUSES,
    N_SLOTS,
    apply_law,
    birth_grid,
    cabinet_codes,
    contains_held,
    fixed_pair,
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
    train_birth_grid,
    train_epoch,
)

ROOT = Path(__file__).resolve().parents[2]
GATES_PATH = Path(__file__).resolve().parent / "gates.json"
PREREG_PATH = Path(
    "/cursor/stores/bc-2f2b707f-b5e4-489f-9f8c-a4db0006b184/docs/encoder-bridge-stage1-preregister.md"
)
PUBLIC_PATH = ROOT / "public" / "data" / "experiment_encoder_bridge_stage1.json"

PRIMARY = (1, 2, 3)


def load_gates() -> dict:
    return json.loads(GATES_PATH.read_text())


def gate_hash(gates: dict | None = None) -> str:
    import hashlib

    blob = gates if gates is not None else load_gates()
    raw = json.dumps(blob, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def require_preregistered() -> dict:
    gates = load_gates()
    digest = gate_hash(gates)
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


def fit_arm(name: str, seed: int, gates: dict, mu_codes: np.ndarray, sigma_codes: np.ndarray):
    fit = gates["fit"]
    epochs = int(fit["epochs"])
    batch = int(fit["batch_episodes"])
    if name == "orthogonal":
        _arm_seed(seed, 1)
        encoder = FactoredEncoder(static=False)
        delta = SlotDelta(12, 2)
        snapshot = encoder.emb.weight.detach().clone()
        opt = _optimizer([p for p in encoder.parameters() if p.requires_grad] + list(delta.parameters()), gates)
        losses = []
        for epoch in range(epochs):
            episodes = train_epoch(seed, epoch)
            losses.append(
                train_factored(encoder, delta, episodes, mu_codes, sigma_codes, opt, True, batch)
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
            losses.append(train_unfactored(encoder, delta, episodes, mu_codes, sigma_codes, opt, batch))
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
                train_factored(encoder, delta, episodes, mu_codes, sigma_codes, opt, True, batch)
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
                train_factored(encoder, delta, episodes, mu_codes, sigma_codes, opt, False, batch)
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


def score_latent(episodes: list[dict], roll: dict, codes: np.ndarray, temp: float) -> dict:
    per_step_mass = {step: [] for step in range(N_CLAUSES)}
    per_step_acc = {step: [] for step in range(N_CLAUSES)}
    per_step_role = {step: [] for step in range(N_CLAUSES)}
    per_law_mass = {law: [] for law in LAWS}
    step0 = []
    step0_oracle = []
    for index, episode in enumerate(episodes):
        law = episode["law"]
        for step in range(N_CLAUSES):
            now = int(episode["roles"][step])
            nxt = int(episode["roles"][step + 1])
            mass, pred = soft_mass(roll["emission"][index, step], nxt, codes, temp)
            role_hat = nearest_role(roll["plane"][index, step], codes)
            per_step_mass[step].append(mass)
            per_step_acc[step].append(float(pred == nxt))
            per_step_role[step].append(float(role_hat == now))
            if law in per_law_mass and step in PRIMARY:
                per_law_mass[law].append(mass)
            if step == 0 and law in LAWS:
                step0.append(float(implied_law(role_hat, pred, law)))
                step0_oracle.append(float(implied_law(now, pred, law)))
    primary = [value for step in PRIMARY for value in per_step_mass[step]]
    return {
        "primary": _mean(primary),
        "step": {str(step): _mean(per_step_mass[step]) for step in range(N_CLAUSES)},
        "step_acc": {str(step): _mean(per_step_acc[step]) for step in range(N_CLAUSES)},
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
        "step_acc": {str(step): _mean(per_step_acc[step]) for step in range(N_CLAUSES)},
        "role_acc": None,
        "by_law": {},
        "step0_law": _mean(step0),
        "n_primary": len(primary),
    }


def hard_rail(episodes: list[dict], roll: dict, codes: np.ndarray) -> dict:
    per_step = {step: [] for step in range(N_CLAUSES)}
    for index, episode in enumerate(episodes):
        if episode["law"] not in LAWS:
            continue
        for step in range(N_CLAUSES):
            decoded = nearest_role(roll["plane"][index, step], codes)
            nxt = apply_law(episode["law"], decoded)
            true = int(episode["roles"][step + 1])
            per_step[step].append(float(nxt == true))
    primary = [value for step in PRIMARY for value in per_step[step]]
    return {
        "primary": _mean(primary),
        "step": {str(step): _mean(per_step[step]) for step in range(N_CLAUSES)},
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
            left, right = fixed_pair(0, HELD_START, template, role)
            tokens = np.stack([left, right])
            if factored:
                _, sigma = embed_factored(encoder, tokens)
            else:
                latent = embed_unfactored(encoder, tokens)
                sigma = latent[:, D_MU:]
            cosines.append(_cosine(sigma[0], sigma[1]))
    return _mean(cosines)


def mention_geometry(mu: np.ndarray, nouns: np.ndarray) -> dict:
    mu = mu / np.maximum(np.linalg.norm(mu, axis=1, keepdims=True), 1e-8)
    gram = mu @ mu.T
    same = nouns[:, None] == nouns[None, :]
    eye = np.eye(len(nouns), dtype=bool)
    intra = gram[same & ~eye]
    inter = gram[~same]
    return {"intra": float(intra.mean()), "inter": float(inter.mean())}


def birth_report(mu: np.ndarray, nouns: np.ndarray, templates: np.ndarray, codes: np.ndarray, gates: dict) -> dict:
    rule = gates["birth"]
    groups = {}
    for index, (noun, template) in enumerate(zip(nouns, templates)):
        groups.setdefault((int(noun), int(template)), []).append(mu[index])
    births = []
    agreements = []
    far_flags = []
    for vectors in groups.values():
        stacked = np.stack(vectors)
        stacked = stacked / np.maximum(np.linalg.norm(stacked, axis=1, keepdims=True), 1e-8)
        if len(stacked) >= 2:
            gram = stacked @ stacked.T
            mask = ~np.eye(len(stacked), dtype=bool)
            agree = float(gram[mask].mean())
        else:
            agree = 1.0
        pooled = stacked.mean(axis=0)
        pooled = pooled / max(np.linalg.norm(pooled), 1e-8)
        dist = np.linalg.norm(codes - pooled.reshape(1, -1), axis=1).min()
        far = bool(dist > float(rule["far_distance"]))
        born = bool(len(stacked) >= int(rule["k_min"]) and agree >= float(rule["agree_min"]) and far)
        births.append(float(born))
        agreements.append(agree)
        far_flags.append(float(far))
    return {
        "rate": _mean(births),
        "agree": _mean(agreements),
        "far": _mean(far_flags),
        "n": len(births),
    }


def _encode_rows(encoder, rows: list[tuple], factored: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tokens = np.stack([row[-1] for row in rows])
    if factored:
        mu, sigma = embed_factored(encoder, tokens)
        plane = sigma[:, :2]
    else:
        latent = embed_unfactored(encoder, tokens)
        mu = latent[:, :D_MU]
        mu = mu / np.maximum(np.linalg.norm(mu, axis=1, keepdims=True), 1e-8)
        sigma = latent[:, D_MU:]
        plane = sigma[:, :2]
    nouns = np.array([row[0] for row in rows])
    templates = np.array([row[1] for row in rows])
    return mu, plane, nouns, sigma, templates


def scramble_mu(encoder, episodes: list[dict], factored: bool) -> dict:
    tokens = np.stack([ep["tokens"] for ep in episodes]).reshape(-1, episodes[0]["tokens"].shape[-1])
    nouns = np.repeat([ep["noun"] for ep in episodes], N_CLAUSES)
    if factored:
        mu, _ = embed_factored(encoder, tokens)
    else:
        latent = embed_unfactored(encoder, tokens)
        mu = latent[:, :D_MU]
    return mention_geometry(mu, nouns)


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


def _spike_rate(encoder, factored: bool, mu_codes: np.ndarray, gates: dict) -> float:
    rows = spike_clauses()
    tokens = np.stack([row[1] for row in rows])
    labels = np.array([row[0] for row in rows])
    if factored:
        mu, _sigma = embed_factored(encoder, tokens)
    else:
        latent = embed_unfactored(encoder, tokens)
        mu = latent[:, :D_MU]
    report = birth_report(mu, labels, np.zeros_like(labels), mu_codes, gates)
    return float(report["rate"])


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
    base_tokens = episode["tokens"].copy()
    if name == "unfactored":
        base = rollout_unfactored(bundle["encoder"], bundle["delta"], [episode])["emission"][0]
        mutated = dict(episode)
        tokens = base_tokens.copy()
        tokens[1] = tokens[3]
        mutated["tokens"] = tokens
        alt = rollout_unfactored(bundle["encoder"], bundle["delta"], [mutated])["emission"][0]
        return bool(np.max(np.abs(base[0] - alt[0])) < 1e-6)
    thought = name != "no_thought"
    base = rollout_factored(bundle["encoder"], bundle["delta"], [episode], thought)["emission"][0]
    mutated = dict(episode)
    tokens = base_tokens.copy()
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


def run_seed(seed: int, gates: dict, scored: bool) -> dict:
    if scored:
        require_preregistered()
    mu_codes = cabinet_codes(seed)
    sigma_codes = role_codes()
    codes_plane = sigma_codes
    temp = float(gates["role_softmax_temp"])
    held = held_eval(seed)
    seen = seen_eval(seed)
    scrambled = scramble(held, seed)
    iid = iid_eval(seed)
    train_probe = train_epoch(seed, 0)
    if any(contains_held(ep["tokens"]) for ep in train_probe):
        raise RuntimeError("held noun leaked into a train clause")
    arms = {}
    for name in gates["arms"]:
        print(f"seed {seed} arm {name}", flush=True)
        bundle = fit_arm(name, seed, gates, mu_codes, sigma_codes)
        frozen = embedding_unchanged(bundle.get("encoder", bundle.get("peer")), bundle["snapshot"])
        roll_held = _roll(name, bundle, held)
        if name == "transformer":
            held_score = score_peer(held, roll_held)
            seen_score = score_peer(seen, _roll(name, bundle, seen))
            iid_score = score_peer(iid, _roll(name, bundle, iid))
            swap = None
            geometry = None
            birth = None
            train_birth = None
            scrambled_role = None
            scrambled_mu = None
            dot = None
            rail = None
        else:
            held_score = score_latent(held, roll_held, codes_plane, temp)
            seen_score = score_latent(seen, _roll(name, bundle, seen), codes_plane, temp)
            iid_score = score_latent(iid, _roll(name, bundle, iid), codes_plane, temp)
            factored = name != "unfactored"
            swap = noun_swap(bundle["encoder"], factored)
            rows = birth_grid()
            mu, plane, nouns, _sigma, templates = _encode_rows(bundle["encoder"], rows, factored)
            geometry = mention_geometry(mu, nouns)
            birth = birth_report(mu, nouns, templates, mu_codes, gates)
            birth["role_acc"] = _mean(
                [float(nearest_role(plane[i], codes_plane) == rows[i][2]) for i in range(len(rows))]
            )
            t_rows = train_birth_grid()
            t_mu, _, t_nouns, _, t_templates = _encode_rows(bundle["encoder"], t_rows, factored)
            train_birth = birth_report(t_mu, t_nouns, t_templates, mu_codes, gates)
            scr = _roll(name, bundle, scrambled)
            scrambled_role = score_latent(scrambled, scr, codes_plane, temp)["role_acc"]
            scrambled_mu = scramble_mu(bundle["encoder"], scrambled, factored)
            sample = held[0]["tokens"]
            dot = ambient_dot(bundle["encoder"], sample, factored)
            rail = hard_rail(held, roll_held, codes_plane) if name == "orthogonal" else None
        peek = future_ok(bundle, held[0], name)
        spike = None
        if name == "orthogonal":
            spike = _spike_rate(bundle["encoder"], True, mu_codes, gates)
        arms[name] = {
            "loss_last": bundle["loss"][-1],
            "loss_first": bundle["loss"][0],
            "held": held_score,
            "seen": seen_score,
            "iid": iid_score,
            "noun_swap": swap,
            "geometry": geometry,
            "birth": birth,
            "train_birth": train_birth,
            "scramble_role": scrambled_role,
            "scramble_mu": scrambled_mu,
            "ambient_dot": dot,
            "hard_rail": rail,
            "embedding_frozen": frozen,
            "future_stable": peek,
            "spike_rate": spike,
            "n_params": _count(name, bundle),
        }
        del bundle
    empty = thought_features(empty_map(), np.zeros(2))
    return {
        "seed": seed,
        "arms": arms,
        "empty_thought_absmax": float(np.max(np.abs(empty))),
        "train_clauses_checked": len(train_probe),
        "source_audit": audit_sources(),
    }


def _count(name: str, bundle: dict) -> int:
    if name == "transformer":
        return param_count(bundle["peer"])
    encoder_params = param_count(bundle["encoder"])
    if name == "static":
        encoder_params = int(sum(p.numel() for p in bundle["encoder"].parameters() if p.requires_grad))
    return encoder_params + param_count(bundle["delta"])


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
        }
        if name != "transformer":
            pooled[name]["role_acc"] = _mean([rec["arms"][name]["held"]["role_acc"] for rec in records])
            pooled[name]["intra"] = _mean([rec["arms"][name]["geometry"]["intra"] for rec in records])
            pooled[name]["inter"] = _mean([rec["arms"][name]["geometry"]["inter"] for rec in records])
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
            pooled[name]["birth"] = _mean([rec["arms"][name]["birth"]["rate"] for rec in records])
            pooled[name]["train_birth"] = _mean([rec["arms"][name]["train_birth"]["rate"] for rec in records])
            pooled[name]["birth_role"] = _mean([rec["arms"][name]["birth"]["role_acc"] for rec in records])
            pooled[name]["seen_primary"] = _mean([rec["arms"][name]["seen"]["primary"] for rec in records])
            pooled[name]["dot"] = max(rec["arms"][name]["ambient_dot"] for rec in records)
        else:
            pooled[name]["step0_law"] = _mean([rec["arms"][name]["held"]["step0_law"] for rec in records])
            pooled[name]["iid"] = _mean([rec["arms"][name]["iid"]["primary"] for rec in records])
            pooled[name]["seen_primary"] = _mean([rec["arms"][name]["seen"]["primary"] for rec in records])
            pooled[name]["seen_step2"] = _mean([rec["arms"][name]["seen"]["step"]["2"] for rec in records])
    if "orthogonal" in pooled:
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
    hard = []
    if any(rec["source_audit"] for rec in records):
        hard.append("test_time_rebuild")
    for rec in records:
        for name, arm in rec["arms"].items():
            if not arm["embedding_frozen"]:
                hard.append("held_embedding_moved")
            if not arm["future_stable"]:
                hard.append("future_peek")
            if name != "transformer" and arm["ambient_dot"] is not None and arm["ambient_dot"] > 1e-5:
                if name == "orthogonal":
                    hard.append("orthogonality")
    ortho = pooled["orthogonal"]
    step0_pool = max(ortho["step0_law"], ortho["step0_law_oracle"])
    if step0_pool > float(traps["step0_law_max"]):
        hard.append("step0_law_leak")
    if max(rec["arms"]["orthogonal"]["held"]["step0_law"] for rec in records) > float(traps["step0_law_seed_max"]):
        hard.append("step0_law_leak")
    if max(rec["arms"]["orthogonal"]["held"]["step0_law_oracle"] for rec in records) > float(traps["step0_law_seed_max"]):
        hard.append("step0_law_leak")
    if ortho["scramble_role"] > float(traps["scramble_role_max"]):
        hard.append("scramble_lexical_leak")
    if ortho["iid"] > float(traps["iid_max"]):
        hard.append("iid_not_collapsed")
    hard = sorted(set(hard))

    role_seeds = sum(gap >= float(rule["role_margin"]) for gap in pooled["gaps"]["unfactored_role"])
    gate_a_bars = (
        ortho["role_acc"] >= float(rule["role_acc_min"])
        and ortho["intra"] >= float(rule["intra_min"])
        and ortho["inter"] <= float(rule["inter_max"])
        and ortho["noun_swap"] >= float(rule["noun_swap_min"])
        and role_seeds >= int(rule["min_seeds"])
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
    if ortho["train_birth"] > float(birth_rule["train_birth_void"]):
        gate_c = "VOID"
    else:
        role_ok = ortho["birth_role"] >= ortho["role_acc"] - float(birth_rule["role_drop_max"])
        spike_values = [rec["arms"]["orthogonal"]["spike_rate"] for rec in records]
        if any(value is None for value in spike_values):
            raise RuntimeError("orthogonal spike_rate was not measured")
        spike = _mean(spike_values)
        gate_c_bars = ortho["birth"] >= float(birth_rule["far_min"]) and role_ok and spike <= float(birth_rule["spike_max"])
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
    elif gate_a == "SURVIVE" and gate_b == "SURVIVE" and gate_c == "SURVIVE" and trap_scramble == "PASS":
        overall = "SURVIVE"
    else:
        overall = "PARTIAL"
    return {
        "overall": overall,
        "gate_a": gate_a,
        "gate_b": gate_b,
        "gate_c": gate_c,
        "trap_scramble": trap_scramble,
        "trap_step0": trap_step0,
        "trap_iid": trap_iid,
        "hard_fails": hard,
        "role_seeds": role_seeds,
        "soft_seeds": soft_seeds,
        "spike": None if gate_c == "VOID" else _mean([rec["arms"]["orthogonal"]["spike_rate"] for rec in records]),
        "step0_pool": step0_pool,
        "public_beat_claim": False,
        "is_general_model": False,
    }
