"""Score capacity-matched Unfactored and Causal TF baselines on PR #74."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from imm_nonmultiset_world.probes import SCORE_COEF, law_softmax, oracle_masses
from imm_nonmultiset_world.world import (
    LAWS,
    N_CLAUSES,
    contains_held,
    held_eval,
    iid_eval,
    implied_law,
    nearest_role,
    role_codes,
    scramble,
    seen_eval,
    soft_mass,
    train_epoch,
)
from imm_stage2_pr74_baselines.model import (
    BASIN_TAU,
    CAUSAL_FF,
    CAUSAL_LAYERS,
    PARAM_HI,
    PARAM_LO,
    UNF_FF,
    CausalTransformer,
    SlotDelta,
    UnfactoredEncoder,
    assert_param_band,
    cabinets,
    embedding_unchanged,
    future_stable_unfactored,
    param_count,
    rollout_causal,
    rollout_unfactored,
    train_causal,
    train_unfactored,
)

ROOT = Path(__file__).resolve().parents[2]
GATES_PATH = Path(__file__).resolve().parent / "gates.json"
WORLD_PATH = Path(__file__).resolve().parents[1] / "imm_nonmultiset_world" / "world.py"
_PREREG_CANDIDATES = (
    Path(
        "/cursor/stores/bc-2f2b707f-b5e4-489f-9f8c-a4db0006b184/docs/stage2-pr74-baselines-preregister.md"
    ),
    Path(
        "/home/mrpoink/.local/state/cursor/agent-stores/cursor_agent_stores/"
        "bc-2f2b707f-b5e4-489f-9f8c-a4db0006b184/files/docs/stage2-pr74-baselines-preregister.md"
    ),
)
PREREG_PATH = next((path for path in _PREREG_CANDIDATES if path.exists()), _PREREG_CANDIDATES[0])
PUBLIC_PATH = ROOT / "public" / "data" / "experiment_stage2_pr74_baselines.json"
SEED_DIR = ROOT / "public" / "data" / "stage2_pr74_baselines"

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


def _mean(values: list[float] | np.ndarray) -> float:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return float("nan")
    return float(arr.mean())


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


def nll_from_probs(probs: np.ndarray, true: np.ndarray) -> float:
    probs = np.asarray(probs, dtype=np.float64)
    true = np.asarray(true, dtype=np.int64)
    gathered = probs[np.arange(len(true)), true]
    gathered = np.clip(gathered, 1e-12, 1.0)
    return float(-np.log(gathered).mean())


def score_unfactored(episodes: list[dict], roll: dict, codes: np.ndarray, coef: float, legacy_temp: float) -> dict:
    per_step_mass = {step: [] for step in range(N_CLAUSES)}
    per_step_hard = {step: [] for step in range(N_CLAUSES)}
    per_step_nll = {step: [] for step in range(N_CLAUSES)}
    per_step_role = {step: [] for step in range(N_CLAUSES)}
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
            legacy, pred = soft_mass(emission, nxt, plane_codes, legacy_temp)
            # 16-way distance softmax probabilities for NLL
            diffs = plane_codes - emission.reshape(1, -1)
            scores = -(diffs * diffs).sum(axis=1) / float(legacy_temp)
            scores = scores - scores.max()
            probs = np.exp(scores)
            probs = probs / probs.sum()
            per_step_mass[step].append(mass)
            per_step_hard[step].append(float(pred == nxt))
            per_step_nll[step].append(float(-np.log(max(probs[nxt], 1e-12))))
            per_step_role[step].append(float(decoded == now))
            if step == 0 and law in LAWS:
                step0.append(float(implied_law(decoded, pred, law)))
                step0_oracle.append(float(implied_law(now, pred, law)))
    primary = [value for step in PRIMARY for value in per_step_mass[step]]
    hard_primary = [value for step in PRIMARY for value in per_step_hard[step]]
    nll_primary = [value for step in PRIMARY for value in per_step_nll[step]]
    return {
        "primary": _mean(primary),
        "step": {str(step): _mean(per_step_mass[step]) for step in range(N_CLAUSES)},
        "hard_next": _mean(hard_primary),
        "hard_step": {str(step): _mean(per_step_hard[step]) for step in range(N_CLAUSES)},
        "nll": _mean(nll_primary),
        "nll_step": {str(step): _mean(per_step_nll[step]) for step in range(N_CLAUSES)},
        "role_acc": _mean([value for step in range(N_CLAUSES) for value in per_step_role[step]]),
        "step0_law": _mean(step0),
        "step0_law_oracle": _mean(step0_oracle),
        "n_primary": len(primary),
        "instrument": "imm_law_softmax_plus_distance16",
    }


def score_causal(episodes: list[dict], roll: dict) -> dict:
    per_step_mass = {step: [] for step in range(N_CLAUSES)}
    per_step_hard = {step: [] for step in range(N_CLAUSES)}
    per_step_nll = {step: [] for step in range(N_CLAUSES)}
    step0 = []
    for index, episode in enumerate(episodes):
        law = episode["law"]
        for step in range(N_CLAUSES):
            nxt = int(episode["roles"][step + 1])
            probs = roll["prob"][index, step]
            pred = int(roll["pred"][index, step])
            mass = float(probs[nxt])
            per_step_mass[step].append(mass)
            per_step_hard[step].append(float(pred == nxt))
            per_step_nll[step].append(float(-np.log(max(mass, 1e-12))))
            if step == 0 and law in LAWS:
                # implied-law trap uses predicted next vs true law successor of true current
                now = int(episode["roles"][step])
                step0.append(float(implied_law(now, pred, law)))
    primary = [value for step in PRIMARY for value in per_step_mass[step]]
    hard_primary = [value for step in PRIMARY for value in per_step_hard[step]]
    nll_primary = [value for step in PRIMARY for value in per_step_nll[step]]
    return {
        "primary": _mean(primary),
        "step": {str(step): _mean(per_step_mass[step]) for step in range(N_CLAUSES)},
        "hard_next": _mean(hard_primary),
        "hard_step": {str(step): _mean(per_step_hard[step]) for step in range(N_CLAUSES)},
        "nll": _mean(nll_primary),
        "nll_step": {str(step): _mean(per_step_nll[step]) for step in range(N_CLAUSES)},
        "role_acc": _mean(hard_primary),  # causal has no bridge plane; hard next is the role read
        "step0_law": _mean(step0),
        "step0_law_oracle": _mean(step0),
        "n_primary": len(primary),
        "instrument": "causal_16way_softmax",
    }


def fit_unfactored(seed: int, gates: dict, mu_codes: np.ndarray, sigma_codes: np.ndarray) -> tuple:
    _arm_seed(seed, 3)
    encoder = UnfactoredEncoder(ff=int(gates["unfactored"]["ff"]))
    delta = SlotDelta(74, 64)
    n_params = param_count(encoder) + param_count(delta)
    assert_param_band(n_params, name="unfactored")
    opt = _optimizer(list(encoder.parameters()) + list(delta.parameters()), gates)
    snap = encoder.emb.weight.detach().clone()
    fit = gates["fit"]
    inv = gates["invariance"]
    for epoch in range(int(fit["epochs"])):
        episodes = train_epoch(seed, epoch)
        if any(contains_held(ep["tokens"]) for ep in episodes):
            raise RuntimeError("held token in train")
        train_unfactored(
            encoder,
            delta,
            episodes,
            mu_codes,
            sigma_codes,
            opt,
            int(fit["batch_episodes"]),
            float(inv["cross_weight"]),
            float(inv["uniformity_weight"]),
        )
    if not embedding_unchanged(encoder, snap):
        raise RuntimeError("held embedding moved")
    return encoder, delta, n_params


def fit_causal(seed: int, gates: dict) -> tuple:
    _arm_seed(seed, 5)
    cfg = gates["causal_tf"]
    peer = CausalTransformer(
        d_model=int(cfg["d_model"]),
        ff=int(cfg["ff"]),
        n_layers=int(cfg["n_layers"]),
        n_heads=int(cfg["n_head"]),
    )
    n_params = param_count(peer)
    assert_param_band(n_params, name="causal_tf")
    opt = _optimizer(list(peer.parameters()), gates)
    snap = peer.emb.weight.detach().clone()
    fit = gates["fit"]
    for epoch in range(int(fit["epochs"])):
        episodes = train_epoch(seed, epoch)
        if any(contains_held(ep["tokens"]) for ep in episodes):
            raise RuntimeError("held token in train")
        train_causal(peer, episodes, opt, int(fit["batch_episodes"]))
    if not embedding_unchanged(peer, snap):
        raise RuntimeError("held embedding moved")
    return peer, n_params


def run_seed(seed: int, gates: dict, scored: bool = True, repeat: bool = False) -> dict:
    if scored:
        gates = require_preregistered()
    import time

    t0 = time.time()
    hard_fails: list[str] = []
    mu_codes = cabinets(seed)
    sigma_codes = role_codes()
    coef = float(gates["score_coef"])
    legacy_temp = float(gates["legacy_softmax_temp"])

    encoder, delta, unf_params = fit_unfactored(seed, gates, mu_codes, sigma_codes)
    peer, causal_params = fit_causal(seed, gates)

    held = held_eval(seed)
    seen = seen_eval(seed)
    iid = iid_eval(seed)
    scrambled = scramble(held, seed)

    unf_held = rollout_unfactored(encoder, delta, held)
    unf_seen = rollout_unfactored(encoder, delta, seen)
    unf_iid = rollout_unfactored(encoder, delta, iid)
    unf_scr = rollout_unfactored(encoder, delta, scrambled)

    causal_held = rollout_causal(peer, held)
    causal_seen = rollout_causal(peer, seen)
    causal_iid = rollout_causal(peer, iid)
    causal_scr = rollout_causal(peer, scrambled)

    held_unf = score_unfactored(held, unf_held, sigma_codes, coef, legacy_temp)
    seen_unf = score_unfactored(seen, unf_seen, sigma_codes, coef, legacy_temp)
    iid_unf = score_unfactored(iid, unf_iid, sigma_codes, coef, legacy_temp)
    scr_unf = score_unfactored(scrambled, unf_scr, sigma_codes, coef, legacy_temp)

    held_c = score_causal(held, causal_held)
    seen_c = score_causal(seen, causal_seen)
    iid_c = score_causal(iid, causal_iid)
    scr_c = score_causal(scrambled, causal_scr)

    if not future_stable_unfactored(encoder, delta, held[0]):
        hard_fails.append("unfactored_future_leak")

    # traps
    traps = gates["traps"]
    unf_trap = {
        "scramble": (
            "FAIL"
            if scr_unf["role_acc"] > float(traps["scramble_role_max"])
            else ("PASS" if scr_unf["role_acc"] <= float(traps["scramble_role_pass"]) else "PARTIAL")
        ),
        "scramble_role": scr_unf["role_acc"],
        "step0": (
            "PASS"
            if held_unf["step0_law"] <= float(traps["step0_law_max"])
            and held_unf["step0_law"] <= float(traps["step0_law_seed_max"])
            else "FAIL"
        ),
        "iid": "PASS" if iid_unf["primary"] <= float(traps["iid_max"]) else "FAIL",
    }
    causal_trap = {
        "scramble": (
            "FAIL"
            if scr_c["hard_next"] > float(traps["scramble_role_max"])
            else ("PASS" if scr_c["hard_next"] <= float(traps["scramble_role_pass"]) else "PARTIAL")
        ),
        "scramble_role": scr_c["hard_next"],
        "step0": (
            "PASS"
            if held_c["step0_law"] <= float(traps["step0_law_max"])
            and held_c["step0_law"] <= float(traps["step0_law_seed_max"])
            else "FAIL"
        ),
        "iid": "PASS" if iid_c["primary"] <= float(traps["iid_max"]) else "FAIL",
    }
    if unf_trap["scramble"] == "FAIL":
        hard_fails.append("unfactored_scramble_leak")
    if causal_trap["scramble"] == "FAIL":
        hard_fails.append("causal_scramble_leak")
    if unf_trap["step0"] == "FAIL":
        hard_fails.append("unfactored_step0")
    if causal_trap["step0"] == "FAIL":
        hard_fails.append("causal_step0")
    if unf_trap["iid"] == "FAIL":
        hard_fails.append("unfactored_iid")
    # causal iid uses its own softmax mass; above mixture+0.1 is suspicious but not the IMM instrument

    def arm_block(held_s, seen_s, traps_s, params, name):
        escaped = bool(held_s["role_acc"] > float(gates["escape_above"])) if name == "unfactored" else bool(
            held_s["hard_next"] > float(gates["escape_above"])
        )
        return {
            "held": held_s,
            "seen": seen_s,
            "traps": traps_s,
            "params": params,
            "escaped": escaped,
            "step2": held_s["step"]["2"],
            "hard_next": held_s["hard_next"],
            "nll": held_s["nll"],
            "primary": held_s["primary"],
            "role_acc": held_s["role_acc"],
        }

    out = {
        "seed": int(seed),
        "repeat": bool(repeat),
        "seconds": float(time.time() - t0),
        "threads": int(gates["threads"]),
        "basin_tau": float(BASIN_TAU),
        "public_beat_claim": False,
        "is_general_model": False,
        "hard_fails": hard_fails,
        "params": {"unfactored": unf_params, "causal_tf": causal_params},
        "arms": {
            "unfactored": arm_block(held_unf, seen_unf, unf_trap, unf_params, "unfactored"),
            "causal_tf": arm_block(held_c, seen_c, causal_trap, causal_params, "causal_tf"),
        },
        "reference_outlier_repel": gates["stage2_birth_outlier_repel_ref"],
    }
    return out


def pool_seeds(records: list[dict], gates: dict) -> dict:
    def pool_arm(name: str) -> dict:
        held_role = [rec["arms"][name]["role_acc"] for rec in records]
        held_primary = [rec["arms"][name]["primary"] for rec in records]
        held_step2 = [rec["arms"][name]["step2"] for rec in records]
        held_hard = [rec["arms"][name]["hard_next"] for rec in records]
        held_nll = [rec["arms"][name]["nll"] for rec in records]
        escape = [rec["arms"][name]["escaped"] for rec in records]
        return {
            "n_seeds": len(records),
            "role_acc": _mean(held_role),
            "primary": _mean(held_primary),
            "step2": _mean(held_step2),
            "hard_next": _mean(held_hard),
            "nll": _mean(held_nll),
            "escape_rate": _mean([float(x) for x in escape]),
            "escape_count": int(sum(escape)),
            "per_seed_role": held_role,
            "per_seed_primary": held_primary,
            "per_seed_step2": held_step2,
            "per_seed_hard_next": held_hard,
            "per_seed_nll": held_nll,
            "params": records[0]["arms"][name]["params"] if records else None,
        }

    pooled = {
        "unfactored": pool_arm("unfactored"),
        "causal_tf": pool_arm("causal_tf"),
        "reference_outlier_repel": gates["stage2_birth_outlier_repel_ref"],
        "hard_fails": [fail for rec in records for fail in rec.get("hard_fails", [])],
    }
    return pooled


def judge(pooled: dict, gates: dict) -> dict:
    """Descriptive baseline read. Not a Gate A/B/C survival campaign."""
    ref = gates["stage2_birth_outlier_repel_ref"]
    unf = pooled["unfactored"]
    tf = pooled["causal_tf"]
    hard_fails = list(pooled.get("hard_fails", []))
    if hard_fails:
        overall = "FAIL"
    else:
        overall = "REPORT"
    return {
        "overall": overall,
        "hard_fails": hard_fails,
        "unfactored": unf,
        "causal_tf": tf,
        "reference_outlier_repel": {
            "role_acc": ref["role_acc"],
            "step2": ref["step2"],
            "primary": ref["primary"],
            "params": ref["params"],
            "retrained": False,
        },
        "deltas_vs_outlier_repel": {
            "unfactored_role_minus_ref": unf["role_acc"] - float(ref["role_acc"]),
            "unfactored_step2_minus_ref": unf["step2"] - float(ref["step2"]),
            "causal_hard_minus_ref_role": tf["hard_next"] - float(ref["role_acc"]),
            "causal_step2_mass_minus_ref": tf["step2"] - float(ref["step2"]),
        },
        "public_beat_claim": False,
        "is_general_model": False,
        "param_bands": {
            "unfactored_ok": PARAM_LO <= int(unf["params"] or 0) <= PARAM_HI,
            "causal_tf_ok": PARAM_LO <= int(tf["params"] or 0) <= PARAM_HI,
        },
    }


def oracle_ok(gates: dict) -> dict:
    report = oracle_masses(float(gates["score_coef"]))
    report["pass"] = bool(report["min"] >= float(gates["oracle_min"]))
    return report


def world_identity(gates: dict) -> dict:
    digest = file_sha256(WORLD_PATH)
    return {
        "world_sha256": digest,
        "gates_world_sha256": gates["world_sha256"],
        "world_matches_gates": digest == gates["world_sha256"],
    }


def plumbing(gates: dict) -> dict:
    """Shape-only pass on seed 209. No accuracy is a score."""
    seed = int(gates["plumbing_seed"])
    encoder = UnfactoredEncoder(ff=int(gates["unfactored"]["ff"]))
    delta = SlotDelta(74, 64)
    peer = CausalTransformer(
        d_model=int(gates["causal_tf"]["d_model"]),
        ff=int(gates["causal_tf"]["ff"]),
        n_layers=int(gates["causal_tf"]["n_layers"]),
        n_heads=int(gates["causal_tf"]["n_head"]),
    )
    unf_n = param_count(encoder) + param_count(delta)
    causal_n = param_count(peer)
    assert_param_band(unf_n, name="unfactored")
    assert_param_band(causal_n, name="causal_tf")
    episodes = train_epoch(seed, 0)
    mu_codes = cabinets(seed)
    sigma_codes = role_codes()
    opt_u = _optimizer(list(encoder.parameters()) + list(delta.parameters()), gates)
    opt_c = _optimizer(list(peer.parameters()), gates)
    loss_u = train_unfactored(
        encoder,
        delta,
        episodes[:32],
        mu_codes,
        sigma_codes,
        opt_u,
        16,
        float(gates["invariance"]["cross_weight"]),
        float(gates["invariance"]["uniformity_weight"]),
    )
    loss_c = train_causal(peer, episodes[:32], opt_c, 16)
    return {
        "seed": seed,
        "unfactored_params": unf_n,
        "causal_tf_params": causal_n,
        "unfactored_ff": UNF_FF,
        "causal_ff": CAUSAL_FF,
        "causal_layers": CAUSAL_LAYERS,
        "batch_loss_unfactored": float(loss_u),
        "batch_loss_causal": float(loss_c),
        "accuracy_computed": False,
        "basin_tau": float(BASIN_TAU),
        "gate_hash": gate_hash(gates),
    }
