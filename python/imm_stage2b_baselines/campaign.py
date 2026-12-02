"""Score capacity-matched Unfactored and Causal TF on random_distractor train."""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from imm_nonmultiset_world.probes import law_softmax, oracle_masses, singular_energy_ratios
from imm_nonmultiset_world.world import (
    DISTRACTOR_REGIMES,
    HELD_TEMPLATES,
    LAWS,
    MOD,
    N_CLAUSES,
    N_SLOTS,
    PAD,
    contains_held,
    cue_swap_pair,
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
from imm_stage2b_baselines.model import (
    BASIN_TAU,
    CAUSAL_FF,
    CAUSAL_LAYERS,
    D_MU,
    MAX_POS,
    PARAM_HI,
    PARAM_LO,
    UNF_FF,
    CausalTransformer,
    SlotDelta,
    UnfactoredEncoder,
    assert_param_band,
    cabinets,
    configure_cuda_determinism,
    embed_unfactored,
    embedding_unchanged,
    future_stable_unfactored,
    module_device,
    param_count,
    resolve_device,
    rollout_causal,
    rollout_unfactored,
    runtime_gpu_meta,
    seed_torch,
    train_causal,
    train_unfactored,
)
from imm_stage2b_baselines.score import mention_geometry, noun_labels_held, ridge_accuracy

ROOT = Path(__file__).resolve().parents[2]
GATES_PATH = Path(__file__).resolve().parent / "gates.json"
WORLD_PATH = Path(__file__).resolve().parents[1] / "imm_nonmultiset_world" / "world.py"
_PREREG_CANDIDATES = (
    Path(
        "/cursor/stores/bc-2f2b707f-b5e4-489f-9f8c-a4db0006b184/docs/stage2b-baselines-preregister.md"
    ),
    Path(
        "/home/mrpoink/.local/state/cursor/agent-stores/cursor_agent_stores/"
        "bc-2f2b707f-b5e4-489f-9f8c-a4db0006b184/files/docs/stage2b-baselines-preregister.md"
    ),
)
PREREG_PATH = next((path for path in _PREREG_CANDIDATES if path.exists()), _PREREG_CANDIDATES[0])
PUBLIC_PATH = ROOT / "public" / "data" / "experiment_stage2b_baselines.json"
SEED_DIR = ROOT / "public" / "data" / "stage2b_baselines"

PRIMARY = (1, 2, 3)
TRAIN_REGIME = "random_distractor"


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
    seed_torch(10_000 * int(seed) + int(arm))


def _clause_has_mod(episode: dict, step: int) -> bool:
    tokens = np.asarray(episode["tokens"][step], dtype=np.int64)
    return bool(MOD in set(int(t) for t in tokens))


def score_unfactored(episodes: list[dict], roll: dict, codes: np.ndarray, coef: float, legacy_temp: float) -> dict:
    per_step_mass = {step: [] for step in range(N_CLAUSES)}
    per_step_hard = {step: [] for step in range(N_CLAUSES)}
    per_step_nll = {step: [] for step in range(N_CLAUSES)}
    per_step_role = {step: [] for step in range(N_CLAUSES)}
    role_mod: list[float] = []
    role_no_mod: list[float] = []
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
            _legacy, pred = soft_mass(emission, nxt, plane_codes, legacy_temp)
            diffs = plane_codes - emission.reshape(1, -1)
            scores = -(diffs * diffs).sum(axis=1) / float(legacy_temp)
            scores = scores - scores.max()
            probs = np.exp(scores)
            probs = probs / probs.sum()
            role_hit = float(decoded == now)
            per_step_mass[step].append(mass)
            per_step_hard[step].append(float(pred == nxt))
            per_step_nll[step].append(float(-np.log(max(probs[nxt], 1e-12))))
            per_step_role[step].append(role_hit)
            # Role|MOD splits match the primary surface (steps 1–3), not step 0.
            if step in PRIMARY:
                if _clause_has_mod(episode, step):
                    role_mod.append(role_hit)
                else:
                    role_no_mod.append(role_hit)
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
        "hard_next_step2": _mean(per_step_hard[2]),
        "nll": _mean(nll_primary),
        "nll_step": {str(step): _mean(per_step_nll[step]) for step in range(N_CLAUSES)},
        "nll_step2": _mean(per_step_nll[2]),
        "role_acc": _mean([value for step in range(N_CLAUSES) for value in per_step_role[step]]),
        "role_acc_mod": _mean(role_mod),
        "role_acc_no_mod": _mean(role_no_mod),
        "mod_clause_rate": float(len(role_mod) / max(len(role_mod) + len(role_no_mod), 1)),
        "step0_law": _mean(step0),
        "step0_law_oracle": _mean(step0_oracle),
        "n_primary": len(primary),
        "instrument": "imm_law_softmax_plus_distance16",
    }


def score_causal(episodes: list[dict], roll: dict) -> dict:
    per_step_mass = {step: [] for step in range(N_CLAUSES)}
    per_step_hard = {step: [] for step in range(N_CLAUSES)}
    per_step_nll = {step: [] for step in range(N_CLAUSES)}
    hard_mod: list[float] = []
    hard_no_mod: list[float] = []
    step0 = []
    for index, episode in enumerate(episodes):
        law = episode["law"]
        for step in range(N_CLAUSES):
            nxt = int(episode["roles"][step + 1])
            probs = roll["prob"][index, step]
            pred = int(roll["pred"][index, step])
            mass = float(probs[nxt])
            hard = float(pred == nxt)
            per_step_mass[step].append(mass)
            per_step_hard[step].append(hard)
            per_step_nll[step].append(float(-np.log(max(mass, 1e-12))))
            # hard-next|MOD splits match the primary surface (steps 1–3), not step 0.
            if step in PRIMARY:
                if _clause_has_mod(episode, step):
                    hard_mod.append(hard)
                else:
                    hard_no_mod.append(hard)
            if step == 0 and law in LAWS:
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
        "hard_next_step2": _mean(per_step_hard[2]),
        "hard_next_mod": _mean(hard_mod),
        "hard_next_no_mod": _mean(hard_no_mod),
        "mod_clause_rate": float(len(hard_mod) / max(len(hard_mod) + len(hard_no_mod), 1)),
        "nll": _mean(nll_primary),
        "nll_step": {str(step): _mean(per_step_nll[step]) for step in range(N_CLAUSES)},
        "nll_step2": _mean(per_step_nll[2]),
        "role_acc": _mean(hard_primary),
        "step0_law": _mean(step0),
        "step0_law_oracle": _mean(step0),
        "n_primary": len(primary),
        "instrument": "causal_16way_softmax",
        "note": "primary/step are 16-way softmax P(true next), not IMM 4-law softmax",
    }


def unfactored_probes(encoder: UnfactoredEncoder, episodes: list[dict], gates: dict) -> dict:
    """role-from-μ, noun-from-σ, inter-noun cosine, μ top1/top3 on held clauses."""
    mus = []
    sigmas = []
    roles = []
    nouns = []
    templates = []
    for episode in episodes:
        latent = embed_unfactored(encoder, episode["tokens"])
        for step in range(N_CLAUSES):
            mu_raw = latent[step, :D_MU]
            mu = mu_raw / max(float(np.linalg.norm(mu_raw)), 1e-8)
            sigma = latent[step, D_MU:]
            mus.append(mu)
            sigmas.append(sigma)
            roles.append(int(episode["roles"][step]))
            nouns.append(int(episode["noun"]))
            templates.append(int(episode["template"]))
    mu = np.stack(mus)
    sigma = np.stack(sigmas)
    roles_a = np.asarray(roles, dtype=np.int64)
    nouns_a = np.asarray(nouns, dtype=np.int64)
    templates_a = np.asarray(templates, dtype=np.int64)
    rule = gates["probes"]
    fit = templates_a == int(rule["fit_template"])
    evl = templates_a == int(rule["eval_template"])
    lam = float(rule["lam"])
    geo = mention_geometry(mu, nouns_a)
    cone = singular_energy_ratios(mu)
    return {
        "role_from_mu": ridge_accuracy(mu, roles_a, fit, evl, N_SLOTS, lam),
        "noun_from_sigma": ridge_accuracy(sigma, noun_labels_held(nouns_a), fit, evl, 8, lam),
        "inter": geo["inter"],
        "intra": geo["intra"],
        "mu_top1": cone["top1"],
        "mu_top3": cone["top3"],
    }


def cue_swap_unfactored(encoder: UnfactoredEncoder, codes: np.ndarray, seed: int) -> dict:
    """Cue-Swap accuracy: current-role decode on held cue-swap pairs."""
    rng = np.random.default_rng([int(seed), 91])
    hits = []
    for noun in range(24, 32):
        for template in HELD_TEMPLATES:
            for role in range(N_SLOTS):
                left, right = cue_swap_pair(noun, role, template, rng=rng)
                for clause in (left, right):
                    latent = embed_unfactored(encoder, [np.asarray(clause["tokens"], dtype=np.int64)])[0]
                    plane = latent[D_MU : D_MU + 2]
                    decoded = nearest_role(plane, codes)
                    hits.append(float(decoded == int(clause["role"])))
    return {"accuracy": _mean(hits), "n": len(hits), "instrument": "current_role_decode"}


@torch.no_grad()
def cue_swap_causal(peer: CausalTransformer, seed: int) -> dict:
    """Cue-Swap sensitivity: fraction of pairs with different argmax at clause 0."""
    peer.eval()
    device = module_device(peer)
    rng = np.random.default_rng([int(seed), 93])
    flips = []
    for noun in range(24, 32):
        for template in HELD_TEMPLATES:
            for role in range(0, N_SLOTS, 2):
                left, right = cue_swap_pair(noun, role, template, rng=rng)
                preds = []
                for clause in (left, right):
                    tokens = np.asarray(clause["tokens"], dtype=np.int64)
                    flat = np.full(MAX_POS, PAD, dtype=np.int64)
                    take = min(int(tokens.shape[0]), MAX_POS)
                    flat[:take] = tokens[:take]
                    end = take - 1
                    ends = np.array([end, end, end, end], dtype=np.int64)
                    logits = peer(
                        torch.tensor(flat[None, :], dtype=torch.long, device=device),
                        torch.tensor(ends[None, :], dtype=torch.long, device=device),
                    )[0, 0]
                    preds.append(int(torch.argmax(logits).item()))
                flips.append(float(preds[0] != preds[1]))
    return {
        "sensitivity": _mean(flips),
        "n": len(flips),
        "instrument": "argmax_diff_single_clause_head",
        "note": "not IMM law-softmax; not comparable to Unfactored cue-swap accuracy",
    }


def fit_unfactored(seed: int, gates: dict, mu_codes: np.ndarray, sigma_codes: np.ndarray) -> tuple:
    _arm_seed(seed, 3)
    device = resolve_device()
    encoder = UnfactoredEncoder(ff=int(gates["unfactored"]["ff"])).to(device)
    delta = SlotDelta(74, 64).to(device)
    n_params = param_count(encoder) + param_count(delta)
    assert_param_band(n_params, name="unfactored")
    opt = _optimizer(list(encoder.parameters()) + list(delta.parameters()), gates)
    snap = encoder.emb.weight.detach().clone()
    fit = gates["fit"]
    inv = gates["invariance"]
    regime = str(gates.get("train_regime", TRAIN_REGIME))
    for epoch in range(int(fit["epochs"])):
        episodes = train_epoch(seed, epoch, regime=regime)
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
    device = resolve_device()
    cfg = gates["causal_tf"]
    peer = CausalTransformer(
        d_model=int(cfg["d_model"]),
        ff=int(cfg["ff"]),
        n_layers=int(cfg["n_layers"]),
        n_heads=int(cfg["n_head"]),
    ).to(device)
    n_params = param_count(peer)
    assert_param_band(n_params, name="causal_tf")
    opt = _optimizer(list(peer.parameters()), gates)
    snap = peer.emb.weight.detach().clone()
    fit = gates["fit"]
    regime = str(gates.get("train_regime", TRAIN_REGIME))
    for epoch in range(int(fit["epochs"])):
        episodes = train_epoch(seed, epoch, regime=regime)
        if any(contains_held(ep["tokens"]) for ep in episodes):
            raise RuntimeError("held token in train")
        train_causal(peer, episodes, opt, int(fit["batch_episodes"]))
    if not embedding_unchanged(peer, snap):
        raise RuntimeError("held embedding moved")
    return peer, n_params


def _trap_block(held_s: dict, iid_s: dict, scr_s: dict, traps: dict, scramble_key: str) -> dict:
    scr_val = float(scr_s[scramble_key])
    return {
        "scramble": (
            "FAIL"
            if scr_val > float(traps["scramble_role_max"])
            else ("PASS" if scr_val <= float(traps["scramble_role_pass"]) else "PARTIAL")
        ),
        "scramble_role": scr_val,
        "step0": (
            "PASS"
            if held_s["step0_law"] <= float(traps["step0_law_max"])
            and held_s["step0_law"] <= float(traps["step0_law_seed_max"])
            else "FAIL"
        ),
        "iid": "PASS" if iid_s["primary"] <= float(traps["iid_max"]) else "FAIL",
    }


def _score_regime(
    name: str,
    episodes: list[dict],
    encoder: UnfactoredEncoder,
    delta: SlotDelta,
    peer: CausalTransformer,
    codes: np.ndarray,
    coef: float,
    legacy_temp: float,
    gates: dict,
) -> dict:
    unf_roll = rollout_unfactored(encoder, delta, episodes)
    causal_roll = rollout_causal(peer, episodes)
    unf = score_unfactored(episodes, unf_roll, codes, coef, legacy_temp)
    causal = score_causal(episodes, causal_roll)
    probes = unfactored_probes(encoder, episodes, gates)
    return {
        "unfactored": {**unf, "probes": probes},
        "causal_tf": causal,
    }


def run_seed(seed: int, gates: dict, scored: bool = True, repeat: bool = False) -> dict:
    if scored:
        gates = require_preregistered()
    t0 = time.time()
    hard_fails: list[str] = []
    mu_codes = cabinets(seed)
    sigma_codes = role_codes()
    coef = float(gates["score_coef"])
    legacy_temp = float(gates["legacy_softmax_temp"])
    train_regime = str(gates.get("train_regime", TRAIN_REGIME))
    eval_regimes = list(gates.get("eval_regimes", DISTRACTOR_REGIMES))

    encoder, delta, unf_params = fit_unfactored(seed, gates, mu_codes, sigma_codes)
    peer, causal_params = fit_causal(seed, gates)

    regimes: dict[str, dict] = {}
    for regime in eval_regimes:
        held = held_eval(seed, regime=regime)
        regimes[regime] = _score_regime(
            regime, held, encoder, delta, peer, sigma_codes, coef, legacy_temp, gates
        )

    # Traps on the training regime held + iid + scramble
    held = held_eval(seed, regime=train_regime)
    seen = seen_eval(seed, regime=train_regime)
    iid = iid_eval(seed, regime=train_regime)
    scrambled = scramble(held, seed)
    unf_held = score_unfactored(
        held, rollout_unfactored(encoder, delta, held), sigma_codes, coef, legacy_temp
    )
    unf_seen = score_unfactored(
        seen, rollout_unfactored(encoder, delta, seen), sigma_codes, coef, legacy_temp
    )
    unf_iid = score_unfactored(
        iid, rollout_unfactored(encoder, delta, iid), sigma_codes, coef, legacy_temp
    )
    unf_scr = score_unfactored(
        scrambled, rollout_unfactored(encoder, delta, scrambled), sigma_codes, coef, legacy_temp
    )
    causal_held = score_causal(held, rollout_causal(peer, held))
    causal_seen = score_causal(seen, rollout_causal(peer, seen))
    causal_iid = score_causal(iid, rollout_causal(peer, iid))
    causal_scr = score_causal(scrambled, rollout_causal(peer, scrambled))

    if not future_stable_unfactored(encoder, delta, held[0]):
        hard_fails.append("unfactored_future_leak")

    traps = gates["traps"]
    unf_trap = _trap_block(unf_held, unf_iid, unf_scr, traps, "role_acc")
    causal_trap = _trap_block(causal_held, causal_iid, causal_scr, traps, "hard_next")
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

    cue_unf = cue_swap_unfactored(encoder, sigma_codes, seed)
    cue_c = cue_swap_causal(peer, seed)
    probes_train = unfactored_probes(encoder, held, gates)

    def arm_block(held_s, seen_s, traps_s, params, name):
        escaped = bool(held_s["role_acc"] > float(gates["escape_above"])) if name == "unfactored" else bool(
            held_s["hard_next"] > float(gates["escape_above"])
        )
        block = {
            "held": held_s,
            "seen": seen_s,
            "traps": traps_s,
            "params": params,
            "escaped": escaped,
            "step2": held_s["step"]["2"],
            "hard_next": held_s["hard_next"],
            "hard_next_step2": held_s["hard_next_step2"],
            "nll": held_s["nll"],
            "nll_step2": held_s["nll_step2"],
            "primary": held_s["primary"],
            "role_acc": held_s["role_acc"],
        }
        if name == "unfactored":
            block["role_acc_mod"] = held_s["role_acc_mod"]
            block["role_acc_no_mod"] = held_s["role_acc_no_mod"]
            block["probes"] = probes_train
            block["cue_swap_accuracy"] = cue_unf["accuracy"]
        else:
            block["hard_next_mod"] = held_s["hard_next_mod"]
            block["hard_next_no_mod"] = held_s["hard_next_no_mod"]
            block["cue_swap_sensitivity"] = cue_c["sensitivity"]
        return block

    meta = runtime_gpu_meta()
    out = {
        "seed": int(seed),
        "repeat": bool(repeat),
        "seconds": float(time.time() - t0),
        "threads": int(gates["threads"]),
        "max_workers": int(gates.get("max_workers", 4)),
        "basin_tau": float(BASIN_TAU),
        "train_regime": train_regime,
        "runtime_device": meta["runtime_device"],
        "gpu_name": meta["gpu_name"],
        "cuda_version": meta["cuda_version"],
        "is_cuda": meta["is_cuda"],
        "torch": torch.__version__,
        "torch_wheel": gates.get("torch_wheel"),
        "public_beat_claim": False,
        "is_general_model": False,
        "hard_fails": hard_fails,
        "params": {"unfactored": unf_params, "causal_tf": causal_params},
        "arms": {
            "unfactored": arm_block(unf_held, unf_seen, unf_trap, unf_params, "unfactored"),
            "causal_tf": arm_block(causal_held, causal_seen, causal_trap, causal_params, "causal_tf"),
        },
        "regimes": regimes,
        "cue_swap": {"unfactored": cue_unf, "causal_tf": cue_c},
        "reference_outlier_repel": gates["stage2_birth_outlier_repel_ref"],
        "reference_pr74_fixed": gates["stage2_pr74_baselines_ref"],
    }
    return out


def pool_seeds(records: list[dict], gates: dict) -> dict:
    train_regime = str(gates.get("train_regime", TRAIN_REGIME))
    eval_regimes = list(gates.get("eval_regimes", DISTRACTOR_REGIMES))

    def pool_arm(name: str) -> dict:
        held_role = [rec["arms"][name]["role_acc"] for rec in records]
        held_primary = [rec["arms"][name]["primary"] for rec in records]
        held_step2 = [rec["arms"][name]["step2"] for rec in records]
        held_hard = [rec["arms"][name]["hard_next"] for rec in records]
        held_hard2 = [rec["arms"][name]["hard_next_step2"] for rec in records]
        held_nll = [rec["arms"][name]["nll"] for rec in records]
        held_nll2 = [rec["arms"][name]["nll_step2"] for rec in records]
        escape = [rec["arms"][name]["escaped"] for rec in records]
        out = {
            "n_seeds": len(records),
            "role_acc": _mean(held_role),
            "primary": _mean(held_primary),
            "step2": _mean(held_step2),
            "hard_next": _mean(held_hard),
            "hard_next_step2": _mean(held_hard2),
            "nll": _mean(held_nll),
            "nll_step2": _mean(held_nll2),
            "escape_rate": _mean([float(x) for x in escape]),
            "escape_count": int(sum(escape)),
            "per_seed_role": held_role,
            "per_seed_primary": held_primary,
            "per_seed_step2": held_step2,
            "per_seed_hard_next": held_hard,
            "per_seed_hard_next_step2": held_hard2,
            "per_seed_nll": held_nll,
            "per_seed_nll_step2": held_nll2,
            "params": records[0]["arms"][name]["params"] if records else None,
            "train_regime": train_regime,
        }
        if name == "unfactored":
            out["role_acc_mod"] = _mean([rec["arms"][name]["role_acc_mod"] for rec in records])
            out["role_acc_no_mod"] = _mean([rec["arms"][name]["role_acc_no_mod"] for rec in records])
            out["per_seed_role_mod"] = [rec["arms"][name]["role_acc_mod"] for rec in records]
            out["per_seed_role_no_mod"] = [rec["arms"][name]["role_acc_no_mod"] for rec in records]
            out["role_from_mu"] = _mean([rec["arms"][name]["probes"]["role_from_mu"] for rec in records])
            out["noun_from_sigma"] = _mean(
                [rec["arms"][name]["probes"]["noun_from_sigma"] for rec in records]
            )
            out["inter"] = _mean([rec["arms"][name]["probes"]["inter"] for rec in records])
            out["mu_top1"] = _mean([rec["arms"][name]["probes"]["mu_top1"] for rec in records])
            out["mu_top3"] = _mean([rec["arms"][name]["probes"]["mu_top3"] for rec in records])
            out["per_seed_role_from_mu"] = [rec["arms"][name]["probes"]["role_from_mu"] for rec in records]
            out["per_seed_noun_from_sigma"] = [
                rec["arms"][name]["probes"]["noun_from_sigma"] for rec in records
            ]
            out["per_seed_inter"] = [rec["arms"][name]["probes"]["inter"] for rec in records]
            out["per_seed_mu_top1"] = [rec["arms"][name]["probes"]["mu_top1"] for rec in records]
            out["per_seed_mu_top3"] = [rec["arms"][name]["probes"]["mu_top3"] for rec in records]
            out["cue_swap_accuracy"] = _mean(
                [rec["arms"][name]["cue_swap_accuracy"] for rec in records]
            )
            out["per_seed_cue_swap_accuracy"] = [
                rec["arms"][name]["cue_swap_accuracy"] for rec in records
            ]
        else:
            out["hard_next_mod"] = _mean([rec["arms"][name]["hard_next_mod"] for rec in records])
            out["hard_next_no_mod"] = _mean([rec["arms"][name]["hard_next_no_mod"] for rec in records])
            out["per_seed_hard_next_mod"] = [rec["arms"][name]["hard_next_mod"] for rec in records]
            out["per_seed_hard_next_no_mod"] = [
                rec["arms"][name]["hard_next_no_mod"] for rec in records
            ]
            out["cue_swap_sensitivity"] = _mean(
                [rec["arms"][name]["cue_swap_sensitivity"] for rec in records]
            )
            out["per_seed_cue_swap_sensitivity"] = [
                rec["arms"][name]["cue_swap_sensitivity"] for rec in records
            ]
        return out

    regime_pool: dict[str, dict] = {}
    for regime in eval_regimes:
        regime_pool[regime] = {
            "unfactored": {
                "role_acc": _mean(
                    [rec["regimes"][regime]["unfactored"]["role_acc"] for rec in records]
                ),
                "hard_next": _mean(
                    [rec["regimes"][regime]["unfactored"]["hard_next"] for rec in records]
                ),
                "hard_next_step2": _mean(
                    [rec["regimes"][regime]["unfactored"]["hard_next_step2"] for rec in records]
                ),
                "nll": _mean([rec["regimes"][regime]["unfactored"]["nll"] for rec in records]),
                "nll_step2": _mean(
                    [rec["regimes"][regime]["unfactored"]["nll_step2"] for rec in records]
                ),
                "primary": _mean(
                    [rec["regimes"][regime]["unfactored"]["primary"] for rec in records]
                ),
                "step2": _mean(
                    [rec["regimes"][regime]["unfactored"]["step"]["2"] for rec in records]
                ),
                "role_acc_mod": _mean(
                    [rec["regimes"][regime]["unfactored"]["role_acc_mod"] for rec in records]
                ),
                "role_acc_no_mod": _mean(
                    [rec["regimes"][regime]["unfactored"]["role_acc_no_mod"] for rec in records]
                ),
                "per_seed_role": [
                    rec["regimes"][regime]["unfactored"]["role_acc"] for rec in records
                ],
                "per_seed_hard_next": [
                    rec["regimes"][regime]["unfactored"]["hard_next"] for rec in records
                ],
                "per_seed_hard_next_step2": [
                    rec["regimes"][regime]["unfactored"]["hard_next_step2"] for rec in records
                ],
                "per_seed_nll": [rec["regimes"][regime]["unfactored"]["nll"] for rec in records],
                "per_seed_primary": [
                    rec["regimes"][regime]["unfactored"]["primary"] for rec in records
                ],
                "per_seed_step2": [
                    rec["regimes"][regime]["unfactored"]["step"]["2"] for rec in records
                ],
                "per_seed_role_mod": [
                    rec["regimes"][regime]["unfactored"]["role_acc_mod"] for rec in records
                ],
                "per_seed_role_no_mod": [
                    rec["regimes"][regime]["unfactored"]["role_acc_no_mod"] for rec in records
                ],
            },
            "causal_tf": {
                "hard_next": _mean(
                    [rec["regimes"][regime]["causal_tf"]["hard_next"] for rec in records]
                ),
                "hard_next_step2": _mean(
                    [rec["regimes"][regime]["causal_tf"]["hard_next_step2"] for rec in records]
                ),
                "nll": _mean([rec["regimes"][regime]["causal_tf"]["nll"] for rec in records]),
                "nll_step2": _mean(
                    [rec["regimes"][regime]["causal_tf"]["nll_step2"] for rec in records]
                ),
                "primary": _mean(
                    [rec["regimes"][regime]["causal_tf"]["primary"] for rec in records]
                ),
                "step2": _mean(
                    [rec["regimes"][regime]["causal_tf"]["step"]["2"] for rec in records]
                ),
                "hard_next_mod": _mean(
                    [rec["regimes"][regime]["causal_tf"]["hard_next_mod"] for rec in records]
                ),
                "hard_next_no_mod": _mean(
                    [rec["regimes"][regime]["causal_tf"]["hard_next_no_mod"] for rec in records]
                ),
                "per_seed_hard_next": [
                    rec["regimes"][regime]["causal_tf"]["hard_next"] for rec in records
                ],
                "per_seed_hard_next_step2": [
                    rec["regimes"][regime]["causal_tf"]["hard_next_step2"] for rec in records
                ],
                "per_seed_nll": [rec["regimes"][regime]["causal_tf"]["nll"] for rec in records],
                "per_seed_primary": [
                    rec["regimes"][regime]["causal_tf"]["primary"] for rec in records
                ],
                "per_seed_step2": [
                    rec["regimes"][regime]["causal_tf"]["step"]["2"] for rec in records
                ],
                "per_seed_hard_next_mod": [
                    rec["regimes"][regime]["causal_tf"]["hard_next_mod"] for rec in records
                ],
                "per_seed_hard_next_no_mod": [
                    rec["regimes"][regime]["causal_tf"]["hard_next_no_mod"] for rec in records
                ],
            },
        }

    return {
        "unfactored": pool_arm("unfactored"),
        "causal_tf": pool_arm("causal_tf"),
        "regimes": regime_pool,
        "reference_outlier_repel": gates["stage2_birth_outlier_repel_ref"],
        "reference_pr74_fixed": gates["stage2_pr74_baselines_ref"],
        "hard_fails": [fail for rec in records for fail in rec.get("hard_fails", [])],
        "train_regime": train_regime,
    }


def judge(pooled: dict, gates: dict) -> dict:
    """Descriptive baseline read. Not a Gate A/B/C survival campaign."""
    ref = gates["stage2_birth_outlier_repel_ref"]
    unf = pooled["unfactored"]
    tf = pooled["causal_tf"]
    hard_fails = list(pooled.get("hard_fails", []))
    overall = "FAIL" if hard_fails else "REPORT"
    return {
        "overall": overall,
        "hard_fails": hard_fails,
        "unfactored": unf,
        "causal_tf": tf,
        "regimes": pooled.get("regimes", {}),
        "train_regime": pooled.get("train_regime"),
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
            "note": "cross-architecture deltas use identical targets only; Causal hard-next is not subtracted from IMM role",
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
    """Shape-only pass on seed 209. No accuracy is a score. Single process on assigned GPU."""
    seed = int(gates["plumbing_seed"])
    regime = str(gates.get("train_regime", TRAIN_REGIME))
    meta = runtime_gpu_meta()
    if not meta["is_cuda"]:
        raise RuntimeError("plumbing refused: is_cuda must be True on assigned GPU")
    device = resolve_device()
    seed_torch(int(seed))
    encoder = UnfactoredEncoder(ff=int(gates["unfactored"]["ff"])).to(device)
    delta = SlotDelta(74, 64).to(device)
    peer = CausalTransformer(
        d_model=int(gates["causal_tf"]["d_model"]),
        ff=int(gates["causal_tf"]["ff"]),
        n_layers=int(gates["causal_tf"]["n_layers"]),
        n_heads=int(gates["causal_tf"]["n_head"]),
    ).to(device)
    unf_n = param_count(encoder) + param_count(delta)
    causal_n = param_count(peer)
    assert_param_band(unf_n, name="unfactored")
    assert_param_band(causal_n, name="causal_tf")
    param_lo, param_hi = int(gates["unfactored"]["param_band"][0]), int(gates["unfactored"]["param_band"][1])
    if not (param_lo <= unf_n <= param_hi and param_lo <= causal_n <= param_hi):
        raise RuntimeError(f"plumbing param band fail unf={unf_n} causal={causal_n}")
    episodes = train_epoch(seed, 0, regime=regime)
    if any(contains_held(ep["tokens"]) for ep in episodes):
        raise RuntimeError("held token in plumbing train")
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
    snap = encoder.emb.weight.detach().clone()
    held_ok = embedding_unchanged(encoder, snap)
    return {
        "seed": seed,
        "train_regime": regime,
        "unfactored_params": unf_n,
        "causal_tf_params": causal_n,
        "unfactored_ff": UNF_FF,
        "causal_ff": CAUSAL_FF,
        "causal_layers": CAUSAL_LAYERS,
        "batch_loss_unfactored": float(loss_u),
        "batch_loss_causal": float(loss_c),
        "held_emb_unchanged_after_init_snap": held_ok,
        "accuracy_computed": False,
        "basin_tau": float(BASIN_TAU),
        "gate_hash": gate_hash(gates),
        "torch": torch.__version__,
        "torch_wheel": gates.get("torch_wheel"),
        "max_workers": int(gates.get("max_workers", 4)),
        **meta,
    }


def configure_pool_worker() -> None:
    """Per-subprocess thread + CUDA pins for the spawn pool."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("IMM_DEVICE", "cuda:0")
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    configure_cuda_determinism()
    resolve_device("cuda:0")


def write_seed_record(record: dict, repeat: bool = False) -> Path:
    SEED_DIR.mkdir(parents=True, exist_ok=True)
    name = f"seed_{record['seed']}_repeat.json" if repeat else f"seed_{record['seed']}.json"
    path = SEED_DIR / name
    path.write_text(json.dumps(record, sort_keys=True, indent=2))
    return path


def pool_worker(job: dict) -> dict:
    """Picklable spawn entrypoint: one scored seed (or repeat) on the pinned GPU."""
    configure_pool_worker()
    seed = int(job["seed"])
    repeat = bool(job.get("repeat", False))
    gates = require_preregistered()
    record = run_seed(seed, gates, scored=True, repeat=repeat)
    path = write_seed_record(record, repeat=repeat)
    return {
        "wrote": str(path),
        "seed": seed,
        "repeat": repeat,
        "seconds": record["seconds"],
        "hard_fails": record["hard_fails"],
        "gpu_name": record.get("gpu_name"),
        "is_cuda": record.get("is_cuda"),
    }
