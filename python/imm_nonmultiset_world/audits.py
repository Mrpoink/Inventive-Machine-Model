"""Failure-mode audits for the non-multiset world. No model training."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from imm_nonmultiset_world import probes
from imm_nonmultiset_world.lockfile import assert_lockfile_stable, gates_hash
from imm_nonmultiset_world.world import (
    DISTRACTOR_REGIMES,
    HELD_START,
    LEX0,
    MOD,
    N_LEX_MARKERS,
    N_SLOTS,
    N_SYNTAX,
    N_TRAIN_NOUNS,
    TRAIN_TEMPLATES,
    VOCAB,
    contains_held,
    cue_swap_pair,
    held_eval,
    held_token_ids,
    invert_syntax,
    lexical_cue_multiset,
    make_episode,
    oracle_role,
    role_parts,
    scramble,
    seen_eval,
    subject_position_histogram,
    train_epoch,
)

PACKAGE_DIR = Path(__file__).resolve().parent
PLUMBING_SEED = 209
BOW_MAX = 0.50
POSITION_MAX = 0.50
PURITY_MAX = 0.32


def load_gates() -> dict:
    return json.loads((PACKAGE_DIR / "gates.json").read_text(encoding="utf-8"))


def _bow_vector(tokens: np.ndarray) -> np.ndarray:
    vec = np.zeros(VOCAB, dtype=np.float64)
    for tok in np.asarray(tokens, dtype=np.int64).reshape(-1):
        t = int(tok)
        if 0 <= t < VOCAB:
            vec[t] += 1.0
    return vec


def _flatten_episodes(episodes: list[dict]) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    clauses: list[np.ndarray] = []
    roles: list[int] = []
    subjects: list[int] = []
    for episode in episodes:
        for step, tokens in enumerate(episode["tokens"]):
            clauses.append(np.asarray(tokens, dtype=np.int64))
            roles.append(int(episode["roles"][step]))
            subjects.append(int(episode["subject_indices"][step]))
    return clauses, np.asarray(roles, dtype=np.int64), np.asarray(subjects, dtype=np.int64)


def _fit_multinomial_ridge(
    features: np.ndarray,
    labels: np.ndarray,
    n_class: int,
    lam: float = 1e-2,
) -> np.ndarray:
    """Closed-form one-hot ridge regression as a fast multinomial stand-in."""
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    design = np.concatenate([x, np.ones((x.shape[0], 1), dtype=np.float64)], axis=1)
    targets = np.zeros((x.shape[0], n_class), dtype=np.float64)
    targets[np.arange(x.shape[0]), y] = 1.0
    gram = design.T @ design
    penalty = np.eye(gram.shape[0], dtype=np.float64)
    penalty[-1, -1] = 0.0
    beta = np.linalg.solve(gram + lam * penalty, design.T @ targets)
    return beta


def _predict_ridge(beta: np.ndarray, features: np.ndarray) -> np.ndarray:
    x = np.asarray(features, dtype=np.float64)
    design = np.concatenate([x, np.ones((x.shape[0], 1), dtype=np.float64)], axis=1)
    return np.argmax(design @ beta, axis=1).astype(np.int64)


def bow_ceiling_audit(seed: int = PLUMBING_SEED) -> dict[str, Any]:
    train = train_epoch(seed, epoch=0, regime="fixed_distractor")
    # Held templates, seen nouns: lexical cues present, syntax still required.
    held = held_eval(seed, regime="fixed_distractor")
    held_tpl = seen_eval(seed, regime="fixed_distractor")
    train_clauses, train_roles, _ = _flatten_episodes(train)
    eval_clauses, eval_roles, _ = _flatten_episodes(held_tpl)

    x_train = np.stack([_bow_vector(c) for c in train_clauses])
    x_eval = np.stack([_bow_vector(c) for c in eval_clauses])
    beta = _fit_multinomial_ridge(x_train, train_roles, N_SLOTS)
    pred = _predict_ridge(beta, x_eval)
    bow_acc = float(np.mean(pred == eval_roles))

    oracle_pred = np.asarray([oracle_role(c) for c in eval_clauses], dtype=np.int64)
    oracle_acc = float(np.mean(oracle_pred == eval_roles))

    return {
        "name": "bow_ceiling",
        "bow_accuracy": bow_acc,
        "oracle_accuracy": oracle_acc,
        "n_train": int(len(train_roles)),
        "n_eval": int(len(eval_roles)),
        "pass": bool(bow_acc < BOW_MAX and abs(oracle_acc - 1.0) < 1e-12),
        "held_full_episodes": len(held),
    }


def position_only_ceiling_audit(seed: int = PLUMBING_SEED) -> dict[str, Any]:
    train = train_epoch(seed, epoch=0, regime="fixed_distractor")
    held_tpl = seen_eval(seed, regime="fixed_distractor")
    train_clauses, train_roles, train_subj = _flatten_episodes(train)
    eval_clauses, eval_roles, eval_subj = _flatten_episodes(held_tpl)

    def marker_index_features(clauses: list[np.ndarray], subjects: np.ndarray) -> np.ndarray:
        feats = np.zeros((len(clauses), 3), dtype=np.float64)
        for i, tokens in enumerate(clauses):
            # Features: subject index, first lexical-marker index, second lexical-marker index.
            marks = [j for j, t in enumerate(tokens) if LEX0 <= int(t) < LEX0 + N_LEX_MARKERS]
            feats[i, 0] = float(subjects[i])
            feats[i, 1] = float(marks[0]) if marks else -1.0
            feats[i, 2] = float(marks[1]) if len(marks) > 1 else -1.0
        return feats

    x_train = marker_index_features(train_clauses, train_subj)
    x_eval = marker_index_features(eval_clauses, eval_subj)
    beta = _fit_multinomial_ridge(x_train, train_roles, N_SLOTS)
    pred = _predict_ridge(beta, x_eval)
    acc = float(np.mean(pred == eval_roles))
    return {
        "name": "position_only_ceiling",
        "accuracy": acc,
        "n_eval": int(len(eval_roles)),
        "pass": bool(acc < POSITION_MAX),
    }


def cue_swap_audit(seed: int = PLUMBING_SEED) -> dict[str, Any]:
    rng = np.random.default_rng([seed, 17])
    n = 256
    shifts = 0
    lexical_leaks = 0
    oracle_ok = 0
    for _ in range(n):
        noun = int(rng.integers(0, N_TRAIN_NOUNS))
        role = int(rng.integers(0, N_SLOTS))
        template = int(rng.choice(TRAIN_TEMPLATES))
        left, right = cue_swap_pair(noun, role, template)
        if int(left["role"]) == int(right["role"]):
            continue
        shifts += 1
        if lexical_cue_multiset(left["tokens"]) != lexical_cue_multiset(right["tokens"]):
            lexical_leaks += 1
        if oracle_role(left["tokens"]) == int(left["role"]) and oracle_role(right["tokens"]) == int(right["role"]):
            oracle_ok += 1
        # Also require invert_syntax pairing.
        fam, syn = role_parts(role)
        assert int(right["role"]) == fam * N_SYNTAX + invert_syntax(syn)
    label_shift_rate = shifts / float(n)
    leak_rate = lexical_leaks / float(n)
    return {
        "name": "cue_swap_role_conflict",
        "n": n,
        "label_shift_rate": label_shift_rate,
        "lexical_leak_rate": leak_rate,
        "oracle_pair_accuracy": oracle_ok / float(n),
        "pass": bool(label_shift_rate == 1.0 and leak_rate == 0.0 and oracle_ok == n),
    }


def moving_subject_scramble_audit(seed: int = PLUMBING_SEED) -> dict[str, Any]:
    rng = np.random.default_rng([seed, 19])
    episodes = []
    for _ in range(64):
        episodes.append(
            make_episode(
                rng,
                noun=int(rng.integers(0, N_TRAIN_NOUNS)),
                start=int(rng.integers(0, N_SLOTS)),
                law="plus1",
                template=int(rng.choice(TRAIN_TEMPLATES)),
                regime="random_distractor",
            )
        )
    scrambled = scramble(episodes, seed)
    preserved = 0
    total = 0
    indices = []
    for src, dst in zip(episodes, scrambled):
        for step, (a, b) in enumerate(zip(src["tokens"], dst["tokens"])):
            subject = int(src["subject_indices"][step])
            indices.append(subject)
            total += 1
            if int(a[subject]) == int(b[subject]):
                preserved += 1
    unique_positions = sorted(set(indices))
    return {
        "name": "moving_subject_scramble",
        "subject_positions": unique_positions,
        "n_distinct_subject_positions": len(unique_positions),
        "subject_token_preserved_rate": preserved / float(total),
        "not_pinned_to_fixed_index": len(unique_positions) >= 6,
        "pass": bool(preserved == total and len(unique_positions) >= 6),
    }


def leakage_and_determinism_audit(seed: int = PLUMBING_SEED) -> dict[str, Any]:
    train = train_epoch(seed, epoch=0, regime="fixed_distractor")
    banned = set(held_token_ids())
    leak_episodes = 0
    for episode in train:
        if contains_held(episode["tokens"]):
            leak_episodes += 1
        if int(episode["template"]) not in TRAIN_TEMPLATES:
            leak_episodes += 1
        if int(episode["noun"]) >= HELD_START:
            leak_episodes += 1

    a = train_epoch(seed, epoch=0, regime="fixed_distractor")
    b = train_epoch(seed, epoch=0, regime="fixed_distractor")
    deterministic = True
    for left, right in zip(a, b):
        if left["noun"] != right["noun"] or left["law"] != right["law"] or left["template"] != right["template"]:
            deterministic = False
            break
        if len(left["tokens"]) != len(right["tokens"]):
            deterministic = False
            break
        for t0, t1 in zip(left["tokens"], right["tokens"]):
            if not np.array_equal(t0, t1):
                deterministic = False
                break
        if not np.array_equal(left["roles"], right["roles"]):
            deterministic = False
            break

    gates = load_gates()
    lock = assert_lockfile_stable(gates, repeats=3)
    return {
        "name": "leakage_determinism",
        "held_token_leak_episodes": leak_episodes,
        "deterministic_replay": deterministic,
        "lockfile": lock,
        "gates_hash": gates_hash(gates),
        "pass": bool(leak_episodes == 0 and deterministic and lock["gates_json"] == gates_hash(gates)),
    }


def probes_audit(seed: int = PLUMBING_SEED) -> dict[str, Any]:
    oracle = probes.oracle_masses()
    mu_by_regime = {}
    for i, regime in enumerate(DISTRACTOR_REGIMES):
        mu_by_regime[regime] = probes.synthetic_mu_grid(64, 48, seed + 10 * i)
    cones = probes.regime_cone_report(mu_by_regime)

    # Bucket plumbing with structural subject indices from a small grid.
    episodes = held_eval(seed, regime="fixed_distractor")[:32]
    subjects = []
    values = []
    for episode in episodes:
        for step, subject in enumerate(episode["subject_indices"]):
            subjects.append(int(subject))
            values.append(1.0 if int(episode["roles"][step]) >= 0 else 0.0)
    buckets = probes.bucket_by_subject_index(subjects, values)
    autopsy = probes.birth_autopsy_counters(
        [
            {"span_collapse": False, "null_sink_capture": False, "coherence_scatter": True, "null_sink_escape": False, "birth": False},
            {"span_collapse": True, "null_sink_capture": False, "coherence_scatter": False, "null_sink_escape": False, "birth": False},
        ]
    )
    return {
        "name": "probes_module",
        "oracle": oracle,
        "cones": cones,
        "subject_index_buckets": buckets,
        "birth_autopsy_counters": autopsy,
        "pass": bool(oracle["pass"]),
    }


def subject_histograms(seed: int = PLUMBING_SEED) -> dict[str, Any]:
    train = train_epoch(seed, epoch=0, regime="fixed_distractor")
    held = held_eval(seed, regime="fixed_distractor")
    train_hist = subject_position_histogram(train)
    held_hist = subject_position_histogram(held)
    train_positions = sorted(int(k) for k in train_hist)
    return {
        "train": train_hist,
        "held": held_hist,
        "train_distinct_positions": train_positions,
        "train_n_distinct": len(train_positions),
        "pass": bool(len(train_positions) >= 6),
    }


def _majority_purity(keys: list[Any], labels: list[int]) -> float:
    groups: dict[Any, Counter] = defaultdict(Counter)
    for key, label in zip(keys, labels):
        groups[key][int(label)] += 1
    if not labels:
        return 0.0
    correct = sum(max(counter.values()) for counter in groups.values())
    return float(correct) / float(len(labels))


def _syntax_rows(episodes: list[dict]) -> tuple[list[int], list[int], list[int]]:
    subjects: list[int] = []
    lengths: list[int] = []
    syntaxes: list[int] = []
    for episode in episodes:
        for step, _tokens in enumerate(episode["tokens"]):
            _family, syntax = role_parts(int(episode["roles"][step]))
            subjects.append(int(episode["subject_indices"][step]))
            lengths.append(int(episode["lengths"][step]))
            syntaxes.append(int(syntax))
    return subjects, lengths, syntaxes


def position_syntax_purity_audit(seed: int = PLUMBING_SEED) -> dict[str, Any]:
    """Hard-fail Check 2: subject/length must not name syntax above chance+margin."""
    gates = load_gates()
    purity_max = float(gates.get("purity_max", PURITY_MAX))
    train = train_epoch(seed, epoch=0, regime="fixed_distractor")
    held = held_eval(seed, regime="fixed_distractor")
    splits = {"train": train, "held": held}
    report: dict[str, Any] = {"name": "position_syntax_purity", "purity_max": purity_max, "splits": {}}
    failed = []
    for split_name, episodes in splits.items():
        subjects, lengths, syntaxes = _syntax_rows(episodes)
        joint = list(zip(subjects, lengths))
        block = {
            "subject_idx_to_syntax": _majority_purity(subjects, syntaxes),
            "clause_len_to_syntax": _majority_purity(lengths, syntaxes),
            "subject_idx_clause_len_to_syntax": _majority_purity(joint, syntaxes),
            "n": len(syntaxes),
        }
        block["pass"] = all(block[k] <= purity_max for k in (
            "subject_idx_to_syntax",
            "clause_len_to_syntax",
            "subject_idx_clause_len_to_syntax",
        ))
        report["splits"][split_name] = block
        if not block["pass"]:
            failed.append(split_name)
    report["failed_splits"] = failed
    report["pass"] = len(failed) == 0
    return report


def _mod_clause_stats(episodes: list[dict]) -> dict[str, float | int]:
    n_mod = 0
    n_ok = 0
    n_total = 0
    mod_failures = 0
    for episode in episodes:
        for step, tokens in enumerate(episode["tokens"]):
            tokens = np.asarray(tokens, dtype=np.int64)
            n_total += 1
            gold = int(episode["roles"][step])
            pred = oracle_role(tokens)
            if pred == gold:
                n_ok += 1
            if MOD in set(int(t) for t in tokens):
                n_mod += 1
                if pred != gold:
                    mod_failures += 1
    return {
        "n_clauses": n_total,
        "n_with_mod": n_mod,
        "mod_rate": (n_mod / float(n_total)) if n_total else 0.0,
        "oracle_accuracy": (n_ok / float(n_total)) if n_total else 0.0,
        "mod_oracle_failures": mod_failures,
    }


def mod_train_exposure_audit(seed: int = PLUMBING_SEED) -> dict[str, Any]:
    """MOD+noun must appear in the default training stream, not only at eval."""
    gates = load_gates()
    min_rate = float(gates.get("mod_train_min_rate", 0.15))
    train = train_epoch(seed, epoch=0, regime="fixed_distractor")
    held = held_eval(seed, regime="fixed_distractor")
    adv = held_eval(seed, regime="adversarial_distractor")
    train_stats = _mod_clause_stats(train)
    held_stats = _mod_clause_stats(held)
    adv_stats = _mod_clause_stats(adv)
    return {
        "name": "mod_train_exposure",
        "min_train_rate": min_rate,
        "train_fixed": train_stats,
        "held_fixed": held_stats,
        "held_adversarial": adv_stats,
        "pass": bool(
            train_stats["mod_rate"] >= min_rate
            and train_stats["oracle_accuracy"] == 1.0
            and held_stats["oracle_accuracy"] == 1.0
            and adv_stats["oracle_accuracy"] == 1.0
            and train_stats["mod_oracle_failures"] == 0
            and held_stats["mod_oracle_failures"] == 0
            and adv_stats["mod_oracle_failures"] == 0
        ),
    }


def adversarial_presubject_oracle_audit(seed: int = PLUMBING_SEED) -> dict[str, Any]:
    """MOD-marked pre-subject distractor; oracle still perfect on adversarial held."""
    stats = _mod_clause_stats(held_eval(seed, regime="adversarial_distractor"))
    return {
        "name": "adversarial_presubject_oracle",
        **stats,
        "pass": bool(stats["n_with_mod"] > 0 and stats["oracle_accuracy"] == 1.0 and stats["mod_oracle_failures"] == 0),
    }


def run_all_audits(seed: int = PLUMBING_SEED) -> dict[str, Any]:
    gates = load_gates()
    results = {
        "seed": seed,
        "public_beat_claim": bool(gates.get("public_beat_claim", False)),
        "is_general_model": bool(gates.get("is_general_model", False)),
        "bow_ceiling": bow_ceiling_audit(seed),
        "position_only_ceiling": position_only_ceiling_audit(seed),
        "position_syntax_purity": position_syntax_purity_audit(seed),
        "cue_swap": cue_swap_audit(seed),
        "moving_subject_scramble": moving_subject_scramble_audit(seed),
        "leakage_determinism": leakage_and_determinism_audit(seed),
        "probes": probes_audit(seed),
        "subject_histograms": subject_histograms(seed),
        "mod_train_exposure": mod_train_exposure_audit(seed),
        "adversarial_presubject_oracle": adversarial_presubject_oracle_audit(seed),
    }
    flags = []
    for key in (
        "bow_ceiling",
        "position_only_ceiling",
        "position_syntax_purity",
        "cue_swap",
        "moving_subject_scramble",
        "leakage_determinism",
        "probes",
        "subject_histograms",
        "mod_train_exposure",
        "adversarial_presubject_oracle",
    ):
        if not results[key]["pass"]:
            flags.append(key)
    if results["public_beat_claim"] or results["is_general_model"]:
        flags.append("claim_bits")
    results["all_pass"] = len(flags) == 0
    results["failed"] = flags
    return results
