"""Fit, score, and judge the learned query cue. No planted law direction."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from imm_learned_query_cue.model import (
    adam_fit,
    assert_eval_is_query_only,
    demo_head_accuracy,
    eval_marked_query,
    init_params,
    invariance_max_abs,
    mark_dropped_gap,
    params_bytes_hash,
    score_split,
    writer_mark,
)
from imm_learned_query_cue.world import (
    choose_demos,
    class_fraction,
    demo_inputs,
    make_bank,
    pair_rebuild_max_abs,
    sample_rows,
    stream,
)

PACKAGE_DIR = Path(__file__).resolve().parent
GATE_PATH = PACKAGE_DIR / "gate.json"


def load_gate() -> dict:
    return json.loads(GATE_PATH.read_text())


def gate_hash(gate: dict) -> str:
    blob = json.dumps(gate, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


def wilson_low(correct: int, n: int, z: float) -> float:
    if n <= 0:
        raise RuntimeError("wilson n must be positive")
    phat = correct / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (phat + z2 / (2.0 * n)) / denom
    half = z * np.sqrt(phat * (1.0 - phat) / n + z2 / (4.0 * n * n)) / denom
    return float(center - half)


def mutual_info_bits(labels: np.ndarray, address: np.ndarray, n_addr: int, n_laws: int) -> float:
    joint = np.zeros((n_laws, n_addr), dtype=np.float64)
    np.add.at(joint, (labels, address), 1.0)

    def entropy(counts: np.ndarray) -> float:
        total = float(counts.sum())
        kept = counts[counts > 0] / total
        return float(-np.sum(kept * np.log2(kept)))

    return entropy(joint.sum(1)) + entropy(joint.sum(0)) - entropy(joint.ravel())


def mi_gap(
    labels: np.ndarray,
    address: np.ndarray,
    n_addr: int,
    n_laws: int,
    rng: np.random.Generator,
    n_shuffles: int,
) -> float:
    observed = mutual_info_bits(labels, address, n_addr, n_laws)
    shuffled = []
    for _ in range(n_shuffles):
        shuffled.append(
            mutual_info_bits(rng.permutation(labels), address, n_addr, n_laws)
        )
    return observed - float(np.mean(shuffled))


def _confusion(labels: np.ndarray, pred: np.ndarray, n_laws: int) -> list[list[int]]:
    table = np.zeros((n_laws, n_laws), dtype=np.int64)
    np.add.at(table, (labels, pred), 1)
    return [[int(v) for v in row] for row in table]


def _pred_hash(pred: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(pred, dtype=np.int64).tobytes()).hexdigest()


def _between_class_l2(mark: np.ndarray, labels: np.ndarray, n_laws: int) -> float:
    means = []
    for cls in range(n_laws):
        rows = mark[labels == cls]
        if rows.shape[0] == 0:
            return float("nan")
        means.append(rows.mean(axis=0))
    total = 0.0
    pairs = 0
    for i in range(n_laws):
        for j in range(i + 1, n_laws):
            total += float(np.linalg.norm(means[i] - means[j]))
            pairs += 1
    return total / pairs


def _fit_once(
    seed: int,
    gate: dict,
    train: dict[str, np.ndarray],
    labels: np.ndarray,
    alpha: float,
    use_writer: bool,
) -> tuple[dict[str, np.ndarray], dict]:
    d = int(train["x"].shape[1])
    params = init_params(seed, gate, d)
    if use_writer:
        demos = choose_demos(
            labels, int(gate["n_demos"]), stream(seed, gate["rng_offset"]["demos"]), int(gate["n_laws"])
        )
        demo_in = demo_inputs(train, demos)
    else:
        demo_in = np.zeros(
            (train["x"].shape[0], int(gate["n_demos"]) * d), dtype=np.float64
        )
    last = adam_fit(params, train["x"], demo_in, labels, alpha, gate, use_writer)
    return params, {
        "demo_in": demo_in,
        "last": last,
        "train_labels": labels,
    }


def _score_arm(
    params: dict[str, np.ndarray],
    train: dict[str, np.ndarray],
    test: dict[str, np.ndarray],
    alpha: float,
    use_writer: bool,
    train_labels: np.ndarray,
    demo_in: np.ndarray,
    n_laws: int,
) -> dict:
    test_scored = score_split(params, test["x"], test["k"], alpha, use_writer)
    train_true = score_split(params, train["x"], train["k"], alpha, use_writer)
    train_target = score_split(params, train["x"], train_labels, alpha, use_writer)
    record = {
        "correct": int(test_scored["correct"]),
        "n": int(test_scored["n"]),
        "accuracy": float(test_scored["accuracy"]),
        "mean_margin": float(test_scored["mean_margin"]),
        "margin_sum": float(test_scored["mean_margin"]) * int(test_scored["n"]),
        "train_accuracy": float(train_true["accuracy"]),
        "train_target_accuracy": float(train_target["accuracy"]),
        "confusion": _confusion(test["k"], test_scored["pred"], n_laws),
        "pred_hash": _pred_hash(test_scored["pred"]),
        "demo_head_accuracy": None,
        "mark_mean_norm": None,
        "mark_between_l2": None,
    }
    if use_writer:
        record["demo_head_accuracy"] = demo_head_accuracy(params, demo_in, train_labels)
        mark = writer_mark(params, test["x"])
        record["mark_mean_norm"] = float(np.mean(np.linalg.norm(mark, axis=1)))
        record["mark_between_l2"] = _between_class_l2(mark, test["k"], n_laws)
    return record


def _constant_prior(train_k: np.ndarray, test_k: np.ndarray, n_laws: int) -> float:
    counts = np.bincount(train_k, minlength=n_laws)
    majority = int(np.argmax(counts))
    return float(np.mean(test_k == majority))


def run_world(seed: int, gate: dict, coupled: bool) -> dict:
    bank = make_bank(seed, gate)
    n_train = int(gate["n_train_cab"])
    n_held = int(gate["n_held_cab"])
    train_cabs = list(range(n_train))
    test_cabs = list(range(n_train, n_train + n_held))
    train = sample_rows(
        bank,
        train_cabs,
        int(gate["train_reps"]),
        stream(seed, gate["rng_offset"]["train_rows"]),
        coupled,
    )
    test = sample_rows(
        bank,
        test_cabs,
        int(gate["test_reps"]),
        stream(seed, gate["rng_offset"]["test_rows"]),
        coupled,
    )
    rebuild = max(
        pair_rebuild_max_abs(bank, train),
        pair_rebuild_max_abs(bank, test),
    )
    alpha = float(gate["alpha_eligible"])
    writer_params, writer_pack = _fit_once(seed, gate, train, train["k"], alpha, True)
    no_writer_params, no_writer_pack = _fit_once(seed, gate, train, train["k"], alpha, False)
    shuffled_labels = stream(seed, gate["rng_offset"]["shuffle"]).permutation(train["k"])
    shuffled_params, shuffled_pack = _fit_once(
        seed, gate, train, shuffled_labels, alpha, True
    )
    alpha0 = float(gate["alpha_null"])
    alpha0_params, alpha0_pack = _fit_once(seed, gate, train, train["k"], alpha0, True)
    n_laws = int(gate["n_laws"])
    learned = _score_arm(
        writer_params,
        train,
        test,
        alpha,
        True,
        train["k"],
        writer_pack["demo_in"],
        n_laws,
    )
    dropped = _score_arm(
        writer_params,
        train,
        test,
        alpha0,
        True,
        train["k"],
        writer_pack["demo_in"],
        n_laws,
    )
    no_writer = _score_arm(
        no_writer_params,
        train,
        test,
        alpha,
        False,
        train["k"],
        no_writer_pack["demo_in"],
        n_laws,
    )
    shuffled = _score_arm(
        shuffled_params,
        train,
        test,
        alpha,
        True,
        shuffled_labels,
        shuffled_pack["demo_in"],
        n_laws,
    )
    alpha0_arm = _score_arm(
        alpha0_params,
        train,
        test,
        alpha0,
        True,
        train["k"],
        alpha0_pack["demo_in"],
        n_laws,
    )
    gaps = {}
    if not coupled:
        n_shuf = int(gate["void_if"]["mi_shuffles"])
        gaps = {
            "cabinet_train": mi_gap(
                train["k"],
                train["c"],
                bank.n_cab,
                n_laws,
                stream(seed, gate["rng_offset"]["mi_train"]),
                n_shuf,
            ),
            "slot_train": mi_gap(
                train["k"],
                train["s"],
                bank.n_slots,
                n_laws,
                stream(seed, gate["rng_offset"]["mi_train_slot"]),
                n_shuf,
            ),
            "cabinet_test": mi_gap(
                test["k"],
                test["c"],
                bank.n_cab,
                n_laws,
                stream(seed, gate["rng_offset"]["mi_test"]),
                n_shuf,
            ),
            "slot_test": mi_gap(
                test["k"],
                test["s"],
                bank.n_slots,
                n_laws,
                stream(seed, gate["rng_offset"]["mi_test_slot"]),
                n_shuf,
            ),
        }
    _mark, _query, logits = eval_marked_query(writer_params, test["x"], alpha)
    direct_mark = writer_mark(writer_params, test["x"])
    mark_vs_eval = float(np.max(np.abs(_mark - direct_mark)))
    return {
        "learned_writer": learned,
        "mark_dropped": dropped,
        "no_writer": no_writer,
        "shuffled": shuffled,
        "alpha0": alpha0_arm,
        "final_loss": writer_pack["last"],
        "class_fraction_train": class_fraction(train["k"], n_laws),
        "class_fraction_test": class_fraction(test["k"], n_laws),
        "pair_rebuild_max_abs": rebuild,
        "mi_gap": gaps,
        "invariance_max_abs": invariance_max_abs(writer_params, test["x"], alpha),
        "mark_dropped_logit_gap": mark_dropped_gap(writer_params, test["x"]),
        "mark_vs_eval_max_abs": mark_vs_eval,
        "constant_prior_accuracy": _constant_prior(train["k"], test["k"], n_laws),
        "params_hash": params_bytes_hash(writer_params),
        "logit_abs_max": float(np.max(np.abs(logits))),
    }


def fit_writer_hash(seed: int, gate: dict, coupled: bool) -> str:
    """Second fit used only for the bitwise check. Canonical writer."""
    bank = make_bank(seed, gate)
    n_train = int(gate["n_train_cab"])
    train = sample_rows(
        bank,
        list(range(n_train)),
        int(gate["train_reps"]),
        stream(seed, gate["rng_offset"]["train_rows"]),
        coupled,
    )
    params, _pack = _fit_once(
        seed, gate, train, train["k"], float(gate["alpha_eligible"]), True
    )
    return params_bytes_hash(params)


def _pool(records: list[dict], arm: str) -> dict:
    correct = sum(int(rec[arm]["correct"]) for rec in records)
    n = sum(int(rec[arm]["n"]) for rec in records)
    margin_sum = sum(float(rec[arm]["margin_sum"]) for rec in records)
    return {
        "correct": correct,
        "n": n,
        "accuracy": correct / n,
        "mean_margin": margin_sum / n,
        "per_seed_accuracy": [float(rec[arm]["accuracy"]) for rec in records],
        "per_seed_correct": [int(rec[arm]["correct"]) for rec in records],
        "demo_head_per_seed": [rec[arm]["demo_head_accuracy"] for rec in records],
        "train_accuracy_per_seed": [float(rec[arm]["train_accuracy"]) for rec in records],
        "mark_between_l2_per_seed": [rec[arm]["mark_between_l2"] for rec in records],
        "mark_mean_norm_per_seed": [rec[arm]["mark_mean_norm"] for rec in records],
    }


def judge_campaign(canonical: list[dict], coupled: list[dict], gate: dict) -> dict:
    voids: list[str] = []
    limits = gate["void_if"]
    survive = gate["survive"]
    z = float(survive["wilson_z"])
    writer = _pool(canonical, "learned_writer")
    controls = {
        "no_writer": _pool(canonical, "no_writer"),
        "shuffled": _pool(canonical, "shuffled"),
        "alpha0": _pool(canonical, "alpha0"),
        "mark_dropped": _pool(canonical, "mark_dropped"),
    }
    coupled_writer = _pool(coupled, "learned_writer")
    fractions = []
    mi_values = []
    rebuilds = []
    invariances = []
    drop_gaps = []
    mark_gaps = []
    priors = []
    for rec in canonical:
        fractions.extend(rec["class_fraction_train"])
        fractions.extend(rec["class_fraction_test"])
        mi_values.extend(rec["mi_gap"].values())
        rebuilds.append(rec["pair_rebuild_max_abs"])
        invariances.append(rec["invariance_max_abs"])
        drop_gaps.append(rec["mark_dropped_logit_gap"])
        mark_gaps.append(rec["mark_vs_eval_max_abs"])
        priors.append(rec["constant_prior_accuracy"])
    for rec in coupled:
        fractions.extend(rec["class_fraction_train"])
        fractions.extend(rec["class_fraction_test"])
        rebuilds.append(rec["pair_rebuild_max_abs"])
    frac_min = float(min(fractions))
    frac_max = float(max(fractions))
    if frac_min < float(limits["class_fraction_min"]) or frac_max > float(limits["class_fraction_max"]):
        voids.append(f"class_fraction {frac_min:.4f}..{frac_max:.4f}")
    mi_max = float(max(mi_values))
    if mi_max > float(limits["mi_gap_max_bits"]):
        voids.append(f"mi_gap {mi_max:.4f}")
    rebuild_max = float(max(rebuilds))
    if rebuild_max > float(limits["pair_rebuild_max_abs"]):
        voids.append(f"pair_rebuild {rebuild_max:.3e}")
    invariance_max = float(max(invariances))
    if invariance_max > float(limits["invariance_max_abs"]):
        voids.append(f"invariance {invariance_max:.3e}")
    drop_gap_max = float(max(drop_gaps))
    if drop_gap_max > float(limits["mark_dropped_logit_gap_max"]):
        voids.append(f"mark_dropped_logits {drop_gap_max:.3e}")
    if float(max(mark_gaps)) > float(limits["invariance_max_abs"]):
        voids.append("mark_disagrees_with_eval")
    if max(priors) > float(limits["constant_prior_seed_max"]):
        voids.append(f"constant_prior {max(priors):.4f}")
    for name, pooled in controls.items():
        if pooled["accuracy"] > float(limits[f"{name}_pooled_max"]):
            voids.append(f"{name}_pooled {pooled['accuracy']:.4f}")
        if max(pooled["per_seed_accuracy"]) > float(limits[f"{name}_seed_max"]):
            voids.append(f"{name}_seed {max(pooled['per_seed_accuracy']):.4f}")
    demo_heads = [float(v) for v in writer["demo_head_per_seed"]]
    if min(demo_heads) < float(gate["demo_head_train_min"]):
        voids.append(f"demo_head {min(demo_heads):.4f}")
    if coupled_writer["accuracy"] < float(gate["coupled"]["writer_pooled_min"]):
        voids.append(f"coupled_pooled {coupled_writer['accuracy']:.4f}")
    if min(coupled_writer["per_seed_accuracy"]) < float(gate["coupled"]["writer_seed_min"]):
        voids.append(f"coupled_seed {min(coupled_writer['per_seed_accuracy']):.4f}")
    low = wilson_low(writer["correct"], writer["n"], z)
    checks = {
        "per_seed_accuracy_min": min(writer["per_seed_accuracy"])
        >= float(survive["per_seed_accuracy_min"]),
        "pooled_accuracy_min": writer["accuracy"] >= float(survive["pooled_accuracy_min"]),
        "pooled_wilson_low_min": low >= float(survive["pooled_wilson_low_min"]),
        "pooled_mean_margin_min": writer["mean_margin"]
        >= float(survive["pooled_mean_margin_min"]),
    }
    if voids:
        verdict = "VOID"
        winner = "NONE"
    elif all(checks.values()):
        verdict = "SURVIVE"
        winner = "learned_writer"
    else:
        verdict = "FAIL"
        winner = "NONE"
    return {
        "verdict": verdict,
        "winner": winner,
        "voids": voids,
        "survive_checks": checks,
        "wilson_low": low,
        "canonical": {"learned_writer": writer, "controls": controls},
        "coupled_learned_writer": coupled_writer,
        "class_fraction_min": frac_min,
        "class_fraction_max": frac_max,
        "mi_gap_max": mi_max,
        "is_general_model": False,
        "query_only_open_k": verdict == "SURVIVE",
        "true_k_written_into_query": False,
    }


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (np.floating, float)):
        return float(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if value is None:
        return None
    return value


def assert_registered(gate: dict, preregister_path: Path) -> str:
    digest = gate_hash(gate)
    text = preregister_path.read_text()
    if digest not in text:
        raise RuntimeError("preregister does not contain the gate hash; refusing to score")
    return digest


def run_campaign(gate: dict, seeds: list[int]) -> dict:
    assert_eval_is_query_only()
    canonical = []
    coupled = []
    for seed in seeds:
        canonical.append(run_world(seed, gate, coupled=False))
        coupled.append(run_world(seed, gate, coupled=True))
        canonical[-1]["seed"] = seed
        coupled[-1]["seed"] = seed
    repeat = fit_writer_hash(seeds[0], gate, coupled=False)
    bitwise_ok = repeat == canonical[0]["params_hash"]
    judged = judge_campaign(canonical, coupled, gate)
    if not bitwise_ok:
        judged = dict(judged)
        judged["verdict"] = "VOID"
        judged["winner"] = "NONE"
        judged["voids"] = list(judged["voids"]) + ["bitwise_refit_mismatch"]
        judged["query_only_open_k"] = False
    return _jsonable(
        {
            "seeds": seeds,
            "canonical": canonical,
            "coupled": coupled,
            "bitwise_ok": bitwise_ok,
            "bitwise_hash": canonical[0]["params_hash"],
            "judge": judged,
        }
    )
