"""Honest ProPara R2 next-state loader and 0-parameter baselines (zero is_seen leakage)."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from imm_stage10b_wall2_qwen_text.stats_utils import (
    PROPARA_RAW_DIR,
    fit_temperature_on_val,
    macro_f1,
    nll_acc_from_logits,
)

STATE_ABSENT = 0
STATE_UNKNOWN = 1
STATE_PRESENT = 2
N_STATE = 3
STATE_NAMES = ("ABSENT", "UNKNOWN", "PRESENT")

ACTION_NONE = 0
ACTION_CREATE = 1
ACTION_MOVE = 2
ACTION_DESTROY = 3
ACTION_TO_ID = {"NONE": 0, "CREATE": 1, "MOVE": 2, "DESTROY": 3}

EXPECTED_SHA = {
    "gold-full-grids.v3.tsv": "8eff6e8fb066869d9d0c0fe18e3d994eb3078caa0a3a1be98f716e8a79dbe0aa",
    "propara.run1.train.json": "ef6823f340ff4d88526bd778f61d7778585007453d09a14d1e8aea4daf937941",
    "propara.run1.dev.json": "2d2e5d67410ae1c3da5b88d53afe41ed61bf69a3552de3a6ea66a99f85e865b9",
    "propara.run1.test.json": "31c2ca2d00af357ab0328045af1d55851518b6220d05bf6df232379d4de7a6e4",
}


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_raw_shas(raw_dir: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for name, expected in EXPECTED_SHA.items():
        path = raw_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing ProPara raw file: {path}")
        digest = file_sha256(path)
        if digest != expected:
            raise RuntimeError(f"ProPara SHA mismatch {name}: got {digest}, want {expected}")
        out[name] = digest
    return out


def loc_to_state(loc: str) -> int:
    s = (loc or "").strip().lower()
    if s in ("", "-", "null", "dne", "none", "\u2212"):
        return STATE_ABSENT
    if s in ("unk", "?", "unknown"):
        return STATE_UNKNOWN
    return STATE_PRESENT


def parse_instance_line(line: str, split_name: str) -> dict[str, Any]:
    payload = json.loads(line)
    raw = payload["instance"] if isinstance(payload, dict) else str(payload)
    parts = raw.split("++++")
    if len(parts) < 12:
        raise ValueError(f"Bad ProPara row ({len(parts)} fields)")
    _, para_id, step, sentence, entity, _tok_joined, _before, _after, action, _tags, loc_from, loc_to = parts[:12]
    ent_clean = entity.strip().lower()
    sent_clean = sentence.strip()
    act_str = action.strip().upper()
    return {
        "split": split_name,
        "para_id": str(para_id),
        "step": int(step),
        "sentence": sent_clean,
        "entity": ent_clean,
        "text": f"Participant: {ent_clean} | Step: {sent_clean}",
        "action": act_str,
        "action_id": int(ACTION_TO_ID.get(act_str, ACTION_NONE)),
        "state": loc_to_state(loc_from),
        "next_state": loc_to_state(loc_to),
    }


def load_propara_splits(raw_dir: Path | None = None) -> dict[str, Any]:
    """Load official ProPara run1 splits cleanly (zero synthetic negatives, zero oracle flags)."""
    raw = raw_dir if raw_dir is not None else PROPARA_RAW_DIR
    shas = verify_raw_shas(raw)
    splits: dict[str, list[dict[str, Any]]] = {}
    for split_name in ("train", "dev", "test"):
        rows: list[dict[str, Any]] = []
        path = raw / f"propara.run1.{split_name}.json"
        with path.open() as handle:
            for line in handle:
                line = line.strip()
                if line:
                    rows.append(parse_instance_line(line, split_name))
        splits[split_name] = rows

    train_ents = {r["entity"] for r in splits["train"]}
    test_ents = {r["entity"] for r in splits["test"]}
    held_entities = sorted(e for e in test_ents if e not in train_ents)
    return {
        "train": splits["train"],
        "dev": splits["dev"],
        "test": splits["test"],
        "train_entities": sorted(train_ents),
        "held_entities": held_entities,
        "raw_shas": shas,
    }


def group_propara_trajectories(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group rows by (para_id, entity) sorted chronologically by (para_id, entity, step).

    Zero oracle fields (no is_seen, no labels inside inference descriptor).
    """
    buckets: dict[tuple[str, str], list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    for idx, row in enumerate(rows):
        buckets[(str(row["para_id"]), str(row["entity"]))].append((idx, row))

    trajs: list[dict[str, Any]] = []
    # Sort deterministically by (numeric/str para_id, entity) so persistent cross-para order is canonical
    def _para_key(k: tuple[str, str]) -> tuple[int, str, str]:
        pid, ent = k
        return (int(pid) if pid.isdigit() else 0, pid, ent)

    for key in sorted(buckets.keys(), key=_para_key):
        items = sorted(buckets[key], key=lambda x: int(x[1]["step"]))
        trajs.append(
            {
                "para_id": key[0],
                "participant": key[1],
                "orig_indices": [idx for idx, _ in items],
                "steps": [int(r["step"]) for _, r in items],
                "length": len(items),
            }
        )
    return trajs


def score_propara_logits(
    rows: list[dict[str, Any]],
    logits: np.ndarray,
    held_entities: set[str],
    temp: float = 1.0,
) -> dict[str, Any]:
    """External ground-truth ProPara R2 scorer (overall, seen, held, held_t_ge_1, held_para2_plus)."""
    scaled = np.asarray(logits, dtype=np.float64) / float(temp)
    targets = np.asarray([int(r["next_state"]) for r in rows], dtype=np.int64)
    trajs = group_propara_trajectories(rows)

    nll_all, acc_all = nll_acc_from_logits(scaled, targets)
    pred_all = np.argmax(scaled, axis=-1)
    f1_all = macro_f1(pred_all, targets, N_STATE)

    is_held_row = np.asarray([r["entity"] in held_entities for r in rows], dtype=bool)
    is_seen_row = ~is_held_row

    seen_para_counts: dict[str, int] = defaultdict(int)
    held_t_ge_1: list[int] = []
    held_para2_plus: list[int] = []
    for tr in trajs:
        ent = tr["participant"]
        if ent in held_entities:
            seen_para_counts[ent] += 1
            if seen_para_counts[ent] >= 2:
                held_para2_plus.extend(tr["orig_indices"])
            if tr["length"] >= 2:
                held_t_ge_1.extend(tr["orig_indices"][1:])

    def _sub(mask_or_idx: np.ndarray | list[int]) -> dict[str, float | int]:
        arr_l = scaled[mask_or_idx]
        arr_y = targets[mask_or_idx]
        if arr_y.size == 0:
            return {"acc": 0.0, "nll": 0.0, "macro_f1": 0.0, "n": 0}
        nll, acc = nll_acc_from_logits(arr_l, arr_y)
        return {
            "acc": float(acc),
            "nll": float(nll),
            "macro_f1": float(macro_f1(np.argmax(arr_l, axis=-1), arr_y, N_STATE)),
            "n": int(arr_y.size),
        }

    return {
        "overall": {"acc": float(acc_all), "nll": float(nll_all), "macro_f1": float(f1_all), "n": int(len(rows))},
        "seen": _sub(is_seen_row),
        "held": _sub(is_held_row),
        "held_t_ge_1": _sub(np.asarray(held_t_ge_1, dtype=np.int64)),
        "held_para2_plus": _sub(np.asarray(held_para2_plus, dtype=np.int64)),
    }


def compute_zero_param_propara_baselines(splits: dict[str, Any]) -> dict[str, Any]:
    """Compute exact 0-parameter R2 baselines: Majority-Present and ActionStep-Empirical."""
    train_rows = splits["train"]
    dev_rows = splits["dev"]
    test_rows = splits["test"]
    held_set = set(splits["held_entities"])

    # 1. 0p-Majority-Present (predict PRESENT=2, NLL from smoothed empirical train prior)
    train_ny = np.asarray([int(r["next_state"]) for r in train_rows], dtype=np.int64)
    counts = np.bincount(train_ny, minlength=N_STATE).astype(np.float64) + 1.0
    prior_probs = counts / counts.sum()
    maj_hard = np.log(np.where(np.arange(N_STATE) == STATE_PRESENT, 0.99, 0.01 / (N_STATE - 1)))
    maj_hard_test = np.tile(maj_hard[None, :], (len(test_rows), 1))
    maj_prior_test = np.tile(np.log(prior_probs)[None, :], (len(test_rows), 1))
    res_maj = score_propara_logits(test_rows, maj_hard_test, held_set, temp=1.0)
    res_maj_prior = score_propara_logits(test_rows, maj_prior_test, held_set, temp=1.0)
    for sl in ("overall", "seen", "held", "held_t_ge_1", "held_para2_plus"):
        res_maj[sl]["nll"] = res_maj_prior[sl]["nll"]

    # 2. 0p-ActionStep-Empirical: (action_id, is_t0) -> smoothed empirical P(next_state | action_id, is_t0)
    tr_trajs = group_propara_trajectories(train_rows)
    tab = np.ones((16, 2, N_STATE), dtype=np.float64)
    for tr in tr_trajs:
        for t, r_idx in enumerate(tr["orig_indices"]):
            row = train_rows[r_idx]
            aid = int(row["action_id"]) % 16
            is0 = 1 if t == 0 else 0
            tab[aid, is0, int(row["next_state"])] += 1.0
    tab = np.log(tab / tab.sum(axis=-1, keepdims=True))

    dev_trajs = group_propara_trajectories(dev_rows)
    dev_is0 = np.zeros(len(dev_rows), dtype=np.int64)
    for tr in dev_trajs:
        dev_is0[tr["orig_indices"][0]] = 1
    test_trajs = group_propara_trajectories(test_rows)
    test_is0 = np.zeros(len(test_rows), dtype=np.int64)
    for tr in test_trajs:
        test_is0[tr["orig_indices"][0]] = 1

    mkv_dev = np.stack([tab[int(dev_rows[i]["action_id"]) % 16, int(dev_is0[i])] for i in range(len(dev_rows))])
    mkv_test = np.stack([tab[int(test_rows[i]["action_id"]) % 16, int(test_is0[i])] for i in range(len(test_rows))])
    dev_targets = np.asarray([int(r["next_state"]) for r in dev_rows], dtype=np.int64)
    t_mkv = fit_temperature_on_val(mkv_dev, dev_targets)
    res_mkv = score_propara_logits(test_rows, mkv_test, held_set, temp=t_mkv)

    return {
        "0p-Majority-Present": {"params": {"trainable": 0}, "slices": res_maj},
        "0p-ActionStep-Empirical": {"params": {"trainable": 0}, "temp_cal": float(t_mkv), "slices": res_mkv},
    }
