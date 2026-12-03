"""Hard-fail verification & anti-cheat audit for Stage 4a Latent-Physics World."""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from imm_latent_physics_world.world import (
    ACTION_OFFSETS,
    ACTION_PAIRS,
    ENT_ID_START,
    ENTITY_SPECS,
    HELD_TEMPLATES,
    N_ACTIONS,
    N_STATES,
    NOVEL_COMBOS,
    TRAIN_COMBOS,
    TRAIN_TEMPLATES,
    UNK_ENT,
    WORLD_SHA_FILE,
    PhysicsSplit,
    build_dataset,
    mask_entity_tokens,
    world_sha256,
)


def _fit_entity_blind_table(train: PhysicsSplit) -> np.ndarray:
    counts = np.zeros((N_STATES, N_ACTIONS, N_STATES), dtype=np.int64)
    for st, ac, tg in (
        (train.p1_states, train.p1_actions, train.p1_targets),
        (train.p2_states, train.p2_actions, train.p2_targets),
    ):
        for s, a, y in zip(st.reshape(-1), ac.reshape(-1), tg.reshape(-1), strict=True):
            counts[int(s), int(a), int(y)] += 1
    return counts.argmax(axis=-1)


def _eval_entity_blind_oracle(table: np.ndarray, split: PhysicsSplit) -> float:
    preds1 = table[split.p1_states, split.p1_actions]
    preds2 = table[split.p2_states, split.p2_actions]
    acc1 = float((preds1 == split.p1_targets).mean())
    acc2 = float((preds2 == split.p2_targets).mean())
    return 0.5 * (acc1 + acc2)


def _eval_trait_aware_oracle(split: PhysicsSplit) -> float:
    correct = 0
    total = 0
    for n in range(split.p1_states.shape[0]):
        z = split.traits[n]
        for st_arr, ac_arr, tg_arr in (
            (split.p1_states, split.p1_actions, split.p1_targets),
            (split.p2_states, split.p2_actions, split.p2_targets),
        ):
            for t in range(st_arr.shape[1]):
                s = int(st_arr[n, t])
                a = int(ac_arr[n, t])
                i, j = ACTION_PAIRS[a]
                code = 2 * int(max(z[i], 0)) + int(max(z[j], 0))
                pred = (s + ACTION_OFFSETS[a][code]) % N_STATES
                correct += int(pred == int(tg_arr[n, t]))
                total += 1
    return float(correct / max(total, 1))


def run_verify(lock_sha: bool = False) -> dict[str, Any]:
    sha = world_sha256()
    if lock_sha:
        WORLD_SHA_FILE.write_text(f"{sha}\n")

    # 1. Check split/entity/template disjointness
    assert set(TRAIN_TEMPLATES).isdisjoint(set(HELD_TEMPLATES))
    assert set(TRAIN_COMBOS).isdisjoint(set(NOVEL_COMBOS))
    assert len(TRAIN_COMBOS) + len(NOVEL_COMBOS) == 16

    seen_tok_groups: list[tuple[str, set[int]]] = []
    for gname, specs in ENTITY_SPECS.items():
        toks = {int(s["tok_id"]) for s in specs}
        assert len(toks) == len(specs), f"duplicate tokens inside {gname}"
        assert min(toks) >= ENT_ID_START
        for prev_name, prev_toks in seen_tok_groups:
            assert toks.isdisjoint(prev_toks), f"token overlap between {gname} and {prev_name}"
        seen_tok_groups.append((gname, toks))

    # 2. Check determinism across identical seeds
    b1 = build_dataset(209, strict_sha=False)
    b2 = build_dataset(209, strict_sha=False)
    assert np.array_equal(b1.train.p1_tokens, b2.train.p1_tokens)
    assert np.array_equal(b1.test_held_novel.p2_targets, b2.test_held_novel.p2_targets)

    # 3. Check mask_entity_tokens removes entity identities completely
    masked = mask_entity_tokens(b1.test_held_novel.p1_tokens)
    assert int(masked.max()) < ENT_ID_START
    assert int((masked == UNK_ENT).sum()) == int(b1.test_held_novel.p1_tokens.shape[0] * b1.test_held_novel.p1_tokens.shape[1])

    # 4. Anti-cheat oracle audit
    blind_table = _fit_entity_blind_table(b1.train)
    splits = [
        b1.train,
        b1.val_seen,
        b1.val_noise,
        b1.test_seen,
        b1.test_held_seen,
        b1.test_held_novel,
        b1.test_noise,
    ]
    blind_accs: dict[str, float] = {}
    trait_accs: dict[str, float] = {}
    for sp in splits:
        b_acc = _eval_entity_blind_oracle(blind_table, sp)
        t_acc = _eval_trait_aware_oracle(sp)
        blind_accs[sp.name] = b_acc
        trait_accs[sp.name] = t_acc
        assert b_acc <= 0.30, f"entity-blind oracle leaked on {sp.name}: {b_acc:.4f} > 0.30"
        if bool(sp.is_physics.all()):
            assert t_acc == 1.0, f"physics oracle != 1.0 on {sp.name}: {t_acc:.4f}"
        else:
            assert t_acc <= 0.30, f"noise split not random on {sp.name}: {t_acc:.4f}"

    return {
        "verify": "ok",
        "world_sha": sha,
        "vocab_size": b1.vocab_size,
        "counts": {sp.name: int(sp.p1_tokens.shape[0]) for sp in splits},
        "entity_blind_oracle_acc": blind_accs,
        "trait_aware_oracle_acc": trait_accs,
    }
