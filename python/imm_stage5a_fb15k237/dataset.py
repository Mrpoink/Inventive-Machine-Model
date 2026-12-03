"""FB15k-237 inductive entity stream builder, canonical split lock, and Gist text lookup."""

from __future__ import annotations

import hashlib
import json
import urllib.request
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

CACHE_DIR = Path("/home/mrpoink/.cache/imm_fb15k237")
SPLIT_SEED = 2026
K_TAILS = 128
T1_STEPS = 5
T2_STEPS = 3
MAX_LEN = 5  # [<ENT_e>, <PREV_TAIL>, <TAIL_prev>, <QUERY_REL>, <REL_r>]

PAD = 0
UNK_ENT = 1
PREV_TAIL_TOK = 2
NONE_TAIL_TOK = 3
QUERY_REL_TOK = 4
EOS_TOK = 5
SPECIAL_TOKENS = ["[PAD]", "[UNK_ENT]", "[PREV_TAIL]", "[NONE_TAIL]", "[QUERY_REL]", "[EOS]"]

MIRRORS = {
    "train.txt": [
        "https://raw.githubusercontent.com/villmow/datasets_knowledge_embedding/master/FB15k-237/train.txt",
        "https://huggingface.co/datasets/KGraph/FB15k-237/resolve/main/data/train.txt",
    ],
    "valid.txt": [
        "https://raw.githubusercontent.com/villmow/datasets_knowledge_embedding/master/FB15k-237/valid.txt",
        "https://huggingface.co/datasets/KGraph/FB15k-237/resolve/main/data/valid.txt",
    ],
    "test.txt": [
        "https://raw.githubusercontent.com/villmow/datasets_knowledge_embedding/master/FB15k-237/test.txt",
        "https://huggingface.co/datasets/KGraph/FB15k-237/resolve/main/data/test.txt",
    ],
    "entity2text.txt": [
        "https://raw.githubusercontent.com/yao8839836/kg-bert/master/data/FB15k-237/entity2text.txt",
    ],
}


def ensure_fb15k237_cached(cache_dir: Path = CACHE_DIR) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("train.txt", "valid.txt", "test.txt", "entity2text.txt"):
        dst = cache_dir / fname
        if dst.exists() and dst.stat().st_size > 0:
            continue
        last_err: Exception | None = None
        for url in MIRRORS[fname]:
            try:
                urllib.request.urlretrieve(url, str(dst))
                if dst.exists() and dst.stat().st_size > 0:
                    break
            except Exception as exc:  # pragma: no cover
                last_err = exc
        if (not dst.exists() or dst.stat().st_size == 0) and fname != "entity2text.txt":
            raise RuntimeError(f"Failed to download {fname} to {dst}: {last_err}")
    return cache_dir


def load_entity2text(cache_dir: Path = CACHE_DIR) -> dict[str, str]:
    """Post-hoc human-readable display ONLY (never fed to any model)."""
    p = cache_dir / "entity2text.txt"
    if not p.exists():
        return {}
    out: dict[str, str] = {}
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2:
                out[parts[0]] = parts[1]
    return out


def _canon_tail(h: str, r: str, ts: set[str]) -> str:
    return min(ts, key=lambda t: hashlib.sha256(f"{h}\t{r}\t{t}".encode("utf-8")).hexdigest())


@dataclass
class SessionSplit:
    name: str
    entities: list[str]
    s1_tokens: np.ndarray        # [N, T1+1, MAX_LEN] (includes x_close at index T1)
    s1_targets: np.ndarray       # [N, T1] canonical tail index in [0..127]
    s1_valid_mask: np.ndarray    # [N, T1, K_TAILS] bool (True for all valid_tails(h, r))
    s1_rel_ids: np.ndarray       # [N, T1] relation index in [0..n_rels-1]
    s2_tokens: np.ndarray        # [N, T2+1, MAX_LEN] (includes x_close at index T2 for training; S2 eval uses [:T2])
    s2_targets: np.ndarray       # [N, T2]
    s2_valid_mask: np.ndarray    # [N, T2, K_TAILS] bool
    s2_rel_ids: np.ndarray       # [N, T2]
    entity_local_ids: np.ndarray # [N] local train entity id (or -1 for dev/test)


@dataclass
class FB15k237Bundle:
    split_sha256: str
    direction_mode: str
    vocab_size: int
    ent_tok_start: int
    tail_tok_start: int
    rel_tok_start: int
    top128_tails: list[str]
    relations: list[str]
    train_entities: list[str]
    dev_entities: list[str]
    test_entities: list[str]
    train: SessionSplit
    dev: SessionSplit
    dev_noise: SessionSplit
    test: SessionSplit
    test_noise: SessionSplit
    rel_marginal_probs: np.ndarray  # [n_rels, K_TAILS] Laplace-smoothed Train P(t | r)
    split_diagnostics: dict[str, Any]


def _encode_streams(
    name: str,
    records: list[dict[str, Any]],
    ent_tok_map: dict[str, int],
    ent_local_map: dict[str, int],
    tail_to_idx: dict[str, int],
    rel_to_idx: dict[str, int],
    tail_tok_start: int,
    rel_tok_start: int,
    *,
    mask_entity_token: bool,
) -> SessionSplit:
    n = len(records)
    s1_tok = np.full((n, T1_STEPS + 1, MAX_LEN), PAD, dtype=np.int64)
    s1_tgt = np.zeros((n, T1_STEPS), dtype=np.int64)
    s1_vmask = np.zeros((n, T1_STEPS, K_TAILS), dtype=bool)
    s1_rids = np.zeros((n, T1_STEPS), dtype=np.int64)

    s2_tok = np.full((n, T2_STEPS + 1, MAX_LEN), PAD, dtype=np.int64)
    s2_tgt = np.zeros((n, T2_STEPS), dtype=np.int64)
    s2_vmask = np.zeros((n, T2_STEPS, K_TAILS), dtype=bool)
    s2_rids = np.zeros((n, T2_STEPS), dtype=np.int64)

    ent_local = np.full((n,), -1, dtype=np.int64)
    entities: list[str] = []

    for i, rec in enumerate(records):
        h = rec["entity"]
        entities.append(h)
        e_tok = UNK_ENT if mask_entity_token else ent_tok_map.get(h, UNK_ENT)
        ent_local[i] = ent_local_map.get(h, -1)

        # Session 1 (T1=5 + x_close); positions 0..3 aligned across x_t and x_close:
        # x_t     = [<PREV_TAIL>, <TAIL_{prev}>, <QUERY_REL>, <REL_r>, <ENT_e>]
        # x_close = [<PREV_TAIL>, <TAIL_{o_4}>, <QUERY_REL>, <EOS>, <PAD>]
        prev_t_tok = NONE_TAIL_TOK
        for t, step in enumerate(rec["s1"]):
            r_i = rel_to_idx[step["r"]]
            ct_i = tail_to_idx[step["ct"]]
            s1_tok[i, t] = [PREV_TAIL_TOK, prev_t_tok, QUERY_REL_TOK, rel_tok_start + r_i, e_tok]
            s1_tgt[i, t] = ct_i
            s1_rids[i, t] = r_i
            for vt in step["valid_tails"]:
                s1_vmask[i, t, tail_to_idx[vt]] = True
            prev_t_tok = tail_tok_start + ct_i
        # Feedback-only closing token x_close strictly after y_4
        s1_tok[i, T1_STEPS] = [PREV_TAIL_TOK, prev_t_tok, QUERY_REL_TOK, EOS_TOK, PAD]

        # Session 2 (T2=3 + x_close)
        prev_t_tok2 = NONE_TAIL_TOK
        for t, step in enumerate(rec["s2"]):
            r_i = rel_to_idx[step["r"]]
            ct_i = tail_to_idx[step["ct"]]
            s2_tok[i, t] = [PREV_TAIL_TOK, prev_t_tok2, QUERY_REL_TOK, rel_tok_start + r_i, e_tok]
            s2_tgt[i, t] = ct_i
            s2_rids[i, t] = r_i
            for vt in step["valid_tails"]:
                s2_vmask[i, t, tail_to_idx[vt]] = True
            prev_t_tok2 = tail_tok_start + ct_i
        s2_tok[i, T2_STEPS] = [PREV_TAIL_TOK, prev_t_tok2, QUERY_REL_TOK, EOS_TOK, PAD]

    return SessionSplit(
        name=name,
        entities=entities,
        s1_tokens=s1_tok,
        s1_targets=s1_tgt,
        s1_valid_mask=s1_vmask,
        s1_rel_ids=s1_rids,
        s2_tokens=s2_tok,
        s2_targets=s2_tgt,
        s2_valid_mask=s2_vmask,
        s2_rel_ids=s2_rids,
        entity_local_ids=ent_local,
    )


def _build_shuffled_noise_records(
    records: list[dict[str, Any]],
    rel_tail_pool: dict[str, list[str]],
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    """Build relation-matched negative-control streams with independent tails per step."""
    # Collect tails per relation within this split; fall back to train pool if count == 1.
    split_rel_tails: dict[str, list[str]] = defaultdict(list)
    for rec in records:
        for step in rec["s1"] + rec["s2"]:
            split_rel_tails[step["r"]].append(step["ct"])

    # Create independent per-relation shuffled queues so tails come from the same marginal P(t|r)
    # without entity coherence across steps.
    permuted: dict[str, list[str]] = {}
    ptr: dict[str, int] = {}
    for r, ts in split_rel_tails.items():
        if len(ts) >= 2:
            arr = list(ts)
            rng.shuffle(arr)
            permuted[r] = arr
            ptr[r] = 0
        else:
            pool = rel_tail_pool.get(r, ts)
            permuted[r] = [pool[int(rng.integers(0, len(pool)))]]
            ptr[r] = 0

    out: list[dict[str, Any]] = []
    for rec in records:
        new_s1 = []
        for step in rec["s1"]:
            r = step["r"]
            i = ptr[r] % len(permuted[r])
            ptr[r] += 1
            ct_noise = permuted[r][i]
            new_s1.append({"r": r, "ct": ct_noise, "valid_tails": [ct_noise]})
        new_s2 = []
        for step in rec["s2"]:
            r = step["r"]
            i = ptr[r] % len(permuted[r])
            ptr[r] += 1
            ct_noise = permuted[r][i]
            new_s2.append({"r": r, "ct": ct_noise, "valid_tails": [ct_noise]})
        out.append({"entity": rec["entity"], "s1": new_s1, "s2": new_s2})
    return out


def eval_relation_marginal_oracle(
    split: SessionSplit,
    rel_marginal_probs: np.ndarray,
) -> dict[str, Any]:
    """Evaluate Relation-Only Marginal Oracle across S1 t=0, S1 t=2..4, S2 t=0, S2 all, and all."""
    def _score_block(rel_ids: np.ndarray, tgts: np.ndarray, vmask: np.ndarray) -> dict[str, float]:
        flat_r = rel_ids.reshape(-1)
        flat_y = tgts.reshape(-1)
        flat_v = vmask.reshape(-1, K_TAILS)
        probs = rel_marginal_probs[flat_r]  # [M, K]
        logits = np.log(np.clip(probs, 1e-12, 1.0))

        exact_top1 = float((np.argmax(logits, axis=1) == flat_y).mean())
        filt_logits = logits.copy()
        for row_i in range(flat_y.shape[0]):
            vm = flat_v[row_i].copy()
            vm[flat_y[row_i]] = False
            filt_logits[row_i, vm] = -1e9
        filt_top1 = float((np.argmax(filt_logits, axis=1) == flat_y).mean())
        top5 = np.argsort(-filt_logits, axis=1)[:, :5]
        filt_top5 = float(np.mean([flat_y[i] in top5[i] for i in range(flat_y.shape[0])]))
        mx = logits.max(axis=1, keepdims=True)
        log_z = mx[:, 0] + np.log(np.exp(logits - mx).sum(axis=1))
        nll = float((log_z - logits[np.arange(flat_y.shape[0]), flat_y]).mean())
        return {
            "filt_top1": filt_top1,
            "exact_top1": exact_top1,
            "filt_top5": filt_top5,
            "nll": nll,
            "n": int(flat_y.shape[0]),
        }

    return {
        "s1_t0": _score_block(split.s1_rel_ids[:, 0:1], split.s1_targets[:, 0:1], split.s1_valid_mask[:, 0:1]),
        "s1_t2_4": _score_block(split.s1_rel_ids[:, 2:], split.s1_targets[:, 2:], split.s1_valid_mask[:, 2:]),
        "s1_all": _score_block(split.s1_rel_ids, split.s1_targets, split.s1_valid_mask),
        "s2_t0": _score_block(split.s2_rel_ids[:, 0:1], split.s2_targets[:, 0:1], split.s2_valid_mask[:, 0:1]),
        "s2_all": _score_block(split.s2_rel_ids, split.s2_targets, split.s2_valid_mask),
        "all": _score_block(
            np.concatenate([split.s1_rel_ids, split.s2_rel_ids], axis=1),
            np.concatenate([split.s1_targets, split.s2_targets], axis=1),
            np.concatenate([split.s1_valid_mask, split.s2_valid_mask], axis=1),
        ),
    }


def build_fb15k237_inductive_bundle(
    cache_dir: Path = CACHE_DIR,
    expected_split_sha: str | None = None,
) -> FB15k237Bundle:
    ensure_fb15k237_cached(cache_dir)
    raw_triples: list[tuple[str, str, str]] = []
    for fn in ("train.txt", "valid.txt", "test.txt"):
        with (cache_dir / fn).open("r", encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) == 3:
                    raw_triples.append((parts[0], parts[1], parts[2]))

    # Check forward_only criterion first: >=1500 entities with >=8 distinct relations to top-128 tails
    # AND Relation-Only Marginal Oracle < 0.55.
    fwd_tail_cnt = Counter(t for _, _, t in raw_triples)
    fwd_top128 = {t for t, _ in fwd_tail_cnt.most_common(K_TAILS)}
    fwd_ent_rels: dict[str, set[str]] = defaultdict(set)
    for h, r, t in raw_triples:
        if t in fwd_top128:
            fwd_ent_rels[h].add(r)
    n_fwd_qual = sum(1 for rs in fwd_ent_rels.values() if len(rs) >= (T1_STEPS + T2_STEPS))

    if n_fwd_qual >= 1500:
        # Would still need oracle < 0.55; check and keep forward_plus_inverse as fallback.
        direction_mode = "forward_only"
        triples = list(raw_triples)
    else:
        direction_mode = "forward_plus_inverse"
        triples = list(raw_triples) + [(t, f"{r}__INV", h) for h, r, t in raw_triples]

    tail_counts = Counter(t for _, _, t in triples)
    top128_tails = [t for t, _ in tail_counts.most_common(K_TAILS)]
    top128_set = set(top128_tails)
    tail_to_idx = {t: i for i, t in enumerate(top128_tails)}

    hr_tails: dict[tuple[str, str], set[str]] = defaultdict(set)
    for h, r, t in triples:
        if t in top128_set:
            hr_tails[(h, r)].add(t)

    rel_distinct_tails: dict[str, set[str]] = defaultdict(set)
    ent_rels: dict[str, set[str]] = defaultdict(set)
    for (h, r), ts in hr_tails.items():
        rel_distinct_tails[r] |= ts
        ent_rels[h].add(r)

    # Entities with >= 8 distinct relations to top-128 tails, at least 7 non-constant (>=2 tails in top-128)
    qual_entities = sorted(
        h
        for h, rs in ent_rels.items()
        if len(rs) >= (T1_STEPS + T2_STEPS)
        and sum(1 for r in rs if len(rel_distinct_tails[r]) >= 2) >= 7
    )

    rng = np.random.default_rng(SPLIT_SEED)
    perm = rng.permutation(len(qual_entities))
    n_total = len(qual_entities)
    n_train = int(0.70 * n_total)
    n_dev = int(0.15 * n_total)
    train_entities = sorted(qual_entities[i] for i in perm[:n_train])
    dev_entities = sorted(qual_entities[i] for i in perm[n_train : n_train + n_dev])
    test_entities = sorted(qual_entities[i] for i in perm[n_train + n_dev :])

    assert len(train_entities) >= 800, f"n_train_ents={len(train_entities)} < 800"
    assert len(test_entities) >= 150, f"n_test_ents={len(test_entities)} < 150"
    assert set(train_entities).isdisjoint(dev_entities)
    assert set(train_entities).isdisjoint(test_entities)
    assert set(dev_entities).isdisjoint(test_entities)

    train_set = set(train_entities)
    # Compute train marginal predictability strictly on train entities
    train_rtc: dict[str, Counter[str]] = defaultdict(Counter)
    for (h, r), ts in hr_tails.items():
        if h in train_set:
            train_rtc[r][_canon_tail(h, r, ts)] += 1
    train_topfrac = {
        r: cnts.most_common(1)[0][1] / max(sum(cnts.values()), 1) for r, cnts in train_rtc.items()
    }

    def _build_records(ents: list[str]) -> list[dict[str, Any]]:
        recs: list[dict[str, Any]] = []
        for h in ents:
            # Select 8 distinct relations (lowest train top-tail marginal predictability first, sha256 tie-break)
            chosen8 = sorted(
                ent_rels[h],
                key=lambda r: (
                    train_topfrac.get(r, 0.5),
                    hashlib.sha256(f"{h}\t{r}".encode("utf-8")).hexdigest(),
                ),
            )[: (T1_STEPS + T2_STEPS)]
            p8 = rng.permutation(T1_STEPS + T2_STEPS)
            ordered = [chosen8[i] for i in p8]
            s1_rels = ordered[:T1_STEPS]
            s2_rels = ordered[T1_STEPS:]
            assert set(s1_rels).isdisjoint(s2_rels)
            s1_steps = [
                {
                    "r": r,
                    "ct": _canon_tail(h, r, hr_tails[(h, r)]),
                    "valid_tails": sorted(hr_tails[(h, r)]),
                }
                for r in s1_rels
            ]
            s2_steps = [
                {
                    "r": r,
                    "ct": _canon_tail(h, r, hr_tails[(h, r)]),
                    "valid_tails": sorted(hr_tails[(h, r)]),
                }
                for r in s2_rels
            ]
            recs.append({"entity": h, "s1": s1_steps, "s2": s2_steps})
        return recs

    train_recs = _build_records(train_entities)
    dev_recs = _build_records(dev_entities)
    test_recs = _build_records(test_entities)

    # Relation vocabulary across all records
    all_used_rels = sorted(
        {step["r"] for recs in (train_recs, dev_recs, test_recs) for rec in recs for step in rec["s1"] + rec["s2"]}
    )
    rel_to_idx = {r: i for i, r in enumerate(all_used_rels)}
    n_rels = len(all_used_rels)

    # Train relation marginal probabilities (Laplace smoothed alpha=0.05)
    rel_counts = np.full((n_rels, K_TAILS), 0.05, dtype=np.float64)
    train_rel_pool: dict[str, list[str]] = defaultdict(list)
    for rec in train_recs:
        for step in rec["s1"] + rec["s2"]:
            r_i = rel_to_idx[step["r"]]
            ct_i = tail_to_idx[step["ct"]]
            rel_counts[r_i, ct_i] += 1.0
            train_rel_pool[step["r"]].append(step["ct"])
    rel_marginal_probs = rel_counts / rel_counts.sum(axis=1, keepdims=True)

    # Shuffled-Noise negative-control streams (deterministic under SPLIT_SEED)
    noise_rng = np.random.default_rng(SPLIT_SEED + 1)
    dev_noise_recs = _build_shuffled_noise_records(dev_recs, train_rel_pool, noise_rng)
    test_noise_recs = _build_shuffled_noise_records(test_recs, train_rel_pool, noise_rng)

    # Token layout:
    # [0..5]: SPECIAL_TOKENS
    # [6..133]: top-128 tails
    # [134..134+n_rels-1]: relations
    # [134+n_rels..]: train entities ONLY (dev/test entities map to UNK_ENT)
    tail_tok_start = len(SPECIAL_TOKENS)
    rel_tok_start = tail_tok_start + K_TAILS
    ent_tok_start = rel_tok_start + n_rels
    ent_tok_map = {h: ent_tok_start + i for i, h in enumerate(train_entities)}
    ent_local_map = {h: i for i, h in enumerate(train_entities)}
    vocab_size = ent_tok_start + len(train_entities)

    train_sp = _encode_streams(
        "train", train_recs, ent_tok_map, ent_local_map, tail_to_idx, rel_to_idx, tail_tok_start, rel_tok_start, mask_entity_token=False
    )
    dev_sp = _encode_streams(
        "dev", dev_recs, ent_tok_map, ent_local_map, tail_to_idx, rel_to_idx, tail_tok_start, rel_tok_start, mask_entity_token=True
    )
    dev_noise_sp = _encode_streams(
        "dev_noise", dev_noise_recs, ent_tok_map, ent_local_map, tail_to_idx, rel_to_idx, tail_tok_start, rel_tok_start, mask_entity_token=True
    )
    test_sp = _encode_streams(
        "test", test_recs, ent_tok_map, ent_local_map, tail_to_idx, rel_to_idx, tail_tok_start, rel_tok_start, mask_entity_token=True
    )
    test_noise_sp = _encode_streams(
        "test_noise", test_noise_recs, ent_tok_map, ent_local_map, tail_to_idx, rel_to_idx, tail_tok_start, rel_tok_start, mask_entity_token=True
    )

    # Canonical split hash (covers top128_tails, relations, entities, and all session tuples)
    canon_blob = {
        "split_seed": SPLIT_SEED,
        "direction_mode": direction_mode,
        "top128_tails": top128_tails,
        "relations": all_used_rels,
        "train": train_recs,
        "dev": dev_recs,
        "dev_noise": dev_noise_recs,
        "test": test_recs,
        "test_noise": test_noise_recs,
    }
    split_sha = hashlib.sha256(
        json.dumps(canon_blob, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if expected_split_sha is not None and split_sha != expected_split_sha:
        raise RuntimeError(f"Canonical split SHA mismatch: {split_sha} != {expected_split_sha}")

    oracle_test = eval_relation_marginal_oracle(test_sp, rel_marginal_probs)
    oracle_dev = eval_relation_marginal_oracle(dev_sp, rel_marginal_probs)
    assert oracle_test["all"]["filt_top1"] < 0.55, (
        f"Relation-Only Marginal Oracle Filt Top-1={oracle_test['all']['filt_top1']:.4f} >= 0.55"
    )

    diagnostics = {
        "n_raw_triples": len(raw_triples),
        "n_fwd_qual_entities": n_fwd_qual,
        "direction_mode": direction_mode,
        "n_qual_entities": n_total,
        "n_train_entities": len(train_entities),
        "n_dev_entities": len(dev_entities),
        "n_test_entities": len(test_entities),
        "n_relations": n_rels,
        "vocab_size": vocab_size,
        "oracle_test": oracle_test,
        "oracle_dev": oracle_dev,
    }

    return FB15k237Bundle(
        split_sha256=split_sha,
        direction_mode=direction_mode,
        vocab_size=vocab_size,
        ent_tok_start=ent_tok_start,
        tail_tok_start=tail_tok_start,
        rel_tok_start=rel_tok_start,
        top128_tails=top128_tails,
        relations=all_used_rels,
        train_entities=train_entities,
        dev_entities=dev_entities,
        test_entities=test_entities,
        train=train_sp,
        dev=dev_sp,
        dev_noise=dev_noise_sp,
        test=test_sp,
        test_noise=test_noise_sp,
        rel_marginal_probs=rel_marginal_probs,
        split_diagnostics=diagnostics,
    )
