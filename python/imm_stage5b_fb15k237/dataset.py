"""FB15k-237 de-hubbed inductive entity stream builder, split lock, and Gist text lookup."""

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
K_TAILS = 256
MAX_REL_TOP1_FRAC = 0.40
MIN_TRAIN_ENTITIES = 800
MIN_TEST_ENTITIES = 120
T1_STEPS = 4
T2_STEPS = 2

CAUSAL_LEN = 6  # [PREV_REL, <r_{t-1}>, PREV_TAIL, <o_{t-1}>, QUERY_REL, <r_t>]
REL_LEN = 2     # [QUERY_REL, <r_t>]
FACT_LEN = 4    # [FACT_REL, <r_j>, FACT_TAIL, <o_j>]

PAD = 0
UNK_ENT = 1
PREV_REL_TOK = 2
NONE_REL_TOK = 3
PREV_TAIL_TOK = 4
NONE_TAIL_TOK = 5
QUERY_REL_TOK = 6
FACT_REL_TOK = 7
FACT_TAIL_TOK = 8
EOS_TOK = 9
SPECIAL_TOKENS = [
    "[PAD]",
    "[UNK_ENT]",
    "[PREV_REL]",
    "[NONE_REL]",
    "[PREV_TAIL]",
    "[NONE_TAIL]",
    "[QUERY_REL]",
    "[FACT_REL]",
    "[FACT_TAIL]",
    "[EOS]",
]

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
    s1_causal_tokens: np.ndarray  # [N, T1+1, CAUSAL_LEN] (includes closing feedback step at index T1)
    s1_rel_tokens: np.ndarray     # [N, T1, REL_LEN]
    s1_fact_tokens: np.ndarray    # [N, T1, FACT_LEN]
    s1_targets: np.ndarray        # [N, T1] canonical tail index in [0..K_TAILS-1]
    s1_valid_mask: np.ndarray     # [N, T1, K_TAILS] bool
    s1_rel_ids: np.ndarray        # [N, T1] relation index in [0..n_rels-1]
    s2_causal_tokens: np.ndarray  # [N, T2, CAUSAL_LEN]
    s2_rel_tokens: np.ndarray     # [N, T2, REL_LEN]
    s2_fact_tokens: np.ndarray    # [N, T2, FACT_LEN]
    s2_targets: np.ndarray        # [N, T2]
    s2_valid_mask: np.ndarray     # [N, T2, K_TAILS] bool
    s2_rel_ids: np.ndarray        # [N, T2]
    entity_local_ids: np.ndarray  # [N] local train entity id (or -1 for dev/test)


@dataclass
class FB15k237Bundle:
    split_sha256: str
    direction_mode: str
    vocab_size: int
    tail_tok_start: int
    rel_tok_start: int
    top_tails: list[str]
    relations: list[str]
    n_surviving_relations: int
    min_rels_selected: int
    step_counts: dict[int, int]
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
    ent_local_map: dict[str, int],
    tail_to_idx: dict[str, int],
    rel_to_idx: dict[str, int],
    tail_tok_start: int,
    rel_tok_start: int,
) -> SessionSplit:
    n = len(records)
    s1_causal = np.full((n, T1_STEPS + 1, CAUSAL_LEN), PAD, dtype=np.int64)
    s1_rel = np.full((n, T1_STEPS, REL_LEN), PAD, dtype=np.int64)
    s1_fact = np.full((n, T1_STEPS, FACT_LEN), PAD, dtype=np.int64)
    s1_tgt = np.zeros((n, T1_STEPS), dtype=np.int64)
    s1_vmask = np.zeros((n, T1_STEPS, K_TAILS), dtype=bool)
    s1_rids = np.zeros((n, T1_STEPS), dtype=np.int64)

    s2_causal = np.full((n, T2_STEPS, CAUSAL_LEN), PAD, dtype=np.int64)
    s2_rel = np.full((n, T2_STEPS, REL_LEN), PAD, dtype=np.int64)
    s2_fact = np.full((n, T2_STEPS, FACT_LEN), PAD, dtype=np.int64)
    s2_tgt = np.zeros((n, T2_STEPS), dtype=np.int64)
    s2_vmask = np.zeros((n, T2_STEPS, K_TAILS), dtype=bool)
    s2_rids = np.zeros((n, T2_STEPS), dtype=np.int64)

    ent_local = np.full((n,), -1, dtype=np.int64)
    entities: list[str] = []

    for i, rec in enumerate(records):
        h = rec["entity"]
        entities.append(h)
        ent_local[i] = ent_local_map.get(h, -1)

        # Session 1: causal stream + order-invariant query + pure fact observer
        prev_r_tok = NONE_REL_TOK
        prev_t_tok = NONE_TAIL_TOK
        for t, step in enumerate(rec["s1"]):
            r_i = rel_to_idx[step["r"]]
            ct_i = tail_to_idx[step["ct"]]
            r_tok = rel_tok_start + r_i
            t_tok = tail_tok_start + ct_i
            s1_causal[i, t] = [PREV_REL_TOK, prev_r_tok, PREV_TAIL_TOK, prev_t_tok, QUERY_REL_TOK, r_tok]
            s1_rel[i, t] = [QUERY_REL_TOK, r_tok]
            s1_fact[i, t] = [FACT_REL_TOK, r_tok, FACT_TAIL_TOK, t_tok]
            s1_tgt[i, t] = ct_i
            s1_rids[i, t] = r_i
            for vt in step["valid_tails"]:
                s1_vmask[i, t, tail_to_idx[vt]] = True
            prev_r_tok = r_tok
            prev_t_tok = t_tok
        # Closing feedback step for ConcatICL strictly after y_{T1-1}
        s1_causal[i, T1_STEPS] = [PREV_REL_TOK, prev_r_tok, PREV_TAIL_TOK, prev_t_tok, QUERY_REL_TOK, EOS_TOK]

        # Session 2
        prev_r2 = NONE_REL_TOK
        prev_t2 = NONE_TAIL_TOK
        for t, step in enumerate(rec["s2"]):
            r_i = rel_to_idx[step["r"]]
            ct_i = tail_to_idx[step["ct"]]
            r_tok = rel_tok_start + r_i
            t_tok = tail_tok_start + ct_i
            s2_causal[i, t] = [PREV_REL_TOK, prev_r2, PREV_TAIL_TOK, prev_t2, QUERY_REL_TOK, r_tok]
            s2_rel[i, t] = [QUERY_REL_TOK, r_tok]
            s2_fact[i, t] = [FACT_REL_TOK, r_tok, FACT_TAIL_TOK, t_tok]
            s2_tgt[i, t] = ct_i
            s2_rids[i, t] = r_i
            for vt in step["valid_tails"]:
                s2_vmask[i, t, tail_to_idx[vt]] = True
            prev_r2 = r_tok
            prev_t2 = t_tok

    return SessionSplit(
        name=name,
        entities=entities,
        s1_causal_tokens=s1_causal,
        s1_rel_tokens=s1_rel,
        s1_fact_tokens=s1_fact,
        s1_targets=s1_tgt,
        s1_valid_mask=s1_vmask,
        s1_rel_ids=s1_rids,
        s2_causal_tokens=s2_causal,
        s2_rel_tokens=s2_rel,
        s2_fact_tokens=s2_fact,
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
    split_rel_tails: dict[str, list[str]] = defaultdict(list)
    for rec in records:
        for step in rec["s1"] + rec["s2"]:
            split_rel_tails[step["r"]].append(step["ct"])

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
    """Evaluate Relation-Only Marginal Oracle across S1 t=0, S1 t=2..3, S2 t=0, S2 all, and all."""
    def _score_block(rel_ids: np.ndarray, tgts: np.ndarray, vmask: np.ndarray) -> dict[str, float]:
        flat_r = rel_ids.reshape(-1)
        flat_y = tgts.reshape(-1)
        flat_v = vmask.reshape(-1, K_TAILS)
        probs = rel_marginal_probs[flat_r]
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
        "s1_t2_3": _score_block(split.s1_rel_ids[:, 2:], split.s1_targets[:, 2:], split.s1_valid_mask[:, 2:]),
        "s1_all": _score_block(split.s1_rel_ids, split.s1_targets, split.s1_valid_mask),
        "s2_t0": _score_block(split.s2_rel_ids[:, 0:1], split.s2_targets[:, 0:1], split.s2_valid_mask[:, 0:1]),
        "s2_all": _score_block(split.s2_rel_ids, split.s2_targets, split.s2_valid_mask),
        "all": _score_block(
            np.concatenate([split.s1_rel_ids, split.s2_rel_ids], axis=1),
            np.concatenate([split.s1_targets, split.s2_targets], axis=1),
            np.concatenate([split.s1_valid_mask, split.s2_valid_mask], axis=1),
        ),
    }


def build_fb15k237_dehubbed_bundle(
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

    direction_mode = "forward_plus_inverse"
    triples = list(raw_triples) + [(t, f"{r}__INV", h) for h, r, t in raw_triples]

    tail_counts = Counter(t for _, _, t in triples)
    top_tails = [t for t, _ in tail_counts.most_common(K_TAILS)]
    top_set = set(top_tails)
    tail_to_idx = {t: i for i, t in enumerate(top_tails)}

    hr_tails: dict[tuple[str, str], set[str]] = defaultdict(set)
    rel_triple_cnt: dict[str, Counter[str]] = defaultdict(Counter)
    for h, r, t in triples:
        if t in top_set:
            hr_tails[(h, r)].add(t)
            rel_triple_cnt[r][t] += 1

    # De-hubbing: drop relations where top-1 tail > 40%
    surviving_rels = {
        r
        for r, cnts in rel_triple_cnt.items()
        if (cnts.most_common(1)[0][1] / max(sum(cnts.values()), 1)) <= MAX_REL_TOP1_FRAC
    }

    ent_rels: dict[str, set[str]] = defaultdict(set)
    for (h, r) in hr_tails:
        if r in surviving_rels:
            ent_rels[h].add(r)

    # Step deterministically from >= 8 down to min_rels = 6 until >= 800 entities qualify
    step_counts: dict[int, int] = {}
    qual_entities: list[str] = []
    min_rels_selected = 6
    for min_rels in (8, 7, 6):
        cand = sorted(h for h, rs in ent_rels.items() if len(rs) >= min_rels)
        step_counts[min_rels] = len(cand)
        if len(cand) >= MIN_TRAIN_ENTITIES or min_rels == 6:
            qual_entities = cand
            min_rels_selected = min_rels
            if len(cand) >= MIN_TRAIN_ENTITIES:
                break

    rng = np.random.default_rng(SPLIT_SEED)
    perm = rng.permutation(len(qual_entities))
    n_total = len(qual_entities)
    n_train = int(0.70 * n_total)
    n_dev = int(0.15 * n_total)
    train_entities = sorted(qual_entities[i] for i in perm[:n_train])
    dev_entities = sorted(qual_entities[i] for i in perm[n_train : n_train + n_dev])
    test_entities = sorted(qual_entities[i] for i in perm[n_train + n_dev :])

    if len(test_entities) < MIN_TEST_ENTITIES:
        raise RuntimeError(f"n_test_entities={len(test_entities)} < {MIN_TEST_ENTITIES}")
    assert set(train_entities).isdisjoint(dev_entities)
    assert set(train_entities).isdisjoint(test_entities)
    assert set(dev_entities).isdisjoint(test_entities)

    train_set = set(train_entities)
    train_rtc: dict[str, Counter[str]] = defaultdict(Counter)
    for (h, r), ts in hr_tails.items():
        if h in train_set and r in surviving_rels:
            train_rtc[r][_canon_tail(h, r, ts)] += 1
    train_topfrac = {
        r: cnts.most_common(1)[0][1] / max(sum(cnts.values()), 1) for r, cnts in train_rtc.items()
    }

    total_steps = T1_STEPS + T2_STEPS

    def _build_records(ents: list[str]) -> list[dict[str, Any]]:
        recs: list[dict[str, Any]] = []
        for h in ents:
            chosen = sorted(
                ent_rels[h],
                key=lambda r: (
                    train_topfrac.get(r, 0.5),
                    hashlib.sha256(f"{h}\t{r}".encode("utf-8")).hexdigest(),
                ),
            )[:total_steps]
            p = rng.permutation(total_steps)
            ordered = [chosen[i] for i in p]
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

    all_used_rels = sorted(
        {step["r"] for recs in (train_recs, dev_recs, test_recs) for rec in recs for step in rec["s1"] + rec["s2"]}
    )
    rel_to_idx = {r: i for i, r in enumerate(all_used_rels)}
    n_rels = len(all_used_rels)

    rel_counts = np.full((n_rels, K_TAILS), 0.05, dtype=np.float64)
    train_rel_pool: dict[str, list[str]] = defaultdict(list)
    for rec in train_recs:
        for step in rec["s1"] + rec["s2"]:
            r_i = rel_to_idx[step["r"]]
            ct_i = tail_to_idx[step["ct"]]
            rel_counts[r_i, ct_i] += 1.0
            train_rel_pool[step["r"]].append(step["ct"])
    rel_marginal_probs = rel_counts / rel_counts.sum(axis=1, keepdims=True)

    noise_rng = np.random.default_rng(SPLIT_SEED + 1)
    dev_noise_recs = _build_shuffled_noise_records(dev_recs, train_rel_pool, noise_rng)
    test_noise_recs = _build_shuffled_noise_records(test_recs, train_rel_pool, noise_rng)

    tail_tok_start = len(SPECIAL_TOKENS)
    rel_tok_start = tail_tok_start + K_TAILS
    ent_local_map = {h: i for i, h in enumerate(train_entities)}
    vocab_size = rel_tok_start + n_rels

    train_sp = _encode_streams(
        "train", train_recs, ent_local_map, tail_to_idx, rel_to_idx, tail_tok_start, rel_tok_start
    )
    dev_sp = _encode_streams(
        "dev", dev_recs, ent_local_map, tail_to_idx, rel_to_idx, tail_tok_start, rel_tok_start
    )
    dev_noise_sp = _encode_streams(
        "dev_noise", dev_noise_recs, ent_local_map, tail_to_idx, rel_to_idx, tail_tok_start, rel_tok_start
    )
    test_sp = _encode_streams(
        "test", test_recs, ent_local_map, tail_to_idx, rel_to_idx, tail_tok_start, rel_tok_start
    )
    test_noise_sp = _encode_streams(
        "test_noise", test_noise_recs, ent_local_map, tail_to_idx, rel_to_idx, tail_tok_start, rel_tok_start
    )

    canon_blob = {
        "split_seed": SPLIT_SEED,
        "direction_mode": direction_mode,
        "k_tails": K_TAILS,
        "max_rel_top1_frac": MAX_REL_TOP1_FRAC,
        "min_rels_selected": min_rels_selected,
        "t1_steps": T1_STEPS,
        "t2_steps": T2_STEPS,
        "top_tails": top_tails,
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
    if oracle_test["s2_all"]["filt_top1"] > 0.42:
        raise RuntimeError(
            f"Relation-Only Marginal Oracle S2 all Filt Top-1={oracle_test['s2_all']['filt_top1']:.4f} > 0.42"
        )

    diagnostics = {
        "n_raw_triples": len(raw_triples),
        "direction_mode": direction_mode,
        "k_tails": K_TAILS,
        "n_surviving_relations": len(surviving_rels),
        "step_counts": step_counts,
        "min_rels_selected": min_rels_selected,
        "n_qual_entities": n_total,
        "n_train_entities": len(train_entities),
        "n_dev_entities": len(dev_entities),
        "n_test_entities": len(test_entities),
        "n_used_relations": n_rels,
        "vocab_size": vocab_size,
        "oracle_test": oracle_test,
        "oracle_dev": oracle_dev,
    }

    return FB15k237Bundle(
        split_sha256=split_sha,
        direction_mode=direction_mode,
        vocab_size=vocab_size,
        tail_tok_start=tail_tok_start,
        rel_tok_start=rel_tok_start,
        top_tails=top_tails,
        relations=all_used_rels,
        n_surviving_relations=len(surviving_rels),
        min_rels_selected=min_rels_selected,
        step_counts=step_counts,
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
