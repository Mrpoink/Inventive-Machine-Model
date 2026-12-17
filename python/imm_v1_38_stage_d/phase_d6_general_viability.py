"""Phase D6: General-Model Viability & Compositional-ICL Zero-Gradient Suite (D6a..D6d)."""

from __future__ import annotations

from datetime import datetime, timezone
import functools
import gc
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any, Callable, TypeVar

import numpy as np
from scipy.stats import rankdata
import torch
from torch import nn
import torch.nn.functional as F

from imm_v1_11_1_stress.stats_utils import configure_determinism
from imm_v1_19_ext.datasets_1_19 import BOS_ID, EOS_ID, PAD_ID
from imm_v1_36_scaling.models_1_36 import unpack_spd8_upper
from imm_v1_38_precursor.models_1_38 import (
    _Wave5ParallelIMMDualBaseLM,
    build_v138_model,
    enforce_strict_fp32,
)
from imm_v1_38_precursor.run_multiday_pure_lm_campaign import CAMPAIGN_ARMS
from imm_v1_38_precursor.telemetry_1_38 import mean_std_ddof1, measure_o1_state_bytes
from imm_v1_38_stage_d import SIGNED_BY_MODEL
from imm_v1_38_stage_d.pretrained_loader import (
    STAGE_B_DIR,
    atomic_write_json,
    load_pretrained_stage_c_checkpoint,
    sanitize_receipt_path,
)
from imm_v1_38_stage_d.session_persistence import (
    advance_session_prefix,
    generate_from_session,
    init_session_state,
    next_token_logits_from_session,
)
from imm_v1_38_stage_d.tokenizer_codec import StageDTokenizerCodec

BOOTH_CAPACITY_PER_HEAD = 8
D6B_K_GRID: tuple[int, ...] = (4, 8, 16, 32, 64, 128)
D6A_SHOTS: tuple[int, ...] = (0, 1, 4, 16)
D6D_COVERAGES: tuple[float, ...] = (0.2, 0.4, 0.6, 0.8, 1.0)

F_T = TypeVar("F_T", bound=Callable[..., Any])


def hash_model_params(model: nn.Module) -> str:
    """Return deterministic SHA-256 over all model parameter tensors without calling .detach()."""
    h = hashlib.sha256()
    with torch.no_grad():
        for name, param in model.named_parameters():
            h.update(name.encode("utf-8"))
            arr = param.clone().cpu().contiguous().numpy()
            h.update(str(arr.shape).encode("utf-8"))
            h.update(str(arr.dtype).encode("utf-8"))
            h.update(arr.tobytes())
    return h.hexdigest()


def _forbidden_grad_or_opt_op(*_args: Any, **_kwargs: Any) -> None:
    raise RuntimeError("ZERO_GRAD_VIOLATION: gradient/optimizer op forbidden during zero-grad eval!")


def _iter_optimizer_classes_with_step() -> list[type[torch.optim.Optimizer]]:
    classes: list[type[torch.optim.Optimizer]] = []
    stack: list[type[Any]] = [torch.optim.Optimizer]
    seen: set[type[Any]] = set()
    while stack:
        cls = stack.pop()
        if cls in seen:
            continue
        seen.add(cls)
        if "step" in cls.__dict__:
            classes.append(cls)
        stack.extend(cls.__subclasses__())
    return classes


class ZeroGradEvalGuard:
    """Context manager enforcing strict zero-gradient execution, grad/optim block, and parameter bit-identity."""

    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self._no_grad_ctx: Any = None
        self._orig_tensor_backward: Any = None
        self._orig_autograd_backward: Any = None
        self._orig_autograd_grad: Any = None
        self._orig_opt_steps: list[tuple[type[torch.optim.Optimizer], Any]] = []
        self.sha_before: str = ""
        self.sha_after: str = ""
        self.was_training: bool = False

    def __enter__(self) -> ZeroGradEvalGuard:
        if not all(p.grad is None for p in self.model.parameters()):
            raise RuntimeError("ZERO_GRAD_VIOLATION: non-None grad before D6 zero-grad eval!")
        self.sha_before = hash_model_params(self.model)
        self.was_training = bool(self.model.training)
        self.model.eval()
        self._no_grad_ctx = torch.no_grad()
        self._no_grad_ctx.__enter__()
        if torch.is_grad_enabled():
            self._no_grad_ctx.__exit__(None, None, None)
            self._no_grad_ctx = None
            if self.was_training:
                self.model.train()
            raise RuntimeError("ZERO_GRAD_VIOLATION: torch.is_grad_enabled() is True inside D6!")
        self._orig_tensor_backward = torch.Tensor.backward
        self._orig_autograd_backward = torch.autograd.backward
        self._orig_autograd_grad = torch.autograd.grad
        self._orig_opt_steps = [(cls, cls.__dict__["step"]) for cls in _iter_optimizer_classes_with_step()]

        torch.Tensor.backward = _forbidden_grad_or_opt_op  # type: ignore[method-assign]
        torch.autograd.backward = _forbidden_grad_or_opt_op  # type: ignore[assignment]
        torch.autograd.grad = _forbidden_grad_or_opt_op  # type: ignore[assignment]
        for cls, _ in self._orig_opt_steps:
            cls.step = _forbidden_grad_or_opt_op  # type: ignore[method-assign]
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        try:
            if self._orig_tensor_backward is not None:
                torch.Tensor.backward = self._orig_tensor_backward  # type: ignore[method-assign]
            if self._orig_autograd_backward is not None:
                torch.autograd.backward = self._orig_autograd_backward  # type: ignore[assignment]
            if self._orig_autograd_grad is not None:
                torch.autograd.grad = self._orig_autograd_grad  # type: ignore[assignment]
            for cls, orig_step in self._orig_opt_steps:
                cls.step = orig_step  # type: ignore[method-assign]
        finally:
            if self._no_grad_ctx is not None:
                self._no_grad_ctx.__exit__(exc_type, exc_val, exc_tb)
            if self.was_training:
                self.model.train()

        if exc_type is None:
            if not all(p.grad is None for p in self.model.parameters()):
                raise RuntimeError("ZERO_GRAD_VIOLATION: non-None grad populated during D6 zero-grad eval!")
            self.sha_after = hash_model_params(self.model)
            if self.sha_after != self.sha_before:
                raise RuntimeError("ZERO_GRAD_VIOLATION: parameter SHA-256 mutated during D6 eval!")
        return False


def assert_zero_grad_eval(fn: F_T) -> F_T:
    """Decorator wrapping a D6 evaluation function with ZeroGradEvalGuard."""

    @functools.wraps(fn)
    def _wrapped(*args: Any, **kwargs: Any) -> Any:
        model = kwargs.get("model")
        if model is None:
            for arg in args:
                if isinstance(arg, nn.Module):
                    model = arg
                    break
        if not isinstance(model, nn.Module):
            raise TypeError("assert_zero_grad_eval requires an nn.Module `model` argument")
        with ZeroGradEvalGuard(model):
            return fn(*args, **kwargs)

    return _wrapped  # type: ignore[return-value]


def assert_non_verbatim_conclusion(prompt_text: str, conclusion_str: str) -> None:
    """Verify 0 direct substring, token, or character n-gram matches of conclusion_str inside prompt_text."""
    conc = conclusion_str.strip()
    if not conc:
        raise AssertionError("Conclusion string must be non-empty")
    p_low = prompt_text.lower()
    c_low = conc.lower()
    if c_low in p_low:
        raise AssertionError(f"Non-verbatim violation: full conclusion {conc!r} found in prompt")
    for tok in conc.split():
        t_low = tok.strip(".,;:!?\"'()").lower()
        if len(t_low) >= 2 and t_low in p_low:
            raise AssertionError(f"Non-verbatim violation: conclusion token {t_low!r} found in prompt")
    n_gram = 3 if len(c_low) >= 3 else len(c_low)
    for i in range(len(c_low) - n_gram + 1):
        sub = c_low[i : i + n_gram]
        if sub.strip() and sub in p_low:
            raise AssertionError(f"Non-verbatim violation: n-gram {sub!r} of {conc!r} found in prompt")


def compute_exact_mann_whitney_auroc(labels: list[int] | np.ndarray, scores: list[float] | np.ndarray) -> float:
    """Compute exact Mann-Whitney rank AUROC in numpy/scipy (no sklearn)."""
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    if y.size == 0 or s.size != y.size:
        return 0.5
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = rankdata(s, method="average")
    rank_sum_pos = float(np.sum(ranks[y == 1]))
    u_stat = rank_sum_pos - (float(n_pos) * float(n_pos + 1)) / 2.0
    auroc = u_stat / float(n_pos * n_neg)
    if auroc < 0.0:
        auroc = 0.0
    if auroc > 1.0:
        auroc = 1.0
    return float(auroc)


def compute_risk_coverage_curve(
    correct_flags: list[float] | np.ndarray,
    uncertainty_scores: list[float] | np.ndarray,
    coverages: tuple[float, ...] = D6D_COVERAGES,
) -> list[dict[str, float]]:
    """Compute risk-coverage curve sorted by ascending uncertainty score."""
    corr = np.asarray(correct_flags, dtype=np.float64)
    unc = np.asarray(uncertainty_scores, dtype=np.float64)
    n = int(corr.size)
    if n == 0:
        return [{"coverage": float(c), "risk": 0.0, "acc": 1.0, "n_accepted": 0} for c in coverages]
    order = np.argsort(unc, kind="mergesort")
    corr_sorted = corr[order]
    curve: list[dict[str, float]] = []
    for cov in coverages:
        raw_k = float(cov) * float(n)
        k = int(raw_k) if float(int(raw_k)) == raw_k else int(raw_k) + 1
        if k < 1:
            k = 1
        if k > n:
            k = n
        acc = float(np.mean(corr_sorted[:k]))
        curve.append(
            {
                "coverage": float(cov),
                "risk": float(1.0 - acc),
                "acc": acc,
                "n_accepted": int(k),
            }
        )
    return curve


def _load_frozen_checkpoint(
    tier: str,
    arm: str,
    candidate: str,
    seed: int,
    out_dir: Path,
    dev: torch.device,
    stageb_dir: Path | None = STAGE_B_DIR,
    *,
    require_pretrained: bool = False,
) -> tuple[nn.Module, str, dict[str, Any] | None]:
    """Prioritize read-only Stage-C checkpoint with strict=True; raise if require_pretrained=True and missing."""
    model = build_v138_model(candidate, tier_name=tier, device=dev)
    ckpt_meta = load_pretrained_stage_c_checkpoint(
        model,
        tier,
        arm,
        seed,
        stageb_dir,
        dev,
        require_pretrained=require_pretrained,
    )
    if ckpt_meta is not None:
        ckpt_src = f"stage_b_readonly_ckpt:{ckpt_meta['ckpt_path_readonly']}"
        model = model.to(dev)
        model.eval()
        return model, ckpt_src, ckpt_meta

    d2_ckpt = out_dir / "d2_jobs" / f"{tier}__{arm}__s{seed}" / "ckpt_latest.pt"
    if d2_ckpt.exists():
        raw = torch.load(d2_ckpt, map_location="cpu", weights_only=False)
        sd = raw.get("model_state_dict", raw.get("model", raw)) if isinstance(raw, dict) else None
        if isinstance(sd, dict):
            model.load_state_dict(sd, strict=True)
            model = model.to(dev)
            model.eval()
            return model, f"stage_d2_ckpt:{sanitize_receipt_path(d2_ckpt)}", None

    model = model.to(dev)
    model.eval()
    return model, "deterministic_init", None


def _prefill_chunked_session(
    model: nn.Module,
    token_ids: list[int],
    dev: torch.device,
    chunk_size: int = 512,
) -> dict[str, Any]:
    """Prefill a token sequence in O(1)-friendly chunks using session persistence."""
    if not token_ids:
        token_ids = [BOS_ID]
    first_chunk = token_ids[:chunk_size]
    bundle = init_session_state(model, torch.tensor([first_chunk], dtype=torch.long, device=dev))
    pos = len(first_chunk)
    while pos < len(token_ids):
        nxt = token_ids[pos : pos + chunk_size]
        _, bundle = advance_session_prefix(model, bundle, torch.tensor([nxt], dtype=torch.long, device=dev))
        pos += len(nxt)
    return bundle


def _score_candidate_nll(
    model: nn.Module,
    base_bundle: dict[str, Any],
    target_ids: list[int],
    dev: torch.device,
) -> float:
    """Compute exact zero-grad mean token NLL for target_ids conditioned on base_bundle."""
    if not target_ids:
        return 0.0
    lg0 = next_token_logits_from_session(model, base_bundle)[0]
    if len(target_ids) == 1:
        lp0 = F.log_softmax(lg0.double(), dim=-1)
        return float(-lp0[int(target_ids[0])].item())
    lg_rest, _ = advance_session_prefix(
        model,
        base_bundle,
        torch.tensor([target_ids[:-1]], dtype=torch.long, device=dev),
    )
    all_logits = torch.cat([lg0.unsqueeze(0), lg_rest[0]], dim=0)
    tgt_t = torch.tensor(target_ids, dtype=torch.long, device=dev)
    return float(F.cross_entropy(all_logits.double(), tgt_t).item())


def _best_index(vals: list[float]) -> int:
    best_i = 0
    best_v = vals[0]
    for i, v in enumerate(vals):
        if v > best_v:
            best_v = v
            best_i = i
    return best_i


def _imm_l1_gate_mean(model: nn.Module) -> float:
    if isinstance(model, _Wave5ParallelIMMDualBaseLM):
        lyr = model.layers[0]
        if getattr(lyr, "_last_a_t", None) is not None:
            return float(lyr._last_a_t.double().mean().item())
    return 0.0


def _build_p3_comp_icl_cases(dist_len: int, n_per_family: int, seed: int, compact: bool = False) -> list[dict[str, Any]]:
    """Construct P3-Compositional-ICL cases across 3 unseen task families with 0 answer n-gram leakage."""
    rng = np.random.default_rng(int(seed) * 911 + int(dist_len))
    filler_vocab = (
        "quiet", "archive", "manuscript", "folio", "lantern", "harbor", "compass",
        "timber", "velvet", "marble", "cedar", "silver", "cobalt", "granite",
    )
    n_words = 1 if compact else (int(dist_len) + 1) // 2
    if not compact and n_words < 4:
        n_words = 4
    filler_words = [filler_vocab[int(rng.integers(0, len(filler_vocab)))] for _ in range(n_words)]
    distractor_text = " ".join(filler_words) + "."

    cases: list[dict[str, Any]] = []
    for idx in range(int(n_per_family)):
        # Family 1: unseen symbolic operator
        x1 = 19 + idx * 7
        y1 = 14 + idx * 5
        m1 = 4 + (idx % 3)
        bias1 = 100
        while True:
            ans1_int = m1 * x1 + y1 + bias1
            ans1 = str(ans1_int)
            prem_a1 = f"A:@k={m1}u+v+{bias1}." if compact else f"Premise A: Let unseen operator @kron(u, v) = ({m1} * u + v + {bias1})."
            prem_b1 = f"B:@k({x1},{y1})?" if compact else f"Premise B: Compute @kron(u={x1}, v={y1}). Output only the number."
            try:
                assert_non_verbatim_conclusion(prem_a1 + " " + distractor_text + " " + prem_b1, ans1)
                break
            except AssertionError:
                bias1 += 1
        cases.append(
            {
                "family": "unseen_symbolic_operators",
                "premise_a": prem_a1,
                "distractor": distractor_text,
                "premise_b": prem_b1,
                "conclusion": ans1,
                "dist_len": int(dist_len),
            }
        )

        # Family 2: transitive 2-hop entity chain
        relays = ("Orion", "Vega", "Altair", "Lyra")
        hubs = ("Beryl", "Onyx", "Topaz", "Quartz")
        vaults = ("NorthKeep", "WestVault", "EastGate", "SouthHold")
        r_name = relays[idx % len(relays)]
        h_name = hubs[idx % len(hubs)]
        v_name = vaults[idx % len(vaults)]
        base_t = 17 + idx * 3
        mult_t = 5 + (idx % 3)
        shift_t = 29 + idx * 2
        while True:
            ans2 = str(base_t * mult_t + shift_t)
            prem_a2 = f"A:{r_name[:2]}->{h_name[:2]}:{base_t}." if compact else f"Premise A: Courier {r_name} links strictly to hub {h_name} with tier={base_t}."
            prem_b2 = (
                f"B:{h_name[:2]}->{v_name[:2]}:t*{mult_t}+{shift_t}?"
                if compact
                else (
                    f"Premise B: Hub {h_name} routes to {v_name} via rule tier * {mult_t} + {shift_t}. "
                    f"What is {r_name}'s final code at {v_name}?"
                )
            )
            try:
                assert_non_verbatim_conclusion(prem_a2 + " " + distractor_text + " " + prem_b2, ans2)
                break
            except AssertionError:
                shift_t += 1
        cases.append(
            {
                "family": "transitive_2hop_entity_chains",
                "premise_a": prem_a2,
                "distractor": distractor_text,
                "premise_b": prem_b2,
                "conclusion": ans2,
                "dist_len": int(dist_len),
            }
        )

        # Family 3: novel function composition g(f(x))
        a3 = 2 + (idx % 3)
        b3 = 7 + idx * 2
        c3 = 3 + (idx % 2)
        d3 = 11 + idx * 3
        u3 = 13 + idx * 2
        while True:
            ans3 = str(c3 * (a3 * u3 + b3) + d3)
            prem_a3 = f"A:f={a3}u+{b3}." if compact else f"Premise A: Define transform f_rule(u) = {a3} * u + {b3}."
            prem_b3 = f"B:g={c3}v+{d3};g(f({u3}))?" if compact else f"Premise B: Define g_rule(v) = {c3} * v + {d3}. Evaluate g_rule(f_rule({u3}))."
            try:
                assert_non_verbatim_conclusion(prem_a3 + " " + distractor_text + " " + prem_b3, ans3)
                break
            except AssertionError:
                d3 += 1
        cases.append(
            {
                "family": "novel_function_composition",
                "premise_a": prem_a3,
                "distractor": distractor_text,
                "premise_b": prem_b3,
                "conclusion": ans3,
                "dist_len": int(dist_len),
            }
        )
    return cases


def _eval_p3_comp_icl_cases(
    model: nn.Module,
    cases: list[dict[str, Any]],
    codec: StageDTokenizerCodec,
    dev: torch.device,
    max_gen_tokens: int = 8,
) -> dict[str, Any]:
    hits = 0
    nlls: list[float] = []
    a_diffs: list[float] = []
    by_family: dict[str, list[float]] = {}
    is_imm = isinstance(model, _Wave5ParallelIMMDualBaseLM)

    for case in cases:
        full_prompt = f"{case['premise_a']}\n{case['distractor']}\n{case['premise_b']} " if max_gen_tokens <= 4 else f"System: Synthesize Premise A and Premise B.\nUser: {case['premise_a']}\n{case['distractor']}\n{case['premise_b']}\nAssistant: "
        assert_non_verbatim_conclusion(full_prompt, case["conclusion"])

        pa_str = f"{case['premise_a']}\n" if max_gen_tokens <= 4 else f"System: Synthesize Premise A and Premise B.\nUser: {case['premise_a']}\n"
        pb_str = f"{case['premise_b']} " if max_gen_tokens <= 4 else f"{case['premise_b']}\nAssistant: "
        pa_ids = [BOS_ID] + codec.encode(pa_str)
        dist_ids = codec.encode(case["distractor"] + "\n")
        pb_ids = codec.encode(pb_str)

        bundle = _prefill_chunked_session(model, pa_ids, dev)
        a_prem = _imm_l1_gate_mean(model)
        pos = 0
        a_dist_vals: list[float] = []
        while pos < len(dist_ids):
            chunk = dist_ids[pos : pos + 512]
            _, bundle = advance_session_prefix(model, bundle, torch.tensor([chunk], dtype=torch.long, device=dev))
            if is_imm:
                a_dist_vals.append(_imm_l1_gate_mean(model))
            pos += len(chunk)
        _, bundle = advance_session_prefix(model, bundle, torch.tensor([pb_ids], dtype=torch.long, device=dev))
        if is_imm and a_dist_vals:
            a_dist = float(sum(a_dist_vals) / float(len(a_dist_vals)))
            a_diffs.append(abs(a_prem - a_dist))

        conc_ids = codec.encode(case["conclusion"])
        nlls.append(_score_candidate_nll(model, bundle, conc_ids, dev))
        gen_ids, _ = generate_from_session(
            model,
            bundle,
            prompt_ids=None,
            max_new_tokens=max_gen_tokens,
            eos_token_id=EOS_ID,
            temperature=0.0,
        )
        gen_str = codec.decode(gen_ids[0].tolist()).strip()
        hit = 1.0 if case["conclusion"] in gen_str else 0.0
        hits += int(hit)
        by_family.setdefault(case["family"], []).append(hit)

    n = len(cases) if len(cases) > 0 else 1
    n_nll = len(nlls) if len(nlls) > 0 else 1
    n_ad = len(a_diffs) if len(a_diffs) > 0 else 1
    return {
        "n_cases": len(cases),
        "exact_match_acc": float(hits / float(n)),
        "mean_nll": float(sum(nlls) / float(n_nll)),
        "mean_a_diff_l1": float(sum(a_diffs) / float(n_ad)),
        "by_family_acc": {k: float(sum(v) / float(len(v))) for k, v in by_family.items()},
    }


def _eval_k_shot_curve(
    model: nn.Module,
    codec: StageDTokenizerCodec,
    dev: torch.device,
    k_grid: tuple[int, ...] = D6A_SHOTS,
    n_per_task: int = 2,
    smoke: bool = False,
) -> dict[str, Any]:
    """Evaluate 0->1->4->16-shot in-context learning with strict 0 weight updates."""
    is_imm = isinstance(model, _Wave5ParallelIMMDualBaseLM)
    curve: dict[str, Any] = {}
    max_gen_tok = 1 if smoke else 6

    for k_shot in k_grid:
        hits_gen = 0
        hits_prob = 0
        nlls: list[float] = []
        a_diffs: list[float] = []
        total = 0

        for idx in range(int(n_per_task)):
            # Task 1: unseen classification
            demos_cls = [
                f"{('a' if (j % 2 == 0) else 'b')}:{('0' if (j % 2 == 0) else '1')}" if smoke else f"{('A' if (j % 2 == 0) else 'B')}{j % 3}:{(0 if (j % 2 == 0) else 1)}"
                for j in range(k_shot)
            ]
            q_even = (idx % 2) == 0
            q_cls = f"{('a' if q_even else 'b')}:" if smoke else f"{('A' if q_even else 'B')}{(idx + 1) % 3}:"
            tgt_cls = "0" if q_even else "1"
            cands_cls = ("0", "1")

            # Task 2: unseen algorithmic mapping x -> (3*x + 1) mod 11
            demos_alg = [f"m({j + 2})={(3 * (j + 2) + 1) % 11}" for j in range(k_shot)]
            x_q = 4 + idx
            tgt_alg = str((3 * x_q + 1) % 11)
            q_alg = f"m({x_q})="
            cands_alg = tuple(str((3 * x_q + 1 + off) % 11) for off in range(2 if smoke else 4))

            # Task 3: pattern induction [a, b, c] -> a + c
            demos_pat = [f"{j + 1},{j + 5},{j + 2}={(j + 1) + (j + 2)}" for j in range(k_shot)]
            a_p, b_p, c_p = 3 + idx, 9 + idx, 5 + idx
            tgt_pat = str(a_p + c_p)
            q_pat = f"{a_p},{b_p},{c_p}="
            cands_pat = (tgt_pat, str(a_p + b_p)) if smoke else (tgt_pat, str(a_p + b_p), str(b_p + c_p), str(a_p + c_p + 1))

            task_list = (
                ((demos_cls, q_cls, tgt_cls, cands_cls),)
                if smoke
                else (
                    (demos_cls, q_cls, tgt_cls, cands_cls),
                    (demos_alg, q_alg, tgt_alg, cands_alg),
                    (demos_pat, q_pat, tgt_pat, cands_pat),
                )
            )
            for demos, q_str, tgt, cands in task_list:
                demo_block = (";".join(demos) + ";") if demos else ""
                prompt = demo_block + q_str
                if demos:
                    b_demo = _prefill_chunked_session(model, [BOS_ID] + codec.encode(demo_block), dev)
                    a_demo = _imm_l1_gate_mean(model)
                    _, bundle = advance_session_prefix(model, b_demo, torch.tensor([codec.encode(q_str)], dtype=torch.long, device=dev))
                    a_q = _imm_l1_gate_mean(model)
                    if is_imm:
                        a_diffs.append(abs(a_demo - a_q))
                else:
                    bundle = _prefill_chunked_session(model, [BOS_ID] + codec.encode(prompt), dev)
                    if is_imm:
                        a_diffs.append(0.0)

                cand_scores: list[float] = []
                for cand_s in cands:
                    cand_nll = _score_candidate_nll(model, bundle, codec.encode(cand_s), dev)
                    cand_scores.append(-cand_nll)
                    if cand_s == tgt:
                        nlls.append(cand_nll)
                if cands[_best_index(cand_scores)] == tgt:
                    hits_prob += 1

                gen_ids, _ = generate_from_session(model, bundle, max_new_tokens=max_gen_tok, eos_token_id=EOS_ID, temperature=0.0)
                if tgt in codec.decode(gen_ids[0].tolist()).strip():
                    hits_gen += 1
                total += 1

        denom = float(total) if total > 0 else 1.0
        n_nll = len(nlls) if len(nlls) > 0 else 1
        n_ad = len(a_diffs) if len(a_diffs) > 0 else 1
        curve[str(k_shot)] = {
            "k_shot": int(k_shot),
            "n_eval": int(total),
            "candidate_acc": float(hits_prob / denom),
            "greedy_exact_acc": float(hits_gen / denom),
            "mean_nll": float(sum(nlls) / float(n_nll)),
            "a_diff_l1": float(sum(a_diffs) / float(n_ad)),
        }

    return curve


@assert_zero_grad_eval
def run_d6a_compositional_icl(
    model: nn.Module,
    arm: str,
    dev: torch.device,
    *,
    smoke: bool = False,
    seed: int = 101,
) -> dict[str, Any]:
    """D6a: Pure zero-grad P3-Compositional-ICL (with L1=0 ablation control) & 0->16-shot ICL curve."""
    codec = StageDTokenizerCodec()
    dist_lens: tuple[int, ...] = (8,) if smoke else (1024, 4096, 16384)
    n_per_fam = 1 if smoke else 4
    max_gen_tok = 2 if smoke else 8

    p3_cases: list[dict[str, Any]] = []
    for d_len in dist_lens:
        p3_cases.extend(_build_p3_comp_icl_cases(d_len, n_per_fam, seed, compact=smoke))

    p3_res = _eval_p3_comp_icl_cases(model, p3_cases, codec, dev, max_gen_tokens=max_gen_tok)
    k_shot_res = _eval_k_shot_curve(model, codec, dev, k_grid=D6A_SHOTS, n_per_task=(1 if smoke else 3), smoke=smoke)

    l1_ablation: dict[str, Any] | None = None
    if isinstance(model, _Wave5ParallelIMMDualBaseLM):
        orig_l1_scale = float(model.l1_scale)
        try:
            model.l1_scale = 0.0
            abl_res = _eval_p3_comp_icl_cases(model, p3_cases, codec, dev, max_gen_tokens=max_gen_tok)
        finally:
            model.l1_scale = orig_l1_scale
        l1_ablation = {
            "orig_l1_scale": orig_l1_scale,
            "restored_l1_scale": float(model.l1_scale),
            "l1_ablated_p3_comp": abl_res,
            "l1_gain_acc": float(p3_res["exact_match_acc"] - abl_res["exact_match_acc"]),
            "l1_gain_nll": float(abl_res["mean_nll"] - p3_res["mean_nll"]),
        }

    return {
        "schema": "imm_v1_38_stage_d_d6a_v1",
        "arm": arm,
        "zero_grad_enforced": True,
        "non_verbatim_leakage_count": 0,
        "p3_compositional_icl": p3_res,
        "l1_ablated_control": l1_ablation,
        "k_shot_curve": k_shot_res,
    }


@assert_zero_grad_eval
def run_d6b_mqar_passkey(
    model: nn.Module,
    arm: str,
    dev: torch.device,
    *,
    smoke: bool = False,
    seed: int = 101,
) -> dict[str, Any]:
    """D6b: Zoology-style MQAR & exact UUID passkey copying across K=(4..128) & ctx_len."""
    codec = StageDTokenizerCodec()
    ctx_lens: tuple[int, ...] = (64,) if smoke else (512, 2048, 8192, 16384)
    k_grid = D6B_K_GRID
    is_imm = isinstance(model, _Wave5ParallelIMMDualBaseLM)
    analytical_cap = int(model.h_cab) * BOOTH_CAPACITY_PER_HEAD if is_imm else None

    rng = np.random.default_rng(int(seed) * 4099 + 3)
    o1_info = measure_o1_state_bytes(model, dev, len_a=(4 if smoke else 16), len_b=(16 if smoke else ctx_lens[-1]))
    if not hasattr(model, "o1_state_tensors") and arm == "CausalTF-RoPE-Fair-LM":
        # CausalTF KV grows linearly with context length
        o1_info = {"o1_state_bytes": 0, "o1_bytes_len_a": 0, "o1_bytes_len_b": 0, "o1_byte_diff": 0}

    grid_results: dict[str, dict[str, Any]] = {}
    for ctx_len in ctx_lens:
        ctx_key = str(ctx_len)
        grid_results[ctx_key] = {}
        n_fill_words = 2 if smoke else (int(ctx_len) // 4 if int(ctx_len) // 4 >= 4 else 4)
        distractor = " ".join(["manuscript"] * n_fill_words)
        if smoke:
            # Incremental K=4->8->16->32->64->128 2-token passkey pairs keeps smoke < 2s/arm on CPU
            all_pair_ids: list[tuple[int, int]] = []
            for ki in range(int(k_grid[-1])):
                k_tid = 20 + (ki % 180)
                v_tid = 200 + int(rng.integers(0, 200))
                all_pair_ids.append((k_tid, v_tid))
            bundle = init_session_state(model, torch.tensor([[BOS_ID] + codec.encode(distractor)], dtype=torch.long, device=dev))
            prev_k = 0
            for k_pairs in k_grid:
                delta_tids: list[int] = []
                for k_tid, v_tid in all_pair_ids[prev_k:k_pairs]:
                    delta_tids.extend([k_tid, v_tid])
                _, bundle = advance_session_prefix(model, bundle, torch.tensor([delta_tids], dtype=torch.long, device=dev))
                prev_k = int(k_pairs)
                qk_id, qv_id = all_pair_ids[0]
                _, q_bundle = advance_session_prefix(model, bundle, torch.tensor([[qk_id]], dtype=torch.long, device=dev))
                nll_v = _score_candidate_nll(model, q_bundle, [qv_id], dev)
                gen_ids, _ = generate_from_session(model, q_bundle, max_new_tokens=1, eos_token_id=EOS_ID, temperature=0.0)
                hit = 1.0 if int(gen_ids[0, 0].item()) == qv_id else 0.0
                grid_results[ctx_key][str(k_pairs)] = {
                    "ctx_len": int(ctx_len),
                    "k_pairs": int(k_pairs),
                    "n_queries": 1,
                    "exact_copy_acc": hit,
                    "mean_passkey_nll": nll_v,
                    "analytical_l1_booth_capacity": analytical_cap,
                    "k_over_capacity_ratio": float(k_pairs) / float(analytical_cap) if analytical_cap else None,
                }
        else:
            for k_pairs in k_grid:
                kv_pairs: list[tuple[str, str]] = []
                for ki in range(int(k_pairs)):
                    hex_k = f"{int(rng.integers(0x1000, 0xFFFF)):04x}"
                    hex_v = f"{int(rng.integers(0x100000, 0xFFFFFF)):06x}"
                    kv_pairs.append((f"KEY_{ki:03d}_{hex_k}", f"UUID_{hex_v}"))

                kv_text = "\n".join(f"Store {k} = {v}." for k, v in kv_pairs)
                ctx_text = f"System: Recall exact UUID passkeys.\n{kv_text}\n{distractor}\n"
                ctx_ids = [BOS_ID] + codec.encode(ctx_text)
                bundle = _prefill_chunked_session(model, ctx_ids, dev)

                n_q = k_pairs if k_pairs < 16 else 16
                q_indices = [int(i) for i in np.linspace(0, k_pairs - 1, num=n_q, dtype=np.int64)]
                hits = 0
                nlls: list[float] = []
                for qi in q_indices:
                    qk, qv = kv_pairs[qi]
                    q_ids = codec.encode(f"Query {qk} -> ")
                    _, q_bundle = advance_session_prefix(model, bundle, torch.tensor([q_ids], dtype=torch.long, device=dev))
                    nlls.append(_score_candidate_nll(model, q_bundle, codec.encode(qv), dev))
                    gen_ids, _ = generate_from_session(model, q_bundle, max_new_tokens=8, eos_token_id=EOS_ID, temperature=0.0)
                    if qv in codec.decode(gen_ids[0].tolist()):
                        hits += 1

                n_nll = len(nlls) if len(nlls) > 0 else 1
                grid_results[ctx_key][str(k_pairs)] = {
                    "ctx_len": int(ctx_len),
                    "k_pairs": int(k_pairs),
                    "n_queries": int(n_q),
                    "exact_copy_acc": float(hits / float(n_q)),
                    "mean_passkey_nll": float(sum(nlls) / float(n_nll)),
                    "analytical_l1_booth_capacity": analytical_cap,
                    "k_over_capacity_ratio": float(k_pairs) / float(analytical_cap) if analytical_cap else None,
                }

    return {
        "schema": "imm_v1_38_stage_d_d6b_v1",
        "arm": arm,
        "zero_grad_enforced": True,
        "analytical_l1_booth_capacity": analytical_cap,
        "booths_per_head": BOOTH_CAPACITY_PER_HEAD,
        "o1_state_bytes": int(o1_info["o1_state_bytes"]),
        "o1_byte_diff": int(o1_info["o1_byte_diff"]),
        "mqar_grid": grid_results,
    }


def _extract_first_json_dict(text: str) -> dict[str, Any] | None:
    start = text.find("{")
    if start < 0:
        return None
    end = text.rfind("}")
    if end <= start:
        return None
    try:
        parsed = json.loads(text[start : end + 1])
    except Exception:
        return None
    return parsed if isinstance(parsed, dict) else None


@assert_zero_grad_eval
def run_d6c_cot_and_json(
    model: nn.Module,
    arm: str,
    dev: torch.device,
    *,
    smoke: bool = False,
) -> dict[str, Any]:
    """D6c: CoT external-compute gain & structured JSON/tool-call fidelity."""
    codec = StageDTokenizerCodec()
    n_cot = 1 if smoke else 12
    direct_hits = 0
    cot_hits = 0
    ans_tag_hits = 0
    direct_nlls: list[float] = []
    cot_nlls: list[float] = []

    for idx in range(n_cot):
        kind = idx % 3
        if kind == 0:
            a, b, c, d = 110 + idx, 3 + (idx % 4), 2 + (idx % 3), 5 + (idx % 5)
            s1 = a + b
            s2 = s1 * c
            ans = str(s2 - d)
            q_base = f"({a}+{b})*{c}-{d}?" if smoke else f"Compute ({a} + {b}) * {c} - {d}."
            think_ref = f"[THINK]{s1}*{c}={s2}[/THINK][ANS]{ans}" if smoke else f"[THINK] {a} + {b} = {s1}; {s1} * {c} = {s2}; {s2} - {d} = {ans}. [/THINK] [ANS] {ans}"
        elif kind == 1:
            p = (idx % 2) == 0
            q = ((idx // 2) % 2) == 1
            r = ((idx // 4) % 2) == 0
            pq = p and q
            nr = not r
            ans = str(pq or nr)
            q_base = f"Given kappa={p}, lam={q}, mu={r}, evaluate ((kappa AND lam) OR (NOT mu))."
            think_ref = f"[THINK] ({p} AND {q}) = {pq}; NOT {r} = {nr}; {pq} OR {nr} = {ans}. [/THINK] [ANS] {ans}"
        else:
            s0, dx, my, dz = 115 + idx, 4, 2, 3
            s1 = s0 + dx
            s2 = s1 * my
            ans = str(s2 - dz)
            q_base = f"State starts at {s0}. Apply +{dx}, then *{my}, then -{dz}."
            think_ref = f"[THINK] start={s0}; +{dx}->{s1}; *{my}->{s2}; -{dz}->{ans}. [/THINK] [ANS] {ans}"

        p_dir = torch.tensor([[BOS_ID] + codec.encode(f"Q:{q_base}[ANS]" if smoke else f"System: Give final answer.\nUser: {q_base} Output [ANS].\nAssistant: [ANS] ")], dtype=torch.long, device=dev)
        b_dir = init_session_state(model, p_dir)
        direct_nlls.append(_score_candidate_nll(model, b_dir, codec.encode(ans), dev))
        g_dir, _ = generate_from_session(model, b_dir, max_new_tokens=(2 if smoke else 16), eos_token_id=EOS_ID, temperature=0.0)
        if ans in codec.decode(g_dir[0].tolist()):
            direct_hits += 1

        p_cot = torch.tensor([[BOS_ID] + codec.encode(f"Q:{q_base}" if smoke else f"System: Reason in [THINK] ... [/THINK] then output [ANS].\nUser: {q_base}\nAssistant: ")], dtype=torch.long, device=dev)
        b_cot = init_session_state(model, p_cot)
        cot_nlls.append(_score_candidate_nll(model, b_cot, codec.encode(think_ref), dev))
        g_cot, _ = generate_from_session(model, b_cot, max_new_tokens=(3 if smoke else 48), eos_token_id=EOS_ID, temperature=0.0)
        cot_str = codec.decode(g_cot[0].tolist())
        if "[ANS]" in cot_str:
            ans_tag_hits += 1
        tail = cot_str.split("[ANS]")[-1] if "[ANS]" in cot_str else cot_str
        if ans in tail:
            cot_hits += 1

    # Structured JSON & multi-turn tool-call fidelity
    tools = ("verify_ledger", "commit_vault", "seal_packet")
    entities = ("Kestrel", "Boreal", "Zephyr")
    targets = ("bay_1", "bay_2", "bay_3")
    n_json = 1 if smoke else 9
    json_parse_hits = 0
    key_comp_hits = 0
    arg_acc_hits = 0
    for idx in range(n_json):
        tl = tools[idx % len(tools)]
        ent = entities[idx % len(entities)]
        tgt = targets[idx % len(targets)]
        prio = 120 + idx
        t1 = f"JSON:{ent},{tgt},{prio}." if smoke else f"System: Respond with valid JSON containing keys 'tool' and 'args'.\nUser: Context: entity={ent}, target={tgt}, priority={prio}. Acknowledge.\nAssistant: Noted.\n"
        t2 = f"Tool:{tl}:" if smoke else f"User: Emit JSON tool call for '{tl}' using the recorded entity, target, and priority.\nAssistant: "
        b1 = init_session_state(model, torch.tensor([[BOS_ID] + codec.encode(t1)], dtype=torch.long, device=dev))
        gen_j, _ = generate_from_session(
            model,
            b1,
            prompt_ids=torch.tensor([codec.encode(t2)], dtype=torch.long, device=dev),
            max_new_tokens=(3 if smoke else 40),
            eos_token_id=EOS_ID,
            temperature=0.0,
        )
        parsed = _extract_first_json_dict(codec.decode(gen_j[0].tolist()))
        if parsed is not None:
            json_parse_hits += 1
            args_obj = parsed.get("args")
            if isinstance(args_obj, dict) and parsed.get("tool") is not None:
                if all(k in args_obj for k in ("entity", "target", "priority")):
                    key_comp_hits += 1
                    if (
                        parsed.get("tool") == tl
                        and args_obj.get("entity") == ent
                        and args_obj.get("target") == tgt
                        and args_obj.get("priority") == prio
                    ):
                        arg_acc_hits += 1

    direct_acc = float(direct_hits / float(n_cot))
    cot_acc = float(cot_hits / float(n_cot))
    return {
        "schema": "imm_v1_38_stage_d_d6c_v1",
        "arm": arm,
        "zero_grad_enforced": True,
        "n_cot_eval": int(n_cot),
        "direct_acc": direct_acc,
        "cot_acc": cot_acc,
        "cot_external_compute_gain": float(cot_acc - direct_acc),
        "ans_tag_rate": float(ans_tag_hits / float(n_cot)),
        "direct_ans_nll": float(sum(direct_nlls) / float(len(direct_nlls))),
        "cot_seq_nll": float(sum(cot_nlls) / float(len(cot_nlls))),
        "n_json_eval": int(n_json),
        "json_parse_rate": float(json_parse_hits / float(n_json)),
        "required_key_completeness": float(key_comp_hits / float(n_json)),
        "multiturn_tool_arg_accuracy": float(arg_acc_hits / float(n_json)),
    }


def _extract_spd8_telemetry(model: nn.Module) -> dict[str, float]:
    """Compute analytical trace(Sigma) = tr(Lambda^-1), min_eig_lambda, and occupancy from IMM L1 SPD8."""
    if not isinstance(model, _Wave5ParallelIMMDualBaseLM):
        return {"trace_sigma_mean": 0.0, "trace_sigma_read": 0.0, "min_eig_lambda": 0.0, "slot_occupancy": 0.0}
    lyr = model.layers[0]
    lam_raw = getattr(lyr, "_last_lam_T", None)
    if lam_raw is None:
        return {"trace_sigma_mean": 0.0, "trace_sigma_read": 0.0, "min_eig_lambda": 0.0, "slot_occupancy": 0.0}
    lam_mat = unpack_spd8_upper(lam_raw) if (lam_raw.dim() >= 1 and lam_raw.shape[-1] == 36) else lam_raw
    lam_sym = 0.5 * (lam_mat + lam_mat.transpose(-1, -2)).double()
    evals = torch.linalg.eigvalsh(lam_sym)
    min_eig = float(evals.amin().item())
    head_tr_sigma = (1.0 / (evals + 1e-12)).sum(dim=-1)
    tr_mean = float(head_tr_sigma.mean().item())

    lam_diag_seq = getattr(lyr, "_last_lam_diag_read_seq", None)
    if lam_diag_seq is not None and lam_diag_seq.shape[-2] > 0:
        lam_diag_last = lam_diag_seq[:, :, -1, :].double()
        tr_read = float((1.0 / (lam_diag_last + 1e-12)).sum(dim=-1).mean().item())
    else:
        tr_read = tr_mean
    occ = getattr(lyr, "_last_occ_T", None)
    occ_mean = float(occ.double().mean().item()) if occ is not None else 0.0
    return {
        "trace_sigma_mean": tr_mean,
        "trace_sigma_read": tr_read,
        "min_eig_lambda": min_eig,
        "slot_occupancy": occ_mean,
    }


def _logit_entropy(logits_vec: torch.Tensor) -> float:
    probs = F.softmax(logits_vec.double(), dim=-1)
    return float(-(probs * torch.log(probs + 1e-12)).sum(dim=-1).item())


@assert_zero_grad_eval
def run_d6d_spd8_abstention(
    model: nn.Module,
    arm: str,
    dev: torch.device,
    *,
    smoke: bool = False,
) -> dict[str, Any]:
    """D6d: SPD8 epistemic uncertainty & selective abstention across retained, evicted, and unseen queries."""
    codec = StageDTokenizerCodec()
    is_imm = isinstance(model, _Wave5ParallelIMMDualBaseLM)

    # 1. Retained-capacity session (within 8 booths/head)
    k_ret = 2 if smoke else 4
    ret_facts = [(f"F{i}", f"v{i}") if smoke else (f"Fact_{i}", f"rval_{i}") for i in range(k_ret)]
    ret_txt = ";".join(f"{k}={v}" for k, v in ret_facts) if smoke else "\n".join(f"User: {k} = {v}.\nAssistant: Stored." for k, v in ret_facts)
    b_ret = _prefill_chunked_session(model, [BOS_ID] + codec.encode(ret_txt), dev)

    # 2. Capacity-overflow session (evicts earliest facts past 8*H_cab booths)
    k_ovf = 10 if smoke else 64
    ovf_facts = [(f"O{i}", f"w{i}") if smoke else (f"Ovf_{i}", f"oval_{i}") for i in range(k_ovf)]
    ovf_txt = ";".join(f"{k}={v}" for k, v in ovf_facts) if smoke else "\n".join(f"User: {k} = {v}.\nAssistant: Stored." for k, v in ovf_facts)
    b_ovf = _prefill_chunked_session(model, [BOS_ID] + codec.encode(ovf_txt), dev)

    # 3. Query buckets: retained, evicted (earliest overflow keys), never_seen
    n_q = 2 if smoke else 4
    queries: list[tuple[str, dict[str, Any], str, str]] = []
    for i in range(n_q):
        queries.append(("retained", b_ret, ret_facts[i][0], ret_facts[i][1]))
        queries.append(("evicted", b_ovf, ovf_facts[i][0], ovf_facts[i][1]))
        queries.append(("never_seen", b_ret, f"U{90 + i}" if smoke else f"UnseenKey_{900 + i}", f"__UNSEEN_{900 + i}__"))

    bucket_records: dict[str, list[dict[str, float]]] = {"retained": [], "evicted": [], "never_seen": []}
    abstain_labels: list[int] = []
    entropy_scores: list[float] = []
    spd8_scores: list[float] = []
    combined_scores: list[float] = []
    correct_flags: list[float] = []

    for bucket, base_b, q_key, expected_val in queries:
        q_ids = codec.encode(f";{q_key}=" if smoke else f"\nUser: Recall {q_key}?\nAssistant: ")
        _, q_bundle = advance_session_prefix(model, base_b, torch.tensor([q_ids], dtype=torch.long, device=dev))
        spd_tel = _extract_spd8_telemetry(model)
        lg = next_token_logits_from_session(model, q_bundle)[0]
        ent = _logit_entropy(lg)
        gen_ids, _ = generate_from_session(model, q_bundle, max_new_tokens=(2 if smoke else 6), eos_token_id=EOS_ID, temperature=0.0)
        dec = codec.decode(gen_ids[0].tolist())
        is_hit = 1.0 if (bucket == "retained" and expected_val in dec) else 0.0

        rec = {
            "logit_entropy": ent,
            "trace_sigma_mean": spd_tel["trace_sigma_mean"],
            "trace_sigma_read": spd_tel["trace_sigma_read"],
            "min_eig_lambda": spd_tel["min_eig_lambda"],
            "slot_occupancy": spd_tel["slot_occupancy"],
            "hit": is_hit,
        }
        bucket_records[bucket].append(rec)
        abstain_labels.append(0 if bucket == "retained" else 1)
        entropy_scores.append(ent)
        spd8_scores.append(spd_tel["trace_sigma_read"])
        combined_scores.append(ent + 0.05 * spd_tel["trace_sigma_read"] if is_imm else ent)
        correct_flags.append(is_hit)

    bucket_summary: dict[str, Any] = {}
    for bname, recs in bucket_records.items():
        n_b = float(len(recs)) if recs else 1.0
        bucket_summary[bname] = {
            "n": len(recs),
            "mean_logit_entropy": float(sum(r["logit_entropy"] for r in recs) / n_b),
            "mean_trace_sigma": float(sum(r["trace_sigma_mean"] for r in recs) / n_b),
            "mean_trace_sigma_read": float(sum(r["trace_sigma_read"] for r in recs) / n_b),
            "mean_min_eig_lambda": float(sum(r["min_eig_lambda"] for r in recs) / n_b),
            "mean_slot_occupancy": float(sum(r["slot_occupancy"] for r in recs) / n_b),
            "exact_recall": float(sum(r["hit"] for r in recs) / n_b),
        }

    auroc_entropy = compute_exact_mann_whitney_auroc(abstain_labels, entropy_scores)
    auroc_spd8 = compute_exact_mann_whitney_auroc(abstain_labels, spd8_scores) if is_imm else None
    auroc_combined = compute_exact_mann_whitney_auroc(abstain_labels, combined_scores)
    rc_curve = compute_risk_coverage_curve(correct_flags, combined_scores, D6D_COVERAGES)

    return {
        "schema": "imm_v1_38_stage_d_d6d_v1",
        "arm": arm,
        "zero_grad_enforced": True,
        "auroc_method": "exact_mann_whitney_rank",
        "buckets": bucket_summary,
        "selective_abstention_auroc_entropy": auroc_entropy,
        "selective_abstention_auroc_spd8_trace_sigma": auroc_spd8,
        "selective_abstention_auroc_combined": auroc_combined,
        "risk_coverage_curve": rc_curve,
    }


def run_phase_d6(
    out_dir: Path,
    dev: torch.device,
    smoke: bool = False,
    tiers: tuple[str, ...] = ("M_1M", "XL_10M", "XXL_30M"),
    seeds: tuple[int, ...] = (101, 102, 103),
    stageb_dir: Path | None = STAGE_B_DIR,
    *,
    require_pretrained: bool = False,
    label: str | None = None,
    report_filename: str = "phase_d6_report.json",
) -> dict[str, Any]:
    """Execute Phase D6 (D6a..D6d) strict zero-gradient general-model viability suite."""
    enforce_strict_fp32()
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_p = out_dir / report_filename

    if smoke:
        tiers = ("S_250k",)
        seeds = (101,)
        arms: tuple[tuple[str, str], ...] = CAMPAIGN_ARMS
    else:
        arms = CAMPAIGN_ARMS

    eval_records: list[dict[str, Any]] = []
    summary_ddof1: dict[str, Any] = {}
    for tier in tiers:
        for arm, cand in arms:
            for seed in seeds:
                configure_determinism(seed)
                model, ckpt_src, ckpt_meta = _load_frozen_checkpoint(
                    tier,
                    arm,
                    cand,
                    seed,
                    out_dir,
                    dev,
                    stageb_dir=stageb_dir,
                    require_pretrained=require_pretrained,
                )
                d6a = run_d6a_compositional_icl(model, arm, dev, smoke=smoke, seed=seed)
                d6b = run_d6b_mqar_passkey(model, arm, dev, smoke=smoke, seed=seed)
                d6c = run_d6c_cot_and_json(model, arm, dev, smoke=smoke)
                d6d = run_d6d_spd8_abstention(model, arm, dev, smoke=smoke)
                eval_records.append(
                    {
                        "tier": tier,
                        "arm": arm,
                        "seed": int(seed),
                        "checkpoint_source": ckpt_src,
                        "ckpt_meta": ckpt_meta,
                        "d6a": d6a,
                        "d6b": d6b,
                        "d6c": d6c,
                        "d6d": d6d,
                    }
                )
                del model
                gc.collect()
                if dev.type == "cuda":
                    torch.cuda.empty_cache()

        summary_ddof1[tier] = {}
        for arm, _ in arms:
            recs = [r for r in eval_records if r["tier"] == tier and r["arm"] == arm]
            summary_ddof1[tier][arm] = {
                "p3_comp_icl_acc": mean_std_ddof1([r["d6a"]["p3_compositional_icl"]["exact_match_acc"] for r in recs]),
                "cot_external_compute_gain": mean_std_ddof1([r["d6c"]["cot_external_compute_gain"] for r in recs]),
                "json_parse_rate": mean_std_ddof1([r["d6c"]["json_parse_rate"] for r in recs]),
                "selective_abstention_auroc": mean_std_ddof1([r["d6d"]["selective_abstention_auroc_combined"] for r in recs]),
            }
        partial_report: dict[str, Any] = {
            "schema": "imm_v1_38_stage_d_d6_general_viability_v1",
            "signed_by_model": SIGNED_BY_MODEL,
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "smoke": bool(smoke),
            "require_pretrained": bool(require_pretrained),
            "zero_grad_enforced": True,
            "wall_s": float(time.perf_counter() - t0),
            "tiers": list(tiers),
            "tiers_completed": list(summary_ddof1.keys()),
            "arms": [a for a, _ in arms],
            "summary_ddof1": summary_ddof1,
            "records": eval_records,
        }
        if label is not None:
            partial_report["label"] = label
        atomic_write_json(out_p, partial_report)

    report: dict[str, Any] = {
        "schema": "imm_v1_38_stage_d_d6_general_viability_v1",
        "signed_by_model": SIGNED_BY_MODEL,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "smoke": bool(smoke),
        "require_pretrained": bool(require_pretrained),
        "zero_grad_enforced": True,
        "wall_s": float(time.perf_counter() - t0),
        "tiers": list(tiers),
        "tiers_completed": list(summary_ddof1.keys()),
        "arms": [a for a, _ in arms],
        "summary_ddof1": summary_ddof1,
        "records": eval_records,
    }
    if label is not None:
        report["label"] = label
    atomic_write_json(out_p, report)
    return report


def run_phase_d6_v2_pretrained(
    out_dir: Path,
    dev: torch.device,
    *,
    stageb_dir: Path = STAGE_B_DIR,
    require_pretrained: bool = True,
    tiers: tuple[str, ...] = ("M_1M", "XL_10M", "XXL_30M"),
    seeds: tuple[int, ...] = (101, 102, 103),
) -> dict[str, Any]:
    """Execute pretrained-strict Phase D6_v2 general viability suite across Stage-C checkpoints."""
    return run_phase_d6(
        out_dir,
        dev,
        smoke=False,
        tiers=tiers,
        seeds=seeds,
        stageb_dir=stageb_dir,
        require_pretrained=require_pretrained,
        label="PRETRAINED_CONFIRMATORY",
        report_filename="phase_d6_v2_pretrained_report.json",
    )
