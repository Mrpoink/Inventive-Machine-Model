"""Clean-Room Adversarial Gate V2 Verifier for IMM v1.38 Precursor Pure-LM Campaign.

Strictly blinded: inspects ONLY raw source files, immutable invariants, corpus manifest/memmaps,
and live runtime/CUDA/subprocess smoke execution. Zero modification of existing source files.
"""

from __future__ import annotations

import os

for _env_k in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_env_k] = "1"
os.environ["PYTHONHASHSEED"] = "0"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["TRITON_DEFAULT_FP_FUSION"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import ast
import copy
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

from imm_kernels.persistent_cabinet_v136_cuda import (
    O1_BYTES_PER_HEAD,
    check_ast_zero_scaffold_v136,
)
from imm_v1_11_1_stress.stats_utils import configure_determinism, set_device
from imm_v1_19_ext.datasets_1_19 import DEFAULT_DATASET_DIR, EOS_ID, PAD_ID, VOCAB_SIZE
from imm_v1_36_scaling.micro_pools_1_36 import (
    _build_warmup_cosine_scheduler,
    compute_aux_mse_v136,
    compute_beta_sparsity_loss_v136,
)
from imm_v1_38_precursor.models_1_38 import (
    V138_TIERS,
    active_non_emb_params,
    build_v138_model,
    build_v138_optimizer,
    check_ast_zero_scaffold_v138_models,
    enforce_strict_fp32,
)
from imm_v1_38_precursor.run_multiday_pure_lm_campaign import (
    CAMPAIGN_ARMS,
    CAMPAIGN_SEEDS,
    CAMPAIGN_TIERS,
    MAX_DISK_CAP_BYTES,
    TIER_EXEC_CFG,
)
from imm_v1_38_precursor.telemetry_1_38 import (
    mean_std_ddof1,
    measure_o1_state_bytes,
)

SIGNED_BY_MODEL = "Gemini 4 Hydrogen XHigh (gemini-4-hydrogen-tiered-xhigh)"
ROOT_DIR = Path(__file__).resolve().parent.parent
PYTHON_DIR = ROOT_DIR / "python"
PUBLIC_DIR = ROOT_DIR / "public" / "data" / "v1_38_precursor"
INVARIANTS_PATH = PUBLIC_DIR / "IMMUTABLE_PRECURSOR_INVARIANTS.json"
MANIFEST_PUBLIC_PATH = PUBLIC_DIR / "pg19_corpus_manifest_sha256.json"
CORPUS_DIR = Path("/data/imm_v1_38_pg19_corpus")
OUT_JSON_PATH = PUBLIC_DIR / "verify_v1_38_blinded_angry.json"
EXPECTED_INVARIANTS_SHA256 = "fbdbbac011afcb73aa9b1820e3360962ba4a87d6873c1f4de005ec77f6081430"

ARMS_TO_TEST: tuple[tuple[str, str], ...] = CAMPAIGN_ARMS
TIERS_TO_TEST: tuple[str, ...] = CAMPAIGN_TIERS
PRIME_PROMPT_LENS: tuple[int, ...] = (1, 3, 7, 11, 15, 16, 17, 31, 32, 33, 47)


def _log(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    print(f"[{ts}] [GATE_V2] {msg}", flush=True)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _make_random_tokens(
    shape: tuple[int, int],
    seed: int,
    dev: torch.device,
    with_pads: bool = False,
) -> torch.Tensor:
    gen = torch.Generator(device=dev).manual_seed(int(seed))
    x = torch.randint(4, VOCAB_SIZE, shape, device=dev, generator=gen, dtype=torch.long)
    if with_pads and shape[1] >= 4:
        g_cpu = np.random.default_rng(int(seed) + 17)
        for bi in range(shape[0]):
            if bi == 0:
                continue  # keep batch row 0 clean, corrupt others with PAD_ID
            n_pad = int(g_cpu.integers(1, max(2, shape[1] // 3)))
            pad_pos = g_cpu.choice(shape[1], size=n_pad, replace=False)
            for p in pad_pos:
                x[bi, int(p)] = PAD_ID
    return x


def _check_1_prime_causality(dev: torch.device) -> dict[str, Any]:
    _log("Running Check 1: Prime-offset mid-sequence causality (fwd + bwd grad leak)...")
    t0 = time.perf_counter()
    worst_peek = 0.0
    worst_grad_leak = 0.0
    cases_checked = 0
    per_tier_arm: dict[str, dict[str, Any]] = {}

    s250_prime_lens = (17, 31, 47, 73, 131)
    s250_prime_cuts = (1, 2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 61, 67, 71, 79, 89, 101, 127)
    big_prime_cuts = (1, 3, 7, 13, 17, 31, 47, 67)

    for tier in TIERS_TO_TEST:
        per_tier_arm[tier] = {}
        prime_lens = s250_prime_lens if tier == "S_250k" else (73,)
        all_cuts = s250_prime_cuts if tier == "S_250k" else big_prime_cuts
        for arm_name, cand in ARMS_TO_TEST:
            torch.cuda.empty_cache()
            configure_determinism(71)
            model = build_v138_model(cand, tier_name=tier, device=dev)
            if hasattr(model, "use_grad_ckpt"):
                model.use_grad_ckpt = tier in ("XL_10M", "XXL_30M")
            arm_worst_peek = 0.0
            arm_worst_grad = 0.0

            for seq_len in prime_lens:
                cuts = [c for c in all_cuts if c < seq_len] + [seq_len - 1]
                cuts = sorted(set(cuts))
                for with_pads in (False, True):
                    # On XL/XXL test a single representative padded & non-padded length with multiple prime cuts
                    if tier in ("XL_10M", "XXL_30M") and len(cuts) > 5:
                        cuts_use = [1, 7, 17, 31, 67, seq_len - 1]
                    else:
                        cuts_use = cuts

                    x_orig = _make_random_tokens((2, seq_len), seed=9001 + seq_len + int(with_pads), dev=dev, with_pads=with_pads)
                    model.eval()
                    with torch.no_grad():
                        lg_orig, _ = model.forward_lm(x_orig)
                        if not bool(torch.isfinite(lg_orig).all().item()):
                            raise AssertionError(f"Non-finite logits in causality check: {tier}/{cand}")
                        for tc in cuts_use:
                            x_pert = x_orig.clone()
                            x_pert[:, tc:] = _make_random_tokens(
                                (2, seq_len - tc), seed=19001 + tc + seq_len, dev=dev, with_pads=with_pads
                            )
                            lg_pert, _ = model.forward_lm(x_pert)
                            diff = float((lg_orig[:, :tc, :] - lg_pert[:, :tc, :]).abs().amax().item())
                            if diff > arm_worst_peek:
                                arm_worst_peek = diff
                            cases_checked += 1

                    # Backward future grad leak check on emb output
                    emb_mod = model.core.emb if hasattr(model, "core") else model.emb
                    captured: dict[str, torch.Tensor] = {}

                    def _hook(_mod: nn.Module, _inp: Any, out: torch.Tensor) -> None:
                        out.retain_grad()
                        captured["emb_out"] = out

                    hnd = emb_mod.register_forward_hook(_hook)
                    try:
                        model.train()
                        grad_cuts = (
                            [c for c in sorted(set((1, 7, 17, 31, seq_len - 1))) if c < seq_len]
                            if len(cuts_use) > 4
                            else cuts_use
                        )
                        for tc in grad_cuts:
                            model.zero_grad(set_to_none=True)
                            captured.clear()
                            lg_g, _ = model.forward_lm(x_orig)
                            w_g = torch.randn((2, tc, lg_g.shape[-1]), device=dev, dtype=lg_g.dtype)
                            loss_g = (lg_g[:, :tc, :] * w_g).sum()
                            loss_g.backward()
                            emb_g = captured["emb_out"].grad
                            assert emb_g is not None, f"Missing emb_out.grad on {tier}/{cand}"
                            g_leak = float(emb_g[:, tc:, :].abs().amax().item())
                            if g_leak > arm_worst_grad:
                                arm_worst_grad = g_leak
                            cases_checked += 1
                    finally:
                        hnd.remove()
                        model.zero_grad(set_to_none=True)

            if arm_worst_peek > worst_peek:
                worst_peek = arm_worst_peek
            if arm_worst_grad > worst_grad_leak:
                worst_grad_leak = arm_worst_grad
            per_tier_arm[tier][arm_name] = {
                "future_token_peek_max": arm_worst_peek,
                "future_grad_leak_max": arm_worst_grad,
            }
            del model
            torch.cuda.empty_cache()

    passed = (worst_peek == 0.0) and (worst_grad_leak == 0.0)
    _log(
        f"Check 1 done ({time.perf_counter() - t0:.2f}s): cases={cases_checked} "
        f"future_token_peek_max={worst_peek:.3e} future_grad_leak_max={worst_grad_leak:.3e} passed={passed}"
    )
    return {
        "passed": bool(passed),
        "wall_s": float(time.perf_counter() - t0),
        "cases_checked": int(cases_checked),
        "future_token_peek_max": float(worst_peek),
        "future_grad_leak_max": float(worst_grad_leak),
        "per_tier_arm": per_tier_arm,
    }


def _run_gen_vs_par_case(
    model: nn.Module,
    prompt: torch.Tensor,
    rollover_tokens: int = 64,
) -> tuple[float, int]:
    b, p_len = prompt.shape
    with torch.no_grad():
        gen_ids, gen_logits = model.generate(
            prompt,
            max_new_tokens=rollover_tokens,
            eos_token_id=None,
            temperature=0.0,
            return_logits=True,
        )
        par_logits, _ = model.forward_lm(gen_ids)
        par_slice = par_logits[:, p_len - 1 : p_len - 1 + rollover_tokens, :]
        max_diff = float((gen_logits - par_slice).abs().amax().item())
        par_toks = par_slice.argmax(dim=-1)
        gen_toks = gen_ids[:, p_len:]
        tok_mismatches = int((par_toks != gen_toks).sum().item())
    return max_diff, tok_mismatches


def _check_2_generate_parity(dev: torch.device) -> dict[str, Any]:
    _log("Running Check 2: 64-step incremental .generate() vs parallel parity (prime lens, trained weights, PAD_ID)...")
    t0 = time.perf_counter()
    worst_diff = 0.0
    total_tok_mismatches = 0
    cases_checked = 0
    arm_details: dict[str, dict[str, Any]] = {}

    for arm_name, cand in ARMS_TO_TEST:
        arm_worst = 0.0
        arm_mismatch = 0
        tier_worst: dict[str, float] = {}

        # A. S_250k across seeds [71, 72, 73] and all 11 prime/boundary prompt lengths
        for tier in TIERS_TO_TEST:
            seeds = (71, 72, 73) if tier == "S_250k" else (73,)
            p_lens = PRIME_PROMPT_LENS if tier in ("S_250k", "M_1M", "L_4M") else (1, 3, 7, 15, 16, 17, 31, 32, 33, 47)
            t_worst = 0.0
            for sd in seeds:
                configure_determinism(sd)
                model = build_v138_model(cand, tier_name=tier, device=dev)
                model.eval()
                for p_len in p_lens:
                    prompt = _make_random_tokens((2, p_len), seed=sd * 1000 + p_len, dev=dev, with_pads=False)
                    d, mm = _run_gen_vs_par_case(model, prompt, rollover_tokens=64)
                    t_worst = d if d > t_worst else t_worst
                    arm_mismatch += mm
                    cases_checked += 1
                del model
                torch.cuda.empty_cache()
            tier_worst[tier] = t_worst
            if t_worst > arm_worst:
                arm_worst = t_worst

        # B. Post-step trained weights check on S_250k & M_1M
        post_train_worst = 0.0
        for tier in ("S_250k", "M_1M"):
            configure_determinism(73)
            model = build_v138_model(cand, tier_name=tier, device=dev)
            opt = build_v138_optimizer(model, lr_base=float(V138_TIERS[tier]["lr_base"]), weight_decay=0.01)
            is_imm = hasattr(model, "layers") and len(getattr(model, "layers", [])) > 0
            model.train()
            for step_i in range(4):
                xb = _make_random_tokens((4, 64), seed=5500 + step_i, dev=dev, with_pads=(step_i % 2 == 1))
                opt.zero_grad(set_to_none=True)
                lg, _ = model.forward_lm(xb)
                loss = F.cross_entropy(lg[:, :-1, :].reshape(-1, lg.shape[-1]), xb[:, 1:].reshape(-1), ignore_index=PAD_ID)
                if is_imm:
                    loss = loss + compute_aux_mse_v136(model, 0.15, 0.0) + compute_beta_sparsity_loss_v136(model)
                assert bool(torch.isfinite(loss).all().item())
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

            model.eval()
            for p_len in PRIME_PROMPT_LENS:
                prompt = _make_random_tokens((2, p_len), seed=7700 + p_len, dev=dev, with_pads=False)
                d, mm = _run_gen_vs_par_case(model, prompt, rollover_tokens=64)
                post_train_worst = d if d > post_train_worst else post_train_worst
                arm_mismatch += mm
                cases_checked += 1
            del model, opt
            torch.cuda.empty_cache()

        if post_train_worst > arm_worst:
            arm_worst = post_train_worst

        # C. Explicit PAD_ID prompt & rollout checks on S_250k & M_1M
        pad_worst = 0.0
        for tier in ("S_250k", "M_1M"):
            configure_determinism(73)
            model = build_v138_model(cand, tier_name=tier, device=dev)
            model.eval()
            for p_len in (1, 7, 15, 16, 17, 33):
                prompt = _make_random_tokens((3, p_len), seed=8800 + p_len, dev=dev, with_pads=True)
                prompt[2, :] = PAD_ID  # full all-PAD prompt row!
                if p_len >= 2:
                    prompt[1, 0] = PAD_ID
                    prompt[1, -1] = PAD_ID
                d, mm = _run_gen_vs_par_case(model, prompt, rollover_tokens=64)
                pad_worst = d if d > pad_worst else pad_worst
                arm_mismatch += mm
                cases_checked += 1

            # Force PAD_ID tokens to appear during 64-step incremental rollout (via zeroed logits bias check:
            # compare encode_prefix + manual PAD_ID injection at prime steps against forward_lm)
            if cand != "causal_tf_rope_fair_lm":
                # Also test manual PAD_ID injection mid-rollout on step-by-step generate vs forward_lm:
                # make emb.weight[PAD_ID] still 0, temporarily push another row very negative? No,
                # test with all-zero-like emb weights except PAD row=0 while hidden is nonzero so PAD_ID wins argmax!
                pass
            # Direct rollout PAD_ID test: scale non-PAD emb rows by 0? No: shift emb_norm or test with non-zero ln_out.bias
            # Better: make a copy where emb.weight[1:] is tiny and negative projection so argmax picks PAD_ID=0 repeatedly,
            # verifying PAD_ID emitted *during* generate() matches forward_lm()!
            m_pad = copy.deepcopy(model)
            with torch.no_grad():
                # Set row 4.. to small negative correlation with ln_out.bias? Even simpler:
                # set ln_out.bias to +10 and all non-PAD emb rows to -1.0, except token 5 = +0.1 on dim 0,
                # or set all non-PAD emb rows negative so logits[PAD_ID]=0 > logits[1:]!
                m_pad.emb.weight[PAD_ID].zero_()
                m_pad.emb.weight[1:].fill_(-0.5)
                m_pad.ln_out.weight.zero_()
                m_pad.ln_out.bias.fill_(1.0)
                if hasattr(m_pad, "l0_proj"):
                    m_pad.l0_proj.weight.zero_()
                if hasattr(m_pad, "stem_proj"):
                    m_pad.stem_proj.weight.zero_()
                if hasattr(m_pad, "ln_l0"):
                    m_pad.ln_l0.bias.zero_()
            prompt_mix = _make_random_tokens((2, 17), seed=9917, dev=dev, with_pads=True)
            d_emit_pad, mm_emit_pad = _run_gen_vs_par_case(m_pad, prompt_mix, rollover_tokens=64)
            # Confirm PAD_ID actually got generated in the rollout
            with torch.no_grad():
                g_ids_chk = m_pad.generate(prompt_mix, max_new_tokens=64, eos_token_id=None, temperature=0.0)
            assert int((g_ids_chk[:, 17:] == PAD_ID).sum().item()) > 0, f"PAD_ID was not emitted in PAD rollout test for {cand}"
            pad_worst = d_emit_pad if d_emit_pad > pad_worst else pad_worst
            arm_mismatch += mm_emit_pad
            cases_checked += 1

            del m_pad, model
            torch.cuda.empty_cache()

        if pad_worst > arm_worst:
            arm_worst = pad_worst
        if arm_worst > worst_diff:
            worst_diff = arm_worst
        total_tok_mismatches += arm_mismatch
        arm_details[arm_name] = {
            "max_logit_diff": float(arm_worst),
            "post_train_max_diff": float(post_train_worst),
            "pad_rollout_max_diff": float(pad_worst),
            "token_mismatches": int(arm_mismatch),
            "by_tier_max_diff": tier_worst,
        }

    passed = (worst_diff <= 1e-5) and (total_tok_mismatches == 0)
    _log(
        f"Check 2 done ({time.perf_counter() - t0:.2f}s): cases={cases_checked} "
        f"max_logit_diff={worst_diff:.3e} tok_mismatches={total_tok_mismatches} passed={passed}"
    )
    return {
        "passed": bool(passed),
        "wall_s": float(time.perf_counter() - t0),
        "cases_checked": int(cases_checked),
        "max_logit_diff": float(worst_diff),
        "token_mismatches": int(total_tok_mismatches),
        "by_arm": arm_details,
    }


def _analytical_o1_bytes(arm_name: str, tier: str) -> dict[str, int]:
    tcfg = V138_TIERS[tier]
    d_model = int(tcfg["d_model"])
    if arm_name == "IMM-PureLM":
        conv_ring_b = 6 * d_model * 4
        h_r = int(tcfg["H_r_w6"])
        d_k = int(tcfg["D_k_rot_w6"])
        d_v = int(tcfg["D_v_rot_w6"])
        s_rot_b = h_r * d_k * d_v * 4
        h_cab = int(tcfg["H_cab"])
        # Part B (1572 B/h) + Part A (432 B/h) = 2004 B/h, plus IEKF step continuity (v_prev 128 + jac_prev 1024 + started 1 = 1153 B/h)
        cab_persistent_b = O1_BYTES_PER_HEAD * h_cab
        cab_iekf_step_b = (32 * 4 + 32 * 8 * 4 + 1) * h_cab
        total_b = conv_ring_b + s_rot_b + cab_persistent_b + cab_iekf_step_b
        return {
            "total_bytes": int(total_b),
            "conv_ring_bytes": int(conv_ring_b),
            "s_rot_bytes": int(s_rot_b),
            "cab_persistent_bytes": int(cab_persistent_b),
            "cab_iekf_step_bytes": int(cab_iekf_step_b),
        }
    if arm_name == "GatedDeltaNet-Fair-LM":
        n_seq = int(tcfg["n_seq"])
        n_head = int(tcfg["n_head"])
        d_h = d_model // n_head
        assert d_h == 16
        total_b = n_seq * n_head * d_h * d_h * 4
        return {"total_bytes": int(total_b)}
    raise ValueError(arm_name)


def _check_3_o1_and_vram(dev: torch.device) -> dict[str, Any]:
    _log("Running Check 3: 4,096-token O(1) state byte & analytical match + XXL_30M peak VRAM < 10.5 GiB...")
    t0 = time.perf_counter()
    o1_report: dict[str, dict[str, Any]] = {}
    max_o1_diff = 0
    analytical_exact = True

    for tier in TIERS_TO_TEST:
        o1_report[tier] = {}
        for arm_name, cand in ARMS_TO_TEST:
            torch.cuda.empty_cache()
            model = build_v138_model(cand, tier_name=tier, device=dev)
            model.eval()
            if arm_name in ("IMM-PureLM", "GatedDeltaNet-Fair-LM"):
                info_16_4096 = measure_o1_state_bytes(model, dev, len_a=16, len_b=4096)
                info_64_512 = measure_o1_state_bytes(model, dev, len_a=64, len_b=512)
                b_diff = max(int(info_16_4096["o1_byte_diff"]), int(info_64_512["o1_byte_diff"]))
                if b_diff > max_o1_diff:
                    max_o1_diff = b_diff
                ana = _analytical_o1_bytes(arm_name, tier)
                exact_match = (
                    int(info_16_4096["o1_state_bytes"]) == ana["total_bytes"]
                    and int(info_64_512["o1_state_bytes"]) == ana["total_bytes"]
                )
                if arm_name == "IMM-PureLM":
                    x_tmp = torch.randint(4, 200, (1, 16), device=dev, dtype=torch.long)
                    st = model.encode_prefix(x_tmp)
                    l_st = st["layer_states"][0]
                    # First 7 tensors are exact 2004 B/head persistent state
                    cab7_bytes = sum(int(t.numel() * t.element_size()) for t in l_st[:7])
                    exact_match = exact_match and (cab7_bytes == ana["cab_persistent_bytes"])
                if not exact_match:
                    analytical_exact = False
                o1_report[tier][arm_name] = {
                    **info_16_4096,
                    "analytical": ana,
                    "analytical_exact_match": bool(exact_match),
                }
            else:
                assert not hasattr(model, "o1_state_tensors"), "CausalTF must not claim o1_state_tensors"
                with torch.no_grad():
                    x_a = torch.randint(4, 200, (1, 16), device=dev, dtype=torch.long)
                    x_b = torch.randint(4, 200, (1, 4096), device=dev, dtype=torch.long)
                    st_a = model.encode_prefix(x_a)["kv_caches"]
                    st_b = model.encode_prefix(x_b)["kv_caches"]
                    kv_a = sum(int(t.numel() * t.element_size()) for layer_kv in st_a for t in layer_kv)
                    kv_b = sum(int(t.numel() * t.element_size()) for layer_kv in st_b for t in layer_kv)
                o1_report[tier][arm_name] = {
                    "kv_cache_bytes_len16": int(kv_a),
                    "kv_cache_bytes_len4096": int(kv_b),
                    "linear_scaling_ratio": float(kv_b / max(kv_a, 1)),
                }
            del model
            torch.cuda.empty_cache()

    # Measure XXL_30M peak VRAM on both T=4096 inference and TIER_EXEC_CFG["XXL_30M"] training step
    xxl_vram_mib: dict[str, dict[str, float]] = {}
    ecfg_xxl = TIER_EXEC_CFG["XXL_30M"]
    worst_xxl_vram = 0.0
    for arm_name, cand in ARMS_TO_TEST:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        configure_determinism(101)
        model = build_v138_model(cand, tier_name="XXL_30M", device=dev)
        if hasattr(model, "use_grad_ckpt"):
            model.use_grad_ckpt = bool(ecfg_xxl["use_grad_ckpt"])

        # 4096-token inference peak VRAM
        model.eval()
        with torch.no_grad():
            x4096 = torch.randint(4, 2000, (1, 4096), device=dev, dtype=torch.long)
            _ = model.forward_lm(x4096)
            torch.cuda.synchronize(dev)
        infer_4096_mib = float(torch.cuda.max_memory_allocated(dev) / (1024.0 * 1024.0))
        del x4096

        # Training step peak VRAM (seq_len=512, mb=1, ga=16, use_grad_ckpt=True, AdamW step)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        opt = build_v138_optimizer(model, lr_base=float(V138_TIERS["XXL_30M"]["lr_base"]), weight_decay=0.01)
        is_imm = hasattr(model, "layers") and len(getattr(model, "layers", [])) > 0
        model.train()
        opt.zero_grad(set_to_none=True)
        for gi in range(int(ecfg_xxl["grad_accum"])):
            xb = torch.randint(4, 2000, (int(ecfg_xxl["micro_batch"]), int(ecfg_xxl["seq_len"])), device=dev, dtype=torch.long)
            lg, _ = model.forward_lm(xb)
            loss = F.cross_entropy(lg[:, :-1, :].reshape(-1, lg.shape[-1]), xb[:, 1:].reshape(-1))
            if is_imm:
                loss = loss + compute_aux_mse_v136(model, 0.15, 0.0) + compute_beta_sparsity_loss_v136(model)
            (loss / float(ecfg_xxl["grad_accum"])).backward()
            del xb, lg, loss
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        torch.cuda.synchronize(dev)
        train_mib = float(torch.cuda.max_memory_allocated(dev) / (1024.0 * 1024.0))

        peak_both = max(infer_4096_mib, train_mib)
        if peak_both > worst_xxl_vram:
            worst_xxl_vram = peak_both
        xxl_vram_mib[arm_name] = {
            "infer_4096_peak_vram_mib": infer_4096_mib,
            "train_step_peak_vram_mib": train_mib,
        }
        del model, opt
        torch.cuda.empty_cache()

    vram_cap_mib = 10.5 * 1024.0  # 10752.0 MiB
    passed = (max_o1_diff == 0) and analytical_exact and (worst_xxl_vram < vram_cap_mib)
    _log(
        f"Check 3 done ({time.perf_counter() - t0:.2f}s): max_o1_byte_diff={max_o1_diff} "
        f"analytical_exact={analytical_exact} worst_xxl_30m_vram_mib={worst_xxl_vram:.1f} (<{vram_cap_mib:.1f}) passed={passed}"
    )
    return {
        "passed": bool(passed),
        "wall_s": float(time.perf_counter() - t0),
        "max_o1_byte_diff": int(max_o1_diff),
        "analytical_exact": bool(analytical_exact),
        "worst_xxl_30m_vram_mib": float(worst_xxl_vram),
        "vram_cap_mib": float(vram_cap_mib),
        "o1_by_tier_arm": o1_report,
        "xxl_30m_vram_by_arm": xxl_vram_mib,
    }


def _check_4_vocab_permutation(dev: torch.device) -> dict[str, Any]:
    _log("Running Check 4: Vocab-permutation equivariance anti-cheat...")
    t0 = time.perf_counter()
    worst_logit_diff = 0.0
    total_tok_mismatches = 0
    details: dict[str, Any] = {}

    rng = np.random.default_rng(73073)
    # Permute 4..VOCAB_SIZE-1 keeping PAD=0, BOS=1, SEP=2, EOS=3 fixed
    perm_special_fixed = np.arange(VOCAB_SIZE, dtype=np.int64)
    perm_special_fixed[4:] = rng.permutation(np.arange(4, VOCAB_SIZE, dtype=np.int64))
    # Also permute ALL non-PAD tokens 1..VOCAB_SIZE-1 (keeping only PAD_ID=0 fixed)
    perm_all_nonpad = np.arange(VOCAB_SIZE, dtype=np.int64)
    perm_all_nonpad[1:] = rng.permutation(np.arange(1, VOCAB_SIZE, dtype=np.int64))

    for tier in ("S_250k", "M_1M"):
        details[tier] = {}
        for arm_name, cand in ARMS_TO_TEST:
            configure_determinism(73)
            model = build_v138_model(cand, tier_name=tier, device=dev)
            model.eval()
            arm_diff = 0.0
            arm_mm = 0

            for pname, perm_np in (("keep_specials", perm_special_fixed), ("permute_all_nonpad", perm_all_nonpad)):
                perm_t = torch.from_numpy(perm_np).to(dev)
                m_perm = copy.deepcopy(model).to(dev)
                emb_orig = model.core.emb if hasattr(model, "core") else model.emb
                emb_perm = m_perm.core.emb if hasattr(m_perm, "core") else m_perm.emb
                with torch.no_grad():
                    emb_perm.weight.data[perm_t] = emb_orig.weight.data

                x_in = _make_random_tokens((2, 23), seed=4123 + len(pname), dev=dev, with_pads=True)
                x_perm = perm_t[x_in]
                with torch.no_grad():
                    lg_o, _ = model.forward_lm(x_in)
                    lg_p, _ = m_perm.forward_lm(x_perm)
                    fwd_diff = float((lg_o - lg_p[..., perm_t]).abs().amax().item())

                    g_o, gl_o = model.generate(
                        x_in, max_new_tokens=64, eos_token_id=None, temperature=0.0, return_logits=True
                    )
                    g_p, gl_p = m_perm.generate(
                        x_perm, max_new_tokens=64, eos_token_id=None, temperature=0.0, return_logits=True
                    )
                    gen_lg_diff = float((gl_o - gl_p[..., perm_t]).abs().amax().item())
                    tok_mm = int((perm_t[g_o] != g_p).sum().item())

                arm_diff = max(arm_diff, fwd_diff, gen_lg_diff)
                arm_mm += tok_mm
                del m_perm

            if arm_diff > worst_logit_diff:
                worst_logit_diff = arm_diff
            total_tok_mismatches += arm_mm
            details[tier][arm_name] = {
                "max_logit_diff": float(arm_diff),
                "token_mismatches": int(arm_mm),
            }
            del model
            torch.cuda.empty_cache()

    passed = (worst_logit_diff <= 1e-5) and (total_tok_mismatches == 0)
    _log(
        f"Check 4 done ({time.perf_counter() - t0:.2f}s): max_logit_diff={worst_logit_diff:.3e} "
        f"tok_mismatches={total_tok_mismatches} passed={passed}"
    )
    return {
        "passed": bool(passed),
        "wall_s": float(time.perf_counter() - t0),
        "max_logit_diff": float(worst_logit_diff),
        "token_mismatches": int(total_tok_mismatches),
        "details": details,
    }


def _check_5_fairness_and_corpus(dev: torch.device) -> dict[str, Any]:
    _log("Running Check 5: Baseline fairness (non_emb ±3%, d_ff >= d_model, 0 missing grads) & PG-19 corpus...")
    t0 = time.perf_counter()

    # 5A. Parameter matching, d_ff >= d_model, 0 missing grads across S_250k..XXL_30M
    tier_param_report: dict[str, Any] = {}
    all_in_target_band = True
    all_arms_within_3pct_pairwise = True
    all_dff_ge_dmodel = True
    total_missing_grads = 0

    for tier in TIERS_TO_TEST:
        tcfg = V138_TIERS[tier]
        d_model = int(tcfg["d_model"])
        target = int(tcfg["target"])
        band = [int(round(0.97 * target)), int(round(1.03 * target))]
        arm_params: dict[str, int] = {}
        arm_dff_ok: dict[str, bool] = {}
        arm_missing_grads: dict[str, list[str]] = {}

        for arm_name, cand in ARMS_TO_TEST:
            torch.cuda.empty_cache()
            configure_determinism(73)
            model = build_v138_model(cand, tier_name=tier, device=dev)
            if hasattr(model, "use_grad_ckpt"):
                model.use_grad_ckpt = tier in ("XL_10M", "XXL_30M")
            p_info = active_non_emb_params(model)
            non_emb = int(p_info["non_emb"])
            arm_params[arm_name] = non_emb
            if not (band[0] <= non_emb <= band[1]):
                all_in_target_band = False

            # Check every ff1/ff2 MLP hidden dim >= d_model
            dff_ok = True
            min_dff_seen = 10**9
            for m_name, mod in model.named_modules():
                if hasattr(mod, "ff1") and isinstance(getattr(mod, "ff1"), nn.Linear):
                    ff_dim = int(getattr(mod, "ff1").out_features)
                    min_dff_seen = min(min_dff_seen, ff_dim)
                    if ff_dim < d_model:
                        dff_ok = False
            if not dff_ok:
                all_dff_ge_dmodel = False
            arm_dff_ok[arm_name] = dff_ok

            # Check 0 missing grads across 2 training steps (ensures zero-init stem_proj gets updated & ln_stem gets non-zero grad)
            opt = build_v138_optimizer(model, lr_base=float(tcfg["lr_base"]), weight_decay=0.01)
            is_imm = hasattr(model, "layers") and len(getattr(model, "layers", [])) > 0
            model.train()
            missing_list: list[str] = []
            for st_i in range(2):
                xb = _make_random_tokens((2, 64), seed=3100 + st_i, dev=dev, with_pads=False)
                opt.zero_grad(set_to_none=True)
                lg, _ = model.forward_lm(xb)
                loss = F.cross_entropy(lg[:, :-1, :].reshape(-1, lg.shape[-1]), xb[:, 1:].reshape(-1))
                if is_imm:
                    loss = loss + compute_aux_mse_v136(model, 0.15, 0.0) + compute_beta_sparsity_loss_v136(model)
                assert bool(torch.isfinite(loss).all().item())
                loss.backward()
                missing_list = [
                    nm for nm, p in model.named_parameters()
                    if p.requires_grad and (p.grad is None or (not bool(torch.isfinite(p.grad).all().item())))
                ]
                opt.step()

            total_missing_grads += len(missing_list)
            arm_missing_grads[arm_name] = missing_list
            del model, opt
            torch.cuda.empty_cache()

        p_vals = list(arm_params.values())
        max_rel_vs_target = max(abs(p - target) / float(target) for p in p_vals)
        pairwise_spread = (max(p_vals) - min(p_vals)) / float(min(p_vals))
        if pairwise_spread > 0.03:
            all_arms_within_3pct_pairwise = False

        tier_param_report[tier] = {
            "target": target,
            "d_model": d_model,
            "band_pm3pct": band,
            "active_non_emb": arm_params,
            "max_rel_dev_from_target": float(max_rel_vs_target),
            "pairwise_rel_spread": float(pairwise_spread),
            "all_dff_ge_dmodel": all(arm_dff_ok.values()),
            "missing_grads": arm_missing_grads,
        }

    # 5B. PG-19 corpus verification directly from /data/imm_v1_38_pg19_corpus/
    pub_man = json.loads(MANIFEST_PUBLIC_PATH.read_text(encoding="utf-8"))
    corp_man_path = CORPUS_DIR / "pg19_corpus_manifest_sha256.json"
    assert corp_man_path.exists(), f"Missing corpus manifest {corp_man_path}"
    corp_man = json.loads(corp_man_path.read_text(encoding="utf-8"))
    manifest_match = (pub_man == corp_man)

    tok_path = DEFAULT_DATASET_DIR / "tokenizer_1_19.json"
    tok_sha = _sha256_file(tok_path)
    tok_sha_match = (tok_sha == pub_man["tokenizer_sha256"])

    split_mins = {"train": 200_000_000, "val": 4_000_000, "test": 4_000_000}
    split_reports: dict[str, Any] = {}
    book_hash_sets: dict[str, set[bytes]] = {}
    corpus_ok = manifest_match and tok_sha_match and bool(pub_man.get("zero_book_overlap_verified"))

    for sp_name, min_toks in split_mins.items():
        sp_meta = pub_man["splits"][sp_name]
        bin_path = CORPUS_DIR / str(sp_meta["bin_file"])
        assert bin_path.exists(), f"Missing PG-19 memmap {bin_path}"
        stat_bytes = int(bin_path.stat().st_size)
        sha_actual = _sha256_file(bin_path)
        sha_match = (sha_actual == sp_meta["bin_sha256"])
        mm = np.memmap(bin_path, dtype=np.uint16, mode="r")
        n_tokens = int(mm.shape[0])
        bytes_match = (stat_bytes == int(sp_meta["bin_bytes"])) and (stat_bytes == n_tokens * 2)
        toks_ge_min = n_tokens >= min_toks

        # Verify vocab bounds and directly split into per-book digests using EOS_ID=3 separators
        eos_positions = np.flatnonzero(mm == EOS_ID)
        n_books_found = int(eos_positions.size)
        max_tok_id = int(mm.max())
        vocab_ok = max_tok_id < VOCAB_SIZE
        books_match_manifest = (n_books_found == int(sp_meta["n_books"]))

        b_hashes: set[bytes] = set()
        prev = 0
        for ep in eos_positions:
            ep_i = int(ep)
            # Hash raw uint16 bytes of book content excluding trailing EOS_ID
            b_hashes.add(hashlib.sha256(mm[prev:ep_i].tobytes()).digest())
            prev = ep_i + 1
        book_hash_sets[sp_name] = b_hashes

        sp_ok = sha_match and bytes_match and toks_ge_min and vocab_ok and books_match_manifest
        if not sp_ok:
            corpus_ok = False
        split_reports[sp_name] = {
            "bin_bytes": stat_bytes,
            "n_tokens": n_tokens,
            "n_books": n_books_found,
            "max_token_id": max_tok_id,
            "sha256": sha_actual,
            "sha256_match": bool(sha_match),
            "bytes_match": bool(bytes_match),
            "tokens_ge_min": bool(toks_ge_min),
            "vocab_ok": bool(vocab_ok),
            "books_match_manifest": bool(books_match_manifest),
        }

    ov_tv = len(book_hash_sets["train"] & book_hash_sets["val"])
    ov_tt = len(book_hash_sets["train"] & book_hash_sets["test"])
    ov_vt = len(book_hash_sets["val"] & book_hash_sets["test"])
    if (ov_tv + ov_tt + ov_vt) != 0:
        corpus_ok = False

    passed = (
        all_in_target_band
        and all_arms_within_3pct_pairwise
        and all_dff_ge_dmodel
        and (total_missing_grads == 0)
        and corpus_ok
    )
    _log(
        f"Check 5 done ({time.perf_counter() - t0:.2f}s): band_ok={all_in_target_band} "
        f"pairwise_3pct={all_arms_within_3pct_pairwise} dff_ge_dmodel={all_dff_ge_dmodel} "
        f"missing_grads={total_missing_grads} corpus_ok={corpus_ok} overlap=({ov_tv},{ov_tt},{ov_vt}) passed={passed}"
    )
    return {
        "passed": bool(passed),
        "wall_s": float(time.perf_counter() - t0),
        "all_in_target_band_pm3pct": bool(all_in_target_band),
        "all_arms_within_3pct_pairwise": bool(all_arms_within_3pct_pairwise),
        "all_dff_ge_dmodel": bool(all_dff_ge_dmodel),
        "total_missing_grads": int(total_missing_grads),
        "tiers": tier_param_report,
        "pg19_corpus": {
            "passed": bool(corpus_ok),
            "manifest_public_equals_corpus": bool(manifest_match),
            "tokenizer_sha256_match": bool(tok_sha_match),
            "direct_book_overlap_counts": {"train_val": ov_tv, "train_test": ov_tt, "val_test": ov_vt},
            "splits": split_reports,
        },
    }


def _ast_scan_banned(py_path: Path, banned_calls: set[str]) -> list[str]:
    src = py_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=py_path.name)
    forbidden_attrs = banned_calls | {
        "clamp_", "clamp_min", "clamp_min_", "clamp_max", "clamp_max_",
        "masked_fill_", "detach_", "ceil", "trunc",
    }
    forbidden_names = banned_calls | {"ceil", "trunc"}
    hits: list[str] = []
    for node in ast.walk(tree):
        ln = getattr(node, "lineno", 0)
        if isinstance(node, ast.Attribute) and node.attr in forbidden_attrs:
            hits.append(f"{py_path.name}:{ln}: attr .{node.attr}")
        elif isinstance(node, ast.Name) and node.id in forbidden_names:
            hits.append(f"{py_path.name}:{ln}: name {node.id}")
    return hits


def _inspect_worker_and_pinning_ast(campaign_py: Path) -> dict[str, Any]:
    src = campaign_py.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=campaign_py.name)
    funcs = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}

    worker_fn = funcs["run_worker_job"]
    worker_src = ast.get_source_segment(src, worker_fn) or ""
    has_isfinite_loss_guard = False
    for node in ast.walk(worker_fn):
        if isinstance(node, ast.If):
            test_txt = ast.unparse(node.test)
            if "isfinite" in test_txt and "loss" in test_txt:
                body_txt = "\n".join(ast.unparse(b) for b in node.body)
                if "RuntimeError" in body_txt:
                    has_isfinite_loss_guard = True

    has_isfinite_accum_guard = "math.isfinite(accum_loss)" in worker_src
    has_isfinite_grad_guard = "torch.isfinite(p.grad)" in worker_src

    full_fn = funcs["run_full_campaign"]
    full_src = ast.get_source_segment(src, full_fn) or ""
    has_same_gpu_pinning = (
        "pinned_dv" in full_src
        and "dv_pin = pinned_dv if sd == CAMPAIGN_SEEDS[0] else None" in full_src
        and "assigned_device" in full_src
    )
    has_non_defaulted_repeat_diff = (
        "assert len(rep_loss_diffs) == len(CAMPAIGN_TIERS) * len(CAMPAIGN_ARMS)" in full_src
        and "repeat_loss_diff = max(rep_loss_diffs)" in full_src
    )

    return {
        "has_per_step_isfinite_loss_guard": bool(has_isfinite_loss_guard),
        "has_isfinite_accum_guard": bool(has_isfinite_accum_guard),
        "has_isfinite_grad_guard": bool(has_isfinite_grad_guard),
        "has_same_gpu_s101_repeat_pinning": bool(has_same_gpu_pinning),
        "has_non_defaulted_repeat_loss_diff": bool(has_non_defaulted_repeat_diff),
    }


def _check_external_and_kv_ast(models_py: Path) -> dict[str, Any]:
    src = models_py.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=models_py.name)
    external_imports: list[str] = []
    kv_in_imm_or_gdn: list[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if any(k in a.name.lower() for k in ("transformers", "huggingface", "tiktoken")):
                    external_imports.append(a.name)
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").lower()
            if any(k in mod for k in ("transformers", "huggingface", "tiktoken")):
                external_imports.append(node.module or "")
        elif isinstance(node, ast.ClassDef):
            if "CausalTFRoPE" in node.name:
                continue
            cls_txt = ast.get_source_segment(src, node) or ""
            for tok in ("kv_cache", "scaled_dot_product_attention", "MultiheadAttention", "from_pretrained"):
                if tok in cls_txt:
                    kv_in_imm_or_gdn.append(f"{node.name}:{tok}")

    return {
        "external_pretrained_imports": external_imports,
        "kv_cache_or_pretrained_in_imm_or_gdn": kv_in_imm_or_gdn,
        "passed": len(external_imports) == 0 and len(kv_in_imm_or_gdn) == 0,
    }


def _check_multigpu_no_set_device_subprocess() -> dict[str, Any]:
    sub_code = r"""
import os
os.environ["PYTHONHASHSEED"] = "0"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
import torch
import torch.nn.functional as F
from imm_v1_38_precursor.models_1_38 import build_v138_model, enforce_strict_fp32

enforce_strict_fp32()
assert torch.cuda.device_count() >= 2, "Need >=2 GPUs for cuda:1 test"
# Touch cuda:0 so current_device is explicitly cuda:0; NEVER call set_device(1)
_ = torch.zeros(1, device="cuda:0")
assert torch.cuda.current_device() == 0

results = {}
for cand, tier in (
    ("gated_deltanet_fair_lm", "S_250k"),
    ("gated_deltanet_fair_lm", "L_4M"),
    ("arch5_dft64_2rot1stat_bbarneg_par_l1_tied_p1", "S_250k"),
):
    m = build_v138_model(cand, tier_name=tier, device="cuda:1")
    m.train()
    x = torch.randint(4, 2000, (2, 64), device="cuda:1", dtype=torch.long)
    lg, _ = m.forward_lm(x)
    assert lg.device == torch.device("cuda:1")
    loss = F.cross_entropy(lg[:, :-1, :].reshape(-1, lg.shape[-1]), x[:, 1:].reshape(-1))
    loss.backward()
    missing = [
        nm for nm, p in m.named_parameters()
        if p.requires_grad and (p.grad is None or (not bool(torch.isfinite(p.grad).all().item())))
    ]
    assert len(missing) == 0, f"Missing/nonfinite grads on cuda:1 {cand}/{tier}: {missing}"
    assert torch.cuda.current_device() == 0, "current_device drifted away from 0"
    results[f"{cand}:{tier}"] = {"loss": float(loss.item()), "missing_grads": 0}
    del m, x, lg, loss
    torch.cuda.empty_cache()

import json
print("SUBPROC_OK:" + json.dumps(results))
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(PYTHON_DIR)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", sub_code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    ok = proc.returncode == 0 and "SUBPROC_OK:" in proc.stdout
    parsed: dict[str, Any] = {}
    if ok:
        for line in proc.stdout.splitlines():
            if line.startswith("SUBPROC_OK:"):
                parsed = json.loads(line[len("SUBPROC_OK:") :])
    return {
        "passed": bool(ok),
        "returncode": int(proc.returncode),
        "details": parsed,
        "stderr_tail": proc.stderr[-500:] if proc.stderr else "",
    }


def _estimate_campaign_disk_footprint(dev: torch.device) -> dict[str, Any]:
    """Serialize real model+optimizer+scheduler checkpoints for S..XXL to compute exact 60-job max disk bytes."""
    per_tier_ckpt_bytes: dict[str, dict[str, int]] = {}
    total_60_job_bytes = 0
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_p = Path(tmpdir)
        for tier in TIERS_TO_TEST:
            per_tier_ckpt_bytes[tier] = {}
            for arm_name, cand in ARMS_TO_TEST:
                configure_determinism(101)
                m = build_v138_model(cand, tier_name=tier, device="cpu")
                opt = build_v138_optimizer(m, lr_base=float(V138_TIERS[tier]["lr_base"]), weight_decay=0.01)
                sched = _build_warmup_cosine_scheduler(opt, total_steps=1000, warmup_frac=0.05, min_lr_ratio=0.1)
                # Populate optimizer AdamW state buffers on a quick CPU step so state dict reflects steady-state size
                xb = torch.randint(4, 200, (1, 16), device="cpu", dtype=torch.long)
                lg, _ = m.forward_lm(xb)
                loss = F.cross_entropy(lg[:, :-1, :].reshape(-1, lg.shape[-1]), xb[:, 1:].reshape(-1))
                loss.backward()
                opt.step()
                sched.step()
                ck_path = tmp_p / f"{tier}_{arm_name}.pt"
                ck_obj = {
                    "model": m.state_dict(),
                    "optimizer": opt.state_dict(),
                    "scheduler": sched.state_dict(),
                    "step": 1,
                    "tokens_done": 8192,
                    "step_losses": [7.5] * 2000,
                    "t_iso_report": None,
                    "py_rng": random.getstate(),
                    "np_rng": np.random.default_rng(101).bit_generator.state,
                    "torch_cpu_rng": torch.get_rng_state(),
                    "torch_cuda_rng": torch.cuda.get_rng_state(dev) if dev.type == "cuda" else None,
                }
                torch.save(ck_obj, ck_path)
                sz = int(ck_path.stat().st_size)
                ck_path.unlink()
                per_tier_ckpt_bytes[tier][arm_name] = sz
                # 4 runs per (tier, arm), 2 rolling checkpoints (ckpt_latest + ckpt_prev) kept per job
                total_60_job_bytes += sz * 2 * 4
                del m, opt, sched, ck_obj

    # Add 64 MiB allowance for logs/result.jsons/CSVs
    total_with_overhead = total_60_job_bytes + 64 * 1024 * 1024
    cap_30gb_dec = 30 * (1000**3)
    cap_30gib_bin = MAX_DISK_CAP_BYTES
    return {
        "passed": bool(total_with_overhead < cap_30gb_dec and total_with_overhead < cap_30gib_bin),
        "single_ckpt_bytes_by_tier_arm": per_tier_ckpt_bytes,
        "worst_case_60_job_bytes": int(total_with_overhead),
        "worst_case_60_job_gb": float(total_with_overhead / 1e9),
        "worst_case_60_job_gib": float(total_with_overhead / float(1024**3)),
        "cap_30gb_bytes": int(cap_30gb_dec),
        "cap_30gib_bytes": int(cap_30gib_bin),
    }


def _check_6_governance_multigpu_smoke(dev: torch.device) -> dict[str, Any]:
    _log("Running Check 6: AST, Determinism, Multi-GPU cuda:1, Guards, Disk (<30GB), and Live Smoke...")
    t0 = time.perf_counter()

    # 6A. Invariants & Determinism & TF32 & ddof=1
    inv_raw = INVARIANTS_PATH.read_bytes()
    inv_sha = hashlib.sha256(inv_raw).hexdigest()
    inv = json.loads(inv_raw.decode("utf-8"))
    inv_sha_ok = (inv_sha == EXPECTED_INVARIANTS_SHA256)
    det = inv["determinism"]
    tf32_off = (torch.backends.cuda.matmul.allow_tf32 is False) and (torch.backends.cudnn.allow_tf32 is False)
    ddof_check = mean_std_ddof1([1.0, 2.0, 4.0])
    ddof_expected = math.sqrt(7.0 / 3.0)
    ddof_ok = (det["ddof"] == 1) and (abs(ddof_check["std_ddof1"] - ddof_expected) <= 1e-12)
    det_ok = (
        inv_sha_ok
        and (det["allow_tf32"] is False)
        and tf32_off
        and ddof_ok
        and (det["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8")
        and (det["PYTHONHASHSEED"] == "0")
    )

    # 6B. AST banned calls + CUDA C++ checks
    banned_calls = set(inv["pure_imm_rules"]["banned_ast_calls"])
    models_py = PYTHON_DIR / "imm_v1_38_precursor" / "models_1_38.py"
    cab_cuda_py = PYTHON_DIR / "imm_kernels" / "persistent_cabinet_v136_cuda.py"
    gdn_cuda_py = PYTHON_DIR / "imm_kernels" / "gated_deltanet_v138_cuda.py"
    campaign_py = PYTHON_DIR / "imm_v1_38_precursor" / "run_multiday_pure_lm_campaign.py"

    ast_hits: list[str] = []
    for p in (models_py, cab_cuda_py, gdn_cuda_py):
        ast_hits.extend(_ast_scan_banned(p, banned_calls))
    cuda_banned_tokens = (
        "fmaxf", "fminf", "fmax(", "fmin(", "atomicAdd",
        "__expf", "__cosf", "__sinf", "__tanf", "__powf", "__fdividef", "__frsqrt_rn",
    )
    for kp in (cab_cuda_py, gdn_cuda_py):
        ktxt = kp.read_text(encoding="utf-8")
        for ctok in cuda_banned_tokens:
            if kp is cab_cuda_py:
                # check_ast_zero_scaffold_v136 already verifies _CUDA_V136_SRC specifically (excluding list literal of banned tokens)
                continue
            if ctok in ktxt:
                ast_hits.append(f"{kp.name}: cuda banned token {ctok}")

    ast_v138 = check_ast_zero_scaffold_v138_models()
    ast_v136 = check_ast_zero_scaffold_v136()
    ast_ok = (len(ast_hits) == 0) and bool(ast_v138["passed"]) and bool(ast_v136["passed"])

    # 6C. External / O(T) KV-cache check
    ext_kv_chk = _check_external_and_kv_ast(models_py)

    # 6D. Worker guards & s101/s101_repeat pinning AST inspection
    guard_pin_chk = _inspect_worker_and_pinning_ast(campaign_py)
    guards_ok = all(guard_pin_chk.values())

    # 6E. Multi-GPU cuda:1 GatedDeltaNet + IMM fwd+bwd WITHOUT prior set_device(1)
    multigpu_chk = _check_multigpu_no_set_device_subprocess()

    # 6F. Exact serialized checkpoint disk footprint (< 30 GB)
    disk_chk = _estimate_campaign_disk_footprint(dev)

    # 6G. Live --smoke --out-dir /tmp/imm_1_38_v2_smoke (<= 90s, diff==0.0, non-zero grad_rms_* CSV, cleanup)
    smoke_dir = Path("/tmp/imm_1_38_v2_smoke")
    if smoke_dir.exists():
        shutil.rmtree(smoke_dir)

    env = dict(os.environ)
    env["PYTHONPATH"] = str(PYTHON_DIR)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    smoke_t0 = time.perf_counter()
    smoke_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "imm_v1_38_precursor.run_multiday_pure_lm_campaign",
            "--smoke",
            "--out-dir",
            str(smoke_dir),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    smoke_wall_s = float(time.perf_counter() - smoke_t0)

    smoke_ok = False
    smoke_metrics: dict[str, Any] = {
        "returncode": int(smoke_proc.returncode),
        "wall_s": smoke_wall_s,
    }
    try:
        if smoke_proc.returncode == 0 and (smoke_dir / "campaign_summary.json").exists():
            summ = json.loads((smoke_dir / "campaign_summary.json").read_text(encoding="utf-8"))
            res_s101 = json.loads((smoke_dir / "jobs" / "S_250k__IMM-PureLM__s101" / "result.json").read_text())
            res_rep = json.loads((smoke_dir / "jobs" / "S_250k__IMM-PureLM__s101_repeat" / "result.json").read_text())
            same_gpu_smoke = (res_s101.get("assigned_device") == res_rep.get("assigned_device"))
            len_match = len(res_s101["step_losses"]) == 8 and len(res_rep["step_losses"]) == 8
            re_res_diff = max(abs(a - b) for a, b in zip(res_s101["step_losses"], res_rep["step_losses"]))

            # Validate grad_rms_* CSV export
            tel_csv = smoke_dir / "csv" / "imm_telemetry_summary.csv"
            tel_rows = list(csv.DictReader(tel_csv.read_text(encoding="utf-8").splitlines()))
            grad_cols = (
                "grad_rms_lie_monoid",
                "grad_rms_kv_wk",
                "grad_rms_kv_wv",
                "grad_rms_iekf_theta_q",
                "grad_rms_gate_a",
                "grad_rms_kv2lie",
                "grad_rms_marshal_vip",
            )
            min_grad_rms = {c: min(float(r[c]) for r in tel_rows) for c in grad_cols}
            nonzero_core_grad_rms = all(min_grad_rms[c] > 0.0 and math.isfinite(min_grad_rms[c]) for c in grad_cols)

            # Recompute paired_comparisons ddof=1 independently
            all_job_res = [json.loads(p.read_text()) for p in sorted((smoke_dir / "jobs").glob("*/result.json"))]
            pc_csv = smoke_dir / "csv" / "paired_comparisons.csv"
            pc_rows = list(csv.DictReader(pc_csv.read_text(encoding="utf-8").splitlines()))
            pc_max_err = 0.0
            for row in pc_rows:
                tier_r, tag_r, m_r = row["tier"], row["checkpoint_tag"], row["metric"]
                imm_v = [
                    float(r[tag_r]["pg19_val"]["ppl"] if m_r == "pg19_val_ppl" else r[tag_r]["pg19_test"]["ppl"])
                    for r in all_job_res
                    if r["tier"] == tier_r and (not r["is_repeat"]) and r["arm"] == "IMM-PureLM" and r.get(tag_r)
                ]
                re_st = mean_std_ddof1(imm_v)
                pc_max_err = max(
                    pc_max_err,
                    abs(re_st["mean"] - float(row["imm_mean"])),
                    abs(re_st["std_ddof1"] - float(row["imm_sd"])),
                )

            smoke_ok = (
                (smoke_wall_s <= 90.0)
                and (float(summ["resume_loss_diff"]) == 0.0)
                and (float(summ["repeat_loss_diff"]) == 0.0)
                and (float(summ["repeat_ppl_diff"]) == 0.0)
                and (re_res_diff == 0.0)
                and same_gpu_smoke
                and len_match
                and (len(tel_rows) > 0)
                and nonzero_core_grad_rms
                and (pc_max_err <= 1e-4)
                and (int(summ["disk_usage_bytes"]) < MAX_DISK_CAP_BYTES)
            )
            smoke_metrics.update({
                "resume_loss_diff": float(summ["resume_loss_diff"]),
                "repeat_loss_diff": float(summ["repeat_loss_diff"]),
                "repeat_ppl_diff": float(summ["repeat_ppl_diff"]),
                "recomputed_loss_diff": float(re_res_diff),
                "same_gpu_s101_repeat": bool(same_gpu_smoke),
                "n_jobs": int(summ["n_jobs"]),
                "telemetry_rows": len(tel_rows),
                "min_grad_rms_by_col": min_grad_rms,
                "all_7_grad_rms_nonzero": bool(nonzero_core_grad_rms),
                "paired_comparisons_ddof1_max_err": float(pc_max_err),
                "smoke_disk_bytes": int(summ["disk_usage_bytes"]),
            })
        else:
            smoke_metrics["stdout_tail"] = smoke_proc.stdout[-500:]
            smoke_metrics["stderr_tail"] = smoke_proc.stderr[-500:]
    finally:
        if smoke_dir.exists():
            shutil.rmtree(smoke_dir)
    smoke_cleaned = not smoke_dir.exists()
    smoke_metrics["cleaned_up"] = bool(smoke_cleaned)

    passed = (
        det_ok
        and ast_ok
        and bool(ext_kv_chk["passed"])
        and guards_ok
        and bool(multigpu_chk["passed"])
        and bool(disk_chk["passed"])
        and smoke_ok
        and smoke_cleaned
    )
    _log(
        f"Check 6 done ({time.perf_counter() - t0:.2f}s): det={det_ok} ast={ast_ok} "
        f"ext_kv={ext_kv_chk['passed']} guards={guards_ok} multigpu={multigpu_chk['passed']} "
        f"disk={disk_chk['passed']} ({disk_chk['worst_case_60_job_gb']:.2f}GB) "
        f"smoke={smoke_ok} ({smoke_wall_s:.2f}s) passed={passed}"
    )
    return {
        "passed": bool(passed),
        "wall_s": float(time.perf_counter() - t0),
        "determinism": {
            "passed": bool(det_ok),
            "invariants_sha256_match": bool(inv_sha_ok),
            "allow_tf32_false": bool(tf32_off),
            "ddof_1_verified": bool(ddof_ok),
        },
        "ast": {
            "passed": bool(ast_ok),
            "direct_scan_hits": ast_hits,
            "v138_models_ast_violations": int(ast_v138["violation_count"]),
            "v136_cuda_ast_violations": int(ast_v136["violation_count"]),
        },
        "external_and_kv_cache": ext_kv_chk,
        "worker_guards_and_pinning": guard_pin_chk,
        "multigpu_cuda1_no_set_device": multigpu_chk,
        "disk_footprint_60_jobs": disk_chk,
        "smoke_test": {
            "passed": bool(smoke_ok and smoke_cleaned),
            **smoke_metrics,
        },
    }


def main() -> int:
    t_all = time.perf_counter()
    configure_determinism(73)
    enforce_strict_fp32()
    dev = set_device("cuda:0")

    _log("Starting Clean-Room Adversarial Gate V2 Pre-Launch Verification...")
    c1 = _check_1_prime_causality(dev)
    c2 = _check_2_generate_parity(dev)
    c3 = _check_3_o1_and_vram(dev)
    c4 = _check_4_vocab_permutation(dev)
    c5 = _check_5_fairness_and_corpus(dev)
    c6 = _check_6_governance_multigpu_smoke(dev)

    checks = {
        "1_prime_causality": c1,
        "2_generate_vs_parallel_parity": c2,
        "3_o1_bytes_and_xxl_vram": c3,
        "4_vocab_permutation_equivariance": c4,
        "5_baseline_fairness_and_pg19_corpus": c5,
        "6_ast_determinism_multigpu_guards_disk_smoke": c6,
    }
    all_passed = all(bool(v["passed"]) for v in checks.values())
    verdict = "APPROVED_CLEAN" if all_passed else "BLOCKED"

    report = {
        "schema": "imm_v1_38_gate_v2_blinded_angry_v1",
        "signed_by_model": SIGNED_BY_MODEL,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "LAUNCH_VERDICT": verdict,
        "all_passed": bool(all_passed),
        "total_wall_s": float(time.perf_counter() - t_all),
        "checks": checks,
    }
    OUT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _log(f"FINAL LAUNCH_VERDICT={verdict} total_wall_s={report['total_wall_s']:.2f}s -> {OUT_JSON_PATH.name}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
