"""IMM v1.39 Stage-0 Diagnostic Napkin Suite (N1..N5).

Writes sanitized JSON report to public/data/v1_39_delta_mixer/napkin_probes_1_39.json.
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

import argparse
import copy
import json
import math
from pathlib import Path
import random
import tempfile
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

from imm_v1_38_precursor.models_1_38 import (
    V138_TIERS,
    build_v138_model,
    build_v138_optimizer,
)
from imm_v1_38_precursor.telemetry_1_38 import measure_o1_state_bytes
from imm_v1_38_stage_e.stage_e_corpus import atomic_write_json, utc_now_iso
from imm_v1_39_delta_mixer import SIGNED_BY_MODEL
from imm_v1_39_delta_mixer.models_1_39 import (
    HybridL0DeltaRotationalLayer,
    IMMPureLM_v1_39,
    V139_TIERS,
    active_non_emb_params,
    apply_vram_fraction_from_env,
    build_mup_optimizer_v1_39,
    build_v139_model,
    check_ast_zero_scaffold_v139_models,
    enforce_strict_fp32,
    load_session,
    save_session,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
PUBLIC_V139_DIR = REPO_ROOT / "public" / "data" / "v1_39_delta_mixer"
BASE_S250K_FF_ROT_V138 = float(V138_TIERS["S_250k"]["ff_rot_w6"])


def _configure_determinism(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = "0"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


def _spread_pct(vals: list[float]) -> float:
    arr = np.asarray(vals, dtype=np.float64)
    lo = float(np.amin(arr))
    hi = float(np.amax(arr))
    mu = float(arr.mean())
    return float(((hi - lo) / (mu if abs(mu) > 1e-12 else 1e-12)) * 100.0)


def _assert_no_home_leaks(obj: Any, loc: str = "root") -> None:
    if isinstance(obj, str):
        if "/home/" in obj:
            raise AssertionError(f"Sanitization failure: '/home/' found at {loc}: {obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_no_home_leaks(k, f"{loc}.<key>")
            _assert_no_home_leaks(v, f"{loc}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_no_home_leaks(v, f"{loc}[{i}]")


def _build_v138_stage_e_opt(model: torch.nn.Module, lr_base: float, weight_decay: float = 0.01) -> torch.optim.AdamW:
    opt = build_v138_optimizer(model, lr_base=lr_base, weight_decay=weight_decay)
    if hasattr(model, "l0_rot") and hasattr(model.l0_rot, "ff2"):
        ff2_w = model.l0_rot.ff2.weight
        d_model = int(getattr(model, "d_model", 64))
        fan_in = float(ff2_w.shape[1])
        scale_lr = (BASE_S250K_FF_ROT_V138 / fan_in) if d_model > 64 else 1.0
        target_lr = float(lr_base) * scale_lr
        for grp in opt.param_groups:
            grp["params"] = [p for p in grp["params"] if p is not ff2_w]
        opt.param_groups = [g for g in opt.param_groups if g["params"]]
        opt.add_param_group({"params": [ff2_w], "lr": target_lr, "weight_decay": float(weight_decay)})
    return opt


def run_n1_o1_ast_param_parity(device: torch.device) -> dict[str, Any]:
    """N1: Constant O(1) state bytes across T in {64,512,2048,4096}, 0 banned AST ops, and <=1.005x v1.38 params."""
    enforce_strict_fp32()
    ast_rep = check_ast_zero_scaffold_v139_models()

    tier_reports: dict[str, Any] = {}
    all_param_ok = True
    for tier in ("M_1M", "XL_10M", "XXL_30M"):
        m39 = build_v139_model(tier_name=tier, device=device, vocab_size=16384, enforce_band=True)
        m38 = build_v138_model(
            "arch5_dft64_2rot1stat_bbarneg_par_l1_tied_p1",
            tier_name=tier,
            device="cpu",
            vocab_size=16384,
            enforce_band=True,
        )
        p39 = active_non_emb_params(m39)["non_emb"]
        p38 = active_non_emb_params(m38)["non_emb"]
        ratio = float(p39) / float(p38)
        param_ok = ratio <= 1.005
        all_param_ok = all_param_ok and param_ok

        if tier == "M_1M":
            lengths = (64, 512, 2048, 4096)
        else:
            lengths = (64, 512)
        bytes_by_t: dict[str, int] = {}
        with torch.no_grad():
            m39.eval()
            for t_len in lengths:
                x = torch.randint(4, 16384, (1, t_len), device=device)
                tensors = m39.o1_state_tensors(x)
                bytes_by_t[str(t_len)] = int(sum(int(t.numel()) * int(t.element_size()) for t in tensors))
        uniq_bytes = sorted(set(bytes_by_t.values()))
        o1_constant = len(uniq_bytes) == 1
        tier_reports[tier] = {
            "v1_39_non_emb": int(p39),
            "v1_38_non_emb": int(p38),
            "param_ratio_vs_v1_38": ratio,
            "param_ok": param_ok,
            "o1_bytes_by_T": bytes_by_t,
            "o1_state_bytes": int(uniq_bytes[0]),
            "o1_constant": o1_constant,
        }
        del m39, m38

    passed = bool(
        ast_rep["passed"]
        and all_param_ok
        and all(v["o1_constant"] for v in tier_reports.values())
    )
    return {
        "passed": passed,
        "ast_zero_scaffold": ast_rep,
        "tiers": tier_reports,
    }


def run_n2_exactness_grad_repeat_session(device: torch.device) -> dict[str, Any]:
    """N2: Chunked-vs-recurrent <5e-5 (T=77), FP64/FP32 grad <1e-4, 0.0 repeat, 0.0 session save/load (T=80)."""
    enforce_strict_fp32()
    _configure_determinism(42)

    # 1. Chunked vs Recurrent exactness at T=77 (non-multiple of chunk_size=32) with non-constant alpha_t, beta_t in (0, 2)
    m = build_v139_model("M_1M", device=device, vocab_size=512, enforce_band=True)
    m.eval()
    g_gen = torch.Generator(device=device).manual_seed(77)
    h_in = torch.randn(2, 77, m.d_model, device=device, generator=g_gen)
    valid = torch.ones(2, 77, dtype=torch.bool, device=device)
    valid[1, 70:] = False
    with torch.no_grad():
        y_chk, sr_chk, sd_chk = m.l0(h_in, valid, eager_reference=False)
        y_rec, sr_rec, sd_rec = m.l0(h_in, valid, eager_reference=True)
    max_diff_y = float((y_chk - y_rec).abs().max().item())
    max_diff_srot = float((sr_chk - sr_rec).abs().max().item())
    max_diff_sdelta = float((sd_chk - sd_rec).abs().max().item())
    max_chunk_rec_diff = max(max_diff_y, max_diff_srot, max_diff_sdelta)

    # Also test wide contractive Householder range beta in (0, 2) up to ~2.0
    m_wide = copy.deepcopy(m)
    with torch.no_grad():
        m_wide.l0.delta_w_beta.bias.fill_(0.5)
        m_wide.l0.delta_w_beta.weight.mul_(20.0)
        yw_chk, srw_chk, sdw_chk = m_wide.l0(h_in, valid, eager_reference=False)
        yw_rec, srw_rec, sdw_rec = m_wide.l0(h_in, valid, eager_reference=True)
        assert m_wide.l0._last_beta is not None
        beta_wide_min = float(m_wide.l0._last_beta[valid].min().item())
        beta_wide_max = float(m_wide.l0._last_beta[valid].max().item())
    max_wide_diff = max(
        float((yw_chk - yw_rec).abs().max().item()),
        float((srw_chk - srw_rec).abs().max().item()),
        float((sdw_chk - sdw_rec).abs().max().item()),
    )
    del m_wide

    # 2. FP64 vs FP32 gradient relative error < 1e-4 on all L0 Delta Mixer params (B=2, T=32)
    l0_32 = copy.deepcopy(m.l0).to(device=device, dtype=torch.float32)
    l0_64 = copy.deepcopy(m.l0).to(device=device, dtype=torch.float64)
    g_grad = torch.Generator(device=device).manual_seed(32)
    h32 = torch.randn(2, 32, m.d_model, device=device, generator=g_grad, dtype=torch.float32)
    h64 = h32.to(dtype=torch.float64)
    v32 = torch.ones(2, 32, dtype=torch.bool, device=device)

    y32, sr32, sd32 = l0_32(h32, v32, eager_reference=False)
    loss32 = y32.pow(2).sum() + 0.1 * sr32.pow(2).sum() + 0.1 * sd32.pow(2).sum()
    loss32.backward()

    y64, sr64, sd64 = l0_64(h64, v32, eager_reference=False)
    loss64 = y64.pow(2).sum() + 0.1 * sr64.pow(2).sum() + 0.1 * sd64.pow(2).sum()
    loss64.backward()

    grad_rel_errs: dict[str, float] = {}
    for (name, p32), (_, p64) in zip(l0_32.named_parameters(), l0_64.named_parameters()):
        assert p32.grad is not None and p64.grad is not None
        g32 = p32.grad.to(dtype=torch.float64)
        g64 = p64.grad
        rel = float(((g32 - g64).norm() / (g64.norm() + 1e-12)).item())
        grad_rel_errs[name] = rel
    max_grad_rel_err = float(max(grad_rel_errs.values()))

    # 3. 0.0 deterministic repeat across 2 training steps
    def _two_step_trace() -> tuple[list[float], list[torch.Tensor]]:
        _configure_determinism(101)
        mod = build_v139_model("M_1M", device=device, vocab_size=512, enforce_band=True)
        opt = build_mup_optimizer_v1_39(mod, lr_base=0.0028)
        mod.train()
        losses: list[float] = []
        for s in range(2):
            gg = torch.Generator(device=device).manual_seed(500 + s)
            xb = torch.randint(4, 512, (2, 32), device=device, generator=gg)
            opt.zero_grad(set_to_none=True)
            lg, _ = mod.forward_lm(xb)
            loss = F.cross_entropy(lg[:, :-1].reshape(-1, 512), xb[:, 1:].reshape(-1))
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
        return losses, [p.detach().cpu().clone() for p in mod.parameters()]

    l_a, p_a = _two_step_trace()
    l_b, p_b = _two_step_trace()
    repeat_loss_diff = float(max(abs(a - b) for a, b in zip(l_a, l_b)))
    repeat_param_diff = float(max((pa - pb).abs().max().item() for pa, pb in zip(p_a, p_b)))

    # 4. 0.0 save_session / load_session logit diff across T=80
    _configure_determinism(777)
    m_sess = build_v139_model("M_1M", device=device, vocab_size=512, enforce_band=True)
    m_sess.eval()
    g_s = torch.Generator(device=device).manual_seed(80)
    full_ids = torch.randint(4, 512, (2, 80), device=device, generator=g_s)
    prefix_ids = full_ids[:, :48]
    suffix_ids = full_ids[:, 48:]
    with torch.no_grad():
        st0 = m_sess.encode_prefix(prefix_ids)
        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / "sess_v139.pt"
            sess_bytes = save_session(m_sess, st0, sp)
            st_rel = load_session(m_sess, sp, device=device)
        lg_mem, _ = m_sess.advance_session(st0, suffix_ids)
        lg_rel, _ = m_sess.advance_session(st_rel, suffix_ids)
        session_logit_diff = float((lg_mem - lg_rel).abs().max().item())

    passed = bool(
        max_chunk_rec_diff < 5e-5
        and max_wide_diff < 5e-5
        and max_grad_rel_err < 1e-4
        and repeat_loss_diff == 0.0
        and repeat_param_diff == 0.0
        and session_logit_diff == 0.0
    )
    return {
        "passed": passed,
        "chunked_vs_recurrent_T77": {
            "max_abs_diff_y": max_diff_y,
            "max_abs_diff_srot": max_diff_srot,
            "max_abs_diff_sdelta": max_diff_sdelta,
            "max_abs_diff": max_chunk_rec_diff,
            "wide_beta_0_2_range": [beta_wide_min, beta_wide_max],
            "wide_beta_0_2_max_abs_diff": max_wide_diff,
            "threshold": 5e-5,
        },
        "fp64_fp32_grad_parity": {
            "max_rel_error": max_grad_rel_err,
            "delta_params_rel_error": {
                k: v for k, v in grad_rel_errs.items() if "delta" in k or "o_proj" in k
            },
            "threshold": 1e-4,
        },
        "deterministic_repeat_2step": {
            "loss_diff": repeat_loss_diff,
            "param_diff": repeat_param_diff,
        },
        "session_save_load_T80": {
            "max_logit_diff": session_logit_diff,
            "session_bytes": int(sess_bytes),
        },
    }


def run_n3_mup_width_invariance(device: torch.device) -> dict[str, Any]:
    """N3: muP width-invariance across M_1M -> XL_10M -> XXL_30M (5 AdamW steps, <15% spread)."""
    enforce_strict_fp32()
    metrics: dict[str, list[float]] = {
        "mean_abs_beta_preact": [],
        "std_beta": [],
        "delta_out_rms": [],
        "grad_norm": [],
    }
    grad_rms_list: list[float] = []
    by_tier: dict[str, Any] = {}
    sat_heads_total = 0
    non_finite_count = 0

    for tier in ("M_1M", "XL_10M", "XXL_30M"):
        b_pre_s, b_std_s, d_rms_s, gn0_s, gn4_s, gr_s, b_mean_s = [], [], [], [], [], [], []
        for sd in (101, 102, 103, 104):
            _configure_determinism(sd)
            mod = build_v139_model(tier, device=device, vocab_size=512, enforce_band=True)
            opt = build_mup_optimizer_v1_39(mod, lr_base=0.0028)
            mod.train()
            step0_gn = 0.0
            step4_gn = 0.0
            step4_gr = 0.0
            for step in range(5):
                g_step = torch.Generator(device=device).manual_seed(sd * 100 + step)
                xb = torch.randint(4, 512, (8, 32), device=device, generator=g_step)
                opt.zero_grad(set_to_none=True)
                lg, _ = mod.forward_lm(xb)
                loss = F.cross_entropy(lg[:, :-1].reshape(-1, 512), xb[:, 1:].reshape(-1))
                if not bool(torch.isfinite(loss).all().item()):
                    non_finite_count += 1
                loss.backward()
                g = mod.l0.delta_w_beta.weight.grad
                assert g is not None
                if not bool(torch.isfinite(g).all().item()):
                    non_finite_count += 1
                if step == 0:
                    step0_gn = float(g.pow(2).sum().sqrt().item())
                if step == 4:
                    step4_gn = float(g.pow(2).sum().sqrt().item())
                    step4_gr = float(g.pow(2).mean().sqrt().item())
                opt.step()

            mod.eval()
            with torch.no_grad():
                g_ev = torch.Generator(device=device).manual_seed(9999)
                xb_ev = torch.randint(4, 512, (8, 32), device=device, generator=g_ev)
                _ = mod.forward_lm(xb_ev)
                assert mod.l0._last_beta_preact is not None
                assert mod.l0._last_beta is not None
                assert mod.l0._last_y_delta is not None
                b_pre_s.append(float(mod.l0._last_beta_preact.abs().mean().item()))
                b_std_s.append(float(mod.l0._last_beta.std(correction=1).item()))
                d_rms_s.append(float(mod.l0._last_y_delta.pow(2).mean().sqrt().item()))
                gn0_s.append(step0_gn)
                gn4_s.append(step4_gn)
                gr_s.append(step4_gr)
                hm = mod.l0._last_beta.mean(dim=(0, 1)).tolist()
                sat_heads_total += sum(1 for v in hm if float(v) < 0.02 or float(v) > 1.98)
                b_mean_s.append(float(mod.l0._last_beta.mean().item()))
            del mod

        m_bpre = float(np.mean(b_pre_s))
        m_bstd = float(np.mean(b_std_s))
        m_drms = float(np.mean(d_rms_s))
        m_gn0 = float(np.mean(gn0_s))
        m_gn4 = float(np.mean(gn4_s))
        m_gr = float(np.mean(gr_s))
        metrics["mean_abs_beta_preact"].append(m_bpre)
        metrics["std_beta"].append(m_bstd)
        metrics["delta_out_rms"].append(m_drms)
        metrics["grad_norm"].append(m_gn4)
        grad_rms_list.append(m_gr)
        by_tier[tier] = {
            "d_model": int(V139_TIERS[tier]["d_model"]),
            "H_delta": int(V139_TIERS[tier]["H_delta"]),
            "mean_abs_beta_preact": m_bpre,
            "mean_beta": float(np.mean(b_mean_s)),
            "std_beta": m_bstd,
            "delta_out_rms": m_drms,
            "grad_norm": m_gn4,
            "grad_norm_step0": m_gn0,
            "grad_rms": m_gr,
        }

    spreads = {k: _spread_pct(v) for k, v in metrics.items()}
    max_spread = float(max(spreads.values()))
    passed = bool(max_spread < 15.0 and sat_heads_total == 0 and non_finite_count == 0)
    return {
        "passed": passed,
        "by_tier": by_tier,
        "spreads_pct": spreads,
        "grad_rms_spread_pct_info": _spread_pct(grad_rms_list),
        "max_spread_pct": max_spread,
        "threshold_pct": 15.0,
        "saturated_heads": int(sat_heads_total),
        "non_finite_count": int(non_finite_count),
    }


def _generate_mqar_p3_batch(
    batch_size: int,
    ctx_len: int,
    rng: np.random.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate MQAR + P3 sequences: 32 keys, 32 values, 8 bindings + 2 overwrites + 6 queries."""
    assert ctx_len == 128
    # Tokens: 0=PAD, 1=BOS, 2=EOS, 3=SEP, 4=ARROW, 5=QUERY
    # Keys: [16..48) (32 keys), Values: [48..80) (32 values), Filler: [80..511]
    arrow_id, query_id = 4, 5
    seq_arr = rng.integers(80, 512, size=(batch_size, ctx_len), dtype=np.int64)
    q_arrow_pos = np.zeros((batch_size, 6), dtype=np.int64)
    q_targets = np.zeros((batch_size, 6), dtype=np.int64)
    q_is_overwrite = np.zeros((batch_size, 6), dtype=bool)

    for b in range(batch_size):
        keys = rng.choice(np.arange(16, 48, dtype=np.int64), size=8, replace=False)
        vals = rng.choice(np.arange(48, 80, dtype=np.int64), size=10, replace=False)
        init_vals = vals[:8]
        over_vals = vals[8:10]
        ow_idx = rng.choice(np.arange(8, dtype=np.int64), size=2, replace=False)
        latest_val = init_vals.copy()
        latest_val[ow_idx[0]] = over_vals[0]
        latest_val[ow_idx[1]] = over_vals[1]

        # Place 8 initial bindings across positions 0..63 (step 8: [pos, pos+1, pos+2])
        for j in range(8):
            p = j * 8
            seq_arr[b, p] = keys[j]
            seq_arr[b, p + 1] = arrow_id
            seq_arr[b, p + 2] = init_vals[j]

        # Place 2 overwrites at positions 68 and 82
        for m, pos in enumerate((68, 82)):
            idx = int(ow_idx[m])
            seq_arr[b, pos] = keys[idx]
            seq_arr[b, pos + 1] = arrow_id
            seq_arr[b, pos + 2] = over_vals[m]

        # Select 4 untouched + 2 overwritten keys to query at positions 104..127 (6 * 4 = 24 tokens)
        untouched = [i for i in range(8) if i not in (int(ow_idx[0]), int(ow_idx[1]))]
        chosen_u = rng.choice(untouched, size=4, replace=False).tolist()
        q_keys_idx = chosen_u + [int(ow_idx[0]), int(ow_idx[1])]
        q_ow_flags = [False, False, False, False, True, True]
        perm = rng.permutation(6)
        for qi, pi in enumerate(perm):
            k_i = q_keys_idx[int(pi)]
            pos = 104 + qi * 4
            seq_arr[b, pos] = query_id
            seq_arr[b, pos + 1] = keys[k_i]
            seq_arr[b, pos + 2] = arrow_id
            seq_arr[b, pos + 3] = latest_val[k_i]
            q_arrow_pos[b, qi] = pos + 2
            q_targets[b, qi] = latest_val[k_i]
            q_is_overwrite[b, qi] = q_ow_flags[int(pi)]

    return (
        torch.from_numpy(seq_arr).to(device),
        torch.from_numpy(q_arrow_pos).to(device),
        torch.from_numpy(q_targets).to(device),
        torch.from_numpy(q_is_overwrite).to(device),
    )


def _eval_mqar_p3(
    model: torch.nn.Module,
    eval_batches: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
) -> dict[str, float]:
    model.eval()
    rec_correct = 0
    rec_total = 0
    ow_correct = 0
    ow_total = 0
    with torch.no_grad():
        for xb, q_pos, q_tgt, q_ow in eval_batches:
            lg, _ = model.forward_lm(xb)
            b_idx = torch.arange(xb.shape[0], device=xb.device).unsqueeze(1)
            q_lg = lg[b_idx, q_pos]
            pred = q_lg.argmax(dim=-1)
            ok = pred == q_tgt
            ow_correct += int((ok & q_ow).sum().item())
            ow_total += int(q_ow.sum().item())
            rec_correct += int((ok & (~q_ow)).sum().item())
            rec_total += int((~q_ow).sum().item())
    return {
        "recall_acc": float(rec_correct / max(1, rec_total)),
        "overwrite_acc": float(ow_correct / max(1, ow_total)),
    }


def run_n4_and_n5_mqar_and_f13(
    device: torch.device,
    n4_steps: int = 500,
    batch_size: int = 16,
    n5_lm_steps: int = 60,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """N4: Head-to-head v1.39 vs v1.38 MQAR+P3; N5: F13 stationary-mean L0-wipe recovery proof."""
    enforce_strict_fp32()
    eval_rng = np.random.default_rng(77777)
    eval_batches = [_generate_mqar_p3_batch(batch_size, 128, eval_rng, device) for _ in range(4)]

    results: dict[str, Any] = {}
    trained_v139: IMMPureLM_v1_39 | None = None

    for tag in ("v1_38", "v1_39"):
        _configure_determinism(101)
        train_rng = np.random.default_rng(10101)
        if tag == "v1_38":
            mod: torch.nn.Module = build_v138_model(
                "arch5_dft64_2rot1stat_bbarneg_par_l1_tied_p1",
                tier_name="M_1M",
                device=device,
                vocab_size=512,
                enforce_band=True,
            )
            opt = _build_v138_stage_e_opt(mod, lr_base=0.0028, weight_decay=0.01)
        else:
            mod = build_v139_model(tier_name="M_1M", device=device, vocab_size=512, enforce_band=True)
            opt = build_mup_optimizer_v1_39(mod, lr_base=0.0028, weight_decay=0.01)

        t0 = time.perf_counter()
        final_loss = 0.0
        mod.train()
        for _ in range(int(n4_steps)):
            xb, q_pos, q_tgt, _ = _generate_mqar_p3_batch(batch_size, 128, train_rng, device)
            opt.zero_grad(set_to_none=True)
            lg, _ = mod.forward_lm(xb)
            b_idx = torch.arange(xb.shape[0], device=device).unsqueeze(1)
            q_lg = lg[b_idx, q_pos]
            loss = F.cross_entropy(q_lg.reshape(-1, lg.shape[-1]), q_tgt.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
            opt.step()
            final_loss = float(loss.item())
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        wall_s = float(time.perf_counter() - t0)
        step_ms = (wall_s * 1000.0) / float(max(1, int(n4_steps)))
        acc_m = _eval_mqar_p3(mod, eval_batches)
        results[tag] = {
            "recall_acc": acc_m["recall_acc"],
            "overwrite_acc": acc_m["overwrite_acc"],
            "final_query_loss": final_loss,
            "step_ms": step_ms,
            "wall_s": wall_s,
        }
        if tag == "v1_39":
            assert isinstance(mod, IMMPureLM_v1_39)
            trained_v139 = mod
        else:
            del mod

    assert trained_v139 is not None
    r38 = results["v1_38"]
    r39 = results["v1_39"]
    delta_rec = (r39["recall_acc"] - r38["recall_acc"]) * 100.0
    delta_ow = (r39["overwrite_acc"] - r38["overwrite_acc"]) * 100.0
    speed_ratio = r39["step_ms"] / max(1e-6, r38["step_ms"])
    n4_passed = bool(
        int(n4_steps) >= 250
        and (delta_rec >= 15.0 or delta_ow >= 15.0)
        and speed_ratio <= 1.35
    )
    n4_report = {
        "passed": n4_passed,
        "status": f"FULL_{int(n4_steps)}_STEPS" if int(n4_steps) >= 250 else f"SMOKE_{int(n4_steps)}_STEPS_ONLY_NEEDS_CUDA0",
        "steps": int(n4_steps),
        "batch_size": int(batch_size),
        "ctx_len": 128,
        "n_keys": 32,
        "n_values": 32,
        "device": str(device),
        "v1_38_recall_acc": r38["recall_acc"],
        "v1_38_overwrite_acc": r38["overwrite_acc"],
        "v1_38_final_loss": r38["final_query_loss"],
        "v1_39_recall_acc": r39["recall_acc"],
        "v1_39_overwrite_acc": r39["overwrite_acc"],
        "v1_39_final_loss": r39["final_query_loss"],
        "delta_recall_pts": float(delta_rec),
        "delta_overwrite_pts": float(delta_ow),
        "step_ms_v1_38": r38["step_ms"],
        "step_ms_v1_39": r39["step_ms"],
        "step_time_ratio_v1_39_vs_v1_38": float(speed_ratio),
    }

    # N5a: MQAR Causal-Ablation Readout on trained N4 v1.39 model (proves L0 Delta state is causally load-bearing)
    trained_v139.eval()
    mqar_int_sum = 0.0
    mqar_cld_sum = 0.0
    mqar_cnt = 0
    with torch.no_grad():
        for xb, _, _, _ in eval_batches:
            prefix = xb[:, :-1]
            target = xb[:, -1]
            st_intact = trained_v139.encode_prefix(prefix)
            st_cold = trained_v139.cold_zero_l0(st_intact)
            lg_intact = trained_v139.next_token_logits_from_session(st_intact)
            lg_cold = trained_v139.next_token_logits_from_session(st_cold)
            mqar_int_sum += float(F.cross_entropy(lg_intact, target, reduction="sum").item())
            mqar_cld_sum += float(F.cross_entropy(lg_cold, target, reduction="sum").item())
            mqar_cnt += int(target.numel())
    mqar_nll_intact = mqar_int_sum / max(1, mqar_cnt)
    mqar_nll_cold = mqar_cld_sum / max(1, mqar_cnt)
    mqar_l0_ablation_delta_nll = mqar_nll_cold - mqar_nll_intact

    # N5b: F13 stationary_mean_l0 distribution-shift rescue on general next-token LM continuation
    _configure_determinism(202)
    corpus_dir = Path("/data/imm_v1_38_stage_e_general_corpus")
    val_bin = corpus_dir / "val_mixed.bin"
    if not val_bin.exists():
        val_bin = corpus_dir / "val.bin"

    lm_seq_len = 64
    lm_bs = 8
    lm_rng = np.random.default_rng(20202)
    if val_bin.exists():
        mm_val = np.memmap(val_bin, dtype=np.uint16, mode="r")
        lm_vocab = 16384
        split_idx = int(mm_val.size * 0.75)
        lm_source = val_bin.name
    else:
        mm_val = None
        lm_vocab = 512
        split_idx = 0
        lm_source = "synthetic_smooth_ar_fallback"

    def _sample_lm_batch(is_eval: bool = False, batch_idx: int = 0) -> torch.Tensor:
        if mm_val is not None:
            if is_eval:
                base = split_idx + batch_idx * lm_bs * lm_seq_len
                arr = np.stack(
                    [np.asarray(mm_val[base + j * lm_seq_len : base + (j + 1) * lm_seq_len], dtype=np.int64) for j in range(lm_bs)],
                    axis=0,
                )
            else:
                hi = split_idx - lm_seq_len - 1
                starts = lm_rng.integers(0, hi, size=lm_bs, endpoint=False)
                arr = np.stack([np.asarray(mm_val[int(s) : int(s) + lm_seq_len], dtype=np.int64) for s in starts], axis=0)
            return torch.from_numpy(arr).to(device)
        arr = np.zeros((lm_bs, lm_seq_len), dtype=np.int64)
        for b in range(lm_bs):
            cur = int(lm_rng.integers(8, lm_vocab))
            for t in range(lm_seq_len):
                cur = 8 + ((cur - 8 + 3 + int(lm_rng.integers(0, 2))) % (lm_vocab - 8))
                arr[b, t] = cur
        return torch.from_numpy(arr).to(device)

    m_lm = build_v139_model(tier_name="M_1M", device=device, vocab_size=lm_vocab, enforce_band=True)
    opt_lm = build_mup_optimizer_v1_39(m_lm, lr_base=0.0028, weight_decay=0.01)
    m_lm.train()
    for _ in range(int(n5_lm_steps)):
        xb_lm = _sample_lm_batch(is_eval=False)
        opt_lm.zero_grad(set_to_none=True)
        lg_lm, _ = m_lm.forward_lm(xb_lm)
        loss_lm = F.cross_entropy(lg_lm[:, :-1].reshape(-1, lm_vocab), xb_lm[:, 1:].reshape(-1))
        loss_lm.backward()
        torch.nn.utils.clip_grad_norm_(m_lm.parameters(), 1.0)
        opt_lm.step()

    m_lm.eval()
    stat_l0_norm = float(m_lm.stationary_mean_l0.norm().item())
    stat_l0_finite = bool(torch.isfinite(m_lm.stationary_mean_l0).all().item())
    l1_preserved_max_diff = 0.0
    nll_intact_sum = 0.0
    nll_cold_sum = 0.0
    nll_reset_sum = 0.0
    tok_cnt = 0
    with torch.no_grad():
        for bi in range(4):
            xb_ev = _sample_lm_batch(is_eval=True, batch_idx=bi)
            prefix = xb_ev[:, :-1]
            target = xb_ev[:, -1]
            st_intact = m_lm.encode_prefix(prefix)
            st_cold = m_lm.cold_zero_l0(st_intact)
            st_reset = m_lm.reset_l0_with_stationary_mean(st_intact)

            l1_diff_h = float((st_reset["h_l1_last"] - st_intact["h_l1_last"]).abs().max().item())
            if l1_diff_h > l1_preserved_max_diff:
                l1_preserved_max_diff = l1_diff_h
            for t_i, t_r in zip(st_intact["layer_states"][0], st_reset["layer_states"][0]):
                if t_i.dtype == torch.bool:
                    d_l1 = 0.0 if bool(torch.equal(t_r, t_i)) else 1.0
                else:
                    d_l1 = float((t_r - t_i).abs().max().item())
                if d_l1 > l1_preserved_max_diff:
                    l1_preserved_max_diff = d_l1

            lg_intact = m_lm.next_token_logits_from_session(st_intact)
            lg_cold = m_lm.next_token_logits_from_session(st_cold)
            lg_reset = m_lm.next_token_logits_from_session(st_reset)

            nll_intact_sum += float(F.cross_entropy(lg_intact, target, reduction="sum").item())
            nll_cold_sum += float(F.cross_entropy(lg_cold, target, reduction="sum").item())
            nll_reset_sum += float(F.cross_entropy(lg_reset, target, reduction="sum").item())
            tok_cnt += int(target.numel())
    del m_lm

    nll_intact = nll_intact_sum / max(1, tok_cnt)
    nll_cold = nll_cold_sum / max(1, tok_cnt)
    nll_reset = nll_reset_sum / max(1, tok_cnt)
    cold_wipe_shock_nll = float(nll_cold - nll_intact)
    if cold_wipe_shock_nll > 0.5:
        rescue_pct: float | None = float(((nll_cold - nll_reset) / cold_wipe_shock_nll) * 100.0)
        no_cold_explosion_verified = False
        lm_cont_safe = bool((nll_reset <= nll_intact + 0.5) and (rescue_pct >= 85.0))
    else:
        rescue_pct = None
        no_cold_explosion_verified = True
        lm_cont_safe = bool(nll_reset <= nll_intact + 0.5)

    n5_passed = bool(
        int(n4_steps) >= 250
        and int(n5_lm_steps) >= 60
        and mqar_l0_ablation_delta_nll >= 0.5
        and l1_preserved_max_diff == 0.0
        and stat_l0_finite
        and stat_l0_norm > 0.0
        and lm_cont_safe
    )
    n5_report = {
        "passed": n5_passed,
        "status": f"TRAINED_N4_{int(n4_steps)}_N5_{int(n5_lm_steps)}" if (int(n4_steps) >= 250 and int(n5_lm_steps) >= 60) else f"SMOKE_N4_{int(n4_steps)}_N5_{int(n5_lm_steps)}_NEEDS_CUDA0",
        "lm_source": lm_source,
        "lm_steps": int(n5_lm_steps),
        "mqar_nll_intact": float(mqar_nll_intact),
        "mqar_nll_cold_zero_l0": float(mqar_nll_cold),
        "mqar_l0_ablation_delta_nll": float(mqar_l0_ablation_delta_nll),
        "l1_preserved_max_diff": float(l1_preserved_max_diff),
        "stationary_mean_l0_norm": float(stat_l0_norm),
        "stationary_mean_l0_finite": stat_l0_finite,
        "nll_intact": float(nll_intact),
        "nll_cold_zero_l0": float(nll_cold),
        "nll_reset_stationary_mean": float(nll_reset),
        "cold_wipe_shock_nll": cold_wipe_shock_nll,
        "shock_rescued_pct": rescue_pct,
        "no_cold_explosion_verified": no_cold_explosion_verified,
        "threshold_pct": 85.0,
    }
    return n4_report, n5_report


def run_all_napkin_probes(
    device_str: str = "auto",
    n4_steps: int = 500,
    n4_batch_size: int = 16,
    n5_lm_steps: int = 60,
    out_path: Path = PUBLIC_V139_DIR / "napkin_probes_1_39.json",
) -> dict[str, Any]:
    s = str(device_str or "auto").strip().lower()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu") if s == "auto" else torch.device(device_str)
    if dev.type == "cuda":
        apply_vram_fraction_from_env(dev)

    n1 = run_n1_o1_ast_param_parity(dev)
    n2 = run_n2_exactness_grad_repeat_session(dev)
    n3 = run_n3_mup_width_invariance(dev)
    n4, n5 = run_n4_and_n5_mqar_and_f13(
        dev, n4_steps=n4_steps, batch_size=n4_batch_size, n5_lm_steps=n5_lm_steps
    )

    report = {
        "schema": "imm_v1_39_napkin_probes_v1",
        "signed_by_model": SIGNED_BY_MODEL,
        "timestamp_utc": utc_now_iso(),
        "device": str(dev),
        "N1_o1_ast_param_parity": n1,
        "N2_exactness_grad_repeat_session": n2,
        "N3_mup_width_invariance": n3,
        "N4_mqar_p3_head_to_head": n4,
        "N5_f13_stationary_mean_recovery": n5,
        "all_passed": bool(n1["passed"] and n2["passed"] and n3["passed"] and n4["passed"] and n5["passed"]),
    }
    _assert_no_home_leaks(report)
    atomic_write_json(out_path, report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="IMM v1.39 Stage-0 Napkin Diagnostic Suite (N1..N5)")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--n4-steps", type=int, default=500)
    parser.add_argument("--n4-batch-size", type=int, default=16)
    parser.add_argument("--n5-lm-steps", type=int, default=60)
    parser.add_argument("--out", type=str, default=str(PUBLIC_V139_DIR / "napkin_probes_1_39.json"))
    args = parser.parse_args()

    rep = run_all_napkin_probes(
        device_str=args.device,
        n4_steps=args.n4_steps,
        n4_batch_size=args.n4_batch_size,
        n5_lm_steps=args.n5_lm_steps,
        out_path=Path(args.out),
    )
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
