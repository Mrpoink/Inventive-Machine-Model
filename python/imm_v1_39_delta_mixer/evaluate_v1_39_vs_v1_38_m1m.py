"""Read-Only Statistical A/B Comparator & Post-M_1M Diagnostic Evaluator (IMM v1.39 vs v1.38).

Runs strictly read-only against /data/imm_v1_39_stage_e_run and /data/imm_v1_38_stage_e_run:
1. 3-seed (s101, s102, s103) + s101_repeat statistical comparison (ddof=1 mean +/- SD, paired deltas,
   and bit-exact repeat diff check across result JSON + checkpoint weights).
2. Post-M_1M mechanistic diagnostics (zero_grad_enforced=True, strict_load=True) on s101:
   - F7-v139 Branch Knockout: intact vs zero Branch A (Low-Freq SO(2)+WY) vs zero Branch B (Delta Mixer)
     on natural text (val_mixed) and code (test_code).
   - F13-v139 Converged L0-Wipe Recovery: intact vs cold_zero_l0 vs reset_l0_with_stationary_mean.
   - P3-v139 Zero-Grad Multi-Turn Fact Overwrite & MQAR: v1.39 M_1M s101 vs v1.38 M_1M s101.
3. Explicit Graduation Gate to XL_10M -> XXL_30M:
   graduate_to_xl_10m = (v139_val_mixed_mean < v138_val_mixed_mean AND repeat_exact_0
                         AND branch_delta_active AND zero_nan).
4. Supports --smoke for fast CPU unit verification on tiny synthetic checkpoints.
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
import json
import math
from pathlib import Path
import random
import tempfile
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from imm_v1_38_precursor.models_1_38 import (
    _Wave5ParallelIMMDualBaseLM,
    build_v138_model,
)
from imm_v1_38_precursor.telemetry_1_38 import mean_std_ddof1
from imm_v1_38_stage_d.session_persistence import (
    advance_session_prefix,
    init_session_state,
    next_token_logits_from_session,
)
from imm_v1_38_stage_e.chat_session_cli import StageEPlainChatCodec
from imm_v1_38_stage_e.e2_evaluators import assert_zero_grad_eval
from imm_v1_38_stage_e.run_stage_e_general_lm import DEFAULT_STAGE_E_RUN_DIR
from imm_v1_38_stage_e.stage_e_corpus import (
    DEFAULT_STAGE_E_CORPUS_DIR,
    DEFAULT_TOKENIZER_PUBLIC_PATH,
    atomic_write_json,
    utc_now_iso,
)
from imm_v1_39_delta_mixer import SIGNED_BY_MODEL, VOCAB_SIZE_E
from imm_v1_39_delta_mixer.models_1_39 import (
    IMMPureLM_v1_39,
    apply_vram_fraction_from_env,
    build_v139_model,
    enforce_strict_fp32,
)
from imm_v1_39_delta_mixer.run_stage_e_v1_39 import DEFAULT_STAGE_E_V139_RUN_DIR

V138_IMM_CANDIDATE = "arch5_dft64_2rot1stat_bbarneg_par_l1_tied_p1"
SEEDS_3 = (101, 102, 103)

METRIC_SPECS: tuple[tuple[str, str], ...] = (
    ("val_mixed_ppl", "lower"),
    ("test_web_edu_ppl", "lower"),
    ("test_code_ppl", "lower"),
    ("test_math_ppl", "lower"),
    ("test_chat_ppl", "lower"),
    ("blimp_macro_acc", "higher"),
    ("blimp_micro_acc", "higher"),
    ("piqa_acc_norm", "higher"),
    ("arc_easy_acc_norm", "higher"),
    ("lambada_em", "higher"),
    ("lambada_final_tok_ppl", "lower"),
    ("lambada_final_word_ppl", "lower"),
    ("o1_state_bytes", "match"),
    ("train_wall_s", "lower"),
    ("tokens_per_s", "higher"),
    ("final_step_loss", "lower"),
)

P3_FACT_SCENARIOS: tuple[tuple[str, str, str], ...] = (
    ("VaultKey", "amber", "cobalt"),
    ("BadgeCode", "silver", "crimson"),
    ("DockGate", "north", "harbor"),
    ("ArchiveBox", "cedar", "granite"),
)


def _configure_determinism(seed: int = 101) -> None:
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


def _resolve_device(device_str: str) -> torch.device:
    s = str(device_str or "auto").strip().lower()
    if s == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)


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


def _all_finite(obj: Any) -> bool:
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return True
    if isinstance(obj, (int, float)):
        return math.isfinite(float(obj))
    if isinstance(obj, dict):
        return all(_all_finite(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return all(_all_finite(v) for v in obj)
    return True


def _safe_exp_ppl(nll: float) -> float:
    if not math.isfinite(nll):
        return float("inf")
    if nll > 50.0:
        return float("inf")
    return float(math.exp(nll))


def _job_id_for(arm: str, seed_tag: str) -> str:
    if arm == "v1_39":
        return f"e1_v139_M1M_s{seed_tag}"
    if arm == "v1_38":
        return f"e1_anchor_M1M_IMM-PureLM_s{seed_tag}"
    raise ValueError(f"Unknown arm={arm!r}")


def _extract_job_metrics(res: dict[str, Any]) -> dict[str, float]:
    e2 = res["e2_metrics"]
    hp = e2["heldout_ppl"]
    wall_s = float(res["train_wall_s"])
    toks = float(res["tokens_done"])
    step_losses = res.get("step_losses") or []
    final_loss = float(step_losses[-1]) if step_losses else float("nan")
    return {
        "val_mixed_ppl": float(hp["val_mixed"]["ppl"]),
        "test_web_edu_ppl": float(hp["test_web_edu"]["ppl"]),
        "test_code_ppl": float(hp["test_code"]["ppl"]),
        "test_math_ppl": float(hp["test_math"]["ppl"]),
        "test_chat_ppl": float(hp["test_chat"]["ppl"]),
        "blimp_macro_acc": float(e2["blimp"]["macro_accuracy"]),
        "blimp_micro_acc": float(e2["blimp"]["micro_accuracy"]),
        "piqa_acc_norm": float(e2["piqa"]["acc_norm"]),
        "arc_easy_acc_norm": float(e2["arc_easy"]["acc_norm"]),
        "lambada_em": float(e2["lambada"]["exact_match_accuracy"]),
        "lambada_final_tok_ppl": float(e2["lambada"]["final_token_ppl"]),
        "lambada_final_word_ppl": float(e2["lambada"]["final_word_ppl"]),
        "o1_state_bytes": float(res["o1_state_bytes"]),
        "o1_byte_diff": float(res["o1_byte_diff"]),
        "train_wall_s": wall_s,
        "tokens_per_s": float(toks / wall_s) if wall_s > 0.0 else 0.0,
        "final_step_loss": final_loss,
    }


def _load_arm_jobs(run_dir: Path, arm: str) -> dict[str, dict[str, Any]]:
    jobs_root = run_dir / "jobs"
    loaded: dict[str, dict[str, Any]] = {}
    for seed_tag in ("101", "102", "103", "101_repeat"):
        jid = _job_id_for(arm, seed_tag)
        jdir = jobs_root / jid
        res_path = jdir / "result.json"
        if not res_path.exists():
            raise FileNotFoundError(f"Missing finished {arm} result.json: {res_path}")
        res = json.loads(res_path.read_text(encoding="utf-8"))
        ckpt_path = jdir / "ckpts" / "ckpt_latest.pt"
        loaded[seed_tag] = {
            "job_id": jid,
            "result": res,
            "metrics": _extract_job_metrics(res),
            "ckpt_path": ckpt_path if ckpt_path.exists() else None,
        }
    return loaded


def _compare_repeat_pair(
    base_entry: dict[str, Any],
    repeat_entry: dict[str, Any],
    *,
    compare_ckpt_weights: bool = True,
) -> dict[str, Any]:
    m_a = base_entry["metrics"]
    m_b = repeat_entry["metrics"]
    eval_keys = [k for k, _ in METRIC_SPECS if k not in ("train_wall_s", "tokens_per_s")]
    metric_diffs = {k: abs(float(m_a[k]) - float(m_b[k])) for k in eval_keys}
    max_metric_diff = max(metric_diffs.values()) if metric_diffs else 0.0

    losses_a = base_entry["result"].get("step_losses") or []
    losses_b = repeat_entry["result"].get("step_losses") or []
    if len(losses_a) != len(losses_b):
        max_loss_diff = float("inf")
    elif not losses_a:
        max_loss_diff = 0.0
    else:
        max_loss_diff = max(abs(float(a) - float(b)) for a, b in zip(losses_a, losses_b))

    ckpt_param_diff: float | None = None
    ckpt_keys_match: bool | None = None
    ck_a_path = base_entry.get("ckpt_path")
    ck_b_path = repeat_entry.get("ckpt_path")
    if compare_ckpt_weights and ck_a_path is not None and ck_b_path is not None:
        ck_a = torch.load(ck_a_path, map_location="cpu", weights_only=False)
        ck_b = torch.load(ck_b_path, map_location="cpu", weights_only=False)
        sd_a = ck_a["model"]
        sd_b = ck_b["model"]
        ckpt_keys_match = list(sd_a.keys()) == list(sd_b.keys())
        max_p = 0.0
        if ckpt_keys_match:
            for k in sd_a:
                ta = sd_a[k]
                tb = sd_b[k]
                if ta.shape != tb.shape:
                    max_p = float("inf")
                    break
                if ta.dtype == torch.bool:
                    d = 0.0 if bool(torch.equal(ta, tb)) else 1.0
                else:
                    d = float((ta.to(dtype=torch.float64) - tb.to(dtype=torch.float64)).abs().max().item()) if ta.numel() > 0 else 0.0
                if d > max_p:
                    max_p = d
        else:
            max_p = float("inf")
        ckpt_param_diff = max_p

    o1_diff_ok = (
        int(base_entry["result"].get("o1_byte_diff", -1)) == 0
        and int(repeat_entry["result"].get("o1_byte_diff", -1)) == 0
    )
    exact_zero = bool(
        max_metric_diff == 0.0
        and max_loss_diff == 0.0
        and o1_diff_ok
        and (ckpt_param_diff is None or (ckpt_keys_match and ckpt_param_diff == 0.0))
    )
    return {
        "exact_zero": exact_zero,
        "max_eval_metric_diff": float(max_metric_diff),
        "per_metric_diff": metric_diffs,
        "max_step_loss_diff": float(max_loss_diff),
        "ckpt_keys_match": ckpt_keys_match,
        "max_ckpt_param_diff": ckpt_param_diff,
        "o1_byte_diff_zero": o1_diff_ok,
    }


def _summarize_ab_metrics(
    jobs_v139: dict[str, dict[str, Any]],
    jobs_v138: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    metrics_out: dict[str, Any] = {}
    for key, direction in METRIC_SPECS:
        vals_39 = [float(jobs_v139[str(s)]["metrics"][key]) for s in SEEDS_3]
        vals_38 = [float(jobs_v138[str(s)]["metrics"][key]) for s in SEEDS_3]
        paired = [a - b for a, b in zip(vals_39, vals_38)]
        s39 = mean_std_ddof1(vals_39)
        s38 = mean_std_ddof1(vals_38)
        sp = mean_std_ddof1(paired)
        rel_pct = ((s39["mean"] - s38["mean"]) / s38["mean"] * 100.0) if abs(s38["mean"]) > 1e-12 else 0.0
        improved: bool | None = None
        if direction == "lower":
            improved = bool(s39["mean"] < s38["mean"])
        elif direction == "higher":
            improved = bool(s39["mean"] > s38["mean"])
        metrics_out[key] = {
            "direction": direction,
            "v1_39": {
                **s39,
                "per_seed": {str(s): v for s, v in zip(SEEDS_3, vals_39)},
            },
            "v1_38": {
                **s38,
                "per_seed": {str(s): v for s, v in zip(SEEDS_3, vals_38)},
            },
            "paired_delta_v139_minus_v138": {
                **sp,
                "per_seed": {str(s): v for s, v in zip(SEEDS_3, paired)},
                "rel_pct": float(rel_pct),
            },
            "v139_better": improved,
        }
    return metrics_out


def _load_strict_model_from_ckpt(
    *,
    arm: str,
    ckpt_path: Path,
    tier_name: str,
    device: torch.device,
) -> nn.Module:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if arm == "v1_39":
        model: nn.Module = build_v139_model(
            tier_name=tier_name, device=device, vocab_size=VOCAB_SIZE_E, enforce_band=True
        )
    elif arm == "v1_38":
        model = build_v138_model(
            V138_IMM_CANDIDATE,
            tier_name=tier_name,
            device=device,
            vocab_size=VOCAB_SIZE_E,
            enforce_band=True,
        )
    else:
        raise ValueError(f"Unsupported arm={arm!r}")
    model.load_state_dict(ck["model"], strict=True)
    model.eval()
    return model


def _load_eval_windows(
    bin_path: Path | None,
    *,
    n_seqs: int,
    seq_len: int,
    device: torch.device,
    seed: int,
) -> torch.Tensor:
    if bin_path is not None and bin_path.exists():
        mm = np.memmap(bin_path, dtype=np.uint16, mode="r")
        total = int(mm.size)
        if total >= n_seqs * seq_len:
            stride = total // (n_seqs + 1)
            if stride < seq_len:
                stride = seq_len
            seqs: list[np.ndarray] = []
            for idx in range(n_seqs):
                start = idx * stride
                if start + seq_len > total:
                    start = total - seq_len
                seqs.append(np.asarray(mm[start : start + seq_len], dtype=np.int64))
            return torch.from_numpy(np.stack(seqs, axis=0)).to(device)
    rng = np.random.default_rng(int(seed))
    arr = rng.integers(100, VOCAB_SIZE_E - 100, size=(n_seqs, seq_len), dtype=np.int64)
    return torch.from_numpy(arr).to(device)


def _eval_lm_nll(model: IMMPureLM_v1_39, xb: torch.Tensor) -> tuple[float, dict[str, float]]:
    lg, _ = model.forward_lm(xb)
    pred = lg[:, :-1, :].reshape(-1, lg.shape[-1])
    tgt = xb[:, 1:].reshape(-1)
    nll = float(F.cross_entropy(pred, tgt, reduction="mean").item())
    y_rot = model.l0._last_y_rot
    y_delta = model.l0._last_y_delta
    alpha = model.l0._last_alpha
    beta = model.l0._last_beta
    tel = {
        "y_rot_rms": float(y_rot.pow(2).mean().sqrt().item()) if y_rot is not None else 0.0,
        "y_delta_rms": float(y_delta.pow(2).mean().sqrt().item()) if y_delta is not None else 0.0,
        "alpha_mean": float(alpha.mean().item()) if alpha is not None else 0.0,
        "beta_mean": float(beta.mean().item()) if beta is not None else 0.0,
    }
    return nll, tel


def run_f7_branch_knockout(
    model_v139: IMMPureLM_v1_39,
    *,
    corpus_dir: Path | None,
    device: torch.device,
    smoke: bool = False,
) -> dict[str, Any]:
    """F7-v139: Knockout Branch A (SO(2)+WY) vs Branch B (Fast Delta Mixer) under zero_grad."""
    n_seqs = 2 if smoke else 16
    seq_len = 32 if smoke else 512

    val_path = (corpus_dir / "val.bin") if corpus_dir is not None else None
    code_path = (corpus_dir / "test_code.bin") if corpus_dir is not None else None
    domains = {
        "val_mixed": _load_eval_windows(val_path, n_seqs=n_seqs, seq_len=seq_len, device=device, seed=701),
        "test_code": _load_eval_windows(code_path, n_seqs=n_seqs, seq_len=seq_len, device=device, seed=702),
    }

    def _run_f7(mod: IMMPureLM_v1_39) -> dict[str, Any]:
        out_domains: dict[str, Any] = {}
        for dom_name, xb in domains.items():
            nll_intact, tel_intact = _eval_lm_nll(mod, xb)

            def _zero_hook(_module: nn.Module, _inp: Any, output: torch.Tensor) -> torch.Tensor:
                return torch.zeros_like(output)

            h_a = mod.l0.ln_rot.register_forward_hook(_zero_hook)
            try:
                nll_zero_a, _ = _eval_lm_nll(mod, xb)
            finally:
                h_a.remove()

            h_b = mod.l0.ln_delta.register_forward_hook(_zero_hook)
            try:
                nll_zero_b, _ = _eval_lm_nll(mod, xb)
            finally:
                h_b.remove()

            delta_a = float(nll_zero_a - nll_intact)
            delta_b = float(nll_zero_b - nll_intact)
            out_domains[dom_name] = {
                "n_seqs": int(xb.shape[0]),
                "seq_len": int(xb.shape[1]),
                "nll_intact": nll_intact,
                "ppl_intact": _safe_exp_ppl(nll_intact),
                "nll_zero_branch_a_rot": nll_zero_a,
                "ppl_zero_branch_a_rot": _safe_exp_ppl(nll_zero_a),
                "nll_zero_branch_b_delta": nll_zero_b,
                "ppl_zero_branch_b_delta": _safe_exp_ppl(nll_zero_b),
                "delta_nll_zero_branch_a": delta_a,
                "delta_nll_zero_branch_b": delta_b,
                "branch_a_load_bearing": bool(delta_a > 0.0),
                "branch_b_load_bearing": bool(delta_b > 0.0),
                "intact_telemetry": tel_intact,
            }
        branch_a_active = all(d["branch_a_load_bearing"] for d in out_domains.values())
        branch_delta_active = all(d["branch_b_load_bearing"] for d in out_domains.values())
        return {
            "domains": out_domains,
            "branch_a_active": bool(branch_a_active),
            "branch_delta_active": bool(branch_delta_active),
            "both_branches_load_bearing": bool(branch_a_active and branch_delta_active),
        }

    res, zg = assert_zero_grad_eval(model_v139, _run_f7)
    res["zero_grad_enforced"] = bool(zg["zero_grad_verified"])
    res["param_sha256"] = zg["param_sha256"]
    return res


def run_f13_l0_wipe_recovery(
    model_v139: IMMPureLM_v1_39,
    *,
    corpus_dir: Path | None,
    device: torch.device,
    smoke: bool = False,
) -> dict[str, Any]:
    """F13-v139: Converged L0-wipe recovery (intact vs cold_zero_l0 vs reset_l0_with_stationary_mean)."""
    n_seqs = 4 if smoke else 32
    seq_len = 32 if smoke else 256
    cont_len = 8 if smoke else 16
    val_path = (corpus_dir / "val.bin") if corpus_dir is not None else None
    xb_all = _load_eval_windows(val_path, n_seqs=n_seqs, seq_len=seq_len, device=device, seed=1301)

    def _run_f13(mod: IMMPureLM_v1_39) -> dict[str, Any]:
        stat_l0_norm = float(mod.stationary_mean_l0.norm().item())
        stat_srot_norm = float(mod.stationary_mean_srot.norm().item())
        ema_steps = int(mod._stationary_ema_steps.item())
        stat_finite = bool(
            torch.isfinite(mod.stationary_mean_l0).all().item()
            and torch.isfinite(mod.stationary_mean_srot).all().item()
        )

        # 1. Immediate next-token evaluation (matches Stage-0 N5b protocol)
        imm_intact_sum = 0.0
        imm_cold_sum = 0.0
        imm_reset_sum = 0.0
        imm_cnt = 0
        l1_preserved_max_diff = 0.0

        # 2. Multi-token continuation post-wipe
        cont_intact_sum = 0.0
        cont_cold_sum = 0.0
        cont_reset_sum = 0.0
        cont_cnt = 0

        bs_eval = 4 if smoke else 8
        for start in range(0, xb_all.shape[0], bs_eval):
            xb = xb_all[start : start + bs_eval]
            prefix = xb[:, :-1]
            target = xb[:, -1]
            st_intact = mod.encode_prefix(prefix)
            st_cold = mod.cold_zero_l0(st_intact)
            st_reset = mod.reset_l0_with_stationary_mean(st_intact)

            dh = float((st_reset["h_l1_last"] - st_intact["h_l1_last"]).abs().max().item())
            if dh > l1_preserved_max_diff:
                l1_preserved_max_diff = dh
            for ti, tr in zip(st_intact["layer_states"][0], st_reset["layer_states"][0]):
                if ti.dtype == torch.bool:
                    dl = 0.0 if bool(torch.equal(tr, ti)) else 1.0
                else:
                    dl = float((tr - ti).abs().max().item())
                if dl > l1_preserved_max_diff:
                    l1_preserved_max_diff = dl

            lg_i = mod.next_token_logits_from_session(st_intact)
            lg_c = mod.next_token_logits_from_session(st_cold)
            lg_r = mod.next_token_logits_from_session(st_reset)
            imm_intact_sum += float(F.cross_entropy(lg_i, target, reduction="sum").item())
            imm_cold_sum += float(F.cross_entropy(lg_c, target, reduction="sum").item())
            imm_reset_sum += float(F.cross_entropy(lg_r, target, reduction="sum").item())
            imm_cnt += int(target.numel())

            pfx_c = xb[:, :-cont_len]
            suf_tgt = xb[:, -cont_len:]
            st_ci = mod.encode_prefix(pfx_c)
            st_cc = mod.cold_zero_l0(st_ci)
            st_cr = mod.reset_l0_with_stationary_mean(st_ci)

            for label, st_var in (("intact", st_ci), ("cold", st_cc), ("reset", st_cr)):
                lg0 = mod.next_token_logits_from_session(st_var).unsqueeze(1)
                if cont_len > 1:
                    lg_rest, _ = mod.advance_session(st_var, suf_tgt[:, :-1])
                    lg_seq = torch.cat([lg0, lg_rest], dim=1)
                else:
                    lg_seq = lg0
                nll_s = float(
                    F.cross_entropy(lg_seq.reshape(-1, lg_seq.shape[-1]), suf_tgt.reshape(-1), reduction="sum").item()
                )
                if label == "intact":
                    cont_intact_sum += nll_s
                elif label == "cold":
                    cont_cold_sum += nll_s
                else:
                    cont_reset_sum += nll_s
            cont_cnt += int(suf_tgt.numel())

        nll_i = imm_intact_sum / float(imm_cnt)
        nll_c = imm_cold_sum / float(imm_cnt)
        nll_r = imm_reset_sum / float(imm_cnt)
        shock = float(nll_c - nll_i)
        rescued_pct: float | None = float(((nll_c - nll_r) / shock) * 100.0) if shock > 0.0 else None

        cn_i = cont_intact_sum / float(cont_cnt)
        cn_c = cont_cold_sum / float(cont_cnt)
        cn_r = cont_reset_sum / float(cont_cnt)
        c_shock = float(cn_c - cn_i)
        c_rescued: float | None = float(((cn_c - cn_r) / c_shock) * 100.0) if c_shock > 0.0 else None

        return {
            "n_seqs": int(xb_all.shape[0]),
            "seq_len": int(xb_all.shape[1]),
            "stationary_ema_steps": ema_steps,
            "stationary_mean_l0_norm": stat_l0_norm,
            "stationary_mean_srot_norm": stat_srot_norm,
            "stationary_mean_finite": stat_finite,
            "l1_preserved_max_diff": float(l1_preserved_max_diff),
            "immediate_next_token": {
                "nll_intact": nll_i,
                "nll_cold_zero_l0": nll_c,
                "nll_reset_stationary_mean": nll_r,
                "cold_wipe_shock_nll": shock,
                "shock_rescued_pct": rescued_pct,
                "reset_beats_cold": bool(nll_r < nll_c),
                "safe_within_0_5_nats": bool(nll_r <= nll_i + 0.5),
            },
            "continuation": {
                "cont_tokens": int(cont_len),
                "nll_intact": cn_i,
                "nll_cold_zero_l0": cn_c,
                "nll_reset_stationary_mean": cn_r,
                "cold_wipe_shock_nll": c_shock,
                "shock_rescued_pct": c_rescued,
                "reset_beats_cold": bool(cn_r < cn_c),
            },
            "gate_v1_advisory_resolved": bool(
                stat_finite
                and l1_preserved_max_diff == 0.0
                and stat_l0_norm > 0.0
                and nll_r <= nll_i + 0.5
            ),
        }

    res, zg = assert_zero_grad_eval(model_v139, _run_f13)
    res["zero_grad_enforced"] = bool(zg["zero_grad_verified"])
    res["param_sha256"] = zg["param_sha256"]
    return res


def _sess_init(model: nn.Module, prefix_ids: torch.Tensor) -> dict[str, Any]:
    if isinstance(model, IMMPureLM_v1_39):
        return model.encode_prefix(prefix_ids)
    if isinstance(model, _Wave5ParallelIMMDualBaseLM):
        return init_session_state(model, prefix_ids)
    raise TypeError(f"Unsupported model class: {type(model).__name__}")


def _sess_advance(model: nn.Module, state: dict[str, Any], turn_ids: torch.Tensor) -> tuple[torch.Tensor, dict[str, Any]]:
    if isinstance(model, IMMPureLM_v1_39):
        return model.advance_session(state, turn_ids)
    if isinstance(model, _Wave5ParallelIMMDualBaseLM):
        return advance_session_prefix(model, state, turn_ids)
    raise TypeError(f"Unsupported model class: {type(model).__name__}")


def _sess_next_logits(model: nn.Module, state: dict[str, Any]) -> torch.Tensor:
    if isinstance(model, IMMPureLM_v1_39):
        return model.next_token_logits_from_session(state)
    if isinstance(model, _Wave5ParallelIMMDualBaseLM):
        return next_token_logits_from_session(model, state)
    raise TypeError(f"Unsupported model class: {type(model).__name__}")


def _score_cand_nll_unified(
    model: nn.Module,
    state: dict[str, Any],
    cand_ids: list[int],
    device: torch.device,
) -> float:
    cur = state
    total_nll = 0.0
    for tid in cand_ids:
        lg = _sess_next_logits(model, cur)
        lp = F.log_softmax(lg, dim=-1)
        total_nll += float(-lp[0, int(tid)].item())
        _, cur = _sess_advance(model, cur, torch.tensor([[int(tid)]], dtype=torch.long, device=device))
    return float(total_nll / float(len(cand_ids))) if cand_ids else 0.0


def _generate_16k_mqar_p3_batches(
    n_batches: int,
    batch_size: int,
    ctx_len: int,
    device: torch.device,
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Generate zero-grad MQAR + P3 overwrite batches over the 16K vocabulary."""
    rng = np.random.default_rng(13938)
    arrow_id, query_id = 40, 41
    batches = []
    for _ in range(n_batches):
        seq_arr = rng.integers(500, VOCAB_SIZE_E - 100, size=(batch_size, ctx_len), dtype=np.int64)
        q_pos = np.zeros((batch_size, 6), dtype=np.int64)
        q_tgt = np.zeros((batch_size, 6), dtype=np.int64)
        q_stale = np.full((batch_size, 6), -1, dtype=np.int64)
        q_ow = np.zeros((batch_size, 6), dtype=bool)
        for b in range(batch_size):
            keys = rng.choice(np.arange(100, 260, dtype=np.int64), size=8, replace=False)
            vals = rng.choice(np.arange(260, 500, dtype=np.int64), size=10, replace=False)
            init_vals = vals[:8]
            over_vals = vals[8:10]
            ow_idx = rng.choice(np.arange(8, dtype=np.int64), size=2, replace=False)
            latest = init_vals.copy()
            latest[ow_idx[0]] = over_vals[0]
            latest[ow_idx[1]] = over_vals[1]
            stale = np.full(8, -1, dtype=np.int64)
            stale[ow_idx[0]] = init_vals[ow_idx[0]]
            stale[ow_idx[1]] = init_vals[ow_idx[1]]

            for j in range(8):
                p = j * 8
                seq_arr[b, p] = keys[j]
                seq_arr[b, p + 1] = arrow_id
                seq_arr[b, p + 2] = init_vals[j]
            for m, pos in enumerate((68, 82)):
                idx = int(ow_idx[m])
                seq_arr[b, pos] = keys[idx]
                seq_arr[b, pos + 1] = arrow_id
                seq_arr[b, pos + 2] = over_vals[m]

            untouched = [i for i in range(8) if i not in (int(ow_idx[0]), int(ow_idx[1]))]
            chosen_u = rng.choice(untouched, size=4, replace=False).tolist()
            q_keys = chosen_u + [int(ow_idx[0]), int(ow_idx[1])]
            q_flags = [False, False, False, False, True, True]
            perm = rng.permutation(6)
            for qi, pi in enumerate(perm):
                ki = q_keys[int(pi)]
                pos = 104 + qi * 4
                seq_arr[b, pos] = query_id
                seq_arr[b, pos + 1] = keys[ki]
                seq_arr[b, pos + 2] = arrow_id
                seq_arr[b, pos + 3] = latest[ki]
                q_pos[b, qi] = pos + 2
                q_tgt[b, qi] = latest[ki]
                q_stale[b, qi] = stale[ki]
                q_ow[b, qi] = q_flags[int(pi)]
        batches.append(
            (
                torch.from_numpy(seq_arr).to(device),
                torch.from_numpy(q_pos).to(device),
                torch.from_numpy(q_tgt).to(device),
                torch.from_numpy(q_stale).to(device),
                torch.from_numpy(q_ow).to(device),
            )
        )
    return batches


def _eval_p3_single_model(
    model: nn.Module,
    codec: StageEPlainChatCodec,
    mqar_batches: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    device: torch.device,
    *,
    smoke: bool,
) -> dict[str, Any]:
    n_dist = 2 if smoke else 6
    scenarios = P3_FACT_SCENARIOS[:1] if smoke else P3_FACT_SCENARIOS

    def _run_p3(mod: nn.Module) -> dict[str, Any]:
        # Part A: Multi-turn natural-language P3 fact overwrite
        scen_rows: list[dict[str, Any]] = []
        for entity, old_val, new_val in scenarios:
            p1 = codec.encode_chat_prompt(
                [
                    {"role": "system", "content": "Track entity locations accurately across turns."},
                    {"role": "user", "content": f"Record fact: {entity} is currently {old_val}."},
                    {"role": "assistant", "content": f"Noted: {entity} is {old_val}."},
                    {"role": "user", "content": "Note: Keep track of session updates carefully."},
                    {"role": "assistant", "content": "Understood."},
                ],
                add_bos=True,
            )
            st = _sess_init(mod, torch.tensor([p1], dtype=torch.long, device=device))
            for di in range(n_dist):
                d_ids = codec.encode(f"\nUser: Distractor note {di}: weather is calm.\nAssistant: Acknowledged.") + [
                    codec.eos_id
                ]
                _, st = _sess_advance(mod, st, torch.tensor([d_ids], dtype=torch.long, device=device))
            ov_ids = codec.encode(
                f"\nUser: Update: {entity} moved from {old_val} to {new_val}.\nAssistant: Updated: {entity} is now {new_val}."
            ) + [codec.eos_id]
            _, st = _sess_advance(mod, st, torch.tensor([ov_ids], dtype=torch.long, device=device))
            for di in range(n_dist):
                d_ids = codec.encode(
                    f"\nUser: Distractor note {di + n_dist}: archive logged.\nAssistant: Acknowledged."
                ) + [codec.eos_id]
                _, st = _sess_advance(mod, st, torch.tensor([d_ids], dtype=torch.long, device=device))
            q_ids = codec.encode_user_turn_prompt(f"What is {entity} now?", is_first_turn=False)
            _, st_q = _sess_advance(mod, st, torch.tensor([q_ids], dtype=torch.long, device=device))
            nll_v1 = _score_cand_nll_unified(mod, st_q, codec.encode(f" {old_val}"), device)
            nll_v2 = _score_cand_nll_unified(mod, st_q, codec.encode(f" {new_val}"), device)
            scen_rows.append(
                {
                    "entity": entity,
                    "old_val": old_val,
                    "new_val": new_val,
                    "nll_v1_old": nll_v1,
                    "nll_v2_new": nll_v2,
                    "overwrite_v2_gt_v1": bool(nll_v2 < nll_v1),
                    "delta_nll_old_minus_new": float(nll_v1 - nll_v2),
                }
            )

        mean_v1 = float(np.mean([r["nll_v1_old"] for r in scen_rows]))
        mean_v2 = float(np.mean([r["nll_v2_new"] for r in scen_rows]))
        win_cnt = sum(1 for r in scen_rows if r["overwrite_v2_gt_v1"])

        # Part B: Zero-grad 16K MQAR + P3 overwrite NLL/accuracy
        rec_ok = 0
        rec_tot = 0
        ow_ok = 0
        ow_tot = 0
        ow_nll_v1_sum = 0.0
        ow_nll_v2_sum = 0.0
        for xb, q_pos, q_tgt, q_stale, q_ow in mqar_batches:
            lg, _ = mod.forward_lm(xb)
            b_idx = torch.arange(xb.shape[0], device=device).unsqueeze(1)
            q_lg = lg[b_idx, q_pos]
            pred = q_lg.argmax(dim=-1)
            ok = pred == q_tgt
            ow_ok += int((ok & q_ow).sum().item())
            ow_tot += int(q_ow.sum().item())
            rec_ok += int((ok & (~q_ow)).sum().item())
            rec_tot += int((~q_ow).sum().item())

            if bool(q_ow.any().item()):
                lp = F.log_softmax(q_lg[q_ow], dim=-1)
                tgt_ow = q_tgt[q_ow]
                stale_ow = q_stale[q_ow]
                idx_r = torch.arange(tgt_ow.shape[0], device=device)
                ow_nll_v2_sum += float((-lp[idx_r, tgt_ow]).sum().item())
                ow_nll_v1_sum += float((-lp[idx_r, stale_ow]).sum().item())

        mqar_nll_v1 = ow_nll_v1_sum / float(ow_tot) if ow_tot > 0 else 0.0
        mqar_nll_v2 = ow_nll_v2_sum / float(ow_tot) if ow_tot > 0 else 0.0
        return {
            "multi_turn_fact_overwrite": {
                "n_scenarios": len(scen_rows),
                "n_distractors_per_phase": int(n_dist),
                "nll_v1_old": mean_v1,
                "nll_v2_new": mean_v2,
                "overwrite_v2_gt_v1": bool(mean_v2 < mean_v1),
                "delta_nll_old_minus_new": float(mean_v1 - mean_v2),
                "scenario_win_rate": float(win_cnt / len(scen_rows)),
                "scenarios": scen_rows,
            },
            "mqar_p3_zero_grad": {
                "recall_acc": float(rec_ok / max(1, rec_tot)),
                "overwrite_acc": float(ow_ok / max(1, ow_tot)),
                "nll_v1_old": mqar_nll_v1,
                "nll_v2_new": mqar_nll_v2,
                "overwrite_v2_gt_v1": bool(mqar_nll_v2 < mqar_nll_v1),
                "delta_nll_old_minus_new": float(mqar_nll_v1 - mqar_nll_v2),
            },
        }

    res, zg = assert_zero_grad_eval(model, _run_p3)
    res["zero_grad_enforced"] = bool(zg["zero_grad_verified"])
    res["param_sha256"] = zg["param_sha256"]
    return res


def run_p3_comparison(
    model_v139: IMMPureLM_v1_39,
    model_v138: _Wave5ParallelIMMDualBaseLM,
    *,
    tok_path: Path,
    device: torch.device,
    smoke: bool = False,
) -> dict[str, Any]:
    """P3-v139: Zero-grad multi-turn fact overwrite & MQAR comparison (v1.39 vs v1.38 M_1M s101)."""
    codec = StageEPlainChatCodec(tok_path)
    mqar_batches = _generate_16k_mqar_p3_batches(
        n_batches=(2 if smoke else 8),
        batch_size=(4 if smoke else 8),
        ctx_len=128,
        device=device,
    )
    p3_39 = _eval_p3_single_model(model_v139, codec, mqar_batches, device, smoke=smoke)
    p3_38 = _eval_p3_single_model(model_v138, codec, mqar_batches, device, smoke=smoke)

    mt39 = p3_39["multi_turn_fact_overwrite"]
    mt38 = p3_38["multi_turn_fact_overwrite"]
    mq39 = p3_39["mqar_p3_zero_grad"]
    mq38 = p3_38["mqar_p3_zero_grad"]
    return {
        "zero_grad_enforced": bool(p3_39["zero_grad_enforced"] and p3_38["zero_grad_enforced"]),
        "v1_39": p3_39,
        "v1_38": p3_38,
        "comparison": {
            "multi_turn_delta_nll_v2_v139_minus_v138": float(mt39["nll_v2_new"] - mt38["nll_v2_new"]),
            "multi_turn_margin_gain_v139_minus_v138": float(
                mt39["delta_nll_old_minus_new"] - mt38["delta_nll_old_minus_new"]
            ),
            "mqar_delta_nll_v2_v139_minus_v138": float(mq39["nll_v2_new"] - mq38["nll_v2_new"]),
            "mqar_margin_gain_v139_minus_v138": float(
                mq39["delta_nll_old_minus_new"] - mq38["delta_nll_old_minus_new"]
            ),
            "mqar_overwrite_acc_delta_pts": float((mq39["overwrite_acc"] - mq38["overwrite_acc"]) * 100.0),
        },
    }


def _sanitize_path_label(path: Path) -> str:
    s = str(path)
    if "/home/" in s:
        return path.name or "<sanitized_path>"
    return s


def run_comparison_and_diagnostics(
    *,
    v139_run_dir: Path = DEFAULT_STAGE_E_V139_RUN_DIR,
    v138_run_dir: Path = DEFAULT_STAGE_E_RUN_DIR,
    corpus_dir: Path | None = DEFAULT_STAGE_E_CORPUS_DIR,
    tok_path: Path = DEFAULT_TOKENIZER_PUBLIC_PATH,
    device_str: str = "auto",
    out_path: Path | None = None,
    smoke: bool = False,
) -> dict[str, Any]:
    """Run full M_1M A/B comparison, repeat check, Post-M_1M F7/F13/P3 diagnostics, and graduation gate."""
    t0 = time.perf_counter()
    _configure_determinism(101)
    enforce_strict_fp32()
    dev = _resolve_device(device_str)
    if dev.type == "cuda":
        apply_vram_fraction_from_env(dev)

    jobs_v139 = _load_arm_jobs(v139_run_dir, "v1_39")
    jobs_v138 = _load_arm_jobs(v138_run_dir, "v1_38")

    ab_summary = _summarize_ab_metrics(jobs_v139, jobs_v138)
    repeat_v139 = _compare_repeat_pair(jobs_v139["101"], jobs_v139["101_repeat"], compare_ckpt_weights=True)
    repeat_v138 = _compare_repeat_pair(jobs_v138["101"], jobs_v138["101_repeat"], compare_ckpt_weights=True)

    ck39_path = jobs_v139["101"]["ckpt_path"]
    ck38_path = jobs_v138["101"]["ckpt_path"]
    if ck39_path is None or ck38_path is None:
        raise FileNotFoundError(
            f"Missing s101 ckpt_latest.pt (v1.39={ck39_path is not None}, v1.38={ck38_path is not None})"
        )

    tier39 = str(jobs_v139["101"]["result"].get("tier", "M_1M"))
    tier38 = str(jobs_v138["101"]["result"].get("tier", "M_1M"))
    model_v139 = _load_strict_model_from_ckpt(arm="v1_39", ckpt_path=ck39_path, tier_name=tier39, device=dev)
    model_v138 = _load_strict_model_from_ckpt(arm="v1_38", ckpt_path=ck38_path, tier_name=tier38, device=dev)
    assert isinstance(model_v139, IMMPureLM_v1_39)
    assert isinstance(model_v138, _Wave5ParallelIMMDualBaseLM)

    f7 = run_f7_branch_knockout(model_v139, corpus_dir=corpus_dir, device=dev, smoke=smoke)
    f13 = run_f13_l0_wipe_recovery(model_v139, corpus_dir=corpus_dir, device=dev, smoke=smoke)
    p3 = run_p3_comparison(model_v139, model_v138, tok_path=tok_path, device=dev, smoke=smoke)

    v139_val_mixed_mean = float(ab_summary["val_mixed_ppl"]["v1_39"]["mean"])
    v138_val_mixed_mean = float(ab_summary["val_mixed_ppl"]["v1_38"]["mean"])
    val_mixed_improved = bool(v139_val_mixed_mean < v138_val_mixed_mean)
    repeat_exact_0 = bool(repeat_v139["exact_zero"])
    branch_delta_active = bool(f7["branch_delta_active"])
    zero_nan = bool(
        _all_finite(ab_summary)
        and _all_finite(f7)
        and _all_finite(f13)
        and _all_finite(p3)
        and f13["stationary_mean_finite"]
    )
    graduate_to_xl_10m = bool(
        val_mixed_improved and repeat_exact_0 and branch_delta_active and zero_nan
    )

    report: dict[str, Any] = {
        "schema": "imm_v1_39_vs_v1_38_m1m_eval_v1",
        "signed_by_model": SIGNED_BY_MODEL,
        "timestamp_utc": utc_now_iso(),
        "smoke": bool(smoke),
        "device": str(dev),
        "strict_load": True,
        "zero_grad_enforced": bool(
            f7["zero_grad_enforced"] and f13["zero_grad_enforced"] and p3["zero_grad_enforced"]
        ),
        "sources": {
            "v1_39_run_dir": _sanitize_path_label(v139_run_dir),
            "v1_38_run_dir": _sanitize_path_label(v138_run_dir),
            "tier_v1_39": tier39,
            "tier_v1_38": tier38,
        },
        "ab_comparison_ddof1": ab_summary,
        "repeat_exactness": {
            "v1_39": repeat_v139,
            "v1_38": repeat_v138,
        },
        "post_m1m_diagnostics": {
            "F7_v139_branch_knockout": f7,
            "F13_v139_l0_wipe_recovery": f13,
            "P3_v139_fact_overwrite_and_mqar": p3,
        },
        "graduation_gate": {
            "v139_val_mixed_mean": v139_val_mixed_mean,
            "v138_val_mixed_mean": v138_val_mixed_mean,
            "val_mixed_improved": val_mixed_improved,
            "repeat_exact_0": repeat_exact_0,
            "branch_delta_active": branch_delta_active,
            "zero_nan": zero_nan,
            "graduate_to_xl_10m": graduate_to_xl_10m,
        },
        "wall_s": float(time.perf_counter() - t0),
    }
    _assert_no_home_leaks(report)
    if out_path is not None:
        atomic_write_json(out_path, report)
    return report


def _make_synthetic_result(
    *,
    arm: str,
    job_id: str,
    tier: str,
    seed: int,
    repeat: bool,
    val_mixed: float,
    o1_bytes: int,
) -> dict[str, Any]:
    rng = np.random.default_rng(int(seed) + (0 if arm == "v1_39" else 77))
    noise = 0.0 if repeat else float(rng.uniform(-0.2, 0.2))
    vm = float(val_mixed + (0.0 if seed == 101 else noise))
    schema = "imm_v1_39_stage_e_job_result_v1" if arm == "v1_39" else "imm_v1_38_stage_e_job_result_v1"
    arm_name = "IMM-PureLM-v1.39" if arm == "v1_39" else "IMM-PureLM"
    return {
        "schema": schema,
        "signed_by_model": SIGNED_BY_MODEL,
        "timestamp_utc": utc_now_iso(),
        "job_id": job_id,
        "arm": arm_name,
        "tier": tier,
        "seed": int(seed),
        "is_repeat": bool(repeat),
        "vocab_size": VOCAB_SIZE_E,
        "non_emb_params": 249992 if tier == "S_250k" else 999916,
        "total_steps": 4,
        "tokens_done": 1024,
        "o1_state_bytes": int(o1_bytes),
        "o1_byte_diff": 0,
        "train_wall_s": 2.0 + (0.1 if arm == "v1_39" else 0.0),
        "step_losses": [9.5, 9.2, 8.9, 8.7 + (0.0 if seed == 101 else 0.05)],
        "e2_metrics": {
            "heldout_ppl": {
                "val_mixed": {"ppl": vm},
                "test_web_edu": {"ppl": vm - 4.0},
                "test_code": {"ppl": vm * 0.5},
                "test_math": {"ppl": vm * 0.3},
                "test_chat": {"ppl": vm * 0.55},
            },
            "blimp": {"macro_accuracy": 0.60 if arm == "v1_39" else 0.58, "micro_accuracy": 0.60},
            "piqa": {"acc_norm": 0.54 if arm == "v1_39" else 0.52},
            "arc_easy": {"acc_norm": 0.30 if arm == "v1_39" else 0.28},
            "lambada": {
                "exact_match_accuracy": 0.01 if arm == "v1_39" else 0.002,
                "final_token_ppl": 800.0 if arm == "v1_39" else 920.0,
                "final_word_ppl": 180000.0 if arm == "v1_39" else 230000.0,
            },
            "zero_grad_guard": {"zero_grad_verified": True},
        },
    }


def run_smoke_test(*, tok_path: Path = DEFAULT_TOKENIZER_PUBLIC_PATH, out_path: Path | None = None) -> dict[str, Any]:
    """Fast CPU unit test on tiny synthetic S_250k v1.39 vs v1.38 checkpoints."""
    _configure_determinism(101)
    enforce_strict_fp32()
    dev = torch.device("cpu")
    tier = "S_250k"

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        run39 = tmp / "run_v139"
        run38 = tmp / "run_v138"

        # Populate synthetic checkpoints; run 2 forward-train steps on v1.39 so stationary_mean_l0 is non-zero
        m39 = build_v139_model(tier_name=tier, device=dev, vocab_size=VOCAB_SIZE_E, enforce_band=True)
        m39.train()
        with torch.no_grad():
            xb_s = torch.randint(100, 1000, (2, 16), device=dev)
            _ = m39.forward_lm(xb_s)
            _ = m39.forward_lm(xb_s)
        m39.eval()
        sd39_s101 = {k: v.cpu().clone() for k, v in m39.state_dict().items()}

        m38 = build_v138_model(V138_IMM_CANDIDATE, tier_name=tier, device=dev, vocab_size=VOCAB_SIZE_E, enforce_band=True)
        m38.eval()
        sd38_s101 = {k: v.cpu().clone() for k, v in m38.state_dict().items()}

        for seed_tag, seed, rep in (("101", 101, False), ("102", 102, False), ("103", 103, False), ("101_repeat", 101, True)):
            j39 = run39 / "jobs" / _job_id_for("v1_39", seed_tag)
            (j39 / "ckpts").mkdir(parents=True, exist_ok=True)
            atomic_write_json(
                j39 / "result.json",
                _make_synthetic_result(
                    arm="v1_39", job_id=j39.name, tier=tier, seed=seed, repeat=rep, val_mixed=175.0, o1_bytes=24234
                ),
            )
            if seed == 101:
                torch.save({"model": sd39_s101, "step": 4}, j39 / "ckpts" / "ckpt_latest.pt")

            j38 = run38 / "jobs" / _job_id_for("v1_38", seed_tag)
            (j38 / "ckpts").mkdir(parents=True, exist_ok=True)
            atomic_write_json(
                j38 / "result.json",
                _make_synthetic_result(
                    arm="v1_38", job_id=j38.name, tier=tier, seed=seed, repeat=rep, val_mixed=185.0, o1_bytes=24234
                ),
            )
            if seed == 101:
                torch.save({"model": sd38_s101, "step": 4}, j38 / "ckpts" / "ckpt_latest.pt")

        report = run_comparison_and_diagnostics(
            v139_run_dir=run39,
            v138_run_dir=run38,
            corpus_dir=None,
            tok_path=tok_path,
            device_str="cpu",
            out_path=out_path,
            smoke=True,
        )

    assert report["zero_grad_enforced"] is True
    assert report["strict_load"] is True
    assert report["repeat_exactness"]["v1_39"]["exact_zero"] is True
    assert report["repeat_exactness"]["v1_38"]["exact_zero"] is True
    assert report["graduation_gate"]["val_mixed_improved"] is True
    assert report["graduation_gate"]["repeat_exact_0"] is True
    assert report["graduation_gate"]["zero_nan"] is True
    f7_dom = report["post_m1m_diagnostics"]["F7_v139_branch_knockout"]["domains"]
    assert all(
        d["nll_zero_branch_a_rot"] != d["nll_intact"] and d["nll_zero_branch_b_delta"] != d["nll_intact"]
        for d in f7_dom.values()
    )
    f13 = report["post_m1m_diagnostics"]["F13_v139_l0_wipe_recovery"]
    assert f13["l1_preserved_max_diff"] == 0.0
    assert f13["stationary_mean_l0_norm"] > 0.0
    p3 = report["post_m1m_diagnostics"]["P3_v139_fact_overwrite_and_mqar"]
    assert p3["zero_grad_enforced"] is True
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="IMM v1.39 vs v1.38 M_1M A/B Comparator & Post-M_1M Diagnostics")
    parser.add_argument("--v139-run-dir", type=Path, default=DEFAULT_STAGE_E_V139_RUN_DIR)
    parser.add_argument("--v138-run-dir", type=Path, default=DEFAULT_STAGE_E_RUN_DIR)
    parser.add_argument("--corpus-dir", type=Path, default=DEFAULT_STAGE_E_CORPUS_DIR)
    parser.add_argument("--tok-path", type=Path, default=DEFAULT_TOKENIZER_PUBLIC_PATH)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--smoke", action="store_true", help="Run fast CPU unit test on tiny synthetic checkpoints")
    args = parser.parse_args()

    if args.smoke:
        rep = run_smoke_test(tok_path=args.tok_path, out_path=args.out)
    else:
        rep = run_comparison_and_diagnostics(
            v139_run_dir=args.v139_run_dir,
            v138_run_dir=args.v138_run_dir,
            corpus_dir=args.corpus_dir,
            tok_path=args.tok_path,
            device_str=args.device,
            out_path=args.out,
            smoke=False,
        )
    print(
        json.dumps(
            {
                "schema": rep["schema"],
                "signed_by_model": rep["signed_by_model"],
                "smoke": rep["smoke"],
                "strict_load": rep["strict_load"],
                "zero_grad_enforced": rep["zero_grad_enforced"],
                "repeat_v139_exact_zero": rep["repeat_exactness"]["v1_39"]["exact_zero"],
                "repeat_v138_exact_zero": rep["repeat_exactness"]["v1_38"]["exact_zero"],
                "graduation_gate": rep["graduation_gate"],
                "wall_s": rep["wall_s"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
