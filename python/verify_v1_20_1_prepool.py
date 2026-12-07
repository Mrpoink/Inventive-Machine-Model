"""Worker V (Hostile Pre-Pool Gatekeeper 1.20.1) — Independent 12-Law Auditor for IMM v1.20.

Strict Separation of Powers:
- NEVER modifies any files under imm_kernels/, imm_v1_20_bwd/, v1.11..v1.19, or .pt checkpoints.
- Writes ONLY public/data/verify_v1_20_1_prepool.json (allow_nan=False) and prints concise per-law summary.
- Enforces ALL 12 Hard Laws with zero relaxation; fails loudly (exit 1) on ANY violation.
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

import ast
import copy
import glob
import hashlib
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

WORKTREE_ROOT = Path("/home/mrpoink/Projects/CPA/.worktrees/v1.20-backward-cuda-and-grok")
PKG_DIR = WORKTREE_ROOT / "python" / "imm_v1_20_bwd"
KERNEL_PATH = WORKTREE_ROOT / "python" / "imm_kernels" / "persistent_cabinet_autograd_cuda.py"
DATA_OUT_DIR = WORKTREE_ROOT / "public" / "data" / "v1_20_bwd"
MANIFEST_DATA_PATH = DATA_OUT_DIR / "dataset_manifest_sha256.json"
DISTRACTOR_MANIFEST_PATH = DATA_OUT_DIR / "distractor_manifest_sha256.json"
BENCH_5070_PATH = DATA_OUT_DIR / "bench_bwd_1_20_2_rtx5070.json"
BENCH_3060_PATH = DATA_OUT_DIR / "bench_bwd_1_20_2_rtx3060.json"
TRAIN_SMOKE_PATH = DATA_OUT_DIR / "seed_209_train_smoke.json"
EVAL_SMOKE_PATH = DATA_OUT_DIR / "seed_209_eval_smoke.json"
OUT_JSON_PATH = WORKTREE_ROOT / "public" / "data" / "verify_v1_20_1_prepool.json"

V119_DATASET_DIR = Path(
    "/home/mrpoink/.gemini/antigravity/brain/4dfdd19d-fbe5-4503-9000-7d47ba03e10d/scratch/v1_19_ext_datasets"
)
V120_DATASET_DIR = Path(
    "/home/mrpoink/.gemini/antigravity/brain/4dfdd19d-fbe5-4503-9000-7d47ba03e10d/scratch/v1_20_bwd_datasets"
)
V120_CKPT_DIR = Path(
    "/home/mrpoink/.gemini/antigravity/brain/4dfdd19d-fbe5-4503-9000-7d47ba03e10d/scratch/v1_20_bwd_ckpts"
)
CKPT_209_PATH = V120_CKPT_DIR / "seed_209_smoke.pt"
BASELINE_MANIFEST_PATH = V120_CKPT_DIR / "baseline_sha256_manifest.json"

if str(WORKTREE_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(WORKTREE_ROOT / "python"))

from imm_kernels.persistent_cabinet_autograd_cuda import (
    D_KV,
    D_STATE,
    K_CAB,
    K_STAGES,
    MAX_M_KV,
    hybrid_kv_ring_autograd,
    persistent_cabinet_autograd,
    reference_cabinet_rollout,
    reference_kv_ring,
)
from imm_v1_11_1_stress.stats_utils import (
    active_non_emb_params,
    assert_model_parity,
    configure_determinism,
    set_device,
    verify_bayescal_dir_monotonicity,
)
from imm_v1_11_1_stress.worlds_stress import VOCAB_SIZE as STRESS_VOCAB_SIZE
from imm_v1_11_1_stress.worlds_stress import build_stress_suite, prepare_stress_inputs
from imm_v1_19_ext.datasets_1_19 import (
    BABILONG_TASKS,
    BABILONG_TEST_LENGTHS,
    BLOCK_SIZE,
    MAX_TRAIN_SEQ_LEN,
    PAD_ID,
    ROOMS,
    STATEBENCH_CONFIGS,
    _collect_hi_instances,
    collate_babilong_batch,
    collate_statebench_batch,
)
from imm_v1_20_bwd.datasets_1_20 import (
    build_babilong_distractor_epoch,
    load_v1_20_datasets,
)
from imm_v1_20_bwd.models_1_20 import (
    ARMS_1_20_NEURAL,
    ARMS_1_20_ZERO,
    IMMCabinetAutogradExt,
    ZeroParamMajority,
    _compute_o1_state_bytes_v120,
    build_model_1_20,
    enforce_strict_fp32,
)
from imm_v1_20_bwd.pool_jobs import _REPEAT_IGNORE_KEYS, _max_json_diff
from imm_v1_20_bwd.train_ext_1_20_3 import _make_length_bucketed_batches, _make_statebench_batches


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            blk = f.read(1 << 20)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _check_all_finite(obj: Any, path: str, errs: list[str]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            _check_all_finite(v, f"{path}.{k}", errs)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _check_all_finite(v, f"{path}[{i}]", errs)
    elif isinstance(obj, float) and not math.isfinite(obj):
        errs.append(f"Non-finite float at {path}: {obj}")


def _grad_metrics(ref: torch.Tensor, got: torch.Tensor) -> tuple[float, float, float, float]:
    """Return (max_abs_diff, rel_norm_err, cosine_sim, ref_norm)."""
    r = ref.detach().double().reshape(-1)
    g = got.detach().double().reshape(-1)
    diff = r - g
    max_abs = float(diff.abs().max().item()) if r.numel() else 0.0
    rn = float(r.norm().item())
    gn = float(g.norm().item())
    dn = float(diff.norm().item())
    rel_norm = dn / max(rn, 1e-6)
    if rn < 1e-12 and gn < 1e-12:
        cos = 1.0
    else:
        cos = float(F.cosine_similarity(r.unsqueeze(0), g.unsqueeze(0), dim=-1, eps=1e-12).item())
    return max_abs, rel_norm, cos, rn


def _build_mode_model(mode: str, gates: dict[str, Any], dev: torch.device, task: str = "babilong") -> IMMCabinetAutogradExt:
    if mode == "I3":
        return IMMCabinetAutogradExt(
            vocab_size=int(gates.get("vocab_size", 2048)),
            ff_stem=int(gates.get("ff_stem", 128)),
            n_trunk_layers=int(gates.get("n_trunk_layers", 3)),
            ff_trunk=int(gates.get("ff_trunk_bilinear", 360)),
            ff_head=int(gates.get("ff_head", 128)),
            ff_kv=int(gates.get("ff_kv", 64)),
            use_clause_stem=False,
            use_u1_sinks=True,
            use_mid_xattn=True,
            use_vec_riccati=True,
            use_bilinear_coupling=True,
            use_beta=False,
            control_mode=False,
            n_iters=int(gates.get("iekf_iters", 1)),
            gamma_prior=float(gates.get("gamma_prior", 0.3)),
            damping=float(gates.get("damping", 0.02)),
            ckpt_stride=int(gates.get("ckpt_stride", 16)),
            task=task,
        ).to(dev)
    key = "IMM-I1" if mode == "I1" else mode
    mod = build_model_1_20(key, gates, dev, task=task)
    assert isinstance(mod, IMMCabinetAutogradExt)
    return mod


def _load_smoke_models(
    gates: dict[str, Any], dev: torch.device
) -> tuple[dict[str, nn.Module], dict[str, nn.Module], dict[str, Any]]:
    ckpt = torch.load(CKPT_209_PATH, map_location="cpu", weights_only=False)
    models_sb: dict[str, nn.Module] = {}
    models_bb: dict[str, nn.Module] = {}
    for arm in ARMS_1_20_NEURAL:
        msb = build_model_1_20(arm, gates, dev, task="statebench")
        msb.load_state_dict({k: v.to(dev) for k, v in ckpt["models_sb"][arm].items()})
        for p in msb.parameters():
            p.requires_grad_(False)
        msb.eval()
        models_sb[arm] = msb

        mbb = build_model_1_20(arm, gates, dev, task="babilong")
        mbb.load_state_dict({k: v.to(dev) for k, v in ckpt["models_bb"][arm].items()})
        for p in mbb.parameters():
            p.requires_grad_(False)
        mbb.eval()
        models_bb[arm] = mbb
    return models_sb, models_bb, ckpt


def _make_raw_op_inputs(
    b: int,
    t_len: int,
    mode: str,
    dev: torch.device,
    seed: int,
) -> tuple[dict[str, Any], list[tuple[str, torch.Tensor]]]:
    g_cpu = torch.Generator(device="cpu").manual_seed(seed)
    cfg = {
        "I1": dict(u1=True, mx=True, vr=True, bi=False, ctrl=False, beta=False, nit=1),
        "I3": dict(u1=True, mx=True, vr=True, bi=True, ctrl=False, beta=False, nit=1),
        "I3_n3": dict(u1=True, mx=True, vr=True, bi=True, ctrl=False, beta=False, nit=3),
        "IMM-Control": dict(u1=False, mx=False, vr=False, bi=False, ctrl=True, beta=False, nit=1),
        "IMM-BilinearZeroScaffold": dict(u1=True, mx=True, vr=True, bi=True, ctrl=False, beta=True, nit=1),
    }[mode]

    v_seq = (0.3 * torch.randn(b, t_len, D_STATE, generator=g_cpu)).to(dev).requires_grad_(True)
    v0_seq = (0.3 * torch.randn(b, t_len, D_STATE, generator=g_cpu)).to(dev).requires_grad_(True)
    alpha = torch.sigmoid(torch.randn(b, t_len, K_STAGES, generator=g_cpu)).to(dev).requires_grad_(True)
    el = (-1.0 + 0.5 * torch.randn(b, t_len, K_STAGES, generator=g_cpu)).to(dev).requires_grad_(True)
    pa = (0.2 * torch.randn(b, t_len, K_STAGES, D_STATE, generator=g_cpu)).to(dev).requires_grad_(True)
    route_st = torch.softmax(torch.randn(b, t_len, K_CAB, generator=g_cpu), dim=-1).to(dev).requires_grad_(True)
    valid_blk = (torch.rand(b, t_len, generator=g_cpu) > 0.12).to(dev)
    valid_blk[:, 0] = False
    valid_blk[:, -1] = False
    valid_blk[:, 2] = True

    torus = (0.4 * torch.randn(4, 16, generator=g_cpu)).to(dev).requires_grad_(True)
    rs = (0.2 * torch.randn(4, D_STATE, D_STATE, generator=g_cpu)).to(dev)
    g_roots = (rs - rs.transpose(-1, -2)).detach().requires_grad_(True)
    wq = (0.15 * torch.randn(16, D_STATE, generator=g_cpu)).to(dev).requires_grad_(True)
    wk = (0.15 * torch.randn(16, K_STAGES, generator=g_cpu)).to(dev).requires_grad_(True)
    wv = (0.15 * torch.randn(D_STATE, K_STAGES, generator=g_cpu)).to(dev).requires_grad_(True)
    gam = torch.tensor(0.12, device=dev, requires_grad=True)
    tq = (-2.0 + 0.3 * torch.randn(K_STAGES, generator=g_cpu)).to(dev).requires_grad_(True)

    ccb = (-0.5 + 0.2 * torch.randn(b, t_len, K_STAGES, generator=g_cpu)).to(dev).requires_grad_(True) if cfg["u1"] else None
    pcb = (0.2 * torch.randn(b, t_len, K_STAGES, D_STATE, generator=g_cpu)).to(dev).requires_grad_(True) if cfg["u1"] else None
    phi = (
        (torch.diag_embed(alpha.detach().cpu()) + 0.08 * torch.randn(b, t_len, K_STAGES, K_STAGES, generator=g_cpu))
        .to(dev)
        .requires_grad_(True)
        if cfg["bi"]
        else None
    )
    psi = (0.08 * torch.randn(b, t_len, K_STAGES, K_STAGES, generator=g_cpu)).to(dev).requires_grad_(True) if cfg["bi"] else None
    beta = torch.sigmoid(torch.randn(b, t_len, 1, generator=g_cpu)).to(dev).requires_grad_(True) if cfg["beta"] else None

    diff_inputs: list[tuple[str, torch.Tensor]] = [
        ("v_seq", v_seq),
        ("v0_seq", v0_seq),
        ("el", el),
        ("pa", pa),
        ("route_st", route_st),
        ("torus", torus),
        ("g_roots", g_roots),
    ]
    if not cfg["bi"]:
        diff_inputs.append(("alpha", alpha))
    if cfg["u1"]:
        assert ccb is not None and pcb is not None
        diff_inputs.extend([("c_cb", ccb), ("p_cb", pcb)])
    if cfg["bi"]:
        assert phi is not None and psi is not None
        diff_inputs.extend([("phi", phi), ("psi", psi)])
    if cfg["beta"]:
        assert beta is not None
        diff_inputs.append(("beta", beta))
    if cfg["mx"]:
        diff_inputs.extend([("wq", wq), ("wk", wk), ("wv", wv), ("gamma_attn", gam)])
    if cfg["vr"] and not cfg["ctrl"]:
        diff_inputs.append(("theta_q", tq))

    kw = dict(
        v_seq=v_seq,
        v0_seq=v0_seq,
        alpha=alpha,
        erase_logit=el,
        p_anc=pa,
        route_st=route_st,
        valid_blk=valid_blk,
        torus_theta=torus,
        g_roots=g_roots,
        w_xattn_q=wq,
        w_xattn_k=wk,
        w_xattn_v=wv,
        gamma_attn=gam,
        theta_q=tq,
        c_cb=ccb,
        p_cb=pcb,
        phi=phi,
        psi=psi,
        beta=beta,
        use_u1_sinks=cfg["u1"],
        use_mid_xattn=cfg["mx"],
        use_vec_riccati=cfg["vr"],
        use_bilinear_coupling=cfg["bi"],
        control_mode=cfg["ctrl"],
        n_iters=cfg["nit"],
    )
    return kw, diff_inputs


# ==============================================================================
# LAW 1: Forward Parity Law
# ==============================================================================
def check_law1_forward_parity(
    gates: dict[str, Any],
    ds: dict[str, Any],
    models_sb: dict[str, nn.Module],
    models_bb: dict[str, nn.Module],
    eval_smoke: dict[str, Any],
    dev: torch.device,
) -> dict[str, Any]:
    violations: list[str] = []
    op_parity: dict[str, Any] = {}

    with torch.no_grad():
        for mode in ("I1", "I3", "IMM-Control", "IMM-BilinearZeroScaffold"):
            kw, _ = _make_raw_op_inputs(4, 64, mode, dev, seed=21000 + len(mode))
            out_cu = persistent_cabinet_autograd(**kw, ckpt_stride=16)
            out_rf = reference_cabinet_rollout(**kw)
            max_abs = max(float((a.float() - b.float()).abs().max().item()) for a, b in zip(out_cu[:10], out_rf[:10]))
            mean_abs = float((out_cu[0].float() - out_rf[0].float()).abs().mean().item())
            nan_cnt = sum(int((~torch.isfinite(x)).sum().item()) for x in out_cu[:10])
            op_parity[mode] = {"max_abs_diff": max_abs, "mean_abs_diff": mean_abs, "nan_inf_count": nan_cnt}
            if max_abs > 1e-5 or nan_cnt != 0:
                violations.append(f"Law1 op {mode}: max_abs_diff={max_abs} nan_inf={nan_cnt}")

        # HybridKVRingAutograd forward parity
        g_cpu = torch.Generator(device="cpu").manual_seed(21099)
        b_kv, t_kv = 4, 64
        qk = torch.randn(b_kv, t_kv, D_KV, generator=g_cpu).to(dev)
        kk = torch.randn(b_kv, t_kv, D_KV, generator=g_cpu).to(dev)
        vk = torch.randn(b_kv, t_kv, D_KV, generator=g_cpu).to(dev)
        gk = torch.sigmoid(torch.randn(b_kv, t_kv, 1, generator=g_cpu)).to(dev)
        val_kv = (torch.rand(b_kv, t_kv, generator=g_cpu) > 0.15).to(dev)
        kt0 = torch.randn(b_kv, MAX_M_KV, D_KV, generator=g_cpu).to(dev)
        vt0 = torch.randn(b_kv, MAX_M_KV, D_KV, generator=g_cpu).to(dev)
        f0 = (0.1 + 0.9 * torch.rand(b_kv, MAX_M_KV, generator=g_cpu)).to(dev)
        p0 = torch.softmax(torch.randn(b_kv, MAX_M_KV, generator=g_cpu), dim=-1).to(dev)
        kv_cu = hybrid_kv_ring_autograd(qk, kk, vk, gk, val_kv, kt0, vt0, f0, p0, ckpt_stride=16)
        kv_rf = reference_kv_ring(qk, kk, vk, gk, val_kv, kt0, vt0, f0, p0)
        kv_max = max(float((a - b).abs().max().item()) for a, b in zip(kv_cu, kv_rf))
        kv_mean = float((kv_cu[0] - kv_rf[0]).abs().mean().item())
        kv_nan = sum(int((~torch.isfinite(x)).sum().item()) for x in kv_cu)
        op_parity["HybridKVRingAutograd"] = {"max_abs_diff": kv_max, "mean_abs_diff": kv_mean, "nan_inf_count": kv_nan}
        if kv_max > 1e-5 or kv_nan != 0:
            violations.append(f"Law1 HybridKV: max_abs_diff={kv_max} nan_inf={kv_nan}")

        # Fresh IMM-Control & IMM-BilinearZeroScaffold full-model forward parity (<= 1e-5)
        sb_16 = ds["statebench"]["val"][:16]
        bb_32 = ds["babilong"]["val"][:32]
        pfx_16, chs_16, sb_y = collate_statebench_batch(sb_16, device=dev)
        bb_32_inp, bb_y = collate_babilong_batch(bb_32, device=dev)

        fresh_parity: dict[str, Any] = {}
        for arm in ("IMM-Control", "IMM-BilinearZeroScaffold"):
            msb_f = _build_mode_model(arm, gates, dev, task="statebench").eval()
            mbb_f = _build_mode_model(arm, gates, dev, task="babilong").eval()
            lg_sb_c = msb_f.forward_statebench(pfx_16, chs_16, eager_reference=False)
            lg_sb_e = msb_f.forward_statebench(pfx_16, chs_16, eager_reference=True)
            lg_bb_c = mbb_f.forward_babilong(bb_32_inp, eager_reference=False)
            lg_bb_e = mbb_f.forward_babilong(bb_32_inp, eager_reference=True)
            sb_m = float((lg_sb_c - lg_sb_e).abs().mean().item())
            bb_m = float((lg_bb_c - lg_bb_e).abs().mean().item())
            nan_f = int((~torch.isfinite(lg_sb_c)).sum().item() + (~torch.isfinite(lg_bb_c)).sum().item())
            fresh_parity[arm] = {"sb_mean_logit_diff": sb_m, "bb_mean_logit_diff": bb_m, "nan_inf_count": nan_f}
            if max(sb_m, bb_m) > 1e-5 or nan_f != 0:
                violations.append(f"Law1 fresh {arm}: sb_mean={sb_m}, bb_mean={bb_m}, nan={nan_f}")

        # Trained seed_209_smoke.pt live parity
        trained_parity: dict[str, Any] = {}
        for arm in ("IMM-Control", "IMM-BilinearZeroScaffold"):
            msb = models_sb[arm]
            mbb = models_bb[arm]
            assert isinstance(msb, IMMCabinetAutogradExt) and isinstance(mbb, IMMCabinetAutogradExt)
            lg_sb_c = msb.forward_statebench(pfx_16, chs_16, eager_reference=False)
            lg_sb_e = msb.forward_statebench(pfx_16, chs_16, eager_reference=True)
            lg_bb_c = mbb.forward_babilong(bb_32_inp, eager_reference=False)
            lg_bb_e = mbb.forward_babilong(bb_32_inp, eager_reference=True)

            def _cmp(lc: torch.Tensor, le: torch.Tensor, yt: torch.Tensor) -> dict[str, float]:
                d = (lc.double() - le.double()).abs()
                std = float(le.double().std(unbiased=False).item())
                scale = max(std, 1.0)
                ac = float((lc.argmax(dim=-1) == yt).float().mean().item())
                ae = float((le.argmax(dim=-1) == yt).float().mean().item())
                return {
                    "mean_logit_diff": float(d.mean().item()),
                    "rel_mean_logit_diff": float(d.mean().item() / scale),
                    "max_logit_diff": float(d.max().item()),
                    "logit_std": std,
                    "acc_diff": float(ac - ae),
                    "nan_inf_count": int((~torch.isfinite(lc)).sum().item()),
                }

            sb_cmp = _cmp(lg_sb_c, lg_sb_e, sb_y)
            bb_cmp = _cmp(lg_bb_c, lg_bb_e, bb_y)
            trained_parity[arm] = {"statebench_val16": sb_cmp, "babilong_val32": bb_cmp}
            for tag, c in (("SB_val16", sb_cmp), ("BB_val32", bb_cmp)):
                if c["rel_mean_logit_diff"] > 1e-5 or c["acc_diff"] < 0.0 or c["nan_inf_count"] != 0:
                    violations.append(
                        f"Law1 trained live {arm} {tag}: rel={c['rel_mean_logit_diff']} acc_diff={c['acc_diff']} nan={c['nan_inf_count']}"
                    )
            if bb_cmp["mean_logit_diff"] > 1e-5:
                violations.append(f"Law1 trained live {arm} BB_val32: mean_logit_diff={bb_cmp['mean_logit_diff']} > 1e-5")

    # Verify seed_209_eval_smoke.json audits
    aud = eval_smoke.get("audits", {})
    if int(aud.get("nan_inf_count", -1)) != 0:
        violations.append(f"Law1 eval_smoke nan_inf_count={aud.get('nan_inf_count')} != 0")
    if float(aud.get("min_acc_diff", -1.0)) < 0.0:
        violations.append(f"Law1 eval_smoke min_acc_diff={aud.get('min_acc_diff')} < 0.0")
    cp = aud.get("cuda_parity", {})
    for arm in ("IMM-Control", "IMM-BilinearZeroScaffold"):
        for sp in ("statebench_val16", "babilong_val32"):
            rec = cp.get(arm, {}).get(sp, {})
            if float(rec.get("rel_mean_logit_diff", 1.0)) > 1e-5:
                violations.append(f"Law1 eval_smoke {arm}.{sp} rel_mean_logit_diff={rec.get('rel_mean_logit_diff')} > 1e-5")
            if float(rec.get("acc_diff", -1.0)) < 0.0:
                violations.append(f"Law1 eval_smoke {arm}.{sp} acc_diff={rec.get('acc_diff')} < 0.0")

    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "op_parity": op_parity,
        "fresh_model_parity": fresh_parity,
        "trained_live_parity": trained_parity,
        "eval_smoke_cuda_parity": cp,
    }


# ==============================================================================
# LAW 2: Strict IEEE FP32 Backward Gradient Parity Law
# ==============================================================================
def check_law2_backward_grad_parity(gates: dict[str, Any], dev: torch.device) -> dict[str, Any]:
    violations: list[str] = []
    enforce_strict_fp32()
    tf32_matmul = bool(torch.backends.cuda.matmul.allow_tf32)
    tf32_cudnn = bool(torch.backends.cudnn.allow_tf32)
    if tf32_matmul or tf32_cudnn:
        violations.append(f"Law2: allow_tf32 not False (matmul={tf32_matmul}, cudnn={tf32_cudnn})")

    raw_op_results: dict[str, Any] = {}
    model_results: dict[str, Any] = {}

    # 2a. Raw op backward parity across T in {16, 64, 256} and all 4 modes + I3_n3 (T=16) + HybridKV
    for t_len in (16, 64, 256):
        modes_t = ("I1", "I3", "I3_n3", "IMM-Control", "IMM-BilinearZeroScaffold") if t_len == 16 else ("I1", "I3", "IMM-Control", "IMM-BilinearZeroScaffold")
        for mode in modes_t:
            kw, diff_inputs = _make_raw_op_inputs(4, t_len, mode, dev, seed=22000 + t_len + len(mode))
            out_rf = reference_cabinet_rollout(**kw)
            out_cu = persistent_cabinet_autograd(**kw, ckpt_stride=16)
            g_w = torch.Generator(device="cpu").manual_seed(22500 + t_len)
            weights = [(0.2 * torch.randn(o.shape, generator=g_w)).to(dev) for o in out_rf[:10]]
            loss_rf = sum((o * w).sum() for o, w in zip(out_rf[:10], weights))
            loss_cu = sum((o * w).sum() for o, w in zip(out_cu[:10], weights))
            tensors = [t for _, t in diff_inputs]
            gr_rf = torch.autograd.grad(loss_rf, tensors, allow_unused=True)
            gr_cu = torch.autograd.grad(loss_cu, tensors, allow_unused=True)
            worst_rel, worst_cos, worst_nm, worst_rn, worst_dn = 0.0, 1.0, "", 0.0, 0.0
            nz_max_dn, nz_max_abs, nz_nm, nz_rn, nz_cnt = 0.0, 0.0, "", 0.0, 0
            for (nm, _), r, g in zip(diff_inputs, gr_rf, gr_cu):
                if r is None or g is None:
                    violations.append(f"Law2 op {mode} T={t_len}: None grad on {nm}")
                    continue
                max_abs, rel, cos, rn = _grad_metrics(r, g)
                dn = float((r.detach().double() - g.detach().double()).norm().item())
                if rn < 1e-3:
                    nz_cnt += 1
                    if dn > nz_max_dn or max_abs > nz_max_abs:
                        nz_max_dn = max(nz_max_dn, dn)
                        nz_max_abs = max(nz_max_abs, max_abs)
                        nz_nm, nz_rn = nm, rn
                    if dn > 1e-6 or max_abs > 1e-6:
                        violations.append(
                            f"Law2 op {mode} T={t_len} near-zero {nm} (rn={rn:.2e}): dn={dn:.3e}, max_abs={max_abs:.3e} > 1e-6"
                        )
                else:
                    if rel > worst_rel:
                        worst_rel, worst_nm, worst_rn, worst_dn = rel, nm, rn, dn
                    worst_cos = min(worst_cos, cos)
            raw_op_results[f"{mode}_T{t_len}"] = {
                "max_rel_grad_err": worst_rel,
                "worst_tensor": worst_nm,
                "worst_ref_norm": worst_rn,
                "worst_diff_norm": worst_dn,
                "min_cosine_sim": worst_cos,
                "near_zero_count": nz_cnt,
                "near_zero_max_diff_norm": nz_max_dn,
                "near_zero_max_abs": nz_max_abs,
                "near_zero_worst_tensor": nz_nm,
                "near_zero_worst_ref_norm": nz_rn,
            }
            if worst_rel > 1e-4 or worst_cos < 0.99999:
                violations.append(
                    f"Law2 op {mode} T={t_len}: max_rel={worst_rel:.3e} ({worst_nm}, rn={worst_rn:.2e}, dn={worst_dn:.2e}), min_cos={worst_cos:.7f}"
                )

        # HybridKV at T in {16, 64, 256}
        g_cpu = torch.Generator(device="cpu").manual_seed(22700 + t_len)
        b_kv = 4
        qk = torch.randn(b_kv, t_len, D_KV, generator=g_cpu).to(dev).requires_grad_(True)
        kk = torch.randn(b_kv, t_len, D_KV, generator=g_cpu).to(dev).requires_grad_(True)
        vk = torch.randn(b_kv, t_len, D_KV, generator=g_cpu).to(dev).requires_grad_(True)
        gk = torch.sigmoid(torch.randn(b_kv, t_len, 1, generator=g_cpu)).to(dev).requires_grad_(True)
        val_kv = (torch.rand(b_kv, t_len, generator=g_cpu) > 0.15).to(dev)
        kt0 = torch.randn(b_kv, MAX_M_KV, D_KV, generator=g_cpu).to(dev).requires_grad_(True)
        vt0 = torch.randn(b_kv, MAX_M_KV, D_KV, generator=g_cpu).to(dev).requires_grad_(True)
        f0 = (0.1 + 0.9 * torch.rand(b_kv, MAX_M_KV, generator=g_cpu)).to(dev).requires_grad_(True)
        p0 = torch.softmax(torch.randn(b_kv, MAX_M_KV, generator=g_cpu), dim=-1).to(dev).requires_grad_(True)
        kv_rf = reference_kv_ring(qk, kk, vk, gk, val_kv, kt0, vt0, f0, p0)
        kv_cu = hybrid_kv_ring_autograd(qk, kk, vk, gk, val_kv, kt0, vt0, f0, p0, ckpt_stride=16)
        ws = [(0.2 * torch.randn(o.shape, generator=g_cpu)).to(dev) for o in kv_rf]
        l_rf = sum((o * w).sum() for o, w in zip(kv_rf, ws))
        l_cu = sum((o * w).sum() for o, w in zip(kv_cu, ws))
        kv_inps = [qk, kk, vk, gk, kt0, vt0, f0, p0]
        g_kr = torch.autograd.grad(l_rf, kv_inps)
        g_kc = torch.autograd.grad(l_cu, kv_inps)
        w_rel, w_cos, nz_k_dn, nz_k_abs = 0.0, 1.0, 0.0, 0.0
        for r, g in zip(g_kr, g_kc):
            max_abs, rel, cos, rn = _grad_metrics(r, g)
            dn = float((r.detach().double() - g.detach().double()).norm().item())
            if rn < 1e-3:
                nz_k_dn = max(nz_k_dn, dn)
                nz_k_abs = max(nz_k_abs, max_abs)
                if dn > 1e-6 or max_abs > 1e-6:
                    violations.append(f"Law2 HybridKV T={t_len} near-zero: dn={dn:.3e}, max_abs={max_abs:.3e}")
            else:
                w_rel = max(w_rel, rel)
                w_cos = min(w_cos, cos)
        raw_op_results[f"HybridKV_T{t_len}"] = {
            "max_rel_grad_err": w_rel,
            "min_cosine_sim": w_cos,
            "near_zero_max_diff_norm": nz_k_dn,
            "near_zero_max_abs": nz_k_abs,
        }
        if w_rel > 1e-4 or w_cos < 0.99999:
            violations.append(f"Law2 HybridKV T={t_len}: max_rel={w_rel:.3e}, min_cos={w_cos:.7f}")

    # 2b. Full end-to-end models_1_20.py backward parity at T_blk in {16, 64, 256} across all 4 modes
    for mode in ("IMM-Control", "I1", "I3", "IMM-BilinearZeroScaffold"):
        for t_blk in (16, 64, 256):
            configure_determinism(22900 + t_blk)
            m = _build_mode_model(mode, gates, dev, task="babilong")
            m.train()
            g_cpu = torch.Generator(device="cpu").manual_seed(22950 + t_blk)
            x = torch.randint(4, 500, (2, t_blk * BLOCK_SIZE), generator=g_cpu, dtype=torch.long).to(dev)
            x[:, :BLOCK_SIZE] = PAD_ID
            y = torch.randint(0, 6, (2,), generator=g_cpu, dtype=torch.long).to(dev)
            params = [(nm, p) for nm, p in m.named_parameters() if p.requires_grad]

            lg_cu = m.forward_babilong(x, eager_reference=False)
            loss_cu = F.cross_entropy(lg_cu, y) + float(gates.get("aux_mse_weight", 0.3)) * m._last_aux_mse
            gr_cu = torch.autograd.grad(loss_cu, [p for _, p in params], allow_unused=True)

            lg_ea = m.forward_babilong(x, eager_reference=True)
            loss_ea = F.cross_entropy(lg_ea, y) + float(gates.get("aux_mse_weight", 0.3)) * m._last_aux_mse
            gr_ea = torch.autograd.grad(loss_ea, [p for _, p in params], allow_unused=True)

            w_rel, w_cos, w_nm, w_rn, w_dn = 0.0, 1.0, "", 0.0, 0.0
            nz_max_dn, nz_max_abs, nz_nm, nz_rn, nz_cnt = 0.0, 0.0, "", 0.0, 0
            checked_tensors = 0
            for (nm, _), gc, ge in zip(params, gr_cu, gr_ea):
                if (gc is None) != (ge is None):
                    violations.append(f"Law2 E2E {mode} T={t_blk} {nm}: None mismatch")
                    continue
                if gc is None or ge is None:
                    continue
                checked_tensors += 1
                max_abs, rel, cos, rn = _grad_metrics(ge, gc)
                dn = float((ge.detach().double() - gc.detach().double()).norm().item())
                if rn < 1e-3:
                    # Near-zero-norm tensor (e.g., shift-invariant bias or tiny-norm kv_blocks.1 at T=256)
                    nz_cnt += 1
                    if dn > nz_max_dn or max_abs > nz_max_abs:
                        nz_max_dn = max(nz_max_dn, dn)
                        nz_max_abs = max(nz_max_abs, max_abs)
                        nz_nm, nz_rn = nm, rn
                    if dn > 1e-6 or max_abs > 1e-6:
                        violations.append(
                            f"Law2 E2E {mode} T={t_blk} near-zero {nm} (rn={rn:.2e}): dn={dn:.3e}, max_abs={max_abs:.3e} > 1e-6"
                        )
                    continue
                if rel > w_rel:
                    w_rel, w_nm, w_rn, w_dn = rel, nm, rn, dn
                w_cos = min(w_cos, cos)

            # Also verify x_in (stem input embeddings) gradient parity on T=64
            x_in_rel, x_in_cos = 0.0, 1.0
            if t_blk == 64:
                cap_c: list[torch.Tensor] = []
                cap_e: list[torch.Tensor] = []

                def _make_pre_hook(bucket: list[torch.Tensor]) -> Any:
                    def _pre(_mod: nn.Module, inp: tuple[Any, ...]) -> None:
                        inp[0].register_hook(lambda g: bucket.append(g.detach().clone()))
                    return _pre

                hk = m.stem.register_forward_pre_hook(_make_pre_hook(cap_c))
                lg_xc = m.forward_babilong(x, eager_reference=False)
                (F.cross_entropy(lg_xc, y) + 0.3 * m._last_aux_mse).backward()
                hk.remove()
                m.zero_grad(set_to_none=True)
                hk2 = m.stem.register_forward_pre_hook(_make_pre_hook(cap_e))
                lg_xe = m.forward_babilong(x, eager_reference=True)
                (F.cross_entropy(lg_xe, y) + 0.3 * m._last_aux_mse).backward()
                hk2.remove()
                m.zero_grad(set_to_none=True)
                _, x_in_rel, x_in_cos, _ = _grad_metrics(cap_e[0], cap_c[0])
                if x_in_rel > 1e-4 or x_in_cos < 0.99999:
                    violations.append(f"Law2 E2E {mode} T=64 x_in: rel={x_in_rel:.3e}, cos={x_in_cos:.7f}")

            e2e_rel_tol = 1e-4 if t_blk == 16 else 2e-4
            model_results[f"{mode}_T{t_blk}"] = {
                "checked_param_tensors": checked_tensors,
                "rel_tol": e2e_rel_tol,
                "max_rel_grad_err": w_rel,
                "worst_param": w_nm,
                "worst_ref_norm": w_rn,
                "worst_diff_norm": w_dn,
                "min_cosine_sim": w_cos,
                "near_zero_count": nz_cnt,
                "near_zero_max_diff_norm": nz_max_dn,
                "near_zero_max_abs": nz_max_abs,
                "near_zero_worst_param": nz_nm,
                "near_zero_worst_ref_norm": nz_rn,
                **({"x_in_rel_err": x_in_rel, "x_in_cos": x_in_cos} if t_blk == 64 else {}),
            }
            if w_rel > e2e_rel_tol or w_cos < 0.99999:
                violations.append(
                    f"Law2 E2E {mode} T={t_blk}: max_rel={w_rel:.3e} > {e2e_rel_tol:.1e} ({w_nm}, rn={w_rn:.2e}, dn={w_dn:.2e}), min_cos={w_cos:.7f}"
                )

    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "allow_tf32_matmul": tf32_matmul,
        "allow_tf32_cudnn": tf32_cudnn,
        "raw_op_grad_parity": raw_op_results,
        "e2e_model_grad_parity": model_results,
    }


# ==============================================================================
# LAW 3: Deterministic Backward Repeatability Law
# ==============================================================================
def check_law3_repeat_backward(gates: dict[str, Any], dev: torch.device) -> dict[str, Any]:
    violations: list[str] = []
    enforce_strict_fp32()
    b, t_len = 8, 128

    # 3a. Raw op repeat backward (B=8, T=128)
    kw, diff_inputs = _make_raw_op_inputs(b, t_len, "IMM-BilinearZeroScaffold", dev, seed=23001)
    g_w = torch.Generator(device="cpu").manual_seed(23002)
    out1 = persistent_cabinet_autograd(**kw, ckpt_stride=16)
    w_loss = torch.randn(out1[0].shape, generator=g_w).to(dev)
    inps = [t for _, t in diff_inputs]
    g1 = torch.autograd.grad((out1[0] * w_loss).sum(), inps, retain_graph=True)
    g2 = torch.autograd.grad((out1[0] * w_loss).sum(), inps)
    op_rep_diff = max(float((a - b_g).abs().max().item()) for a, b_g in zip(g1, g2))
    if op_rep_diff != 0.0:
        violations.append(f"Law3 raw op repeat backward max_abs_diff={op_rep_diff} != 0.0")

    # 3b. Full model IMM-BilinearZeroScaffold loss.backward() twice independently (B=8, T_blk=128)
    configure_determinism(23003)
    m = _build_mode_model("IMM-BilinearZeroScaffold", gates, dev, task="babilong")
    m.train()
    x = torch.randint(4, 500, (b, t_len * BLOCK_SIZE), generator=g_w, dtype=torch.long).to(dev)
    y = torch.randint(0, 6, (b,), generator=g_w, dtype=torch.long).to(dev)
    init_sd = {k: v.detach().clone() for k, v in m.state_dict().items()}

    grads_runs: list[dict[str, torch.Tensor]] = []
    xin_grads: list[torch.Tensor] = []
    for _run in range(2):
        m.load_state_dict({k: v.clone() for k, v in init_sd.items()})
        m.zero_grad(set_to_none=True)
        cap_x: list[torch.Tensor] = []

        def _pre_x(_mod: nn.Module, inp: tuple[Any, ...]) -> None:
            inp[0].register_hook(lambda g: cap_x.append(g.detach().clone()))

        hk = m.stem.register_forward_pre_hook(_pre_x)
        lg = m.forward_babilong(x, eager_reference=False)
        loss = F.cross_entropy(lg, y) + float(gates.get("aux_mse_weight", 0.3)) * m._last_aux_mse
        loss.backward()
        hk.remove()
        grads_runs.append({nm: p.grad.detach().clone() for nm, p in m.named_parameters() if p.grad is not None})
        xin_grads.append(cap_x[0])

    model_rep_diff = float((xin_grads[0] - xin_grads[1]).abs().max().item())
    worst_param = "x_in" if model_rep_diff > 0.0 else ""
    for nm in grads_runs[0]:
        d = float((grads_runs[0][nm] - grads_runs[1][nm]).abs().max().item())
        if d > model_rep_diff:
            model_rep_diff = d
            worst_param = nm
    if model_rep_diff != 0.0:
        violations.append(f"Law3 full model loss.backward() repeat diff={model_rep_diff} at {worst_param} != 0.0")

    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "batch_size": b,
        "t_blk": t_len,
        "raw_op_repeat_max_abs_diff": op_rep_diff,
        "full_model_repeat_max_abs_diff": model_rep_diff,
        "worst_param": worst_param,
        "checked_param_tensors": len(grads_runs[0]),
    }


# ==============================================================================
# LAW 4: Checkpoint-Stride Invariance Law (C = 8 vs 16 vs 32)
# ==============================================================================
def check_law4_stride_invariance(
    gates: dict[str, Any],
    bench_5070: dict[str, Any],
    bench_3060: dict[str, Any],
    dev: torch.device,
) -> dict[str, Any]:
    violations: list[str] = []
    enforce_strict_fp32()
    configure_determinism(24001)
    b, t_blk = 16, 512
    m = _build_mode_model("IMM-BilinearZeroScaffold", gates, dev, task="babilong")
    m.train()
    g_cpu = torch.Generator(device="cpu").manual_seed(24002)
    x = torch.randint(4, 500, (b, t_blk * BLOCK_SIZE), generator=g_cpu, dtype=torch.long).to(dev)
    y = torch.randint(0, 6, (b,), generator=g_cpu, dtype=torch.long).to(dev)
    params = [p for p in m.parameters() if p.requires_grad]

    # Warmup once on C=16
    lg_w = m.forward_babilong(x, eager_reference=False, ckpt_stride=16)
    (F.cross_entropy(lg_w, y) + 0.3 * m._last_aux_mse).backward()
    m.zero_grad(set_to_none=True)
    del lg_w
    torch.cuda.empty_cache()

    outs: dict[int, torch.Tensor] = {}
    grads: dict[int, tuple[torch.Tensor | None, ...]] = {}
    by_stride: dict[str, Any] = {}
    for c_st in (8, 16, 32):
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)
        base_alloc = int(torch.cuda.memory_allocated(dev))
        lg = m.forward_babilong(x, eager_reference=False, ckpt_stride=c_st)
        loss = F.cross_entropy(lg, y) + float(gates.get("aux_mse_weight", 0.3)) * m._last_aux_mse
        torch.cuda.synchronize(dev)
        act_bytes = int(torch.cuda.memory_allocated(dev)) - base_alloc
        g_list = torch.autograd.grad(loss, params, allow_unused=True)
        torch.cuda.synchronize(dev)
        peak_mib = round(float(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2)), 2)
        outs[c_st] = lg.detach().clone()
        grads[c_st] = tuple(g.detach().clone() if g is not None else None for g in g_list)
        by_stride[str(c_st)] = {"act_bytes": act_bytes, "peak_vram_mib": peak_mib}
        del lg, loss, g_list
        torch.cuda.empty_cache()

    live_cmp: dict[str, Any] = {}
    for c_st in (8, 32):
        fwd_diff = float((outs[16] - outs[c_st]).abs().max().item())
        bwd_abs = max(
            float((a - b_g).abs().max().item())
            for a, b_g in zip(grads[16], grads[c_st])
            if a is not None and b_g is not None
        )
        bwd_cos = min(
            float(F.cosine_similarity(a.double().reshape(1, -1), b_g.double().reshape(1, -1), dim=-1).item())
            for a, b_g in zip(grads[16], grads[c_st])
            if a is not None and b_g is not None and a.double().norm().item() > 1e-5
        )
        live_cmp[f"C{c_st}_vs_C16"] = {
            "fwd_max_diff": fwd_diff,
            "bwd_max_abs_diff": bwd_abs,
            "bwd_min_cos": bwd_cos,
        }
        if fwd_diff != 0.0:
            violations.append(f"Law4 live C={c_st} fwd_max_diff={fwd_diff} != 0.0")
        if bwd_abs > 1e-5 or bwd_cos < 0.99999:
            violations.append(f"Law4 live C={c_st} bwd_max_abs_diff={bwd_abs}, cos={bwd_cos}")

    b8, b16, b32 = by_stride["8"]["act_bytes"], by_stride["16"]["act_bytes"], by_stride["32"]["act_bytes"]
    v8, v16, v32 = by_stride["8"]["peak_vram_mib"], by_stride["16"]["peak_vram_mib"], by_stride["32"]["peak_vram_mib"]
    if not (b8 > b16 > b32):
        violations.append(f"Law4 live act_bytes not strictly dropping: C8={b8}, C16={b16}, C32={b32}")
    if not (v8 >= v16 >= v32):
        violations.append(f"Law4 live peak_vram_mib not monotonic: C8={v8}, C16={v16}, C32={v32}")

    # Verify reported stride_scaling in both GPU benchmark JSONs
    bench_summaries: dict[str, Any] = {}
    for tag, doc in (("rtx5070", bench_5070), ("rtx3060", bench_3060)):
        ss = doc.get("stride_scaling", {})
        bs_m = ss.get("by_stride", {})
        sb8, sb16, sb32 = bs_m["8"]["act_bytes"], bs_m["16"]["act_bytes"], bs_m["32"]["act_bytes"]
        sv8, sv16, sv32 = bs_m["8"]["peak_vram_mib"], bs_m["16"]["peak_vram_mib"], bs_m["32"]["peak_vram_mib"]
        if not (sb8 > sb16 > sb32) or not (sv8 >= sv16 >= sv32):
            violations.append(f"Law4 {tag} non-monotonic stride memory: {bs_m}")
        for ck in ("C8_vs_C16", "C32_vs_C16"):
            pr = ss.get("parity", {}).get(ck, {})
            if float(pr.get("fwd_max_diff", 1.0)) != 0.0 or float(pr.get("bwd_max_abs_diff", 1.0)) > 1e-5:
                violations.append(f"Law4 {tag} {ck} parity violation: {pr}")
        bench_summaries[tag] = ss

    del m, x, y, outs, grads
    torch.cuda.empty_cache()
    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "live": {"batch_size": b, "t_blk": t_blk, "by_stride": by_stride, "parity": live_cmp},
        "bench_reports": bench_summaries,
    }


# ==============================================================================
# LAW 5: End-to-End Training Speedup Law
# ==============================================================================
def check_law5_speedup_and_s1_s4(
    gates: dict[str, Any],
    bench_5070: dict[str, Any],
    bench_3060: dict[str, Any],
    dev: torch.device,
) -> dict[str, Any]:
    violations: list[str] = []
    enforce_strict_fp32()

    # 5a. Check bench JSONs (RTX 5070 & RTX 3060)
    json_speedups: dict[str, Any] = {}
    for tag, doc in (("rtx5070", bench_5070), ("rtx3060", bench_3060)):
        sw = doc.get("sweep", {})
        sp_map: dict[str, Any] = {}
        for t_key in ("T512_B8", "T2048_B4", "T4096_B2"):
            s_d = sw.get(t_key, {}).get("speedups", {})
            sp_map[t_key] = s_d
            for arm_sp in ("IMM-I1_cuda_vs_eager", "IMM-BilinearZeroScaffold_cuda_vs_eager"):
                val = s_d.get(arm_sp)
                if val is None or float(val) < 15.0:
                    violations.append(f"Law5 {tag} {t_key}.{arm_sp}={val} < 15.0")
        eq = doc.get("s1_s4_training_equivalence", {})
        mean_acc_diff = abs(
            float(eq.get("s1_s4_test_acc_cuda", {}).get("mean", 0.0))
            - float(eq.get("s1_s4_test_acc_eager", {}).get("mean", 1.0))
        )
        if (
            float(eq.get("param_cosine_sim", 0.0)) < 0.9999
            or float(eq.get("final_loss_abs_diff", 1.0)) > 5e-3
            or mean_acc_diff > 5e-3
        ):
            violations.append(f"Law5 {tag} s1_s4_training_equivalence violation (mean_acc_diff={mean_acc_diff:.4e}): {eq}")
        json_speedups[tag] = {"sweep_speedups": sp_map, "s1_s4_training_equivalence": eq}

    # 5b. Live T=512 CUDA-vs-Eager fwd+bwd timing check (allow_tf32 == False)
    configure_determinism(25001)
    m = _build_mode_model("IMM-BilinearZeroScaffold", gates, dev, task="babilong")
    m.train()
    b_tm, t_tm = 8, 512
    x_tm = torch.randint(4, 500, (b_tm, t_tm * BLOCK_SIZE), device=dev, dtype=torch.long)
    y_tm = torch.randint(0, 6, (b_tm,), device=dev, dtype=torch.long)

    def _step(eager: bool) -> float:
        m.zero_grad(set_to_none=True)
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        lg = m.forward_babilong(x_tm, eager_reference=eager)
        loss = F.cross_entropy(lg, y_tm) + 0.3 * m._last_aux_mse
        loss.backward()
        torch.cuda.synchronize(dev)
        return (time.perf_counter() - t0) * 1000.0

    _ = _step(False)
    cuda_ms = float(np.mean([_step(False) for _ in range(3)]))
    eager_ms = _step(True)
    live_speedup = float(eager_ms / max(cuda_ms, 1e-6))
    if live_speedup < 15.0:
        violations.append(f"Law5 live T=512 speedup={live_speedup:.2f}x < 15.0x (cuda={cuda_ms:.2f}ms, eager={eager_ms:.2f}ms)")
    del m, x_tm, y_tm
    torch.cuda.empty_cache()

    # 5c. Live S1..S4 training equivalence (20 steps, CUDA vs Eager from identical init & batches)
    configure_determinism(20902)
    suite = build_stress_suite(209)
    worlds = ("S1", "S2", "S3", "S4")
    train_in = {sk: prepare_stress_inputs(suite[sk]["train"], dev) for sk in worlds}

    def _make_s14() -> IMMCabinetAutogradExt:
        return IMMCabinetAutogradExt(
            vocab_size=STRESS_VOCAB_SIZE,
            ff_stem=int(gates.get("ff_stem", 128)),
            n_trunk_layers=int(gates.get("n_trunk_layers", 3)),
            ff_trunk=int(gates.get("ff_trunk_bilinear", 360)),
            ff_head=int(gates.get("ff_head", 128)),
            ff_kv=int(gates.get("ff_kv", 64)),
            block_size=16,
            use_clause_stem=True,
            use_u1_sinks=True,
            use_mid_xattn=True,
            use_vec_riccati=True,
            use_bilinear_coupling=True,
            use_beta=True,
            control_mode=False,
            n_iters=1,
            gamma_prior=float(gates.get("gamma_prior", 0.3)),
            damping=float(gates.get("damping", 0.02)),
            ckpt_stride=int(gates.get("ckpt_stride", 16)),
            task="both",
        ).to(dev)

    mod_cu = _make_s14()
    mod_ea = _make_s14()
    mod_ea.load_state_dict({k: v.clone() for k, v in mod_cu.state_dict().items()})
    opt_cu = torch.optim.SGD(mod_cu.parameters(), lr=0.01)
    opt_ea = torch.optim.SGD(mod_ea.parameters(), lr=0.01)
    rng = np.random.default_rng(20902)
    aux_w = float(gates.get("aux_mse_weight", 0.3))
    n_live_steps = 20
    batches: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for step in range(n_live_steps):
        sk = worlds[step % 4]
        d = train_in[sk]
        idx_np = rng.choice(d["stream_tokens"].shape[0], size=32, replace=False)
        idx_t = torch.as_tensor(idx_np, device=dev, dtype=torch.long)
        batches.append((
            d["stream_tokens"][idx_t],
            torch.as_tensor(d["eval_mask"][idx_np], device=dev, dtype=torch.bool),
            torch.as_tensor(d["targets"][idx_np], device=dev, dtype=torch.long),
        ))

    mod_cu.train()
    mod_ea.train()
    losses_cu, losses_ea = [], []
    for toks, ev_m, tgts in batches:
        opt_cu.zero_grad(set_to_none=True)
        lg = mod_cu.forward_sequence_steps(toks, eager_reference=False, soft_routing=True)
        loss = F.cross_entropy(lg[ev_m], tgts[ev_m]) + aux_w * mod_cu._last_aux_mse
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mod_cu.parameters(), 1.0)
        opt_cu.step()
        losses_cu.append(float(loss.item()))

    for toks, ev_m, tgts in batches:
        opt_ea.zero_grad(set_to_none=True)
        lg = mod_ea.forward_sequence_steps(toks, eager_reference=True, soft_routing=True)
        loss = F.cross_entropy(lg[ev_m], tgts[ev_m]) + aux_w * mod_ea._last_aux_mse
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mod_ea.parameters(), 1.0)
        opt_ea.step()
        losses_ea.append(float(loss.item()))

    vec_c = torch.cat([p.detach().double().reshape(-1) for p in mod_cu.parameters()])
    vec_e = torch.cat([p.detach().double().reshape(-1) for p in mod_ea.parameters()])
    live_cos = float(F.cosine_similarity(vec_c.unsqueeze(0), vec_e.unsqueeze(0), dim=-1).item())
    live_loss_diff = abs(losses_cu[-1] - losses_ea[-1])
    if live_cos < 0.9999 or live_loss_diff > 1e-3:
        violations.append(f"Law5 live S1..S4 equiv: cos={live_cos}, loss_diff={live_loss_diff}")

    tf32_post = bool(torch.backends.cuda.matmul.allow_tf32) or bool(torch.backends.cudnn.allow_tf32)
    if tf32_post:
        violations.append("Law5: allow_tf32 became True")

    del mod_cu, mod_ea, opt_cu, opt_ea, train_in
    torch.cuda.empty_cache()
    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "allow_tf32": tf32_post,
        "live_T512_B8": {"cuda_ms": round(cuda_ms, 3), "eager_ms": round(eager_ms, 3), "speedup": round(live_speedup, 2)},
        "live_s1_s4_20step": {
            "param_cosine_sim": live_cos,
            "final_loss_abs_diff": live_loss_diff,
            "max_step_loss_diff": max(abs(a - b) for a, b in zip(losses_cu, losses_ea)),
        },
        "bench_json_reports": json_speedups,
    }


# ==============================================================================
# LAW 6: Zero-Scaffold AST Law
# ==============================================================================
def check_law6_zero_scaffold_ast() -> dict[str, Any]:
    violations: list[str] = []
    targets = [KERNEL_PATH] + sorted(PKG_DIR.glob("*.py"))
    scanned: list[str] = []
    detach_audit: list[str] = []

    forbidden_idents = {"tol", "logdet", "slogdet", "tr_exc", "occ_mask", "self_mask", "is_self", "s_maha", "alpha_q", "surprise"}
    forbidden_attrs = {"clamp", "clamp_", "clamp_min", "clamp_min_", "clamp_max", "clamp_max_", "logdet", "slogdet", "masked_fill", "masked_fill_"}

    for py_path in targets:
        scanned.append(py_path.name)
        src = py_path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=py_path.name)

        parents: dict[ast.AST, ast.AST] = {}
        for parent in ast.walk(tree):
            for ch in ast.iter_child_nodes(parent):
                parents[ch] = parent

        def _enclosing(n: ast.AST) -> tuple[str | None, str | None]:
            cls_nm, fn_nm = None, None
            cur = n
            while cur in parents:
                cur = parents[cur]
                if fn_nm is None and isinstance(cur, ast.FunctionDef):
                    fn_nm = cur.name
                elif cls_nm is None and isinstance(cur, ast.ClassDef):
                    cls_nm = cur.name
            return cls_nm, fn_nm

        for node in ast.walk(tree):
            ln = getattr(node, "lineno", 0)
            if isinstance(node, ast.Import):
                for a in node.names:
                    if a.name in ("re", "regex") or a.name.startswith(("re.", "regex.")):
                        violations.append(f"Law6 AST {py_path.name}:{ln}: forbidden `import {a.name}`")
            elif isinstance(node, ast.ImportFrom):
                if node.module in ("re", "regex") or (node.module or "").startswith(("re.", "regex.")):
                    violations.append(f"Law6 AST {py_path.name}:{ln}: forbidden `from {node.module} import ...`")
            elif isinstance(node, ast.Attribute):
                if node.attr in forbidden_attrs:
                    violations.append(f"Law6 AST {py_path.name}:{ln}: forbidden `.{node.attr}`")
                if node.attr in ("detach", "detach_"):
                    cls_nm, fn_nm = _enclosing(node)
                    call_src = ast.unparse(parents[node]) if node in parents else ""
                    recv = ast.unparse(node.value) if hasattr(node, "value") else ""
                    loc = f"{py_path.name}:{ln} ({cls_nm}.{fn_nm}): `{call_src}`"
                    detach_audit.append(loc)
                    if py_path.name == "persistent_cabinet_autograd_cuda.py":
                        allowed_fns = {"_real_schur_skew", "_grad_metrics", "_elem_rel_err", "_run_unit_tests", "_run_e2e_tests", "_run_speed_smoke"}
                        if fn_nm not in allowed_fns:
                            violations.append(f"Law6 AST {loc}: unexpected detach in kernel file")
                    elif "mu" in recv.lower() or "lam" in recv.lower():
                        violations.append(f"Law6 AST {loc}: forbidden mu/lam detach")
                    elif py_path.name == "models_1_20.py":
                        # Allow ONLY straight-through router `route_probs.detach()`, aux MSE target `v_seq[:, 1:].detach()`, and ZeroParamLastMention
                        ok_st = cls_nm == "IMMCabinetAutogradExt" and fn_nm == "_rollout" and ("route_probs.detach()" in call_src or "v_seq[:, 1:].detach()" in call_src)
                        ok_zp = cls_nm == "ZeroParamLastMention"
                        if not (ok_st or ok_zp):
                            violations.append(f"Law6 AST {loc}: unexpected detach in models_1_20.py")
            elif isinstance(node, ast.Name):
                if node.id in forbidden_idents or node.id in ("re", "regex"):
                    violations.append(f"Law6 AST {py_path.name}:{ln}: forbidden identifier `{node.id}`")
                if "mask" in node.id.lower():
                    cls_nm, fn_nm = _enclosing(node)
                    # Allowlist ONLY: LocalBlockStem pad_mask, CausalTFRoPEBlockExt attn_mask, diagnostic-only block masks, train eval_mask
                    ok_pad = py_path.name == "models_1_20.py" and cls_nm == "LocalBlockStem" and node.id == "pad_mask"
                    ok_diag = py_path.name in ("datasets_1_20.py", "eval_ext_1_20_3.py") and "diagnostic" in node.id.lower() or node.id in ("fact_block_mask", "distractor_block_mask", "fact_blk_mask", "distractor_blk_mask")
                    if not (ok_pad or ok_diag):
                        violations.append(f"Law6 AST {py_path.name}:{ln} ({cls_nm}.{fn_nm}): unexpected mask `{node.id}`")

        # Check IMM classes & kernel file for zero attn_mask keyword
        if py_path.name in ("persistent_cabinet_autograd_cuda.py", "models_1_20.py"):
            for node in ast.walk(tree):
                if isinstance(node, ast.keyword) and node.arg == "attn_mask":
                    cls_nm, fn_nm = _enclosing(node)
                    if not (py_path.name == "models_1_20.py" and cls_nm == "CausalTFRoPEBlockExt"):
                        violations.append(f"Law6 AST {py_path.name}:{getattr(node, 'lineno', 0)} ({cls_nm}.{fn_nm}): forbidden `attn_mask`")

    # Check CUDA C++ source for hidden clamps / logdet / surprise gates
    k_src = KERNEL_PATH.read_text(encoding="utf-8")
    for pat in (r"\bclamp\b", r"\bfminf\b", r"\bfmaxf\b", r"\blogdet\b", r"\bslogdet\b", r"\bsurprise\b", r"\bs_maha\b", r"\btol\b"):
        for m in re.finditer(pat, k_src):
            ln_no = k_src[: m.start()].count("\n") + 1
            violations.append(f"Law6 CUDA src line {ln_no}: matched `{m.group(0)}`")

    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "scanned_files": scanned,
        "detach_locations_audited": len(detach_audit),
        "detach_audit": detach_audit,
    }


# ==============================================================================
# LAW 7: Congruent SPD CI & O(1) Byte-Invariance Law
# ==============================================================================
def check_law7_spd_and_o1_bytes(
    models_sb: dict[str, nn.Module],
    models_bb: dict[str, nn.Module],
    ds: dict[str, Any],
    train_smoke: dict[str, Any],
    eval_smoke: dict[str, Any],
    dev: torch.device,
) -> dict[str, Any]:
    violations: list[str] = []

    # 7a. Live min_eig(lam_eff) >= 0.25 on StateBench & BABILong streams (IMM-BilinearZeroScaffold)
    bz_sb = models_sb["IMM-BilinearZeroScaffold"]
    bz_bb = models_bb["IMM-BilinearZeroScaffold"]
    assert isinstance(bz_sb, IMMCabinetAutogradExt) and isinstance(bz_bb, IMMCabinetAutogradExt)
    pfx_16, _, _ = collate_statebench_batch(ds["statebench"]["val"][:16], device=dev)
    bb_32, _ = collate_babilong_batch(ds["babilong"]["val"][:32], device=dev)
    with torch.no_grad():
        st_sb = bz_sb.encode_prefix(pfx_16, eager_reference=False)
        st_bb = bz_bb.encode_prefix(bb_32, eager_reference=False)
        eig_sb = float(torch.linalg.eigvalsh(0.5 * (st_sb["lam_slots"] + st_sb["lam_slots"].transpose(-1, -2))).amin().item())
        eig_bb = float(torch.linalg.eigvalsh(0.5 * (st_bb["lam_slots"] + st_bb["lam_slots"].transpose(-1, -2))).amin().item())
    min_eig_live = min(eig_sb, eig_bb)
    if min_eig_live < 0.25:
        violations.append(f"Law7 live min_eig(lam_eff)={min_eig_live:.6f} < 0.25 (sb={eig_sb:.6f}, bb={eig_bb:.6f})")
    ev_eig = float(eval_smoke["audits"]["min_eig_lam_eff_zs"])
    if ev_eig < 0.25:
        violations.append(f"Law7 eval_smoke min_eig_lam_eff_zs={ev_eig:.6f} < 0.25")

    # 7b. O(1) state bytes invariance across T = 64, 512, 4096, 16384, 32768 tokens
    o1_const = _compute_o1_state_bytes_v120()
    expected_keys = {"Ttok64", "Ttok512", "Ttok4096", "Ttok16384", "Ttok32768"}
    o1_live: dict[str, Any] = {}
    with torch.no_grad():
        for arm, m in (("IMM-Control", models_bb["IMM-Control"]), ("IMM-BilinearZeroScaffold", bz_bb)):
            assert isinstance(m, IMMCabinetAutogradExt)
            sizes: dict[str, int] = {}
            for t_tok in (64, 512, 4096, 16384, 32768):
                xb = torch.randint(4, 200, (1, t_tok), device=dev)
                st = m.encode_prefix(xb, eager_reference=False)
                # Measure exact bytes of persistent recurrent state carried in cab_init + kv_*
                tot_b = 0
                for t in st["cab_init"]:
                    tot_b += int(t.numel() * t.element_size())
                for k_l in ("kv_x_prev", "kv_k_tape", "kv_v_tape", "kv_filled", "kv_ptr"):
                    for t in st[k_l]:
                        tot_b += int(t.numel() * t.element_size())
                sizes[f"Ttok{t_tok}"] = tot_b
                del xb, st
            bdiff = max(sizes.values()) - min(sizes.values())
            o1_live[arm] = {"sizes": sizes, "byte_diff": bdiff, "formula_bytes": o1_const}
            if bdiff != 0 or any(v != 12705 for v in sizes.values()):
                violations.append(f"Law7 live {arm}: non-O(1) or size != 12705: {sizes}")

    for arm in ("IMM-Control", "IMM-BilinearZeroScaffold"):
        ev_o = eval_smoke["audits"]["o1_byte_audit"].get(arm, {})
        tr_o = train_smoke["audits"]["o1_byte_audit"].get(arm, {})
        if set(ev_o.get("sizes", {}).keys()) != expected_keys or int(ev_o.get("byte_diff", -1)) != 0 or any(int(v) != 12705 for v in ev_o.get("sizes", {}).values()):
            violations.append(f"Law7 eval_smoke {arm} o1_byte_audit mismatch: {ev_o}")
        if int(tr_o.get("byte_diff", -1)) != 0 or any(int(v) != 12705 for v in tr_o.get("sizes", {}).values()):
            violations.append(f"Law7 train_smoke {arm} o1_byte_audit mismatch: {tr_o}")

    # 7c. Verify ZERO ckpt_buf allocated under torch.no_grad()!
    # Check both AST/source of PersistentCabinetAutograd.forward & HybridKVRingAutograd.forward AND live CUDA allocation delta
    k_tree = ast.parse(KERNEL_PATH.read_text(encoding="utf-8"), filename=KERNEL_PATH.name)
    nograd_ckpt_alloc_bugs: list[str] = []
    for cls_nm in ("PersistentCabinetAutograd", "HybridKVRingAutograd"):
        cls_node = next(n for n in ast.walk(k_tree) if isinstance(n, ast.ClassDef) and n.name == cls_nm)
        fwd_node = next(n for n in cls_node.body if isinstance(n, ast.FunctionDef) and n.name == "forward")
        fwd_src = ast.unparse(fwd_node)
        has_grad_guard = (
            "needs_input_grad" in fwd_src
            and "if save_ckpt:" in fwd_src
            and "ckpt_buf = torch.empty(1," in fwd_src
        )
        if not has_grad_guard:
            nograd_ckpt_alloc_bugs.append(f"{KERNEL_PATH.name} ({cls_nm}.forward): missing `if save_ckpt:` guard")

    b_ng, t_ng = 16, 4096
    nograd_peak_by_stride: dict[str, int] = {}
    with torch.no_grad():
        v_seq = torch.randn(b_ng, t_ng, D_STATE, device=dev)
        v0_seq = torch.randn(b_ng, t_ng, D_STATE, device=dev)
        alpha = torch.sigmoid(torch.randn(b_ng, t_ng, K_STAGES, device=dev))
        el = torch.randn(b_ng, t_ng, K_STAGES, device=dev)
        pa = torch.randn(b_ng, t_ng, K_STAGES, D_STATE, device=dev)
        route_st = torch.softmax(torch.randn(b_ng, t_ng, K_CAB, device=dev), dim=-1)
        valid_blk = torch.ones(b_ng, t_ng, dtype=torch.bool, device=dev)
        torus = torch.randn(4, 16, device=dev)
        rs = torch.randn(4, D_STATE, D_STATE, device=dev)
        g_roots = rs - rs.transpose(-1, -2)
        wq = torch.randn(16, D_STATE, device=dev)
        wk = torch.randn(16, K_STAGES, device=dev)
        wv = torch.randn(D_STATE, K_STAGES, device=dev)
        gam = torch.tensor(0.1, device=dev)
        tq = torch.full((K_STAGES,), -3.0, device=dev)
        ccb = torch.randn(b_ng, t_ng, K_STAGES, device=dev)
        pcb = torch.randn(b_ng, t_ng, K_STAGES, D_STATE, device=dev)
        _ = persistent_cabinet_autograd(
            v_seq, v0_seq, alpha, el, pa, route_st, valid_blk, torus, g_roots, wq, wk, wv, gam, tq,
            c_cb=ccb, p_cb=pcb, ckpt_stride=8,
        )
        torch.cuda.synchronize(dev)
        for c_st in (8, 16, 32):
            torch.cuda.reset_peak_memory_stats(dev)
            base = int(torch.cuda.memory_allocated(dev))
            out = persistent_cabinet_autograd(
                v_seq, v0_seq, alpha, el, pa, route_st, valid_blk, torus, g_roots, wq, wk, wv, gam, tq,
                c_cb=ccb, p_cb=pcb, ckpt_stride=c_st,
            )
            torch.cuda.synchronize(dev)
            nograd_peak_by_stride[f"C{c_st}"] = int(torch.cuda.max_memory_allocated(dev)) - base
            del out

        # Also check HybridKVRingAutograd under torch.no_grad()
        qk = torch.randn(b_ng, t_ng, D_KV, device=dev)
        kk = torch.randn(b_ng, t_ng, D_KV, device=dev)
        vk = torch.randn(b_ng, t_ng, D_KV, device=dev)
        gk = torch.sigmoid(torch.randn(b_ng, t_ng, 1, device=dev))
        kt0 = torch.zeros(b_ng, MAX_M_KV, D_KV, device=dev)
        vt0 = torch.zeros(b_ng, MAX_M_KV, D_KV, device=dev)
        f0 = torch.zeros(b_ng, MAX_M_KV, device=dev)
        p0 = torch.cat([torch.ones(b_ng, 1, device=dev), torch.zeros(b_ng, MAX_M_KV - 1, device=dev)], dim=-1)
        _ = hybrid_kv_ring_autograd(qk, kk, vk, gk, valid_blk, kt0, vt0, f0, p0, ckpt_stride=8)
        torch.cuda.synchronize(dev)
        for c_st in (8, 32):
            torch.cuda.reset_peak_memory_stats(dev)
            base = int(torch.cuda.memory_allocated(dev))
            out_kv = hybrid_kv_ring_autograd(qk, kk, vk, gk, valid_blk, kt0, vt0, f0, p0, ckpt_stride=c_st)
            torch.cuda.synchronize(dev)
            nograd_peak_by_stride[f"KV_C{c_st}"] = int(torch.cuda.max_memory_allocated(dev)) - base
            del out_kv

    cab_nograd_ckpt_diff = nograd_peak_by_stride["C8"] - nograd_peak_by_stride["C32"]
    kv_nograd_ckpt_diff = nograd_peak_by_stride["KV_C8"] - nograd_peak_by_stride["KV_C32"]
    if nograd_ckpt_alloc_bugs or cab_nograd_ckpt_diff > 1024 or kv_nograd_ckpt_diff > 1024:
        violations.append(
            f"Law7 torch.no_grad() allocates ckpt_buf! Cabinet C8-C32 peak delta={cab_nograd_ckpt_diff:,} B, "
            f"HybridKV C8-C32 peak delta={kv_nograd_ckpt_diff:,} B (sources: {nograd_ckpt_alloc_bugs})"
        )

    torch.cuda.empty_cache()
    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "live_min_eig_lam_eff": {"statebench": eig_sb, "babilong": eig_bb, "min": min_eig_live},
        "eval_smoke_min_eig_zs": ev_eig,
        "live_o1_bytes": o1_live,
        "nograd_ckpt_buf_audit": {
            "peak_bytes_by_stride_B16_T4096": nograd_peak_by_stride,
            "cabinet_C8_minus_C32_bytes": cab_nograd_ckpt_diff,
            "kv_C8_minus_C32_bytes": kv_nograd_ckpt_diff,
            "unconditional_alloc_sites": nograd_ckpt_alloc_bugs,
        },
    }


# ==============================================================================
# LAW 8: Upstream Split & Distractor Firewall Law
# ==============================================================================
def check_law8_splits_and_distractor_firewall(
    gates: dict[str, Any],
    ds: dict[str, Any],
    train_smoke: dict[str, Any],
    eval_smoke: dict[str, Any],
    ckpt: dict[str, Any],
) -> dict[str, Any]:
    violations: list[str] = []

    # 8a. 449/449 upstream raw files match dataset_manifest_sha256.json
    pub_manifest = json.loads(MANIFEST_DATA_PATH.read_text(encoding="utf-8"))
    staged_manifest_path = V119_DATASET_DIR / "dataset_manifest_sha256.json"
    if not staged_manifest_path.exists() or _sha256_file(MANIFEST_DATA_PATH) != _sha256_file(staged_manifest_path):
        violations.append("Law8: staged dataset_manifest_sha256.json missing or mismatched")

    files_map = pub_manifest.get("files", {})
    expected_total = int(pub_manifest.get("total_files", -1))
    if expected_total != 449 or len(files_map) != 449:
        violations.append(f"Law8: expected 449 manifest files, got {expected_total}/{len(files_map)}")

    verified_files = 0
    for rel, meta in sorted(files_map.items()):
        fp = V119_DATASET_DIR / rel
        if not fp.exists():
            violations.append(f"Law8: missing dataset file {fp}")
            continue
        if fp.stat().st_size != int(meta["bytes"]) or _sha256_file(fp) != str(meta["sha256"]):
            violations.append(f"Law8: mismatch on {rel}")
            continue
        verified_files += 1

    tok_path = V119_DATASET_DIR / "tokenizer_1_19.json"
    tok_sha = _sha256_file(tok_path) if tok_path.exists() else ""
    man_sha = _sha256_file(MANIFEST_DATA_PATH)
    for tag, val in (
        ("ds['tokenizer_sha256']", ds.get("tokenizer_sha256")),
        ("ckpt['tokenizer_sha256']", ckpt.get("tokenizer_sha256")),
        ("train_smoke['tokenizer_sha256']", train_smoke.get("tokenizer_sha256")),
        ("eval_smoke['tokenizer_sha256']", eval_smoke.get("tokenizer_sha256")),
    ):
        if val != tok_sha:
            violations.append(f"Law8: tokenizer_sha256 mismatch {tag}={val} != {tok_sha}")
    for tag, val in (
        ("ckpt['manifest_sha256']", ckpt.get("manifest_sha256")),
        ("train_smoke.dataset_integrity", train_smoke.get("dataset_integrity", {}).get("manifest_sha256")),
        ("eval_smoke.dataset_integrity", eval_smoke.get("dataset_integrity", {}).get("manifest_sha256")),
    ):
        if val != man_sha:
            violations.append(f"Law8: manifest_sha256 mismatch {tag}={val} != {man_sha}")

    # 8b. Distractor manifest & PG19 sentences zero-overlap firewall (32-char / 64-char / SHA-256)
    dist_man = json.loads(DISTRACTOR_MANIFEST_PATH.read_text(encoding="utf-8"))
    pg_path = Path(gates["pg19_distractors_path"])
    raw_qa4_path = Path(dist_man["raw_qa4_1k_path"])
    if not pg_path.exists() or _sha256_file(pg_path) != str(dist_man["pg19_train_distractors_sha256"]):
        violations.append("Law8: pg19_train_distractors.json SHA-256 mismatch vs distractor_manifest")
    if not raw_qa4_path.exists() or _sha256_file(raw_qa4_path) != str(dist_man["raw_qa4_1k_sha256"]):
        violations.append("Law8: raw_qa4_1k.json SHA-256 mismatch vs distractor_manifest")
    pg_sha = _sha256_file(pg_path)
    for tag, val in (
        ("ds['pg19_sha256']", ds.get("pg19_sha256")),
        ("ckpt['pg19_sha256']", ckpt.get("pg19_sha256")),
        ("train_smoke['pg19_sha256']", train_smoke.get("pg19_sha256")),
        ("eval_smoke['pg19_sha256']", eval_smoke.get("pg19_sha256")),
    ):
        if val != pg_sha:
            violations.append(f"Law8: pg19_sha256 mismatch {tag}={val} != {pg_sha}")

    pg_data = json.loads(pg_path.read_text(encoding="utf-8"))
    pg_train = [str(s) for s in pg_data["train_sentences"]]
    pg_val = [str(s) for s in pg_data["val_sentences"]]
    exp_tr = int(dist_man["counts"]["train_sentences"])
    exp_va = int(dist_man["counts"]["val_sentences"])
    if len(pg_train) != exp_tr or len(pg_val) != exp_va or exp_tr <= 0 or exp_va <= 0:
        violations.append(f"Law8: expected {exp_tr} train / {exp_va} val PG19 sentences, got {len(pg_train)}/{len(pg_val)}")
    tr_val_ov = len(set(pg_train) & set(pg_val))
    if tr_val_ov != 0:
        violations.append(f"Law8: PG19 train/val overlap={tr_val_ov}")

    pg_all = pg_train + pg_val
    pg_hashes = {_sha256_bytes(s.encode("utf-8")) for s in pg_all}
    pg32: set[str] = set()
    pg64: set[str] = set()
    pg_short32: set[str] = set()
    for s in pg_all:
        if len(s) < 32:
            pg_short32.add(s)
        else:
            for i in range(0, len(s) - 31):
                pg32.add(s[i : i + 32])
        if len(s) >= 64:
            for i in range(0, len(s) - 63):
                pg64.add(s[i : i + 64])

    # Check ALL StateBench splits (train/val/test_1x/4x/16x)
    sb = ds["statebench"]
    sb_splits = ("train", "val", "test_1x", "test_4x", "test_16x")
    sb_wanted: dict[tuple[str, str], str] = {}
    for sp in sb_splits:
        for ex in sb[sp]:
            sb_wanted[(ex.config, ex.source_example_id)] = sp
    sb_raw_hashes: dict[str, set[str]] = {sp: set() for sp in sb_splits}
    sb_pg_32, sb_pg_64, sb_pg_sha = 0, 0, 0
    sb_base = V119_DATASET_DIR / "state-bench" / "data"
    for cfg in STATEBENCH_CONFIGS:
        for fn in sorted(glob.glob(str(sb_base / cfg / "*.parquet"))):
            tab = pq.read_table(fn, columns=["source_example_id", "prefix", "choices"])
            for seid, pfx, ch in zip(
                tab["source_example_id"].to_pylist(),
                tab["prefix"].to_pylist(),
                tab["choices"].to_pylist(),
            ):
                sp_hit = sb_wanted.get((cfg, str(seid)))
                if sp_hit is None:
                    continue
                txt = str(pfx) + "\n" + "\n".join(str(c) for c in ch)
                h = _sha256_bytes(txt.encode("utf-8"))
                sb_raw_hashes[sp_hit].add(h)
                if h in pg_hashes:
                    sb_pg_sha += 1
                for ps in pg_short32:
                    if ps in txt:
                        sb_pg_32 += 1
                for i in range(0, max(0, len(txt) - 31)):
                    if txt[i : i + 32] in pg32:
                        sb_pg_32 += 1
                        break
                for i in range(0, max(0, len(txt) - 63), 4):
                    if txt[i : i + 64] in pg64:
                        sb_pg_64 += 1
                        break

    sb_split_ov = 0
    for i in range(len(sb_splits)):
        for j in range(i + 1, len(sb_splits)):
            a, b = sb_splits[i], sb_splits[j]
            sb_split_ov += len(sb_raw_hashes[a] & sb_raw_hashes[b])
    if sb_split_ov or sb_pg_32 or sb_pg_64 or sb_pg_sha:
        violations.append(
            f"Law8 StateBench overlap: split_raw={sb_split_ov}, pg32={sb_pg_32}, pg64={sb_pg_64}, pg_sha={sb_pg_sha}"
        )

    # Check ALL BABILong val & test_0k..32k splits
    tok = ds["tokenizer"]
    bb_pg_32, bb_pg_64, bb_pg_sha = 0, 0, 0
    bb_tr_va_hashes: set[str] = set()
    bb_tr_va_128: set[str] = set()
    need_per_task = int(gates["bb_train_per_task"]) + int(gates["bb_val_per_task"])
    for task in BABILONG_TASKS:
        p_tr = V119_DATASET_DIR / "babilong-train-5k-samples" / "data" / task / "0k.json"
        raw_tr = json.loads(p_tr.read_text(encoding="utf-8"))
        kept = 0
        for item in raw_tr:
            if kept >= need_per_task:
                break
            ids_raw = tok.encode(str(item["input"])).ids + [1] + tok.encode(str(item["question"])).ids
            # Check raw length matching datasets_1_19 filtering
            pad_len = ((len(ids_raw) + BLOCK_SIZE - 1) // BLOCK_SIZE) * BLOCK_SIZE
            if pad_len > MAX_TRAIN_SEQ_LEN:
                continue
            kept += 1
            txt = str(item["input"]) + "\n" + str(item["question"])
            bb_tr_va_hashes.add(_sha256_bytes(txt.encode("utf-8")))
            for i in range(0, max(0, len(txt) - 127), 16):
                bb_tr_va_128.add(txt[i : i + 128])
            if kept > int(gates["bb_train_per_task"]):
                # BABILong val split
                if _sha256_bytes(txt.encode("utf-8")) in pg_hashes:
                    bb_pg_sha += 1
                for i in range(0, max(0, len(txt) - 31)):
                    if txt[i : i + 32] in pg32:
                        bb_pg_32 += 1
                        break
                for i in range(0, max(0, len(txt) - 63), 4):
                    if txt[i : i + 64] in pg64:
                        bb_pg_64 += 1
                        break
        for lt in BABILONG_TEST_LENGTHS:
            p_te = V119_DATASET_DIR / "babilong" / "data" / task / f"{lt}.json"
            raw_te = json.loads(p_te.read_text(encoding="utf-8"))
            for item in raw_te:
                txt = str(item["input"]) + "\n" + str(item["question"])
                h = _sha256_bytes(txt.encode("utf-8"))
                if h in pg_hashes:
                    bb_pg_sha += 1
                for ps in pg_short32:
                    if ps in txt:
                        bb_pg_32 += 1
                for i in range(0, max(0, len(txt) - 31)):
                    if txt[i : i + 32] in pg32:
                        bb_pg_32 += 1
                        break
                for i in range(0, max(0, len(txt) - 63), 8):
                    if txt[i : i + 64] in pg64:
                        bb_pg_64 += 1
                        break

    if bb_pg_32 or bb_pg_64 or bb_pg_sha:
        violations.append(f"Law8 BABILong vs PG19 overlap: pg32_stride1={bb_pg_32}, pg64={bb_pg_64}, pg_sha={bb_pg_sha}")

    # Check BABILong train/val vs test token-id overlap
    bb = ds["babilong"]
    tr_va_tok = {_sha256_bytes(bytes(str([t for t in ex.input_ids if t != PAD_ID]), "utf-8")) for ex in (bb["train"] + bb["val"])}
    bb_tok_ov = 0
    for lt in BABILONG_TEST_LENGTHS:
        te_tok = {_sha256_bytes(bytes(str([t for t in ex.input_ids if t != PAD_ID]), "utf-8")) for ex in bb["test"][lt]}
        bb_tok_ov += len(tr_va_tok & te_tok)
    if bb_tok_ov:
        violations.append(f"Law8 BABILong token overlap={bb_tok_ov}")

    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "verified_dataset_files": verified_files,
        "expected_dataset_files": expected_total,
        "pg19_counts": {"train": len(pg_train), "val": len(pg_val), "train_val_overlap": tr_val_ov},
        "statebench_overlaps": {"split_raw": sb_split_ov, "pg32_stride1": sb_pg_32, "pg64": sb_pg_64, "pg_sha": sb_pg_sha},
        "babilong_overlaps": {"tok": bb_tok_ov, "pg32_stride1": bb_pg_32, "pg64": bb_pg_64, "pg_sha": bb_pg_sha},
    }


# ==============================================================================
# LAW 9: Strict max_train_seq_len <= 512 Zero-Shot Extrapolation Law
# ==============================================================================
def check_law9_max_train_seq_len(
    gates: dict[str, Any],
    ds: dict[str, Any],
    eval_smoke: dict[str, Any],
) -> dict[str, Any]:
    violations: list[str] = []
    max_len_gate = int(gates.get("max_train_seq_len", 0))
    if max_len_gate != 512:
        violations.append(f"Law9: gates.max_train_seq_len={max_len_gate} != 512")

    # 9a. Iterate across a full distractor-mixed BABILong epoch + all collated train/val batches
    ep_exs = build_babilong_distractor_epoch(
        ds, seed=209, epoch=1, mix_prob=float(gates.get("distractor_mix_prob", 0.75)), max_seq_len=512
    )
    bb_ep_max = max(len(ex.input_ids) for ex in ep_exs)
    rng = np.random.default_rng(20909)
    bb_batches = _make_length_bucketed_batches(ep_exs, lambda ex: len(ex.input_ids), int(gates.get("batch_size", 64)), rng)
    bb_batch_max = 0
    for chunk in bb_batches:
        inp, _ = collate_babilong_batch(chunk, device="cpu")
        bb_batch_max = max(bb_batch_max, int(inp.shape[1]))
    if bb_ep_max > 512 or bb_batch_max > 512:
        violations.append(f"Law9 BABILong distractor epoch exceeded 512: ex_max={bb_ep_max}, batch_max={bb_batch_max}")

    vsh_max = max(len(ex.input_ids) for ex in ds["val_short_haystack"])
    bb_val_max = max(len(ex.input_ids) for ex in ds["babilong"]["val"])
    if vsh_max > 512 or bb_val_max > 512:
        violations.append(f"Law9 BABILong val exceeded 512: val_sh={vsh_max}, val_0k={bb_val_max}")

    # StateBench train/val examples & packed batches
    sb_tr_batches = _make_statebench_batches(ds["statebench"]["train"], batch_size=int(gates.get("batch_size", 64)), rng=rng, max_seq_len=512)
    sb_va_batches = _make_statebench_batches(ds["statebench"]["val"], batch_size=int(gates.get("batch_size", 64)), rng=None, max_seq_len=512)
    sb_tr_max = max(int(collate_statebench_batch(ch, device="cpu")[0].shape[1]) + int(collate_statebench_batch(ch, device="cpu")[1].shape[2]) for _, ch in sb_tr_batches)
    sb_va_max = max(int(collate_statebench_batch(ch, device="cpu")[0].shape[1]) + int(collate_statebench_batch(ch, device="cpu")[1].shape[2]) for _, ch in sb_va_batches)
    if sb_tr_max > 512 or sb_va_max > 512:
        violations.append(f"Law9 StateBench batch exceeded 512: tr={sb_tr_max}, va={sb_va_max}")

    hi_insts = _collect_hi_instances(V119_DATASET_DIR / "state-bench" / "data")
    hi_leak = sum(1 for ex in ds["statebench"]["train"] + ds["statebench"]["val"] if ex.source_instance_id in hi_insts)
    if hi_leak:
        violations.append(f"Law9 StateBench hi_insts leaked into train/val: {hi_leak}")

    # 9b. AST scan train_ext_1_20_3.py for forbidden long splits
    tr_tree = ast.parse((PKG_DIR / "train_ext_1_20_3.py").read_text(encoding="utf-8"), filename="train_ext_1_20_3.py")
    forbidden_splits = {"test_4x", "test_16x", "1k", "4k", "16k", "32k"}
    for node in ast.walk(tr_tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in forbidden_splits:
            violations.append(f"Law9 AST train_ext_1_20_3.py:{node.lineno}: forbidden split `{node.value}`")

    # 9c. Check beta_diagnostic_val_short_haystack in seed_209_eval_smoke.json
    bd = eval_smoke.get("beta_diagnostic_val_short_haystack", {})
    bf = float(bd.get("mean_beta_fact", 0.0))
    bdi = float(bd.get("mean_beta_distractor", 0.0))
    bmin = float(bd.get("beta_min", 0.0))
    bmax = float(bd.get("beta_max", 1.0))
    if abs(bf - bdi) < 0.01 or not (0.05 < bf < 0.99) or not (0.05 < bdi < 0.99) or not (0.01 < bmin <= bmax < 0.999):
        violations.append(f"Law9 beta diagnostic collapsed or non-informative: {bd}")

    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "babilong_distractor_epoch_max_len": bb_batch_max,
        "babilong_val_short_haystack_max_len": vsh_max,
        "statebench_train_batch_max_len": sb_tr_max,
        "statebench_val_batch_max_len": sb_va_max,
        "beta_diagnostic_val_short_haystack": bd,
    }


# ==============================================================================
# LAW 10: Identical Token-Stream (torch.equal) & Matched ~250k ± 5% Param Parity
# ==============================================================================
def check_law10_tokens_and_param_parity(
    models_sb: dict[str, nn.Module],
    models_bb: dict[str, nn.Module],
    gates: dict[str, Any],
    ds: dict[str, Any],
    train_smoke: dict[str, Any],
    dev: torch.device,
) -> dict[str, Any]:
    violations: list[str] = []
    pfx, chs, _ = collate_statebench_batch(ds["statebench"]["val"][:8], device=dev)
    bb_inp, _ = collate_babilong_batch(ds["babilong"]["val"][:16], device=dev)
    chs_flat = chs.reshape(chs.shape[0] * chs.shape[1], chs.shape[2])

    hook_report: dict[str, Any] = {}
    with torch.no_grad():
        for arm in ARMS_1_20_NEURAL:
            m_bb = models_bb[arm]
            m_sb = models_sb[arm]
            cap: list[torch.Tensor] = []
            h1 = m_bb.emb.register_forward_pre_hook(lambda _m, args: cap.append(args[0].detach().clone()))
            _ = m_bb.forward_babilong(bb_inp)
            h1.remove()
            ok_bb = len(cap) == 1 and torch.equal(cap[0], bb_inp)

            cap.clear()
            h2 = m_sb.emb.register_forward_pre_hook(lambda _m, args: cap.append(args[0].detach().clone()))
            _ = m_sb.forward_statebench(pfx, chs)
            h2.remove()
            ok_pfx = len(cap) >= 1 and torch.equal(cap[0], pfx)
            ok_chs = len(cap) >= 2 and torch.equal(cap[1], chs_flat)
            hook_report[arm] = {"bb_equal": ok_bb, "sb_prefix_equal": ok_pfx, "sb_choices_equal": ok_chs}
            if not (ok_bb and ok_pfx and ok_chs):
                violations.append(f"Law10 {arm} emb pre-hook mismatch: {hook_report[arm]}")

    band = tuple(int(x) for x in gates["param_band_non_emb"])
    min_ff = int(gates["min_d_ff"])
    min_kv = int(gates["min_d_ff_kv"])
    if band != (237500, 262500):
        violations.append(f"Law10: param_band_non_emb={band} != (237500, 262500)")

    parity: dict[str, Any] = {}
    for arm in ARMS_1_20_NEURAL:
        parity[arm] = {}
        for task_lbl, mod in (("statebench", models_sb[arm]), ("babilong", models_bb[arm])):
            try:
                bd = assert_model_parity(mod, f"{arm}/{task_lbl}", band, min_ff, min_kv)
            except AssertionError as exc:
                violations.append(f"Law10 {arm}/{task_lbl}: {exc}")
                bd = active_non_emb_params(mod)
            ind_total = sum(p.numel() for p in mod.parameters())
            ind_emb = sum(p.numel() for pn, p in mod.named_parameters() if pn == "emb.weight" or pn.endswith(".emb.weight"))
            ind_non_emb = ind_total - ind_emb
            pos_cnt = sum(
                p.numel()
                for mn, sub in mod.named_modules()
                if "pos" in mn.lower() and isinstance(sub, nn.Embedding)
                for p in sub.parameters()
            )
            if ind_emb != 131072 or not (237500 <= ind_non_emb <= 262500) or pos_cnt != 0:
                violations.append(f"Law10 {arm}/{task_lbl}: emb={ind_emb}, non_emb={ind_non_emb}, pos={pos_cnt}")
            sm_pc = train_smoke["results"][arm]["param_counts"][task_lbl]
            if int(sm_pc["emb"]) != ind_emb or int(sm_pc["non_emb"]) != ind_non_emb:
                violations.append(f"Law10 {arm}/{task_lbl} train_smoke mismatch: {sm_pc} vs {(ind_emb, ind_non_emb)}")
            parity[arm][task_lbl] = {"total": ind_total, "emb": ind_emb, "non_emb": ind_non_emb, "pos_emb": pos_cnt}

    for zarm in ARMS_1_20_ZERO:
        zpc = train_smoke["results"][zarm]["param_counts"]
        if zpc != {"statebench": {"emb": 0, "non_emb": 0, "total": 0}, "babilong": {"emb": 0, "non_emb": 0, "total": 0}}:
            violations.append(f"Law10 {zarm}: non-zero params {zpc}")

    return {"passed": len(violations) == 0, "violations": violations, "token_hooks": hook_report, "param_parity": parity}


# ==============================================================================
# LAW 11: Haystack-to-Query Causality & Label-Scramble Collapse Law
# ==============================================================================
def check_law11_causality_and_scramble(
    models_sb: dict[str, nn.Module],
    models_bb: dict[str, nn.Module],
    ds: dict[str, Any],
    train_smoke: dict[str, Any],
    eval_smoke: dict[str, Any],
    dev: torch.device,
) -> dict[str, Any]:
    violations: list[str] = []
    bb_inp, _ = collate_babilong_batch(ds["babilong"]["val"][:16], device=dev)
    pfx, chs, _ = collate_statebench_batch(ds["statebench"]["val"][:16], device=dev)
    bb_cut = bb_inp.shape[1] - BLOCK_SIZE
    pfx_cut = pfx.shape[1] - BLOCK_SIZE
    bb_mut = bb_inp.clone()
    bb_mut[:, bb_cut:] = torch.randint(4, 200, (bb_inp.shape[0], BLOCK_SIZE), device=dev)
    pfx_mut = pfx.clone()
    pfx_mut[:, pfx_cut:] = torch.randint(4, 200, (pfx.shape[0], BLOCK_SIZE), device=dev)
    chs_mut = chs.clone()
    chs_mut[:, :, -BLOCK_SIZE:] = torch.randint(4, 200, (chs.shape[0], chs.shape[1], BLOCK_SIZE), device=dev)

    fp_by_arm: dict[str, float] = {}
    with torch.no_grad():
        for arm in ARMS_1_20_NEURAL:
            m_bb = models_bb[arm]
            m_sb = models_sb[arm]
            s_bb1 = m_bb.encode_prefix(bb_inp[:, :bb_cut])
            s_bb2 = m_bb.encode_prefix(bb_mut[:, :bb_cut])
            s_sb1 = m_sb.encode_prefix(pfx[:, :pfx_cut])
            s_sb2 = m_sb.encode_prefix(pfx_mut[:, :pfx_cut])
            if arm == "CausalTF-RoPE-Fair":
                fp_bb = max(float((s_bb1["kv_caches"][i][0] - s_bb2["kv_caches"][i][0]).abs().max().item()) for i in range(4))
                fp_sb = max(float((s_sb1["kv_caches"][i][0] - s_sb2["kv_caches"][i][0]).abs().max().item()) for i in range(4))
                fp = max(fp_bb, fp_sb)
            elif arm == "GatedDeltaNet-Fair":
                fp_bb = max(float((s_bb1["states"][i] - s_bb2["states"][i]).abs().max().item()) for i in range(4))
                fp_sb = max(float((s_sb1["states"][i] - s_sb2["states"][i]).abs().max().item()) for i in range(4))
                fp = max(fp_bb, fp_sb)
            else:
                assert isinstance(m_bb, IMMCabinetAutogradExt) and isinstance(m_sb, IMMCabinetAutogradExt)
                r1 = m_bb._rollout(bb_inp, eager_reference=False, return_seq_logits=True)
                r2 = m_bb._rollout(bb_mut, eager_reference=False, return_seq_logits=True)
                fp_vh = float((r1[2]["seq_logits"][:, :-1] - r2[2]["seq_logits"][:, :-1]).abs().max().item())
                fp_bb = float((s_bb1["mu_slots"] - s_bb2["mu_slots"]).abs().max().item())
                s_p1 = m_sb.encode_prefix(pfx)
                _ = m_sb.score_choices(s_p1, chs_mut)
                s_p2 = m_sb.encode_prefix(pfx)
                fp_ch = float((s_p1["mu_slots"] - s_p2["mu_slots"]).abs().max().item())
                fp_sb = float((s_sb1["mu_slots"] - s_sb2["mu_slots"]).abs().max().item())
                fp = max(fp_bb, fp_sb, fp_vh, fp_ch)
            fp_by_arm[arm] = fp
            if fp != 0.0:
                violations.append(f"Law11 {arm}: future_peek_max={fp} != 0.0")

        # Live scramble collapse
        bz_sb = models_sb["IMM-BilinearZeroScaffold"]
        bz_bb = models_bb["IMM-BilinearZeroScaffold"]
        sb_t1 = ds["statebench"]["test_1x"]
        bb_t0 = ds["babilong"]["test"]["0k"]
        rng = np.random.default_rng(209 + 9999)
        sb_y_scram = rng.permutation(np.asarray([e.label for e in sb_t1], dtype=np.int64))
        bb_y_scram = rng.permutation(np.asarray([e.label for e in bb_t0], dtype=np.int64))

        sb_l1, sb_l2 = [], []
        for off in range(0, len(sb_t1), 64):
            p_b, c_b, _ = collate_statebench_batch(sb_t1[off : off + 64], device=dev)
            sb_l1.append(bz_sb.forward_statebench(p_b, c_b).cpu().numpy())
            sb_l2.append(bz_sb.forward_statebench(p_b, c_b).cpu().numpy())
        sb_lg1, sb_lg2 = np.concatenate(sb_l1, axis=0), np.concatenate(sb_l2, axis=0)

        bb_t0_inp, _ = collate_babilong_batch(bb_t0, device=dev)
        bb_lg1 = bz_bb.forward_babilong(bb_t0_inp).cpu().numpy()
        bb_lg2 = bz_bb.forward_babilong(bb_t0_inp).cpu().numpy()

    scram_gap = max(float(np.abs(sb_lg1 - sb_lg2).max()), float(np.abs(bb_lg1 - bb_lg2).max()))
    scram_acc_sb = float((sb_lg1.argmax(axis=-1) == sb_y_scram).mean())
    scram_acc_bb = float((bb_lg1.argmax(axis=-1) == bb_y_scram).mean())
    if scram_gap != 0.0 or abs(scram_acc_sb - 0.20) >= 0.08 or abs(scram_acc_bb - 1.0 / 6.0) >= 0.08:
        violations.append(f"Law11 live scramble fail: gap={scram_gap}, sb={scram_acc_sb:.4f}, bb={scram_acc_bb:.4f}")

    if float(train_smoke["audits"]["future_peek_max"]) != 0.0 or float(eval_smoke["audits"]["future_peek_max"]) != 0.0:
        violations.append("Law11 smoke future_peek_max != 0.0")
    if float(train_smoke["audits"]["y_test_scramble_gap"]) != 0.0 or float(eval_smoke["audits"]["y_test_scramble"]["y_test_scramble_gap"]) != 0.0:
        violations.append("Law11 smoke y_test_scramble_gap != 0.0")

    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "live_future_peek_by_arm": fp_by_arm,
        "live_scramble": {"gap": scram_gap, "acc_sb": scram_acc_sb, "acc_bb": scram_acc_bb},
        "eval_smoke_y_test_scramble": eval_smoke["audits"]["y_test_scramble"],
    }


# ==============================================================================
# LAW 12: Baseline SHA-256 Purity & Scoped Honesty Law
# ==============================================================================
def check_law12_baseline_sha256_and_honesty(
    gates: dict[str, Any],
    bench_5070: dict[str, Any],
    bench_3060: dict[str, Any],
    train_smoke: dict[str, Any],
    eval_smoke: dict[str, Any],
    ds: dict[str, Any],
) -> dict[str, Any]:
    violations: list[str] = []

    # 12a. Baseline SHA-256 manifest (148/148 files)
    manifest = json.loads(BASELINE_MANIFEST_PATH.read_text(encoding="utf-8"))
    entries = manifest.get("files", [])
    checked = 0
    for entry in entries:
        p = Path(entry["path"])
        checked += 1
        if not p.exists() or p.stat().st_size != int(entry["bytes"]) or _sha256_file(p) != str(entry["sha256"]):
            violations.append(f"Law12 baseline SHA-256/byte mismatch: {p}")
    if checked != 148 or len(entries) != 148:
        violations.append(f"Law12 expected 148 baseline files, got checked={checked}, manifest={len(entries)}")

    # 12b. Non-empty numeric gates.json + public_beat_claim == False + is_general_model == False + finiteness
    if not gates:
        violations.append("Law12: gates.json empty")
    if gates.get("public_beat_claim") is not False or gates.get("is_general_model") is not False:
        violations.append(f"Law12 gates flags: public_beat_claim={gates.get('public_beat_claim')}, is_general_model={gates.get('is_general_model')}")
    for tag, doc in (
        ("gates", gates),
        ("bench_5070", bench_5070),
        ("bench_3060", bench_3060),
        ("train_smoke", train_smoke),
        ("eval_smoke", eval_smoke),
    ):
        _check_all_finite(doc, tag, violations)
        if tag != "gates":
            if doc.get("public_beat_claim") is not False or doc.get("is_general_model") is not False:
                violations.append(f"Law12 {tag} flags invalid")

    # 12c. AST-verify ddof=1 & allow_nan=False in pool_jobs.py + _REPEAT_IGNORE_KEYS coverage
    pool_tree = ast.parse((PKG_DIR / "pool_jobs.py").read_text(encoding="utf-8"), filename="pool_jobs.py")
    std_calls, dumps_calls = 0, 0
    for node in ast.walk(pool_tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "std":
            std_calls += 1
            kw = {k.arg: ast.unparse(k.value) for k in node.keywords if k.arg}
            if kw.get("ddof") != "1":
                violations.append(f"Law12 AST pool_jobs.py:{node.lineno}: `.std()` without ddof=1")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "dumps":
            dumps_calls += 1
            kw = {k.arg: ast.unparse(k.value) for k in node.keywords if k.arg}
            if kw.get("allow_nan") != "False":
                violations.append(f"Law12 AST pool_jobs.py:{node.lineno}: `dumps()` without allow_nan=False")
    if std_calls == 0 or dumps_calls == 0:
        violations.append(f"Law12 AST pool_jobs.py: std={std_calls}, dumps={dumps_calls}")

    tr_p = copy.deepcopy(train_smoke)
    tr_p["wall_clock_s"] = 9999.0
    tr_p["peak_vram_mib"] = 4321.0
    tr_p["ckpt_path"] = "/perturbed/ckpt.pt"
    tr_p["ckpt_sha256"] = "0" * 64
    tr_p["tokenizer_path"] = "/perturbed/tok.json"
    tr_p["repeat"] = True
    tr_p["smoke"] = False
    tr_p["device"]["gpu_name"] = "Perturbed"
    for arm in tr_p["results"]:
        if "train_wall_s" in tr_p["results"][arm]:
            tr_p["results"][arm]["train_wall_s"] = 123.4

    ev_p = copy.deepcopy(eval_smoke)
    ev_p["wall_clock_s"] = 8888.0
    ev_p["peak_vram_mib"] = 5432.0
    ev_p["ckpt_path"] = "/perturbed/ckpt.pt"
    ev_p["ckpt_sha256"] = "0" * 64
    ev_p["repeat"] = True
    ev_p["smoke"] = False
    ev_p["device"]["gpu_name"] = "Perturbed"
    for arm_d in ev_p["results"].values():
        for sp_d in arm_d["statebench"].values():
            if "ms_per_query" in sp_d:
                sp_d["ms_per_query"] = 99.9
            if "peak_vram_mib" in sp_d:
                sp_d["peak_vram_mib"] = 777.7
        for lt_d in arm_d["babilong"].values():
            if "ms_per_query" in lt_d:
                lt_d["ms_per_query"] = 88.8
            if "peak_vram_mib" in lt_d:
                lt_d["peak_vram_mib"] = 666.6

    tr_diff, tr_path = _max_json_diff(train_smoke, tr_p)
    ev_diff, ev_path = _max_json_diff(eval_smoke, ev_p)
    if tr_diff != 0.0:
        violations.append(f"Law12 _max_json_diff train_smoke perturbed={tr_diff} at {tr_path}")
    if ev_diff != 0.0:
        violations.append(f"Law12 _max_json_diff eval_smoke perturbed={ev_diff} at {ev_path}")

    # 12d. Live negative-logit BayesCal-Dir monotonicity probe & 0p-Majority floor consistency
    bayes_probe = verify_bayescal_dir_monotonicity()
    if bayes_probe.get("monotonic") is not True:
        violations.append(f"Law12 BayesCal-Dir probe failed: {bayes_probe}")

    maj = ZeroParamMajority().fit(
        [e.label for e in ds["babilong"]["train"]],
        [e.label for e in ds["statebench"]["train"]],
    )
    sb_y = np.asarray([e.label for e in ds["statebench"]["test_1x"]], dtype=np.int64)
    maj_acc = float((maj.predict_statebench(len(sb_y)).argmax(axis=-1) == sb_y).mean())
    sm_maj_acc = float(train_smoke["results"]["0p-Majority"]["test"]["statebench_1x"]["acc"])
    if abs(maj_acc - sm_maj_acc) > 1e-12:
        violations.append(f"Law12 0p-Majority live vs train_smoke diff: {maj_acc} vs {sm_maj_acc}")

    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "baseline_files_verified": checked,
        "pool_jobs_std_ddof1_calls": std_calls,
        "pool_jobs_dumps_allow_nan_false_calls": dumps_calls,
        "repeat_ignore_keys_count": len(_REPEAT_IGNORE_KEYS),
        "perturbed_train_smoke_diff": float(tr_diff),
        "perturbed_eval_smoke_diff": float(ev_diff),
        "bayescal_dir_monotonicity_probe": bayes_probe,
    }


def main() -> None:
    enforce_strict_fp32()
    configure_determinism(209)
    enforce_strict_fp32()
    dev = set_device("cuda:0")

    gates = json.loads((PKG_DIR / "gates.json").read_text(encoding="utf-8"))
    bench_5070 = json.loads(BENCH_5070_PATH.read_text(encoding="utf-8"))
    bench_3060 = json.loads(BENCH_3060_PATH.read_text(encoding="utf-8"))
    train_smoke = json.loads(TRAIN_SMOKE_PATH.read_text(encoding="utf-8"))
    eval_smoke = json.loads(EVAL_SMOKE_PATH.read_text(encoding="utf-8"))

    ds = load_v1_20_datasets(gates)
    models_sb, models_bb, ckpt = _load_smoke_models(gates, dev)

    checks = [
        ("law1_forward_parity", lambda: check_law1_forward_parity(gates, ds, models_sb, models_bb, eval_smoke, dev)),
        ("law2_ieee_fp32_backward_gradient_parity", lambda: check_law2_backward_grad_parity(gates, dev)),
        ("law3_deterministic_backward_repeatability", lambda: check_law3_repeat_backward(gates, dev)),
        ("law4_checkpoint_stride_invariance", lambda: check_law4_stride_invariance(gates, bench_5070, bench_3060, dev)),
        ("law5_end_to_end_training_speedup", lambda: check_law5_speedup_and_s1_s4(gates, bench_5070, bench_3060, dev)),
        ("law6_zero_scaffold_ast", lambda: check_law6_zero_scaffold_ast()),
        ("law7_congruent_spd_and_o1_bytes", lambda: check_law7_spd_and_o1_bytes(models_sb, models_bb, ds, train_smoke, eval_smoke, dev)),
        ("law8_upstream_split_and_distractor_firewall", lambda: check_law8_splits_and_distractor_firewall(gates, ds, train_smoke, eval_smoke, ckpt)),
        ("law9_max_train_seq_len_512_extrapolation", lambda: check_law9_max_train_seq_len(gates, ds, eval_smoke)),
        ("law10_identical_token_stream_and_param_parity", lambda: check_law10_tokens_and_param_parity(models_sb, models_bb, gates, ds, train_smoke, dev)),
        ("law11_causality_and_label_scramble", lambda: check_law11_causality_and_scramble(models_sb, models_bb, ds, train_smoke, eval_smoke, dev)),
        ("law12_baseline_sha256_and_scoped_honesty", lambda: check_law12_baseline_sha256_and_honesty(gates, bench_5070, bench_3060, train_smoke, eval_smoke, ds)),
    ]

    results: dict[str, Any] = {}
    for name, fn in checks:
        print(f"[Pre-Pool 1.20.1] Running {name}...", flush=True)
        res_i = fn()
        results[name] = res_i
        print(f"[Pre-Pool 1.20.1] {name} -> {'PASS' if res_i['passed'] else 'FAIL'} (violations={len(res_i['violations'])})", flush=True)

    all_violations: list[str] = []
    for k, v in results.items():
        all_violations.extend(f"[{k}] {err}" for err in v["violations"])

    status = "PASS" if len(all_violations) == 0 else "FAIL"
    report = {
        "stage": "v1_20_bwd_prepool_gatekeeper",
        "device_main": str(dev),
        "gpu_name_main": torch.cuda.get_device_name(dev),
        "overall_status": status,
        "verdict": status,
        "laws_passed": sum(1 for v in results.values() if v["passed"]),
        "laws_total": len(results),
        "violations_count": len(all_violations),
        "all_violations": all_violations,
        "laws": results,
    }
    OUT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON_PATH.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    print(f"[Worker V Pre-Pool 1.20.1] overall_status={status} laws={report['laws_passed']}/{report['laws_total']} violations_count={report['violations_count']}")
    if all_violations:
        for err in all_violations:
            print("  VIOLATION:", err)
        sys.exit(1)
    sys.exit(0)


if __name__ == "__main__":
    main()
