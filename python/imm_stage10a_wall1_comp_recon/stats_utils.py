"""Deterministic seeding, parameter auditing, statistical tests, and centered BayesCal-Dir."""

from __future__ import annotations

import math
import os
import random
from itertools import product
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn

for _env_k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_k, "1")
os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
torch.set_num_threads(1)

_DEVICE = torch.device("cpu")
_DEVICE_NAME = "cpu"


def configure_determinism(seed: int | None = None) -> None:
    """Enforce deterministic single-thread CPU/CUDA execution."""
    os.environ["PYTHONHASHSEED"] = "0"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = "1"
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    if seed is not None:
        seed_all(seed)


def seed_all(seed: int) -> None:
    """Deterministically seed Python, NumPy, and PyTorch (CPU & CUDA)."""
    s = int(seed)
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def set_device(device: str | torch.device = "cuda:0") -> torch.device:
    global _DEVICE, _DEVICE_NAME
    dev = torch.device(str(device))
    if dev.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(f"CUDA unavailable for {dev}")
        configure_determinism()
        torch.cuda.set_device(dev)
        _DEVICE_NAME = str(torch.cuda.get_device_name(dev))
    else:
        configure_determinism()
        _DEVICE_NAME = "cpu"
    _DEVICE = dev
    return _DEVICE


def get_device() -> torch.device:
    return _DEVICE


def device_report() -> dict[str, Any]:
    rep: dict[str, Any] = {
        "device": str(_DEVICE),
        "gpu_name": str(_DEVICE_NAME),
        "torch": torch.__version__,
        "cuda_version": str(torch.version.cuda) if torch.version.cuda else None,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
        "threads": int(torch.get_num_threads()),
    }
    if _DEVICE.type == "cuda" and torch.cuda.is_available():
        rep["cuda_device_index"] = int(_DEVICE.index or 0)
        rep["gpu_name"] = str(torch.cuda.get_device_name(_DEVICE))
    return rep


def active_non_emb_params(model: nn.Module) -> dict[str, int]:
    """Count active non-embedding parameters (excluding ONLY emb.weight and unused-at-eval train_entity_bank.weight)."""
    total = 0
    emb = 0
    entity_bank = 0
    for name, p in model.named_parameters():
        n = int(p.numel())
        total += n
        if name == "emb.weight" or name.endswith(".emb.weight"):
            emb += n
        elif name == "train_entity_bank.weight" or name.endswith(".train_entity_bank.weight"):
            entity_bank += n
    active_non_emb = total - emb - entity_bank
    return {
        "total": total,
        "emb": emb,
        "train_entity_bank": entity_bank,
        "non_emb": active_non_emb,
    }


def assert_model_parity(
    model: nn.Module,
    label: str,
    param_band: tuple[int, int] = (81700, 90300),
    min_d_ff: int = 64,
) -> dict[str, int]:
    """Assert active non-emb params inside [lo, hi], pos_emb==0, and every block FFN d_ff >= min_d_ff."""
    for name, mod in model.named_modules():
        if "pos" in name and isinstance(mod, nn.Embedding):
            raise AssertionError(f"{label}: positional embedding forbidden ({name})")
        if hasattr(mod, "ff1") and hasattr(mod, "ff2"):
            ff1 = getattr(mod, "ff1")
            if isinstance(ff1, nn.Linear) and int(ff1.out_features) < int(min_d_ff):
                raise AssertionError(
                    f"{label}: FFN {name}.ff1 out_features={ff1.out_features} < min_d_ff={min_d_ff}"
                )
    bd = active_non_emb_params(model)
    lo, hi = int(param_band[0]), int(param_band[1])
    if not (lo <= bd["non_emb"] <= hi):
        raise AssertionError(f"{label}: active non_emb={bd['non_emb']} outside [{lo}, {hi}]")
    return bd


def exact_wilcoxon_two_sided(diffs: Sequence[float] | np.ndarray) -> float:
    """Exact two-sided Wilcoxon signed-rank p-value (exact enumeration for m <= 20)."""
    arr = np.asarray(diffs, dtype=np.float64)
    nz = arr[np.abs(arr) > 1e-12]
    m = len(nz)
    if m == 0:
        return 1.0
    order = np.argsort(np.abs(nz), kind="mergesort")
    ranks = np.empty(m, dtype=np.float64)
    abs_sorted = np.abs(nz[order])
    i = 0
    while i < m:
        j = i + 1
        while j < m and abs_sorted[j] == abs_sorted[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * ((i + 1) + j)
        i = j
    w_obs = float(ranks[nz > 0].sum())
    total_r = float(ranks.sum())
    w_stat = min(w_obs, total_r - w_obs)
    if m <= 20:
        extreme = 0
        for signs in product((0, 1), repeat=m):
            w_pos = sum(r for r, s in zip(ranks, signs) if s)
            if min(w_pos, total_r - w_pos) <= w_stat + 1e-12:
                extreme += 1
        return float(extreme / (2 ** m))
    mean_w = 0.25 * m * (m + 1)
    sd_w = math.sqrt(m * (m + 1) * (2 * m + 1) / 24.0)
    z = abs(w_obs - mean_w) / max(sd_w, 1e-12)
    return float(math.erfc(z / math.sqrt(2.0)))


def auroc_score(scores: np.ndarray, labels: np.ndarray) -> float:
    """Exact pairwise AUROC for binary labels in {0, 1}."""
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    return float(((diff > 0).mean() + 0.5 * (diff == 0).mean()))


def nll_acc_from_logits(logits: np.ndarray, targets: np.ndarray) -> dict[str, float]:
    """Compute exact categorical accuracy and NLL from logits [..., C] and integer targets [...]."""
    c = logits.shape[-1]
    flat_l = np.asarray(logits, dtype=np.float64).reshape(-1, c)
    flat_t = np.asarray(targets, dtype=np.int64).reshape(-1)
    if flat_t.size == 0:
        return {"acc": 0.0, "nll": 0.0, "n": 0}
    preds = flat_l.argmax(axis=-1)
    acc = float((preds == flat_t).mean())
    mx = flat_l.max(axis=-1, keepdims=True)
    log_z = mx[:, 0] + np.log(np.exp(flat_l - mx).sum(axis=-1))
    tgt_l = flat_l[np.arange(flat_t.shape[0]), flat_t]
    nll = float((log_z - tgt_l).mean())
    return {"acc": acc, "nll": nll, "n": int(flat_t.shape[0])}


def fit_temperature_on_val(
    logits: np.ndarray,
    targets: np.ndarray,
    t_grid: Sequence[float] = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 5.0),
) -> tuple[float, float]:
    """Symmetric validation-only scalar temperature T* minimizing centered NLL."""
    logits_c = logits - logits.mean(axis=-1, keepdims=True)
    best_t = 1.0
    best_nll = float("inf")
    for t in t_grid:
        tf = float(t)
        nll = nll_acc_from_logits(logits_c / tf, targets)["nll"]
        if nll < best_nll - 1e-12 or (abs(nll - best_nll) <= 1e-12 and abs(tf - 1.0) < abs(best_t - 1.0)):
            best_nll = nll
            best_t = tf
    # Fine 1D refinement around best_t
    lo = max(0.05, best_t * 0.6)
    hi = best_t * 1.6
    for tf in np.linspace(lo, hi, 41):
        nll = nll_acc_from_logits(logits_c / float(tf), targets)["nll"]
        if nll < best_nll - 1e-12:
            best_nll = nll
            best_t = float(tf)
    return float(best_t), float(best_nll)


def bayescal_dir_logits(
    logits: np.ndarray | torch.Tensor,
    t_val: float,
    kappa: float,
    dir_var: np.ndarray | torch.Tensor,
) -> np.ndarray | torch.Tensor:
    """Centered BayesCal-Dir: logits_c / (T_val * sqrt(1 + kappa * dir_var))."""
    if isinstance(logits, torch.Tensor):
        dv = dir_var if isinstance(dir_var, torch.Tensor) else torch.as_tensor(dir_var, device=logits.device, dtype=logits.dtype)
        logits_c = logits - logits.mean(dim=-1, keepdim=True)
        scale = float(t_val) * torch.sqrt(1.0 + float(kappa) * dv.clamp_min(0.0)).unsqueeze(-1)
        return logits_c / scale
    arr = np.asarray(logits, dtype=np.float64)
    dv = np.maximum(np.asarray(dir_var, dtype=np.float64), 0.0)
    logits_c = arr - arr.mean(axis=-1, keepdims=True)
    scale = float(t_val) * np.sqrt(1.0 + float(kappa) * dv)[..., None]
    return logits_c / scale


def verify_bayescal_dir_monotonicity() -> dict[str, Any]:
    """Self-check centered BayesCal-Dir monotonicity even on negative logits like [-5, -3, -8]."""
    raw = np.array([-5.0, -3.0, -8.0], dtype=np.float64)
    dvs = np.array([0.0, 0.5, 2.0, 8.0], dtype=np.float64)
    ents = []
    max_probs = []
    for dv in dvs:
        scaled = bayescal_dir_logits(raw, t_val=1.0, kappa=1.0, dir_var=np.array(dv))
        e = np.exp(scaled - scaled.max())
        p = e / e.sum()
        ents.append(float(-np.sum(p * np.log(np.clip(p, 1e-15, 1.0)))))
        max_probs.append(float(p.max()))
    strict_ent = all(ents[i] < ents[i + 1] for i in range(len(ents) - 1))
    strict_maxp = all(max_probs[i] > max_probs[i + 1] for i in range(len(max_probs) - 1))
    assert strict_ent and strict_maxp, f"BayesCal-Dir monotonicity failed: ents={ents}, maxp={max_probs}"
    return {"monotonic": True, "entropies": ents, "max_probs": max_probs}
