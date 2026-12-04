"""Deterministic seeding, parameter auditing, ECE, Wilcoxon, and centered BayesCal-Dir for 1.11:1."""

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
    """Exclude ONLY emb.weight and unused-at-eval train_entity_bank.weight."""
    total, emb, entity_bank = 0, 0, 0
    for name, p in model.named_parameters():
        n = int(p.numel())
        total += n
        if name == "emb.weight" or name.endswith(".emb.weight"):
            emb += n
        elif name == "train_entity_bank.weight" or name.endswith(".train_entity_bank.weight"):
            entity_bank += n
    return {
        "total": total,
        "emb": emb,
        "train_entity_bank": entity_bank,
        "non_emb": total - emb - entity_bank,
    }


def assert_model_parity(
    model: nn.Module,
    label: str,
    param_band: tuple[int, int] = (83600, 92400),
    min_d_ff: int = 64,
    min_d_ff_kv: int = 32,
) -> dict[str, int]:
    for name, mod in model.named_modules():
        if "pos" in name and isinstance(mod, nn.Embedding):
            raise AssertionError(f"{label}: pos_emb forbidden ({name})")
        if hasattr(mod, "ff1") and hasattr(mod, "ff2"):
            ff1 = getattr(mod, "ff1")
            if isinstance(ff1, nn.Linear):
                req = int(min_d_ff_kv) if "kv" in name.lower() else int(min_d_ff)
                if int(ff1.out_features) < req or int(ff1.out_features) < int(ff1.in_features):
                    raise AssertionError(
                        f"{label}: {name}.ff1 out={ff1.out_features} < max({req}, in={ff1.in_features})"
                    )
    bd = active_non_emb_params(model)
    lo, hi = int(param_band[0]), int(param_band[1])
    if not (lo <= bd["non_emb"] <= hi):
        raise AssertionError(f"{label}: non_emb={bd['non_emb']} outside [{lo}, {hi}]")
    return bd


def exact_wilcoxon_two_sided(diffs: Sequence[float] | np.ndarray) -> float:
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


def nll_acc_from_logits(logits: np.ndarray, targets: np.ndarray, mask: np.ndarray | None = None) -> dict[str, float]:
    c = logits.shape[-1]
    flat_l = np.asarray(logits, dtype=np.float64).reshape(-1, c)
    flat_t = np.asarray(targets, dtype=np.int64).reshape(-1)
    if mask is not None:
        m = np.asarray(mask, dtype=bool).reshape(-1)
        flat_l = flat_l[m]
        flat_t = flat_t[m]
    if flat_t.size == 0:
        return {"acc": 0.0, "nll": 0.0, "n": 0}
    preds = flat_l.argmax(axis=-1)
    acc = float((preds == flat_t).mean())
    mx = flat_l.max(axis=-1, keepdims=True)
    log_z = mx[:, 0] + np.log(np.exp(flat_l - mx).sum(axis=-1))
    tgt_l = flat_l[np.arange(flat_t.shape[0]), flat_t]
    nll = float((log_z - tgt_l).mean())
    return {"acc": acc, "nll": nll, "n": int(flat_t.shape[0])}


def compute_ece_15(logits: np.ndarray, targets: np.ndarray, mask: np.ndarray | None = None, n_bins: int = 15) -> float:
    """15-bin Expected Calibration Error."""
    c = logits.shape[-1]
    flat_l = np.asarray(logits, dtype=np.float64).reshape(-1, c)
    flat_t = np.asarray(targets, dtype=np.int64).reshape(-1)
    if mask is not None:
        m = np.asarray(mask, dtype=bool).reshape(-1)
        flat_l = flat_l[m]
        flat_t = flat_t[m]
    if flat_t.size == 0:
        return 0.0
    mx = flat_l.max(axis=-1, keepdims=True)
    ex = np.exp(flat_l - mx)
    probs = ex / ex.sum(axis=-1, keepdims=True)
    confs = probs.max(axis=-1)
    accs = (probs.argmax(axis=-1) == flat_t).astype(np.float64)
    edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    ece = 0.0
    n = float(flat_t.size)
    for bi in range(int(n_bins)):
        lo, hi = edges[bi], edges[bi + 1]
        in_bin = (confs >= lo) & (confs <= hi) if bi == int(n_bins) - 1 else (confs >= lo) & (confs < hi)
        cnt = int(in_bin.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(accs[in_bin].mean()) - float(confs[in_bin].mean()))
    return float(ece)


def fit_temperature_on_val(
    logits: np.ndarray,
    targets: np.ndarray,
    t_grid: Sequence[float] = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0),
    mask: np.ndarray | None = None,
) -> tuple[float, float]:
    logits_c = logits - logits.mean(axis=-1, keepdims=True)
    best_t, best_nll = 1.0, float("inf")
    for t in t_grid:
        tf = float(t)
        nll = nll_acc_from_logits(logits_c / tf, targets, mask=mask)["nll"]
        if nll < best_nll - 1e-12 or (abs(nll - best_nll) <= 1e-12 and abs(tf - 1.0) < abs(best_t - 1.0)):
            best_nll, best_t = nll, tf
    return float(best_t), float(best_nll)


def bayescal_dir_logits(
    logits: np.ndarray | torch.Tensor,
    t_val: float,
    kappa: float,
    dir_var: np.ndarray | torch.Tensor,
) -> np.ndarray | torch.Tensor:
    """Centered BayesCal-Dir: m_bar + (z - m_bar) -> zero-mean centered / (T_val * sqrt(1 + kappa * dv))."""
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
    raw = np.array([-5.0, -3.0, -8.0], dtype=np.float64)
    dvs = np.array([0.0, 0.5, 2.0, 8.0], dtype=np.float64)
    ents, max_probs = [], []
    for dv in dvs:
        sc = bayescal_dir_logits(raw, t_val=1.0, kappa=1.0, dir_var=np.array(dv))
        e = np.exp(sc - sc.max())
        p = e / e.sum()
        ents.append(float(-np.sum(p * np.log(np.clip(p, 1e-15, 1.0)))))
        max_probs.append(float(p.max()))
    assert all(ents[i] < ents[i + 1] for i in range(len(ents) - 1))
    assert all(max_probs[i] > max_probs[i + 1] for i in range(len(max_probs) - 1))
    return {"monotonic": True, "entropies": ents, "max_probs": max_probs}
