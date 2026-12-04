"""Deterministic runtime, statistical helpers, MacKay pi/8 calibration, and zero-oracle AST audit."""

from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import random
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from torch import nn

PACKAGE_DIR = Path(__file__).resolve().parent
WORKTREE_ROOT = PACKAGE_DIR.parents[1]
GATES_PATH = PACKAGE_DIR / "gates.json"
PUBLIC_DATA_DIR = WORKTREE_ROOT / "public" / "data"
SEED_DIR = PUBLIC_DATA_DIR / "v1_13_wu_sidecar"
DOCS_DIR = WORKTREE_ROOT / "docs"
HFINAL_CACHE_DIR = Path(
    "/home/mrpoink/.gemini/antigravity/brain/4dfdd19d-fbe5-4503-9000-7d47ba03e10d/scratch/qwen3_v1_13_cache"
)
PROPARA_RAW_DIR = Path("/home/mrpoink/Projects/CPA/python/imm_stage3a_realworld/data/raw")

FORBIDDEN_ORACLE_NAMES: tuple[str, ...] = (
    "is_seen",
    "has_answer",
    "answer_session_ids",
    "stale_turn_texts",
    "slot_gt",
    "seg_starts",
    "oracle",
    "true_rule",
    "gt_state",
)

TIMING_META_IGNORE_KEYS: set[str] = {
    "wall_clock_s",
    "train_wall_clock_s",
    "query_latency_ms",
    "peak_vram_bytes",
    "peak_vram_mib",
    "repeat",
    "compute",
    "elapsed_s",
    "ms",
}

_ACTIVE_DEVICE = torch.device("cpu")


def load_gates() -> dict[str, Any]:
    return json.loads(GATES_PATH.read_text())


def gate_sha256() -> str:
    return hashlib.sha256(GATES_PATH.read_bytes()).hexdigest()


def configure_determinism(device_str: str = "cuda:0") -> torch.device:
    global _ACTIVE_DEVICE
    os.environ["PYTHONHASHSEED"] = "0"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = "1"
    torch.set_num_threads(1)

    dev = torch.device(device_str)
    if dev.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(f"CUDA unavailable for {device_str}")
        torch.cuda.set_device(dev)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    _ACTIVE_DEVICE = dev
    return dev


def seed_everything(seed: int) -> None:
    s = int(seed)
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(s)
        torch.cuda.manual_seed_all(s)


def device_report(dev: torch.device | None = None) -> dict[str, Any]:
    d = dev if dev is not None else _ACTIVE_DEVICE
    rep: dict[str, Any] = {
        "device": str(d),
        "torch": torch.__version__,
        "cuda_version": str(torch.version.cuda) if torch.version.cuda else None,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    }
    if d.type == "cuda" and torch.cuda.is_available():
        idx = int(d.index or 0)
        rep["cuda_device_index"] = idx
        rep["gpu_name"] = str(torch.cuda.get_device_name(idx))
    else:
        rep["gpu_name"] = "cpu"
    return rep


def count_trainable_params(module: nn.Module) -> dict[str, int]:
    total = sum(int(p.numel()) for p in module.parameters())
    trainable = sum(int(p.numel()) for p in module.parameters() if p.requires_grad)
    return {"total": int(total), "trainable": int(trainable)}


def assert_ff_ge_model(module: nn.Module, label: str) -> None:
    for name, mod in module.named_modules():
        if hasattr(mod, "ff1") and hasattr(mod, "ff2"):
            ff1 = getattr(mod, "ff1")
            if isinstance(ff1, nn.Linear) and int(ff1.out_features) < int(ff1.in_features):
                raise AssertionError(f"{label}: {name}.ff1 out={ff1.out_features} < in={ff1.in_features}")


def mackay_pi8_logits(
    logits: np.ndarray | torch.Tensor,
    sigma_z2: np.ndarray | torch.Tensor,
) -> np.ndarray | torch.Tensor:
    """Parameter-free centered MacKay pi/8 calibration: z_bar + (z - z_bar) / sqrt(1 + (pi/8) * sigma_z^2)."""
    coeff = math.pi / 8.0
    if isinstance(logits, torch.Tensor):
        sz2 = sigma_z2 if isinstance(sigma_z2, torch.Tensor) else torch.as_tensor(sigma_z2, device=logits.device, dtype=logits.dtype)
        z_bar = logits.mean(dim=-1, keepdim=True)
        scale = torch.sqrt(1.0 + coeff * sz2.clamp_min(0.0))
        if scale.dim() < logits.dim():
            scale = scale.unsqueeze(-1)
        return z_bar + (logits - z_bar) / scale
    arr = np.asarray(logits, dtype=np.float64)
    sz2 = np.maximum(np.asarray(sigma_z2, dtype=np.float64), 0.0)
    z_bar = arr.mean(axis=-1, keepdims=True)
    scale = np.sqrt(1.0 + coeff * sz2)
    if scale.ndim < arr.ndim:
        scale = scale[..., None]
    return z_bar + (arr - z_bar) / scale


def normalized_entropy_np(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    m = np.max(x, axis=-1, keepdims=True)
    e = np.exp(x - m)
    p = e / np.sum(e, axis=-1, keepdims=True)
    ent = -np.sum(p * np.log(np.clip(p, 1e-12, 1.0)), axis=-1)
    return ent / max(math.log(float(x.shape[-1])), 1e-8)


def nll_acc_from_logits(logits: np.ndarray, targets: np.ndarray) -> tuple[float, float]:
    x = np.asarray(logits, dtype=np.float64)
    y = np.asarray(targets, dtype=np.int64)
    if x.shape[0] == 0:
        return 0.0, 0.0
    m = np.max(x, axis=-1, keepdims=True)
    logsum = m[..., 0] + np.log(np.sum(np.exp(x - m), axis=-1))
    nll = float(np.mean(logsum - x[np.arange(y.shape[0]), y]))
    acc = float(np.mean(np.argmax(x, axis=-1) == y))
    return nll, acc


def macro_f1(pred: np.ndarray, labels: np.ndarray, n_class: int) -> float:
    p = np.asarray(pred, dtype=np.int64)
    y = np.asarray(labels, dtype=np.int64)
    f1s = []
    for c in range(int(n_class)):
        tp = int(np.sum((p == c) & (y == c)))
        fp = int(np.sum((p == c) & (y != c)))
        fn = int(np.sum((p != c) & (y == c)))
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1s.append(0.0 if (prec + rec) == 0.0 else 2.0 * prec * rec / (prec + rec))
    return float(np.mean(f1s))


def fit_temperature_on_val(val_logits: np.ndarray, val_targets: np.ndarray) -> float:
    best_t, best_nll = 1.0, float("inf")
    for t in np.geomspace(0.25, 8.0, 61):
        nll, _ = nll_acc_from_logits(np.asarray(val_logits, dtype=np.float64) / float(t), val_targets)
        if nll < best_nll:
            best_nll, best_t = nll, float(t)
    return best_t


def auroc_score(scores: np.ndarray, labels: np.ndarray) -> float:
    s = np.asarray(scores, dtype=np.float64).ravel()
    y = np.asarray(labels, dtype=np.int64).ravel()
    pos, neg = int(np.sum(y == 1)), int(np.sum(y == 0))
    if pos == 0 or neg == 0:
        return 0.5
    order = np.argsort(s, kind="mergesort")
    sorted_s = s[order]
    ranks = np.empty_like(sorted_s)
    i, n = 0, len(sorted_s)
    while i < n:
        j = i
        while j + 1 < n and abs(sorted_s[j + 1] - sorted_s[i]) <= 1e-12:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * ((i + 1) + (j + 1))
        i = j + 1
    return float((float(np.sum(ranks[y == 1])) - 0.5 * pos * (pos + 1)) / float(pos * neg))


def effective_rank(x: torch.Tensor | np.ndarray) -> float:
    arr = x.detach().float().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2:
        return 1.0
    arr = arr - arr.mean(axis=0, keepdims=True)
    cov = (arr.T @ arr) / max(float(arr.shape[0] - 1), 1.0)
    eig = np.maximum(np.linalg.eigvalsh(cov), 0.0)
    tot = float(np.sum(eig))
    if tot <= 1e-12:
        return 1.0
    p = eig / tot
    p = p[p > 1e-12]
    return float(math.exp(-float(np.sum(p * np.log(p)))))


def snr_state_over_phrasing(feats: torch.Tensor | np.ndarray, labels: torch.Tensor | np.ndarray) -> float:
    x = feats.detach().float().cpu().numpy() if isinstance(feats, torch.Tensor) else np.asarray(feats, dtype=np.float64)
    y = labels.detach().cpu().numpy() if isinstance(labels, torch.Tensor) else np.asarray(labels, dtype=np.int64)
    mu_all = x.mean(axis=0)
    ss_between, ss_within = 0.0, 0.0
    for c in np.unique(y):
        xc = x[y == c]
        if xc.shape[0] < 2:
            continue
        mu_c = xc.mean(axis=0)
        ss_between += float(xc.shape[0]) * float(np.sum((mu_c - mu_all) ** 2))
        ss_within += float(np.sum((xc - mu_c) ** 2))
    return float(ss_between / max(ss_within, 1e-8))


def exact_wilcoxon_two_sided(x: Iterable[float], y: Iterable[float]) -> float:
    xa, ya = [float(v) for v in x], [float(v) for v in y]
    diffs = [a - b for a, b in zip(xa, ya) if abs(a - b) > 1e-12]
    m = len(diffs)
    if m == 0:
        return 1.0
    abs_vals = sorted((abs(d), idx) for idx, d in enumerate(diffs))
    ranks = [0.0] * m
    i = 0
    while i < m:
        j = i
        while j + 1 < m and abs(abs_vals[j + 1][0] - abs_vals[i][0]) <= 1e-12:
            j += 1
        avg_rank = 0.5 * ((i + 1) + (j + 1))
        for k in range(i, j + 1):
            ranks[abs_vals[k][1]] = avg_rank
        i = j + 1
    obs_w_plus = sum(ranks[idx] for idx, d in enumerate(diffs) if d > 0.0)
    total_rank = sum(ranks)
    obs_stat = min(obs_w_plus, total_rank - obs_w_plus)
    extreme = 0
    for mask in range(1 << m):
        w_p = sum(ranks[idx] for idx in range(m) if (mask >> idx) & 1)
        if min(w_p, total_rank - w_p) <= obs_stat + 1e-9:
            extreme += 1
    return float(min(1.0, extreme / float(1 << m)))


def max_abs_record_diff(a: Any, b: Any, ignore_keys: set[str] | None = None) -> float:
    ign = ignore_keys if ignore_keys is not None else TIMING_META_IGNORE_KEYS
    if isinstance(a, bool) or isinstance(b, bool):
        return 0.0
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return float(abs(float(a) - float(b)))
    if isinstance(a, dict) and isinstance(b, dict):
        mx = 0.0
        for k in a:
            if k in ign or k not in b:
                continue
            mx = max(mx, max_abs_record_diff(a[k], b[k], ign))
        return mx
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and len(a) == len(b):
        return max((max_abs_record_diff(x, y, ign) for x, y in zip(a, b)), default=0.0)
    return 0.0


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n")
    tmp.replace(path)


def verify_zero_oracle_ast(paths: list[Path], func_prefixes: tuple[str, ...] = ("forward", "infer", "route", "predict", "prepare_")) -> list[str]:
    violations: list[str] = []
    forbidden = set(FORBIDDEN_ORACLE_NAMES)
    for path in paths:
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                fname = node.name.lower()
                if any(fname.startswith(pfx) or pfx in fname for pfx in func_prefixes):
                    for sub in ast.walk(node):
                        if isinstance(sub, ast.Name) and sub.id in forbidden:
                            violations.append(f"{path.name}:{node.name}:Name({sub.id})")
                        elif isinstance(sub, ast.Attribute) and sub.attr in forbidden:
                            violations.append(f"{path.name}:{node.name}:Attr({sub.attr})")
                        elif isinstance(sub, ast.Constant) and isinstance(sub.value, str) and sub.value in forbidden:
                            violations.append(f"{path.name}:{node.name}:Str({sub.value})")
    return violations
