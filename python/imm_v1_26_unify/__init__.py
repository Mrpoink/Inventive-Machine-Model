"""Stage 1.26 Unified J2-Lie + KV-Drawer + Micro-Ring Persistent Cabinet Package (Zero-Scaffold, IEEE FP32)."""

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

PUBLIC_BEAT_CLAIM = False
IS_GENERAL_MODEL = False

__all__ = ["IS_GENERAL_MODEL", "PUBLIC_BEAT_CLAIM"]
