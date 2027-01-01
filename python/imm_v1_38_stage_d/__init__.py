"""IMM v1.38 Stage D: Chat, Code, Kinematics, Session Persistence & Verification."""

from __future__ import annotations

import os

for _env_k in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_env_k, "1")
os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

SIGNED_BY_MODEL = "Gemini 4 Flash"
STAGE_D_PACKAGE = "imm_v1_38_stage_d"
