"""Stage 1.30 True +1 Headcount Clicker + Bar Sink Single-Kernel Package (Zero-Scaffold, IEEE FP32)."""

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

import torch

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

from imm_v1_30_bar_marshal.models_1_30 import (
    IMMBarMarshalSingleKernelLayerV130,
    IMMBarMarshalV130Model,
    IMMCoreV130Model,
    assert_model_parity_v130,
    build_mup_optimizer_v130,
    build_v130_model,
    check_ast_zero_scaffold_v130_models,
    compute_o1_state_bytes_v130,
    enforce_strict_fp32,
)

__all__ = [
    "IMMBarMarshalSingleKernelLayerV130",
    "IMMBarMarshalV130Model",
    "IMMCoreV130Model",
    "assert_model_parity_v130",
    "build_mup_optimizer_v130",
    "build_v130_model",
    "check_ast_zero_scaffold_v130_models",
    "compute_o1_state_bytes_v130",
    "enforce_strict_fp32",
]
