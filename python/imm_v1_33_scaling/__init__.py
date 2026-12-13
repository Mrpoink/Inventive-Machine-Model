"""Stage 1.33 Around-L1 Dual-Speed Single-Kernel Scaling Package (Zero-Scaffold, IEEE FP32)."""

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

from imm_v1_33_scaling.models_1_33 import (
    IMMCoreV133Model,
    IMMDualSpeedSingleKernelLayerV133,
    IMMDualSpeedV133Model,
    LayerRoleConfig,
    assert_model_parity_v133,
    build_mup_optimizer_v133,
    build_v133_model,
    check_ast_zero_scaffold_v133_models,
    compute_o1_state_bytes_v133,
    enforce_strict_fp32,
    fast_working_role,
    get_layer_roles_v133,
    slow_archival_role,
    standard_archival_role,
)

__all__ = [
    "IMMCoreV133Model",
    "IMMDualSpeedSingleKernelLayerV133",
    "IMMDualSpeedV133Model",
    "LayerRoleConfig",
    "assert_model_parity_v133",
    "build_mup_optimizer_v133",
    "build_v133_model",
    "check_ast_zero_scaffold_v133_models",
    "compute_o1_state_bytes_v133",
    "enforce_strict_fp32",
    "fast_working_role",
    "get_layer_roles_v133",
    "slow_archival_role",
    "standard_archival_role",
]
