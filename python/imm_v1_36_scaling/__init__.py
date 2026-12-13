"""Stage 1.36 DualSpeed 2,004 B/head SPD8 Upper-Tri + L0 Repulsion + 4D Base-Ops + 10M Scaling Package (Zero-Scaffold, IEEE FP32)."""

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

from imm_v1_36_scaling.models_1_36 import (
    IMMCoreV136Model,
    IMMDualSpeedSingleKernelLayerV136,
    IMMDualSpeedV136Model,
    LayerRoleConfig,
    assert_model_parity_v136,
    build_mup_optimizer_v136,
    build_v136_model,
    check_ast_zero_scaffold_v136_models,
    compute_o1_state_bytes_v136,
    enforce_strict_fp32,
    fast_working_role,
    get_layer_roles_v136,
    pack_spd8_upper,
    slow_archival_role,
    standard_archival_role,
    unpack_spd8_upper,
)

__all__ = [
    "IMMCoreV136Model",
    "IMMDualSpeedSingleKernelLayerV136",
    "IMMDualSpeedV136Model",
    "LayerRoleConfig",
    "assert_model_parity_v136",
    "build_mup_optimizer_v136",
    "build_v136_model",
    "check_ast_zero_scaffold_v136_models",
    "compute_o1_state_bytes_v136",
    "enforce_strict_fp32",
    "fast_working_role",
    "get_layer_roles_v136",
    "pack_spd8_upper",
    "slow_archival_role",
    "standard_archival_role",
    "unpack_spd8_upper",
]
