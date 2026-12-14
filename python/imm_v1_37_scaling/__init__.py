"""Stage 1.37 Fused 4-Bank 0-5D + 1-GEMM Pre-Proj + Bounded z_slot + L0 gamma_vip=3.00 + 10M Scaling Package (Zero-Scaffold, IEEE FP32)."""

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

from imm_v1_37_scaling.models_1_37 import (
    IMMCoreV137Model,
    IMMDualSpeedSingleKernelLayerV137,
    IMMDualSpeedV137Model,
    LayerRoleConfig,
    assert_model_parity_v137,
    build_mup_optimizer_v137,
    build_v137_model,
    check_ast_zero_scaffold_v137_models,
    compute_o1_state_bytes_v137,
    enforce_strict_fp32,
    fast_working_role,
    get_layer_roles_v137,
    pack_spd8_upper,
    slow_archival_role,
    standard_archival_role,
    unpack_spd8_upper,
)

__all__ = [
    "IMMCoreV137Model",
    "IMMDualSpeedSingleKernelLayerV137",
    "IMMDualSpeedV137Model",
    "LayerRoleConfig",
    "assert_model_parity_v137",
    "build_mup_optimizer_v137",
    "build_v137_model",
    "check_ast_zero_scaffold_v137_models",
    "compute_o1_state_bytes_v137",
    "enforce_strict_fp32",
    "fast_working_role",
    "get_layer_roles_v137",
    "pack_spd8_upper",
    "slow_archival_role",
    "standard_archival_role",
    "unpack_spd8_upper",
]
