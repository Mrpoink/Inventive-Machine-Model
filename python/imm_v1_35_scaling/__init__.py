"""Stage 1.35 Linear-O(g) Unit-Key Write + L0 Fade + Exact C3 muP + Monotonic 5-Tier 10M Scaling Package (Zero-Scaffold, IEEE FP32)."""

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

from imm_v1_35_scaling.models_1_35 import (
    IMMCoreV135Model,
    IMMDualSpeedSingleKernelLayerV135,
    IMMDualSpeedV135Model,
    LayerRoleConfig,
    assert_model_parity_v135,
    build_mup_optimizer_v135,
    build_v135_model,
    check_ast_zero_scaffold_v135_models,
    compute_o1_state_bytes_v135,
    enforce_strict_fp32,
    fast_working_role,
    get_layer_roles_v135,
    slow_archival_role,
    standard_archival_role,
)

__all__ = [
    "IMMCoreV135Model",
    "IMMDualSpeedSingleKernelLayerV135",
    "IMMDualSpeedV135Model",
    "LayerRoleConfig",
    "assert_model_parity_v135",
    "build_mup_optimizer_v135",
    "build_v135_model",
    "check_ast_zero_scaffold_v135_models",
    "compute_o1_state_bytes_v135",
    "enforce_strict_fp32",
    "fast_working_role",
    "get_layer_roles_v135",
    "slow_archival_role",
    "standard_archival_role",
]
