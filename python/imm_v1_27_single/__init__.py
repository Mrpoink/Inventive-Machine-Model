"""IMM v1.27 Single-Kernel J2 Lie + 8-Slot Cayley KV Associative Memory Package."""

from imm_v1_27_single.models_1_27 import (
    D_KEY,
    D_STATE,
    D_VAL,
    HAS_V127_KERNEL,
    K_CAB,
    K_STAGES,
    IMMCoreV127Model,
    IMMUnifiedSingleKernelLayerV127,
    IMMUnifiedV127Model,
    assert_model_parity_v127,
    build_mup_optimizer_v127,
    build_v127_model,
    check_ast_zero_scaffold_v127_models,
    compute_o1_state_bytes_v127,
    enforce_strict_fp32,
)

__all__ = [
    "D_KEY",
    "D_STATE",
    "D_VAL",
    "HAS_V127_KERNEL",
    "K_CAB",
    "K_STAGES",
    "IMMCoreV127Model",
    "IMMUnifiedSingleKernelLayerV127",
    "IMMUnifiedV127Model",
    "assert_model_parity_v127",
    "build_mup_optimizer_v127",
    "build_v127_model",
    "check_ast_zero_scaffold_v127_models",
    "compute_o1_state_bytes_v127",
    "enforce_strict_fp32",
]
