"""Stage F White-Box Mechanistic Tomography for IMM-PureLM (CPU-Only, Zero-Grad, Zero-Scaffold)."""

from __future__ import annotations

SIGNED_BY_MODEL = "Gemini 4 Flash"
SCHEMA_TOMOGRAPHY_SUMMARY = "imm_v1_38_stage_f_summary_v1"
SCHEMA_XRAY_TRACE = "imm_v1_38_xray_trace_v1"

from imm_v1_38_stage_f.tomography_core import (
    CHECKPOINT_SPECS,
    XRAY_ALLOWED_CHECKPOINTS,
    LoadedCheckpoint,
    TomographyConfig,
    UnifiedTokenizerAdapter,
    decode_booth_vocabulary,
    instrumented_encode_prefix,
    instrumented_forward,
    instrumented_query_from_state,
    load_imm_purelm_checkpoint,
    run_zero_grad_verified,
)

__all__ = [
    "CHECKPOINT_SPECS",
    "LoadedCheckpoint",
    "SCHEMA_TOMOGRAPHY_SUMMARY",
    "SCHEMA_XRAY_TRACE",
    "SIGNED_BY_MODEL",
    "TomographyConfig",
    "UnifiedTokenizerAdapter",
    "XRAY_ALLOWED_CHECKPOINTS",
    "decode_booth_vocabulary",
    "instrumented_encode_prefix",
    "instrumented_forward",
    "instrumented_query_from_state",
    "load_imm_purelm_checkpoint",
    "run_zero_grad_verified",
]
