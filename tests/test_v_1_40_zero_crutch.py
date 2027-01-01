"""CPU-only verification suite wrapper for tests/test_v_1_40_zero_crutch.py."""

from __future__ import annotations

import os
from pathlib import Path
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

REPO_ROOT = Path(__file__).resolve().parent.parent
PYTHON_ROOT = REPO_ROOT / "python"
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

from imm_v1_40_zero_crutch.test_v_1_40_zero_crutch import (  # noqa: E402, F401
    main,
    test_1_ast_zero_crutch_all_v140_files,
    test_2_k3_probability_conservation_and_zero_double_counting,
    test_3_sft_smoke_warm_transfer_and_cli_autodetect,
    test_4_certify_150m_smoke_and_plan_json,
    test_5_step0_warm_transfer_and_g_birth_grad_sign,
    test_6_bf16_autocast_fp32_guard_and_hierarchical_overrides,
    test_7_milestone_hook_dry_run_and_active_milestone_json,
    test_8_missing_or_invalid_init_ckpt_hard_fails_rc2,
    test_9_l65m_tier_grad_ckpt_every_and_sft_dep_queue,
    test_10_k2_k3_ast_triton_and_cpu_parity,
    test_11_k3_bf16_gemm_ce_nonneg_and_span_conservation,
    test_12_certify_150m_forwarding_and_smart_vram_smoke,
    test_13_stage_g2_dataset_and_g_birth_calibration,
    test_14_unclamped_g_birth_logits_reinit_and_l2_exclusion,
    test_15_causal_span_accumulator_1logit_compat_and_joint_v1_v3,
    test_16_h150m_mup_lr_and_train_eval_readout_parity,
)

if __name__ == "__main__":
    main()
