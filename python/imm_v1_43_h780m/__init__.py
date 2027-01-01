"""IMM v1.43 Perpetual H_780M Single-Pass WSD Pretraining & Closed-Loop Self-Improvement Suite.

Tracks & Loops:
  - H_780M Continuous WSD Trunk (GPU 0, RTX 5070): ~780M total params (760M-800M,
    128-aligned, <= 9.8 GiB VRAM at B=2, T=2048, grad_ckpt_every=1, Int8AdamW).
  - Loop K (Roofline Kernel Evolution): Gen-K1 High-Occupancy Sparse Top-2 K2,
    Gen-K2 Fused RMSNorm+QKV Megakernel & BF16 Tensor-Core K1, Gen-K3+ Profiler-Guided.
  - Loop M (L0 <-> L1 Recovery & Overwrite Evolution): Gen-M1 Exact-Identity + Rank-1
    Deflation + Decay-Discounted Prior, Gen-M2 Bidirectional L1->L0 Posterior Re-Hydration,
    Gen-M3 L0->L1 Surprise-Eviction Staging + p_l0_drop Credit Curriculum, Gen-M4+ Open Slot.
  - Rolling Milestone Cooldown + SFT + Live Symlink Auto-Promoter (/data/imm_h780m_live/
    & /data/imm_live_champion/) wired into Friday (:8799).
"""

from __future__ import annotations

from pathlib import Path

V143_VERSION = "1.43.0-h780m-self-improving"
MAX_GPU_RUNS_PER_HYPOTHESIS = 2
H780M_MIN_TOTAL_PARAMS = 760_000_000
H780M_MAX_TOTAL_PARAMS = 800_000_000
H780M_MAX_VRAM_MIB = 9800.0
RTX_5070_SMS = 48
RTX_5070_HBM_GB_S = 672.0
RTX_3060_SMS = 28
RTX_3060_HBM_GB_S = 360.0

DEFAULT_TRUNK_DIR = Path("/data/imm_h780m_wsd_trunk")
DEFAULT_LIVE_DIR = Path("/data/imm_h780m_live")
DEFAULT_CHAMPION_DIR = Path("/data/imm_live_champion")
DEFAULT_CAMPAIGN_DIR = Path("/data/imm_v1_43_h780m_campaign")
DEFAULT_V142_DIR = Path("/data/imm_v1_42_overnight_run")
DEFAULT_QUEUE_DB = Path("/tmp/imm_lab_queue/queue.db")
