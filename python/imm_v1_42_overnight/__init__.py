"""IMM v1.42-overnight Pre-Run Diagnostic, Roofline Kernel & Mechanics Lab.

Four analytical tracks (N1..N4) governed by mandatory napkin-math preflight
receipts, strict <= 2 GPU-run budget per track (audited against queue.db),
zero scaffolding/mocks, zero calibration/test leakage, and zero hidden-test
peeking in speculative rollouts.
"""

from __future__ import annotations

V142_VERSION = "1.42.0-overnight"
MAX_GPU_RUNS_PER_TRACK = 2
RTX_5070_HBM_GB_S = 672.0
RTX_3060_HBM_GB_S = 360.0
BASELINE_H150M_SOLO_5070_TOK_S = 11069.07

SIGNED_BY_MODEL = "Gemini 4 Neon (gemini-4-neon-high)"
