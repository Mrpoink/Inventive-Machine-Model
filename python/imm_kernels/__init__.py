"""imm_kernels: persistent CUDA C++ warp-group-per-stream kernel layer for IMM v1.17.

Exposes:
- ``imm_kernels.persistent_cabinet_cuda.run_o1_cabinet_cuda`` -- single persistent
  warp-group-per-stream CUDA C++ kernel (NVRTC libnvrtc.so.13 + CUDA Driver API)
  with strict IEEE FP32 and zero accuracy loss.

All ops are deterministic (no atomics, fixed reduction order).
``public_beat_claim = False``; ``is_general_model = False``.
"""

from __future__ import annotations

PUBLIC_BEAT_CLAIM = False
IS_GENERAL_MODEL = False

__all__ = ["IS_GENERAL_MODEL", "PUBLIC_BEAT_CLAIM"]
