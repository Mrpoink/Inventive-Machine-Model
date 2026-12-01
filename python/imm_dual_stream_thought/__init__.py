"""Dual-stream thought on a dumb lattice.

The lattice point is x = μ_c + σ_s, one address per point, with no law bit.
The recurrent state (h, S) is updated from past frames only and is not rebuilt
between steps. The emission is the only lattice snap.
"""

__all__ = ["__version__"]

__version__ = "1.0.0"
