"""Learned query-side cue for law k.

Fresh package. Training may use step pairs and demos. The test chooser
sees only the marked query. It does not see an after-frame, a mode bit,
a demo, or a true-k direction.
"""

from __future__ import annotations

__all__ = ["protocol", "world", "model"]
