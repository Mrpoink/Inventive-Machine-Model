"""Basin training on an unsnapped dual-stream thought.

The lattice point is one address. The thought (h, S) is not a lattice point
and is not replaced between steps. The emission is a residual map trained
with basin noise and a commitment. It does not receive a law bit.
"""
