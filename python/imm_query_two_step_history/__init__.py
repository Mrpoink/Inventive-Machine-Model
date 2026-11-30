"""Does a two-step past history pick the next law k better than the single current frame?

The chooser reads x_{t-2}, x_{t-1}, x_t. It never reads x_{t+1}, a mode bit, or a planted k tag.
"""
