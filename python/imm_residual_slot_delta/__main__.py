"""python -m imm_residual_slot_delta scored|blind|plumbing [out.json]"""

from __future__ import annotations

import sys

from imm_residual_slot_delta.campaign import main

if __name__ == "__main__":
    main(sys.argv)
