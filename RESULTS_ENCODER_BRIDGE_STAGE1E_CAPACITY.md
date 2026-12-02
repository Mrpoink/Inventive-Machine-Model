# Stage 1e-Capacity — Unfactored-84k vs locked SplitTrunk

Overall: **CAPACITY_CLOSES** (descriptive seed-count hold bar). Mean paired SplitTrunk edges remain positive. `hard_fails=[]`. Repeat gap 0.

- Package: `python/imm_encoder_bridge_stage1e_capacity/`
- Gate hash: `bdc3e3eee056dbd884f8e7cea806ca89efdc0032fa8478a03212dc7ced1e55f8`
- Unfactored-84k params: **84352** (FF=385), band [82730, 86106]
- SplitTrunk / Unfactored-55k: loaded from locked stage-1d numbers (not retrained)
- Project docs: store `docs/encoder-bridge-stage1e-capacity-{preregister,verdict,numbers}`

| Arm | Params | Role | Primary | Step 2 |
|---|---:|---:|---:|---:|
| SplitTrunk (locked) | 84418 | 0.928 | 0.709 | 0.816 |
| Unfactored-84k | 84352 | 0.714 | 0.547 | 0.617 |
| Unfactored-55k (locked) | 55552 | 0.781 | 0.575 | 0.654 |

Paired mean (Split − 84k): role +0.215 (5/10 ≥ 0.15), primary +0.162 (5/10 ≥ 0.15).
