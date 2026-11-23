# Auto-research loop — learned projection \(g\)

**Data:** real GloVe + peel (not random synthetic).  
**Metrics:** `recover_*` **and** `s0_*` / decoder seen-unseen.

| Gen | Method | Outcome |
|-----|--------|---------|
| **1** | Ortho linear MSE compose→emb | **FAIL** — recover collapses (~0.04); s0 not up |
| **2** | Residual MLP + InfoNCE | **PRESERVE** recover (~0.48); **no** s0 lift |
| **3** | Residual \(g\) + attn decoder vs compose_raw | **PARITY** on seen (~0.87–0.88); **unseen=0**; open-NN s0 dead |

## Stop (this track)

Open-NN / projection-\(g\) invent is **exhausted**.  
**Keep:** Friday compose→attn decoder for **seen**.  
**Don’t:** more projection variants expecting invent.  
**Next track (separate):** idea-level dynamics / cabinet spawn — not another \(g\).

## Artifacts
- `experiment_learned_projection.py` → `public/data/experiment_learned_projection.json`
- `experiment_learned_projection_v2.py` → `…_v2.json`
- `experiment_learned_projection_v3.py` → `…_v3.json`
