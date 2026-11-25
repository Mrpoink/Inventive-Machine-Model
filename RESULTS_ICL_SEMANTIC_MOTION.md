# ICL semantic motion (IMM-26) — trajectory demos vs word-only

**Overall: `PASS`.** Winner: **traj_demos**. Gauge honesty verify: **VERIFIED**.

Mode bits banned at test. Demos are lattice trajectories \(x\to x'=\mathrm{rebuild}(\mu_c,\sigma_{L_k(s)})\), not glossaries. Chooser + CondMiddle trained to match rebuild \(x'\).

## Headline

| Arm | Role | k_acc | path_cos | middle_cos | t1 path | t4 path |
|-----|------|------:|---------:|-----------:|--------:|--------:|
| **traj_demos** | lattice before/after under \(L_k\) | **0.849** | **0.944** | **0.845** | **0.889** | **0.902** |
| word_only | glossary trap (expect fail) | 0.206 | 0.687 | 0.736 | 0.269 | 0.357 |
| query_only | chance control | 0.214 | 0.705 | 0.705 | 0.281 | 0.377 |
| mode_bits | oracle control (`is_open_k=false`) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

Lift traj−word: **Δk=+0.643**, **Δpath_cos=+0.258**, **Δt1=+0.620**.

Fresh seed 7: traj **k_acc=0.857**; word_only 0.207.

## Gates (pre-registered)
Traj: k/path_cos/middle_cos/t1/t4 ≥0.80/0.85/0.80/0.80/0.70; wrong≤0.25; zero/shuffle/noise ≤0.35.
Word-only trap: k≤0.35; t1≤0.40.
Controls: query_only_k≤0.35; mode_bits_k≥0.95 + not open-k.
Lifts: Δk≥0.40; Δpath_cos≥0.08; Δt1≥0.40. μ/σ frozen; mode bits banned on open arms.

## Adversarial (fresh 7 / attack 11)
| Trap | Result | Numbers |
|------|:------:|---------|
| traj zero / noise → chance | pass | 0.205 / 0.203 |
| traj mismatch tracks demos | pass | demo 0.957 / gold 0.008 |
| traj cross-law / wrong-law die | pass | 0.170 / 0.105 |
| word-only chance k / low t1 | pass | 0.215 / 0.271 |
| query_only chance | pass | 0.160 |
| mode noise/blank + mode | oracle | k=1.0 |
| fresh traj PASS | pass | k=0.857 |

## Reading
**Trajectory ICL demos** recover k (~0.85) and lift path cos / addr vs **word-only glossaries** (~chance k, low t1). Mode bits remain an oracle side-channel. ICL works because demos show lattice motion, not because they list related words.

## Artifacts
- `public/data/experiment_icl_semantic_motion.json`
- `public/data/verify_icl_semantic_motion.json`
- `python/experiment_icl_semantic_motion.py`
- `python/verify_icl_semantic_motion.py`
