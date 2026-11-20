# Phase 1.1–1.3 — real embedding slice

**Pre-flight audit:** `GO_WITH_GUARDS` (Opus validity review, 2026-11-20).  
Do **not** treat “beats untied flat CE” as evidence Ideas help — that bar is automatic on holdout types.

## Pull
```bash
git pull origin main
```

## Setup + run (local)
```bash
cd python
python3 phase1_download_glove.py          # ~800MB zip once → data/glove/glove.6B.50d.txt
python3 experiment_phase1_real_emb.py \
  --max-vocab 4000 --n-seeds 3 --max-epochs 20
# fuller:
# python3 experiment_phase1_real_emb.py --max-vocab 8000 --n-seeds 5 --max-epochs 30
```

Artifact: `public/data/experiment_phase1_real_emb.json`

## Arms (mandatory)
| Arm | What |
|-----|------|
| `flat_untied` | Untied `Linear→V` CE (holdout types never targets) |
| `tied_ce` | Frozen emb table CE (`h @ Eᵀ`) — LLM-like head |
| `raw_dist` | **No codebook**; `ê` + distance-softmax over E |
| `idea_soft` | Codebook encode → `ê` + distance-softmax |
| `lattice` | Idea encode; pure MSE `ê`; nearest emb |

**Ideas-help** only if `idea_soft` or `lattice` beat **max(tied_ce, raw_dist)** on holdout (margin >0.02).

## 1.1 / 1.2 / 1.3
- **1.1** Codebook on GloVe rows; `(C,S)` by val recon grid + `auto_peel`
- **1.2** Encode used inside Idea arms (joint encode → idea_e sequences)
- **1.3** Matched next-token on kNN-walk sequences; mid-frequency **type** holdout

Sequences are embedding-graph walks (geometry probe), not WikiText yet — Phase 2 adds real text.
