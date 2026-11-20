# Phase 2 — Real text (leave `det_nn`)

**Status:** ready to run  
**Question:** On *language* next-token (not emb 1-NN walks), do Ideas still beat `flat_untied` / `tied_ce`, and how do they compare to `raw_dist`?

Phase 1 proved address invent + high-coverage spelling on a geometry-matched probe. That probe favored `raw_dist`. Phase 2 removes that free lunch.

## 2.1 protocol (this slice)

| Knob | Choice |
|------|--------|
| Data | WikiText-2 raw (word-tokenized, lowercased) |
| Embeddings | **Frozen GloVe 50d** for vocab words that exist in GloVe |
| Vocab | Top `--max-vocab` by corpus freq ∩ GloVe |
| Sequences | Sliding windows over contiguous token ids |
| Holdout | Mid-frequency **types** (same band as Phase 1); masked from train loss |
| Arms | `flat_untied`, `tied_ce`, `raw_dist`, `lattice_A` |
| Catalog | `--fixed-cs 512,8` (or `--codebook-pick coverage`) |
| Metrics | seen/hold acc, MRR, NLL/PPL on allowed tokens; time + peak mem |

```bash
git pull origin main
cd python
python3 phase1_download_glove.py          # if needed
python3 phase2_download_wikitext.py       # once

# recommended
python3 experiment_phase2_text.py \
  --max-vocab 2000 --n-seeds 3 --max-epochs 40 \
  --fixed-cs 512,8 \
  --arms flat_untied tied_ce raw_dist lattice_A

# faster smoke
python3 experiment_phase2_text.py \
  --max-vocab 1000 --n-seeds 1 --max-epochs 15 --fixed-cs 256,8
```

## Pre-registered claims

| # | Claim | Pass |
|---|--------|------|
| T1 | Task not trivial | best **seen** acc ≥ 0.08 (≫ chance 1/V) |
| T2 | Plague | `flat_untied` hold ≤ 0.02 |
| T3 | Open heads invent | `tied_ce` or `raw_dist` hold ≥ 0.05 |
| T4 | Ideas invent | `lattice_A` hold ≥ 0.05 **and** addr_hold ≥ 0.20 |
| T5 | Ideas beat untied | `lattice_A` hold ≥ `flat_untied` hold + 0.05 |
| T6 | Ideas competitive on seen | `lattice_A` seen ≥ 0.7 × best(`tied_ce`,`raw_dist`,`flat_untied`) seen |
| T7 | Ideas beat raw_dist on hold | `lattice_A` hold ≥ `raw_dist` hold + 0.02 (**interesting if true**) |

**Labels:** `P21_PASS` if T1–T6; add `_BEAT_RAW` if T7; `P21_TASK_WEAK` if T1 fails; `P21_NO_IDEA_INVENT` if T4 fails.

## What changed vs Phase 1

- Next token = **language continuation**, not GloVe nearest neighbor.
- `raw_dist` is no longer Bayes-matched; if it still dominates, geometry invent still helps language — note it.
- If Ideas only win on `det_nn`, Phase 1 was probe-specific.

## After 2.1

- **2.2** longer train / larger V / learned emb  
- **2.3** ablations (no codebook, flat Idea ids)  
- **2.4** mem/throughput table at matched batch  

Artifact: `public/data/experiment_phase2_text.json`
