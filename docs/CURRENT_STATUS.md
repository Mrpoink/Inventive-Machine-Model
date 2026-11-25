# Current status — Inventive Machine Model

Last verified push: **`GENERAL_PUSH_VERIFIED`** (`RESULTS_GENERAL_MODEL_PUSH.md`, commit trail on `main`).

## One-line verdict

We have a **working controlled spine** (compose → motion → mix emit) with **semantic clothing** that can be stacked on. This is **not** yet a general English model.

## Spine (keep)

\[
x_t = \mu_c + \sigma_s + \varepsilon
\;\xrightarrow{f_\theta}\;
\hat y_t \approx W x_t
\;\xrightarrow{\mathrm{emit}}\;
\hat a \rightarrow \hat w
\]

- Emit mix-trained on gold \(y\) and \(\hat y\) (closes train/test mismatch).
- Ablations (zero / shuffle) must collapse.
- Co-occurrence / WordNet / GloVe may set **word→\((c,s)\)** only — not replace \(x\).

## Gap scorecard (latest)

| Gap | Result | Headline numbers |
|-----|--------|------------------|
| Scale semantic labeling | **PASS** | Held-out pair gap ~0.27 vs structured ~0.04 (WN+PMI2 hybrid, 12k vocab) |
| Constrained fluent emit | **PASS** | emit@ŷ ~0.71; T=3 rollout ~0.30; ablations ~0 |
| Multi-step idea knowledge | **PARTIAL** | cos@t1 ~0.91 → cos@t4 ~0 (horizon collapse) |
| Freeze+register+ICL transfer | **PARTIAL** | Fair held walk: ICL ~0.51 ≫ middle ~0.10 ≫ noise ~0 |

## Holes left (priority order)

1. **Emit** — constrained multi-step / open surface realization still weak vs fluent LM; push this **first**.
2. **Horizon** — idea dynamics die by step ~4; need longer motion / curriculum.
3. **Semantics without heavy lexicon** — WN helps; pure unsupervised still thin.
4. **Real transfer** — toy ICL+register works; not proven on real domains / public gen tasks.

## Explicitly rejected / debunked

| Claim | Reality |
|-------|---------|
| “15–20× faster with equal accuracy” vs TF | Confound: pool+MLP vs sequence attention (`VERIFY_HARSH_FAIRNESS.md`) |
| GloVe trajectories as idea motion | Mush (`RESULTS_GLOVE_TRAJECTORY.md`) |
| Raw window PMI → synonym cabinets | Fails; second-order / WN needed |
| More gold-only emit epochs close ŷ gap | No; **mix** gold+\(\hat y\) does |
| Unsupervised AG News cabinets | ≈ random unless labels/lexicon leak |

## Next recommended experiment

**Push constrained multi-step emit** (longer rollouts, teacher-forced then free, keep ablations). Then horizon. Then lexicon/unsupervised scale.

## How to re-verify

```bash
cd python
python3 verify_general_model_push.py          # or --reuse if JSON present
python3 verify_semantics_path_ab.py --reuse
python3 verify_motion_emit_train.py --reuse
python3 verify_pmi_cabinet_assign.py --reuse
```
