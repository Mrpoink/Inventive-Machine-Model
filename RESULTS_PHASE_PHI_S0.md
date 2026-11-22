# Results — Phi S0-lift (frozen GloVe + context)

**Config:** vocab=1000, seeds=2, epochs=30, n_det=2000, max_windows=3000, ctx=4  
**Device:** CPU (cloud agent)  
**Artifact:** `public/data/experiment_phi_s0_lift.json`

## Verdict

**`PHI_S0_SIGNAL`** — context lifts Wiki seen ~9× vs raw S0; **no invent**.

| Check | Result |
|-------|--------|
| det_nn raw open ≥ 0.9 | pass (1.0) |
| wiki raw open low | pass (≈0.0095) |
| seen ≥ max(0.05, 5× raw) | pass (best ≈0.089) |
| hold ≥ 0.05 | **fail** (best ≈0.0035) |

## Wiki (mean over seeds)

| Φ | open | seen | hold | mean rank | fp |
|---|------|------|------|-----------|-----|
| raw | 0.0095 | 0.0096 | 0.0035 | 214.5 | 0.026 |
| bigram_mean | 0.0196 | 0.0200 | 0.0017 | 198.2 | 0.008 |
| ctx_mlp | 0.0869 | 0.0888 | 0.0000 | 198.4 | 0.003 |
| residual_ctx | 0.0834 | 0.0853 | 0.0009 | 191.8 | 0.001 |

## Read

- Contextual MSE → next GloVe vector **does** help open-decode next-token a little (~9% vs ~1%).
- Mean rank of gold barely moves (~214 → ~192). Not “Wiki became det_nn.”
- Holdout invent stays ~0. Context Φ ≠ invent.
