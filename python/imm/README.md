# `python/imm` — modular method stack

Refactor of the current IMM method into one package. Each file is one
concern. Nothing here is a new update rule.

This is **not** a general English model. Soft readings (open emit, open
naming, query-only law id, "CES replaces hard rebuild", "IMM beat the
Transformer") stay falsified or void. The smoke test checks that the
refactored steps still do what those steps do. It does not re-score a
published suite.

## Layout

| File | Concern |
|------|---------|
| `lattice.py` | Factorized encode: nearest μ, then nearest σ on the residual. `x = μ_c + σ_s`. |
| `law_bank.py` | Named address laws, discrete law vote, ridge map bank. |
| `rebuild_emit.py` | Hard rebuild: step the address, compose it again. |
| `icl_chooser.py` | Closed-form ICL: ridge or orthogonal Procrustes from demos. |
| `delta_hebbian.py` | Hebbian accumulate and Delta/LMS overwrite, including a unit-key Householder. |
| `nrls.py` | One normalized-RLS write for `S` and `P`. |
| `ces.py` | Energy score β=1. Off by default. Does not emit an address. |
| `sequence_state.py` | Depth-keyed bracket state on top of Delta, Hebbian, or NRLS. |
| `harness.py` | Tiny closed-form fit plus algebraic readbacks. |
| `__main__.py` | `python -m imm` |

## Run the smoke test

From the repo:

```bash
cd python
python3 -m imm
```

Needs NumPy only. A passing run prints `PASS` on eight checks and
`smoke PASS 8/8`.

What a pass means:

- Clean lattice points encode back to their addresses (factorized and catalog).
- Named laws and the in-bank map selector agree with the generating law.
- Hard rebuild's next vector is the composed next address.
- Ridge ICL on a linear walk is high-cosine; zeroed demo targets collapse.
- Delta replaces a key; Hebbian adds; NLMS fits orthonormal keys; `β=1` Householder has operator norm 1.
- NRLS writes both values, moves `P`, and the frozen-`P` ablation does not.
- Energy score is 0 when every sample equals the target, and 1 for a unit shift. Default emit mode is `hard_rebuild`.
- One bracket step `( A ! )` reads depth, content, a sign flip, then an empty stack.

What a pass does not mean: held-walk law bank, free emit, open naming, or a Transformer comparison. Those results live in the store verdicts below.

## Status carried from the verdicts

| Piece | Status |
|-------|--------|
| Factorized lattice | Kept spine. |
| Linear law bank on held walks | Scores 0. HALF-ICL-IMM-BEAT is **VOID**. |
| Hard rebuild | Load-bearing constrained emit. Not free emit. |
| Ridge / NRLS half_icl | **SURVIVES** as textbook least squares (FUSED-PEERS-RIDGE). |
| Fair Transformer scores zero | **FALSIFIED**. |
| Delta observe-bind | With the write, high; without the write, ~0. Not open naming. |
| NRLS fused layer, `P` used | **SURVIVES** (FUSED-CODING, FUSED-P-SERVES-CODING). Credit is RLS. |
| Unit-key Householder `β=1` | **SURVIVES** as a one-write identity. |
| `β≤2` bound sufficient for rollout | **FALSIFIED**. |
| CES replaces hard law | **FALSIFIED**. Held cabinets 0. |

Sources for the later kernels are on branch `cursor/mechanism-claim-fixes-7dd3`
(`python/mechanism_claim_fixes/`). The lattice encode and closed-form ICL
also exist on `main` under `python/geometry_tokenizer/` and
`python/experiment_controlled_emb_loop14_icl_closedform.py`.
