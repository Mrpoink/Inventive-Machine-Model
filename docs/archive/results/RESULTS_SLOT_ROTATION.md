# Content-free slot rotation

**Verdict: `SLOT_ROTATION_FAIL` / `SLOT_ROTATION_NOT_VERIFIED`.**

The slot turn is real. The cabinet is memorized. A free MLP does not carry a new \(\mu\) with the rotation.

Law: \(x=[\mu_c;\sigma_s]+\varepsilon\), target \([\mu_c;\sigma_{s+1}]\). \(\mu\) is an orthonormal set in the first 56 dims. \(\sigma\) is a 16-point circle in a private 8-dim block. Training saw cabinets `0..23` and slots `0..11` only. Gates were fixed before the run.

```bash
cd python
python3 experiment_slot_rotation.py
python3 verify_slot_rotation.py --reuse
```

## What passed (seeds 0, 1, and a fresh seed 2)

| Check | Result |
|-------|--------|
| Held / spawned slot advances | ~1.00, including slots 12–15 |
| Unroll to t=4, slot id | ~0.95–1.00 |
| Angle arm, slot-block cosine at 15° and 40° (not trained) | ~0.996 |
| Shuffle the slot block on a **seen** cabinet | cabinet stays 1.0; slot move ~0.08 |
| Shuffled-label control | slot move ~0.06–0.09 |
| Full-space orthogonal walk, frozen \(g\) | cos ~0 |
| Procrustes on 128 demos of that walk | cos 1.0 |
| Lattice audit | rotation equals next slot; \(\mu\) mutually orthogonal; oracle slot acc 1; copy slot acc 0 |

## What failed

| Check | Result |
|-------|--------|
| Held / spawned cabinet id | **0.00** on every seed |
| Cosine of predicted \(\mu\) to the true held \(\mu\) | ~0 |
| Nearest cabinet of a held idea | **inside the training set, 100%** of rows |
| Cosine to that chosen training \(\mu\) | ~0.35 (a smear, not a clean copy) |
| t=4 cabinet | 0.00 |
| Discrete +3 slot step | seed-fragile (about 0.53 / 0.74 / 0.79) |

Sample, seed 0, held cabinet 24, unseen slot 12. True next slot is 13. Predicted slot block `[0.132, -0.354, ~0]` against gold `[0.134, -0.323, 0…]`, nearest slot **13**. Nearest cabinet **8**, a cabinet from training.

The held-batch “shuffle slot keeps cabinet” gate also fails. That gate was confounded: those cabinets were already unidentified. On training cabinets the same shuffle keeps the cabinet and kills the move.

## Reading

The slot block is a content-free operator, and it unrolls. Cabinet identity is a lookup over the \(\mu\) vectors seen in training. A new orthogonal cabinet is not a new domain this \(g\) can enter. A new full-space orthogonal map is still a different object: this \(g\) scores chance, and closed-form Procrustes still recovers it.
