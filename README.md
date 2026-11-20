# Slotform

A **shared cluster × slot** embedding system:  
\(e = \mu_c + \sigma_s\). New clusters reuse the same slot codebook. A small structural LM predicts **jump + Δslot**, then decodes by composing embeddings (open-set), so it can use answer tokens it never trained as ID targets.

## What works (verified)

| Claim | Result |
|-------|--------|
| Shared-slot lattice + new cluster spawn | Works (residual / radial tests) |
| Hard next-token LM with residual/hybrid | Near continuous baseline |
| Never-seen answers via compose | True lattice ≈ ceiling; residual/hybrid ≫ flat |
| Unsupervised net invents the geometry alone | Does **not** (impose the lattice) |

See `RESULTS_NEVER_SEEN.md`, `RESULTS_HARD_SHARED.md`, `RESULTS_SHARED_SLOTS.md`.

## Usable model (train / generate / spawn)

```bash
pip install -r python/requirements.txt
cd python && python3 train_usable.py
```

Or via CLI:

```bash
cd python
python3 -m slotform train --scale S --out ../artifacts/slotform_model.pt
python3 -m slotform generate --model ../artifacts/slotform_model.pt --start 0 --steps 8
python3 -m slotform spawn-cluster --model ../artifacts/slotform_model.pt
python3 -m slotform next --model ../artifacts/slotform_model.pt --context 0 1 2
```

Artifact: `artifacts/slotform_model.pt`  
Demo JSON: `public/data/slotform_usable.json`

### Python API

```python
from slotform import SlotformSystem

sys = SlotformSystem.load("artifacts/slotform_model.pt")
print(sys.generate([0], steps=5))
new_c = sys.spawn_cluster()          # extend embedding store
print(sys.generate_next([new_c * sys.n_slots]))
```

## Web demo

```bash
npm install
npm run dev
```

## Layout

| Path | Role |
|------|------|
| `python/slotform/` | **Usable package** (lattice, LM, train/generate/spawn) |
| `python/shared_slot_tokenizers.py` | Radial / residual / hybrid tokenizers |
| `python/experiment_*.py` | Benchmarks |
| `public/data/` | Experiment + demo artifacts |
| `src/components/demo/` | Lab UI |
