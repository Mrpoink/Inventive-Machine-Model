# Phase 2 results

## 2.1 WikiText-2 + frozen GloVe

Protocol: [`PHASE2.md`](PHASE2.md)

```bash
cd python
python3 phase2_download_wikitext.py
python3 phase1_download_glove.py   # if needed
python3 experiment_phase2_text.py \
  --max-vocab 2000 --n-seeds 3 --max-epochs 40 --fixed-cs 512,8
```

Smoke (CPU, 1 seed, 8 epochs, V=800): task learnable (seen≈0.12 ≫ chance); invent not yet (undertrain). Full GPU run below.

### Full run (paste)

```
# after:
python3 experiment_phase2_text.py --max-vocab 2000 --n-seeds 3 --max-epochs 40 --fixed-cs 512,8
```

*(means + verdict)*
