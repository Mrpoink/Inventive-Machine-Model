# Slotform (CPA — Cluster Position Attention)

Shared **cluster × slot** embeddings: \(e = \mu_c + \sigma_s\).  
Research prototype with a small usable train/generate/spawn API.

## Validity (read this first)

An independent audit found several overclaims. **Source of truth: [`AUDIT.md`](AUDIT.md).**

| Area | Honest status |
|------|----------------|
| Residual shared-slot structure on synthetic additive data | **Plausible / MIXED** |
| Hard LM with residual/hybrid vs continuous | **Close, MIXED** — not a clean “beats SOTA” win |
| Never-seen answers as “invention” | **Not supported** as advertised — matches a trivial rotate rule under our protocol |
| Unsupervised discovery of the geometry | **Not shown** |

## Usable API (toy synthetic)

```bash
pip install -r python/requirements.txt
cd python && python3 train_usable.py
python3 -m slotform generate --start 0 --steps 8
python3 -m slotform spawn-cluster
```

## Web demo

```bash
npm install
npm run dev
```

## Layout

| Path | Role |
|------|------|
| `AUDIT.md` | Independent validity review + corrected claims |
| `python/slotform/` | Lattice + structural LM package |
| `python/experiment_*.py` | Benchmarks (regen after eval fixes before citing numbers) |
| `RESULTS_*.md` | Historical result writeups — defer to `AUDIT.md` on conflicts |
