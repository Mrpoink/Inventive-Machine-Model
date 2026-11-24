# Slotform (CPA — Cluster Position Attention)

Shared **cluster × slot** embeddings: \(e = \mu_c + \sigma_s\).  
Research prototype with a small usable train/generate/spawn API.

## Method roadmap

Full target architecture + build ladder: **[`METHOD.md`](METHOD.md)** (Steps 1–5 **PASS**; never-seen: **lattice PASS** ≈ Bayes; discrete CE/factorized/combo still FAIL invent).

## Fair TF benchmark (accuracy %)

Matched-capacity EmbMiddle / Procrustes vs ComposeTF (no vocab embed) on open-English walks.
Headline: **acc@cos≥0.8**. See `RESULTS_FAIR_TF_BENCHMARK.md` / `VERIFY_FAIR_TF_BENCHMARK.md`.

```bash
cd python
python3 experiment_fair_tf_benchmark.py --n-seeds 2
python3 verify_fair_tf_benchmark.py --n-seeds 2
```

## Public few-shot (SST-2 / AG News)

Compose → classifier head on named benchmarks vs matched ComposeTF.
See `RESULTS_PUBLIC_FEWSHOT_CLASSIFY.md`.

```bash
pip install -r python/requirements.txt
cd python
python3 experiment_public_fewshot_classify.py --n-seeds 2
python3 verify_public_fewshot_classify.py --n-seeds 2
python3 benchmark_time_space.py --n-seeds 2
```

## Validity (read this first)

An independent audit found several overclaims. **Source of truth: [`AUDIT.md`](AUDIT.md).**

| Area | Honest status |
|------|----------------|
| Residual shared-slot structure on synthetic additive data | **Plausible / MIXED** |
| Hard LM with residual/hybrid vs continuous | **Close, MIXED** — not a clean “beats SOTA” win |
| Never-seen answers as “invention” | **Not supported** — post-fix rerun `MIXED` 3/14; does not beat rotate/Bayes |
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
| `PROBLEM_DYNAMICS.md` / `PHASE_DYNAMICS.md` | Geometric dynamics invent problem + \(g\) ablation protocol |
| `PHASE_PHI_S0.md` | Contextual \(\Phi\) over frozen GloVe — Wiki S0-lift test |
| `ENCODER_CONTRACT.md` | Encoder = translation only (E1–E5); not next-token |
| `GEOMETRY_HUNT_LEDGER.md` | Exhaustive inventory, Mythbusters ladders, piece-wise goals |
| `RESULTS_*.md` | Historical result writeups — defer to `AUDIT.md` on conflicts |

### Dynamics ablation (GPU)

```bash
cd python
python3 experiment_dynamics_ablation.py \
  --max-vocab 1000 --n-seeds 2 --max-epochs 30 \
  --n-det-seq 2000 --max-windows 3000 --fixed-cs 256,8
```

See `PHASE_DYNAMICS.md` for families, metrics, and sanity checks.
