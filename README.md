# Inventive Machine Model (IMM)

Constant-memory $O(1)$ Lie-group and precision-tracked recurrent memory architecture, paired with deterministic strict IEEE FP32 CUDA forward/backward kernels and an independently audited experimental ledger (`v1.11`–`v1.36`, `161` finished campaigns, `0` pending).

> [!IMPORTANT]
> **Research Status & Honest Claim Governance**
> - `is_general_model = false` | `public_beat_claim = false`
> - IMM achieves reproducible, scaffold-free improvements on controlled `Core_88k` algebraic/contextual state-tracking (`J2` = `35.02% ± 2.96%` across `n = 10` seeds) and achieves `~192x` CUDA autograd training speedup (`T = 32,768` tokens, `allow_tf32 = False`) with `7.3x` lower VRAM than eager PyTorch and lower training VRAM than `CausalTF-RoPE-Fair`.
> - However, **multi-scale (`250k -> 10M`) external `StateBench` / `BABILong` (`0k -> 32k`) scaling laws are NOT yet established**, and `StateBench` neural arms remain below the zero-parameter `0p-LastMention` baseline (`27.25%`).
> - Negative diagnostic and scaling-control campaigns (`v1.22`–`v1.36`) are intentionally preserved openly—rather than buried—as full writeups in [`docs/`](docs/) and open unmerged diagnostic control PRs (`#142`–`#170`).

---

## Verified Headline Benchmarks

All numbers below come directly from the tidy dataset in [`results/imm_summary_metrics.csv`](results/imm_summary_metrics.csv) and [`results/imm_kernel_telemetry.csv`](results/imm_kernel_telemetry.csv), audited by independent pre-pool and post-pool verifier scripts (`docs/verification/VERIFY_V1_*.md`).

### 1. Core Algebraic & Contextual State-Tracking (`v1.21:1`, `Core_88k`, `n = 10` Seeds)

| Model Variant | Active Params | `test_composite` Accuracy (Mean ± SD) | Source |
|---|---:|---:|---|
| `J2` (Cayley-Schur + Congruent Precision Decay, `n_iters=1`) | `88,317` | **35.02% ± 2.96%** | [`VERIFY_V1_21.md`](docs/verification/VERIFY_V1_21.md) |
| `J0` (Standing Control) | — | 33.94% ± 3.14% | [`VERIFY_V1_21.md`](docs/verification/VERIFY_V1_21.md) |
| `J3` | `88,354` | 33.68% ± 3.44% | [`VERIFY_V1_21.md`](docs/verification/VERIFY_V1_21.md) |
| `J1` | `88,317` | 32.38% ± 2.88% | [`VERIFY_V1_21.md`](docs/verification/VERIFY_V1_21.md) |

### 2. External `BABILong` (`0k -> 32k`) & `StateBench` (`~250k`, `n = 6` Seeds)

| Campaign | Benchmark / Split | `IMM` Variant | `CausalTF-RoPE-Fair` | `GatedDeltaNet-Fair` | `0p-LastMention` |
|---|---|---:|---:|---:|---:|
| `v1.20` | `babilong` / `0k` | **39.22% ± 5.54%** (`IMM-BilinearZeroScaffold`) | 36.17% ± 1.74% | 37.56% ± 3.69% | 34.67% |
| `v1.20` | `babilong` / `4k` | 29.11% ± 7.82% (`IMM-BilinearZeroScaffold`) | 26.72% ± 1.58% | **33.89% ± 5.71%** | 30.67% |
| `v1.20` | `babilong` / `32k` | 20.56% ± 1.83% (`IMM-BilinearZeroScaffold`) | 19.39% ± 1.97% | **22.94% ± 5.98%** | 25.33% |
| `v1.21:2` | `babilong` / `0k` | **39.11% ± 4.98%** (`IMM-Snap-v121`) | 37.61% ± 2.82% | 36.50% ± 5.72% | 34.67% |
| `v1.21:2` | `babilong` / `4k` | 27.61% ± 7.21% (`IMM-Snap-v121`) | 24.50% ± 2.17% | **28.83% ± 9.38%** | 30.67% |
| `v1.21:2` | `babilong` / `32k` | **19.72% ± 5.83%** (`IMM-Snap-v121`) | 19.83% ± 3.16% | 19.56% ± 4.64% | 25.33% |
| `v1.21:2` | `statebench` / `test_1x` | **21.04% ± 2.21%** (`IMM-Snap-v121`) | 20.38% ± 1.87% | 19.96% ± 2.14% | **27.25%** |

### 3. Strict IEEE FP32 CUDA Autograd Training Telemetry (`v1.20:2`, `allow_tf32 = False`, `RTX 5070`)

| Configuration (`T_tokens`, `B`) | Variant | Latency (ms) | Peak VRAM (MiB) | Speedup vs Eager |
|---|---|---:|---:|---:|
| `T = 4,096` (`B = 8`) | `IMM-BilinearZeroScaffold_cuda` | **172.37** | **185.25** | **150.87x** |
| `T = 4,096` (`B = 8`) | `IMM-BilinearZeroScaffold_eager` | 26,006.29 | 1,052.37 | 1.00x |
| `T = 4,096` (`B = 8`) | `GatedDeltaNet-Fair` (PyTorch) | 2,901.56 | 274.33 | — |
| `T = 32,768` (`B = 2`) | `IMM-BilinearZeroScaffold_cuda` | **1,285.48** | **334.80** | **192.14x** |
| `T = 32,768` (`B = 2`) | `IMM-BilinearZeroScaffold_eager` | 246,996.02 | 2,433.96 | 1.00x |
| `T = 32,768` (`B = 2`) | `CausalTF-RoPE-Fair` | 121.53 | 355.35 | — |

---

## Verified Scientific Atlas (Interactive Quarto R Site)

The standalone [`atlas/`](atlas/) directory houses the interactive **IMM Verified Scientific Atlas**, built with Quarto, R (`tidyverse`, `plotly`, `crosstalk`, `htmltools`), and sanitized verified datasets in [`atlas/data/`](atlas/data/):

- **Entry & Navigation:** [`atlas/index.qmd`](atlas/index.qmd) (cross-version timeline, Crosstalk explorer, and 5-era architectural lineage map) and [`atlas/glossary.qmd`](atlas/glossary.qmd) (27 complex terms with physical metaphors and primary citations).
- **4-Tier Verified Outcome Rating Scale:** All 37 Atlas campaigns passed independent audit integrity checks (`0` leaks, deterministic seeds) and are rated strictly by recorded pre-registered verification gate ratios (`gates_passed / gates_total`, preserving `raw_audit_status`):
  - **`Pass` (`100%`)** — all verification gates cleared; **`Positive` (`> 60%` & `< 100%`)** — verified gains/mechanisms carried forward despite partial gate stops;
  - **`Negative` (`> 0%` & `<= 60%`)** — informative diagnostic control / partial falsification (exact `60%` included here); **`Fail` (`0%`)** — clean hard refutation of the tested hypothesis.
- **Pre-rendered Output:** Open `atlas/_site/index.html` in any browser once rendered.
- **Rebuild from Source (CPU-only):**

```bash
cd atlas
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 nice -n 10 /usr/lib/rstudio/resources/app/bin/quarto/bin/quarto render
```

---

## Repository Layout

- [`results/`](results/) — Clean, R/tidyverse-ready experimental CSV dataset (`imm_summary_metrics.csv`, `imm_seed_runs.csv`, `imm_kernel_telemetry.csv`, `imm_training_dynamics.csv`, `imm_failure_forensics.csv`), schema guide ([`results/README.md`](results/README.md)), and deterministic parser ([`results/build_results.py`](results/build_results.py)).
- [`docs/experiment-ledger.md`](docs/experiment-ledger.md) & [`docs/experiment-ledger.json`](docs/experiment-ledger.json) — Complete machine- and human-readable audit catalog covering `161` campaigns (`v1.11`–`v1.36`, `0` pending).
- [`docs/`](docs/) — Technical research atlases (`v1.11`–`v1.36`) documenting both verified advances (`v1.11`–`v1.21`) and negative scaling/kernel-dynamics controls (`v1.22`–`v1.36`, plus the `v1.34` Stage-0/1 intercept in the ledger), plus [`docs/INDEX.md`](docs/INDEX.md).
- [`docs/verification/`](docs/verification/) & `python/verify_v1_*.py` — Independent pre-pool and post-pool verifier scripts and signed audit reports (`VERIFY_*.md`).
- [`docs/archive/`](docs/archive/) — Archived early-phase exploratory notes, `PHASE*`, and `RESULTS*` writeups.
- [`python/imm_kernels/`](python/imm_kernels/) — Persistent IEEE FP32 CUDA C++ / NVRTC forward and segment-checkpointed backward kernels (`persistent_cabinet_cuda.py`, `persistent_cabinet_autograd_cuda.py`, `persistent_cabinet_snap_cuda.py`, `gated_deltanet_autograd_cuda.py`).
- [`python/imm_v1_11_1_stress/`](python/imm_v1_11_1_stress/) through [`python/imm_v1_21_snap/`](python/imm_v1_21_snap/) — Verified core, external benchmark, and CUDA kernel campaign packages.
- `public/data/` — Raw JSON audit and per-seed experiment outputs harvested by `results/build_results.py`.

---

## Quickstart

### Python Environment & Dataset Rebuild

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r python/requirements.txt

# Deterministic runtime invariants used across all campaigns
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export TRITON_DEFAULT_FP_FUSION=1
export PYTHONHASHSEED=0

# Rebuild all 5 CSV tables from tracked public/data & docs artifacts
python results/build_results.py
```

If running standalone verifier scripts that reference local checkpoints or external datasets, set `IMM_SCRATCH_DIR` to your scratch directory (defaults to `<repo>/scratch`).

---

## Adversarial 4-Phase Governance & Diagnostic PRs

Every campaign from `v1.11` onward is governed by a 4-phase separation of powers (`Worker L` ledger/git lock, `Worker B` CUDA kernel builder, `Worker A` benchmark runner, `Worker V` independent pre-pool & post-pool auditor) with zero runtime scaffolds (`clamp`, `round`, `masked_fill`, `logdet`, `detach` banned in model/kernel math) and exact deterministic repeat verification (`ddof = 1` sample SD, exact two-sided Wilcoxon tests).

The diagnostic campaigns from `v1.22` through `v1.36` (multi-scale `10M` scaling attempts, ringless decay, Lie homotopy, single-kernel Fire-Marshal clicker designs, and Dual-Speed `L0`/`L1` scaling controls) triggered hard Stage-0/1 stop gates or spec-audit intercepts and are preserved unmerged on GitHub as open diagnostic control PRs (`#142`–`#170`), while their verified writeups (`v1.22`–`v1.36`) and validated CSV telemetry (`v1.02_repaired`–`v1.36:0`) are included in `docs/` and `results/`.

### `v1.31`–`v1.36` Diagnostic Summary (`is_general_model = false`, `public_beat_claim = false`)

- **`v1.31`–`v1.33` (`STAGE0_HARD_STOP`, `ARCHITECTURAL_HARD_STOP`):** Separating Layer 0 (`fast_working`) and Layer 1 (`slow_archival`) in `v1.31` initially reduced `Probe 2` $\mu$P spread (`14.78% -> 6.53%`), but left `L1` starved (`a_dist_L1 = 0.0065`, `a_diff_L1 = 0.0851`). Adding `L0` skip-drop (`0.35`) + `L1_aux = 0.20` (`v1.32`) lifted `4B_S250k = 0.8359` and `5b val_short = 0.5133`, yet saturated `L1` onto distractors (`a_dist_L1 = 0.9863`) and failed `C3` $\mu$P (`15.26% >= 12.0%`). Closing the `2x2` matrix in `v1.33` with around-`L1` bypass drop (`50%`) + `L1_aux = 0.0` reached `5b val_short = 0.5367` (`a_dist_stack = 0.0484`, `a_diff_stack = +0.3974`, `0` wiring bugs), yet left `L1` starved (`a_fact_L1 = 0.1086`, `a_diff_L1 = +0.0979`) and failed `C3` $\mu$P (`16.35%` / `12.12%`).
- **`v1.34` (`STAGE1_ABORTED_SPEC_AUDIT_INTERCEPT` -> `v1.35`):** Introducing an `L0` short-term fade (`tau = 48`) with exact `C3` $\mu$P fixed width spread to **`<= 5.80%`** (`< 12.0%`, `0` saturated heads) and awakened `L1` selectively on `5b S_250k` BABILong (`DualSpeed val_short = 0.5083`, **`a_fact_L1 = 0.403`**, **`a_dist_L1 = 0.043`**, `a_diff_L1 = 0.360`), while `4A` (`0.3750`), `4B Core_88k` (`0.2031`), and `5a Core_88k` (`0.2998 < 0.345`) failed; Stage-1 micro-pools were cleanly intercepted and aborted before `Worker V` audit (excluded from `results/`), handing off to `v1.35`.
- **`v1.35` (`VERIFIED_CLEAN`, `spec_diff_violations = 0`, `ARCHITECTURAL_HARD_STOP` / `STAGE0_HARD_STOP`):** Replacing quadratic key-write with linear-$O(g)$ `eta_k = (1.02 * g) / (g + 0.02)` (`err = 3.23e-08`) collapsed `Probe 5b` `err_unwritten_or_evicted_frac` (`0.7661 -> 0.0000` `DualSpeed` / `0.0203` `Standard`), preserved `C3` $\mu$P spreads (`10.74%` / `10.10% <= 12.0%`), cleared `RTX 3060 L_4M 32k` (`138.79 / 43.19 ms/q`), lifted `DualSpeed L1` (`a_fact_L1 = 0.4642`, `a_dist_L1 = 0.0553`, `a_diff_L1 = +0.4089`, `val_short = 0.5033`), and gave `IMM-Standard` a clean `Probe 5b PASS` (`0.5067`, `a_diff_L1 = +0.2318`, `dead = 0.000`); however, `DualSpeed` `corpus_dead_slots_frac = 0.1875 > 0.125`, `XL_10M init_a_0_L0_minus_L1 = 0.0457 < 0.05`, `4A = 0.3672`, `4B = 0.2070 / 0.8164`, and `5a = 0.2341 / 0.2227` enforced `STAGE0_HARD_STOP` (see [`docs/v1.35-linear-key-fade-10m-scaling-atlas.md`](docs/v1.35-linear-key-fade-10m-scaling-atlas.md) and [`VERIFY_V1_35_STAGE0.md`](docs/verification/VERIFY_V1_35_STAGE0.md)).
- **`v1.36` (`VERIFIED_CLEAN`, `spec_diff_violations = 0`, `ARCHITECTURAL_HARD_STOP` / `STAGE0_HARD_STOP`):** Lossless `2,004 B`/head SPD8 upper-triangular packing (`pack/unpack = 0.0`, `o1_byte_diff = 0`), 4D `v0_seq` contraction (`diff = 4.77e-7`, VRAM `176.2 -> 50.5 MB`), and `DualSpeed_L0` VIP shielding (`b_open = 0.75`, `gamma_vip = 1.50` frozen) passed `Probes 1A, 1B, 2` (`XL_10M a0_gap = 0.0877 >= 0.05`, `C3` spreads `9.86%` / `10.10%`), `3` (`RTX 3060 145.52 / 46.75 ms/q`), and `4A` (`0.9531 >= 0.95`), plus `4B S_250k` (`0.8359 >= 0.80`); on `Probe 5b`, `DualSpeed` lifted `val_short = 0.5317` (`a_diff_L1 = +0.2486`, `err_unwritten = 0.0107`) and lowered dead slots (`0.1875 -> 0.15625`), while `IMM-Standard` passed `Probe 5b` (`0.5017`, `dead = 0.0`, `a_diff_L1 = +0.2881`); however, `DualSpeed corpus_dead_slots_frac = 0.15625 > 0.125`, `4B Core_88k = 0.2305`, and `5a Core_88k = 0.2168 / 0.2281 < 0.345` enforced `STAGE0_HARD_STOP` with Stages 1 & 2 skipped (see [`docs/v1.36-dualspeed-2004b-10m-scaling-atlas.md`](docs/v1.36-dualspeed-2004b-10m-scaling-atlas.md) and [`VERIFY_V1_36_STAGE0.md`](docs/verification/VERIFY_V1_36_STAGE0.md)).

---

## License

Released under the [MIT License](LICENSE) (`Copyright (c) 2026 Brandon Dean`).
