# Inventive Machine Model (IMM)

Constant-memory $O(1)$ Lie-group and precision-tracked (`SPD8`) recurrent memory architecture, paired with deterministic strict IEEE FP32 CUDA forward/backward kernels and an independently audited experimental ledger (`v1.11`–`v1.38`, `165` finished campaigns, `0` pending).

> [!IMPORTANT]
> **Research Status & Honest Claim Governance**
> - `is_general_model = false` | `public_beat_claim = false` (full `XL_10M` Stage-E rival runs in progress; `code_pass@1 = 0.0%` across all 3 arms at `1M–30M` scale)
> - **Verified Pure-IMM Language Modeling (`v1.38` Stage E, `16,384`-BPE General Mixture, `M_1M`, `12/12` Complete):** At matched `1.0M` non-embedding parameters (`20M` zero-contamination tokens, `3` seeds + bit-exact `0.0` repeats across all 3 arms), pure from-scratch $O(1)$-state **`IMM-PureLM` (`40,276 B` state)** outperforms both `CausalTF-RoPE-Fair-LM` and `GatedDeltaNet-Fair-LM` by **`-22.4%` to `-34.1%` lower perplexity across every held-out domain** (`val_mixed` `185.66` vs `252.04` / `255.29`; `test_math` `54.73` vs `83.01` / `86.73`; `test_chat` `95.69` vs `140.19` / `144.51`) and ranks **#1** on zero-shot **`PIQA` (`52.85%`)**, **`ARC-Easy` (`28.93%`)**, and **`LAMBADA` (`2.10x` lower final-token PPL)**.
> - **Verified `10x` Scale Trajectory (`v1.38` Stage E `XL_10M IMM-PureLM`, `200M` Tokens, `83,624 B` $O(1)$ State):** Drops `val_mixed` PPL to **`65.55`** (`-64.7%`), `test_code` to **`24.21`**, `test_math` to **`13.21`**, lifts `BLiMP` to **`64.80%`**, `PIQA` to **`56.47%`**, `LAMBADA` EM **`22.7x`** (`3.98%`), and reaches **`1.000` AUROC** on `SPD8` selective abstention (`XL_10M` `GDN` / `CausalTF` comparative runs currently queued).
> - **Verified Long-Context & Core Benchmarks:** On `v1.37.1` (`55/55` `N = 10` `250k -> 10M` `BABILong`), pre-registered `IMM-DualSpeed` was falsified, while homogeneous `IMM-Standard` (`1M`) reached **`40.70%` composite / `33.63%` `16k` / `30.17%` `32k`** (exceeding `0p-LastMention` `25.33%` and `10M` `GDN`). On `v1.21:1` `Core_88k`, `J2` achieved `35.02% ± 2.96%` (`n = 10`).
> - Negative diagnostic and scaling-control campaigns (`v1.22`–`v1.37`) are intentionally preserved openly—rather than buried—as full writeups in [`docs/`](docs/) and open unmerged PRs (`#142`–`#176`).

---

## Verified Headline Benchmarks

All numbers below trace directly to [`results/imm_summary_metrics.csv`](results/imm_summary_metrics.csv), [`results/imm_kernel_telemetry.csv`](results/imm_kernel_telemetry.csv), and tracked artifacts in `public/data/`, audited by independent verifiers (`docs/verification/VERIFY_*.md`).

### 1. Stage E General-Mixture Language Modeling (`v1.38`, `16,384`-BPE, Zero Contamination)

`M_1M` (`20M` tokens, `3` seeds `s101..s103` + bit-exact `0.000000` `s101_repeat` across all 3 arms) & `XL_10M` `IMM-PureLM` (`200M` tokens, `s101`; `XL_10M` rivals queued). Source: [`V1_38_STAGE_E_AND_D5_V3_PROGRESS_ATLAS.md`](docs/V1_38_STAGE_E_AND_D5_V3_PROGRESS_ATLAS.md) & [`stage_e_and_d5_v3_progress_snapshot.json`](public/data/v1_38_stage_e/stage_e_and_d5_v3_progress_snapshot.json).

| Metric | `M_1M` `IMM-PureLM` (`40,276 B` $O(1)$) | `M_1M` `GatedDeltaNet-Fair-LM` (`40,960 B` $O(1)$) | `M_1M` `CausalTF-RoPE-Fair-LM` ($O(T)$ KV) | **`XL_10M` `IMM-PureLM` (`200M` tok, `83.6 KB` $O(1)$)** |
|---|---:|---:|---:|---:|
| **`val_mixed` PPL** $\downarrow$ | **185.66 ± 1.36** | 255.29 ± 3.35 | 252.04 ± 2.62 | **65.55** |
| **`test_web_edu` PPL** $\downarrow$ | **179.76 ± 1.73** | 246.41 ± 1.63 | 243.70 ± 2.57 | **62.85** |
| **`test_code` PPL** $\downarrow$ | **88.56 ± 1.26** | 121.42 ± 0.22 | 114.13 ± 4.41 | **24.21** |
| **`test_math` PPL** $\downarrow$ | **54.73 ± 1.36** | 86.73 ± 0.87 | 83.01 ± 4.89 | **13.21** |
| **`test_chat` PPL** $\downarrow$ | **95.69 ± 0.61** | 144.51 ± 1.65 | 140.19 ± 2.95 | **25.60** |
| **`BLiMP` Macro Acc (`67k` pairs)** $\uparrow$ | 59.05% ± 0.75% | **59.40% ± 0.61%** | 57.81% ± 0.78% | **64.80%** |
| **`PIQA` Acc Norm (`1,838` ex)** $\uparrow$ | **52.85% ± 0.19%** | 51.76% ± 0.79% | 51.85% ± 0.66% | **56.47%** (`57.45%` tok) |
| **`ARC-Easy` Acc Norm (`2,376` ex)** $\uparrow$ | **28.93% ± 0.61%** | 26.96% ± 0.21% | 28.04% ± 0.23% | **30.60%** |
| **`LAMBADA` Final-Token PPL** $\downarrow$ | **932.3 ± 20.9** | 2,405.5 ± 48.4 | 1,954.0 ± 247.1 | **89.99** (`3.98%` EM) |
| **`SPD8` `trace(Sigma)` Abstention AUROC** $\uparrow$ | **0.938 ± 0.063** | — | — | **1.000** |
| **`s101_repeat` Max Abs Diff** | **0.000000** | **0.000000** | **0.000000** | — |

### 2. `v1.38` Stage-C (`60/60`), Stage-D (`10/10`) & `D5_v3` Fair Code-SFT (`XXL_30M`)

- **Stage C (`60/60`, `250k -> 30M`, `0.0` bit-exact repeats, `o1_byte_diff = 0`) & Stage D (`10/10`, `strict_load = True`):** Verified bit-exact `0.0` cross-session persistence (`D4a`), `L0`-wipe consolidation into `L1` (`D4_v2`), kinematic velocity graft gains (`D1_v2`), and `SPD8` precision-tracked abstention (`D6`) in [`V1_38_STAGE_C_AND_D_FINAL_ATLAS.md`](docs/V1_38_STAGE_C_AND_D_FINAL_ATLAS.md).
- **`D5_v3` Multi-Epoch Code-SFT (`XXL_30M s101`, `max_gen = 320`, unfiltered `N = 64`, `<= 15%` forgetting):** At `3,072` steps (`15.55` epochs), `IMM-PureLM` achieved **`65.6%` AST / `100.0%` `P3` long-context AST** (`+6.45%` forgetting; 3-seed mean `53.1%` AST, peaking at `89.1%` on `s102`) vs `GatedDeltaNet` `48.4%` (`60.9%` at `1,536` st) vs `CausalTF-RoPE` `14.1%` (`20.3%` at `1,536` st). Functional `code_pass@1` remains `0.0%` across all 3 arms.

### 3. Core State-Tracking (`v1.21:1`, `Core_88k`) & `BABILong` (`v1.20`–`v1.37.1`)

| Campaign | Benchmark / Split | `IMM` Variant | `CausalTF-RoPE-Fair` | `GatedDeltaNet-Fair` | `0p-LastMention` |
|---|---|---:|---:|---:|---:|
| `v1.21:1` | `Core_88k` / `test_composite` (`n = 10`) | **35.02% ± 2.96%** (`J2`, `88,317` params) | — | — | — |
| `v1.21:2` | `statebench` / `test_1x` (`~250k`, `n = 6`) | 21.04% ± 2.21% (`IMM-Snap-v121`) | 20.38% ± 1.87% | 19.96% ± 2.14% | **27.25%** |
| `v1.21:2` | `babilong` / `0k` (`~250k`, `n = 6`) | **39.11% ± 4.98%** (`IMM-Snap-v121`) | 37.61% ± 2.82% | 36.50% ± 5.72% | 34.67% |
| `v1.37.1` | `babilong` / `composite` (`M_1M`, `n = 10`) | **40.70%** (`IMM-Standard`; primary `DualSpeed` falsified) | — | *(see atlas)* | — |
| `v1.37.1` | `babilong` / `16k` & `32k` (`M_1M`, `n = 10`) | **33.63% (`16k`) / 30.17% (`32k`)** (`IMM-Standard`) | — | *(below `1M` IMM)* | 25.33% (`32k`) |

### 4. Strict IEEE FP32 CUDA Autograd & Fused 4-Bank Kernel Telemetry (`allow_tf32 = False`)

| Configuration (`T_tokens`, `B`) | Variant | Latency (ms) | Peak VRAM (MiB) | Speedup / State |
|---|---|---:|---:|---:|
| `T = 4,096` (`B = 8`, `RTX 5070`) | `IMM-BilinearZeroScaffold_cuda` (`v1.20:2`) | **172.37** | **185.25** | **150.87x** vs eager |
| `T = 32,768` (`B = 2`, `RTX 5070`) | `IMM-BilinearZeroScaffold_cuda` (`v1.20:2`) | **1,285.48** | **334.80** | **192.14x** vs eager (`355.35` TF) |
| `T = 32,768` (`B = 1 / 4`, `RTX 3060`) | Fused 4-Bank `2,004 B`/head `SPD8` (`v1.37`) | **128.14 / 41.10 ms/q** | `0` 5D tensors | `2,004 B`/head $O(1)$ (`pack=0.0`) |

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

- [`results/`](results/) — Tidy R/tidyverse-ready experimental CSV dataset (`imm_summary_metrics.csv` [`2,108` rows], `imm_seed_runs.csv`, `imm_kernel_telemetry.csv`, `imm_training_dynamics.csv`, `imm_failure_forensics.csv`), schema guide ([`results/README.md`](results/README.md)), and deterministic parser ([`results/build_results.py`](results/build_results.py)).
- [`docs/experiment-ledger.md`](docs/experiment-ledger.md) & [`docs/experiment-ledger.json`](docs/experiment-ledger.json) — Complete machine- and human-readable audit catalog covering **`165` finished campaigns** (`v1.11`–`v1.38`, `0` pending).
- [`docs/`](docs/) — Technical research atlases (`v1.11`–`v1.38`) documenting verified advances, negative controls (`v1.22`–`v1.37`), `v1.37.1` full `10M` postmortem, and `v1.38` Stage C/D/E atlases, indexed in [`docs/INDEX.md`](docs/INDEX.md).
- [`docs/verification/`](docs/verification/) & `python/verify_v1_*.py` — Independent pre-pool, post-pool, contextual `Gate V1`, and clean-room blinded `Gate V2` verification certificates (`VERIFY_*.md`).
- [`docs/archive/`](docs/archive/) — Archived early-phase exploratory notes, `PHASE*`, and `RESULTS*` writeups.
- [`python/imm_kernels/`](python/imm_kernels/) — Persistent IEEE FP32 CUDA C++ / NVRTC forward and segment-checkpointed backward kernels.
- `public/data/` — Sanitized JSON audit certificates, Wilcoxon supplements, and experimental snapshots backing `README.md`, `docs/`, and `results/`.

---

## Quickstart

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

## Adversarial Separation-of-Powers Governance & Campaign History

Every campaign from `v1.11` onward enforces strict separation of powers between architecture/kernel builders and independent max-tier adversarial verifiers (contextual `Gate V1` + clean-room blinded `Gate V2`), zero runtime scaffolds (`clamp`, `round`, `masked_fill`, `logdet`, `detach` banned in core math), deterministic repeat checks (`0.0` diff), and sample SD (`ddof = 1`).

- **`v1.31`–`v1.37` (`STAGE0_HARD_STOP` / `ARCHITECTURAL_HARD_STOP`, preserved in open PRs `#142`–`#172`):** Iteratively resolved $\mu$P width scaling, linear-$O(g)$ key writes (`eta_k`), lossless `2,004 B`/head `SPD8` upper-triangular packing, and 5D-free fused 4-bank CUDA kernels (`128.1 / 41.1 ms/q` at `32k`), while enforcing hard stops whenever `Core_88k` or strict Stage-0 gates failed.
- **`v1.37.1` (`55/55` Full `10M` `BABILong` Campaign, PR `#173`):** Falsified serial `L0` fade (`IMM-DualSpeed`) at `N = 10` while proving homogeneous `IMM-Standard` (`1M`) reaches `40.70%` composite / `30.17%` `32k` (`> 0p-LastMention` `25.33%`), and revealed fixed-label saturation above `1M` on the `13,650`-example benchmark — motivating the pivot to pure generative token modeling. See [`docs/v1.37.1-full-10m-campaign-postmortem-atlas.md`](docs/v1.37.1-full-10m-campaign-postmortem-atlas.md).
- **`v1.38` Pure-IMM Token-LM (`Precursor` + `Stage C` `60/60` + `Stage D` `10/10` + `Stage E` & `D5_v3`, PRs `#174` & `#176`):** Cleared `P1..P4` lag/rollover probes (`0` grafted models, `0` $O(T)$ attention), completed `60/60` Stage-C scaling + `10/10` Stage-D confirmatory runs, and delivered the `16,384`-BPE Stage-E `M_1M` (`12/12`) 3-arm win and `XL_10M` `200M`-token IMM trajectory. See [`docs/V1_38_STAGE_C_AND_D_FINAL_ATLAS.md`](docs/V1_38_STAGE_C_AND_D_FINAL_ATLAS.md) and [`docs/V1_38_STAGE_E_AND_D5_V3_PROGRESS_ATLAS.md`](docs/V1_38_STAGE_E_AND_D5_V3_PROGRESS_ATLAS.md).

---

## License

Released under the [MIT License](LICENSE) (`Copyright (c) 2026 Brandon Dean`).
