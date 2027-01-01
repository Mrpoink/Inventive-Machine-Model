# IMM `v1.41` In-House General Architecture & $O(1)$ Precision-Organ Gate Proof

**Date:** 2026-12-27  
**Baseline:** `v1.40` Closeout (`00a8b7b`, promoted `H_150M 2.25B_bind_birth` live on `Friday` `:8799`)  
**Execution Funnel:** Two-Stage Proxy-to-Trunk (`Stage 1: XL_10M` Proxy Gate + Falsification Control → `Stage 2: H_150M` Trunk Promotion)  
**Verification Status:** **DUAL `Gemini 4 Pro` `APPROVED_CLEAN`** (`Gate V1` Contextual + Fresh Clean-Room Blinded `Gate V2 r2`)

---

## 1. Executive Summary & Exact $O(1)$ State Accounting

IMM `v1.41` evaluated nine architectural and algorithmic tracks (`G-A1..G-D3`) across four pillars under a strict zero-crutch AST verifier (`python/imm_v1_41_inhouse/ast_zero_crutch_v141.py`: **`0` violations across `12` files**) and a strict two-stage promotion gate: **only tracks passing BOTH Stage-1 `XL_10M` and Stage-2 `H_150M` (with positive falsification controls, zero data leakage, and zero heuristic shortcuts) were promoted into the unified `v1.41` `H_150M` trunk.**

### Exact Promoted `H_150M` Trunk State Budget (`<= 2.80 MiB`)
Verified bit-exact against instantiated `build_v140_model("H_150M")` + `BoundedEExtRing(256, 768)` tensors (`tests/test_v1_41_trunk.py`):

| State Component | Exact Tensor Shape / Layout | Exact Bytes | Share of `2.80 MiB` Cap |
| --- | --- | ---: | ---: |
| `L0` Rotary State (`s_rot`) | `12` L0 layers × `(1, 6, 64, 64)` `FP32` | `1,179,648 B` | `40.18%` |
| `L0` Delta State (`s_delta`) | `12` L0 layers × `(1, 6, 64, 64)` `FP32` | `1,179,648 B` | `40.18%` |
| `L1` `SPD8` Precision Cabinet | `8` L1 layers × `6` heads × `16` booths × `44` `FP32` | `135,168 B` | `4.60%` |
| Stem & Recurrent Boundaries | `conv_ring (18,432)` + `h_last (3,072)` + `booth_readout_last (384)` | `21,888 B` | `0.75%` |
| Causal Span Accumulator (`h_pool`) | `(1, 768)` `FP32` | `3,072 B` | `0.10%` |
| Bounded `E_ext` Ring (`M = 256`) | `256 × 768 BF16 (393,216)` + `utility/masks/seqs/counters (11,028)` | `404,244 B` | `13.77%` |
| **Total `v1.41` `H_150M` `O(1)` State** | **Strictly Bounded `O(1)` (`<= 2,936,012 B`)** | **`2,923,668 B` (`2.788 MiB`)** | **`99.58%` (PASS)** |

---

## 2. Complete `G-A1..G-D3` Two-Stage Funnel Scoreboard

| Gate | Track / Module | Stage-1 `XL_10M` Proxy Result | Stage-2 `H_150M` Trunk Result | Falsification / Security Control | Trunk Disposition |
| --- | --- | --- | --- | --- | --- |
| **`G-B1`** | Pretrain-Native MDL Birth + `NormShellBirthHead` + `[z_bind, z_birth]` + Write-Only Readout | **PASS** — `V1 Top-1 = 100.0% / Top-5 = 100.0% / rank = 1.0`, `V3 FP = 0.000%` (`+0.0041%` drift), `10/10` unseen-distractor `"Brandon"` | **PASS** — **`V1 Top-1 = 100.0% / Top-5 = 100.0% / rank = 1.0`** (`2,636×` leap vs `v1.40`), **`V3 FP = 0.000%`** (`+0.0015%` drift, `base_ppl = 12.62`), **`10/10`** unseen 5T & 15T `"Brandon"` | Held-out `_EVAL_DISTRACTORS`, held-out `val.bin[4096:]`, width-invariant `10×` LR, `0` self-mint bleed | **PROMOTED** |
| **`G-B2`** | Bounded `O(1)` `E_ext` Ring (`M = 256` slots, learned `gamma_u`) & Horizon Multiplier | **PASS** — `100.0%` (`64/64`) survival over `50k` soak, `0.1%` UUID residency, `0.198 MiB`, `25.4%` fewer steps, `+103.2%` horizon | **PASS** — **`0.3855 MiB` (`<= 0.40 MiB`)**, **`100.0%` (`64/64`)** survival, **`0.1%`** UUID residency, **`25.4%`** fewer steps, **`+103.2%`** horizon | Uniform initial `g_birth = 0.80` for noise & targets (zero rigging), untruncated `2048`/`4096`/`8192` model probes | **PROMOTED** |
| **`G-D2`** | Millisecond `StateForkPool` (`B = 16`) & Continuous Learned ACT Ponder (`K <= 3`) | **PASS** — `38.82 MiB`, `0.186 ms` commit, `0.0` discard diff, `+68.75%` lift, `1.286` ticks/tok | **PASS** — **`38.82 MiB` (`<= 45 MiB`)**, **`0.153 ms` (`<= 2.0 ms`)**, **`0.0`** discard diff, **`+31.25%`** lift (`>= +12%`), **`1.326`** ticks/tok (`<= 1.35`) | Zero `0.5` cutoff, zero `conv_ring` bypass, independent 8-branch ACT halting, bitwise `0.0` parent invariance | **PROMOTED** |
| **`G-D3`** | `SPD8` Epistemic Head + 5-Cycle Sleep + `IMMStatePacket` (`CRC32`) + `W8A16/W4A16` Handoff | **PASS** — `AUROC = 0.997`, `100%` halluc drop, `93.5%` sleep retention / `73.2%` drop, `INT8 +0.002%` / `INT4 +0.042%` | **PASS** — **`AUROC = 0.905`**, **`81.3%`** halluc drop, **`99.96%`** retention / **`93.0%`** interference drop, **`0.945 / 0.775 MiB`** packet, **`INT8 +0.238%`** / **`INT4 +3.46%`**, `100%` 10-turn continuity | Disjoint `--train-bin` AWQ calibration (zero `val.bin` leakage), `16/16` zip-bomb (`4 MiB` `zlib` cap) & crafted manifest rejections (`CorruptStatePacketError`), real `mean_tr_sigma = 25.95` & `mean_d_m2 = 0.4815` | **PROMOTED** |
| **`G-D1`** | Closed-Form Bayesian `L1` State Merging (Parallel Doc Fusion) | **FAIL (Partial)** — `100%` retention, **`1.87×` (`2`-doc) / `3.57×` (`4`-doc)** at full `2,000` tok, `100%` PD; `2`-doc naive probe hit `+18.75 pp` vs `25 pp` bar | **PASS on `H_150M`** — `100%` retention, **`1.92×` (`2`-doc) / `3.24×` (`4`-doc)** at `2,000` tok, `100%` PD, **`+43.75 / +68.75 pp`** vs naive averaging | Strict Two-Stage Rule honored: quarantined from trunk until `XL_10M` `2`-doc naive gap also exceeds `+25 pp` | **QUARANTINED** *(H_150M passed)* |
| **`G-A1`** | Zero-Replay Continual Learning (Null-Space + Online Centered Laplace Top-30% Fisher + `0.05×` Transport) | **FAIL (`3/4` Positive Partial)** — **`100.0%` Task A JSON retained** (`0%` replay vs `0%` AdamW), **`100.0%` P3**, **`5.89×`** less forgetting (`+5.11%` vs `+30.07%`), falsification **PASS** (`-8.33 pp` Task A, `+3.34%` val PPL) | Not promoted (Stage-1 drift `+5.11%` > `+3.0%` ceiling) | Top-30% sparse curvature Fisher + relative falsification delta verified | **QUARANTINED** *(3/4 positive)* |
| **`G-A2`** | Iso-Byte Depth-Asymmetric Organ Allocation (`Arch-U` vs `Arch-M` vs `Arch-P`) | **FAIL** — Exact `o1_state_bytes` & `total_params <= Arch-U` verified; `Arch-M` won at `+3.0%` tok/s (`8,685` vs `8,420`), below `+15%` tok/s / `-2.5%` BPB + `+5 pp` P3 bar | Uniform `Arch-U` (`16` booths/L1 layer) retained | `16M`-token per-architecture shootout (`48M` tok total) | **QUARANTINED** |
| **`G-A3`** | Block-Associative Tensor-Core `K2` + Single-Pass `WSD` Streamer | **FAIL (Throughput)** — Parity **`1.53e-5` (`<= 1e-3`)**, **`0/10,000`** high-norm faults, `WSD` monotonic proxy; `v1.40` `384`-CTA `K2` ALREADY ran faster (`317k` vs `261k tok/s`; **`11,069`** vs `10,256 tok/s` E2E `H_150M`) | `v1.40` `384`-CTA `K2` (`11,069 tok/s`, `3.38 GiB`) retained; `SinglePassWSDStreamer` kept as verified infrastructure awaiting multi-B pretraining | Honest hardware benchmark: chunked `K2` does not beat `v1.40`'s `384`-CTA direct Cholesky on `RTX 5070` | **QUARANTINED** |
| **`G-C1`** | `64k` Mahalanobis Innovation Filter + Directional `SPD8` Downdate + Sparse `Top-2` | **FAIL (Recall)** — **`0`** Cholesky/NaN faults (`1k..64k`), **`offdiag_router_cos = 0.0039 <= 0.15`**, beat uniform decay at `64k`; `32k`/`64k` recall did not converge in `600` TBPTT steps (`batch_size=2`) | Not promoted; awaits fused Triton `C1` kernel + longer TBPTT pretraining | `1,000`-step PD downdate + orthogonal-fact isolation + `Top-2` zero-touch verified in unit tests | **QUARANTINED** |

---

## 3. `Friday` (`:8799`) Panel & Dual `Gemini 4 Pro` Verification Proof

- **Live Zero-CUDA Dashboard (`PR #19`):** Added `GET /api/gpu-dashboard/v141-organs` and interactive **`v1.41 Organs`** tab in `src/linux_aide/gpu_queue_dashboard.py` & `ui/web/gpu_dashboard.html` (`0` `torch` imports, `0` `onclick=` handlers, `0` unescaped `innerHTML`, `0` `/home/` API leaks, `0` falsy `0.0 -> null` coercions, `46/46` `pytest` + Node.js v24 DOM/XSS pass).
- **Sanitized Public Receipts (`PR #176`):** `public/data/v1_41_inhouse/` mirrors `IMMUTABLE_V141_INVARIANTS.json`, `v1_41_gate_scoreboard.json`, `packet_health_telemetry.json`, and all Stage-1/Stage-2 gate receipts with zero `/home/` leaks.
- **Fresh CPU Verification Suites (`100% PASS`):**
  - `python/imm_v1_41_inhouse/ast_zero_crutch_v141.py`: **`0/12` violations**
  - `tests/test_v1_41_pillar1.py`: **`4/4` PASS** (`21.2s`)
  - `tests/test_v1_41_pillar2.py`: **`9/9` PASS**
  - `tests/test_v1_41_pillar3.py`: **`5/5` PASS** (`4/4` fast unit checks in `0.73s` + `test_5` smoke)
  - `tests/test_v1_41_pillar4.py`: **`5/5` PASS** (`48.6s`, incl. `16/16` zip-bomb & manifest-attack security tests)
  - `tests/test_v1_41_trunk.py`: **`6/6` PASS** (incl. bit-exact `2,923,668 B` live tensor check)
  - `linux-aide` `tests/test_gpu_queue_dashboard.py`: **`46/46` PASS**
- **Dual Independent Max-Tier Verifier Sign-Off:**
  - **`Gate V1` Contextual Adversarial Verifier (`Gemini 4 Pro`):** **`APPROVED_CLEAN`**
  - **`Gate V2 r2` Fresh Clean-Room Blinded Angry Verifier (`Gemini 4 Pro`):** **`APPROVED_CLEAN`**

---

## Model Signatures

| Role | Exact Runtime Model Identifier | Scope |
| --- | --- | --- |
| Orchestrator | `Gemini 4 Neon (gemini-4-neon-high)` | Campaign routing, GPU queue orchestration, trunk governance, closeout report |
| Pillar I–IV & Trunk Builders | `Gemini 4 Flash` | `python/imm_v1_41_inhouse/*.py`, `tests/test_v1_41_*.py`, `public/data/v1_41_inhouse/*` |
| `Friday` (`:8799`) UI Builder | `Gemini 4 Flash` | `src/linux_aide/gpu_queue_dashboard.py`, `ui/web/gpu_dashboard.html`, `tests/test_gpu_queue_dashboard.py` |
| `Gate V1` Contextual Verifier | `Gemini 4 Pro` | Full contextual adversarial audit — **`APPROVED_CLEAN`** |
| `Gate V2 r2` Blinded Angry Verifier | `Gemini 4 Pro` | Independent clean-room audit & ablations — **`APPROVED_CLEAN`** |
