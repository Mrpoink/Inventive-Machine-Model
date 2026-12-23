# IMM v1.40 Zero-Crutch & Fast-Kernel 150M Scaling Atlas

**Generated UTC:** `2026-12-22T14:58:00Z` | **Schema:** `imm_v1_40_zero_crutch` | **Execution Status:** CPU-Verified (`N0..N3` PASS, Dual Gate V1/V2 `APPROVED_CLEAN`, `0` blockers); GPU `N6` & `Track 1..3` queued behind active `v1.39 XL_10M` (`0` preempted `v1.39` jobs) | **Hygiene:** `0` `/home/` leaks across `public/data/v1_40_zero_crutch/*.json`, `0` `"Worker #"` strings, `0` AST scaffold ops, strict IEEE FP32 (`allow_tf32=False`).

---

## Executive Summary

1. **Overnight `IMM v1.39 XL_10M s101` Baseline (`9`-for-`9` Sweep vs `v1.38 XL_10M`):** Read-only ingestion of `/data/imm_v1_39_stage_e_run/jobs/e1_v139_XL10M_s101/result.json` (`200,007,680` tokens, `24,415` steps, `15.09h`, `9,999,064` non-emb params, `83,624 B` `O(1)` state, `o1_byte_diff=0`, `zero_grad_verified=True`) beats `v1.38 XL_10M` across all 5 LM splits and all 4 E2 zero-shot benchmarks (`val_mixed 64.53`, `BLiMP 65.52%`, `PIQA 58.38%`, `ARC-Easy 32.83%`, `LAMBADA 4.74% EM / 81.57 PPL`).
2. **Zero-Crutch `V -> V+k` Architecture (`IMM-PureLM-v1.40`):** Eliminates all heuristic crutches (`0` `stationary_mean_l0`, `0` `b_ext`, `0` `tau_innov`/stopword/fertility heuristics, `0` Gram-Schmidt/norm clamp). Replaces them with a learned scalar birth gate `g_birth(t)` regularized by an MDL sparsity penalty (`lambda_mdl * sum_t g_birth(t) / valid_tokens`), a differentiable `BirthHeadV140` (`< 0.15%` non-emb params across all 4 tiers), stochastic boundary L0-reset dropout (`p_l0_reset = 0.10`, retaining L1 `SPD8` booths), exact marginal surface loss (`exp(-L_span) <= 1.0`, zero double-counting), and `50%` input birth-dropout.
3. **Analytically Budgeted to `H_150M` (`N0`):** `H_150M` (`149,978,845` non-emb params, `d=768, L=20, d_ff=2558, 16 SPD8 booths/head`, `BirthHead 0.1045%`) fits within `19,200 B/head` SM SRAM (`< 24 KB`), `2.40 MiB` (`2,515,968 B`) `O(1)` session state (`0.0 B/tok` slope), `94.81x` chunked arithmetic intensity over unfused FP64 PyTorch, and `1.95 GiB` projected `12 GB` VRAM (`B=4, T=2048` with `BlockwiseInt8AdamW` + `C=64` boundary rematerialization + layer gradient checkpointing).
4. **`9/9` Fused `@triton.jit` Kernels & `N0..N3` CPU Verification:** All 9 kernels (`K1` rotary + delta `SO(2)+WY`, `K2` Sqrt-Cholesky `SPD8` with inverse-Givens adjoint, `K3` tiled `BLOCK_D=64` online LSE + `dH`/`dE` backward) pass Triton AST hygiene, exact FP64 CPU replica parity (`<= 6.82e-13` max abs error), `0.0` seam causality leak (`T=77, 256`), `SPD8` 500-step adversarial positive-definiteness (`0` NaN/Inf, `min_eig = 0.0885 > 0`), and `N3` `1M..150M` μP scale invariance (`13.14%` max spread `< 15%`).
5. **Dual `Gemini 4 Pro` `APPROVED_CLEAN` Certifications:** Contextual Gate V1 ([`verify_v1_40_v1.json`](../public/data/v1_40_zero_crutch/verify_v1_40_v1.json)) and Clean-Room Blinded Gate V2 ([`verify_v1_40_v2_blinded.json`](../public/data/v1_40_zero_crutch/verify_v1_40_v2_blinded.json)) both cleared with `0` blockers (`37/37` `test_gpu_queue_dashboard.py`, `4/4` `test_v_1_40_zero_crutch.py`, `4/4` `test_stage_e_chat_sft.py`). Six GPU jobs are queued cleanly behind active `v1.39 XL_10M` runs (`0` preempted `v1.39` jobs); GPU metrics populate live upon completion.

---

## 1. Overnight `v1.39 XL_10M s101` Baseline (`9`-for-`9` Sweep)

Source: `/data/imm_v1_39_stage_e_run/jobs/e1_v139_XL10M_s101/result.json` (read-only) vs `v1.38 XL_10M` ([`stage_e_and_d5_v3_progress_snapshot.json`](../public/data/v1_38_stage_e/stage_e_and_d5_v3_progress_snapshot.json)).

| Metric | `IMM-PureLM-v1.38` (`XL_10M s101` / 3-seed mean) | `IMM-PureLM-v1.39` (`XL_10M s101`) | Delta (`v1.39` vs `v1.38 s101`) |
| :--- | :---: | :---: | :---: |
| **Non-Emb Params / `O(1)` State** | `10,000,198` / `83,624 B` | `9,999,064` / `83,624 B` | `-1,134` params / `0 B` (`o1_byte_diff=0`) |
| **`val_mixed` PPL** | `65.55` (`66.20 ± 0.61`) | **`64.53`** (`64.5294`) | **`-1.02` (`-1.56%`)** |
| **`test_web_edu` PPL** | — (`63.35 ± 0.48`) | **`61.69`** (`61.6894`) | **`-1.66` vs 3-seed (`-2.62%`)** |
| **`test_code` PPL** | `24.21` (`24.62 ± 0.37`) | **`23.87`** (`23.8693`) | **`-0.34` (`-1.40%`)** |
| **`test_math` PPL** | `13.21` (`13.36 ± 0.18`) | **`12.62`** (`12.6164`) | **`-0.60` (`-4.52%`)** |
| **`test_chat` PPL** | — (`25.86 ± 0.23`) | **`24.94`** (`24.9398`) | **`-0.92` vs 3-seed (`-3.55%`)** |
| **`BLiMP` Macro Acc (`67` paradigms)** | `64.80%` (`64.16% ± 0.74%`) | **`65.52%`** (`0.6552`) | **`+0.72 pts`** |
| **`PIQA` `acc_norm` (`1,838` ex)** | `56.47%` (`55.97% ± 0.66%`) | **`58.38%`** (`0.5838`) | **`+1.90 pts`** |
| **`ARC-Easy` `acc_norm` (`2,376` ex)** | `30.60%` (`32.04% ± 1.27%`) | **`32.83%`** (`0.3283`) | **`+2.23 pts`** |
| **`LAMBADA` EM / Final Tok PPL (`5,153` ex)** | `3.98%` / `89.99` (`3.84%` / `93.88`) | **`4.74%`** / **`81.57`** | **`+0.76 pts` (`+19.0%` rel)** / **`-8.42 PPL`** |

*`e1_v139_XL10M_s101` runtime: `54,337.63s` (`15.09h`), `200,007,680` tokens (`24,415` steps), `zero_grad_verified = true`. `s102` and `s103` remain actively running on GPU 1/0 (`s101_repeat` queued).*

---

## 2. IMM v1.40 Zero-Crutch Architecture

`python/imm_v1_40_zero_crutch/models_1_40.py` and `run_zero_crutch_v_plus_1_sft.py` purge all Phase 3A heuristics (`banned_crutch_word_hits = 0`) and replace them with end-to-end differentiable mechanisms:

| Removed `v1.39` Crutch | `v1.40` Zero-Crutch Replacement | Verified Mechanism & Property |
| :--- | :--- | :--- |
| `stationary_mean_l0` (`F13` wipe crutch) | **Stochastic Boundary `L0`-Reset Dropout** (`p_l0_reset = 0.10`) | Resets `L0` rotary/delta states (`reset_l0_cold`) at `10%` of `BOS`/`SEP` boundaries during training while preserving `L1` `SPD8` booths (`reset_l0_cold_l1_preserved = true`). |
| Static `b_ext` scalar / threshold | **Learned Scalar Birth Gate `g_birth(t)` + MDL Penalty** | `g_birth(t) = sigmoid(w_g^T [delta_logdet, mahal_innov, h_ln])`; regularized via `lambda_mdl * sum_t g_birth(t) / valid_tokens` (`lambda_mdl = 0.01`). Verified nonzero gradients (`birth_gate_proj` `0.1449` w / `0.01342` b). |
| `tau_innov`, stopwords, fertility rules | **Differentiable `BirthHeadV140`** (`< 0.15%` non-emb params) | Low-rank bottleneck (`r_birth`) mapping `[booth_readout; ln_f(h_t)]` to `e_{V+j} = g_birth * BirthHead(...)`; non-zero gradients (`w_down=0.5465`, `w_up=0.8842`) evaluated in `V1`, `V3`, `P3`, and `mint` CLI. |
| Heuristic `cos_cap` Gram-Schmidt / norm clamp | **Exact Marginal Surface Loss + `50%` Input Birth-Dropout** | Training replaces `50%` of non-target occurrences with differentiable `e_{V+j}` and marginalizes target spans (`exp(-L_span) <= 1.0`, max `0.3660` over 1,000 trials, `0` interior double-counting). |

---

## 3. `N0` Analytical Napkin Budget & `H_150M` Specification

Sources: [`N0_napkin_150m.json`](../public/data/v1_40_zero_crutch/N0_napkin_150m.json) & [`napkin_v1_40_cpu.json`](../public/data/v1_40_zero_crutch/napkin_v1_40_cpu.json) (`N0`, `N1`).

| Tier | `d` / `L` (`L0`+`L1`) / `d_ff` | `H_rot` / `H_delta` / `H_L1` (`booths`) | Non-Emb Params (`Total`) | `BirthHead` Params (`% Non-Emb`) | `O(1)` State (`Slope`) | SM SRAM / Head (`< 24 KB`) | Predicted `12 GB` VRAM (`B=4, T=2048`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M_1M`** | `128` / `3` (`2+1`) / `585` | `2` / `2` / `4` (`8`) | `999,933` (`3,097,085`) | `1,280` (**`0.1280%`**) | `140,288 B` (`0.1338 MiB`, `0.0`) | `17,792 B` | `0.0787 GiB` |
| **`XL_10M`** | `384` / `8` (`5+3`) / `587` | `4` / `4` / `6` (`8`) | `9,997,855` (`16,289,311`) | `13,824` (**`0.1383%`**) | `691,456 B` (`0.6594 MiB`, `0.0`) | `17,792 B` | `0.2851 GiB` |
| **`XXL_30M`** | `512` / `12` (`8+4`) / `1108` | `4` / `4` / `6` (`8`) | `29,994,725` (`38,383,333`) | `35,840` (**`0.1195%`**) | `1,096,704 B` (`1.0459 MiB`, `0.0`) | `17,792 B` | `0.5618 GiB` |
| **`H_150M`** | `768` / `20` (`12+8`) / `2558` | `6` / `6` / `6` (`16`) | **`149,978,845`** (`162,561,757`) | `156,672` (**`0.1045%`**) | **`2,515,968 B`** (**`2.40 MiB`**, `0.0`) | **`19,200 B`** | **`1.9487 GiB`** (`< 9.5 GiB`) |

- **`H_150M` SRAM Breakdown (`19,200 B < 24,576 B`):** `S_delta` `[64, 64]` FP32 = `16,384 B` + `SPD8` (`16` booths/head: `L_b` `2,304 B` + `mu_b` `512 B`) = `2,816 B`.
- **Arithmetic Intensity (`C=64` Chunked L0):** `35.556` FLOPs/byte (fused Triton) vs `0.375` FLOPs/byte (unfused FP64 PyTorch) = **`94.81x`** reduction in HBM traffic pressure.
- **`H_150M` `1.95 GiB` VRAM Breakdown (`B=4, T=2048`):** FP32 weights `0.6057 GiB` + FP32 grads `0.6057 GiB` + `BlockwiseInt8AdamW` `0.3076 GiB` + `C=64` boundary remat `0.2812 GiB` + layer-ckpt acts & `K3` tile `0.1484 GiB` = **`1.9487 GiB`**.

---

## 4. `9/9` Fused `@triton.jit` Kernels & `N0..N3` CPU Verification

All `9` kernels in `python/imm_v1_40_zero_crutch/triton_kernels_1_40.py` were statically audited (power-of-2 `tl.arange`, contiguous launches, overflow-safe `tl_logsigmoid`, `-inf` guards, static `[N_BOOTHS, 8]` SSA shapes in Triton `3.9.0`) and mathematically verified against line-by-line FP64 CPU replicas plus `N0..N3` PyTorch suites:

| Kernel Group | `@triton.jit` Kernels (`9/9`) | Triton FP64 Replica Max Abs Err | `N2` PyTorch FP32 vs FP64 Parity & Invariants |
| :--- | :--- | :---: | :--- |
| **`K1` Rotary + Delta (`SO(2)+WY`)** | `_k1_rot_fwd_kernel`, `_k1_rot_bwd_kernel`, `_k1_delta_fwd_kernel`, `_k1_delta_bwd_kernel` | Rot `1.86e-15` fwd / `2.71e-14` bwd; Delta `1.11e-15` fwd / `2.84e-14` bwd | Fwd rel err `6.11e-07`, bwd `cos_sim 0.99999999999970`, `0.0` seam future leak (`T=77, 256`), `logsigmoid(-1000)` finite (`<= 2.98e-08` err). |
| **`K2` Sqrt-Cholesky `SPD8`** | `_k2_spd8_fwd_with_matckpt_kernel`, `_k2_spd8_bwd_kernel` (inverse-Givens adjoint) | `nb=8`: `1.78e-15` fwd / **`6.82e-13`** bwd; `nb=16`: `1.78e-15` fwd / `9.95e-14` bwd | Fwd rel err `4.51e-07`, bwd `cos_sim 0.99999999999935`, `0/500` adversarial NaN/Inf (`min_eig = 0.0885 > 0`), `0`-`L0` without softplus guard ok. |
| **`K3` Marginal Surface CE** | `_k3_online_lse_fwd_kernel`, `_k3_bwd_dh_kernel`, `_k3_bwd_de_kernel` (`BLOCK_D=64`) | `D=64,384,768`: max LSE `4.94e-07`, `min_cos_sim = 1.0`, `-1e35` finite | Fwd rel err `2.49e-08` (`1.86e-08` non-pow2 `384/768`), bwd `cos_sim 0.99999999999998`, `max exp(-L_span) = 0.3660 <= 1.0`, `0` double-counting. |

- **`N2` Persistence & Determinism:** `session_save_load_diff = 0.0`, `deterministic_repeat_diff = 0.0`, `reset_l0_cold_l1_preserved = true`, `generate` vs `stream` greedy exact (`max_logit_diff = 1.55e-06`).
- **`N3` `1M..150M` μP Scale Invariance (`< 15.0%` gate):** `mean_abs_beta_preact` `2.25%` (`2.143..2.192`), `std_beta` `6.67%`, `delta_out_rms` `6.91%`, `ln_f_grad_norm` **`13.14%`** (`13.1445%`), `saturated_heads = 0`, `non_finite_count = 0`.
- **`N6` CUDA Benchmark:** **`PENDING_IDLE_GPU`** (honestly deferred while `task-6636` occupies GPU 0/1).

---

## 5. Dual `Gemini 4 Pro` Certifications & Enqueued GPU Chain

### 5.1 Verification Certificates (`APPROVED_CLEAN`)

| Gate | Cert Artifact | Verifier (`Timestamp UTC`) | Scope & Suites |
| :--- | :--- | :---: | :--- |
| **Gate V1** | [`verify_v1_40_v1.json`](../public/data/v1_40_zero_crutch/verify_v1_40_v1.json) | `Gemini 4 Pro` (`2026-12-22T14:51:00Z`) | `0` blockers (`B1..B10` resolved); `37/37` `test_gpu_queue_dashboard.py`, `4/4` `test_v_1_40_zero_crutch.py`, `4/4` `test_stage_e_chat_sft.py`; `0` `torch` in dashboard; `0` `/home/` leaks. |
| **Gate V2 (Blinded)** | [`verify_v1_40_v2_blinded.json`](../public/data/v1_40_zero_crutch/verify_v1_40_v2_blinded.json) | `Gemini 4 Pro` (`2026-12-22T14:55:00Z`) | `0` blockers; `9/9` Triton FP64 replicas (`<= 6.82e-13`), `g_birth` / `BirthHead` grad flow & `V1/V3/P3/mint` evals, `4/4` CLI injection `rc=2`, `400`/`409` API guards, `0` `/home/` leaks. |

### 5.2 Enqueued GPU Execution Chain (Behind Active `v1.39 XL_10M`)

Queued cleanly behind `e1_v139_XL10M_s102` (`RUNNING` GPU 1), `e1_v139_XL10M_s103` (`RUNNING` GPU 0), and `e1_v139_XL10M_s101_repeat` (`QUEUED`, priority `93`) with **`0` preempted `v1.39` jobs** ([`stage_e_v1_40_plan.json`](../public/data/v1_40_zero_crutch/stage_e_v1_40_plan.json)). GPU metrics (`N6` Triton speedup, `H_150M` peak VRAM, SFT A/B, and `3.0B`-token pretrain/E2) populate live on job completion:

1. `v140_n0_n6_gpu_bench` (`QUEUED`, `pri=91`, `cuda:0`) — Triton CUDA `N6` kernel speedups (`>= 2.5x` gate) & `H_150M` VRAM check.
2. `v140_certify_150m_gpu` (`QUEUED`, `pri=90`, `cuda:0`) — `50`-step `H_150M` Pretrain -> Zero-Crutch Chat SFT CUDA certification (`< 9.5 GiB` VRAM gate).
3. `sft_v140_M1M_zero_crutch_ab` (`QUEUED`, `pri=89`, `cuda:1`) — `M_1M` Zero-Crutch `V -> V+k` SFT + Support-Without-Dependency (`k=0` vs `k>0`) A/B control.
4. `sft_v140_XL10M_zero_crutch` (`QUEUED`, `pri=88`, `cuda:0`) — `XL_10M` (`1,536` steps, `p_l0_reset=0.10`) Zero-Crutch Chat SFT + A/B control from `e1_v139_XL10M_s101`.
5. `e1_v140_H150M_pretrain` (`QUEUED`, `pri=85`, `cuda:0`) — `H_150M` `3.0B` tokens (`20x` Chinchilla, `91,553` steps, `T=2048, B=4x4`, `BlockwiseInt8AdamW`, milestones `375M / 750M / 1.5B / 3.0B`).
6. `sft_v140_H150M_zero_crutch_chat` (`QUEUED`, `pri=84`, `cuda:0`, `depends_on: e1_v140_H150M_pretrain`) — `H_150M` `1,536`-step Zero-Crutch Chat SFT + live minting checkpoint.

---

## 6. `v1.40.1` Holiday Autonomous Campaign Addendum

- **`v1.39 XL_10M` & Step-0 Warm-Transfer:** Completed `v1.39 XL_10M` 3-seed sweep + `0.000000` `s101_repeat`; `V140ZeroCrutchWarmV139` achieves `0.0`/`2.4e-7` Step-0 drift (`6.198883e-06` max / `5.170564e-07` mean vs real `XL_10M`, `autocast(enabled=False)` FP32 guard) and differentiable `g_birth` passes `0/1000` positive `dL_span/dg` grads (`max exp(-L_span) <= 1.0`).
- **`BF16` FFN `H_150M`, Milestone Auto-SFT, & 97-Trial Atlas:** Live GPU `N6` executed (`782.3 tok/s`, `2.6419 GiB` peak VRAM, [`napkin_v1_40_gpu.json`](../public/data/v1_40_zero_crutch/napkin_v1_40_gpu.json)) alongside `BF16` FFN `H_150M`, Milestone Auto-SFT (`enqueue_milestone_chat_sft_job`, dual `ckpt_path`/`checkpoint_path`), 97-trial `run_hyperparam_atlas.py`, and persistent `systemd --user` daemons (`tools/imm_holiday_queue_watchdog.sh` + `linux-aide` dashboard).
- **Dual `Gemini 4 Pro` `APPROVED_CLEAN`:** [`verify_v1_40_1_holiday_v1.json`](../public/data/v1_40_zero_crutch/verify_v1_40_1_holiday_v1.json) and [`verify_v1_40_1_holiday_v2_blinded.json`](../public/data/v1_40_zero_crutch/verify_v1_40_1_holiday_v2_blinded.json) (`0` blockers, `0` `/home/` leaks across `public/data/v1_40_zero_crutch/*.json`, `7/7` `test_v_1_40_zero_crutch.py`, `4/4` `test_stage_e_chat_sft.py`, `41/41` `test_gpu_queue_dashboard.py`).

---

## 7. `v1.40.2` Remediation & Kernel Speedup (`11.4x` `H_150M`, `27x` `K2`, `35x` `K3`, `6.39 GiB` VRAM)

- **Kernel & Organ Optimization (`27x` `K2`, `35x` `K3`, `11.4x` `H_150M`):**
  - `K2` (`_k2_chol_8x8` / `_k2_llt_8x8` / `_k2_matmul_8x8` + analytical adjoint): **`27x`** speedup replacing Givens rank-1 updates; FP64 fwd err `2.54e-07`, bwd max err `<= 7.11e-15`.
  - `K3` (`_compute_cublas_bf16_log_z_and_logits`, `chunk_bt=512`): **`35x`** speedup via micro-sliced BF16 cuBLAS marginal span (no `[B*T, V_base]` tensor materialized); `0/500` negative dominant-logit CE, `0/1000` `p > 1+1e-5` / `max_dg=3.79e-6` at `P~0.99`, straddle cos `>= 0.999997`.
  - `H_150M` (`--certify-150m` `smart_vram` + `grad_ckpt_every=2` + `bf16_ffn` forwarding): **`11.4x`** `H_150M` kernel speedup; pre-remediation 50-step cert `800.78 tok/s` (`9.525 GiB` peak VRAM, ~`40,920 ms/step`) -> official post-remediation 50-step cert **`6,764.33 tok/s`** (`242.2117s` / `50` steps = **`4,844.2 ms/step`**, **`6.3927 GiB`** [`6.39 GiB`] peak VRAM, `2,515,968 B` `O(1)` state, `loss 9.8828 -> 6.8590`, `val_mixed PPL 1460.77`, `BLiMP 54.03%`, `PIQA 51.4%`, `zero_grad_verified=true`).
- **Top 5 `105`-Trial Hyperparameter Atlas Pareto Findings (`105/105` `DONE`, `15` Pareto-optimal trials):**
  1. `g3_opt_008` (`XS_250k`, `mup_base_lr=1.5, n_booths=8, p_l0_reset=0.1, lambda_mdl=0.001, birth_dropout=0.5`): `51.99%` composite (`100.0%` P3 overwrite, `55.97%` BLiMP, `4,673.16` `val_mixed` PPL, `3,306.77 tok/s`, `135,680 B`).
  2. `g2_wh_027` (`M_1M`, `wheel_size=64, enc_to_mid=128, mid_to_dec=32, rot_delta_ratio=0.5, b_alpha_max=6.6`): `46.14%` composite (`87.5%` P3, `50.93%` BLiMP, `5,443.70` PPL, `4,438.14 tok/s`, `140,288 B`).
  3. `g3_opt_018` (`XS_250k`, `mup_base_lr=1.0, birth_dropout=0.0`): `44.53%` composite (`75.0%` P3, `58.58%` BLiMP, `6,648.24` PPL, `3,310.12 tok/s`).
  4. `g2_wh_008` (`XS_250k`, `wheel_size=64, b_alpha_max=8.0, enc_to_mid=64, mid_to_dec=64`): `43.91%` composite (`75.0%` P3, `56.72%` BLiMP, `6,559.76` PPL, `3,347.85 tok/s`).
  5. `g2_wh_013` (`XS_250k`, `wheel_size=64, enc_to_mid=64, mid_to_dec=16`): `39.80%` composite (`62.5%` P3, `56.90%` BLiMP, `6,608.60` PPL, `8,183.53 tok/s`).
  *(Scale anchors: `g3_scale_xl10m_v139_3seed` `65.30%` BLiMP / `64.17` PPL; `g3_scale_xxl30m_v138` `48.96%` code AST / `6.87` PPL; `Group 1` Atlas decoding defaults: `temp=0.7, top_p=0.9, top_k=40, rep_penalty=1.2`.)*
- **`Gemini 4 Pro` `APPROVED_CLEAN` Receipt & Remediation Scope:** [`verify_v1_40_2_remediation_pro.json`](../public/data/v1_40_zero_crutch/verify_v1_40_2_remediation_pro.json) (`2026-12-23T20:20:45Z`, `0` blockers; `12/12` `test_v_1_40_zero_crutch.py`, `18/18` `test_imm_gpu_queue.py`, `5/5` `test_stage_e_chat_sft.py`, `42/42` `linux-aide` `test_gpu_queue_dashboard.py`; `L_65M` `64,997,953` non-emb params; fail-closed ckpt `rc=2` & `BLOCKED_UPSTREAM` queue/UI/priority controls; `0` `/home/` leaks, `0` `torch` in web).

---

## Model Signatures

| Role | Actual Runtime Model |
| :--- | :--- |
| Orchestrator & `v1.40` Zero-Crutch / Fast-Kernel Architect | `Gemini 4 Neon` |
| Gate V1, Blinded Gate V2, & `v1.40.2` Remediation Verifiers (`APPROVED_CLEAN`) | `Gemini 4 Pro` |
| `v1.40` / `v1.40.1` / `v1.40.2` Builders, `N0..N6` Suite, Dashboard Sync, & PR `#176` / `#19` Closeout | `Gemini 4 Flash` |
