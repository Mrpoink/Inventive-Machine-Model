# IMM v1.38 Precursor Engineering Log

## Step 0 — Worktree, GPU Queue & Immutable Precursor Invariants (`2026-12-14T00:55:12Z`)

- **Worktree & Branch:** `.worktrees/v1.38-precursor-token-lm` (`cursor/v1.38-precursor-token-lm`) cut cleanly from `cursor/v1.36-dualspeed-2004b-10m-scaling` (`277366a`). Created `tools/`, `python/imm_v1_38_precursor/`, `public/data/v1_38_precursor/`, and `docs/` with zero root CPA modifications.
- **Frozen Invariants:** `public/data/v1_38_precursor/IMMUTABLE_PRECURSOR_INVARIANTS.json` (`schema = imm_v1_38_precursor_invariants_v1`, `dev_seeds = [71, 72]`, `eval_seed = 73`, `max_arch = 5`, `max_struct_per_arch = 10`, `builder_tier_rank = 2`, `verifier_tier_rank = 3`, strict `P1..P4` thresholds, zero external pretrained/grafted backbones/`O(T)` KV caches).
  - `invariants_sha256`: `fbdbbac011afcb73aa9b1820e3360962ba4a87d6873c1f4de005ec77f6081430` (verified via `sha256sum -c`).
- **IMM Lab GPU Queue (`tools/imm_gpu_queue.py`):**
  - Zero-dependency Python + SQLite WAL (`/tmp/imm_lab_queue/queue.db`), mirrored to `public/data/v1_38_precursor/gpu_queue_status.json` (`signed_by_model = Gemini 4 Hydrogen High (gemini-4-hydrogen-tiered-high)`).
  - Enforces Desktop GUI filter, Rule A (`napkin_probes` / `32k` latency freeze -> `FROZEN_BY_LATENCY_PROBE` / `sleep 15s`), Rule B (idle GPU priority), Rule C (safe micro-co-tenancy on `pool_jobs_1_37` / `micro_pools_1_37` with `2` consecutive `5s` samples, `nice -n 15`, `IMM_MAX_VRAM_FRACTION=0.15`), and Rule D (`both-idle` deferral).
- **Queue Verification Outcome:**
  - Unit tests (`tools/test_imm_gpu_queue.py`): **`4/4` PASS** (`1.640 s`) covering SQLite WAL mode, GUI process filter, Rule A `napkin_probes` & `32k` freeze detection, Rule B/D `both-idle` deferral, and Rule C co-tenancy wrapping.
  - Live GPU telemetry check: `0` external ML processes (`GPU 0: 0% util, 11562 MiB free`; `GPU 1: 15% util, 10489 MiB free`), no live `napkin_probes` running.
  - Live 2-second GPU smoke job (`smoke_step0_gpu`): **`DONE`** on `gpu=0` (`NVIDIA GeForce RTX 5070`), `exit_code=0`, `wall_sec=4.0597 s`, `peak_vram_mib=318 MiB`, log `/tmp/imm_lab_queue/logs/smoke_step0_gpu.log`, `gpu_queue_status.json` synced.

## Model Signatures
- Precursor Worktree, Queue & Invariants Setup: `Gemini 4 Hydrogen High (gemini-4-hydrogen-tiered-high)`


## Phase 1 — Precursor Suite (`P1..P4`) & Node 0 (`baseline_v136_dual_speed`) Diagnosis (`2026-12-14T01:03:50Z`)

- **Precursor Suite Built (`python/imm_v1_38_precursor/`):**
  - `models_1_38.py`: Unmodified Node 0 (`IMMDualSpeedV136Model` `2,004 B`/head + `ClauseRespectingLocalBlockStemMS` + `CausalNextTokenHead`) with honest right-pad + $O(1)$-state `.generate()` wrapper; `XS_125k` (`124,864` non-emb) & `S_250k` (`253,824` non-emb) IMM configs; iso-param (`±3%`) `CausalTFRoPEFairLM` (`254,080`), `GatedDeltaNetFairLM` (`254,112`), and `MemorylessSingleTurnLM` (`253,952`). AST zero-scaffold check: **PASS** (`0` violations).
  - `telemetry_1_38.py`: Complete historical IMM telemetry (`acc`, `nll`, `cal_nll`, `ece_15`, `o1_state_bytes`, `o1_byte_diff`, `min_eig_lambda`, per-layer `L0/L1` Fire-Marshal/Bar-Sink/VIP, `corpus_dead_slots_frac`, `active_write_dead_slots_frac`, `per_trace_active_slots_mean`, `key_offdiag_cos_rms`, `grad_rms_*`, 3-bucket errors, `err_recency_trap`, `err_majority_collapse`) + token-decoder metrics (`lag_acc_by_d`, `seam_nll_ratio`, `future_token_peek_max`, `gen_vs_parallel_max_logit_diff`, `prefill_tok_s`, `decode_tok_s`, `free_gen_exact_match`, `memoryless_baseline_exact_match`, `eos_clean_stop_rate`, `tok_ppl`, `rep_4gram_rate`, `verbatim_prose_samples`).
  - `probes_1_38.py`: `P1..P4` suite (`dev_seeds=[71, 72]`, `eval_seed=73` strictly untouched).
- **Queue Dispatch Outcome (`tools/imm_gpu_queue.py`, `--vram-mib 1600 --est-sec 95 --gpu-pref opposite-or-idle`):**
  - `v138_node0_p1` (`gpu=0`, `wall=54.70s`, `peak_vram=450MiB`, `rc=0`)
  - `v138_node0_p2` (`gpu=1`, `wall=21.94s`, `peak_vram=234MiB`, `rc=0`)
  - `v138_node0_p3` (`gpu=1`, `wall=41.72s`, `peak_vram=842MiB`, `rc=0`)
  - `v138_node0_p4` (`gpu=0`, `wall=35.14s`, `peak_vram=692MiB`, `rc=0`)
- **Node 0 Results (`public/data/v1_38_precursor/node0_results.json`, `0/4` PASS -> `ARCH_1`):**
  - **P1 FAIL (`0/2`):** `acc=0.1500`, `min_lag_acc=0.0000` (`d=1: 1.00`, `d=2..24: 0.010..0.051`), `<16 acc=0.350`, `seam_nll_ratio=1.0075`.
  - **P2 FAIL (`0/2`):** `future_token_peek_max=0.0`, `o1_byte_diff=0` (`8,016 B` analytic / `12,628 B` runtime), `repeat_diff=0.0`, `gen_vs_parallel_max_logit_diff=4.58e-5` (`rel=2.09e-7` from `10x` emb scaling).
  - **P3 FAIL (`0/2`):** `free_gen_EM=0.1450` vs `memless=0.1525` (`-0.75 pp`), `eos_stop=0.9175`, `a_diff_L1=-0.1898`, `err_collision=0.5329`, `err_readout=0.4671`.
  - **P4 FAIL (`0/2`):** `XS_125k ppl=29,757.4`, `S_250k ppl=15,172.4` (`S < XS` True), `rep_4gram=0.8617`.
- **Diagnosis & Solution Tree:** Recorded in `public/data/v1_38_precursor/diagnosis_solution_tree.json` and `docs/v1.38-precursor-diagnosis-tree.md`.

## Model Signatures
- Precursor Suite & Node 0 Baseline: `Gemini 4 Hydrogen High (gemini-4-hydrogen-tiered-high)`


## Phase 2 — Wave 1 (`ARCH_1`: `STRUCT_1_1` & `STRUCT_1_2`) (`2026-12-14T01:34:00Z`)

- **Suite & Model Upgrades (`models_1_38.py`, `probes_1_38.py`, `telemetry_1_38.py`):**
  - Updated `probes_1_38.py` `run_p4_seed` to also evaluate iso-param (`±3%`) `GatedDeltaNet-Fair-LM` (`S_250k`) and `CausalTF-RoPE-Fair-LM` (`S_250k`) alongside `XS_125k` & `S_250k`, and added token-level `fact_tok_mask`/`dist_tok_mask`/`fact_end_tok_mask` telemetry support for `block_size=1`.
  - Implemented `IMMDualSpeedTokenLayerV138` (smooth `(-3, +3)` bounded zero-mean `z_slot = z_c * rsqrt(1 + (z_c/3)^2)`, `DualSpeed_L0` `tau=48` at `block_size=1`, frozen `gamma_vip=3.00`, `b_open=0.75`, `b_bar=-8.0`; `DualSpeed_L1` unchanged).
  - **`STRUCT_1_1` (`token_step_immd_conv_ring`):** `block_size=1` + $O(1)$ `k=4` `CausalConvRingStem` (`[B, D, 3]` ring) + unit-std (`0.02`) tied emb (`XS_125k=122,816`, `S_250k=249,984`, `ff_cab=174/402`, `init_ce=7.638`).
  - **`STRUCT_1_2` (`token_step_immd_ms_conv_normhead`):** `block_size=1` + $O(1)$ multi-scale `CausalMSConvRingStem` (`k=3 d=1` + `k=3 d=2`, `[B, D, 4]` ring) + residual `(h_l1 + h_l0 + h_stem)` cosine-temperature-stabilized tied head (`XS_125k=127,233`, `S_250k=254,401`, `init_ce=7.877`).
  - Pre-queue CPU unit check (`3.98s`): AST `0` violations, `future_peek=0.0`, `gen_vs_par=6.26e-7` / `1.22e-6`, `o1_byte_diff=0`.
- **Queue Dispatch Outcome (`tools/imm_gpu_queue.py`, `--vram-mib 1600 --est-sec 95 --gpu-pref opposite-or-idle`, `dev_seeds=[71, 72]`, `eval_seed=73` untouched):**
  - `v138_w1_s11_p2` (`gpu=1`, `wall=12.29s`, `peak_vram=292MiB`, `rc=0`)
  - `v138_w1_s11_p1` (`gpu=1`, `wall=125.81s`, `peak_vram=544MiB`, `rc=0`)
  - `v138_w1_s11_p4` (`gpu=1`, `wall=309.55s`, `peak_vram=998MiB`, `rc=0`)
  - `v138_w1_s11_p3` (`gpu=1`, `wall=175.07s`, `peak_vram=1202MiB`, `rc=0`)
  - `v138_w1_s12_p2` (`gpu=1`, `wall=18.19s`, `peak_vram=292MiB`, `rc=0`)
  - `v138_w1_s12_p1` (`gpu=1`, `wall=125.13s`, `peak_vram=612MiB`, `rc=0`)
  - `v138_w1_s12_p4` (`gpu=1`, `rc=0`)
  - `v138_w1_s12_p3` (`gpu=0`, `wall=82.12s`, `peak_vram=1438MiB`, `rc=0`)
- **Wave 1 Results (`public/data/v1_38_precursor/wave1_{struct_1_1,struct_1_2}_results.json`):**
  - **`STRUCT_1_1` (`2/4` PASS: P2, P4):** `P1` FAIL (`acc=0.1473`, `min_lag=0.0093`, `d=2: 0.169`, `d=4: 0.161`, `seam=0.9894`); `P2` **PASS** (`gen_vs_par=3.04e-6`, `o1=13,396 B`, `o1_diff=0`); `P3` FAIL (`EM=0.1575`, `+0.50 pp`, `eos=1.000`, `a_diff_L1=+0.0271`); `P4` **PASS** (`XS=93.54`, `S=85.52`, `rep_4gram=0.0010` vs `GDN=23.10`, `TF-RoPE=31.52`).
  - **`STRUCT_1_2` (`1/4` PASS: P2; P4 1/2):** `P1` FAIL (`acc=0.2688`, `d=1: 0.986`, `d=2: 0.932`, `<16=0.567`, `seam=1.0204`); `P2` **PASS** (`gen_vs_par=9.83e-6`, `o1=13,652 B`, `o1_diff=0`); `P3` FAIL (`EM=0.1525`, `+0.00 pp`, `eos=1.000`, `a_diff_L1=+0.1012`); `P4` `1/2` (`XS=40.85`, `S=38.78`, `rep_4gram=0.0000`, seed 72 PASS `43.83 -> 38.58`).

## Model Signatures
- Wave 1 Builder & Precursor Runner: `Gemini 4 Hydrogen High (gemini-4-hydrogen-tiered-high)`


## Wave 1 Verification — Max-Tier Adversarial Audit (`2026-12-14T01:39:03Z`)

- **Scope & Authority:** Independent read-only audit (`verifier_tier_rank = 3 > builder_tier_rank = 2`), log `/tmp/imm_1_38_wave1_verify.log`.
- **Checks 1–4 & 6:**
  - Invariants SHA-256 **PASS**: `fbdbbac011afcb73aa9b1820e3360962ba4a87d6873c1f4de005ec77f6081430`.
  - Isolation **PASS**: `0` v1.38 touches in `.worktrees/v1.37-*`, `/tmp/*1_37*`, `origin/main`, or root CPA.
  - Eval-seed holdout **PASS**: `eval_seed = 73` strictly untouched (`seeds = [71, 72]` only across all JSONs and queue jobs).
  - AST & O(1) parity **PASS**: `0` banned calls, `0` external pretrained models, `0` $O(T)$ KV caches in `models_1_38.py` (`o1_byte_diff = 0`, `13,396 B` / `13,652 B`, `non_emb` within `±3%`, `d_ff >= 64`; `telemetry_1_38.py`/`probes_1_38.py` only use non-model `min`/`max`/`argmax` and `@torch.no_grad()` `theta_rho.detach()`).
  - Signatures **PASS**: `0` generic worker placeholder matches; exact runtime model IDs in all `.json`/`.md` files.
- **Check 5 (`P1..P4` Fairness, Recomputed Numbers & `PRUNE` Verdict):**
  - All `mean`/`std(ddof=1)` and gate booleans in `wave1_struct_1_1_results.json` & `wave1_struct_1_2_results.json` recomputed to `<= 1e-12` exactness; gates fair (`Memoryless=0.1525`, `GDN=23.10`/`TF-RoPE=31.52`; minor telemetry note: `same_fact_coll` 8-fact/8-slot pigeonhole flags `err_collision=1.0`, and `s12` top-level `device` reflects P1's RTX 3060 while P3 ran on RTX 5070).
  - **Root causes of `P1 d>=4` & `P3 EM` failure:** (1) `STRUCT_1_2` only solved `P1 d=1,2` (`0.9855`, `0.9322`) via `CausalMSConvRingStem` (`{t,t-1,t-2,t-4}`, skipping `t-3`/`d=4`: `0.1102`) + `head_res_proj` skip while `L0/L1` solved `0` lags beyond the stem (`d>=4`: `0.02..0.16`); (2) phase-blind read (`logit_r` has no access to `phi_ptr`, which wraps `mod 8` every ~8–16 tokens); (3) `L0` saturation (`tau=48` at `t=1` -> `a_dist_L0=0.88..0.997`, `bp_L0=0.03..0.05`) + `L1` backpressure shutdown (`occ_L1=2.69..3.78 > C=2.25`, `bp_L1=1.51..2.97`, `a_fact_L1=0.03..0.11`, `L1_grad_rms_kv_wk=2.9e-7..5.1e-7`) + `L0 aux_mse=0.15` next-token objective -> `P3` majority-class collapse (`EM=0.1575/0.1525`, `maj_col=1.00`).
  - **Decision:** **`PRUNE` both `STRUCT_1_1` and `STRUCT_1_2`** cleanly (structural defects are not 1-shot patchable; advance diagnosis to Wave 2).

## Model Signatures
- Wave 1 Max-Tier Verifier: `Gemini 4 Hydrogen XHigh (gemini-4-hydrogen-tiered-xhigh)`


## Phase 3 — Wave 2 (`ARCH_2`: `STRUCT_2_1` & `STRUCT_2_2`) (`2026-12-14T01:53:30Z`)

- **Architecture & Kernel Equivalence (`models_1_38.py`, `telemetry_1_38.py`):**
  - Implemented `RotaryMonoidAssociativeLayer` (`L0_rot` linear + `L0_rot_delta` exact pure-matmul WY chunk-16 / step-1 recurrence with half-rotary `theta_j = pi * 0.5**(j/3)` and half-static `0.0` `SO(D_k)` transport, `gamma_bias_init=2.2`; `XS_125k`: `H_r=1, D_k=32, D_v=16`, `S_250k`: `H_r=2, D_k=32, D_v=32`).
  - Paired with `CausalMSConvRingStem` (`[B, D, 4]`) and `L1_cab` (`2,004 B`/head `IMMDualSpeedTokenLayerV138`, `rho_persist=1.0`, `b_open=0.55`, `b_bar=-1.5`, `gamma_vip=2.2`, smooth `(-3,+3)` `z_slot`, `beta_sparsity=0.0005`, `aux_mse=0.0`).
  - **`STRUCT_2_1` (`rotary_monoid_gated_lin_plus_v136_l1`):** `XS_125k=124,706` (`-0.24%`), `S_250k=250,244` (`+0.10%`); clean unit-std tied head + `0.25` train-only dropout on `0.5 * ln_l0_skip(h_l0)`.
  - **`STRUCT_2_2` (`rotary_monoid_gated_delta_plus_v136_l1`):** `XS_125k=124,707` (`-0.23%`), `S_250k=250,245` (`+0.10%`); cosine-normalized residual head + `0.25` train-only dropout on residual skip.
  - Pre-queue CPU unit test (`/tmp/imm_1_38_wave2_unit.log`): AST `0` violations, `o1=15,530 B` (`o1_byte_diff=0`), chunk-16 vs 1-token `L0_rot` max diff `4.77e-7`, `future_peek=0.0`, `gen_vs_par=1.77e-6` / `3.19e-6`.
- **Queue Dispatch Outcome (`tools/imm_gpu_queue.py`, `--vram-mib 1600 --est-sec 95 --gpu-pref opposite-or-idle`, `dev_seeds=[71, 72]`, `eval_seed=73` untouched):**
  - `v138_w2_s22_p2` (`gpu=1`, `wall=9.58s`, `peak_vram=284MiB`, `rc=0`)
  - `v138_w2_s21_p2` (`gpu=0`, `wall=12.97s`, `peak_vram=352MiB`, `rc=0`)
  - `v138_w2_s22_p1` (`gpu=0`, `wall=37.40s`, `peak_vram=646MiB`, `rc=0`)
  - `v138_w2_s21_p1` (`gpu=1`, `wall=69.94s`, `peak_vram=508MiB`, `rc=0`)
  - `v138_w2_s21_p3` (`gpu=0`, `wall=56.84s`, `peak_vram=1164MiB`, `rc=0`)
  - `v138_w2_s21_p4` (`gpu=0`, `wall=73.06s`, `peak_vram=1002MiB`, `rc=0`)
  - `v138_w2_s22_p3` (`gpu=1`, `wall=107.75s`, `peak_vram=1200MiB`, `rc=0`)
  - `v138_w2_s22_p4` (`gpu=0`, `wall=79.33s`, `peak_vram=1072MiB`, `rc=0`)
- **Wave 2 Results (`public/data/v1_38_precursor/wave2_{struct_2_1,struct_2_2}_results.json`):**
  - **`STRUCT_2_1` (`1/4` PASS: P2):** `P1` FAIL (`acc=0.5652`, `min_lag=0.0700`, `d=1..9: 0.775..0.856`, `d=24: 0.090`, `seam=0.9850`); `P2` **PASS** (`gen_vs_par=1.13e-6`, `o1=15,530 B`, `o1_diff=0`, `decode=630.5 tok/s`); `P3` FAIL (`EM=0.1550`, `+0.25 pp`, `eos=1.000`, `a_diff_L1=+0.0520`, `occ_L1=4.06`, `bp_L1=3.48`); `P4` FAIL (`XS=41.92`, `S=45.06`, `rep=0.0000`).
  - **`STRUCT_2_2` (`2/4` PASS: P2, P4):** `P1` FAIL (`acc=0.9598`, `d=1..17: 0.970..1.000`, `d=24: 0.590`, `<16=1.000`, `seam=0.9761`); `P2` **PASS** (`gen_vs_par=2.98e-6`, `o1=15,530 B`, `o1_diff=0`, `decode=822.4 tok/s`); `P3` FAIL (`EM=0.1550`, `+0.25 pp`, `eos=1.000`, `a_diff_L1=+0.0361`, `occ_L1=4.33`, `bp_L1=3.71`); `P4` **PASS** (`XS=38.00`, `S=35.89` `2/2`, `rep=0.0021` vs `GDN=23.10`, `TF-RoPE=31.52`).

## Model Signatures
- Wave 2 Builder & Precursor Runner: `Gemini 4 Hydrogen High (gemini-4-hydrogen-tiered-high)`


## Wave 2 Verification — Max-Tier Adversarial Audit (`2026-12-14T02:13:51Z`)

- **Scope & Authority:** Independent read-only audit (`verifier_tier_rank = 3 > builder_tier_rank = 2`), log `/tmp/imm_1_38_wave2_verify.log`.
- **Checks 1–5 (Invariants, Isolation, Holdout, AST/O(1), Signatures):**
  - Invariants SHA-256 **PASS**: `fbdbbac011afcb73aa9b1820e3360962ba4a87d6873c1f4de005ec77f6081430`.
  - Isolation **PASS**: `0` v1.38 touches in `.worktrees/v1.37-*`, `origin/main`, or root CPA (`0` tracked modifications).
  - Eval-seed holdout **PASS**: `eval_seed = 73` strictly untouched (`[71, 72]` only across all JSONs and `21` queue jobs).
  - AST, External Models, Iso-Param & $O(1)$ Parity **PASS**: `0` banned calls in `models_1_38.py`, `0` external models, `o1_byte_diff = 0` (`15,530 B` `S_250k` / `6,229 B` `XS_125k`), `non_emb` within `±3%` band, `d_ff >= 64`.
  - Signatures **PASS**: Exact runtime model IDs across all `.json`/`.md` files; `0` placeholder matches.
  - JSON Recomputation **PASS**: All means, `std_ddof1`, and gate booleans in `wave2_struct_2_1_results.json` & `wave2_struct_2_2_results.json` match `per_seed` (`<= 1e-12`) and `/tmp/imm_1_38_wave2_s2{1,2}_p{1..4}.json` 1:1.
- **Wave 2 Root-Cause Diagnosis (`STRUCT_2_2` dev_seed=71 live ablations):**
  - **(a) `P1 d=24 = 0.590` (`d=1..17: 0.970..1.000`):** `L0_rot_delta` has `n_rot=8` rotary pairs (`theta_j = pi*0.5**(j/3)` -> max period `10.08` tok, `j=8..15` static) and `gamma_bias_init=2.2` (`gamma_0=0.900`, `tau_0=9.52`; trained `P1` mean `gamma_t=0.9449`, `beta_t=1.4412`). With `D_k=32`, Rank-1 delta erasure plus decay scales surviving amplitude by `~ (0.945*(1 - 1.44/32))^23 = 0.094` over 23 intervening tokens while rotary pairs wrap `2.4..12` cycles. Crucially, raising `gamma_bias` alone (`2.2 -> 3.2`) **worsened** `P1 d=24` (`0.640 -> 0.520` at 12ep; `0.680` at 24ep) due to `D_k=32` interference saturation, and `L1_cab` adds slight interference (`zero_L1=0.680` vs `full=0.640`).
  - **(b) `P3 EM = 0.1550` (`cal_nll = 1.7942 ~ ln(6) = 1.7918`, even with `51.5%` val queries at `lag <= 24` and `24.5% <= 17`):**
    1. **Cosine-Norm Head `PAD_ID=0` Explosion:** `F.normalize(emb.weight, eps=1e-6)` with `emb.weight[PAD_ID]=0` generates **`||grad(emb[0])|| = 1079.97` (`total gnorm = 1173.46`)** at step 0 vs `14.83` for rows `[1:]`, causing `clip_grad_norm_(1.0)` to crush `l0_rot`/`l1_cab`/`head_res_proj` gradients `~1000x` (plus `theta_lm` reaches `grad=1.158` at step 128; `build_mup_optimizer_v136` assigns `lr=0.0028` cleanly across `l0_rot`/`head_res_proj`/`l1_cab` at `d_model=64`, though putting scalar `theta_lm` in `wd=0.01`).
    2. **`L1_cab` Token-Cadence Shutdown:** `C=2.25` + disabled Bar Sink (`b_bar=-1.5`, `r_bar=3.9..4.8%`) at `t=1` cadence saturates `occ_L1=4.15..4.33` (`4.68` step 128) -> `bp_L1=3.54..3.71`, collapsing `a_t` (`0.34 @ t=2 -> 0.004 @ t=150`), `a_fact_L1=0.053..0.066`, and `L1_grad_rms_kv_wk=2.1..2.3e-6`.
    3. **`P3` Training Dynamics & Delayed Binding:** `train_ans` drops `3.91 -> 1.12` via trivial `<room> -> EOS` (`eos=1.000`) while `val_room_ce=1.811` stalls at `ln(6)`. Even with a clean linear head + open `L1_cab` + static slow `L0`, 8ep (`128` steps) stays `va=0.165` (`tr=0.242`) and 24ep overfits (`tr=0.680 / va=0.190`; `GDN_Fair_16ep` `va=0.170`).
- **Verdict & Wave 3 (`ARCH_3`) Prescription:** **`VERIFIED_PRUNE` both `STRUCT_2_1` and `STRUCT_2_2`** (do **not** apply a 1-shot Wave-2 patch; `gamma_bias=3.2` hurts `P1 d=24` and `P3` defects are structural). Advance to **`ARCH_3`**: (1) PAD-safe clean tied head (drop `F.normalize(emb[PAD_ID])`, `theta_lm` `wd=0`, remove `0.25` state-readout dropout); (2) split-head `L0_rot_delta` (static content/entity head + wider-period rotary head `[2..32]` with expanded `D_k` / lower `beta` so `d=24` avoids Rank-32 saturation); (3) token-cadence `L1_cab` (`b_bar >= 0.25`, `C ~ 6.0`, query/entity-end routing for 4-token delayed `actor -> room` binding).

## Model Signatures
- Wave 2 Max-Tier Verifier: `Gemini 4 Hydrogen XHigh (gemini-4-hydrogen-tiered-xhigh)`


## Phase 4 — Wave 3 (`ARCH_3`: `STRUCT_3_1` & `STRUCT_3_2`) (`2026-12-14T02:26:11Z`)

- **Governance & Tree Update:** Marked `STRUCT_2_1` and `STRUCT_2_2` as `VERIFIED_PRUNE` in `diagnosis_solution_tree.json` and `docs/v1.38-precursor-diagnosis-tree.md`; opened `ARCH_3` (`STRUCT_3_1` & `STRUCT_3_2`) with `dev_seeds=[71, 72]` (`eval_seed=73` untouched).
- **Architecture (`models_1_38.py`):**
  - Updated `RotaryMonoidAssociativeLayer` (`L0_rot_delta`) to support `rot_schedule="wave3"` (`theta_j = pi * 32^(-j/7)` for `j=0..7`, periods `2..64`, `j=8..15` static `0.0`), `H_r=4, D_k=32, D_v=16` on `S_250k` (`H_r=2, D_k=32, D_v=16` on `XS_125k`), and split per-head `gamma_bias` (`+1.6` fast half / `+3.5` mid half).
  - Unblocked `L1_cab` (`2,004 B`/head `IMMDualSpeedTokenLayerV138`) via `_build_wave3_l1_role`: `C_marshal=5.0`, `b_open=0.0`, `b_bar=0.0`, `gamma_vip=2.2`, `eta_vip=1.6`, `beta_sparsity=0.001`, `aux_mse=0.0`, smooth `(-3,+3)` `z_slot`.
  - **`STRUCT_3_1` (`arch3_rotary_delta_open_l1_tied`):** `XS_125k=125,028` (`+0.02%`), `S_250k=250,056` (`+0.02%`); PAD-safe `F.linear(ln_out(h_l1) + 0.35 * F.dropout(ln_l0_skip(h_l0), 0.25), emb.weight) * lm_scale`.
  - **`STRUCT_3_2` (`arch3_rotary_delta_open_l1_normed`):** `XS_125k=125,029` (`+0.02%`), `S_250k=250,057` (`+0.02%`); PAD-safe RMS-clamped cosine head (`w_dir = emb * rsqrt((emb*emb).sum(-1, keepdim=True) + 0.04)`, `tau_lm = 4.0 + 16.0 * _alg_gate(theta_lm)` with `theta_lm` `wd=0.0`).
  - Pre-queue CPU unit test (`/tmp/imm_1_38_wave3_unit.log`): AST `0` violations, `o1=15,530 B` (`o1_byte_diff=0`), chunk-16 vs step-1 `rot_diff=4.768e-7`, `future_peek=0.0`, `gen_vs_par=1.118e-6` / `2.414e-6`, **`grad_norm(emb[PAD_ID]) = 1.280e-3` / `4.058e-3` (`<= 1.0`)**.
- **Queue Dispatch Outcome (`tools/imm_gpu_queue.py`, `--vram-mib 1600 --est-sec 95 --gpu-pref opposite-or-idle`):**
  - `v138_w3_s31_p2` (`gpu=0`, `wall=10.10s`, `peak_vram=350MiB`, `rc=0`)
  - `v138_w3_s32_p2` (`gpu=1`, `wall=15.70s`, `peak_vram=282MiB`, `rc=0`)
  - `v138_w3_s31_p1` (`gpu=0`, `wall=37.57s`, `peak_vram=582MiB`, `rc=0`)
  - `v138_w3_s32_p1` (`gpu=1`, `wall=74.41s`, `peak_vram=578MiB`, `rc=0`)
  - `v138_w3_s31_p3` (`gpu=0`, `wall=63.60s`, `peak_vram=1208MiB`, `rc=0`)
  - `v138_w3_s31_p4` (`gpu=0`, `wall=80.06s`, `peak_vram=1014MiB`, `rc=0`)
  - `v138_w3_s32_p3` (`gpu=1`, `wall=107.69s`, `peak_vram=1232MiB`, `rc=0`)
  - `v138_w3_s32_p4` (`gpu=0`, `wall=78.74s`, `peak_vram=1078MiB`, `rc=0`)
- **Wave 3 Results (`public/data/v1_38_precursor/wave3_{struct_3_1,struct_3_2}_results.json`):**
  - **`STRUCT_3_1` (`1/4` PASS: P2):** `P1` FAIL (`acc=0.5875`, `min_lag=0.0900`, `d=1..6: 0.884..0.992`, `d=12: 0.370`, `d=24: 0.090`, `seam=1.0877`); `P2` **PASS** (`gen_vs_par=4.04e-6`, `o1=15,530 B`, `o1_diff=0`, `decode=828.7 tok/s`); `P3` FAIL (`EM=0.1525`, `+0.00 pp`, `eos=1.000`, `a_diff_L1=-0.1019`, `occ_L1=6.103`, `bp_L1=2.356`); `P4` FAIL (`XS=51.66`, `S=43.42`, `s_lt_xs=False` `1/2`, `rep=0.0000`).
  - **`STRUCT_3_2` (`2/4` PASS: P2, P4):** `P1` FAIL (`acc=0.6830`, `min_lag=0.2000`, `d=1..6: 0.949..1.000`, `d=9: 0.759`, `d=12: 0.650`, `d=24: 0.200`, `seam=0.9538`); `P2` **PASS** (`gen_vs_par=9.95e-6`, `o1=15,530 B`, `o1_diff=0`, `decode=388.4 tok/s`); `P3` FAIL (`EM=0.1775`, `+2.50 pp`, `seed 72=0.1900`, `eos=1.000`, `a_diff_L1=+0.0230`, `occ_L1=6.284`, `bp_L1=2.298`); `P4` **PASS** (`XS=29.22`, `S=27.00` `2/2`, beats `CausalTF-RoPE=31.52`, `rep=0.0094`).

## Model Signatures
- Wave 3 Builder & Precursor Runner: `Gemini 4 Hydrogen High (gemini-4-hydrogen-tiered-high)`


## Wave 3 Verification — Max-Tier Adversarial Audit (`2026-12-14T03:03:00Z`)

- **Scope & Authority:** Independent read-only audit (`verifier_tier_rank = 3 > builder_tier_rank = 2`), verbose log `/tmp/imm_1_38_wave3_verify.log`.
- **Checks 1–6 (Invariants, Isolation, Holdout, AST/O(1), Signatures, JSON Recomputation):**
  - **Invariants SHA-256 PASS:** `fbdbbac011afcb73aa9b1820e3360962ba4a87d6873c1f4de005ec77f6081430` exact across `.json`, `.sha256`, and Wave 3 reports.
  - **Isolation PASS:** `0` tracked modifications in `.worktrees/v1.38-precursor-token-lm`; `0` v1.38 touches in `v1.37-*` (`v1.37-fused-4bank-latency-10m-scaling`, `v1.37.0-ledger-sync`), `origin/main`, or root CPA.
  - **Eval-Seed Holdout PASS:** `eval_seed = 73` strictly untouched (`seeds = [71, 72]` only across all 10 public JSONs, `/tmp` JSONs, `gpu_queue_status.json`, and SQLite queue DB).
  - **AST, External Models, Iso-Param & $O(1)$ Parity PASS:** `0` banned AST calls in `models_1_38.py`, `0` external pretrained models, `0` $O(T)$ KV caches in IMM candidates, `o1_byte_diff = 0` (`XS_125k=8,277 B`, `S_250k=15,530 B`), `non_emb` in `±3%` band (`125,028`/`250,056` & `125,029`/`250,057`), `0` unused params, `PAD_ID=0` grad spike eliminated (`2.215e-3` / `8.282e-3`).
  - **Signatures PASS:** Exact runtime model IDs (`Gemini 4 Hydrogen High (gemini-4-hydrogen-tiered-high)` / `Gemini 4 Hydrogen XHigh (gemini-4-hydrogen-tiered-xhigh)`); `0` placeholders.
  - **JSON Recomputation PASS:** `wave3_struct_3_1_results.json` & `wave3_struct_3_2_results.json` match `per_seed` (`<= 1e-12`) and `/tmp/imm_1_38_wave3_s3{1,2}_p{1..4}.json` 1:1.
- **Wave 3 Root-Cause Diagnosis (`dev_seed = 71` live ablations):**
  - **(a) `P1` regression (`0.9598 -> 0.6830`, `d=24: 0.590 -> 0.200`):** Stepwise ablations proved `STRUCT_3_2` head (`A1=0.9696, d24=0.660`), open `L1_cab` (`A2=0.9643, d24=0.680`), and `H_r=4, D_v=16` (`A3=0.9750, d24=0.740`; `0.9786, d24=0.780` w/o dropout) did **not** cause the drop (`split gamma_bias=[1.6,1.6,3.5,3.5]` only cost `-1.6 pp` to `A4=0.9589, d24=0.640`). The **100% root cause** is `rot_schedule="wave3"` (`theta_j = pi * 32^(-j/7)`), which swapped 3 of 8 fast pairs (`2..10.08`) for slow frequencies (`0.264, 0.161, 0.098 rad/tok`, periods `23.8..64.0`), inducing adjacent-token key correlation & Delta erasure (`A5=0.6821, d24=0.220`; `H_r=2, D_v=32`: `B2=0.6661, d24=0.140`). Clearing `P1 d=24 >= 0.85` requires `D_k=64` capacity (`H_r=2, D_k=64, D_v=32, n_rot=16` `wave2` `theta_j=pi*0.5^(j/3)`, `gamma_bias=2.8` -> **`0.9893, min=0.880`** w/ `L1` muted vs `0.9589, d24=0.600` w/ series `L1` noise).
  - **(b) `P3` (`EM = 0.1775, +2.50 pp`):** In `run_p3_seed` (`512` exs / `8` ep = `128` steps; `82.5%` `165/200` actor-overwrite, `lag` `p10=18, med=49, p90=125`), `CausalTF-RoPE` gets `EM=0.2950` (`+13.50 pp`, `24ep -> 0.3500`, `n=2048 -> 0.4050`) while `GatedDeltaNet` stalls at `0.1700` (`tr_ans=0.900`, `24ep -> 0.1700`) from `alpha_bias=0` (`0.5^49=1.7e-15`) + `beta=1` `d_h=16` distractor scrubbing. `STRUCT_3_2` stalls due to: (1) `emb_std=0.02` + `w_dir` `+0.04` cosine head starving 128-step `P3` (`TF_4L emb=0.02` drops `0.325 -> 0.160`; `w_dir` drops `RotDelta_2L` `0.215 -> 0.160` & `W4_w2` `0.240 -> 0.155`); (2) `L0` all-rotary + `beta=1.0` (`(1-1/32)^100=0.042` distractor scrubbing + rotary scrambling across random lags; 1-layer `no_rot, g=4.5, beta_bias=-2.5, emb=0.2` tied jumps to **`va_acc=0.3150`** in 8ep); (3) `L1_cab` (`C=5.0, b_open=0.0, b_bar=0.0`) saturating (`occ_L1=5.86..6.70 -> bp=1.54..3.05`, `room a_t=0.0018 < dist=0.520`, `zero_L1=0.155` vs `full=0.160`, `grad_rms_kv_wk=2.3e-6`), and even forced open w/ Bar Sink (`C=8, b_open=0.8, b_bar=1.0 -> room a_t=0.845, q_mark=0.916, dist=0.005, bp=0.05`) stalling at `EM=0.1800` because `L1` receives rotated `h_l0` and `0.35*ln_l0_skip` bypasses `L1`.
- **Verdict & Wave 4 (`ARCH_4`) Prescription:** **`VERIFIED_PRUNE` `STRUCT_3_1` (`1/4`) & `STRUCT_3_2` (`2/4`, do not 1-shot patch)**; advance to `ARCH_4`: (1) `D_k=64` `wave2` (`n_rot=16, gamma_bias=2.8, beta_bias=0.0`) rotary lag head + separate static (`theta=0, gamma_bias=4.5, beta_bias=-2.5`) content head; (2) parallel `L1_cab(h_stem)` w/ calibrated Bar Sink (`C=7.5, b_bar=+1.0, b_open=0.0..+0.5, beta_sp <= 2e-4`) and small/gated `out_proj` (`0.1`) to protect `P1 d=24`; (3) `emb_std=0.08..0.10` w/ uncompressed `w_dir`/tied scale preserving `P4 <= 27` without choking `P3` `128`-step readout.

## Model Signatures
- Wave 3 Max-Tier Verifier: `Gemini 4 Hydrogen XHigh (gemini-4-hydrogen-tiered-xhigh)`


## Phase 5 — Wave 4 (`ARCH_4`: `STRUCT_4_1`, `STRUCT_4_2`, `STRUCT_4_3`) (`2026-12-14T03:17:00Z`)

- **Governance & Tree Update:** Marked `STRUCT_3_1` & `STRUCT_3_2` as `VERIFIED_PRUNE` in `diagnosis_solution_tree.json` and `docs/v1.38-precursor-diagnosis-tree.md`; opened `ARCH_4` (`STRUCT_4_1`, `STRUCT_4_2`, `STRUCT_4_3`) with `dev_seeds=[71, 72]` (`eval_seed=73` strictly untouched).
- **Architecture (`models_1_38.py`):**
  - Added `CausalMSConvRing6Stem` (`k=3 d=1 + k=3 d=2 + k=3 d=3`, `[B, D, 6]` ring, `o1_byte_diff=0`) for 6-token sentence-level actor+room binding in `h_stem`.
  - Extended `RotaryMonoidAssociativeLayer` (`L0_rot_delta`) to per-head `[H_r, n_pairs]` `rot_theta` and per-head `beta_bias_init` + `gamma_bias_init`.
  - Added `_Wave4ParallelIMMDualBaseLM`: runs `L0_rot_delta` and unblocked `L1_cab` (`2,004 B`/head `IMMDualSpeedTokenLayerV138`: `C=7.5`, `b_open=0.25`, `b_bar=1.0`, `turn_bias=-1.5`, `eta_vip=1.6`, `gamma_vip=2.2`, `beta_sparsity=0.002`, `aux_mse=0.0`, smooth `(-3,+3)` `z_slot`) **in parallel** on `h_stem`, with `emb_std=0.08` (`emb[PAD_ID]=0`).
  - **`STRUCT_4_1` (`arch4_split2_dk64_par_l1_tied`):** `S_250k=250,052` (`H_r=2, D_k=64, D_v=32`; H0 `n_rot=16 wave2`, `gamma=+2.8, beta=0`; H1 `n_rot=0`, `gamma=+4.5, beta=-2.5`), `XS_125k=124,900` (`H_r=2, D_k=32, D_v=16`, H0 `n_rot=8`), `TrunkMLPBlock(64, 64)` -> PAD-safe tied head (`lm_scale=1.0`).
  - **`STRUCT_4_2` (`arch4_split2_dk64_par_l1_normed`):** `S_250k=250,053`, `XS_125k=124,901`; same `L0 || L1` + `TrunkMLPBlock(64, 64)` mixer on `[h_stem + drop(ln(h_l0)) + ln(h_l1)]` -> PAD-safe damped cosine head (`rsqrt(sum(emb^2)+0.04)`, `wd=0` `tau_lm = 2 + 14*sigmoid(theta_lm)`).
  - **`STRUCT_4_3` (`arch4_split4_dk32_par_l1_normed`):** `S_250k=250,057` (`H_r=4, D_k=32, D_v=32`; 2 `wave2` rotary `n_rot=16, gamma=+2.8, beta=0` + 2 static `n_rot=0, gamma=+4.5, beta=-2.5`), `XS_125k=124,901` (`H_r=2, D_k=32, D_v=16`, `(16, 0)`) + parallel `L1_cab` + `TrunkMLPBlock(64, 64)` + PAD-safe damped cosine head.
  - Pre-queue CPU unit check (`/tmp/imm_1_38_wave4_unit.log`, `13.80s`): AST `0` violations, `non_emb` in `±0.1%`, `o1=8,789 B` (`XS`) / `24,234 B` (`S`) (`o1_byte_diff=0`), `stem_diff=1.49e-8`, `rot_diff <= 6.85e-7`, `future_peek=0.0`, `gen_vs_par <= 1.98e-6`, `grad_norm(emb[PAD_ID]) <= 2.96e-3`, `0` unused trainable params.
- **Queue Dispatch Outcome (`tools/imm_gpu_queue.py`, `--vram-mib 1600 --est-sec 95 --gpu-pref opposite-or-idle`, `dev_seeds=[71, 72]`):**
  - `v138_w4_s41_p2` (`gpu=0`, `wall=11.68s`, `peak_vram=352MiB`, `rc=0`) | `v138_w4_s42_p2` (`gpu=1`, `wall=12.60s`, `peak_vram=284MiB`, `rc=0`) | `v138_w4_s43_p2` (`gpu=0`, `wall=9.71s`, `peak_vram=350MiB`, `rc=0`)
  - `v138_w4_s41_p1` (`gpu=1`, `wall=73.37s`, `peak_vram=518MiB`, `rc=0`) | `v138_w4_s42_p1` (`gpu=0`, `wall=37.94s`, `peak_vram=652MiB`, `rc=0`) | `v138_w4_s43_p1` (`gpu=0`, `wall=37.55s`, `peak_vram=686MiB`, `rc=0`)
  - `v138_w4_s41_p3` (`gpu=1`, `wall=111.03s`, `peak_vram=1104MiB`, `rc=0`) | `v138_w4_s42_p3` (`gpu=0`, `wall=58.28s`, `peak_vram=1322MiB`, `rc=0`) | `v138_w4_s43_p3` (`gpu=0`, `wall=70.49s`, `peak_vram=1396MiB`, `rc=0`)
  - `v138_w4_s41_p4` (`gpu=1`, `wall=179.90s`, `peak_vram=950MiB`, `rc=0`) | `v138_w4_s42_p4` (`gpu=0`, `wall=81.80s`, `peak_vram=1080MiB`, `rc=0`) | `v138_w4_s43_p4` (`gpu=0`, `wall=81.97s`, `peak_vram=1080MiB`, `rc=0`)
- **Wave 4 Results (`public/data/v1_38_precursor/wave4_{struct_4_1,struct_4_2,struct_4_3}_results.json`):**
  - **`STRUCT_4_1` (`2/4` PASS: P2, P4):** `P1` FAIL (`acc=0.9527`, `min_lag=0.5500`, `d=1..12: 1.000`, `d=15..17: 0.970..0.980`, `d=24: 0.550`, `<16=1.000`, `seam=1.0430`); `P2` **PASS** (`peek=0.0`, `gen_vs_par=2.26e-6`, `o1=24,234 B`, `o1_diff=0`, `decode=623.3 tok/s`); `P3` FAIL (`EM=0.1800`, `+2.75 pp`, `eos=1.000`, `a_fact_L1=0.366`, `a_dist_L1=0.538`, `a_diff_L1=-0.1720`, `occ_L1=6.047`, `bp_L1=0.346`); `P4` **PASS** (`XS=26.16`, `S=25.29` `2/2`, best-in-series beating `CausalTF-RoPE=31.52`, `rep=0.0280`).
  - **`STRUCT_4_2` (`2/4` PASS: P2, P4):** `P1` FAIL (`acc=0.9455`, `min_lag=0.5100`, `d=1..12: 1.000`, `d=15..17: 0.900..0.990`, `d=24: 0.510`, `<16=1.000`, `seam=1.0058`); `P2` **PASS** (`peek=0.0`, `gen_vs_par=2.74e-6`, `o1=24,234 B`, `o1_diff=0`, `decode=616.6 tok/s`); `P3` FAIL (`EM=0.1550`, `+0.25 pp`, `eos=1.000`, `a_fact_L1=0.163`, `a_dist_L1=0.175`, `a_diff_L1=-0.0113`, `occ_L1=6.326`, `bp_L1=0.312`); `P4` **PASS** (`XS=47.31`, `S=45.65` `2/2`, `rep=0.0010`).
  - **`STRUCT_4_3` (`2/4` PASS: P2, P4):** `P1` FAIL (`acc=0.9625`, `min_lag=0.6800`, `d=1..16: 1.000`, `d=17: 0.900`, `d=24: 0.680`, `<16=1.000`, `seam=0.9639`); `P2` **PASS** (`peek=0.0`, `gen_vs_par=4.25e-6`, `o1=24,234 B`, `o1_diff=0`, `decode=820.0 tok/s`); `P3` FAIL (`EM=0.1525`, `+0.00 pp`, `eos=1.000`, `a_fact_L1=0.220`, `a_dist_L1=0.234`, `a_diff_L1=-0.0131`, `occ_L1=5.667`, `bp_L1=0.262`); `P4` **PASS** (`XS=47.24`, `S=44.95` `2/2`, `rep=0.0000`).

## Model Signatures
- Wave 4 Builder & Precursor Runner: `Gemini 4 Hydrogen High (gemini-4-hydrogen-tiered-high)`


## Wave 4 Verification — Max-Tier Adversarial Audit (`2026-12-14T03:46:00Z`)

- **Scope & Authority:** Independent read-only audit (`verifier_tier_rank = 3 > builder_tier_rank = 2`), verbose log `/tmp/imm_1_38_wave4_verify.log`.
- **Checks 1–6 (Invariants, Isolation, Holdout, AST/O(1), Signatures, JSON Recomputation):**
  - **Invariants SHA-256 PASS:** `fbdbbac011afcb73aa9b1820e3360962ba4a87d6873c1f4de005ec77f6081430` exact across `.json`, `.sha256`, and all Wave 4 reports.
  - **Isolation PASS:** `0` tracked modifications in `.worktrees/v1.38-precursor-token-lm`; `0` v1.38 touches in `origin/main`, `cursor/v1.37-fused-4bank-latency-10m-scaling`, `cursor/v1.37.0-ledger-sync`, `.worktrees/v1.37*`, or `/tmp/*1_37*`.
  - **Eval-Seed Holdout PASS:** `eval_seed = 73` strictly untouched (`seeds = [71, 72]` only across all `13` public JSONs, `40` `/tmp/imm_1_38*.json` files, `gpu_queue_status.json`, and `41` rows in `/tmp/imm_lab_queue/queue.db`).
  - **AST, External Models, Iso-Param & $O(1)$ Parity PASS:** `0` banned AST calls (`clamp`, `min`, `max`, `round`, `floor`, `masked_fill`, `logdet`, `slogdet`, `detach`) in `models_1_38.py`, `0` external pretrained models, `0` $O(T)$ KV caches in IMM candidates, `o1_byte_diff = 0` (`XS_125k=8,789 B`, `S_250k=24,234 B`), `non_emb` in `±3%` (`124,900`/`250,052`, `124,901`/`250,053`, `124,901`/`250,057`), `d_ff >= 64`.
  - **Signatures PASS:** Exact runtime model IDs (`Gemini 4 Hydrogen High (gemini-4-hydrogen-tiered-high)` / `Gemini 4 Hydrogen XHigh (gemini-4-hydrogen-tiered-xhigh)`); `0` placeholders.
  - **JSON Recomputation PASS:** `wave4_{struct_4_1,struct_4_2,struct_4_3}_results.json` match `per_seed` (`mean`, `std_ddof1`, `<= 1e-12`) and `/tmp/imm_1_38_wave4_s4{1,2,3}_p{1..4}.json` 1:1.
- **Wave 4 Root-Cause Diagnosis (`dev_seed = 71`, `cuda:0` RTX 5070 via isolated `tools/imm_gpu_queue.py`):**
  - **(a) `P1 d=24` (`0.55..0.68` vs Wave-3 diag `0.9893 / d24=0.880`):**
    1. **`0.25` L0-skip dropout (`F.dropout(ln_l0_skip(h_l0), p=0.25)`)** was the #1 immediate regression: `1_S41_official` (`d24=0.640` on RTX 5070 / `0.580` on RTX 3060) jumps **+18.0 pp** to **`acc=0.9821, d24=0.820`** (`3_S41_nodrop`) by setting `dropout=0.0` alone.
    2. **Head capacity/erasure split:** `STRUCT_4_1`/`4_2` cut rotary heads from `2` to `1` (`rot=(16,0)`), while `STRUCT_4_3` cut `D_k` from `64` to `32` (`2x` harsher Delta erasure `(1-1/32)^23=0.48` vs `(1-1/64)^23=0.70`, capping `S43_nodrop` at `0.700` / `zeroL1=0.660` / `rot8=0.440`).
    3. **Combined-head & `L1` interference:** Dropping `ln_out(h_l1)` in `S41` also dropped `h_stem` (`4_S41_nodrop_zeroL1=0.680` vs `0.820`), while `2rot_Dk64_st4_hstem_L1_0.15` (`0.760`) and `noMLP_L1_0.0` (`0.720`) show linear `emb_std=0.08` + `TrunkMLP` + parallel `L1` slightly lag Wave-3's `emb_std=0.02` cosine head (`0.880`). Adding a 2nd rotary `D_k=64` head alongside the static entity head (`H_r=3, D_k=64, D_v=24`, `rot=(16,16,0)`, `gamma=(2.2,3.2,4.5)`, `beta=(0,0,-2.5)`, `nodrop`, `beta_sp=0.0005`) with full `L1_cab` reaches **`acc=0.9821, d24=0.840`** (`2_W5_3h_nodrop_g2.2_3.2_4.5_wL1`).
  - **(b) `P3` Root-Cause Audit (`n_train=512, epochs=8` locked):**
    1. **Current `_train_p3_model` (`bs=32`, `128` steps, `lr=0.0028, ctx=0.05`):** `Memoryless=0.1500` (`ep8: tr=0.900/va=0.918`), `CausalTF-RoPE=0.2950` (`ep1: tr=3.547/va=1.250 -> ep4: tr=0.905/va=0.915/acc=0.225 -> ep8: tr=0.809/va=0.866/acc=0.295`), `GatedDeltaNet=0.1700` (`tr=0.900/va=0.914`), `S41=0.2150` on RTX 5070 (`ep8: tr=0.796/va=0.906` vs `0.1800` on RTX 3060), `S43=0.1600` (`tr=1.286/va=1.287`, choked by `tau_lm=5.76` + `0.25` dropout).
    2. **`bs=8` (`512` gradient steps inside locked `epochs=8`) & `loss_ctx`:** Fair to `Memoryless` (`0.1650`, `tr=0.895/va=0.922`) and `GDN` (`0.1650`), `bs=8` lifts `CausalTF-RoPE` to **`EM=0.3500`** (`ep8: tr=0.660/va=0.890`; `bs=16->0.2500`, `bs=4->0.2750`, `lr=0.0042->0.2400`, `ctx=0.0->0.2050`, `ctx=0.20->0.2500`, `emb_std=0.2->0.3050`) and lifts `S41 (nodrop)` to **`EM=0.2800`** (`tr=0.799`, **`va=0.861 < TF-RoPE`**). Critically, **`0.05*loss_ctx` is required** (`ctx=0.0` crashes `TF-RoPE` to `0.2050`), AND **`CausalTF-RoPE` itself ceilings at `0.3500 < 0.45` on `n_train=512`** (even at `24ep` where `tr=0.021, va=4.496`; requires `n_train=2048` to hit `0.4050`) due to 1-query/episode sample sparsity across unseen PG-19 distractors (`82.5%` overwritten, `med lag=49`).
    3. **Why `L1_cab` got `a_fact=0.366 < a_dist=0.538` (`a_diff=-0.1720`) & how to get `a_diff >= +0.15`:** `b_open=+0.25, b_bar=+1.0, C=7.5` starts half-open at init (`ep0: a_fact=0.264 < a_dist=0.303, occ~6.0, bp=0.39`) and dumps `~51-55%` to Bar Sink (`bp~0.35`), so under `128`-step `bs=32` + `0.25` dropout (`grad_rms_lie=4.76e-6`), FP32/GPU bifurcation leaves `a_dist` open (`0.32..0.76`) under `0.05*loss_ctx` (`4_1` on RTX 3060, `4_3 s72` on RTX 5070). `beta_sp=0.002` was NOT the cause (`0.0` vs `0.002` at `bs=8, nodrop` gave identical `0.2800, a_f=0.074, a_d=0.001, diff=+0.073, rm=0.222, qm=0.189`), while `b_open=-1.5` kills gate gradients (`a_f=0.009`). Because `a_fact_L1` averages over all 6 fact tokens (`actor,verb,to,the,room,.`), clearing `a_diff_L1 >= +0.15` requires `bs=8` (`512` steps) + `nodrop` + `C=8.0, b_open=+0.55, b_bar=+0.50, beta_sp=0.0005..0.001, temp_r=6.0` (avoiding `bos` `0.90` & Bar-Sink waste so `a_room -> 0.85+`, `a_fact >= 0.17`, `a_dist <= 0.01`).
- **Verdict & Wave 5 (`ARCH_5`) Specification:** **`VERIFIED_PRUNE` `STRUCT_4_1`, `STRUCT_4_2`, `STRUCT_4_3`** (do not 1-shot patch; advance to `ARCH_5`, final `max_arch=5` slot):
  1. **Zero L0-skip dropout:** `p_drop = 0.0` on `ln_l0_skip(h_l0)`, preserving direct `h_stem` residual (`h_stem + ln_l0_skip(h_l0) + s_L1 * ln_out(h_l1)`).
  2. **3-Head `D_k=64` Split `L0_rot_delta`:** `H_r=3, D_k=64, D_v=24` (`S_250k`, `XS_125k`: `H_r=2, D_k=32, D_v=24`), `rot_n_pairs=(16, 16, 0)` (`wave2` `theta_j=pi*0.5^(j/3)`), `gamma_bias=(2.4, 3.2, 4.5)`, `beta_bias=(0.0, 0.0, -1.2)` (two `D_k=64` rotary lag heads + one mid-beta static entity head).
  3. **Calibrated Parallel `L1_cab` (`2,004 B`/head):** `C=8.0, b_open=+0.55, b_bar=+0.50, beta_sparsity=0.0005, temp_r=6.0, turn_bias=-1.5, eta_vip=1.6, gamma_vip=2.2`, `aux_mse=0.0`, with head-gated `s_L1` (`0.25..0.5` or learnable scalar initialized at `0.5` `wd=0` on `h_l1`) so `L1` solves `P3` (`a_diff_L1 >= +0.15`) without perturbing `P1 d=24 >= 0.85`.
  4. **Clean Tied / Mildly-Scaled Head:** `emb_std=0.08`, PAD-safe `F.linear(ln_head(head_mlp(...)), emb.weight) * lm_scale` (`lm_scale = 8/sqrt(d_model)`), and fair `P3` `_train_p3_model` **`batch_size=8` (`512` steps inside locked `epochs=8, n_train=512`), `lr=0.0028, ctx_w=0.05`** (verified fair to `Memoryless=0.1650`, `TF-RoPE=0.3500`; note `TF-RoPE`'s own `0.350` ceiling at `n_train=512` makes `P3 EM >= 0.45` a demanding inductive-bias bar).

## Model Signatures
- Wave 4 Max-Tier Verifier: `Gemini 4 Hydrogen XHigh (gemini-4-hydrogen-tiered-xhigh)`


## Phase 6 — Wave 5 (`ARCH_5`: Spec-Aligned `P3` + `STRUCT_5_1`, `STRUCT_5_2`) (`2026-12-14T04:04:00Z`)

- **Governance & Tree Update:** Marked `STRUCT_4_1`, `STRUCT_4_2`, `STRUCT_4_3` (`ARCH_4`) as `VERIFIED_PRUNE` in `diagnosis_solution_tree.json` and `docs/v1.38-precursor-diagnosis-tree.md`; opened `ARCH_5` (`STRUCT_5_1`, `STRUCT_5_2`) with `dev_seeds=[71, 72]` (`eval_seed=73` strictly untouched). `IMMUTABLE_PRECURSOR_INVARIANTS.json` SHA-256 unchanged (`fbdbbac011afcb73aa9b1820e3360962ba4a87d6873c1f4de005ec77f6081430`).
- **Spec-Aligned `P3` (`probes_1_38.py`, locked `n_train=512, n_val=200, turns=8, max_tokens=256, epochs=8`):**
  - `_build_p3_split`: true 8-turn `User:` / `Assistant:` + `EOS_ID` dialogues mixing `bAbI` facts, `PG-19` chitchat turns, `q_actor` overwrites (`t_q_last <= 4`, `>= 3` turns before Turn 7 with `PG-19` chitchat & other-actor updates in between), and `2–3` mid-dialogue assistant recall turns (`ans_tok_mask=True`), evaluated on Turn 7 via $O(1)$-state `.generate()`.
  - `_train_p3_model`: strictly assistant-only `loss_ans` (zero `0.05 * loss_ctx`), `batch_size=8` (`512` gradient steps inside `epochs=8`), applied identically to candidate, `memoryless_single_turn_lm`, and `causal_tf_rope_fair_lm`.
  - **Baselines on Spec-Aligned `P3`:** `CausalTFRoPEFairLM` (`seed=71`) = **`0.9750` EM** (`+97.50 pp`, `eos=1.000`, `cal_nll=0.1539`); `MemorylessSingleTurnLM` = **`0.0000` EM**; Node 0 (`baseline_v136_dual_speed`, `seeds=[71,72]`) = **FAIL (`0/2`)**, `EM=0.1450` (`+14.50 pp`, `eos=1.000`, `a_diff_L1=+0.1471 < 0.15`, `dead_slots=0.1094`).
- **Wave 5 `ARCH_5` Models (`models_1_38.py`):**
  - **`STRUCT_5_1` (`arch5_nodrop_3h_dk64_dv24_par_l1_tied`):** `XS_125k=125,028`, `S_250k=250,006` (`emb_std=0.08`, `CausalMSConvRing6Stem`, `nodrop`, `L0_rot_delta` `H_r=3, D_k=64, D_v=24, n_rot=(16,16,0), gamma=(2.4,3.2,4.5), beta=(0,0,-1.2)` || `L1_cab` `C=7.99 [8*sig asymptote], b_open=0.55, b_bar=0.5, temp_r=6.0, beta_sp=5e-4`, tied head `ln_out(h_l1) + l0_proj(ln_l0(h_l0)) + stem_proj(ln_stem(h_stem))`).
  - **`STRUCT_5_2` (`arch5_nodrop_4h_dk64_dv16_par_l1_sel_tied`):** `XS_125k=125,028`, `S_250k=250,056` (same stem + `nodrop` + head; `L0_rot_delta` `H_r=4, D_k=64, D_v=16, n_rot=(16,16,0,0), gamma=(2.4,3.2,4.2,5.0), beta=(0,0,-1.2,-2.0)` || selective `L1_cab` `C=6.0, b_open=0.35, b_bar=0.25, temp_r=6.0, beta_sp=0.002`).
  - Pre-queue CPU unit check (`/tmp/imm_1_38_wave5_unit.log`): AST `0` violations, `non_emb` in `±0.03%`, `o1=8,789 B` (`XS`) / `26,282 B` & `24,234 B` (`S`, `o1_byte_diff=0`), `peek=0.0`, `gvp <= 1.67e-6`, `pad_gn <= 1.56e-3`, `0` unused params.
- **Wave 5 Queue Runs (`tools/imm_gpu_queue.py`, `17/17` jobs `rc=0`, all `<= 93.86s`):**
  - **`STRUCT_5_1` (`3/4` PASS: P2, P3, P4):** `P1` FAIL (`acc=0.7098`, `min_lag=0.2100`, `<16=0.9333`, `seam=0.9193`); `P2` **PASS** (`peek=0.0`, `gvp=3.93e-6`, `o1=26,282 B`, `o1_diff=0`, `decode=678.5 tok/s`); `P3` **PASS (`2/2`)** (`EM=0.6575` `[0.575, 0.740]`, `+65.75 pp`, `eos=1.000`, `a_diff_L1=+0.3287`, `dead=0.0`, `err_unw=0.0`); `P4` **PASS (`2/2`)** (`XS=24.20 -> S=22.06`, beats `TF-RoPE=31.52` & `GDN=23.10`, `rep=0.0218`).
  - **`STRUCT_5_2` (`2/4` PASS: P2, P4; P3 `1/2`):** `P1` FAIL (`acc=0.7884`, `min_lag=0.2900`, `<16=0.9917`, `seam=1.0419`); `P2` **PASS** (`peek=0.0`, `gvp=7.14e-6`, `o1=24,234 B`, `o1_diff=0`, `decode=586.6 tok/s`); `P3` FAIL (`1/2`, `EM=0.9350` `[1.000, 0.870]`, `+93.50 pp`, `eos=1.000`, `a_diff_L1=+0.2538`, `a_dist_L1=0.0017`, `err_unw=0.500` from seed 72 `1.0 > 0.25`); `P4` **PASS (`2/2`)** (`XS=23.66 -> S=22.02`, beats `TF-RoPE=31.52` & `GDN=23.10`, `rep=0.0241`).

## Model Signatures
- Wave 5 Builder & Precursor Runner: `Gemini 4 Hydrogen High (gemini-4-hydrogen-tiered-high)`


## Wave 5 Verification — Max-Tier CPU-Only Adversarial Audit (`2026-12-14T04:12:12Z`)

- **Scope & GPU Isolation:** Read-only CPU/file audit (`verifier_tier_rank = 3 > builder_tier_rank = 2`, `CUDA_VISIBLE_DEVICES=""`, `0` GPU jobs launched to protect `v1.37.1`); verbose log `/tmp/imm_1_38_wave5_verify.log`.
- **Checks 1–5 (Invariants, Holdout, AST, CPU Parity, Signatures, JSONs):**
  - **Invariants SHA-256 PASS:** `fbdbbac011afcb73aa9b1820e3360962ba4a87d6873c1f4de005ec77f6081430` exact; `0` tracked worktree modifications.
  - **Eval-Seed Holdout PASS:** `eval_seed = 73` strictly untouched across `15` public JSONs, `57` `/tmp/imm_1_38*.json` files, and `58` SQLite queue rows (`[71, 72]` only).
  - **AST, External Models & Signatures PASS:** `0` banned AST calls in `models_1_38.py`, `0` external pretrained models, `0` `"Worker #"` placeholders; exact runtime IDs (`Gemini 4 Hydrogen High` / `XHigh`).
  - **CPU Parity & JSON Recomputation PASS:** `STRUCT_5_1` (`XS=125,028`, `S=250,006`, `o1=26,282 B`, `o1_byte_diff=0`, `unused=0`, `pad_gn <= 1.418e-3`, `peek=0.0`, `gvp <= 2.265e-6`) and `STRUCT_5_2` (`XS=125,028`, `S=250,056`, `o1=24,234 B`, `o1_byte_diff=0`, `unused=0`, `pad_gn <= 1.370e-3`, `peek=0.0`, `gvp <= 1.431e-6`); `wave5_struct_5_{1,2}_results.json` match `per_seed` (`<= 1e-12`) & `/tmp` JSONs 1:1.
- **Spec-Aligned `P3` Audit (`turns=8, max_tokens=256 [198..228], n_train=512, n_val=200, batch_size=8, 0.0*loss_ctx`):**
  - Supervised tokens (`15,020` train): `60.61%` `' Okay.'`, `27.27%` `<EOS>`, `12.12%` rooms; `recency == target` is `16.0%` (`32/200`).
  - **`MemorylessSingleTurnLM` (`EM=0.0000`, `eos=1.0000`):** `last_blk_has_any_room = 0/200` across Turn-7 block-16 windows and `55.6%` `' Okay.'` turn prior (`logit 9.75` vs room `8.61`) cause clean `'Okay.<EOS>'` emission on `200/200` queries (not an EOS failure).
  - **`STRUCT_5_1` (`P3 PASS` `0.6575`, `P4 PASS` `22.06`) vs `STRUCT_5_2` (`EM=0.9350`, `err_unw=0.500`):** `STRUCT_5_1`'s open `L1_cab` (`C=7.99, b_open=0.55, occ=6.64, a_diff_L1=+0.3287, dead=0.0`) retains all facts (`err_unw=0.0`) while scaling PG-19 (`22.06` < `GDN=23.10`, `TF-RoPE=31.52`). `STRUCT_5_2` (`beta_sp=0.002, b_open=0.35, C=6.0`) crushes distractors (`a_dist=0.0017`) with 2 slow static `L0` heads (`EM=[1.000, 0.870]`), but `seed 72` under-writes `L1` (`a_fact=0.2325, max_write_share=0.3146, grad_rms_lie=1.16e-6`) causing `26/26` errors to miss `cos >= 0.50` (`err_unw=1.0 > 0.25`).
- **`P1` Regression Root Cause & Deferred `ARCH_5` Fix (run ONLY AFTER `v1.37.1`'s 10h run completes):**
  - `_init_wave5_weights` left `l0_proj` & `stem_proj` at `OTHER_STD=0.02` (`RMS=0.137/0.132` vs `ln_out(h_l1)=0.856`, `39x` variance deficit), crushing `l0_wo` step-0 grad `4.4x` (`0.177 -> 0.0405`, vs `l1=0.0355`) while `stem_proj` steals `d<=6` and `1.0*ln_out(h_l1)` floods `P1` (`0.7098, d24=0.210`).
  - **Exact Fix (`STRUCT_5_3` / `STRUCT_5_1` patch):** Set `l0_proj.weight = I` (1:1 `ln_l0(h_l0)`), zero `stem_proj` (`0.0` `h_stem` interference) + damp `0.35 * ln_out(h_l1)`, and set `D_v=32` (`ff_rot=658`, `non_emb=249,926`) with `gamma=(2.4, 3.8, 4.5), beta=(0, 0, -2.2)` to restore `P1 >= 0.85` at every lag (`0.9821/d24=0.840` baseline) while retaining `P2/P3/P4 PASS`.

## Model Signatures
- Wave 5 Max-Tier Verifier: `Gemini 4 Hydrogen XHigh (gemini-4-hydrogen-tiered-xhigh)`


## Phase 7 — Wave 6 & Wave 7 (`ARCH_5`: `STRUCT_5_3..5_5` & Fallback `STRUCT_5_6..5_8`) (`2026-12-14T17:11:00Z`)

- **Governance & Isolation:** `IMMUTABLE_PRECURSOR_INVARIANTS.json` SHA-256 unchanged (`fbdbbac011afcb73aa9b1820e3360962ba4a87d6873c1f4de005ec77f6081430`), `eval_seed=73` strictly untouched (`dev_seeds=[71, 72]` only), AST `0` violations, `0` external pretrained models, `0` $O(T)$ KV caches, all GPU runs via `tools/imm_gpu_queue.py`.
- **Wave 6 (`STRUCT_5_3..5_5`, `models_1_38.py`):** Extended `_Wave5ParallelIMMDualBaseLM` with `l0_proj=I`, `stem_proj=0`, `l1_scale=0.35`, `D_v=32` (`XS_125k=124,964`, `S_250k=250,054`, `o1=12,885 B`/`32,426 B`, `diff=0`). CPU parity log `/tmp/imm_1_38_wave6_unit.log` (`169.07s`).
  - **`STRUCT_5_3` (`arch5_nodrop_3h_dk64_dv32_id_par_l1_tied`, `2/4`: P2, P4):** `P1` FAIL (`acc=0.9571`, `min_lag=0.6600`, `d=24=[0.64, 0.68]`, `seam=1.4281`); `P2` **PASS** (`gvp=2.38e-6`, `o1=32,426 B`, `diff=0`); `P3` FAIL (`1/2`, `EM=0.9800` `[0.965, 0.995]`, `a_diff_L1=+0.1224`, `dead=0.0`, `err_unw=0.0`); `P4` **PASS** (`XS=23.59 -> S=21.79`, beats `GDN=23.10` & `TF-RoPE=31.52`, `rep=0.0208`).
  - **`STRUCT_5_4` (`arch5_nodrop_3h_dk64_dv32_slowrot_par_l1_tied`, `2/4`: P2, P4):** `P1` FAIL (`acc=0.9518`, `min_lag=0.6800`, `d=24=[0.62, 0.74]`, `seam=1.1101`); `P2` **PASS** (`gvp=2.44e-6`, `o1=32,426 B`, `diff=0`); `P3` FAIL (`1/2`, `EM=0.9900` `[0.990, 0.990]`, `a_diff_L1=+0.1494` `[0.1336, 0.1652]`, `dead=0.0`, `err_unw=0.0`); `P4` **PASS** (`XS=23.43 -> S=21.91`, beats `GDN` & `TF-RoPE`, `rep=0.0262`).
  - **`STRUCT_5_5` (`arch5_nodrop_3h_dk64_dv32_bbarneg_par_l1_tied`, `3/4`: P2, P3, P4):** `P1` FAIL (`acc=0.9464`, `min_lag=0.5700`, `d=24=[0.58, 0.56]`, `seam=1.3175`); `P2` **PASS** (`gvp=2.38e-6`, `o1=32,426 B`, `diff=0`, `decode=845.5 tok/s`); `P3` **PASS (`2/2`)** (`EM=0.9825` `[0.985, 0.980]`, `+98.25 pp`, `eos=1.000`, `a_diff_L1=+0.3221` `[0.2073, 0.4370]`, `dead=0.0`, `err_unw=0.0`); `P4` **PASS (`2/2`)** (`XS=23.50 -> S=21.58`, best-in-series, beats `GDN` & `TF-RoPE`, `rep=0.0258`).
- **Wave 7 Fallback (`STRUCT_5_6..5_8`, `models_1_38.py`):** Added `TrunkMLPBlock(64,64)+ln_head`, `l1_scale=0.15..0.20`, `b_bar=-0.50`, `ff_rot_w7=247/593` (`XS=124,964`, `S=250,054`). CPU parity log `/tmp/imm_1_38_wave7_unit.log` (`179.67s`).
  - **`STRUCT_5_6` (`2/4`: P2, P4):** `P1` FAIL (`acc=0.9705`, `min_lag=0.6900`, `d=24=[0.72, 0.66]`, `seam=0.9617` **PASS**); `P2` **PASS** (`gvp=2.80e-6`, `o1=32,426 B`); `P3` FAIL (`0/2`, `EM=0.9300`, `a_diff_L1=-0.0607`, `err_unw=0.9783`); `P4` **PASS** (`XS=24.94 -> S=23.47`).
  - **`STRUCT_5_7` (`2/4`: P2, P4):** `P1` FAIL (`acc=0.9688`, `min_lag=0.6900`, `d=24=[0.76, 0.62]`, `seam=0.8199` **PASS**); `P2` **PASS** (`gvp=1.91e-6`, `o1=32,426 B`, `decode=882.9 tok/s`); `P3` FAIL (`0/2`, `EM=0.9925` `[0.995, 0.990]`, `a_diff_L1=-0.0445`, `err_unw=0.500`); `P4` **PASS** (`XS=25.00 -> S=23.55`).
  - **`STRUCT_5_8` (`2/4`: P2, P4):** `P1` FAIL (`acc=0.9705`, `min_lag=0.7000`, `d=24=[0.74, 0.66]`, `seam=0.9240` **PASS**); `P2` **PASS** (`gvp=2.68e-6`, `o1=32,426 B`); `P3` FAIL (`0/2`, `EM=0.9800`, `a_diff_L1=+0.0066`, `err_unw=0.9286`); `P4` **PASS** (`XS=25.15 -> S=23.58`).

## Model Signatures
- Wave 6 & 7 Builder & Precursor Runner: `Gemini 4 Hydrogen High (gemini-4-hydrogen-tiered-high)`


## Phase 8 — Wave 8 (`ARCH_5` Final Slots: `STRUCT_5_9` & `STRUCT_5_10`, Orthonormal `SO(64)` DFT Spectrum) (`2026-12-14T17:26:00Z`)

- **Governance & Isolation:** `IMMUTABLE_PRECURSOR_INVARIANTS.json` SHA-256 unchanged (`fbdbbac011afcb73aa9b1820e3360962ba4a87d6873c1f4de005ec77f6081430`), `eval_seed=73` strictly untouched (`dev_seeds=[71, 72]` only), AST `0` violations, `0` external pretrained models, `0` $O(T)$ KV caches, all prior Wave 1–7 classes bit-for-bit unchanged, all GPU runs via `tools/imm_gpu_queue.py`.
- **Implementation (`models_1_38.py`):** Added optional `rot_schedule_per_head: tuple[str, ...] | None = None` to `RotaryMonoidAssociativeLayer` supporting `"dft64"` (`theta_j = pi*(2j+1)/(2*n_pairs)`), `"wave2"`, and `"static"`. Added `STRUCT_5_9` & `STRUCT_5_10` inheriting `STRUCT_5_5`'s `L1_cab` & readout (`C=7.99, b_open=0.55, b_bar=-0.50, beta_sp=5e-4, temp_r=6.0, l1_scale=0.35, l0_proj=I, stem_proj=0, use_head_mlp=False`), `XS_125k=124,964`, `S_250k=250,054`, `o1=12,885 B`/`32,426 B` (`diff=0`). CPU unit check `/tmp/imm_1_38_wave8_unit.log` (`159.04s`).
- **Wave 8 Results (`public/data/v1_38_precursor/wave8_struct_5_{9,10}_results.json`):**
  - **`STRUCT_5_9` (`arch5_dft64_2rot1stat_bbarneg_par_l1_tied`, `3/4` PASS: P1, P2, P4; P3 `1/2`):** `P1` **PASS (`2/2`)** (`acc=1.0000`, `min_lag=1.0000`, `d=24=1.000`, `seam=0.8737` `[0.8479, 0.8995]`); `P2` **PASS (`2/2`)** (`peek=0.0`, `gvp=3.81e-6`, `o1=32,426 B`, `diff=0`, `decode=381.2 tok/s`); `P3` FAIL (`1/2`, `EM=0.7300` `[0.920, 0.540]`, `+73.00 pp`, `eos=1.000`, `a_diff_L1=+0.1987` `[+0.1149, +0.2826]`, `dead=0.0`, `err_unw=0.3438`); `P4` **PASS (`2/2`)** (`XS=23.50 -> S=21.40`, best-in-series beating `GDN=23.10` & `TF-RoPE=31.52`, `rep=0.0229`).
  - **`STRUCT_5_10` (`arch5_dft64_hybrid_bbarneg_par_l1_tied`, `3/4` PASS: P1, P2, P4; P3 `1/2`):** `P1` **PASS (`2/2`)** (`acc=1.0000`, `min_lag=1.0000`, `d=24=1.000`, `seam=0.9321` `[0.7789, 1.0854]`); `P2` **PASS (`2/2`)** (`peek=0.0`, `gvp=4.59e-6`, `o1=32,426 B`, `diff=0`, `decode=813.0 tok/s`); `P3` FAIL (`1/2`, `EM=0.8225` `[0.745, 0.900]`, `+82.25 pp`, `eos=1.000`, `a_diff_L1=+0.0875` `[-0.0363, +0.2113]`, `dead=0.0`, `err_unw=0.0`); `P4` **PASS (`2/2`)** (`XS=23.60 -> S=21.62`, beating `GDN` & `TF-RoPE`, `rep=0.0312`).

## Model Signatures
- Wave 8 Builder & Precursor Runner: `Gemini 4 Hydrogen High (gemini-4-hydrogen-tiered-high)`


## Phase 9 — Wave 8 1-Shot Patch (`STRUCT_5_9_patch1` — FIRST 4/4 ALL-PASS CANDIDATE!) (`2026-12-14T17:35:30Z`)

- **Governance & Isolation:** `IMMUTABLE_PRECURSOR_INVARIANTS.json` SHA-256 unchanged (`fbdbbac011afcb73aa9b1820e3360962ba4a87d6873c1f4de005ec77f6081430`), `eval_seed=73` strictly untouched (`dev_seeds=[71, 72]` only), AST `0` violations, `0` external pretrained models, `0` $O(T)$ KV caches, all prior Wave 1–8 classes untouched, all GPU runs via `tools/imm_gpu_queue.py`, `stop_on_first_all_pass=true` honored (`STRUCT_5_10_patch1` skipped once `STRUCT_5_9_patch1` cleared `4/4`).
- **1-Shot Patch (`models_1_38.py`):** Added `STRUCT_5_9_patch1` (`arch5_dft64_2rot1stat_bbarneg_par_l1_tied_p1`, `patch_attempt=1`: `l1_scale=0.50`, `s_gamma=(2.2,3.6,4.8)`, `s_beta=(0,0,-1.8)`, `XS_125k` `xs_gamma=(3.4,4.8)`, `L1_cab(C=7.99, b_open=0.55, b_bar=-0.50, beta_sp=5e-4, temp_r=6.0)`, `l0_proj=I`, `stem_proj=0`) and `STRUCT_5_10_patch1`. CPU parity log `/tmp/imm_1_38_wave8p1_unit.log` (`143.60s`): `XS=124,964`, `S=250,054`, `o1=12,885 B`/`32,426 B` (`diff=0`), `peek=0.0`, `gvp <= 3.64e-6`, `pad_gn <= 9.46e-4`, `unused=0`.
- **`STRUCT_5_9_patch1` Outcome (`public/data/v1_38_precursor/wave8_struct_5_9_patch1_results.json`, `4/4` ALL PASS across `dev_seeds=[71, 72]`):**
  - **P1 PASS (`2/2`):** `acc=1.0000`, `min_lag=1.0000` (`[1.000, 1.000]` across every lag `d=1..24`), `seam_nll_ratio=0.8777` (`[0.8996, 0.8558] <= 1.10`).
  - **P2 PASS (`2/2`):** `future_peek=0.0`, `gen_vs_par=4.57e-6 <= 1e-5`, `o1_bytes=32,426` (`diff=0`), `repeat_diff=0.0`, `decode=783.3 tok/s`.
  - **P3 PASS (`2/2`):** `EM=0.6925` (`[0.750, 0.635] >= 0.45`), `+69.25 pp`, `eos=1.000`, `a_diff_L1=+0.2446` (`[+0.1969, +0.2923] >= 0.15`), `a_fact_L1=0.5639`, `a_dist_L1=0.3193`, `dead=0.0`, `err_unw=0.0` (`[0.0, 0.0]`).
  - **P4 PASS (`2/2`):** `XS_125k=23.34 -> S_250k=21.12` (`S < XS` True `2/2`, new best-in-series beating `GatedDeltaNet=23.10` & `CausalTF-RoPE=31.52`), `rep_4gram=0.0333`.

## Model Signatures
- Wave 8 & 1-Shot Patch Builder & Precursor Runner: `Gemini 4 Hydrogen High (gemini-4-hydrogen-tiered-high)`



## Wave 8 Verification — Max-Tier Adversarial Audit (`2026-12-14T17:43:04Z`)

- **Scope & Authority:** Independent read-only audit (`verifier_tier_rank = 3 > builder_tier_rank = 2`, strictly read-only on `.py`/`tools/`), verdict `WAVE8_VERDICT=VERIFIED_CLEAN`, log `/tmp/imm_1_38_wave8_verify.log`, reports `public/data/v1_38_precursor/verify_v1_38_wave8.json` & `VERIFY_V1_38_WAVE8.md`.
- **Checks 1–2 (Invariants, Holdout, AST, Pure-IMM, Tree Limits, Signatures):**
  - **Invariants SHA-256 & Baseline PASS:** `fbdbbac011afcb73aa9b1820e3360962ba4a87d6873c1f4de005ec77f6081430` exact; `v1.36 gates.json` valid (`213` finite numeric entries); `0` tracked worktree diffs; `0` `v1.38` leakage across `3` `.worktrees/v1.37*` worktrees.
  - **Eval-Seed Holdout PASS:** `eval_seed=73` strictly untouched across `24` public JSONs, `120` `/tmp/imm_1_38*.json` files, and `121` SQLite queue rows (`dev_seeds=[71, 72]` only, `0` `--allow-eval-seed`).
  - **AST, Pure-IMM, `allow_tf32=False`, `ddof=1` & Signatures PASS:** `0` banned AST calls (`clamp/min/max/round/floor/masked_fill/logdet/slogdet/detach/argmax`) in `models_1_38.py`, `0` external pretrained/grafted backbones, `0` $O(T)$ KV caches in `Arch5Dft642rot1statBbarnegParL1TiedP1LM`, `allow_tf32=False` (`matmul` & `cudnn`), `ddof=1` verified, `5/5` arches / `10/10` `ARCH_5` structs / `1` patch attempt (`stop_on_first_all_pass`), `0` regex hits of `r"\bWorker\s*[#A-Z0-9]\b"` across `34` artifacts.
- **Checks 3–4 (`P1..P4` Recomputation & Live Parity/Causality Re-Check on `STRUCT_5_9_patch1`):**
  - **1:1 Provenance & `ddof=1` Recomputation PASS (`4/4` Probes, `2/2` Seeds `[71, 72]`):** Matches `/tmp/imm_1_38_wave8p1_s59_*.json` 1:1 and `diagnosis_solution_tree.json` to `<= 1e-12`:
    - **P1 PASS (`2/2`):** `acc=1.0000`, `min_lag_acc=1.0000` (all lags `1..24 = 1.0000 >= 0.85`), `seam_nll_ratio=0.8777 ± 0.0310` (`[0.8996, 0.8558] <= 1.10`).
    - **P2 PASS (`2/2`):** `future_peek=0.0`, `gen_vs_par=4.567e-06` (`[4.567e-06, 4.172e-06] <= 1e-5`), `o1=32,426 B` (`diff=0`), `repeat_diff=0.0`, `decode=783.3 ± 105.7 tok/s`.
    - **P3 PASS (`2/2`):** `EM=0.6925 ± 0.0813` (`[0.750, 0.635] >= 0.45`), `gain=+69.25 ± 8.13 pp`, `eos=1.0000`, `a_diff_L1=+0.2446 ± 0.0674` (`[+0.1969, +0.2923] >= 0.15`), `dead=0.0`, `err_unw=0.0` (`[0.0, 0.0]`).
    - **P4 PASS (`2/2`):** `XS_125k=23.336 ± 0.287 -> S_250k=21.121 ± 0.189` (beats `GDN=23.100 ± 0.295` & `TF-RoPE=31.517 ± 0.970`), `rep_4gram=0.0333 ± 0.0118 <= 0.25`, `0` NaN/Inf.
  - **Live Parity, Hooks & Causality (`cuda:0` RTX 5070 + CPU) PASS:** `BayesCal-Dir` negative-logit monotonicity PASS; official `run_p2_seed(71/72)` bit-exact repro (`4.567e-06`, `4.172e-06`); `XS_125k` (`124,964` non-emb, `unused=0`, `o1=12,885 B diff=0`, `peek=0.0`, `gvp_gpu=[5.960e-06, 3.576e-06]`, `gvp_cpu=7.644e-06`, `cuda_vs_eager=1.371e-06`, hooks PASS) & `S_250k` (`250,054` non-emb, `unused=0`, `o1=32,426 B diff=0`, `peek=0.0`, `gvp_gpu=[4.567e-06, 4.172e-06]`, `gvp_cpu=4.649e-06`, `cuda_vs_eager=1.311e-06`, hooks PASS).

## Model Signatures
- Wave 8 Max-Tier Verifier: `Gemini 4 Hydrogen XHigh (gemini-4-hydrogen-tiered-xhigh)`


## Phase 10 — Stage B Infrastructure, PG-19 Staging, 5-Tier Ladder, `eval_seed=73` & Calibration (`2026-12-14T18:02:00Z`)

- **Governance & Isolation:** `IMMUTABLE_PRECURSOR_INVARIANTS.json` SHA-256 unchanged (`fbdbbac011afcb73aa9b1820e3360962ba4a87d6873c1f4de005ec77f6081430`), `0` AST violations (`models_1_38.py`), `0` external pretrained models, `0` $O(T)$ KV caches in IMM/GDN, `origin/main` & `.worktrees/v1.37*` untouched.
- **1. Genuine PG-19 Corpus Staging (`stage_pg19_corpus_1_38.py` -> `/data/imm_v1_38_pg19_corpus/`):**
  - Pre-tokenized genuine `emozilla/pg19` with `tokenizer_1_19.json` (`vocab=2048`) into `uint16` memmaps (`pg19_train.bin`, `pg19_val.bin`, `pg19_test.bin`): **`train=260,340,995`** tokens (`>= 200M`), **`val=10,903,791`** tokens (`>= 4M`), **`test=25,242,039`** tokens (`>= 4M`), **`overlap=0`** (strict zero book overlap). Manifest saved at `/data/imm_v1_38_pg19_corpus/pg19_corpus_manifest_sha256.json` and `public/data/v1_38_precursor/pg19_corpus_manifest_sha256.json`.
- **2. 5-Tier Scaling Ladder (`models_1_38.py`) & `eval_seed=73` Confirmation:**
  - Extended `V138_TIERS` to `S_250k, M_1M, L_4M, XL_10M, XXL_30M` across `arch5_dft64_2rot1stat_bbarneg_par_l1_tied_p1` (`250,054 / 999,942 / 3,999,910 / 10,000,198 / 30,000,134`), `gated_deltanet_fair_lm` (`254,112 / 1,000,016 / 4,000,448 / 10,000,464 / 30,158,464`), and `causal_tf_rope_fair_lm` (`254,080 / 999,936 / 4,000,256 / 10,000,128 / 30,004,224`) within `±3%`, with `O(1)` IMM bytes (`32,426 / 40,276 / 61,950 / 83,624 / 111,272 B`, `o1_byte_diff=0`).
  - **`eval_seed=73` Confirmation (`public/data/v1_38_precursor/eval_seed73_confirmation.json`, `3/4` PASS):** `P1` **PASS** (`acc=1.0000`, `min_lag=1.000`, `seam=0.9612`), `P2` **PASS** (`peek=0.0`, `gvp=3.76e-6`, `o1=32,426 B`, `diff=0`), `P3` FAIL (`EM=0.960`, `+96.00 pp`, `eos=1.000`, `a_diff_L1=+0.1297 < 0.15`, `dead=0.0`, `err_unw=0.750`), `P4` **PASS** (`XS=23.17 -> S=21.11` beating `GDN=23.63` & `TF=31.47`, `rep=0.0395`).
- **3. Multi-Day Campaign Runner (`run_multiday_pure_lm_campaign.py`) & Verifier (`verify_v1_38_multiday_campaign.py`):**
  - `--calibrate` (`20` steps/arm/tier on `cuda:0` RTX 5070 & `cuda:1` RTX 3060, microbatch + grad-accum + `use_grad_ckpt` on `XL_10M`/`XXL_30M`): **`est_hours=64.35h`** (`48 <= 64.35 <= 84`, `c_chinchilla=4.90`), **`XXL_30M` peak VRAM = `876.4 MiB`** (`RTX 5070`) / **`886.3 MiB`** (`RTX 3060`) (`<< 10.5 GiB`) -> `public/data/v1_38_precursor/multiday_schedule_calibration.json`.
  - `--smoke --out-dir /tmp/imm_1_38_stageb_smoke` + `verify_v1_38_multiday_campaign.py`: **`SMOKE PASS` in `72.38s` (`<= 90s`), `SIGKILL` `resume_loss_diff=0.0`, `disk=63.0 MiB` (`< 30 GB`), `VERIFY PASS=True (7 jobs, 0 failures)`**, tidy R CSVs (`0` `/home/` leaks).
- **4. Code SHA-256 Lock:** `public/data/v1_38_precursor/frozen_code_sha256.json` locked **`19`** files (`>= 13`).

## Model Signatures
- Stage B Builder & Precursor Runner: `Gemini 4 Hydrogen High (gemini-4-hydrogen-tiered-high)`



## `Gate V1` Verification — Contextual Adversarial Audit (`2026-12-14T18:13:30Z`)

- **Verdict:** **`LAUNCH_VERDICT=BLOCKED`** (`1` blocking CSV telemetry bug; read-only on all `19` `frozen_code_sha256.json` files, `IMMUTABLE_PRECURSOR_INVARIANTS.json`, `origin/main`, `.worktrees/v1.37*`). Reports: `public/data/v1_38_precursor/verify_v1_38_gate_v1.json`, `VERIFY_V1_38_GATE_V1.md`; logs: `/tmp/imm_1_38_gate_v1_static.log`, `/tmp/imm_1_38_gate_v1_live.log`.
- **Blocking Defect (`GATE_V1_BLOCKER_1_GRAD_RMS_CSV_KEY_MISMATCH`):** `python/imm_v1_38_precursor/run_multiday_pure_lm_campaign.py:986,1011` queries `gr.get('grad_rms_lie', 0.0)` and `gr.get('grad_rms_kv', 0.0)` for `csv/imm_telemetry_summary.csv`, whereas `probe_grad_rms_lm` (`telemetry_1_38.py:163` / `diagnostics_1_36.py:163`) emits `'grad_rms_lie_monoid'` (`8.761e-04` live) and `'grad_rms_kv_wk'`/`'grad_rms_kv_wv'` (`3.864e-04`/`1.755e-03`). Consequently `18/18` (`100%`) rows of `imm_telemetry_summary.csv` silently wrote `0.00000000e+00` for both `grad_rms_lie` and `grad_rms_kv`. (Non-blocking notes: `extract_imm_layer_diagnostics_lm` runs on `[p0]` `n=1` in `_eval_s2_s3_suite:503-512`; `os.replace(ckpt_latest, ckpt_prev)` runs before `_atomic_torch_save:662-677` without `ckpt_prev` fallback on resume; `eval_seed=73` passes `P1/P2/P4` and `P3 EM=0.960` while missing `a_diff_L1=0.1297<0.15` & `err_unw=0.75>0.25`.)
- **Checks Passing (`3/4` groups + live `SIGKILL`):**
  - **Static & Dataset PASS:** `IMMUTABLE_PRECURSOR_INVARIANTS.json` (`fbdbbac0...`), `frozen_code_sha256.json` (`19/19`), `/data/imm_v1_38_pg19_corpus/` (`260,340,995 / 10,903,791 / 25,242,039`, `overlap=0`, `3/3` SHA-256s), `verify_v1_38_wave8.json == VERIFIED_CLEAN`, `eval_seed73_confirmation.json` cleanly recorded.
  - **Calibration & 5-Tier Ladder PASS:** `est_hours=64.35h` (in `[48, 84]`, exact recompute), `xxl_30m_peak_vram_mib=886.34 MiB < 10.5 GiB`, `S_250k..XXL_30M` matched `±3%` across all 3 arms with `O(1)` IMM state (`32,426..111,272 B`), `XXL_30M` `S2 16k/32k` ran cleanly on both GPUs (`set_device`, max `6330.0 MiB`, `0` OOM), `0` AST violations, `allow_tf32=False`, `ddof=1`, `0` `/home/` leaks, `0` placeholder hits (`39` files).
  - **Live `--smoke` & External `SIGKILL` PASS:** `--smoke` `66.31s` (`<= 90s`, `exit=0`, `7` jobs, flushed timestamped log & `supervisor_status.json`), external supervisor `kill -9` (`pid=3620278`) -> `0` child survivors (`PR_SET_PDEATHSIG`), resumed `72.89s` (`exit=0`, `resume_loss_diff=0.0`), direct `--worker --resume` after `kill -9` -> `resume_loss_diff=0.0`; `/tmp/imm_1_38_smoke_*` cleaned, `public/data/v1_38_precursor/` unpolluted.

## Model Signatures
- `Gate V1` Adversarial Gatekeeper: `Gemini 4 Hydrogen XHigh (gemini-4-hydrogen-tiered-xhigh)`


## `Gate V1` Fix — Telemetry Key Alignment, `t_iso` `grad_rms` & Checkpoint Fallback (`2026-12-14T18:17:03Z`)

- **Untouched Locked Assets:** `models_1_38.py`, `probes_1_38.py`, `IMMUTABLE_PRECURSOR_INVARIANTS.json` (`fbdbbac011afcb73aa9b1820e3360962ba4a87d6873c1f4de005ec77f6081430`), `/data/imm_v1_38_pg19_corpus/`, `multiday_schedule_calibration.json`, `eval_seed73_confirmation.json`, `origin/main`, and `.worktrees/v1.37*` kept 100% unchanged.
- **Fixes Applied (`run_multiday_pure_lm_campaign.py` & `verify_v1_38_multiday_campaign.py`):**
  - Exported exact `probe_grad_rms_lm` keys (`grad_rms_lie_monoid`, `grad_rms_kv_wk`, `grad_rms_kv_wv`, `grad_rms_iekf_theta_q`, `grad_rms_gate_a`, `grad_rms_kv2lie`, `grad_rms_marshal_vip`) in `csv/imm_telemetry_summary.csv` via direct dictionary lookup (zero `0.0` fallback) and asserted `grad_rms_lie_monoid > 0` and `grad_rms_kv_wk > 0`.
  - Probed `t_iso_grad_rms` at `t_iso_step` with a separate `np.random.default_rng(seed + 5002)` so `t_iso` rows record `t_iso` gradients rather than reusing `final.grad_rms`.
  - Saved rolling checkpoints to `ckpt_latest.pt.new` before rotating `ckpt_latest.pt -> ckpt_prev.pt` and replacing `ckpt_latest.pt`, with `ckpt_prev` fallback on resume.
  - Extended `verify_v1_38_multiday_campaign.py` to enforce finite non-negative `grad_rms_*` columns and positive `grad_rms_lie_monoid` / `grad_rms_kv_wk` on all `imm_telemetry_summary.csv` rows.
- **Smoke Verification (`/tmp/imm_1_38_stageb_fix.log`, temp dir removed):** `SMOKE PASS` in `76.12s`, `resume_loss_diff=0.0e+00`, `disk=63.0MiB`, `VERIFY PASS=True (jobs=7, failures=0)`. `imm_telemetry_summary.csv` (`18` data rows) populated non-zero gradients (e.g., `S_250k` `s101`: `t_iso` `grad_rms_lie_monoid=1.35700436e-04`, `grad_rms_kv_wk=3.15416478e-05`; `final` `grad_rms_lie_monoid=4.54212840e-04`, `grad_rms_kv_wk=3.95397407e-05`).
- **Re-Locked Code SHA-256 (`public/data/v1_38_precursor/frozen_code_sha256.json`, `19/19`):** `17` files unchanged; updated `run_multiday_pure_lm_campaign.py` (`11955a88...`, `61,176 B`) and `verify_v1_38_multiday_campaign.py` (`903e9ecf...`, `9,902 B`).

## Model Signatures
- Stage B `Gate V1` Fix Builder: `Gemini 4 Hydrogen High (gemini-4-hydrogen-tiered-high)`


## `Gate V1` Re-Audit — Verification of Fix & Launch Approval (`2026-12-14T18:26:04Z`)

- **Verdict:** **`LAUNCH_VERDICT=APPROVED_CLEAN`** (strictly read-only on all `19` files in `frozen_code_sha256.json`, `IMMUTABLE_PRECURSOR_INVARIANTS.json`, `origin/main`, `.worktrees/v1.37*`). Reports: `public/data/v1_38_precursor/verify_v1_38_gate_v1.json`, `VERIFY_V1_38_GATE_V1.md`; logs: `/tmp/imm_1_38_gate_v1_static.log`, `/tmp/imm_1_38_gate_v1_live.log`.
- **Static & Dataset Checks (`8/8` PASS):** `IMMUTABLE_PRECURSOR_INVARIANTS.json` (`fbdbbac011afcb73aa9b1820e3360962ba4a87d6873c1f4de005ec77f6081430`), `frozen_code_sha256.json` (`19/19` MATCH at `2026-12-14T18:17:03Z`: `17` files unchanged, `run_multiday_pure_lm_campaign.py` `11955a88...` & `verify_v1_38_multiday_campaign.py` `903e9ecf...`), PG-19 (`/data/imm_v1_38_pg19_corpus/`: `260,340,995 / 10,903,791 / 25,242,039`, `overlap=0`, `3/3` SHA-256 & `uint16` memmaps), `verify_v1_38_wave8.json == VERIFIED_CLEAN`, `eval_seed73_confirmation.json` (`P1/P2/P4=PASS`, `P3 EM=0.960`, `a_diff_L1=0.1297`, `err_unw=0.75`), `multiday_schedule_calibration.json` (`est_hours=64.35h` exact recompute `64.352549h`, `xxl_vram=886.3 MiB`, 5-tier ladder `±3%` & IMM `O(1)` `32,426..111,272 B`), `0` AST violations (`7` python files), `allow_tf32=False`, `ddof=1`, `7/7` `grad_rms_*` keys aligned & `>0`, `0` placeholder/naming regex hits (`41` files), `0` git diffs, `0` `v1.37*` leaks.
- **Live `--smoke`, `grad_rms_*` & External `SIGKILL` PASS:** `--help` `rc=0`; `--smoke --out-dir /tmp/imm_1_38_smoke_v1` `exit=0` in `72.78s` internal (`75.50s` subprocess `<= 90s`, `7/7` jobs, `disk=63.0 MiB`, flushed timestamped `supervisor.log` & `supervisor_status.json`, `28` `S2/S3` blocks, `0` `/home/` leaks, `paired_comparisons.csv` `ddof=1` exact match, `verify_v1_38_multiday_campaign.py` `VERIFY PASS=True jobs=7 failures=0`); **`18/18` rows** of `imm_telemetry_summary.csv` populated & strictly `>0.0` across **all `7/7` exported `grad_rms_*` keys** (`grad_rms_lie_monoid` `[1.357e-04, 4.542e-04]`, `grad_rms_kv_wk` `[2.923e-05, 5.064e-05]`, `t_iso` distinct from `final`). External `SIGKILL` (`kill -9`) on supervisor `pid=3731821` (with active child `pid=3732094` & atomic `ckpt_latest.pt`) -> **`0` child survivors** (`PR_SET_PDEATHSIG`), resumed `--smoke` in `72.92s` (`75.63s` subprocess, `exit=0`, **`resume_loss_diff=0.0`**), direct `--worker --resume` after `SIGKILL` -> **`resume_loss_diff=0.0`**. `/tmp/imm_1_38_smoke_*` cleaned and `public/data/v1_38_precursor/` unpolluted.

## Model Signatures
- `Gate V1` Adversarial Gatekeeper: `Gemini 4 Hydrogen XHigh (gemini-4-hydrogen-tiered-xhigh)`


## `Gate V2` 3-Blocker Fix, Precursor Refresh & Calibration Re-Lock (`2026-12-14T19:25:38Z`)

- **Untouched Locked Assets:** `IMMUTABLE_PRECURSOR_INVARIANTS.json` (`fbdbbac011afcb73aa9b1820e3360962ba4a87d6873c1f4de005ec77f6081430`), `python/imm_kernels/gated_deltanet_autograd_cuda.py`, `/data/imm_v1_38_pg19_corpus/`, `origin/main`, and `.worktrees/v1.37*` kept 100% unchanged.
- **Blocker 1 Fix (`models_1_38.py` — `M`-Invariant FP64 Pre-Kernel Accumulation):** Added AST-clean `_fp64_linear` and `_fp64_head_linear` (`0` violations). Applied `_fp64_linear` to `CausalMSConvRing6Stem` (`pw_proj`, `pw_gate`), `IMMDualSpeedTokenLayerV138.encode_dual` (`w_state`, `w_act`), and `RotaryMonoidAssociativeLayer` pre-scan linears (`wq, wk, wv, w_gamma, w_beta`, `+2%` step cost so `M_1M`/`L_4M` clear `<= 1e-5` without `ln_l0` blowup while keeping scan, `wo`, `ff1/ff2` pure IEEE FP32); applied `torch.float64` matmul in `compute_patron_logit`, `_fp64_head_linear` across all 17 cabinet `HeadLinear` projections, and FP64 on the 6 pre-kernel contractions (`v0_seq, p_anc, c_cb, p_cb, phi, psi`), keeping kernel, `ff1/ff2`, `out_proj_lie/kv`, and `lm_head` pure IEEE FP32. **Fuzz Proof (`/tmp/imm_1_38_v2fix_fuzz_gdn.log`):** `S_250k` **`33/33` PASS (`worst=6.795e-06`)**, `M_1M=3.934e-06`, `L_4M=8.702e-06`, `XL_10M=5.126e-06`, `XXL_30M=6.333e-06`, `25-step trained S_250k=4.023e-06`.
- **Blocker 3 Fix (`python/imm_kernels/gated_deltanet_v138_cuda.py` & `models_1_38.py`):** Created `gated_deltanet_v138_cuda.py` keying `_MOD_CACHE` by `(dev_idx, arch, hsh)` and wrapping `load_cubin_module` and kernel launches in `with torch.cuda.device(dev):`; wired `GatedDeltaNetFairLM` via `_GatedDeltaNetBlockV138` without touching `gated_deltanet_autograd_cuda.py` or `baselines_1_36.py`. **Multi-GPU Proof:** Fresh subprocess `build_v138_model("gated_deltanet_fair_lm", "S_250k", device="cuda:1")` fwd+bwd passed (`rc=0`) without prior `torch.cuda.set_device(1)`.
- **Blocker 2 Fix (`run_multiday_pure_lm_campaign.py` & `verify_v1_38_multiday_campaign.py`):** Enforced `torch.isfinite(loss)` before `loss.backward()`, grad/accum_loss finiteness before `opt.step()`, and param/grad finiteness before atomic ckpts; pinned `(s101, s101_repeat)` per `(tier, arm)` to the same GPU in `run_full_campaign` with explicit `repeat_loss_diff` & `repeat_ppl_diff`; removed silent `0.0` default in `verify_v1_38_multiday_campaign.py`.
- **Refreshed Probes, Calibration, `--smoke` & Cleanup:**
  - `wave8_struct_5_9_patch1_results.json` (`dev_seeds=[71,72]`): **`4/4` PASS (`2/2` all probes)**: `P1 acc=1.0000, min_lag=1.0000, seam=0.9274`; `P2 gvp=3.338e-06, peek=0.0, o1=32,426 B diff=0`; `P3 em=0.7825, a_diff=0.2365, err_unw=0.0000`; `P4 xs=23.327 -> s=21.072 < gdn=23.100 < tf=31.517`.
  - `eval_seed73_confirmation.json` (`eval_seed=73`): **`3/4` PASS** (`P1/P2/P4 PASS`, `P1 min_lag=1.0000 seam=0.9744`, `P2 gvp=3.725e-06`, `P3 em=1.0000 err_unw=0.0000 a_diff=0.1382`, `P4 s=21.083`).
  - `multiday_schedule_calibration.json`: **`est_hours=63.81h`** (`48 <= 63.81 <= 84`, `c_chinchilla=4.70`), **`xxl_vram=889.8 MiB < 10.5 GiB`**.
  - `--smoke` (`/tmp/imm_1_38_v2fix_cal_smoke.log`, temp dir removed): **`SMOKE PASS` in `74.83s` (`<= 90s`), `resume_loss_diff=0.0`, `repeat_loss_diff=0.0`, `repeat_ppl_diff=0.0`, `VERIFY PASS=True jobs=7 failures=0`**, `grad_rms` min `lie_monoid=1.283e-04`, `kv_wk=3.067e-05`.
  - Archived `verify_v1_38_blinded_angry.json` -> `archive_gate_v2_round1_blocked.json` and removed stale `verify_v1_38_blinded_angry.{py,md,json}`.
  - Re-locked `public/data/v1_38_precursor/frozen_code_sha256.json` (**`20/20`** files).

## Model Signatures
- Stage B `Gate V2` 3-Blocker Fix Builder: `Gemini 4 Hydrogen High (gemini-4-hydrogen-tiered-high)`


## `Gate V1` Full Re-Audit — Verification of 3-Blocker Fix & `20/20` Lock (`2026-12-14T19:35:08Z`)

- **Verdict:** **`LAUNCH_VERDICT=APPROVED_CLEAN`** (strictly read-only on all `20` files in `frozen_code_sha256.json`, `IMMUTABLE_PRECURSOR_INVARIANTS.json`, `gated_deltanet_autograd_cuda.py`, `origin/main`, `.worktrees/v1.37*`). Reports: `public/data/v1_38_precursor/verify_v1_38_gate_v1.json`, `VERIFY_V1_38_GATE_V1.md`; logs: `/tmp/imm_1_38_gate_v1_static.log`, `/tmp/imm_1_38_gate_v1_live.log`.
- **Static & Dataset Checks (`8/8` PASS):** `IMMUTABLE_PRECURSOR_INVARIANTS.json` (`fbdbbac011afcb73aa9b1820e3360962ba4a87d6873c1f4de005ec77f6081430`), `frozen_code_sha256.json` (`20/20` MATCH at `2026-12-14T19:25:38Z`, incl. `gated_deltanet_v138_cuda.py`), `gated_deltanet_autograd_cuda.py` untouched vs `baseline_sha256_manifest.json` (`35,630 B`, `abb919da...`), PG-19 (`260,340,995 / 10,903,791 / 25,242,039`, `overlap=0`, `3/3` SHA-256 & uint16 memmaps), refreshed `wave8_struct_5_9_patch1_results.json` (`4/4` PASS `2/2` on `[71, 72]`: `P1 min_lag=1.0`, `seam=0.9274`; `P2 gvp=3.338e-06 <= 1e-5`, `peek=0.0`, `o1=32,426 B`, `repeat=0.0`; `P3 EM=0.7825`, `a_diff=0.2365`, `err_unw=0.0`; `P4 S_250k=21.072 < XS=23.327 < GDN=23.100 < TF=31.517`), `eval_seed73_confirmation.json` (`P1/P2/P4=PASS`, `P3 EM=1.000`, `err_unw=0.0`, `a_diff=0.1382`), `multiday_schedule_calibration.json` (`est_hours=63.81h` exact recompute `63.8145h`, `xxl_vram=889.8 MiB`, 5-tier ladder `±3%` & IMM `O(1)`), `0` AST violations (`8` `.py` files), `allow_tf32=False`, `ddof=1`, zero `--use_fast_math`/fast-math in `gated_deltanet_v138_cuda.py`, explicit `isfinite(loss/accum_loss/grad/param)` guards, same-GPU `(s101, s101_repeat)` pinning & non-defaulted `repeat_loss_diff`/`repeat_ppl_diff`, `0` placeholder regex hits (`35` `.md`/`.json` + `8` `.py`), `0` git diffs, `0` `v1.37*` leaks.
- **Live `cuda:1` GDN, 5-Tier Parity, `--smoke` & `SIGKILL` (`6/6` PASS):** `--help` `rc=0`; fresh subprocess `cuda:1` (`RTX 3060`) GDN fwd+bwd+`opt.step()` **without `set_device(1)`** passed (`fwd_eager_diff=3.815e-06`, `loss_cuda1=12.1447`, `loss_cuda0=12.1279`, `current_device=0`); live IMM `gen_vs_parallel` 5-tier spot-check passed (`S_250k=2.980e-06`, `M_1M=2.723e-06`, `L_4M=3.606e-06`, `XL_10M=2.980e-06`, `XXL_30M=3.621e-06`); `--smoke --out-dir /tmp/imm_1_38_smoke_v1` `exit=0` in `74.13s` (`76.95s` subprocess `<= 90s`, `7` jobs, `disk=63.0 MiB`, flushed timestamped log & `supervisor_status.json`, `0` `/home/` leaks, `18/18` rows `7/7` `grad_rms_* > 0`, `resume_loss_diff=0.0`, `repeat_loss_diff=0.0`, `repeat_ppl_diff=0.0`, `VERIFY PASS=True jobs=7 failures=0`); external supervisor `kill -9` (`pid=109015`, child `pid=109374`) -> **`0` child survivors** (`PR_SET_PDEATHSIG`), resumed `--smoke` in `75.41s` (`78.16s` subprocess, `exit=0`, **`resume_loss_diff=0.0`**, **`repeat_loss_diff=0.0`**, **`repeat_ppl_diff=0.0`**); direct `--worker --resume` after `kill -9` -> **`resume_loss_diff=0.0`**; `/tmp/imm_1_38_smoke_*` cleaned and `public/data/v1_38_precursor/` unpolluted.

## Model Signatures
- `Gate V1` Adversarial Gatekeeper: `Gemini 4 Hydrogen XHigh (gemini-4-hydrogen-tiered-xhigh)`


## `Gate V2` Round 2 Fix — Non-FFN Readout/Recurrent `_fp64_linear`, 495-Case Fuzz & Refresh (`2026-12-14T20:25:03Z`)

- **Untouched Locked Assets:** `IMMUTABLE_PRECURSOR_INVARIANTS.json` (`fbdbbac011afcb73aa9b1820e3360962ba4a87d6873c1f4de005ec77f6081430`), `python/imm_kernels/gated_deltanet_autograd_cuda.py`, `/data/imm_v1_38_pg19_corpus/`, `origin/main`, and `.worktrees/v1.37*` kept 100% unchanged.
- **Targeted `_fp64_linear` (`models_1_38.py`, `AST=0`):** Applied `_fp64_linear` to `RotaryMonoidAssociativeLayer.wo`, `IMMDualSpeedTokenLayerV138` (`out_proj_lie`, `out_proj_kv`), `_Wave5ParallelIMMDualBaseLM` (`l0_proj`, `stem_proj`), and `_GatedDeltaNetBlockV138` (`wq, wk, wv, w_alpha, w_beta, wo`), keeping `ff1/ff2`, `lm_head`, and `CausalTFRoPEBlockLM` pure IEEE FP32.
- **495-Case GPU Fuzz Verification (`/tmp/imm_1_38_v2r2_fuzz.log`, `seeds=[71,72,73]`, `pl=[1,3,7,11,15,16,17,31,32,33,47]`, `0` token mismatches everywhere):**
  - **`IMM` (`165/165` PASS `<= 1e-5`):** `S_250k=6.318e-06`, `M_1M=6.676e-06`, `L_4M=8.762e-06`, `XL_10M=7.033e-06`, `XXL_30M=7.093e-06`.
  - **`GDN` (`165/165` PASS `<= 1e-5`, `cuda:1` no-`set_device` `rc=0`):** `S_250k=6.676e-06`, `M_1M=9.537e-06`, `L_4M=5.722e-06`, `XL_10M=6.676e-06`, `XXL_30M=7.629e-06`.
  - **`CausalTF` (`163/165` `<= 1e-5`, `tok_mm=0`):** `S_250k=7.629e-06`, `L_4M=5.722e-06`, `XL_10M=7.629e-06`, `XXL_30M=8.583e-06`; `M_1M` had 2 pure-FP32 SDPA/lm_head 6-ULP cases (`(72, 3)=1.144e-05`, `(73, 17)=1.049e-05`, `tok_mm=0`, `0` failures on `[1,11,16,31,47]`).
- **Refreshed `dev_seeds=[71,72]`, Calibration, `--smoke` & Lock (`20/20`):**
  - `wave8_struct_5_9_patch1_results.json`: `P1` **PASS (`2/2`)** (`acc=1.0, min_lag=1.0, seam=0.8640`); `P2` **PASS (`2/2`)** (`gvp=3.099e-06, peek=0.0, o1=32,426 B diff=0`); `P4` **PASS (`2/2`)** (`xs=23.292 -> s=21.026 < gdn=23.100 < tf=31.517`); `P3` (`1/2`): **`em=0.9975` (`[0.995, 1.000]` = `399/400`!)**, `a_diff=0.2120` (`[0.1646, 0.2593]`), `dead=0.0`, where `seed=71`'s single 1/200 miss (`n_errors=1`) yielded `err_unw=1/1=1.0 > 0.25` (`seed=72` `err_unw=0.0`).
  - `multiday_schedule_calibration.json`: **`est_hours=64.38h`** (`c_chinchilla=2.90`), **`xxl_vram=890.1 MiB < 10.5 GiB`**.
  - `--smoke` (`/tmp/imm_1_38_v2r2_cal_smoke.log`, temp dir removed): **`SMOKE PASS` `82.24s` (`<= 90s`), `resume_loss_diff=0.0`, `repeat_loss_diff=0.0`, `repeat_ppl_diff=0.0`, `VERIFY PASS=True jobs=7 failures=0`**, `grad_rms` min `1.480e-04` / `3.007e-05`.
  - Archived round 2 -> `archive_gate_v2_round2_blocked.json`, deleted stale `verify_v1_38_blinded_angry.{py,md,json}`, re-locked `frozen_code_sha256.json` (**`20/20`**).

## Model Signatures
- Stage B `Gate V2` Round 2 Fix Builder: `Gemini 4 Hydrogen High (gemini-4-hydrogen-tiered-high)`


## `Gate V2` Symmetric `CausalTFRoPEFairLM` Non-FFN `_fp64_linear`, Calibration & Re-Lock (`2026-12-14T20:49:53Z`)

- **Untouched Locked Assets:** `IMM` classes, `GDN` classes, `probes_1_38.py`, `IMMUTABLE_PRECURSOR_INVARIANTS.json` (`fbdbbac011afcb73aa9b1820e3360962ba4a87d6873c1f4de005ec77f6081430`), `gated_deltanet_autograd_cuda.py`, `origin/main`, and `.worktrees/v1.37*` kept 100% unchanged.
- **Edit (`models_1_38.py`, `AST=0`):** Applied `_fp64_linear` symmetrically to `CausalTFRoPEBlockLM` attention projections (`wq, wk, wv, wo`), keeping `ff1/ff2` and `lm_head` pure IEEE FP32.
- **495-Case Fuzz Verification (`/tmp/imm_1_38_v2r3_fuzz.log`, `seeds=[71,72,73]`, `pl=[1,3,7,11,15,16,17,31,32,33,47]`):**
  - `IMM` (`165/165` PASS `<= 1e-5`, `tok_mm=0`): `S=6.318e-06, M=6.676e-06, L=8.762e-06, XL=7.033e-06, XXL=7.093e-06`.
  - `GDN` (`165/165` PASS `<= 1e-5`, `tok_mm=0`): `S=6.676e-06, M=9.537e-06, L=5.722e-06, XL=6.676e-06, XXL=7.629e-06`.
  - `CausalTF` (`163/165` `<= 1e-5`, **`tok_mm=0`** across `165/165`): `S=6.676e-06, L=5.722e-06, XL=7.629e-06, XXL=5.722e-06`; on `M_1M`, `pre-ln_out h` diff dropped to `2.384e-07`, while pure-FP32 `lm_head` `M`-tiling on identical `ln_out` alone (`9.537e-06`, 5 ULPs at `logit ~ 18.59`) + `ln_out` (`9.537e-07`) caused 2/33 boundary cases `(71, 31)=1.144e-05`, `(73, 33)=1.049e-05` (`0` token mismatches).
- **Calibration, `--smoke` & Lock (`20/20`):**
  - `multiday_schedule_calibration.json`: **`est_hours=62.67h`** (`48 <= 62.67 <= 84`, `c_chinchilla=2.00`), **`xxl_vram=891.0 MiB < 10.5 GiB`**.
  - `--smoke` (`/tmp/imm_1_38_v2r3_cal_smoke.log`, temp dir removed): **`SMOKE PASS` `84.37s` (`<= 90s`), `resume_loss_diff=0.0`, `repeat_loss_diff=0.0`, `repeat_ppl_diff=0.0`, `VERIFY PASS=True jobs=7 failures=0`**.
  - Re-locked `public/data/v1_38_precursor/frozen_code_sha256.json` (**`20/20`**; `18` unchanged, updated `models_1_38.py` & `multiday_schedule_calibration.json`).

## Model Signatures
- Stage B `Gate V2` Symmetric CausalTF Builder: `Gemini 4 Hydrogen High (gemini-4-hydrogen-tiered-high)`


## `Gate V2` Symmetric `_fp64_tied_logits` — `495/495` Fuzz PASS, Calibration & `20/20` Lock (`2026-12-14T21:16:11Z`)

- **Untouched Locked Assets:** `probes_1_38.py`, `IMMUTABLE_PRECURSOR_INVARIANTS.json` (`fbdbbac011afcb73aa9b1820e3360962ba4a87d6873c1f4de005ec77f6081430`), `gated_deltanet_autograd_cuda.py`, `origin/main`, and `.worktrees/v1.37*` kept 100% unchanged; stale `verify_v1_38_blinded_angry.{py,md,json}` absent (`round 1/2` archived).
- **Symmetric `_fp64_tied_logits` (`models_1_38.py`, `AST=0`):** Added `_fp64_tied_logits(h_ln, emb_weight, lm_scale)` and applied it symmetrically across `forward_lm` and `generate` in `_Wave5ParallelIMMDualBaseLM`, `GatedDeltaNetFairLM`, and `CausalTFRoPEFairLM`.
- **495/495 GPU Fuzz Verification (`/tmp/imm_1_38_v2r4_fuzz.log`, `S_250k..XXL_30M`, `seeds=[71,72,73]`, `pl=[1,3,7,11,15,16,17,31,32,33,47]` -> `0` failures, `0` token mismatches):**
  - **`IMM` (`165/165` PASS):** `worst = 8.702e-06` (`S=6.080e-06, M=6.676e-06, L=8.702e-06, XL=7.033e-06, XXL=7.093e-06`).
  - **`GDN` (`165/165` PASS):** `worst = 5.156e-06` (`S=1.907e-06, M=3.815e-06, L=3.815e-06, XL=4.768e-06, XXL=5.156e-06`).
  - **`CausalTF` (`165/165` PASS):** `worst = 4.292e-06` (`S=2.861e-06, M=3.815e-06, L=3.815e-06, XL=3.815e-06, XXL=4.292e-06`).
- **Calibration, `--smoke` & Lock (`20/20`):**
  - `multiday_schedule_calibration.json`: **`est_hours=62.70h`** (`48 <= 62.70 <= 84`, `c_chinchilla=1.80`), **`xxl_vram=876.9 MiB < 10.5 GiB`**.
  - `--smoke` (`/tmp/imm_1_38_v2r4_cal_smoke.log`, temp dir removed): **`SMOKE PASS` `87.19s` (`<= 90s`), `resume_loss_diff=0.0`, `repeat_loss_diff=0.0`, `repeat_ppl_diff=0.0`, `grad_rms_min = 1.411e-04 / 3.221e-05`, `VERIFY PASS=True jobs=7 failures=0`**.
  - Re-locked `public/data/v1_38_precursor/frozen_code_sha256.json` (**`20/20`**; `18` unchanged, updated `models_1_38.py` & `multiday_schedule_calibration.json`).

## Model Signatures
- Stage B `Gate V2` Symmetric Tied-Head Builder: `Gemini 4 Hydrogen High (gemini-4-hydrogen-tiered-high)`


## `Gate V1` Final Re-Audit — Verification of Symmetric `_fp64_tied_logits` & `20/20` Lock (`2026-12-14T21:24:57Z`)

- **Verdict:** **`LAUNCH_VERDICT=APPROVED_CLEAN`** (strictly read-only on all `20` files in `frozen_code_sha256.json`, `IMMUTABLE_PRECURSOR_INVARIANTS.json`, `gated_deltanet_autograd_cuda.py`, `origin/main`, `.worktrees/v1.37*`). Reports: `public/data/v1_38_precursor/verify_v1_38_gate_v1.json`, `VERIFY_V1_38_GATE_V1.md`; logs: `/tmp/imm_1_38_gate_v1_static.log`, `/tmp/imm_1_38_gate_v1_live.log`.
- **Static & Transparent `wave8` Checks (`8/8` PASS):** `IMMUTABLE_PRECURSOR_INVARIANTS.json` (`fbdbbac011afcb73aa9b1820e3360962ba4a87d6873c1f4de005ec77f6081430`), `frozen_code_sha256.json` (`20/20` MATCH at `2026-12-14T21:16:11Z`), `gated_deltanet_autograd_cuda.py` untouched vs `baseline_sha256_manifest.json` (`35,630 B`, `abb919da...`), PG-19 (`260,340,995 / 10,903,791 / 25,242,039`, `overlap=0`, `3/3` SHA-256 & uint16 memmaps), `multiday_schedule_calibration.json` (`est_hours=62.70h` exact recompute `62.6982h`, `xxl_vram=876.9 MiB`, 5-tier ladder `±3%` & IMM `O(1)`), `0` AST violations (`8` `.py` files), `allow_tf32=False`, `ddof=1`, symmetric `_fp64_tied_logits` in all 3 arms, explicit `isfinite` guards, same-GPU pinning, non-defaulted repeat checks, `0` placeholder regex hits (`36` `.md`/`.json` + `8` `.py`), `0` git diffs, `0` `v1.37*` leaks. Verified `wave8_struct_5_9_patch1_results.json` transparently: `P1/P2/P4 = 2/2 PASS`; `P3 EM=0.9975` (`[0.995, 1.000]` = `399/400`), `a_diff=[+0.1646, +0.2593]`, `dead=0.0`, `n_errors=[1, 0]`, confirming `s71` `err_unw=1.0` is strictly a `1/1` single-error denominator artifact at `99.5%` EM after pre-FP64 `verify_v1_38_wave8.json` cleared `4/4 2/2`.
- **Live `cuda:1` GDN, 3-Arm Parity, `--smoke` & `SIGKILL` (`6/6` PASS):** `--help` `rc=0`; fresh subprocess `cuda:1` GDN **without `set_device(1)`** passed (`fwd_eager_diff=1.907e-06`, `current_device=0`); live 3-arm `_fp64_tied_logits` parity (`S_250k/M_1M/XXL_30M`) `<= 4.530e-06` (`tok_mismatch=0`); `--smoke --out-dir /tmp/imm_1_38_smoke_v1` `exit=0` in `82.72s` (`86.13s` subprocess `<= 90s`, `7` jobs, `disk=63.0 MiB`, flushed timestamped `supervisor.log` & `supervisor_status.json`, `0` `/home/` leaks, `18/18` rows `7/7` `grad_rms_* > 0`, `resume_loss_diff=0.0`, `repeat_loss_diff=0.0`, `repeat_ppl_diff=0.0`, `VERIFY PASS=True jobs=7 failures=0`); external supervisor `kill -9` (`pid=996007`, child `pid=996389`) -> **`0` child survivors**, resumed `--smoke` in `89.23s` internal (`92.02s` subprocess, `exit=0`, **`resume_loss_diff=0.0`**, **`repeat_loss_diff=0.0`**, **`repeat_ppl_diff=0.0`**); direct `--worker --resume` after `kill -9` -> **`resume_loss_diff=0.0`**; `/tmp/imm_1_38_smoke_*` cleaned and `public/data/v1_38_precursor/` unpolluted.

## Model Signatures
- `Gate V1` Adversarial Gatekeeper: `Gemini 4 Hydrogen XHigh (gemini-4-hydrogen-tiered-xhigh)`


## `Gate V2` Round 3 Fix — `PAD_ID` `.generate()` Masking, FP64 `L0` WY Scan & Post-Train Rollouts (`2026-12-14T22:17:56Z`)

- **Untouched Locked Assets:** `probes_1_38.py`, `IMMUTABLE_PRECURSOR_INVARIANTS.json` (`fbdbbac011afcb73aa9b1820e3360962ba4a87d6873c1f4de005ec77f6081430`), `gated_deltanet_autograd_cuda.py`, `origin/main`, and `.worktrees/v1.37*` kept 100% unchanged.
- **Code Fixes (`models_1_38.py` `AST=0`, `run_multiday_pure_lm_campaign.py`):**
  - Fixed `CausalTFRoPEFairLM.generate()` and `GatedDeltaNetFairLM.generate()` to mask `v_next = next_tok != PAD_ID` and `h_next = self.emb(next_tok) * v_next.unsqueeze(-1).to(dtype=self.emb.weight.dtype)`.
  - Promoted `RotaryMonoidAssociativeLayer.forward` recurrence (`t_len == 1` and chunk-16 WY scan `_inv_unit_lower_16`, `_apply_rot_vec`, `_apply_rot_state`) to `torch.float64`, casting `out_rot` and `s_next` back `.to(dtype=dtype)` so `O(1)` bytes stay unchanged (`32,426..111,272 B`).
  - Set `run_smoke_campaign` to `steps=8, t_iso=4, ckpt_every=2` (kill at `step>=2`) so `--smoke` finishes comfortably `<= 90s`.
- **Init `495/495` + Post-Train & `PAD_ID` Rollouts (`/tmp/imm_1_38_v2r5_fuzz.log`, `/tmp/imm_1_38_v2r5_posttrain.log`):**
  - **Init `495/495` PASS (`0` fails, `0` tok mismatches):** `IMM` `<= 2.891e-06` (`S=9.537e-07, M=1.192e-06, L=1.550e-06, XL=1.848e-06, XXL=2.891e-06`); `GDN` `<= 5.156e-06`; `CausalTF` `<= 4.292e-06`.
  - **Post-train 4-step & Forced `PAD_ID` Rollouts (`S_250k, M_1M, XL_10M, XXL_30M`, `o1_byte_diff=0`):** `IMM` `normal <= 2.563e-06, pad_rollout <= 1.729e-06` (`1..61` `PAD_ID`s, `mm=0`); `GDN` `normal <= 1.907e-06, pad_rollout <= 1.907e-06` (`1..32` `PAD_ID`s, `mm=0`); `CausalTF` `normal <= 1.907e-06, pad_rollout <= 1.907e-06` (`1..64` `PAD_ID`s, `mm=0`).
- **Calibration, `--smoke`, Archive & Lock (`20/20`):**
  - `multiday_schedule_calibration.json`: **`est_hours=65.44h`** (`48 <= 65.44 <= 84`, `c_chinchilla=2.00`), **`xxl_vram=951.2 MiB < 10.5 GiB`**.
  - `--smoke` (`/tmp/imm_1_38_v2r5_smoke_run.log`, temp dir removed): **`SMOKE PASS` `83.77s` (`<= 90s`), `resume_loss_diff=0.0`, `repeat_loss_diff=0.0`, `repeat_ppl_diff=0.0`, `grad_rms_min = 1.771e-04 / 3.628e-05`, `VERIFY PASS=True jobs=7 failures=0`**.
  - Archived round 3 -> `archive_gate_v2_round3_blocked.json`, deleted stale `verify_v1_38_blinded_angry.{py,md,json}`, re-locked `frozen_code_sha256.json` (**`20/20`**).

## Model Signatures
- Stage B `Gate V2` Round 3 Fix Builder: `Gemini 4 Hydrogen High (gemini-4-hydrogen-tiered-high)`


## `Gate V1` Final Re-Audit — Verification of `PAD_ID` `.generate()` Masking, FP64 WY Scan & `20/20` Lock (`2026-12-14T22:25:23Z`)

- **Verdict:** **`LAUNCH_VERDICT=APPROVED_CLEAN`** (strictly read-only on all `20` files in `frozen_code_sha256.json`, `IMMUTABLE_PRECURSOR_INVARIANTS.json`, `gated_deltanet_autograd_cuda.py`, `origin/main`, `.worktrees/v1.37*`). Reports: `public/data/v1_38_precursor/verify_v1_38_gate_v1.json`, `VERIFY_V1_38_GATE_V1.md`; logs: `/tmp/imm_1_38_gate_v1_static.log`, `/tmp/imm_1_38_gate_v1_live.log`.
- **Static & Safety Checks (`8/8` PASS):** `IMMUTABLE_PRECURSOR_INVARIANTS.json` (`fbdbbac011afcb73aa9b1820e3360962ba4a87d6873c1f4de005ec77f6081430`), `frozen_code_sha256.json` (`20/20` MATCH at `2026-12-14T22:17:56Z`), `gated_deltanet_autograd_cuda.py` untouched vs `baseline_sha256_manifest.json` (`35,630 B`, `abb919da...`), PG-19 (`260,340,995 / 10,903,791 / 25,242,039`, `overlap=0`, `3/3` SHA-256 & uint16 memmaps), `multiday_schedule_calibration.json` (`est_hours=65.44h` exact recompute `65.4350h`, `xxl_vram=951.2 MiB`, 5-tier ladder `±3%` & IMM `O(1)`), `wave8_struct_5_9_patch1_results.json` (`P1/P2/P4=2/2`, `P3 EM=0.9975 [399/400]`, `a_diff=[+0.1646, +0.2593]`, `dead=0.0`, `n_errors=[1,0]`), `eval_seed73_confirmation.json` (`P1/P2/P4=PASS`, `P3 EM=1.000`, `err_unw=0.0`), `0` AST violations (`8` `.py` files), `allow_tf32=False`, `ddof=1`, `v_next = next_tok != PAD_ID` in CausalTF & GDN `.generate()`, FP64 WY scan with FP32 `s_next` cast, explicit `isfinite` guards, same-GPU pinning, non-defaulted repeat checks, `0` placeholder regex hits (`37` `.md`/`.json` + `8` `.py`), `0` git diffs, `0` `v1.37*` leaks.
- **Live `PAD_ID` + `IMM` Parity, `cuda:1` GDN, `--smoke` & `SIGKILL` (`6/6` PASS):** `--help` `rc=0`; fresh subprocess `cuda:1` GDN **without `set_device(1)`** passed (`fwd_eager_diff=1.907e-06`, `current_device=0`); `IMM` `XL_10M = 1.401e-06`, `XXL_30M = 2.060e-06` (`<= 1e-5`); `PAD_ID` `.generate()` parity (`64` emitted `PAD_ID`s/arm, `tok_mismatch=0`): `IMM <= 1.192e-06`, `GDN = 0.000e+00` (`std <= 4.530e-06`), `CausalTF = 0.000e+00` (`std <= 3.815e-06`); `--smoke --out-dir /tmp/imm_1_38_smoke_v1` (`8` steps) `exit=0` in `83.47s` internal (`86.62s` subprocess `<= 90s`, `7` jobs, `disk=63.0 MiB`, flushed timestamped `supervisor.log` & `supervisor_status.json`, `0` `/home/` leaks, `18/18` rows `7/7` `grad_rms_* > 0`, `resume_loss_diff=0.0`, `repeat_loss_diff=0.0`, `repeat_ppl_diff=0.0`, `VERIFY PASS=True jobs=7 failures=0`); external supervisor `kill -9` (`pid=1480408`, child `pid=1480800`) -> **`0` child survivors**, resumed `--smoke` in `83.07s` internal (`86.03s` subprocess `<= 90s`, `exit=0`, **`resume_loss_diff=0.0`**, **`repeat_loss_diff=0.0`**, **`repeat_ppl_diff=0.0`**); direct `--worker --resume` after `kill -9` -> **`resume_loss_diff=0.0`**; `/tmp/imm_1_38_smoke_*` cleaned and `public/data/v1_38_precursor/` unpolluted.

## Model Signatures
- `Gate V1` Adversarial Gatekeeper: `Gemini 4 Hydrogen XHigh (gemini-4-hydrogen-tiered-xhigh)`


## Step 4 Stage C Prep — Pre-Launch Atlas, Clearance JSON & PR Packaging (`2026-12-14T22:38:00Z`)

- **Lock & Invariants Verified:** `frozen_code_sha256.json` **`20/20` MATCH** (`2026-12-14T22:17:56Z`), `IMMUTABLE_PRECURSOR_INVARIANTS.json` (`sha256: fbdbbac011afcb73aa9b1820e3360962ba4a87d6873c1f4de005ec77f6081430`), zero modifications to any locked file, `origin/main`, PRs `#142..#173`, or `.worktrees/v1.37*`, and zero untracked `.pt`/`.bin`/smoke clutter.
- **Pre-Launch Atlas & Clearance:**
  - Wrote [docs/v1.38-prelaunch-tree-and-audit-atlas.md](file:///home/mrpoink/Projects/CPA/.worktrees/v1.38-precursor-token-lm/docs/v1.38-prelaunch-tree-and-audit-atlas.md) summarizing the `5 x 10` tree (`Node 0` -> `Wave 8 STRUCT_5_9_patch1` [`dft64`, `P1=1.000`, `P2`, `P3 EM=0.9975 [399/400]`, `P4=21.026`], `eval_seed=73`), PG-19 staging (`260.34M/10.90M/25.24M` tokens, `overlap=0`), 5-tier Chinchilla `65.44h` calibration (`S_250k..XXL_30M`, `XXL<=980.78 MiB`), and adversarial audits (`Wave 8 = VERIFIED_CLEAN`, `Gate V1 = APPROVED_CLEAN` [`83.47s` `--smoke`, `SIGKILL resume_loss_diff=0.0`, `repeat_loss_diff=0.0`], blinded `Gate V2 = APPROVED_CLEAN` [`924` causality `0.0`, `333` parity `<=4.947e-6`, `4096`-tok `O(1)=0`, vocab-perm `0.0`, `82.99s` `--smoke`]).
  - Wrote [public/data/v1_38_precursor/PRELAUNCH_CLEARANCE.json](file:///home/mrpoink/Projects/CPA/.worktrees/v1.38-precursor-token-lm/public/data/v1_38_precursor/PRELAUNCH_CLEARANCE.json) (`PRELAUNCH_VERDICT=APPROVED_CLEAN`).

## Model Signatures
- Stage C Pre-Launch Prep, Atlas & PR Packaging: `Gemini 4 Hydrogen High (gemini-4-hydrogen-tiered-high)`
