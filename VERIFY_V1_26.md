POST_STAGE0_AUDIT = VERIFIED_CLEAN
failures = 0
stage1_unlocked = False
funnel_decision = STAGE0_HARD_STOP
public_beat_claim = False
is_general_model = False

# VERIFY v1.26.0 / v1.26.1 — Worker V Independent Stage-0 Audit & Dual-GPU Kernel Parity Certificate

- **Audit Verdict:** `VERIFIED_CLEAN` (`failures=0`, `stage1_unlocked=False`, `funnel_decision=STAGE0_HARD_STOP`, `public_beat_claim=False`, `is_general_model=False`)
- **Baseline Integrity:** `370/370` baseline files SHA-256 bit-identical (`0` mismatches); `0` dirty tracked baseline files in git; `gate_sha256=5e38ac5b654919764b74b1254c3c074ffcb878613a778bb0cf499ed7e06fcacc`
- **AST & Structural Scan (`persistent_cabinet_v126_cuda.py` + `imm_v1_26_unify/*.py`):** `8` files scanned, `0` AST violations, `blockDim.x=256`, `compute_o1_state_bytes_v126(4, 2)=47624`, `o1_byte_diff=0`, `zero_test_access=True`, unified Lie+KV+MicroRing architecture verified, no fallback scaffolds
- **Live Dual-GPU CUDA Kernel & Model Parity:**
  - `cuda:0` (`NVIDIA GeForce RTX 5070`): `Op1 fwd_max=7.63e-06` (`rel=8.21e-06`, `cos=1.00000000`), `Op2 fwd_max=4.17e-07` (`rel=5.58e-07`), `J2 beta=1.0 fwd=9.37e-06` (`rel=9.46e-06`), `repeat_diff=0.0`, `beta0_drift=0.0`, `no_grad_ckpt_bytes=0`, `future_peek=0.0`
  - `cuda:1` (`NVIDIA GeForce RTX 3060`): `Op1 fwd_max=7.63e-06` (`rel=7.68e-06`, `cos=1.00000000`), `Op2 fwd_max=4.17e-07` (`rel=5.58e-07`), `J2 beta=1.0 fwd=9.37e-06` (`rel=9.56e-06`), `repeat_diff=0.0`, `beta0_drift=0.0`, `no_grad_ckpt_bytes=0`, `future_peek=0.0`
- **Stage-0 Artifact & Funnel Enforcement:** `public/data/v1_26_unify/napkin_probes_1_26.json` (`sha256=01e70aac0f09365c...`, `allow_nan=False`, `0` NaN/Inf/OOM), `0` Stage-1/Stage-2 pool result files, `0` pool checkpoints, `Probe 5` `val_only_zero_test_access=True`

## Independent Audit Checks

| # | Check | Status | Detail |
| --- | --- | --- | --- |
| C1 | Baseline SHA-256 manifest (370/370), git tracked cleanliness, gates.json honesty | **PASS** | verified=370/370 (expected=370), mismatches=0, git_dirty_tracked=0, gates_issues=0, gate_sha256=5e38ac5b6549 |
| C2 | AST zero-scaffold, blockDim.x==256, O(1) bytes==47624, zero_test_access & unified Lie+KV | **PASS** | scanned=8 files, violations=0, blockDim.x=256, o1_h4_l2=47624, o1_byte_diff=0, zero_test_access=True, unified=True |
| C3 | Live dual-GPU CUDA kernel & model parity on cuda:0 (RTX 5070) and cuda:1 (RTX 3060) | **PASS** | cuda:0(NVIDIA GeForce RTX 5070): op1_fwd=7.63e-06, op2_fwd=4.17e-07, j2_fwd=9.37e-06, rep=0.0, b0=0.0, nograd=0B, fp=0.0, cuda:1(NVIDIA GeForce RTX 3060): op1_fwd=7.63e-06, op2_fwd=4.17e-07, j2_fwd=9.37e-06, rep=0.0, b0=0.0, nograd=0B, fp=0.0 |
| C4 | Napkin JSON (allow_nan=False), Probe 1A..5 verdicts, zero test access & 0 Stage-1/2 files | **PASS** | nan_inf=0, p1a=True, p1b=True, p2=False, p3=True, p4=False (4a=True,4b=False), p5=False (5a=False:0.2363, 5b=True:0.5067), pool_files=0, issues=0 |

## Stage-0 Probe Summary (`napkin_probes_1_26.json`)

| Probe | Verdict | Key Audited Metrics |
| --- | --- | --- |
| **1A (`No-Op Persistence`)** | **PASS** | `beta=0` drift=`0.0`, `beta=1e-5` 4096-step drift=`0.002023` (`v_slots=0.04021`), `min_eig=0.3000`, `ring_zero_drift=0.0` |
| **1B (`J2 beta=1.0 Limit`)** | **PASS** | `max_fwd_diff=6.676e-06 < 1e-5`, `max_rel_grad_err=9.473e-07 < 1e-5`, `min_grad_cos=0.99999988` |
| **2 (`muP, Grads, Parity`)** | **FAIL** | `init_beta_mean=0.3356` (`0/1000` locked); `grads_512_tok_ok=False` (`kv_wk[0]=0.0`); `width_pass=False` (`grad_norm_spread=13.68%`, `h_out_rms_spread=16.86%`) |
| **3 (`5-Tier Parity & 32k`)** | **PASS** | 5-tier `non_emb` in `±3%`; `o1_byte_diff=0`; `future_peek=0.0`; `repeat_diff=0.0`; `L4M 32k B1=159.53 ms/q` (`B4=48.99 ms/q`) |
| **4 (`Unified Toys`)** | **FAIL** (`4A PASS`, `4B FAIL`) | `4A`: `best_val_acc=0.9531` (`steps=170`, `g_sep=+0.2961`); `4B` (`S_3` 8-hop): `S_250k=0.3594`, `Core_88k=0.2109` (`< 0.80`) |
| **5 (`seed=209 VAL-ONLY`)** | **FAIL** (`5a FAIL`, `5b PASS`) | `5b` (`S_250k` val_short): `acc=0.5067 >= 0.480`, `beta_dist=0.0543 <= 0.20`, `beta_diff=+0.4876 >= +0.25`; **`5a` (`Core_88k` S1..S4 val): `val_composite=0.2363 < 0.350`** |

## Stage-0 Hard-Stop Diagnosis

- **Why `S_250k` (`Probe 5b`) passed while `Core_88k` (`Probe 5a`) triggered `STAGE0_HARD_STOP`:**
  - `Probe 5b` (`S_250k` BABILong `val_short_haystack`) reached `0.5067` (`>= 0.480`) with `mean_beta_distractor = 0.0543` and `beta_diff = +0.4876`, confirming sparse haystack distractor suppression under the unified Lie+KV+MicroRing layer.
  - `Probe 5a` (`Core_88k` `S1..S4` val) reached `0.2363 < 0.350` (`S1=0.2699`, `S2=0.3509`, `S3=0.1992`, `S4=0.1250`) and `Probe 4B` dense 8-hop `S_3` reached `0.3594` (`S_250k`) / `0.2109` (`Core_88k`) `< 0.80` due to discrete `argmax` `w_route` blocking slot-routing gradients, `beta_sparsity_weight=0.005` + `p_ring_drop=0.5` under-updating dense transitions, and the shared single-layer `L_cab=1` residual readout replacing `J2-Ref`'s tied frame.
- **Funnel Certification:** `stage1_unlocked = False`, `funnel_decision = STAGE0_HARD_STOP`, `0` Stage-1/Stage-2 pool runs executed, `val_only_zero_test_access = True`.

Machine-readable audit JSON: `/home/mrpoink/Projects/CPA/.worktrees/v1.26-j2-lie-kv-unification/public/data/verify_v1_26_0_stage0.json`
