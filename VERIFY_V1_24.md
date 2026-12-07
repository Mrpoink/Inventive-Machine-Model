POST_POOL_AUDIT = VERIFIED_CLEAN
failures = 0
max_recompute_err = 0.0
repeat_gap = 0.0
Gate 1A = FAIL
Gate 1B = PASS
Gate 1C = FAIL
stage2_3_unlocked = False
funnel_decision = KILL_SWITCH_1_HARD_STOP

# VERIFY v1.24.1 — Worker V Independent Micro-Pool, Live Kernel Parity & Kill-Switch 1 Audit

- **Verdict:** `VERIFIED_CLEAN` (`failures=0`, `stage2_3_unlocked=False`, `funnel_decision=KILL_SWITCH_1_HARD_STOP`)
- **Baseline Manifest:** `370/370` files SHA-256 bit-identical (`0` mismatches); `gate_sha256=f8129bc35a66cc9b33eff658552d51eddc180b6143643de034346f6d29c8e1ea` matched across all 33 seed JSONs; `0` tracked git modifications
- **AST Zero-Scaffold Scan (`persistent_cabinet_v124_cuda.py` + `imm_v1_24_stack/*.py`):** `7` files scanned (`0` violations total; `0` in `persistent_cabinet_v124_cuda.py`; `0` in `models_1_24.py`; `14` detach locations audited; `1` diagnostic mask location audited)
- **Live Dual-GPU CUDA Parity (`verify_kernel_parity_v124`):**
  - `cuda:0` (`NVIDIA GeForce RTX 5070`): `max_fwd=5.75e-06`, `max_rel=6.87e-06`, `min_cos=1.00000000`, `repeat_diff=0.0`, `no_grad_ckpt=0B`, `bwd_smem=18144B`
  - `cuda:1` (`NVIDIA GeForce RTX 3060`): `max_fwd=5.75e-06`, `max_rel=5.67e-06`, `min_cos=1.00000000`, `repeat_diff=0.0`, `no_grad_ckpt=0B`, `bwd_smem=18144B`
- **Independent Full Recompute (`30` main seeds `51..60`):** `960` summary leaves across `1A`, `1B`, `1C` matched (`max_recompute_err=0.0`, exact `2^10` Wilcoxon agreement `38/38`)
- **Repeat Determinism (`seed_51` vs `seed_51_repeat`):** `repeat_gap_strict_max=0.0` (`repeat_gap_builder_max=0.0`) across all 3 pools
- **Integrity & Zero-Leak Audits (`37` JSONs):** `nan_inf_count=0`, `oom_hits=0`, `future_peek_max=0.0`, `y_test_scramble_gap=0.0`, `o1_byte_diffs={'1A': 0, '1B': 0, '1C': 0}`, `o1_state_bytes={'1A': {'IMM-v124': [6656], 'IMM-v123-Control': [12705]}, '1B': {'IMM-v124': [26624]}, '1C': {'IMM-v124-Core': [6656], 'J2-Ref': [12705]}}`
- **Honesty Flags:** `public_beat_claim=False`, `is_general_model=False`

## Check-by-Check Summary

| # | Check | Status | Detail |
| --- | --- | --- | --- |
| C1 | Baseline SHA-256 manifest (370/370), git tracked cleanliness, gates honesty | **PASS** | verified=370/370 (expected=370), mismatches=0, git_dirty_tracked=0, gate_sha256=f8129bc35a66 |
| C2 | AST Zero-Scaffold & stat/JSON contract scan (v1.24 kernel + stack) | **PASS** | scanned=7 files, violations=0, kernel_v=0, models_v=0, detach_audited=14, mask_audited=1 |
| C3 | Live CUDA fwd+bwd parity test on GPU 0 (cuda:0) and GPU 1 (cuda:1) | **PASS** | cuda:0(NVIDIA GeForce RTX 5070): fwd=5.75e-06, rel=6.87e-06, cos=1.00000000, rep=0.0, nograd=0B, cuda:1(NVIDIA GeForce RTX 3060): fwd=5.75e-06, rel=5.67e-06, cos=1.00000000, rep=0.0, nograd=0B |
| C4 | Zero NaN/Inf (37 JSONs), Zero OOMs, Zero-Leak, O(1) Byte Diff == 0, Honesty Flags | **PASS** | nan_inf=0, ooms=0, future_peek_max=0.0, y_test_scramble_gap=0.0, o1_byte_diffs={'1A': 0, '1B': 0, '1C': 0}, o1_bytes={'1A': {'IMM-v124': [6656], 'IMM-v123-Control': [12705]}, '1B': {'IMM-v124': [26624]}, '1C': {'IMM-v124-Core': [6656], 'J2-Ref': [12705]}}, issues=0 |
| C5 | Bitwise repeat determinism (seed_51 vs seed_51_repeat across 1A, 1B, 1C) | **PASS** | repeat_gap_strict_max=0.0, repeat_gap_builder_max=0.0, issues=0 |
| C6 | Independent full recompute of all 3 summary JSONs from 30 raw seeds (51..60) | **PASS** | leaves_compared=960, max_recompute_err=0.0, wilcoxon_impl_agree=38/38, issues=0 |
| C7 | Napkin probes + Gate 1A/1B/1C scoring + Kill-Switch 1 certification | **PASS** | napkin_ok=True, Gate1A=FAIL, Gate1B=PASS, Gate1C=FAIL, stage2_3_unlocked=False, funnel_decision=KILL_SWITCH_1_HARD_STOP |

## Gate 1A (`1A`: `S_250k`, BABILong `0k..32k`, `N=10` Seeds `51..60`) — **FAIL**

- Beats `IMM-v123-Control` (`5sp: +0.1145, p=0.001953`), `CausalTF-RoPE-Fair` (`5sp: +0.0488, p=0.001953`), `0p-LastMention` composite (`5sp: +0.0653, p=0.001953`), and `GatedDeltaNet-Fair` `Cal-NLL` (`6sp: -0.1857, p=0.001953`), with `beta_diff >= 0.15` in `10/10` seeds.
- **Fails significance vs `GatedDeltaNet-Fair` on acc** across 6-split (`+0.0037, p=0.492188`), 5-split `0k..32k` (`+0.0058, p=0.416016`), and `4k..32k` (`+0.0124, p=0.054688 > 0.05`), and trails `0p-LastMention` at `32k` (`0.2473 < 0.2533`).

| Arm | 6-Split Comp | 5-Split `0k..32k` | `4k..32k` | `16k` | `32k` | 5-Split Diff vs `IMM-v124` (`p`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `IMM-v124` | 0.3918 | 0.3700 | 0.3063 | 0.3057 | 0.2473 | primary |
| `IMM-v123-Control` | 0.2769 | 0.2555 | 0.1999 | 0.1887 | 0.1870 | +0.1145 (`p=0.001953`) |
| `GatedDeltaNet-Fair` | 0.3881 | 0.3642 | 0.2939 | 0.2747 | 0.2377 | +0.0058 (`p=0.416016`) |
| `CausalTF-RoPE-Fair` | 0.3501 | 0.3212 | 0.2436 | 0.2367 | 0.2207 | +0.0488 (`p=0.001953`) |
| `0p-Majority` | 0.1803 | 0.1780 | 0.1800 | 0.1800 | 0.1800 | +0.1920 (`p=0.001953`) |
| `0p-LastMention` | 0.3161 | 0.3047 | 0.2756 | 0.2667 | 0.2533 | +0.0653 (`p=0.001953`) |

## Gate 1B (`1B`: `L_4M`, BABILong `0k..32k` + `4M > 250k` Scaling, `N=10`) — **PASS**

- **`4M > 250k` Scaling:** 6-split Acc `+0.0214` (`p=0.001953`), 5-split `0k..32k` Acc `+0.0225` (`p=0.001953`), Cal-NLL `-0.0797` (`p=0.001953`).
- **Write-Gate Selectivity:** `beta_fact - beta_distractor >= +0.15` in `10/10` seeds (`0/10` negative, `mean=+0.4480`).
- **Long-Horizon vs `0p-LastMention`:** `16k`: `0.3323` vs `0.2667` (`+0.0657, p=0.001953`); `32k`: `0.2917` vs `0.2533` (`+0.0383, p=0.001953`).
- **Vs `GatedDeltaNet-Fair`:** 6-split `+0.0152` (`p=0.001953`), 5-split `+0.0194` (`p=0.003906`), `4k..32k` `+0.0292` (`p=0.005859`), Cal-NLL `-0.1789` (`p=0.001953`).

## Gate 1C (`1C`: `Core_88k`, StateBench `S1..S4` + `2A`, `N=10`) — **FAIL**

- **`IMM-v124-Core` Test Composite:** `0.1854 ± 0.0171` (threshold `>= 0.3400` — **FAIL**)
- **Vs `J2-Ref` (`0.3594`):** `-0.1740` (`p=0.001953`, threshold `>= -0.010` — **FAIL**)
- **Vs `GatedDeltaNetCoreSnapModel` (`0.2188`):** `-0.0334` (`p=0.001953`, threshold beat `GDN` at `p<=0.01` — **FAIL**)
- **`min_eig_lam_eff` Floor:** `0.3000` across all 10 seeds (`>= 0.25` — PASS)

Machine-readable audit JSON: `/home/mrpoink/Projects/CPA/.worktrees/v1.24-ringless-gated-decay-stack/public/data/verify_v1_24_1_micropool.json`
