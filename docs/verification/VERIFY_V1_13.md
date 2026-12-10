# Stage 1.13 Post-Pool Independent Audit (`VERIFY_V1_13.md`)

- **POST_POOL_AUDIT**: `VERIFIED_CLEAN`
- **Failures Count**: `0`
- **Track A `max_recompute_err`**: `0.000e+00` | `repeat_gap`: `0.000e+00`
- **Track B `max_recompute_err`**: `0.000e+00` | `repeat_gap`: `0.000e+00`
- **Pre-Pool Rerun (`verify_v1_13_1_prepool.py`)**: `PASS` (`violation_count=0`, `rc=0`)
- **Claim Scope**: `public_beat_claim = false`, `is_general_model = false` across all 24 seeds and both summary JSONs.

## 1. Track A (`1.13:1` & `1.13:2`) — 10-Seed Summary (`seeds 51..60`) & Promotion Gate

- **Val `M_best` (1.13:1)**: `M1`
- **Promotion Gate (`1.13:2`)**: **`KEEP_T4_M0`** (`T5b+M0` vs `T4+M0`: held-test `0.311857` vs `0.320599`, `diff=-0.008742`, exact two-sided Wilcoxon `p=0.322266`, `min_slice_diff=-0.025260`)
- **Blind Seed 8**: `T4+M0=0.305262`, `T5b+M0=0.289879` (`diff=-0.015383`)
- **O(log L) Parallel Scan Speedup (`T5b`/`T5c`)**: `2.12x ± 0.88x` (`min=1.14x`, `max=3.09x`)

### Stage 1.13:1 (Locked T4 × M0..M3)
| Filter | Val Mean | Test Mean ± Std | Diff vs T4+M0 (p) | Pronoun Misroute | Blip False Reset | True Flip Reset |
|---|---:|---:|---:|---:|---:|---:|
| `T4+M0` | `0.3029` | `0.3206 ± 0.0316` | `+0.0000` (`p=1.0000`) | `0.9920` | `0.0000` | `0.0021` |
| `T4+M1` | `0.3022` | `0.3204 ± 0.0317` | `-0.0002` (`p=0.3750`) | `0.0000` | `0.0000` | `0.0031` |
| `T4+M2` | `0.3010` | `0.3216 ± 0.0307` | `+0.0010` (`p=0.7695`) | `0.9925` | `0.0000` | `0.0000` |
| `T4+M3` | `0.3003` | `0.3214 ± 0.0307` | `+0.0008` (`p=0.6953`) | `0.0000` | `0.0000` | `0.0000` |

### Stage 1.13:2 (Trunks × {M0, M_best} + Rivals / Zero-Param Floors)
| Arm | Val Mean | Test Mean ± Std | Diff vs T4+M0 (p) | S4 PyTrace Acc | PyTrace Grad Survival |
|---|---:|---:|---:|---:|---:|
| `T4+M0` | `0.3029` | `0.3206 ± 0.0316` | `+0.0000` (`p=1.0000`) | `0.1365` | `4.39e+07` |
| `T4+M_best` | `0.3027` | `0.3219 ± 0.0309` | `+0.0013` (`p=0.3750`) | `0.1365` | `4.39e+07` |
| `T5a+M0` | `0.2315` | `0.2367 ± 0.0120` | `-0.0839` (`p=0.0020`) | `0.1396` | `2.70e+07` |
| `T5a+M_best` | `0.2315` | `0.2366 ± 0.0116` | `-0.0840` (`p=0.0020`) | `0.1396` | `2.70e+07` |
| `T5b+M0` | `0.3057` | `0.3119 ± 0.0301` | `-0.0087` (`p=0.3223`) | `0.1281` | `3.21e+07` |
| `T5b+M_best` | `0.3051` | `0.3118 ± 0.0307` | `-0.0088` (`p=0.3223`) | `0.1281` | `3.21e+07` |
| `T5c+M0` | `0.2226` | `0.2176 ± 0.0155` | `-0.1030` (`p=0.0020`) | `0.1313` | `4.10e+07` |
| `T5c+M_best` | `0.2231` | `0.2177 ± 0.0156` | `-0.1029` (`p=0.0020`) | `0.1313` | `4.10e+07` |
| `1.11-GatedDeltaNet-Fair` | `0.2453` | `0.2253 ± 0.0108` | `T4+M0−rival=+0.0953` (`p=0.0020`) | `0.1167` | `2.43e-03` |
| `1.11-CausalTF-RoPE-Fair` | `0.1783` | `0.1818 ± 0.0111` | `T4+M0−rival=+0.1388` (`p=0.0020`) | `0.1365` | `2.94e-01` |
| `0p-Majority` | `—` | `0.1263 ± 0.0096` | `vs_t4_m0=-0.1943` (`p=0.0020`) | `0.1052` | `0.0` |
| `0p-ActionMarginal` | `—` | `0.2032 ± 0.0097` | `vs_t4_m0=-0.1174` (`p=0.0020`) | `0.1052` | `0.0` |

## 2. Track B (`1.13:3` & `1.13:4`) — 10-Seed Summary (`seeds 51..60`)

| Arm | P1 Text Acc | P2 Text Acc | P4 Consq Acc | Gen-Chat Drift (%) |
|---|---:|---:|---:|---:|
| `0p-Lexical-Empirical` | `0.1938 ± 0.0000` | `0.1313 ± 0.0000` | `—` | `—` |
| `1.13-Qwen3-NoMemory` | `0.1375 ± 0.0000` | `0.1375 ± 0.0000` | `0.0688 ± 0.0000` | `+0.0000%` |
| `1.13-Qwen3-TurnRAG-Top4` | `0.1625 ± 0.0000` | `0.0563 ± 0.0000` | `0.0500 ± 0.0000` | `-31.1002%` |
| `1.13-GatedDeltaNet-Sidecar-R0` | `0.1588 ± 0.0360` | `0.1187 ± 0.0208` | `0.1613 ± 0.0294` | `—` |
| `1.13-GatedDeltaNet-Sidecar-R1` | `0.1375 ± 0.0000` | `0.1375 ± 0.0000` | `0.0688 ± 0.0000` | `+0.0000%` |
| `1.13-GatedDeltaNet-Sidecar-R3` | `0.1375 ± 0.0000` | `0.1375 ± 0.0000` | `0.0675 ± 0.0065` | `+0.0000%` |
| `1.13-IMM-Sidecar-R0` | `0.1394 ± 0.0463` | `0.1175 ± 0.0206` | `0.1381 ± 0.0424` | `—` |
| `1.13-IMM-Sidecar-R1` | `0.1375 ± 0.0000` | `0.1375 ± 0.0000` | `0.0688 ± 0.0000` | `+0.0000%` |
| `1.13-IMM-Sidecar-R2` | `0.1250 ± 0.0226` | `0.1369 ± 0.0035` | `0.0838 ± 0.0262` | `-17.7838%` |
| `1.13-IMM-Sidecar-R3` | `0.1331 ± 0.0138` | `0.1375 ± 0.0000` | `0.0675 ± 0.0040` | `+0.0000%` |
| `1.13-IMM-Sidecar-R4` | `0.1331 ± 0.0138` | `0.1375 ± 0.0000` | `0.0675 ± 0.0040` | `+0.0000%` |

### Paired Wilcoxon (1.13-IMM-Sidecar vs 1.13-GatedDeltaNet-Sidecar)
| Mode | P1 Diff (p) | P2 Diff (p) | P4 Diff (p) |
|---|---:|---:|---:|
| `R0` | `-0.0194` (`p=0.3340`) | `-0.0012` (`p=0.9512`) | `-0.0231` (`p=0.1602`) |
| `R1` | `+0.0000` (`p=1.0000`) | `+0.0000` (`p=1.0000`) | `+0.0000` (`p=1.0000`) |
| `R3` | `-0.0044` (`p=1.0000`) | `+0.0000` (`p=1.0000`) | `+0.0000` (`p=1.0000`) |

### Task P3 (Unsegmented ProPara) & Layer-14 vs Layer-28 Diagnostics
- **P3 Held-Entity Acc**: `0.6512 ± 0.0202` | **Overall Acc**: `0.5810 ± 0.0264` | **Macro-F1**: `0.4381` | **MDL AUROC**: `0.5703`
- **L14 vs L28 Raw/De-sinked Diagnostics**: `raw_snr_l14=0.05369`, `raw_snr_l28_raw=0.01769`, `raw_snr_l28_desinked=0.00936`, `p3_e_obs_snr=0.05048`, `erank(raw->desinked)=54.13->78.65`
- **Blind Seed 8 (`IMM-Sidecar`)**: `R0_P1=0.1125`, `R1_P1=0.1375`, `R4_P4=0.0688`, `P3_held=0.6420`

## 3. Baseline Immutability (`1.11` & `1.12` SHA-256)

- **Upstream Git Diff Clean**: `{'v1.11-baseline-stress': True, 'v1.11-prose-invention': True, 'v1.12-knockout-tournament': True}`
- **Baseline Packages SHA-256 Equal**: `{'imm_v1_11_1_stress': True, 'imm_v1_12_tournament': True, 'imm_v1_11_2_prose_invention': True}`
- **`v1_12_trunks_ckpts` Unchanged (13/13)**: `True`
