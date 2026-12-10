# Stage 10a (Wall 1: Compositional Disentanglement, Associative Reconsolidation, & Mechanistic X-Ray) Verdict

- **Stage:** `stage10a_wall1_comp_recon`
- **Gate Hash:** `1fd5cc77d4acbbd6120bbaf72ca8787388b79b14e7450131eb30fd3492f90db6`
- **World SHA-256:** `31af4fa327d32d9afdec445b462779f7e9f61b1f8e12fb9fe8bcf0ecdf3a888e`
- **Flags:** `public_beat_claim = false`, `is_general_model = false`
- **Compute & Audit (`12` runs: seeds `51..60`, `51_repeat`, blind `8`):** `pool_wall_seconds = 1031.94 s`, `peak_vram_mib_max = 399.25 MiB`, `repeat_gap = 0.0e+00`, `future_peek_max = 0.0e+00`, `y_test_scramble_gap = 0.0e+00`.
- **Overall Gates Passed:** `False` (honest mixed result: mechanism gates & statistical superiority PASS; absolute `0.65` accuracy thresholds MISS).

## 1. Gate Check Summary

| Gate | Actual | Threshold | Status |
| --- | ---: | ---: | --- |
| `proto_a_held_novel_min` (`10a-MultOp-Disentangled` `p2_all`) | `0.5866` | `>= 0.65` | **MISS** |
| `proto_a_must_beat_rivals_p_max` (max Wilcoxon `p` vs 4 neural rivals) | `0.01953` | `<= 0.05` | **PASS** |
| `proto_b_ctx_transfer_min` (`10a-MultOp-Reconsolidate` `contextual`) | `0.5365` | `>= 0.65` | **MISS** |
| `proto_b_core_bleed_max` (`isolated_core - recon_core`) | `0.0023` | `<= 0.03` | **PASS** |
| `repeat_tol` (all numeric fields `seed_51` vs `seed_51_repeat`) | `0.0e+00` | `<= 0.0001` | **PASS** |
| `future_peek_max` | `0.0e+00` | `<= 1e-05` | **PASS** |
| `y_test_scramble_gap_exact` | `0.0e+00` | `== 0.0` | **PASS** |

## 2. Protocol A — 10-Seed Pooled (`51..60`, `mean ± std [min, max]`)

| Arm | `Seen` (`p2_all`) | `Held-Syntax` (`p2_all`) | `Held-NovelCombo` (`p2_t0`) | `Held-NovelCombo` (`p2_all`) | Wilcoxon `p` (`Dis` vs Arm, `p2_all`) |
| --- | --- | --- | --- | --- | ---: |
| `ZeroParam-Majority` | `0.1269 ± 0.0165` (`[0.1059, 0.1597]`) | `0.1236 ± 0.0087` (`[0.1055, 0.1380]`) | `0.1187 ± 0.0217` (`[0.0859, 0.1484]`) | `0.1233 ± 0.0110` (`[0.1055, 0.1406]`) | `0.00195` (`+0.4633`, 10/10) |
| `ZeroParam-ActionMarginal` | `0.2542 ± 0.0211` (`[0.2205, 0.2986]`) | `0.2660 ± 0.0231` (`[0.2214, 0.2904]`) | `0.2109 ± 0.0426` (`[0.1641, 0.3047]`) | `0.2237 ± 0.0176` (`[0.1979, 0.2552]`) | `0.00195` (`+0.3629`, 10/10) |
| `10a-GatedDeltaNet-Fair` | `0.3901 ± 0.0349` (`[0.3420, 0.4392]`) | `0.4046 ± 0.0443` (`[0.3333, 0.4622]`) | `0.3070 ± 0.0306` (`[0.2344, 0.3594]`) | `0.3178 ± 0.0132` (`[0.2995, 0.3398]`) | `0.00391` (`+0.2687`, 9/10) |
| `10a-CausalTF-RoPE-Fair` | `0.3821 ± 0.0359` (`[0.3142, 0.4306]`) | `0.3911 ± 0.0365` (`[0.3216, 0.4349]`) | `0.2938 ± 0.0608` (`[0.2031, 0.3984]`) | `0.3224 ± 0.0284` (`[0.2734, 0.3711]`) | `0.00391` (`+0.2642`, 9/10) |
| `10a-ObsRLS-Additive` | `0.4111 ± 0.1507` (`[0.1667, 0.6215]`) | `0.4176 ± 0.1448` (`[0.1784, 0.6107]`) | `0.2953 ± 0.0967` (`[0.1328, 0.4219]`) | `0.2915 ± 0.0814` (`[0.1914, 0.4362]`) | `0.00195` (`+0.2951`, 10/10) |
| `10a-MultOp-Unconstrained` | `0.7667 ± 0.0481` (`[0.6806, 0.8351]`) | `0.7630 ± 0.0529` (`[0.6797, 0.8477]`) | `0.4391 ± 0.0487` (`[0.3594, 0.5156]`) | `0.4372 ± 0.0591` (`[0.3359, 0.5234]`) | `0.01953` (`+0.1493`, 8/10) |
| `10a-MultOp-Disentangled` | `0.8175 ± 0.0484` (`[0.7535, 0.8767]`) | `0.8202 ± 0.0501` (`[0.7474, 0.8776]`) | `0.5828 ± 0.1472` (`[0.4062, 0.8359]`) | `0.5866 ± 0.1510` (`[0.3268, 0.8021]`) | — |

- **Blind Seed `8` (`Held-NovelCombo` `p2_all`):** `10a-MultOp-Disentangled` `0.5898` vs `Unconstrained` `0.3711`, `CausalTF-RoPE-Fair` `0.3216`, `GatedDeltaNet-Fair` `0.3268`, `ObsRLS-Additive` `0.2747`.

## 3. Protocol B — 3-Episode Reconsolidation (`51..60`, `mean ± std [min, max]`)

| Arm | `Core Preservation` (`Ep3 16..19`) | `Contextual` (`Ep3 20..23`) | `Ctx First-2` (`Ep3 20..21`) |
| --- | --- | --- | --- |
| `0p-Recon-Majority` | `0.1240 ± 0.0101` (`[0.1068, 0.1372]`) | `0.1276 ± 0.0079` (`[0.1181, 0.1415]`) | `0.1318 ± 0.0114` (`[0.1181, 0.1580]`) |
| `0p-Recon-ActionMarginal` | `0.1246 ± 0.0054` (`[0.1181, 0.1345]`) | `0.1304 ± 0.0095` (`[0.1181, 0.1502]`) | `0.1295 ± 0.0088` (`[0.1181, 0.1441]`) |
| `10a-GatedDeltaNet-Concat` | `0.3383 ± 0.0267` (`[0.3030, 0.3924]`) | `0.6527 ± 0.0405` (`[0.5781, 0.7049]`) | `0.4319 ± 0.0250` (`[0.4010, 0.4757]`) |
| `10a-MultOp-Isolated` | `0.7147 ± 0.1450` (`[0.5087, 0.9106]`) | `0.4462 ± 0.1724` (`[0.1970, 0.6450]`) | `0.3644 ± 0.1283` (`[0.1684, 0.5330]`) |
| `10a-MultOp-Reconsolidate` | `0.7123 ± 0.1424` (`[0.5095, 0.9097]`) | `0.5365 ± 0.2212` (`[0.1988, 0.8464]`) | `0.5210 ± 0.2139` (`[0.1823, 0.8125]`) |

- **Transitive Transfer Gain (`Reconsolidate - Isolated` contextual):** `+0.0903 ± 0.0638` (Wilcoxon `p = 0.00195`, `10/10`).
- **Core Physics Bleed (`Isolated_core - Reconsolidate_core`):** `+0.0023 ± 0.0063` (gate `<= 0.03`: **PASS**; Wilcoxon `p = 0.25000`).
- **Reconsolidate vs `10a-GatedDeltaNet-Concat`:** `Core` `+0.3740` (`p = 0.00195`, `10/10`), `Contextual` `-0.1162` (`p = 0.16016`, `4/10`).

## 4. Mechanistic X-Ray (`51..60`, `mean ± std`)

- `oracle_m_ceiling_acc`: `0.5822 ± 0.1572` (`p2_t0`: `0.5570 ± 0.1598`)
- `single_start_gn_acc` (`S=1`): `0.5854 ± 0.1515` | `multistart_gn_acc` (`S=4`): `0.5866 ± 0.1510` | `basin_escape_gain`: `+0.0012 ± 0.0026`
- `commutator_ratio` (`Disentangled`): `0.2104 ± 0.0032` vs (`Unconstrained`): `0.2152 ± 0.0031`
- `jac_cond_number`: `16.7757 ± 18.3701` | `nullspace_energy_frac`: `0.1311 ± 0.1874`
- `eobs_erank`: `7.3075 ± 1.5637` | `eobs_snr_state_over_syntax`: `38.4836 ± 26.4411` | `eact_snr_act_over_syntax`: `5.6933 ± 2.2550`
- **Walsh-Hadamard 16-Term (`deg1 / deg2 / deg3+4`):**
  - `10a-ObsRLS-Additive`: `0.8429 / 0.0971 / 0.0600`
  - `10a-MultOp-Unconstrained`: `0.9028 / 0.0827 / 0.0144`
  - `10a-MultOp-Disentangled`: `0.9749 / 0.0225 / 0.0026`
