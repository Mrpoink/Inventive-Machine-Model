# Query-only k repair

**Overall: `FAIL`.** Winner: **NONE**. Hole closed: **false**.
Not a general model. μ/σ frozen. Emit is law then rebuild. Chance is 0.20 over five laws.

Gate hash `27ed76803e6c36ebb01c529e563ca6a614a2b05e005db5e5cf3d7e3d5254aaff`. MI gap on seeds 0–3: **0.000** bits (raw 0.092, shuffle 0.092).

## Eligible attempts (pooled / blind 2–3 / fresh 7)

| Arm | Verdict | k | t1 | t4 | within_iso | class_bal | wrong_label | zero | shuffle | noise |
|-----|:-------:|--:|---:|---:|-----------:|----------:|------------:|-----:|--------:|------:|
| meta_selector | FAIL | 0.198 / 0.199 / 0.193 | 0.208 | 0.296 | 0.210 / 0.243 / 0.253 (FAIL) | 0.338 (FAIL) | 0.201 | 0.196 | 0.206 | 0.203 |
| deltanet_fw | FAIL | 0.198 / 0.191 / 0.191 | 0.203 | 0.275 | 0.234 / 0.215 / 0.317 (FAIL) | 0.333 (FAIL) | 0.205 | 0.202 | 0.197 | 0.204 |
| energy_consistency | FAIL | 0.200 / 0.203 / 0.199 | 0.205 | 0.283 | 0.218 / 0.226 / 0.194 (FAIL) | 0.329 (FAIL) | 0.208 | 0.202 | 0.206 | 0.204 |
| enumerate_snap | FAIL | 0.209 / 0.214 / 0.195 | 0.210 | 0.241 | 0.186 / 0.232 / 0.195 (FAIL) | 0.337 (FAIL) | 0.204 | 0.203 | 0.215 | 0.216 |
| bayes_address | FAIL | 0.208 / 0.205 / 0.183 | 0.208 | 0.208 | 0.089 / 0.176 / 0.000 (FAIL) | 0.331 (FAIL) | 0.204 | 0.190 | 0.208 | 0.206 |
| invariant_symmetry | FAIL | 0.201 / 0.206 / 0.188 | 0.205 | 0.285 | 0.189 / 0.339 / 0.164 (FAIL) | 0.334 (FAIL) | 0.204 | 0.197 | 0.205 | 0.193 |
| constant_prior | PASS | 0.211 / 0.216 / 0.185 | 0.211 | 0.211 | 0.351 / 0.355 / 0.310 (FAIL) | 0.333 (FAIL) | 0.210 | 0.211 | 0.211 | 0.211 |
| mode_bits | PASS | 1.000 / 1.000 / 1.000 | 1.000 | 1.000 | 1.000 / 1.000 / 1.000 (FAIL) | 1.000 (FAIL) | 0.000 | 0.211 | 0.192 | 1.000 |
| oracle_rebuild | PASS | 1.000 / 1.000 / 1.000 | 1.000 | 1.000 | 1.000 / 1.000 / 1.000 (FAIL) | 1.000 (FAIL) | 0.000 | 1.000 | 1.000 | 1.000 |
| one_demo | PASS | 0.977 / 0.972 / 0.974 | 0.980 | 1.000 | 1.000 / 1.000 / 1.000 (PASS) | 0.958 (PASS) | 0.000 | 0.201 | 0.194 | 0.210 |
| meta_support | DIAGNOSTIC | 0.853 / 0.851 / 0.892 | 0.855 | 0.873 | 0.842 / 0.840 / 0.905 (PASS) | 0.887 (PASS) | 0.018 | 0.207 | 0.193 | 0.204 |
| orbit_delta | PASS | 0.977 / 0.978 / 0.971 | 1.000 | 1.000 | 1.000 / 1.000 / 1.000 (PASS) | 0.960 (PASS) | 0.000 | 0.201 | 0.210 | 0.211 |
| deltanet_orbit | DIAGNOSTIC | 0.139 / 0.131 / 0.174 | 0.143 | 0.176 | 0.124 / 0.150 / 0.189 (FAIL) | 0.231 (FAIL) | 0.203 | 0.207 | 0.196 | 0.193 |

## Invariant arm

`invariant_symmetry` reads μ-block and σ-circle residuals, fixed-set bits, and per-law orbit periods and displacements. Those features are computed from x and the known law bank. They do not include a demo, a mode bit, or the active law id. On a clean lattice point both residuals are 0, so the residual channels are empty. Shared isometries are plus1, plus3, and mirror.

| Split | k | t1 | t4 | within_iso | iso shuffle | iso noise | class_bal | wrong_label |
|-------|--:|---:|---:|-----------:|------------:|----------:|----------:|------------:|
| pooled 0–3 | 0.201 | 0.205 | 0.285 | 0.189 | 0.196 | 0.232 | 0.334 | 0.204 |
| blind 2–3 | 0.206 | 0.214 | 0.304 | 0.339 | 0.346 | 0.307 | 0.333 | 0.214 |
| fresh 7 | 0.188 | 0.188 | 0.296 | 0.164 | 0.163 | 0.373 | 0.331 | 0.222 |

Open-k **FAIL**. Iso separation **FAIL** (bar 0.60). Class claim **FAIL** (balanced accuracy 0.334, chance 0.333). Indistinguishability holds: every split's within_iso is ≤0.45, and the blind 0.339 sits next to its own feature shuffle 0.346. Wrong-law path t1 is 0.210 pooled. Zero / shuffle / noise k are 0.197 / 0.205 / 0.193.

Mode bits and the oracle also show within_iso 1.000. Their iso-separation cell stays FAIL because geometry noise leaves that 1.000 in place. The channel is k itself. One labeled demo (k 0.977) and the closed-form unlabeled step (k 0.977) do separate the isometries, and noise and shuffle take them back to chance. The learned 4-point DeltaNet does not (k 0.139) under the pre-registered 30 epochs.

## Reading

No eligible arm cleared the open gates. x is exactly the address, and k is drawn independently of that address, so every function of x is capped by the Bayes address mode. On held cabinets that mode is the training prior, which is chance. One labeled demo and one unlabeled transition both identify the law, up to the mirror/stay fixed points at slots 0 and 8. Those are different observations. Mode bits remain an oracle channel. invariant_symmetry open-k FAIL, iso_separation FAIL, class_claim FAIL, indistinguishable=true. Pooled k=0.201, within_iso=0.189, class_balanced=0.334, wrong_label=0.204. The query-only hole is not repaired.

Voids: none.
