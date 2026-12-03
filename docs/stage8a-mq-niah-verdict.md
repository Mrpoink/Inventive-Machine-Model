# Stage 8a Verbatim Multi-Query Needle-in-a-Haystack (`MQ-NIAH`, `L=64 -> 512`) & `IMM-HybridKV` Verdict

- **Branch:** `cursor/stage8a-mq-niah-hybridkv` (cut from `origin/main`)
- **Package:** `python/imm_stage8a_mq_niah/`
- **Gate Hash:** `ea669f88306f87b1802d3447d9b99c5202c3044a5f6305b9e99470fb75ae427b`
- **World SHA-256 (`world.py`):** `0e8f7bca3a2ba76dcb992d89a0143654cc43f389148a84019185065c57eb5943`
- **Data SHA-256 (`seed=2026`):** `a1241b3d712abd341991ebffa782043e95473c432206a7937a580a7f61c76a0a`
- **Flags:** `public_beat_claim = false`, `is_general_model = false`
- **Hardware & Runtime:** `NVIDIA GeForce RTX 5070` (`CUDA_VISIBLE_DEVICES=0`, `max_workers=4` spawn, `threads=1`, `torch 2.15.0+cu132`, CUDA `13.2`), peak VRAM `658.03 MiB` (`689996800 B`), pool wall-clock `3826.75 s` (`sum_seed_seconds = 15037.68 s`, 12 runs: seeds `51–60` + `51_repeat` + blind seed `8`).
- **Determinism & Causality:** Seed `51` `repeat_gap = 0.00e+00` (`<= 1e-4`), `future_peek_max = 0.00e+00` across all 5 models (both finite perturbation & autograd gradient checks).

---

## 1. Matched Parameter Parity (`non_emb in [95,000, 105,000]`, `pos_emb = 0`)

| Model (`51–60`) | `non_emb` | `emb` | `pos_emb` | `total` | `prefill_ms_per_batch_L512` (`B=64`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `8a-CausalTF-RoPE` | `101,152` | `6,336` | `0` | `107,488` | `37.19 ± 7.14 ms` |
| `8a-Mamba2-SSD` | `100,776` | `6,336` | `0` | `107,112` | `12.97 ± 2.49 ms` |
| `8a-DeltaProduct` | `100,792` | `6,336` | `0` | `107,128` | `39.76 ± 11.28 ms` |
| `8a-IMM-PureStable` | `100,856` | `6,336` | `0` | `107,192` | `237.87 ± 95.94 ms` |
| `8a-IMM-HybridKV` | `100,858` | `6,336` | `0` | `107,194` | `639.90 ± 192.38 ms` |

---

## 2. Locked 10-Seed Pooled (`51–60`) Verbatim Recall (`Acc / ExactSeq / NLL`, trained strictly on `L=64`)

| Model (`51–60`) | `L=64 (ID)` | `L=128 (OOD)` | `L=256 (OOD)` | `L=512 (OOD)` |
| --- | --- | --- | --- | --- |
| `8a-CausalTF-RoPE` | `0.9986 / 0.9944 / 0.0046` | `0.8915 / 0.6494 / 0.6367` | `0.4982 / 0.0954 / 3.7653` | `0.1508 / 0.0012 / 7.9618` |
| `8a-Mamba2-SSD` | `0.9793 / 0.9240 / 0.0603` | `0.9731 / 0.8998 / 0.0823` | `0.9311 / 0.7722 / 0.2598` | `0.7631 / 0.4140 / 1.0706` |
| `8a-DeltaProduct` | `0.9945 / 0.9788 / 0.0214` | `0.9951 / 0.9810 / 0.0195` | `0.9954 / 0.9824 / 0.0169` | `0.9923 / 0.9706 / 0.0285` |
| `8a-IMM-PureStable` | `0.1789 / 0.0002 / 2.3315` | `0.1630 / 0.0002 / 2.4534` | `0.1349 / 0.0000 / 2.8569` | `0.1060 / 0.0000 / 3.4694` |
| `8a-IMM-HybridKV` | `0.9956 / 0.9836 / 0.0101` | `0.9909 / 0.9660 / 0.0256` | `0.9841 / 0.9450 / 0.0439` | `0.9807 / 0.9330 / 0.0527` |

---

## 3. Paired Wilcoxon Signed-Rank Tests (`51–60`, `n = 10`: `8a-IMM-HybridKV` vs Rivals)

| Rival (`8a-IMM-HybridKV` vs Rival) | `L=64` Acc (`diff / p / wins`) | `L=128` Acc (`diff / p / wins`) | `L=256` Acc (`diff / p / wins`) | `L=512` Acc (`diff / p / wins`) | `L=512` NLL (`diff / p`) |
| --- | --- | --- | --- | --- | --- |
| `8a-CausalTF-RoPE` | `-0.0030` (`p=0.29688`, `2/10`) | `+0.0994` (`p=0.00195`, `10/10`) | `+0.4859` (`p=0.00195`, `10/10`) | `+0.8299` (`p=0.00195`, `10/10`) | `-7.9091` (`p=0.00195`) |
| `8a-Mamba2-SSD` | `+0.0163` (`p=0.00781`, `8/10`) | `+0.0178` (`p=0.00391`, `9/10`) | `+0.0530` (`p=0.00195`, `10/10`) | `+0.2176` (`p=0.00195`, `10/10`) | `-1.0179` (`p=0.00195`) |
| `8a-DeltaProduct` | `+0.0011` (`p=0.54102`, `6/10`) | `-0.0042` (`p=0.43164`, `5/10`) | `-0.0113` (`p=0.27539`, `4/10`) | `-0.0116` (`p=0.49219`, `5/10`) | `+0.0242` (`p=0.62500`) |
| `8a-IMM-PureStable` | `+0.8168` (`p=0.00195`, `10/10`) | `+0.8279` (`p=0.00195`, `10/10`) | `+0.8493` (`p=0.00195`, `10/10`) | `+0.8748` (`p=0.00195`, `10/10`) | `-3.4166` (`p=0.00195`) |

---

## 4. Blind Seed `8` Verification (`L=64..512`, `Acc / NLL`)

| Model (`Seed 8`) | `L=64 (ID)` | `L=128 (OOD)` | `L=256 (OOD)` | `L=512 (OOD)` |
| --- | --- | --- | --- | --- |
| `8a-CausalTF-RoPE` | `0.9990 / 0.0047` | `0.8780 / 0.7752` | `0.6510 / 2.1746` | `0.3170 / 4.3893` |
| `8a-Mamba2-SSD` | `0.9845 / 0.0513` | `0.9840 / 0.0592` | `0.9440 / 0.1945` | `0.7880 / 0.8714` |
| `8a-DeltaProduct` | `0.9940 / 0.0241` | `0.9985 / 0.0071` | `0.9950 / 0.0139` | `0.9960 / 0.0176` |
| `8a-IMM-PureStable` | `0.1770 / 2.3171` | `0.1665 / 2.4077` | `0.1540 / 2.7330` | `0.1300 / 3.2411` |
| `8a-IMM-HybridKV` | `1.0000 / 0.0001` | `1.0000 / 0.0001` | `1.0000 / 0.0001` | `1.0000 / 0.0001` |
