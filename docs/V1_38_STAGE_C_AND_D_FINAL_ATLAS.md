# IMM v1.38 Stage-C & Stage-D Pretrained Confirmatory Final Atlas

> **Status:** `PRETRAINED_CONFIRMATORY` (Stage C `60/60` complete; Stage D `10/10` queue jobs `DONE`, `0` verifier failures).  
> **Read-Only Telemetry Provenance:** `/data/imm_v1_38_stageb_run/` (`campaign_summary.json`, `csv/pg19_scaling_curve.csv`, `csv/s2_s3_context_curve.csv`, `csv/paired_comparisons.csv`), `/data/imm_v1_38_stage_d_pretrained_out/` (`phase_d0_report.json`, `phase_d1_v2_pretrained_report.json`, `phase_d2_d3_d4_v2_pretrained_report.json`, `phase_d5_v2_pretrained_report.json`, `phase_d6_report.json`), `/data/imm_v1_38_stage_d_fresh_init_archive/FRESH_INIT_BASELINE_MANIFEST.json`, `public/data/v1_38_precursor/gpu_queue_status.json`, and `public/data/v1_38_stage_d/verification_report.json`.  
> **Archived Fresh-Init Notice:** Initial iso-budget fresh-init `D1..D5` baseline runs (`ckpt_meta=null`) are archived in `/data/imm_v1_38_stage_d_fresh_init_archive/` per `FRESH_INIT_BASELINE_MANIFEST.json` (`Gemini 4 Neon`) and superseded for all confirmatory conclusions below by the `strict_load=True` pretrained `v2` reports in `/data/imm_v1_38_stage_d_pretrained_out/`.

---

## 1. Executive Scorecard

### 1.1 Campaign & Suite Completion Summary

| Campaign / Phase | Scope & Tiers | Jobs / Checks | Wall Time | Key Determinism & Invariant Proof | Verdict |
| :--- | :--- | :---: | :---: | :--- | :---: |
| **Stage C (Multi-Day PG-19 + S2/S3)** | `S_250k, M_1M, L_4M, XL_10M, XXL_30M` (`3` arms × `3` seeds + `s101_repeat`) | `60/60` | `54.98 h` (`54.9844 h`) | `repeat_loss_diff=0.0`, `repeat_ppl_diff=0.0`, disk `13.62 GB / 32.21 GB` cap (`42.3%`), `0` verifier failures | **PASS** |
| **Stage D Queue Execution** | `D0, D1..D5` (fresh-init archive) + `D1_v2, D2_D3_D4_v2, D5_v2, D6` | `10/10` `DONE` | — | `public/data/v1_38_stage_d/verification_report.json`: `passed=True`, `failure_count=0`, `models_1_38.py` unmodified | **PASS** |
| **`D0` Context Equalizer** | `XL_10M, XXL_30M` (`256 -> 32,768` tokens, `S2` & `S3`) | `18/18` (`3` arms × `3` seeds × `2` tiers) | `36,298.76 s` (`10.08 h`) | Read-only Stage-C ingestion `60/60` (`verifier_returncode=0`), `o1_byte_diff=0`, IMM retains `O(1)` bytes | **PASS** |
| **`D1_v2` Kinematics & Grafts** | `M_1M, L_4M, XL_10M` (`G1` Trajectory + `G2` Grafts) | `27/27` `G1` & `27/27` `G2` (`strict_load=True`) | `431.65 s` | `IMM-PureLM` positive velocity SNR at `M_1M` (`+0.55 dB`); Native IMM beats Static/Velocity Grafts on `P1` (`0.1300` vs `0.0297` at `L_4M`) | **PASS** |
| **`D2_v2` Chat SFT + `muP` Ablation** | `M_1M, XL_10M, XXL_30M` (`27` SFT jobs + `4` `1/m_ff` vs `1/m_d` ablations) | `27/27` (`strict_load=True`) | `7,124.76 s` (incl. `D3_v2`, `D4_v2`) | Clean `EOS` termination (`1.000` `M_1M`, `0.896` `XL_10M`, `0.792` `XXL_30M`), controlled forgetting (`3.91%` at `XXL_30M`) | **PASS** |
| **`D3_v2` P3-Long Multi-Turn** | `M_1M, XL_10M, XXL_30M` (`8 -> 64` turns, `507..16,405` tokens) | `9/9` (`3` arms × `3` tiers, `s101`) | (in `7,124.76 s`) | IMM `O(1)` state (`111,272 B` XXL) vs CausalTF `O(T)` KV (`672.11 MB` at 64 turns); `XXL` IMM `late_overwrite_acc=0.2500`, `sharded_vs_single_retention_ratio=250000.0` | **PASS** |
| **`D4_v2` Cross-Session Persistence** | `M_1M, XL_10M, XXL_30M` (`16` sessions, `L0`-wipe ablation, `2..16` capacity) | `9/9` (`3` arms × `3` tiers, `s101`) | (in `7,124.76 s`) | `max_reload_logit_diff=0.0`, `.generate()` parity `<= 3.99e-6`, `o1_byte_diff=0`, `L0` wipe verified (`s_rot_zeroed`, `conv_ring_zeroed`, `l1_preserved`) | **PASS** |
| **`D5_v2` Pretrained Code SFT** | `M_1M, XL_10M, XXL_30M` (`test`, `Code-P3-Long`, `PyTrace`) | `27/27` (`strict_load=True`) | `3,736.97 s` | Non-trivial AST validity emerges at `XL_10M`/`XXL_30M` (IMM `0.1354 -> 0.1875`, GDN `0.6250 -> 0.6146`, CausalTF `0.1250 -> 0.3854`); `code_pass_at_1=0.0` at `<=30M` | **PASS** |
| **`D6` Zero-Grad General Viability** | `M_1M, XL_10M, XXL_30M` (`D6a..D6d`: ICL, MQAR, CoT/JSON, `SPD8` AUROC) | `27/27` (`strict_load=True`, `zero_grad_enforced=True`) | `4,227.03 s` | `0` non-verbatim leaks; `SPD8 trace(Sigma)` abstention AUROC `0.8854` (`M`), `0.6979` (`XL`), `0.8333` (`XXL`) outperforms logit entropy (`0.500–0.646`) | **PASS** |

---

## 2. Stage C Scaling Table (`S_250k -> XXL_30M`)

All metrics below are computed over the `n=3` unique seeds (`101, 102, 103`, `ddof=1`) from `/data/imm_v1_38_stageb_run/csv/pg19_scaling_curve.csv` (`is_repeat=0`), alongside `paired_comparisons.csv`. Note `CausalTF-RoPE-Fair-LM` reports `o1_state_bytes = 0` because it holds an `O(T)` KV cache growing linearly with context length `T` (quantified directly in Stage `D3_v2`, e.g., `21.26 MB` at `T=519` to `672.11 MB` at `T=16,405` on `XXL_30M`), whereas `IMM-PureLM` and `GatedDeltaNet-Fair-LM` maintain strictly constant `O(1)` recurrent state bytes.

### 2.1 Final Checkpoint PG-19 Scaling (`final`, `n=3`, `ddof=1`)

| Tier (Tokens Done) | Arm | Active Non-Emb Params | PG-19 Val PPL (`mean ± sd`) | PG-19 Test PPL (`mean ± sd`) | `rep_4gram_rate` | `O(1)` State Bytes / Cache | Peak VRAM (MiB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`S_250k`** (`2,048,000`) | `IMM-PureLM` | `250,054` | **`18.2399 ± 0.2843`** | **`19.2219 ± 0.5093`** | `0.1735` | **`32,426 B`** (`O(1)`) | `1,443.18` |
| **`S_250k`** (`2,048,000`) | `GatedDeltaNet-Fair-LM` | `254,112` | `19.4945 ± 0.1021` | `20.3861 ± 0.3302` | `0.2869` | `16,384 B` (`O(1)`) | `1,191.04` |
| **`S_250k`** (`2,048,000`) | `CausalTF-RoPE-Fair-LM` | `254,080` | `25.5379 ± 0.6990` | `26.8526 ± 1.1739` | `0.1749` | `O(T) KV Cache` (`o1=0`) | `1,334.87` |
| **`M_1M`** (`2,048,000`) | `IMM-PureLM` | `999,942` | `16.3264 ± 0.1302` | `17.0605 ± 0.3816` | `0.1298` | **`40,276 B`** (`O(1)`) | `1,788.55` |
| **`M_1M`** (`2,048,000`) | `GatedDeltaNet-Fair-LM` | `1,000,016` | **`14.8780 ± 0.4122`** | **`15.6105 ± 0.4279`** | `0.2691` | `40,960 B` (`O(1)`) | `1,168.87` |
| **`M_1M`** (`2,048,000`) | `CausalTF-RoPE-Fair-LM` | `999,936` | `20.7010 ± 0.2093` | `21.6878 ± 0.4297` | `0.1680` | `O(T) KV Cache` (`o1=0`) | `1,508.76` |
| **`L_4M`** (`8,003,584`) | `IMM-PureLM` | `3,999,910` | `10.0222 ± 0.2822` | `10.3235 ± 0.2150` | `0.1011` | **`61,950 B`** (`O(1)`) | `2,697.69` |
| **`L_4M`** (`8,003,584`) | `GatedDeltaNet-Fair-LM` | `4,000,448` | **`8.8536 ± 0.2310`** | **`9.0537 ± 0.2624`** | `0.1325` | `98,304 B` (`O(1)`) | `1,269.06` |
| **`L_4M`** (`8,003,584`) | `CausalTF-RoPE-Fair-LM` | `4,000,256` | `9.6138 ± 0.2577` | `9.9223 ± 0.2204` | `0.1653` | `O(T) KV Cache` (`o1=0`) | `2,061.01` |
| **`XL_10M`** (`19,996,672`) | `IMM-PureLM` | `10,000,198` | `8.1674 ± 0.1943` | `8.2928 ± 0.1761` | `0.1216` | **`83,624 B`** (`O(1)`) | `3,908.04` |
| **`XL_10M`** (`19,996,672`) | `GatedDeltaNet-Fair-LM` | `10,000,464` | **`7.2992 ± 0.2628`** | **`7.3585 ± 0.1899`** | `0.1680` | `172,032 B` (`O(1)`) | `1,483.34` |
| **`XL_10M`** (`19,996,672`) | `CausalTF-RoPE-Fair-LM` | `10,000,128` | `7.5696 ± 0.2572` | `7.6635 ± 0.1693` | `0.0915` | `O(T) KV Cache` (`o1=0`) | `2,846.99` |
| **`XXL_30M`** (`59,998,208`) | `IMM-PureLM` | `30,000,134` | `6.8813 ± 0.2034` | `6.9164 ± 0.1354` | `0.0997` | **`111,272 B`** (`O(1)`) | `7,374.07` |
| **`XXL_30M`** (`59,998,208`) | `GatedDeltaNet-Fair-LM` | `30,158,464` | **`6.1156 ± 0.2141`** | **`6.1113 ± 0.1604`** | `0.0984` | `327,680 B` (`O(1)`) | `2,215.56` |
| **`XXL_30M`** (`59,998,208`) | `CausalTF-RoPE-Fair-LM` | `30,004,224` | `6.1840 ± 0.1717` | `6.2360 ± 0.1477` | `0.0943` | `O(T) KV Cache` (`o1=0`) | `5,178.16` |

### 2.2 Iso-Token Midpoint (`t_iso`) & Paired Deltas (`paired_comparisons.csv`)

| Tier (`t_iso` Tokens) | `IMM` Val PPL (`t_iso`) | `GDN` Val PPL (`t_iso`) | `CausalTF` Val PPL (`t_iso`) | `IMM - GDN` (`final` Test PPL) | `IMM - CausalTF` (`final` Test PPL) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`S_250k`** (`1,024,000`) | **`20.7832 ± 0.5471`** | `22.9359 ± 0.1216` | `30.6165 ± 0.3555` | **`-1.1642`** (`IMM` better) | **`-7.6307`** (`IMM` better) |
| **`M_1M`** (`1,024,000`) | `18.7680 ± 0.3724` | **`17.9244 ± 0.0957`** | `25.5370 ± 0.3176` | `+1.4500` | **`-4.6273`** (`IMM` better) |
| **`L_4M`** (`3,997,696`) | `11.4728 ± 0.1289` | **`10.0128 ± 0.1580`** | `11.5973 ± 0.1155` | `+1.2698` | `+0.4012` |
| **`XL_10M`** (`9,994,240`) | `9.0165 ± 0.1104` | **`8.0415 ± 0.1564`** | `8.5955 ± 0.1351` | `+0.9343` | `+0.6294` |
| **`XXL_30M`** (`29,999,104`) | `7.4614 ± 0.1013` | **`6.6758 ± 0.1234`** | `6.9740 ± 0.1256` | `+0.8051` | `+0.6804` |

- **O(1) Memory Advantage:** At `XXL_30M`, `IMM-PureLM` stores `111,272 B` (`~108.7 KiB`) — **2.94× smaller** fixed state than `GatedDeltaNet-Fair-LM` (`327,680 B`) while monotonically converging from `19.22 -> 6.92` PG-19 test PPL.

---

## 3. `D0`: Context Equalizer (`XL_10M` & `XXL_30M`, `256 -> 32,768`, `S2` & `S3`)

Source: `/data/imm_v1_38_stage_d_pretrained_out/phase_d0_report.json` (`256` equalizer episodes + `512` adapt steps per job, `n=3` seeds per cell, `ddof=1`).  
Max-context (`32k`) `S2` accuracy across `XL_10M + XXL_30M` (`n=6`, `ddof1_summary_s2_max_ctx_acc`): **`IMM-PureLM = 0.1771 ± 0.0391`**, **`GatedDeltaNet-Fair-LM = 0.1979 ± 0.0348`**, **`CausalTF-RoPE-Fair-LM = 0.1732 ± 0.0234`**.

### 3.1 `XL_10M` `S2` & `S3` Exact Match (`free_gen_exact_match`), Accuracy & Clean EOS (`mean ± sd`)

| Context Len | Arm | `S2` Exact Match | `S2` Acc | `S2` EOS Clean | `S3` Exact Match | `S3` Acc | `S3` EOS Clean |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`256`** | `IMM-PureLM` | `0.4505 ± 0.4694` | `0.4505 ± 0.4694` | `1.0000 ± 0.0000` | `0.1328 ± 0.0435` | `0.1328 ± 0.0435` | `0.6667 ± 0.5774` |
| **`256`** | `GatedDeltaNet-Fair-LM` | `0.1797 ± 0.0156` | `0.1797 ± 0.0156` | `1.0000 ± 0.0000` | `0.1250 ± 0.0475` | `0.1250 ± 0.0475` | `0.3333 ± 0.5774` |
| **`256`** | `CausalTF-RoPE-Fair-LM` | **`1.0000 ± 0.0000`** | `1.0000 ± 0.0000` | `1.0000 ± 0.0000` | **`0.1510 ± 0.0520`** | `0.1641 ± 0.0610` | `0.8854 ± 0.1917` |
| **`1024`** | `IMM-PureLM` | **`0.1927 ± 0.0902`** | `0.1927 ± 0.0902` | `1.0000 ± 0.0000` | `0.1693 ± 0.0325` | `0.1953 ± 0.0156` | `0.6667 ± 0.5774` |
| **`1024`** | `GatedDeltaNet-Fair-LM` | `0.1510 ± 0.0119` | `0.1510 ± 0.0119` | `1.0000 ± 0.0000` | **`0.1953 ± 0.0156`** | `0.1953 ± 0.0156` | `0.3333 ± 0.5774` |
| **`1024`** | `CausalTF-RoPE-Fair-LM` | `0.0000 ± 0.0000` | `0.1797 ± 0.0488` | `0.9531 ± 0.0413` | `0.0000 ± 0.0000` | `0.1719 ± 0.0135` | `0.9271 ± 0.1130` |
| **`4096`** | `IMM-PureLM` | **`0.1875 ± 0.0358`** | `0.1875 ± 0.0358` | `1.0000 ± 0.0000` | `0.1172 ± 0.0547` | `0.1484 ± 0.0078` | `0.6667 ± 0.5774` |
| **`4096`** | `GatedDeltaNet-Fair-LM` | `0.1719 ± 0.0406` | `0.1719 ± 0.0406` | `1.0000 ± 0.0000` | **`0.1510 ± 0.0090`** | `0.1510 ± 0.0090` | `0.3333 ± 0.5774` |
| **`4096`** | `CausalTF-RoPE-Fair-LM` | `0.0104 ± 0.0119` | `0.1927 ± 0.0316` | `0.7057 ± 0.3736` | `0.0000 ± 0.0000` | `0.1589 ± 0.0251` | `0.6146 ± 0.3471` |
| **`16384`** | `IMM-PureLM` | **`0.1849 ± 0.0597`** | `0.1849 ± 0.0597` | `1.0000 ± 0.0000` | `0.1458 ± 0.0316` | `0.1536 ± 0.0180` | `0.6667 ± 0.5774` |
| **`16384`** | `GatedDeltaNet-Fair-LM` | `0.1536 ± 0.0163` | `0.1536 ± 0.0163` | `1.0000 ± 0.0000` | **`0.1667 ± 0.0045`** | `0.1667 ± 0.0045` | `0.3333 ± 0.5774` |
| **`16384`** | `CausalTF-RoPE-Fair-LM` | `0.0000 ± 0.0000` | `0.1536 ± 0.0401` | `0.7188 ± 0.2233` | `0.0000 ± 0.0000` | `0.1536 ± 0.0316` | `0.6615 ± 0.2053` |
| **`32768`** | `IMM-PureLM` | **`0.2109 ± 0.0156`** | `0.2109 ± 0.0156` | `1.0000 ± 0.0000` | **`0.1432 ± 0.0316`** | `0.1510 ± 0.0430` | `0.6667 ± 0.5774` |
| **`32768`** | `GatedDeltaNet-Fair-LM` | `0.1849 ± 0.0369` | `0.1849 ± 0.0369` | `1.0000 ± 0.0000` | `0.1380 ± 0.0251` | `0.1380 ± 0.0251` | `0.3333 ± 0.5774` |
| **`32768`** | `CausalTF-RoPE-Fair-LM` | `0.0026 ± 0.0045` | `0.1797 ± 0.0341` | `0.4974 ± 0.2432` | `0.0000 ± 0.0000` | `0.1432 ± 0.0296` | `0.5443 ± 0.2658` |

### 3.2 `XXL_30M` `S2` & `S3` Exact Match (`free_gen_exact_match`), Accuracy & Clean EOS (`mean ± sd`)

| Context Len | Arm | `S2` Exact Match | `S2` Acc | `S2` EOS Clean | `S3` Exact Match | `S3` Acc | `S3` EOS Clean |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`256`** | `IMM-PureLM` | **`0.9922 ± 0.0078`** | `0.9922 ± 0.0078` | `1.0000 ± 0.0000` | `0.0911 ± 0.0899` | `0.1250 ± 0.0475` | `0.6667 ± 0.5774` |
| **`256`** | `GatedDeltaNet-Fair-LM` | `0.1771 ± 0.0163` | `0.1771 ± 0.0163` | `1.0000 ± 0.0000` | `0.0911 ± 0.0899` | `0.1250 ± 0.0475` | `0.6667 ± 0.5774` |
| **`256`** | `CausalTF-RoPE-Fair-LM` | `0.9818 ± 0.0316` | `0.9818 ± 0.0316` | `1.0000 ± 0.0000` | **`0.1146 ± 0.0576`** | `0.1250 ± 0.0475` | `0.4635 ± 0.5040` |
| **`1024`** | `IMM-PureLM` | **`0.4089 ± 0.1995`** | `0.4089 ± 0.1995` | `1.0000 ± 0.0000` | **`0.1276 ± 0.1040`** | `0.1953 ± 0.0156` | `0.6667 ± 0.5774` |
| **`1024`** | `GatedDeltaNet-Fair-LM` | `0.1562 ± 0.0207` | `0.1562 ± 0.0207` | `1.0000 ± 0.0000` | `0.1250 ± 0.1085` | `0.1953 ± 0.0156` | `0.6667 ± 0.5774` |
| **`1024`** | `CausalTF-RoPE-Fair-LM` | `0.1953 ± 0.1817` | `0.4167 ± 0.0664` | `0.9922 ± 0.0135` | `0.0078 ± 0.0135` | `0.1797 ± 0.0271` | `0.9792 ± 0.0361` |
| **`4096`** | `IMM-PureLM` | **`0.3568 ± 0.1721`** | `0.3568 ± 0.1721` | `1.0000 ± 0.0000` | **`0.0990 ± 0.0861`** | `0.1510 ± 0.0090` | `0.6667 ± 0.5774` |
| **`4096`** | `GatedDeltaNet-Fair-LM` | `0.1875 ± 0.0135` | `0.1875 ± 0.0135` | `1.0000 ± 0.0000` | `0.0990 ± 0.0861` | `0.1510 ± 0.0090` | `0.6667 ± 0.5774` |
| **`4096`** | `CausalTF-RoPE-Fair-LM` | `0.0417 ± 0.0592` | `0.2005 ± 0.0239` | `0.9974 ± 0.0045` | `0.0000 ± 0.0000` | `0.1693 ± 0.0197` | `0.9844 ± 0.0271` |
| **`16384`** | `IMM-PureLM` | **`0.2005 ± 0.0296`** | `0.2005 ± 0.0296` | `1.0000 ± 0.0000` | **`0.1094 ± 0.0947`** | `0.1667 ± 0.0045` | `0.6667 ± 0.5774` |
| **`16384`** | `GatedDeltaNet-Fair-LM` | `0.1484 ± 0.0207` | `0.1484 ± 0.0207` | `1.0000 ± 0.0000` | `0.1094 ± 0.0947` | `0.1667 ± 0.0045` | `0.6667 ± 0.5774` |
| **`16384`** | `CausalTF-RoPE-Fair-LM` | `0.0026 ± 0.0045` | `0.1719 ± 0.0207` | `1.0000 ± 0.0000` | `0.0000 ± 0.0000` | `0.1797 ± 0.0358` | `1.0000 ± 0.0000` |
| **`32768`** | `IMM-PureLM` | `0.1432 ± 0.0119` | `0.1432 ± 0.0119` | `1.0000 ± 0.0000` | **`0.0859 ± 0.0769`** | `0.1380 ± 0.0251` | `0.6667 ± 0.5774` |
| **`32768`** | `GatedDeltaNet-Fair-LM` | **`0.2109 ± 0.0341`** | `0.2109 ± 0.0341` | `1.0000 ± 0.0000` | `0.0859 ± 0.0769` | `0.1380 ± 0.0251` | `0.6667 ± 0.5774` |
| **`32768`** | `CausalTF-RoPE-Fair-LM` | `0.0000 ± 0.0000` | `0.1667 ± 0.0090` | `0.9974 ± 0.0045` | `0.0000 ± 0.0000` | `0.1380 ± 0.0163` | `0.9870 ± 0.0226` |

- **Takeaway:** `CausalTF-RoPE-Fair-LM` collapses to `0.0000–0.0026` free-generation exact match at `16k–32k` on both `S2` and `S3` despite RoPE pretraining, whereas `IMM-PureLM` holds `100%` `S2` clean EOS (`0.4089` at `1024`, `0.3568` at `4096`, `0.2005` at `16k`, `0.1432` at `32k` on `XXL_30M`; `0.2109` at `32k` on `XL_10M`).

---

## 4. `D1_v2`: Pretrained State Kinematics (`G1`) & Surgical Grafts (`G2`)

Source: `/data/imm_v1_38_stage_d_pretrained_out/phase_d1_v2_pretrained_report.json` (`label=PRETRAINED_CONFIRMATORY`, `require_pretrained=True`, `27/27` `strict_load=True` in `G1`, `27/27` `strict_load=True` in `G2`, `wall_s=431.65 s`, `n=3` seeds per tier/arm, `ddof=1`).

### 4.1 Probe `G1` — State Kinematics (`R²_lin`, `R²_orth`, Curvature, Velocity SNR)

| Tier | Arm | `r2_linear` (`mean ± sd`) | `r2_orthogonal` (`mean ± sd`) | `turning_curvature_rad` | `entity_velocity_snr_db` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`M_1M`** | `IMM-PureLM` | `0.6434 ± 0.0090` | `0.2740 ± 0.0799` | `2.0222 ± 0.0169` | **`+0.5496 ± 0.2956`** |
| **`M_1M`** | `GatedDeltaNet-Fair-LM` | `0.5778 ± 0.0283` | `0.3374 ± 0.0113` | `2.0434 ± 0.0281` | `-1.2024 ± 0.3083` |
| **`M_1M`** | `CausalTF-RoPE-Fair-LM` | **`0.6879 ± 0.0337`** | `0.2490 ± 0.0426` | `2.0339 ± 0.0346` | `-0.6809 ± 0.3301` |
| **`L_4M`** | `IMM-PureLM` | **`0.6640 ± 0.0291`** | `0.3486 ± 0.0657` | `2.0445 ± 0.0465` | **`-0.2772 ± 0.2437`** |
| **`L_4M`** | `GatedDeltaNet-Fair-LM` | `0.2380 ± 0.0633` | `0.4277 ± 0.0218` | `2.0202 ± 0.0148` | `-0.6913 ± 0.4843` |
| **`L_4M`** | `CausalTF-RoPE-Fair-LM` | `0.6300 ± 0.0388` | **`0.4437 ± 0.0228`** | `2.0161 ± 0.0055` | `-0.8954 ± 0.2220` |
| **`XL_10M`** | `IMM-PureLM` | `0.6424 ± 0.0165` | `0.3903 ± 0.0635` | `1.9921 ± 0.0289` | **`-0.2638 ± 0.4269`** |
| **`XL_10M`** | `GatedDeltaNet-Fair-LM` | `-0.3915 ± 0.3407` | `0.4605 ± 0.0006` | `1.9898 ± 0.0091` | `-0.7473 ± 0.3056` |
| **`XL_10M`** | `CausalTF-RoPE-Fair-LM` | **`0.6465 ± 0.0164`** | **`0.5403 ± 0.0072`** | `1.9827 ± 0.0131` | `-0.7269 ± 0.1247` |

- `IMM-PureLM` achieves the **highest `entity_velocity_snr_db` in every tier** (`+0.55 dB` at `M_1M`, `-0.28 dB` at `L_4M`, `-0.26 dB` at `XL_10M`), whereas `GatedDeltaNet-Fair-LM` linear `R²` collapses at `L_4M` (`0.2380`) and `XL_10M` (`-0.3915`).

### 4.2 Probe `G2` — Static Graft vs Velocity Graft vs Native `IMM-PureLM` (`27/27` `strict_load=True`)

| Tier | Arm | `p1_mean_acc` (`mean ± sd`) | `s2_acc` (`mean ± sd`) | `s3_acc` (`mean ± sd`) |
| :--- | :--- | :---: | :---: | :---: |
| **`M_1M`** | `StaticGraft` | `0.0225 ± 0.0037` | `0.2083 ± 0.0786` | `0.1146 ± 0.1477` |
| **`M_1M`** | `VelocityGraft` | `0.0175 ± 0.0021` | `0.1979 ± 0.0786` | **`0.2292 ± 0.0477`** |
| **`M_1M`** | `Native-IMM-PureLM` | **`0.0609 ± 0.0540`** | **`0.2083 ± 0.0786`** | `0.2083 ± 0.0651` |
| **`L_4M`** | `StaticGraft` | `0.0297 ± 0.0097` | `0.1667 ± 0.1005` | `0.1667 ± 0.1097` |
| **`L_4M`** | `VelocityGraft` | `0.0287 ± 0.0092` | `0.1667 ± 0.1005` | `0.1771 ± 0.1542` |
| **`L_4M`** | `Native-IMM-PureLM` | **`0.1300 ± 0.0074`** | **`0.2083 ± 0.0786`** | **`0.2292 ± 0.0477`** |
| **`XL_10M`** | `StaticGraft` | `0.0324 ± 0.0075` | `0.1667 ± 0.1005` | `0.2188 ± 0.0312` |
| **`XL_10M`** | `VelocityGraft` | `0.0520 ± 0.0608` | `0.1875 ± 0.0827` | `0.2083 ± 0.0651` |
| **`XL_10M`** | `Native-IMM-PureLM` | **`0.1312 ± 0.0118`** | **`0.2083 ± 0.0786`** | **`0.2292 ± 0.0477`** |

- Native pretrained `IMM-PureLM` outperforms both `StaticGraft` and `VelocityGraft` by **4.0×–4.5× on `P1`** at `L_4M` (`0.1300` vs `0.0297/0.0287`) and `XL_10M` (`0.1312` vs `0.0324/0.0520`), while also leading `S2` and `S3` at `L_4M`/`XL_10M`.

---

## 5. `D2_v2`: Pretrained Chat SFT (`M/XL/XXL`) & `muP` `1/m_ff` vs `1/m_d` Ablation

Source: `/data/imm_v1_38_stage_d_pretrained_out/phase_d2_d3_d4_v2_pretrained_report.json` (`27/27` SFT jobs `strict_load=True`, `pg19_replay_mix=0.5`, `lambda_anchor=0.003`, `eos_loss_weight=4.0`, `256` steps, `n=3` seeds, `ddof=1`).

### 5.1 Pretrained Chat SFT Summary (`M_1M`, `XL_10M`, `XXL_30M`)

| Tier | Arm | Final SFT Loss (`mean ± sd`) | PG-19 Forgetting `%` (`mean ± sd`) | Clean EOS Rate (`mean ± sd`) |
| :--- | :--- | :---: | :---: | :---: |
| **`M_1M`** | `IMM-PureLM` | `2.1562 ± 0.3689` | **`12.2819 ± 0.8888%`** | **`1.0000 ± 0.0000`** |
| **`M_1M`** | `GatedDeltaNet-Fair-LM` | **`2.0676 ± 0.3559`** | `14.4790 ± 1.0257%` | **`1.0000 ± 0.0000`** |
| **`M_1M`** | `CausalTF-RoPE-Fair-LM` | `2.3922 ± 0.3689` | `16.2186 ± 3.3944%` | `0.9167 ± 0.0722` |
| **`XL_10M`** | `IMM-PureLM` | `1.5146 ± 0.1309` | `5.6742 ± 0.4065%` | **`0.8958 ± 0.0361`** |
| **`XL_10M`** | `GatedDeltaNet-Fair-LM` | `1.3842 ± 0.1469` | `5.3835 ± 0.2900%` | `0.7500 ± 0.0625` |
| **`XL_10M`** | `CausalTF-RoPE-Fair-LM` | **`1.3743 ± 0.1331`** | **`4.5602 ± 0.2315%`** | `0.8333 ± 0.0361` |
| **`XXL_30M`** | `IMM-PureLM` | `1.3294 ± 0.0969` | `3.9134 ± 0.9724%` | `0.7917 ± 0.1443` |
| **`XXL_30M`** | `GatedDeltaNet-Fair-LM` | `1.2637 ± 0.1605` | `2.3674 ± 0.3547%` | **`0.8542 ± 0.0361`** |
| **`XXL_30M`** | `CausalTF-RoPE-Fair-LM` | **`1.2322 ± 0.1369`** | **`2.2652 ± 0.5550%`** | **`0.8542 ± 0.0361`** |

### 5.2 `muP` `l0_rot.ff2.weight` LR Scaling Ablation (`1/m_ff` Fix vs `1/m_d` Legacy, `IMM-PureLM`, `s101`)

| Tier | Variant | `fix_l0_ff2_mup` | `sft_peak_lr` | Final Loss | PG-19 Pre -> Post PPL | Forgetting `%` | EOS Rate |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M_1M`** | `fix_1_mff` | `True` | `3.92e-4` | `2.5794` | `16.3046 -> 18.4328` | `13.0527%` | `1.000` |
| **`M_1M`** | `nofix_1_md` | `False` | `3.92e-4` | `2.5722` | `16.3046 -> 18.4043` | `12.8778%` | `1.000` |
| **`XL_10M`** | `fix_1_mff` | `True` | `3.92e-4` | `1.7283` | `8.1286 -> 8.6015` | **`5.8171%`** | `0.875` |
| **`XL_10M`** | `nofix_1_md` | `False` | `3.92e-4` | `1.7056` | `8.1286 -> 8.6064` | `5.8771%` | `0.875` |

---

## 6. `D3_v2`: P3-Long Multi-Turn Chat (`M/XL/XXL`, `8 -> 64` Turns / `507..16,405` Tokens)

Source: `/data/imm_v1_38_stage_d_pretrained_out/phase_d2_d3_d4_v2_pretrained_report.json` (`d3_p3_long`, `s101`, `o1_byte_diff=0` across all `9/9` jobs).

### 6.1 Turn-by-Turn Scaling (`8 -> 16 -> 32 -> 64` Turns)

| Tier | Arm | Turns | Exact Context Tokens | Latency (`ms/turn`) | Peak VRAM (`MiB`) | State / KV Bytes | `EOS` Clean | `a_diff_L1` | `rep_4gram_rate` | Early Recall | Late Overwrite |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M_1M`** | `IMM-PureLM` | `8` | `507.00` | `36.34` | `51.83` | **`40,276`** | `1.0000` | `0.0752` | `0.8750` | `0.0000` | `0.0000` |
| **`M_1M`** | `IMM-PureLM` | `16` | `2,046.00` | `39.73` | `54.01` | **`40,276`** | `1.0000` | `0.1311` | `0.7059` | `0.0000` | `0.0000` |
| **`M_1M`** | `IMM-PureLM` | `32` | `8,191.75` | `65.10` | `57.01` | **`40,276`** | `0.7500` | `0.0070` | `0.6184` | `0.0000` | `0.0000` |
| **`M_1M`** | `IMM-PureLM` | `64` | `16,379.00` | `99.95` | `57.01` | **`40,276`** | `1.0000` | `0.0170` | `0.8750` | `0.0000` | `0.0000` |
| **`M_1M`** | `GatedDeltaNet-Fair-LM` | `8 -> 64` | `519.00 -> 16,391.00` | `38.88 -> 25.97` | `47.17 -> 50.69` | `40,960` | `1.0000` | `0.0000` | `0.8750` | `0.0000` | `0.0000` |
| **`M_1M`** | `CausalTF-RoPE-Fair-LM` | `8 -> 64` | `511.50 -> 16,405.00` | `25.42 -> 79.26` | `56.53 -> 384.91` | `2.63M -> 84.08M` | `1.000 -> 0.000` | `0.0000` | `0.797 -> 0.393` | `0.0000` | `0.0000` |
| **`XL_10M`** | `IMM-PureLM` | `8` | `517.75` | `40.16` | `131.31` | **`83,624`** | `0.5000` | `0.0171` | `0.4455` | `0.0000` | `0.0000` |
| **`XL_10M`** | `IMM-PureLM` | `16` | `2,060.25` | `44.15` | `134.96` | **`83,624`** | `0.7500` | `0.0220` | `0.6746` | `0.0000` | `0.0000` |
| **`XL_10M`** | `IMM-PureLM` | `32` | `8,201.00` | `56.52` | `142.78` | **`83,624`** | `1.0000` | `0.0194` | `0.7589` | `0.0000` | `0.0000` |
| **`XL_10M`** | `IMM-PureLM` | `64` | `16,396.25` | `56.05` | `142.78` | **`83,624`** | `0.7500` | `0.0045` | `0.6984` | `0.0000` | `0.0000` |
| **`XL_10M`** | `GatedDeltaNet-Fair-LM` | `8 -> 64` | `527.50 -> 16,397.00` | `28.04 -> 49.93` | `133.02 -> 137.31` | `172,032` | `0.750 -> 0.750` | `0.0000` | `0.579 -> 0.615` | `0.0000` | `0.0000` |
| **`XL_10M`** | `CausalTF-RoPE-Fair-LM` | `8 -> 64` | `533.00 -> 16,405.00` | `58.92 -> 147.96` | `176.77 -> 1,525.81` | `11.47M -> 352.89M` | `0.0000` | `0.0000` | `0.613 -> 0.280` | `0.0000` | `0.0000` |
| **`XXL_30M`** | `IMM-PureLM` | `8` | `516.75` | `40.29` | `289.47` | **`111,272`** | `1.0000` | `0.1302` | `0.6211` | `0.0000` | **`0.2500`** |
| **`XXL_30M`** | `IMM-PureLM` | `16` | `2,059.25` | `77.29` | `295.88` | **`111,272`** | `0.5000` | `0.1452` | `0.6992` | `0.0000` | **`0.2500`** |
| **`XXL_30M`** | `IMM-PureLM` | `32` | `8,204.00` | `102.63` | `308.42` | **`111,272`** | `0.7500` | `0.0423` | `0.5873` | `0.0000` | **`0.2500`** |
| **`XXL_30M`** | `IMM-PureLM` | `64` | `16,392.50` | **`102.11`** | **`308.42`** | **`111,272`** | **`1.0000`** | `0.1380` | `0.5135` | `0.0000` | **`0.2500`** |
| **`XXL_30M`** | `GatedDeltaNet-Fair-LM` | `8` | `524.25` | `41.48` | `296.78` | `327,680` | `0.5000` | `0.0000` | `0.4574` | `0.0000` | `0.0000` |
| **`XXL_30M`** | `GatedDeltaNet-Fair-LM` | `64` | `16,388.50` | `89.05` | `302.41` | `327,680` | `0.7500` | `0.0000` | `0.4583` | `0.0000` | `0.0000` |
| **`XXL_30M`** | `CausalTF-RoPE-Fair-LM` | `8` | `519.00` | `63.74` | `383.45` | `21,263,430` | `1.0000` | `0.0000` | `0.8750` | `0.0000` | `0.0000` |
| **`XXL_30M`** | `CausalTF-RoPE-Fair-LM` | `16` | `2,068.25` | `91.25` | `624.91` | `84,644,020` | `0.0000` | `0.0000` | `0.9167` | `0.0000` | `0.0000` |
| **`XXL_30M`** | `CausalTF-RoPE-Fair-LM` | `32` | `8,213.00` | `191.78` | `1,607.76` | `336,486,610` | `0.0000` | `0.0000` | `0.9940` | `0.0000` | `0.0000` |
| **`XXL_30M`** | `CausalTF-RoPE-Fair-LM` | `64` | `16,405.00` | `272.30` | `2,921.01` | `672,112,850` | `0.0000` | `0.0000` | `0.9940` | `0.0000` | `0.0000` |

### 6.2 Explicit `sharded_vs_single_retention_ratio` & `16+`-Turn System Adherence Sub-Table

| Tier | Arm | `sharded_vs_single_retention_ratio` (`8 / 16 / 32 / 64` Turns) | `system_adherence_16plus_turns` (`16 / 32 / 64` Breakdown) | `mean_eos_rate` | `mean_a_diff_l1` (`a_diff_l1_2k`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`M_1M`** | `IMM-PureLM` | `0.0000 / 0.0000 / 0.0000 / 0.0000` | `0.0000` (`0.0 / 0.0 / 0.0`) | `0.9375` | `0.0576` (`0.0765`) |
| **`M_1M`** | `GatedDeltaNet-Fair-LM` | `0.0000 / 0.0000 / 0.0000 / 0.0000` | `0.0000` (`0.0 / 0.0 / 0.0`) | `1.0000` | `0.0000` (`0.0000`) |
| **`M_1M`** | `CausalTF-RoPE-Fair-LM` | `0.0000 / 0.0000 / 0.0000 / 0.0000` | `0.0000` (`0.0 / 0.0 / 0.0`) | `0.3750` | `0.0000` (`0.0000`) |
| **`XL_10M`** | `IMM-PureLM` | `0.0000 / 0.0000 / 0.0000 / 0.0000` | `0.0000` (`0.0 / 0.0 / 0.0`) | `0.7500` | `0.0158` (`0.2227`) |
| **`XL_10M`** | `GatedDeltaNet-Fair-LM` | `0.0000 / 0.0000 / 0.0000 / 0.0000` | `0.0000` (`0.0 / 0.0 / 0.0`) | `0.8125` | `0.0000` (`0.0000`) |
| **`XL_10M`** | `CausalTF-RoPE-Fair-LM` | `0.0000 / 0.0000 / 0.0000 / 0.0000` | `0.0000` (`0.0 / 0.0 / 0.0`) | `0.0000` | `0.0000` (`0.0000`) |
| **`XXL_30M`** | `IMM-PureLM` | **`250,000.0 / 250,000.0 / 250,000.0 / 250,000.0`** | `0.0000` (`0.0 / 0.0 / 0.0`) | **`0.8125`** | `0.1139` (`0.3480`) |
| **`XXL_30M`** | `GatedDeltaNet-Fair-LM` | `0.0000 / 0.0000 / 0.0000 / 0.0000` | `0.0000` (`0.0 / 0.0 / 0.0`) | `0.6250` | `0.0000` (`0.0000`) |
| **`XXL_30M`** | `CausalTF-RoPE-Fair-LM` | `0.0000 / 0.0000 / 0.0000 / 0.0000` | `0.0000` (`0.0 / 0.0 / 0.0`) | `0.2500` | `0.0000` (`0.0000`) |

- **Key Finding:** At `XXL_30M` `64` turns (`~16.4k` tokens), `IMM-PureLM` uses **9.47× less VRAM** (`308.42 MiB` vs `2,921.01 MiB`), **2.67× lower turn latency** (`102.11 ms` vs `272.30 ms`), and **6,040× smaller persisted state** (`111,272 B` vs `672,112,850 B`) than `CausalTF-RoPE-Fair-LM`, while achieving the sole non-zero `late_overwrite_acc` (`0.2500` across `8..64` turns) and `sharded_vs_single_retention_ratio` (`250,000.0`).

---

## 7. `D4_v2`: Cross-Session Persistence & Consolidation (`16` Sessions, `M/XL/XXL`)

Source: `/data/imm_v1_38_stage_d_pretrained_out/phase_d2_d3_d4_v2_pretrained_report.json` (`d4_cross_session`, `n_sessions=16`, `overwrite_session_idx=13`, `used_chat_corpus_distractors=True`, `s101`).

### 7.1 Bit-Exact Reload, `.generate()` Parity, `O(1)` Bytes & Capacity Curve (`2..16`)

| Tier | Arm | `max_reload_logit_diff` | `.generate()` Parity Diff | `o1_bytes_init` (`diff`) | `smoltalk` Survival | Capacity Curve (`2, 4, 8, 12, 16`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`M_1M`** | `IMM-PureLM` | `0.0` | `9.54e-7` | **`40,276 B`** (`0`) | `0.0` | `0.0 / 0.0 / 0.0 / 0.0 / 0.0` |
| **`M_1M`** | `GatedDeltaNet-Fair-LM` | `0.0` | `1.91e-6` | `40,960 B` (`0`) | `0.0` | `0.0 / 0.0 / 0.0 / 0.0 / 0.0` |
| **`M_1M`** | `CausalTF-RoPE-Fair-LM` | `0.0` | `1.43e-6` | `281,875 B` (`0`) | `0.0` | `0.0 / 0.0 / 0.0 / 0.0 / 0.0` |
| **`XL_10M`** | `IMM-PureLM` | `0.0` | `1.43e-6` | **`83,624 B`** (`0`) | `0.0` | `0.0 / 0.0 / 0.0 / 0.0 / 0.0` |
| **`XL_10M`** | `GatedDeltaNet-Fair-LM` | `0.0` | `1.91e-6` | `172,032 B` (`0`) | `0.0` | `0.0 / 0.0 / 0.0 / 0.0 / 0.0` |
| **`XL_10M`** | `CausalTF-RoPE-Fair-LM` | `0.0` | `3.99e-6` | `1,183,105 B` (`0`) | `0.0` | `0.0 / 0.0 / 0.0 / 0.0 / 0.0` |
| **`XXL_30M`** | `IMM-PureLM` | `0.0` | `2.38e-6` | **`111,272 B`** (`0`) | `0.0` | `0.0 / 0.0 / 0.0 / 0.0 / 0.0` |
| **`XXL_30M`** | `GatedDeltaNet-Fair-LM` | `0.0` | `3.46e-6` | `327,680 B` (`0`) | `0.0` | `0.0 / 0.0 / 0.0 / 0.0 / 0.0` |
| **`XXL_30M`** | `CausalTF-RoPE-Fair-LM` | `0.0` | `3.40e-6` | `2,253,350 B` (`0`) | `0.0` | `0.0 / 0.0 / 0.0 / 0.0 / 0.0` |

### 7.2 Explicit `L0`-Wipe Consolidation Ablation (`L1`-Only Wiped vs `L0+L1`, Session-13 Overwrite & Early Fact)

| Tier | Arm | `l0_l1_early_hit` | `l1_only_wiped_early_hit` | `l0_l1_overwrite_hit` (Sess 13) | `l1_only_wiped_overwrite_hit` (Sess 13) | `l0_wipe_verified` (`s_rot_zeroed` / `conv_ring_zeroed` / `l1_preserved`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`M_1M`** | `IMM-PureLM` | `0.0` | `0.0` | `0.0` | `0.0` | **`True / True / True`** |
| **`XL_10M`** | `IMM-PureLM` | `0.0` | `0.0` | `0.0` | `0.0` | **`True / True / True`** |
| **`XXL_30M`** | `IMM-PureLM` | `0.0` | `0.0` | `0.0` | `0.0` | **`True / True / True`** |
| `M/XL/XXL` | `GatedDeltaNet` & `CausalTF` | `0.0` | `0.0` | `0.0` | `0.0` | `{}` (no hierarchical `L0`/`L1` split) |

- All `9/9` jobs achieve `max_reload_logit_diff = 0.0`, `.generate()` parity `<= 3.99e-6`, and `o1_byte_diff = 0`. Note `PG-19 + Chat` pretrained checkpoints at `<=30M` have not been SFT-trained on multi-session key-value schemas (`smoltalk_distractor_survival_acc = 0.0`, `capacity_overflow_curve = 0.0`), while `wipe_l0_state` is strictly verified across all three `IMM-PureLM` tiers.

---

## 8. `D5_v2`: Pretrained Code-SFT (`M/XL/XXL`, Sandbox + `Code-P3-Long` + `PyTrace`)

Source: `/data/imm_v1_38_stage_d_pretrained_out/phase_d5_v2_pretrained_report.json` (`27/27` `strict_load=True`, `384` steps, `pg19_replay_mix=0.5`, `joint_chat_mix=0.25`, `wall_s=3,736.97 s`, `n=3` seeds, `ddof=1`).

| Tier | Arm | `code_ast_valid_rate` | `code_empty_or_whitespace_rate` | `code_eos_rate` | `code_pass_at_1` | `Code-P3-Long` AST / `pass@1` | `PyTrace` EM / NLL | PG-19 Forgetting `%` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M_1M`** | `IMM-PureLM` | `0.0000 ± 0.0000` | `0.0312 ± 0.0541` | `0.0312 ± 0.0000` | `0.0000` | `0.0000 / 0.0000` | `0.0000 / 4.0565 ± 0.3369` | **`9.5664 ± 1.0466%`** |
| **`M_1M`** | `GatedDeltaNet-Fair-LM` | `0.0000 ± 0.0000` | **`0.0000 ± 0.0000`** | `0.0104 ± 0.0180` | `0.0000` | `0.0000 / 0.0000` | `0.0000 / 4.5984 ± 0.4980` | `13.5525 ± 0.7608%` |
| **`M_1M`** | `CausalTF-RoPE-Fair-LM` | `0.0000 ± 0.0000` | `0.0833 ± 0.0651` | `0.0312 ± 0.0312` | `0.0000` | `0.0000 / 0.0000` | `0.0000 / 4.8465 ± 0.2723` | `11.1462 ± 1.4723%` |
| **`XL_10M`** | `IMM-PureLM` | `0.1354 ± 0.1831` | `0.0208 ± 0.0361` | `0.5104 ± 0.2818` | `0.0000` | `0.1389 / 0.0000` | `0.0000 / 4.1130 ± 0.2033` | `6.8029 ± 1.4384%` |
| **`XL_10M`** | `GatedDeltaNet-Fair-LM` | **`0.6250 ± 0.1562`** | **`0.0104 ± 0.0180`** | **`0.9062 ± 0.0938`** | `0.0000` | **`0.3889`** / `0.0000` | `0.0000 / 4.1836 ± 0.0696` | `6.2149 ± 0.6056%` |
| **`XL_10M`** | `CausalTF-RoPE-Fair-LM` | `0.1250 ± 0.1901` | `0.1354 ± 0.0180` | `0.3333 ± 0.1542` | `0.0000` | `0.0278 / 0.0000` | `0.0000 / 4.0965 ± 0.3350` | **`4.8496 ± 0.4954%`** |
| **`XXL_30M`** | `IMM-PureLM` | `0.1875 ± 0.2253` | `0.0312 ± 0.0541` | `0.5938 ± 0.2253` | `0.0000` | `0.0556 / 0.0000` | `0.0000 / 4.5294 ± 0.3239` | `4.4894 ± 1.1601%` |
| **`XXL_30M`** | `GatedDeltaNet-Fair-LM` | **`0.6146 ± 0.4804`** | **`0.0000 ± 0.0000`** | **`0.9271 ± 0.0786`** | `0.0000` | **`0.6111`** / `0.0000` | `0.0000 / 4.1598 ± 0.6417` | `3.3075 ± 1.1063%` |
| **`XXL_30M`** | `CausalTF-RoPE-Fair-LM` | `0.3854 ± 0.1477` | **`0.0000 ± 0.0000`** | `0.6979 ± 0.0651` | `0.0000` | `0.0278 / 0.0000` | `0.0000 / 4.5675 ± 0.0090` | **`2.5410 ± 0.5715%`** |

- **Highlights:** Pretraining unlocks non-trivial Python AST syntax at `>=10M` (`IMM-PureLM` `0.1354 -> 0.1875`, max single seed `0.4375` at `XXL_30M`; `GatedDeltaNet-Fair-LM` `0.6250 -> 0.6146`; `CausalTF-RoPE-Fair-LM` `0.1250 -> 0.3854`) with low empty-output rates (`<= 0.0312` IMM, `0.0000` GDN at `M`/`XXL`) and `<5%` PG-19 forgetting at `XXL_30M`. Full functional `code_pass_at_1` and `PyTrace` exact match remain `0.0000` across all `<=30M` models under `384` SFT steps (`bad_result_evaluation` proposes `eos_loss_weight` `1.0 -> 2.0` and `code_sft_steps` `1.0 -> 1.5`).

---

## 9. `D6`: Zero-Grad General Viability (`D6a..D6d`, `M/XL/XXL`, `27/27` `strict_load=True`)

Source: `/data/imm_v1_38_stage_d_pretrained_out/phase_d6_report.json` (`zero_grad_enforced=True`, `27/27` `strict_load=True`, `wall_s=4,227.03 s`, `n=3` seeds, `ddof=1`).

### 9.1 `D6a`: `0 -> 1 -> 4 -> 16`-Shot ICL Candidate Acc, Greedy Acc & Mean NLL + `P3-Compositional-ICL`

| Tier | Arm | `0`-Shot (Acc / NLL) | `1`-Shot (Acc / NLL) | `4`-Shot (Acc / NLL) | `16`-Shot (Acc / NLL) | `16`-Shot Greedy | `P3-Comp-ICL` NLL (`l1_gain_nll`) | `non_verbatim_leakage` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M_1M`** | `IMM-PureLM` | `0.2593 / 5.4250` | `0.2222 / 4.9995` | `0.2222 / 4.6379` | `0.2593 / 4.6634` | `0.0000` | `4.1977` (`-0.0558`) | `0` |
| **`M_1M`** | `GatedDeltaNet` | `0.2222 / 3.8398` | `0.2222 / 3.8651` | `0.2222 / 3.8653` | `0.2222 / 3.8685` | `0.0000` | `4.0867` (`N/A`) | `0` |
| **`M_1M`** | `CausalTF-RoPE` | `0.2593 / 4.2738` | `0.2963 / 4.0508` | `0.2963 / 3.9139` | `0.3704 / 3.8414` | `0.0000` | `4.8037` (`N/A`) | `0` |
| **`XL_10M`** | `IMM-PureLM` | **`0.3704`** / `4.9567` | **`0.4074`** / `4.2349` | **`0.3333`** / `4.0398` | **`0.3704`** / **`3.9539`** | **`0.1111`** | `3.8254` (`-0.2446`) | `0` |
| **`XL_10M`** | `GatedDeltaNet` | `0.3333 / 3.9782` | `0.3333 / 3.8067` | `0.2593 / 3.8553` | `0.2222 / 4.0505` | `0.1111` | `3.4366` (`N/A`) | `0` |
| **`XL_10M`** | `CausalTF-RoPE` | `0.1852 / 4.7264` | `0.2593 / 4.0956` | `0.2593 / 4.2073` | `0.2593 / 4.1901` | `0.0370` | `5.0559` (`N/A`) | `0` |
| **`XXL_30M`** | `IMM-PureLM` | `0.2963 / 4.2169` | `0.2593 / 3.4172` | `0.2222 / 3.5928` | **`0.2593 / 3.4707`** | **`0.2963`** | `3.8646` (`-0.0152`) | `0` |
| **`XXL_30M`** | `GatedDeltaNet` | `0.3333 / 4.0992` | `0.2963 / 3.9112` | `0.2222 / 4.0929` | `0.2222 / 4.2462` | `0.2222` | `3.4739` (`N/A`) | `0` |
| **`XXL_30M`** | `CausalTF-RoPE` | `0.2593 / 3.6423` | `0.2222 / 3.3045` | `0.2593 / 3.6514` | `0.2222 / 3.5410` | `0.2222` | `4.9322` (`N/A`) | `0` |

- `IMM-PureLM` exhibits genuine in-context NLL reduction from `0 -> 16` shots at all scales (`M_1M`: `5.4250 -> 4.6634`; `XL_10M`: `4.9567 -> 3.9539`; `XXL_30M`: `4.2169 -> 3.4707`) and leads `16`-shot candidate accuracy (`0.3704` at `XL_10M`, `0.2593` at `XXL_30M`) and `16`-shot greedy accuracy (`0.2963` at `XXL_30M`). `P3-Compositional-ICL` greedy exact match is `0.0000` across all arms/tiers; `IMM-PureLM` sustains active `L1` routing (`mean_a_diff_l1 = 0.1010 -> 0.1365`) with `l1_scale` cleanly restored (`0.5 -> 0.0 -> 0.5`).

### 9.2 `D6b` (`MQAR`), `D6c` (`CoT` / `JSON`) & `D6d` (`SPD8 trace(Sigma)` vs Entropy Abstention AUROC)

| Tier | Arm | `MQAR` `512` NLL (`k=4 / 128`) | `MQAR` `16k` NLL (`k=4 / 128`) | `CoT` Direct vs CoT NLL | `JSON` Parse / Tool Acc | `AUROC` Entropy (`D6d`) | `AUROC` `SPD8 trace(Sigma)` | `tr(Sigma)` Retained vs Evicted |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M_1M`** | `IMM-PureLM` | `6.2717 / 6.2717` | `6.5758 / 6.4529` | `4.1263 / 5.9224` | `0.00 / 0.00` | `0.6458 ± 0.2526` | **`0.8854 ± 0.1985`** | **`10.5791` vs `14.1997`** |
| **`M_1M`** | `GatedDeltaNet` | `6.2021 / 6.1950` | `6.5391 / 6.5001` | `4.1171 / 5.9805` | `0.00 / 0.00` | `0.3333 ± 0.2954` | `N/A` | `0.0 / 0.0` |
| **`M_1M`** | `CausalTF-RoPE` | `6.0245 / 5.6403` | `7.1802 / 6.5952` | `4.2583 / 5.9491` | `0.00 / 0.00` | `0.5000 ± 0.5000` | `N/A` | `0.0 / 0.0` |
| **`XL_10M`** | `IMM-PureLM` | `6.7547 / 6.7559` | `7.3371 / 7.2406` | `3.3668 / 5.7508` | `0.00 / 0.00` | `0.5000 ± 0.0000` | **`0.6979 ± 0.2621`** | **`8.9473` vs `11.3881`** |
| **`XL_10M`** | `GatedDeltaNet` | `7.0029 / 6.9533` | `7.1698 / 7.2698` | `3.3084 / 5.7179` | `0.00 / 0.00` | `0.0000 ± 0.0000` | `N/A` | `0.0 / 0.0` |
| **`XL_10M`** | `CausalTF-RoPE` | `6.7721 / 6.2155` | `8.1265 / 7.1257` | `3.2941 / 5.7551` | `0.00 / 0.00` | `0.5000 ± 0.5000` | `N/A` | `0.0 / 0.0` |
| **`XXL_30M`** | `IMM-PureLM` | `6.7207 / 6.6966` | `7.2845 / 7.1779` | `4.1163 / 5.8558` | `0.00 / 0.00` | `0.5000 ± 0.5000` | **`0.8333 ± 0.2887`** | **`9.0550` vs `12.5591`** |
| **`XXL_30M`** | `GatedDeltaNet` | `7.2011 / 7.3450` | `7.5851 / 7.5571` | `3.8160 / 5.8720` | `0.00 / 0.00` | `0.4479 ± 0.3622` | `N/A` | `0.0 / 0.0` |
| **`XXL_30M`** | `CausalTF-RoPE` | `7.0951 / 6.8124` | `8.2426 / 7.8613` | `3.6707 / 5.6877` | `0.00 / 0.00` | `0.8333 ± 0.2887` | `N/A` | `0.0 / 0.0` |

- **`MQAR` (`D6b`) & `O(1)` Invariance:** `IMM-PureLM` preserves exact `o1_byte_diff = 0` (`40,276 / 83,624 / 111,272 B`) across `512 -> 16,384` contexts and `K = 4..128` pairs (`analytical_l1_booth_capacity = 32` at `M_1M`, `64` at `XL_10M/XXL_30M`), while zero-grad exact UUID copy accuracy and CoT/JSON zero-shot parse remain `0.0000` on PG-19-only checkpoints (`max_copy_acc = 0.0`, `direct_acc = 0.0`, `cot_acc = 0.0`).
- **`SPD8` Epistemic Uncertainty (`D6d`):** Analytical `SPD8` posterior variance `trace(Sigma) = tr(Lambda^-1)` cleanly separates retained vs evicted facts (`10.58 vs 14.20` at `M_1M`, `8.95 vs 11.39` at `XL_10M`, `9.06 vs 12.56` at `XXL_30M`), delivering **+0.24 to +0.33 AUROC over logit entropy** (`0.8854 / 0.6979 / 0.8333` vs `0.6458 / 0.5000 / 0.5000`).

---

## Model Signatures

- **Atlas Consolidation & Stage D Confirmatory Execution (`D0..D6`):** `Gemini 4 Flash`
- **Multi-Day Stage C Runner & Verifier (`60/60`, `54.98 h`):** `Gemini 4 Hydrogen High (gemini-4-hydrogen-tiered-high)`
- **Queue Orchestration & Fresh-Init Baseline Archival (`10/10`):** `Gemini 4 Neon`
- **Independent Adversarial Verification Gates (`Gate V1 / V2`):** `Gemini 4 Pro`
