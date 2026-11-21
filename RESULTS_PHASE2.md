# Phase 2 results

## 2.1 WikiText-2 + frozen GloVe — DONE

```bash
python3 experiment_phase2_text.py \
  --max-vocab 2000 --n-seeds 3 --max-epochs 40 --fixed-cs 512,8 \
  --arms flat_untied tied_ce raw_dist lattice_A
```

| Arm | Seen | Hold | Addr hold | sPPL | Peak / time |
|-----|------|------|-----------|------|-------------|
| flat_untied | **0.133** | **0.000** | — | 613 | 212MB / 7s |
| raw_dist | 0.125 | **0.000** | — | 819 | 583MB / 9s |
| tied_ce | 0.088 | **0.003** | — | 1610 | 234MB / 7s |
| lattice_A | 0.090 | **0.000** | **0.000** | 967 | 1177MB / 42s |

Baselines on windows: bigram≈0.188, unigram≈0.103, chance=0.0005.  
Codebook cov≈0.76, drawer≈1.32.

**Verdict: `P21_NO_IDEA_INVENT`**

| Claim | Result |
|-------|--------|
| T1 task learnable | PASS (seen≈0.13 ≫ chance; still &lt; bigram) |
| T2 plague (flat hold≈0) | PASS |
| T3 open-head invent ≥0.05 | FAIL |
| T4 lattice invent | FAIL (addr_hold=0) |
| T5–T7 | FAIL |

### Inference
- Leaving `det_nn` **killed** the Phase 1 invent story: `raw_dist` hold 0.91 → **0**; Ideas addr_hold 0.87 → **0**.
- Tiny tied hold (~0.003) is only marginal invent; not meaningful.
- Models are **under the bigram floor** on seen → still undertrained *relative to language*, but three seeds agree invent isn’t emerging at this budget.
- Ideas cost ~5× VRAM / time for worse seen than flat/raw.

### Longer train check (120 ep, 8k windows, 2 seeds)

| Arm | Seen | Hold | Addr hold |
|-----|------|------|-----------|
| flat_untied | **0.155** | 0.000 | — |
| raw_dist | 0.148 | 0.001 | — |
| tied_ce | 0.114 | **0.004** | — |
| lattice_A | 0.109 | 0.002 | 0.008 |

Seen rose toward bigram (~0.18); **invent still ~0**. Undertrain explained weak language fit, not the missing invent story.

**Next:** Phase **2.2 lexical acquisition** — [`PHASE2_ACQUIRE.md`](PHASE2_ACQUIRE.md)

## 2.2 Lexical acquisition — DONE

```bash
python3 experiment_phase2_acquire.py \
  --max-vocab 2000 --n-seeds 2 --pretrain-epochs 30 \
  --n-acquire 30 --support-k 8 --query-q 16 --adapt-steps 80 \
  --fixed-cs 512,8
```

| Arm | no_adapt | adapt | Δ |
|-----|----------|-------|---|
| flat_untied | 0.000 | 0.362 | +0.362 |
| tied_ce | 0.000 | 0.257 | +0.257 |
| raw_dist | 0.000 | 0.410 | +0.410 |
| **lattice_A** | 0.000 | **0.941** | **+0.941** |

**Logged verdict was `P22_IDEAS_COMPETE` — RETRACTED as acquisition claim.**  
See [`AUDIT_PHASE2_ACQUIRE.md`](AUDIT_PHASE2_ACQUIRE.md): recall-only metric, support/query overlap, one-word-at-a-time, lattice eval not in trained mode.

### Inference (post-audit)
- Numbers are real; interpretation (“taught the word”) is not justified.
- Treat as target-conditioned recall after writing one row, not lexical invent.

**Next:** Phase **2.3 oneshot / no-SGD** — [`PHASE2_ONESHOT.md`](PHASE2_ONESHOT.md)

## 2.3 One-shot prototype — DONE

```bash
python3 experiment_phase2_oneshot.py \
  --max-vocab 2000 --n-seeds 2 --pretrain-epochs 30 \
  --n-acquire 30 --support-k 8 --query-q 16 --adapt-steps 80 \
  --fixed-cs 512,8
```

| Arm | none | proto | sgd |
|-----|------|-------|-----|
| flat_untied | 0.000 | **1.000*** | 0.128 |
| tied_ce | 0.000 | 0.427 | 0.237 |
| raw_dist | 0.000 | 0.490 | 0.393 |
| **lattice_A** | 0.000 | **0.918** | **0.930** |

\*flat proto=1.0 is an **artifact**: setting `out.weight[h]=mean(hidden)` makes `logit_h ≈ ‖h‖²` vs ordinary rows — not fair acquisition. Ignore flat for O2.

**Logged verdict was `P23_IDEAS_ONESHOT` — RETRACTED as acquisition claim.**  
Same audit: placing a row at the output-cone center + recall-only scoring; multi-word write collapses; swap ≈ own for lattice.

**Next:** Phase **2.4 definition → usage** — [`PHASE2_DEFINE.md`](PHASE2_DEFINE.md)

## 2.4 Definition teach → usage query — DONE

```bash
python3 experiment_phase2_define.py \
  --max-vocab 2000 --n-seeds 2 --pretrain-epochs 30 \
  --n-acquire 30 --support-k 8 --query-q 16 --adapt-steps 80 \
  --fixed-cs 512,8
```

| Arm | none | proto | sgd |
|-----|------|-------|-----|
| flat_untied | 0.000 | 0.090 | 0.024 |
| tied_ce | 0.000 | 0.235 | 0.208 |
| raw_dist | 0.000 | 0.310 | 0.274 |
| **lattice_A** | 0.000 | **0.915** | **0.911** |

**Logged verdict was `P24_IDEAS_DEFINE` — RETRACTED.**  
Definition templates never feed the novel word as input (`xb = seq[:, :-1]` while `{w}` is last token) → all words get **identical** prototypes (cosine 1.0). FP rate ≈ recall. Not definition→usage transfer.

**Source of truth on 2.2–2.4:** [`AUDIT_PHASE2_ACQUIRE.md`](AUDIT_PHASE2_ACQUIRE.md)

## 2.5 Fixed acquisition (post-audit) — DONE

Protocol: [`PHASE2_FIXED.md`](PHASE2_FIXED.md). Strict pass = recall≥0.2 + fp≤0.05 + swap≤recall−0.1 + multi≥0.5×recall + seen not collapsed.

```bash
python3 experiment_phase2_fixed.py \
  --max-vocab 2000 --n-seeds 2 --pretrain-epochs 30 \
  --n-acquire 30 --support-k 8 --query-q 16 --adapt-steps 80 \
  --fixed-cs 512,8
```

| Arm | seen₀ | sgd_def r/fp/swap/multi | proto_wiki r/fp/swap/multi | Pass |
|-----|-------|------------------------|----------------------------|------|
| flat | 0.250 | 0.03/0.04/0.04/0.00 | 0.70/0.33/0.39/0.22 | no |
| tied | 0.103 | 0.18/0.20/0.19/0.01 | 0.51/0.29/0.27/0.15 | no |
| raw | 0.133 | 0.15/0.11/0.16/0.01 | 0.48/0.33/0.33/0.10 | no |
| lattice | 0.072 | 0.28/0.28/0.28/0.01 | 0.38/0.29/0.25/0.08 | no |

**Verdict: `P25_NO_ACQUIRE`** — all arms fail strict controls. High recall still tracks FP/swap; multi-word install collapses. Confirms the external audit: prior ~0.92 was metric hijack, not lexical acquisition.
