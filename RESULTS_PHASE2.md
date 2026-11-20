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

**Verdict: `P22_IDEAS_COMPETE`** (A1–A4). Blind useless; SGD emb-row adapt works; lattice ≫ baselines. Oracle≈0 (trunk never saw true GloVe for those types).

### Inference
- Cold invent (2.1) fails; **support → adapt row → produce** works.
- Lattice trunk leaves geometry where a new point lands cleanly.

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

**Verdict: `P23_IDEAS_ONESHOT`** (O1–O4; lattice ≫ raw on proto).

### Inference
- Blind still useless.
- For distance heads, **placing** `E[h]=mean(ê)` is almost as good as Adam (lattice 0.918 vs 0.930).
- Lattice prototype doubles raw (0.92 vs 0.49): trunk ê for a held-out type is **consistent across contexts**.
- SGD still needed for 2.2-style “contain anywhere” support; here support is already next=`h` windows, so prototype matches the decode objective.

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

**Verdict: `P24_IDEAS_DEFINE`** (D1–D4).

### Inference
- Teaching only naming frames (“this is called WORD”) transfers to **real WikiText** use for lattice (~0.92).
- Raw/tied/flat mostly fail that transfer (~0.09–0.31).
- Proto ≈ SGD again for lattice — placing `mean(ê)` is enough; Adam adds nothing.
- Flat no longer at 1.0 (norm-match worked).
