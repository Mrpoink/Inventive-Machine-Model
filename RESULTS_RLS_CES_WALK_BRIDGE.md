# RLS / CES walk-bridge — two levers (IMM-50)

**Overall: `FAIL` (split).** Adversarial: **`VERIFIED`**.  
Lever 1 **`PASS`**. Lever 2 **`FAIL`**.  
`public_beat_claim=false`. **`is_general_model=false`**. Mode bits **banned**.

Companion: `public/data/experiment_rls_ces_walk_bridge.json`,  
`public/data/verify_rls_ces_walk_bridge.json`.

Protocol: fair TF / walks budget (10k/20ep, `words_20k`, 20k vocab).  
Cross-ref: public-best-method (IMM-49), contractive-ES (IMM-44), sequence-Delta (IMM-47), composed-stack (IMM-48).

---

## Levers (PASS / FAIL)

| # | Lever | Verdict | Numbers |
|---|-------|:-------:|---------|
| 1 | Pre-whitened keys / Sherman–Morrison RLS vs plain LMS — online ridge-equivalent in one sequential pass | **PASS** | SM-RLS 1-pass half_icl **0.727** = ridge **0.727**; Delta-LMS 4-pass 0.633; plain 1-pass 0.547; whitened 1-pass 0.602 |
| 2 | Condition CES on continuous e2e / seq-Delta ctx (not gold-k) → public fair walks | **FAIL** | all_sup CES 0.943 ≈ EmbMiddle 0.941; walks cos 0.885 ≈ 0.873; **half_icl CES e2e/seq-Delta 0.0** (Procrustes 0.555 / ridge 0.727); cold zero-ctx 0.0 honesty ✓ |

---

## Lever 1 — half_icl (2-seed mean)

| Method | acc@0.8 | emb_cos |
|--------|--------:|--------:|
| ridge (batch) | **0.7266** | **0.8764** |
| **sm_rls_1pass** | **0.7266** | **0.8764** |
| whitened_lms_1pass | 0.6016 | 0.8358 |
| delta_lms_4pass | 0.6328 | 0.8487 |
| delta_lms_1pass | 0.5469 | 0.7733 |
| procrustes | 0.5547 | 0.7877 |

Noise / wrong-walk on best online (RLS): **0 / 0**.  
Algebraic RLS↔ridge cosine (synthetic): **1.000**.

Reading: Sherman–Morrison RLS is online ridge-equivalent in one pass (bit-match on fair half_icl). Whitening helps vs plain 1-pass LMS but does not close to ridge. Multi-pass Delta-LMS remains below ridge.

---

## Lever 2 — continuous-context CES on fair walks

| Meter | Continuous CES | EmbMiddle / prior | Gate |
|------:|---------------:|------------------:|:----:|
| all_sup acc@0.8 | **0.943** (state-seed ctx) | 0.941 | capacity ✓ |
| walks held cos | **0.885** | 0.873 | capacity ✓ |
| half_icl seq-Delta ctx | **0.0** | ridge 0.727 / Proc 0.555 | **FAIL** |
| half_icl e2e pooled ctx | **0.0** | — | **FAIL** |
| cold zero-ctx ICL | **0.0** | — | honesty ✓ |

Reading: CES without discrete gold-k can peer EmbMiddle on supervised all_sup/walks when given a continuous state seed (`ctx=normalize(x)`). Conditioning on **e2e / seq-Delta continuous operators** does **not** put CES onto the public half_icl fair fold (acc stays 0). Claim “onto public fair walks via e2e/seq-Delta continuous context” is **falsified** for the ICL compose path; capacity without gold-k is real but not the claimed bridge.

---

## Adversarial VERIFIED

Fresh seed **7**: RLS=ridge; Delta gap closed by RLS; noise/wrong dead; algebraic cos≈1; lever2 half_icl CES still 0; cold honesty holds; `hard_fails=[]`.

---

## Caveats

- Lever 1 PASS is for SM-RLS (not whitened-alone).
- Lever 2 all_sup/walks capacity uses state-seed ctx, not unlabeled e2e windows on held walks (held-label demo leak refused).
- No public beat claimed.

## Reproduce

```bash
cp -f python/data/words_20k.txt /tmp/words_20k.txt
# words_alpha at /tmp/words_alpha.txt
PYTHONPATH=python python3 python/experiment_rls_ces_walk_bridge.py --n-seeds 2
PYTHONPATH=python python3 python/verify_rls_ces_walk_bridge.py
```
