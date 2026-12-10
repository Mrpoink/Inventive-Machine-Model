# Idea pipeline — seen vs unseen (architecture ablation)

## Answers (design)

| Question | Answer |
|----------|--------|
| Idea sequence length | **Default 1:1** with tokens (one idea id per position). Can later use slower idea streams (chunking); not required for v1. |
| Generative like LLMs? | **Yes** — autoregressive token decoder conditioned on idea id (+ context). Middle is AR next-**idea**. |
| Decoder job | Learn \(P(w_{t+1} \mid i_{t+1}, w_{\le t})\). Dinged on token CE (holdout masked in train). |
| New ideas from middle | Still open — decoder may never have written that idea; spawn/geometry not solved here. |

## Split
- **Encoder:** token → idea (frozen/fit codebook). **No NTP.** Gates E1/E2.
- **Middle:** next-idea GRU.
- **Decoder:** token \| teacher idea + context (and pipeline with predicted idea).

## Metrics (always)
Every token metric: **`acc_seen`** vs **`acc_unseen`** (type holdout).  
Also next-idea accuracy split by whether gold **token** is seen/unseen.

## Verdicts
| Tag | Meaning |
|-----|---------|
| `PIPELINE_ENCODER_WEAK` | E1 roundtrip &lt; 0.5 |
| `PIPELINE_SEEN_FAIL` | Wiki teacher-token seen &lt; 0.15 |
| `PIPELINE_SEEN_ONLY` | Seen OK; unseen &lt; 0.05 |
| `PIPELINE_UNSEEN_SIGNAL` | Unseen token ≥ 0.05 |

## Run
```bash
cd python
python3 experiment_idea_pipeline_seen_unseen.py \
  --max-vocab 1000 --n-seeds 2 --max-epochs 20 \
  --n-det-seq 1500 --max-windows 2500 --fixed-cs 64,8
```
