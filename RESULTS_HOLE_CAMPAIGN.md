# Five-approach hole campaign

**Stack overall: `FAIL`.** Winners: naming=NONE, query_k=NONE, public=`fair_budget_walks`.
All per-step verifies: **VERIFIED**. Not a general model. `public_beat_claim=false`.

## Step 1 Naming — winner NONE
| Mech | Verdict | held | known |
|------|:-------:|-----:|------:|
| register_encode | FAIL | 0.005 | 0.006 |
| contrastive | FAIL | 0.007 | 0.033 |
| char_cs_head | FAIL | 0.004 | 0.030 |
| icl_register | FAIL | 0.001 | 0.000 |
| bigram_nn | FAIL | 0.000 | 0.998 |

## Step 2 Query-only k — winner NONE
| Mech | Verdict | k_acc | t1 | t4 |
|------|:-------:|------:|---:|---:|
| slot_mlp | FAIL | 0.199 | 0.274 | 0.264 |
| energy_consistency | FAIL | 0.201 | 0.333 | 0.487 |
| enumerate_snap | FAIL | 0.195 | 0.315 | 0.420 |
| law_bank_attn | FAIL | 0.207 | 0.272 | 0.248 |
| prior_plus1 | FAIL | 0.200 | 0.200 | 0.200 |

## Step 3 Public — winner `fair_budget_walks`
fair_budget / geom_emb_cos / path_cos_separated / leak_policy: PASS.
matched_published_rerun: FAIL (IMPROVED_LEAK control).

## Step 4 Stack
Remaining: open_naming, query_only_open_k. Public protocol closed. ICL open-k + free rollout from gauge retained (not query-only).

## Reproduce
```bash
cd /home/mrpoink/Projects/CPA-hole-campaign
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=python .venv/bin/python python/experiment_hole_campaign_naming.py
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=python .venv/bin/python python/verify_hole_campaign_naming.py
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=python .venv/bin/python python/experiment_hole_campaign_query_k.py
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=python .venv/bin/python python/verify_hole_campaign_query_k.py
PYTHONPATH=python .venv/bin/python python/experiment_hole_campaign_public.py
PYTHONPATH=python .venv/bin/python python/verify_hole_campaign_public.py
PYTHONPATH=python .venv/bin/python python/experiment_hole_campaign_stack.py
PYTHONPATH=python .venv/bin/python python/verify_hole_campaign_stack.py
```
