# Query-k / context-k method bake-off (IMM-34)

**Overall: `PASS`.** Winner: **task_mode_prefix**. Adversarial verify: see `verify_query_k_method_bakeoff.py`. Mode bits not open-k.

Current best baseline: **`text_traj_icl`**. Beats current best (open): **True**.

## Winner table

| Arm | Role | Verdict | k_acc | t1 | t4 | wrong_law | zero_k | shuffle_k |
|-----|------|:-------:|------:|---:|---:|----------:|-------:|----------:|
| unlabeled_window | unlabeled traj window | FAIL | 0.356 | 0.471 | 0.546 | 0.104 | 0.209 | 0.229 |
| **task_mode_prefix** | honest cue=0 (+ demos) | PASS | 0.859 | 0.898 | 0.903 | 0.072 | 0.187 | 0.202 |
| soft_mix_snap | soft mix over L → snap | FAIL | 0.202 | 0.326 | 0.475 | 0.137 | 0.199 | 0.196 |
| text_traj_icl | current best (text traj ICL) | PASS | 0.857 | 0.900 | 0.908 | 0.063 | 0.179 | 0.172 |
| query_only | chance control | PASS | 0.187 | 0.255 | 0.371 | 0.071 | 0.188 | 0.188 |
| mode_bits | oracle (NOT open-k) | PASS | 1.000 | 1.000 | 1.000 | 0.067 | 0.171 | 1.000 |

Shared: oracle_t1=1.000; μ/σ frozen=True; chance≈0.20; open arms mode_bits_at_test=false; mode_bits.is_open_k=False.

## Gates (pre-registered)
ICL-class (text_traj_icl, task_mode_prefix): k/t1/t4 ≥0.80/0.80/0.70; wrong≤0.25; zero/shuffle ≤0.35.
No-demo open (unlabeled_window, soft_mix_snap): k/t1/t4 ≥0.50/0.50/0.40; traps ≤0.35/0.25.
Controls: query_only_k≤0.35; mode_bits_k≥0.95 + is_open_k=false.

## Reading
Open winner by primary k_acc: **`task_mode_prefix`** (k=0.859) vs current best **`text_traj_icl`** (k=0.857) — Δk≈+0.002 (near-tie; both PASS). Fresh seed 7 flips to text_traj_icl (k=0.875 vs prefix 0.848) — **no durable displacement** of text traj ICL. unlabeled_window FAIL (k=0.356<0.50); soft_mix_snap FAIL (k=0.202~chance). Mode bits oracle k=1.0 (`is_open_k=false`). Query-only ~chance. No-demo query-k / unlabeled context still do not stick; demo-coupled methods do.

## Reproduce
```bash
PYTHONPATH=python python python/experiment_query_k_method_bakeoff.py
PYTHONPATH=python python python/verify_query_k_method_bakeoff.py
```

## Artifacts
- `public/data/experiment_query_k_method_bakeoff.json`
- `public/data/verify_query_k_method_bakeoff.json`
- `python/experiment_query_k_method_bakeoff.py`
- `python/verify_query_k_method_bakeoff.py`
