# Query-only law-k levers (IMM-22)

**Overall: `FAIL`.** Winner: **NONE**. Adversarial verify: **VERIFIED**. Hole closed: **false**.

Infer k without labeled demos / mode oracle. Three open levers FAIL; query-only ≈ chance; mode-bits = 1.0 oracle (not open-k).

## Claim
Under frozen shared σ, always `apply_law → rebuild`. Test unlabeled trajectory windows, mix-train residual middle → soft L, and soft ring-mix+snap. Controls: query-only x; mode-bits oracle. Zero / shuffle / wrong-law traps.

## Arms

| Arm | Verdict | k_acc | t1 | t4 | wrong_law | zero_k | shuffle_k |
|-----|:-------:|------:|---:|---:|----------:|-------:|----------:|
| unlabeled_ctx | FAIL | 0.356 | 0.471 | 0.546 | 0.104 | 0.209 | 0.206 |
| mix_residual | FAIL | 0.186 | 0.296 | 0.407 | 0.076 | 0.188 | 0.181 |
| soft_ring_mix | FAIL | 0.202 | 0.326 | 0.475 | 0.137 | 0.199 | 0.207 |
| query_only (ctrl) | PASS | 0.187 | 0.255 | 0.371 | 0.071 | 0.188 | 0.189 |
| mode_bits (oracle) | PASS | 1.000 | 1.000 | 1.000 | 0.067 | 0.171 | 1.000† |

† shuffle geometry with mode kept → k still 1.0 (oracle leak).

Shared: oracle_t1=1.0; μ/σ frozen; chance≈0.20.

## Gates (pre-registered)
Open arms: k≥0.50, t1≥0.50, t4≥0.40, wrong≤0.25, zero/shuffle k≤0.35.
Controls: query_only_k≤0.35; mode_bits_k≥0.95 and `is_open_k=false`.

## Adversarial verify
Fresh seed 7: same pattern (open FAIL; qo chance; mode 1.0).
Traps seed 11: zero/shuffle/wrong die; mode noise/blank+mode k=1.0; follows wrong mode=1.0.

## Reading
Unlabeled windows give mild path lift (t4≈0.55) but **k_acc stays <0.50**. Mix residual + soft ring stay ~chance. Mode bits remain an oracle side-channel. **Query-only open-k hole remains.**

## Reproduce
```bash
PYTHONPATH=python python python/experiment_query_only_k_levers.py
PYTHONPATH=python python python/verify_query_only_k_levers.py
```

## Artifacts
- `public/data/experiment_query_only_k_levers.json`
- `public/data/verify_query_only_k_levers.json`
- `python/experiment_query_only_k_levers.py`
- `python/verify_query_only_k_levers.py`
