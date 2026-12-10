# Never-seen answer experiments

> **Post-fix rerun (2026-11-20):** with *all* holdout losses masked
> (jump / Δ / cluster / emb / InfoNCE) and a rotate/Bayes ceiling gate,
> verdict is **`NEVER_SEEN_ANSWERS_MIXED` (3/14 claims)**. The old
> `SUPPORTED` 13/13 table below is **historical leak** — do not cite it.
> See `AUDIT.md`.

## Fixed protocol

Hold out ~25% of `(c,s)` answer IDs. Train on full rotate sequences but
**mask every loss** on holdout targets. Decode open models by compose /
NN. Success requires holdout ≫ chance **and** holdout − rotate CI_low > 0.05.

```bash
python python/experiment_never_seen.py --scales S M --n-seeds 5
```

Artifact: `public/data/experiment_never_seen.json`  
**Current verdict: `NEVER_SEEN_ANSWERS_MIXED` (3 / 14)**

### Claims that held
- `closed_exclude` holdout ≈ 0 (S, M)
- `open_residual` > `closed_exclude` on M only
- `open_hybrid` > `closed_exclude` on S and M

### Claims that failed
- No open method with holdout − chance CI_low > 0.15
- No open method reliably > `open_flat`
- **No open factor model beats the rotate/Bayes holdout ceiling**

Reading: after removing factor-label leak, the suite does **not** support
“invented never-seen answers.” Residual/hybrid are only weakly above a
closed vocabulary that cannot emit holdouts; they do not clear the rotate rule.

---

## Historical means (leaky protocol — superseded)

| Scale/method | holdout | seen | chance |
|--------------|--------:|-----:|-------:|
| S/open_true | 0.812 | 0.817 | 0.025 |
| S/open_residual | 0.733 | 0.708 | 0.025 |
| S/open_hybrid | 0.648 | 0.704 | 0.025 |
| S/open_radial | 0.313 | 0.202 | 0.025 |
| S/open_flat | 0.006 | 0.018 | 0.025 |
| S/closed_exclude | 0.000 | 0.822 | 0.025 |
| S/closed_include | 0.812 | 0.817 | 0.025 |
| M/open_true | 0.805 | 0.804 | 0.008 |
| M/open_residual | 0.538 | 0.572 | 0.008 |
| M/open_hybrid | 0.611 | 0.726 | 0.008 |
| M/open_radial | 0.097 | 0.166 | 0.008 |
| M/open_flat | 0.002 | 0.011 | 0.008 |
| M/closed_exclude | 0.000 | 0.806 | 0.008 |
| M/closed_include | 0.805 | 0.804 | 0.008 |
