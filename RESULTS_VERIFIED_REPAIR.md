# Verified repair campaign

**Overall: `PARTIAL`.** **`3 SURVIVE · 6 FALSIFIED · 0 VOID`.**

Gate hash `1c44169702f15fb3` was frozen before seeds 0–3. Debug seed 100 is excluded. Pooled and blind (seeds 2–3) both have to clear a gate. CPU only. No external API model.

The store write-up is `docs/verified-repair-campaign-verdict.md` in the project store. This file is the repo copy of the result.

| Claim | Pooled decisive value | Verdict |
|---|---|---|
| HI-LATTICE-BEATS-NRLS | selected law bank 0.000 vs NRLS 0.884 | FALSIFIED |
| HI-TF-PEER | selected minus GD-8 = −0.840 | FALSIFIED |
| HI-TRAPS | noise and wrong-walk ≤ 0.05 | SURVIVE |
| CE-UNCOND-HELD | t4 0.040, min law 0, ρ 0.910 | FALSIFIED |
| CE-CONTEXT-HELD | t4 0.750 with hypernym 0, ρ 0.892, shuffle 0.423 | FALSIFIED |
| GO-ZERO-SHOT | 0.281 | FALSIFIED |
| GO-ONE-BIT | 1.000, and μ-swap 0.000 | SURVIVE |
| GO-ANNEAL | Δσ 0.342, duck lift 0.949 | SURVIVE |
| GO-ANNEAL-TRANSFER | 0.254 | FALSIFIED |

Protocol gates passed, including the slot+1 control at address 1.000, hard law+rebuild at 1.000, and a nonzero anneal gradient. Verify reran seed 2 and caught 5/5 re-injected defects (`public/data/verified_repair/verify.json`).

Held-walk acc@0.8 (1,024 queries): NRLS 0.884, ridge 0.883, input-snap ridge 0.870, GD-8 0.840, output snap 0.000, address transition 0.000, law bank 0.000. The law bank is the validation winner because validation walks are train walks. Input snap does not beat NRLS. NRLS and ridge stay textbook.

Unconditioned CES t4 is 0.040. Context CES matches a closed form with the residual removed: plus1, plus3, and mirror at 1.000, hypernym at 0.000. ρ stays near 0.89.

One orientation bit per gorilla cabinet, read from a single labeled pair that is not scored, gives address 1.000 under a joint full-vector scorer. Zero-shot is 0.281. Full-x ridge is 0.002. The anneal moves σ and does not transfer.

Not a general model.

```bash
cd python
python3 -m verified_repair.campaign --seeds 0 1 2 3
python3 verify_verified_repair.py
```
