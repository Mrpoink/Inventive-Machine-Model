# IMM v1.37.1 Gate V1 (Contextual Adversarial Audit) Report

- **Launch Verdict:** `LAUNCH_VERDICT: APPROVED_CLEAN`
- **Timestamp (UTC):** `2026-12-14T06:48:19Z`
- **Verification JSON:** [verify_v1_37_1_gate_v1.json](file:///home/mrpoink/Projects/CPA/.worktrees/v1.37.1-fused-10m-overnight/public/data/v1_37_1_scaling/verify_v1_37_1_gate_v1.json)
- **Governance Flags:** `public_beat_claim=False`, `is_general_model=False`
- **Check Totals:** `20/20` PASS (`10/10` static & governance, `5/5` live `--smoke`, `5/5` `SIGKILL` & atomic resume)

---

## 1. Static & Governance Audit (`10/10` PASS)

| Check | Result | Details |
| --- | --- | --- |
| `IMMUTABLE_INVARIANTS_V137_1.json` | PASS | `sha256=bdd275604b895a6298b890ba210d2f5284825fec8e3802f4eed04f453a299b37` |
| `frozen_code_sha256.json` | PASS | `13/13` matched (`0` mismatches; Stage A files untouched; `run_10h_scaling_supervisor.py` sha `36d43f8d...`) |
| `baseline_sha256_manifest.json` | PASS | `370/370` matched (`0` mismatches) |
| Wave 3 & Stage-0 Ledger | PASS | `WAVE3_VERDICT=VERIFIED_CLEAN`, `failure_count=0`, `stage1_unlocked=True` (`891.08s`) |
| AST, `allow_tf32=False`, `ddof=1` | PASS | `0` AST scaffold violations (`kernel`, `models`, all 12 `.py`), `atomicAdd=0`, `allow_tf32=False`, `ddof=1` / `correction=1` everywhere |
| Live `0`-5D Ops & `O(1)` | PASS | `all_5d_ops_count=0` (`eval` & `train` across `Core_88k..XL_10M`); `O(1)=2004*H*L` (`4008..32064 B`, `byte_diff=0`) |
| Signatures & Regex Audit | PASS | Authentic `signed_by_model` / `## Model Signatures`; `0` worker-id regex hits, `0` generic role-alias placeholder hits |
| `seed=209` Guard | PASS | `13/13` entrypoints (`pool_jobs`, `micro_pools`, `supervisor`) raise `ValueError` |
| CSV Schema & Sanitization | PASS | `5/5` headers match `results/imm_*.csv`; `0` `/home/` leaks |
| Git & Worktree Isolation | PASS | `0` dirty tracked files; `origin/main` and `.worktrees/v1.38-*` untouched |

---

## 2. Live `--smoke` Test (`5/5` PASS — `66.02s <= 90s`)

- **Command:** `run_10h_scaling_supervisor --smoke --out-dir /tmp/imm_1_37_1_smoke_v1`
- **Timing & Exit:** Exited `0` in **`66.02s`** (`<= 90.0s`).
- **Coverage:** Completed all `5` pools (`1A`, `1B`, `1C`, `2A`, `2B`), all `22` trained arms (+ `0p` baselines), and Stage-2 latency (`36` valid atomic JSONs, `0` `NaN`/`Infinity`, `0` leftover `.tmp.*` files).
- **`IMM-v123-Control` Fix Verified:** Pool `1A` `IMM-v123-Control` matched `o1_state_bytes=12705` with `o1_byte_diff=0`.
- **Campaign Verifiers & CSVs:** Both `stage1` (`156/143/16/12/6` rows) and `full` (`240/215/18/20/10` rows) returned `VERIFIED_CLEAN` (`failures=0`), `5/5` canonical CSV headers matched, and `0` `/home/`, username, or scratch leaks occurred; GPUs clean after exit.

---

## 3. `SIGKILL` & Atomic Resume Test (`5/5` PASS)

- **`SIGKILL` & Child Cleanup:** Supervisor `pid=2227884` killed mid-run via `SIGKILL`; `PR_SET_PDEATHSIG` terminated both GPU worker children (`2228284`, `2228289`) with `[]` surviving processes.
- **Atomic Checkpoint Integrity:** All `11` pre-kill JSONs parsed cleanly (`0` truncated/corrupt, `0` `NaN`/`Infinity`).
- **Clean Resume (`exit 0`):** Relaunched `--smoke --out-dir /tmp/imm_1_37_1_smoke_sigkill`, finishing in **`61.42s`** (`exit 0`, `state=COMPLETED`, `stage1` & `full` `VERIFIED_CLEAN`). `skipped_jobs=['1C_seed_51_smoke']` and all `8` pre-kill finished pool/arm files (`micro_pool_1C_seed_51_smoke.json`, `5` `1C` arms, `2` `1A` arms) were preserved bit-identically without recomputation.
- **Workspace Hygiene:** `/tmp/imm_1_37_1_smoke_*` removed; `public/data/v1_37_1_scaling/` unpolluted (`supervisor_status.json` & `staged_csvs/` clean); `scratch/v1_37_1_*` empty; `.py`/`gates.json` strictly untouched; GPUs clean.

---

## Model Signatures
- **Gate V1 Independent Adversarial Verifier:** `Gemini 4 Hydrogen XHigh (gemini-4-hydrogen-tiered-xhigh)`
