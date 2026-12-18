# IMM v1.37.1 Gate V2 Blinded Adversarial Audit

- **LAUNCH_VERDICT**: `APPROVED_CLEAN`
- **Timestamp (UTC)**: `2026-12-14T07:22:39Z`
- **Invariants SHA-256**: `bdd275604b895a6298b890ba210d2f5284825fec8e3802f4eed04f453a299b37`

## 1. AST & Determinism Audit
- AST violations (models + kernel): `0`
- `atomicAdd` count in CUDA kernel: `0`
- Runtime `allow_tf32` (matmul / cudnn): `False` / `False`
- `CUBLAS_WORKSPACE_CONFIG`: `:4096:8`
- Statistical `ddof`: `1`

## 2. Architecture, 0-5D Dispatch & O(1) State Bytes
- `all_5d_step_tensors_count` (eval + train fwd/bwd across 5 tiers): `0` (non-step backward `[B, H, ...]` batch-reduction buffers in `persistent_cabinet_v137_1_cuda.py:5526,5685-5688`: `50`)
- `Core_88k/IMM-DualSpeed-Core`: `4008 B` (expected `4008 B`, `byte_diff=0`)
- `L_4M/IMM-DualSpeed`: `24048 B` (expected `24048 B`, `byte_diff=0`)
- `L_4M/IMM-Standard`: `24048 B` (expected `24048 B`, `byte_diff=0`)
- `M_1M/IMM-DualSpeed`: `16032 B` (expected `16032 B`, `byte_diff=0`)
- `M_1M/IMM-Standard`: `16032 B` (expected `16032 B`, `byte_diff=0`)
- `S_250k/IMM-DualSpeed`: `8016 B` (expected `8016 B`, `byte_diff=0`)
- `S_250k/IMM-Standard`: `8016 B` (expected `8016 B`, `byte_diff=0`)
- `S_250k/IMM-v123-Control`: `12705 B` (expected `12705 B`, `byte_diff=0`)
- `XL_10M/IMM-DualSpeed`: `32064 B` (expected `32064 B`, `byte_diff=0`)
- `XL_10M/IMM-Standard`: `32064 B` (expected `32064 B`, `byte_diff=0`)

## 3. Adversarial Live CUDA Checks
- GPUs verified: `cuda:0, cuda:1`
- FP64 max forward diff: `8.702e-06`
- FP64 max relative gradient error (single-kernel / 1-layer Core): `2.971e-05` (2-layer `T=512` max sym rel / max rel: `4.026e-05` / `8.053e-05`)
- FP64 min gradient cosine: `0.9999999975`
- Fused vs Unfused max fwd / rel grad / min cos: `0.000e+00` / `4.387e-06` / `1.0000000000`
- Token-boundary `future_peek_max`: `0.0` (different-M cuBLAS `encode_prefix` tiling diff max: `5.245e-06`)
- Deterministic `repeat_diff`: `0.0`
- SPD `min_eig_lam`: `0.300491`
- `seed=209` rejections across all runners + CLIs: `23`
- Adversarial findings (non-blocking for `run_10h_scaling_supervisor.py`): `IMM-v123-Control` requires caller `torch.cuda.set_device(dev)` before first multi-GPU launch (production runners enforce this via `set_device`); `IMMDualSpeedSingleKernelLayerV137_1.forward` routes through `_encode_dual_unfused` + `_head_linear_4d` (strictly 4D, zero accuracy delta); `napkin_probes_1_37_1.py:1418-1427` pre-slices before `encode_prefix` (replaced here with un-truncated `T=512` suffix-mutation & PAD-flood verification); `gates.json:10` points `verify_stage0_json_path` to absent `public/data/verify_v1_37_1_stage0.json` (`legacy_verify_stage0_json_exists=False`), which locks legacy `micro_pools_1_37_1.py`/`pool_jobs_1_37_1.py` entrypoints whereas `run_10h_scaling_supervisor.py` validates `verify_v1_37_1_wave3.json` + `frozen_code_sha256.json` directly.

## 4. Supervisor `--smoke` & Campaign Verifier Sanitization
- Supervisor `--smoke` state: `COMPLETED` (`62.4s`, `5` jobs)
- Campaign verifier verdicts (stage1 / full): `VERIFIED_CLEAN` / `VERIFIED_CLEAN`
- `imm_failure_forensics.csv`: `10` rows, `412` finite numeric cells, `58` `NA` cells, `home_leaks=0`
- `imm_kernel_telemetry.csv`: `18` rows, `206` finite numeric cells, `100` `NA` cells, `home_leaks=0`
- `imm_seed_runs.csv`: `215` rows, `1552` finite numeric cells, `1243` `NA` cells, `home_leaks=0`
- `imm_summary_metrics.csv`: `240` rows, `1978` finite numeric cells, `2822` `NA` cells, `home_leaks=0`
- `imm_training_dynamics.csv`: `20` rows, `852` finite numeric cells, `108` `NA` cells, `home_leaks=0`

## Model Signatures
- Signed by: `Gemini 4 Hydrogen XHigh (gemini-4-hydrogen-tiered-xhigh)`
