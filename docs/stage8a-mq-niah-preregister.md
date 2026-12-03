# Stage 8a Verbatim Multi-Query Needle-in-a-Haystack (`MQ-NIAH`, `L=64 -> 512`) & `IMM-HybridKV` — Pre-Registration

- **Campaign:** `stage8a_mq_niah`
- **Branch:** `cursor/stage8a-mq-niah-hybridkv` (cut from `origin/main`, `10dbaea`)
- **Package:** `python/imm_stage8a_mq_niah/`
- **Locked `gate_hash`:** `ea669f88306f87b1802d3447d9b99c5202c3044a5f6305b9e99470fb75ae427b`
- **Locked `world_sha` (`world.py`):** `0e8f7bca3a2ba76dcb992d89a0143654cc43f389148a84019185065c57eb5943`
- **Locked `data_sha` (`seed=2026`):** `a1241b3d712abd341991ebffa782043e95473c432206a7937a580a7f61c76a0a`
- **Hardware & Determinism:** `CUDA_VISIBLE_DEVICES=0` (`NVIDIA GeForce RTX 5070`, 12 GB), `max_workers=4` spawn (`ProcessPoolExecutor`), `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `torch.set_num_threads(1)`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `cudnn.deterministic=True`, `cudnn.benchmark=False`, `torch.use_deterministic_algorithms(True, warn_only=True)`.
- **Flags:** `public_beat_claim = false`, `is_general_model = false`.

## World Specification (`imm_mq_niah_world`, `seed=2026`)

- **Vocabulary (`VOCAB_SIZE = 99`):** Disjoint token spaces: `PAD=0`, `BOS=1`, `QUERY=2`, `N_KEYS=32` (`3..34`), `N_VALS=32` (`35..66`, random-guess floor `1/32 = 0.03125`), `N_FILLERS=32` (`67..98`).
- **Sequence Structure (`L in {64 (ID), 128, 256, 512 (OOD)}`):**
  - `BOS` at `t=0`, followed by `K_q = 4` target `(key_i, val_i)` pairs and `K_decoy = 4` decoy `(dkey_j, dval_j)` pairs placed uniformly at non-overlapping prefix positions amidst `fill` distractor tokens (decoy keys strictly disjoint from target keys so zero target collision).
  - Query tail at `L - 8 .. L - 1`: `[QUERY, key_pi]` for `r = 0..3` in randomized query order, predicting `val_pi` (`32`-way CE at each query key position).
- **Splits:** `20,000` Train (`L=64`), `400` Val (`L=64`), `500` `test_L64` (`L=64` ID), `500` `test_L128` (`L=128` OOD), `500` `test_L256` (`L=256` OOD), `500` `test_L512` (`L=512` OOD). All models train strictly on `L=64`.

## 5 Param-Matched Models (`non_emb in [95,000, 105,000]`, ZERO `pos_emb`)

All models use `D_MODEL = 64`, `N_HEAD = 4`, `D_HEAD = 16`, `2` layers, `emb(99, 64)` (`6,336` emb, `pos_emb = 0`), `ln_f`, `readout(64, 32)`:
1. **`8a-CausalTF-RoPE`** (`non_emb = 101,152`): 2 causal RoPE Transformer blocks + SwiGLU FFN (`ff = 171`).
2. **`8a-Mamba2-SSD`** (`non_emb = 100,776`): 2 selective scalar-identity diagonal SSM blocks (`d_state = 16`, `Conv1d(k=4)`, `ff = 217`).
3. **`8a-DeltaProduct`** (`non_emb = 100,792`): 2 multi-head `n_h = 2` Householder reflection blocks (`ff = 184`).
4. **`8a-IMM-PureStable`** (`non_emb = 100,856`): 2 contractive `StableOperatorBank` (`d_sigma = 32`, `n_ops = 12`, `s_init = 2.0`) + causal `GRUCell` (`h_dim = 32`) + FFN (`ff = 175`).
5. **`8a-IMM-HybridKV`** (`non_emb = 100,858`): `StableOperatorBank` (`d_sigma = 32`, `n_ops = 12`, `h_dim = 32`) + `M_kv = 16`-slot Differentiable Gate-Written KV Tape (`d_kv = 32`, causal 2-token context `h_in_t = cat([x_t, x_{t-1}])` write gate `g_t = sigmoid(W_g(h_in_t))`, soft circular pointer, causal scaled dot-product readout) + FFN (`ff = 78`).

## Training & Pre-Registered Pool Protocol

- **Optimizer:** `AdamW(lr=0.002, weight_decay=0.001)`, `2`-epoch linear warmup + cosine decay to `lr_min=0.0002`, `epochs=26`, `batch_size=256` (`eval_batch_size=64`), `grad_clip=1.0`, `gate_l1=0.0`, best checkpoint selected strictly on `val` (`L=64`) NLL.
- **Pool:** `10` pooled seeds `51–60` + blind seed `8` + repeat seed `51` (`repeat_tol = 1e-4`), `max_workers = 4` spawn on GPU 0.
- **Statistical Tests:** Exact two-sided paired Wilcoxon signed-rank tests (`n = 10`, seeds `51–60`) comparing `8a-IMM-HybridKV` vs all 4 rivals on Acc, ExactSeq Acc, and NLL across `L in {64, 128, 256, 512}`.

## Seed `209` Plumbing Gate Check (PASSED)

- `unit_tests = 4/4 OK`, `future_peek_max = 0.0` across all 5 models (both perturbation & autograd gradient checks), `IMM max_eig_mag <= 0.9080 <= 1.0 + 1e-5`.
- `peak_vram_mib = 658.03 MiB`, `wall_clock_s = 1034.93 s`.
- Seed `209` Preview (`L=64 / L=128 / L=256 / L=512` Acc, `prefill_ms_per_batch_L512` at `B=64`):
  - `8a-CausalTF-RoPE`: `0.9990 / 0.9000 / 0.3950 / 0.1020`, prefill `12.25 ms`
  - `8a-Mamba2-SSD`: `0.9715 / 0.9615 / 0.9090 / 0.7415`, prefill `3.97 ms`
  - `8a-DeltaProduct`: `0.9950 / 0.9960 / 0.9975 / 0.9985`, prefill `17.88 ms`
  - `8a-IMM-PureStable`: `0.1740 / 0.1665 / 0.1385 / 0.1205`, prefill `116.65 ms`
  - `8a-IMM-HybridKV`: `1.0000 / 1.0000 / 1.0000 / 1.0000` (`gate_needle = 1.0000`, `gate_filler = 4.05e-5` at `L=512`), prefill `777.56 ms`.
