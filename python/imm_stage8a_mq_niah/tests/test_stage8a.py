"""Unit tests for Stage 8a MQ-NIAH world, models, causality, and determinism."""

from __future__ import annotations

import os
import unittest

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch

from imm_stage8a_mq_niah.models import (
    MODEL_NAMES,
    Stage8aCausalModel,
    assert_param_band,
    build_model,
    seed_torch,
)
from imm_stage8a_mq_niah.world import (
    BOS,
    FILL_START,
    K_DECOY,
    K_Q,
    KEY_START,
    LENGTHS,
    N_FILLERS,
    N_KEYS,
    N_VALS,
    QUERY,
    VAL_START,
    build_mq_niah_bundle,
    world_py_sha256,
)


class TestStage8aWorldAndModels(unittest.TestCase):
    def test_world_determinism_and_structure(self) -> None:
        w_sha = world_py_sha256()
        b1 = build_mq_niah_bundle(
            expected_world_sha=w_sha,
            split_counts={"train": 32, "val": 16, "test_L64": 16, "test_L128": 16, "test_L256": 16, "test_L512": 16},
        )
        b2 = build_mq_niah_bundle(
            expected_world_sha=w_sha,
            split_counts={"train": 32, "val": 16, "test_L64": 16, "test_L128": 16, "test_L256": 16, "test_L512": 16},
        )
        self.assertEqual(b1.world_sha, b2.world_sha)
        self.assertEqual(b1.data_sha, b2.data_sha)

        for L, k in zip(LENGTHS, ("test_L64", "test_L128", "test_L256", "test_L512")):
            sp = b1.splits[k]
            self.assertEqual(tuple(sp.tokens.shape), (16, L))
            self.assertEqual(tuple(sp.query_pos.shape), (16, K_Q))
            self.assertEqual(tuple(sp.targets.shape), (16, K_Q))
            for i in range(16):
                row = sp.tokens[i].tolist()
                self.assertEqual(row[0], BOS)
                prefix = row[1 : L - 2 * K_Q]
                tail = row[L - 2 * K_Q :]
                # Verify query tail structure [QUERY, key_pi] * K_Q
                q_keys = []
                for r in range(K_Q):
                    self.assertEqual(tail[2 * r], QUERY)
                    qk = tail[2 * r + 1]
                    self.assertTrue(KEY_START <= qk < KEY_START + N_KEYS)
                    q_keys.append(qk)
                self.assertEqual(len(set(q_keys)), K_Q)

                # Verify prefix keys & values match and decoy keys never collide with target keys
                prefix_kv = {}
                for pos in range(len(prefix) - 1):
                    if KEY_START <= prefix[pos] < KEY_START + N_KEYS:
                        v = prefix[pos + 1]
                        self.assertTrue(VAL_START <= v < VAL_START + N_VALS)
                        prefix_kv[prefix[pos]] = v - VAL_START
                self.assertEqual(len(prefix_kv), K_Q + K_DECOY)
                for r, qk in enumerate(q_keys):
                    self.assertIn(qk, prefix_kv)
                    self.assertEqual(prefix_kv[qk], int(sp.targets[i, r].item()))

                # Remaining tokens in prefix must be fillers
                n_fill = sum(1 for tok in prefix if FILL_START <= tok < FILL_START + N_FILLERS)
                self.assertEqual(n_fill, len(prefix) - 2 * (K_Q + K_DECOY))

    def test_param_band_and_zero_pos_emb(self) -> None:
        for m_name in MODEL_NAMES:
            seed_torch(209)
            m = build_model(m_name)
            bd = m.param_breakdown()
            assert_param_band(bd, m_name)
            self.assertEqual(bd["pos_emb"], 0)
            for p_name, _ in m.named_parameters():
                self.assertNotIn("pos_emb", p_name)

    def test_zero_future_peek_perturbation_and_autograd(self) -> None:
        b = build_mq_niah_bundle(
            split_counts={"train": 8, "val": 4, "test_L64": 4, "test_L128": 4, "test_L256": 4, "test_L512": 4}
        )
        toks = b.splits["test_L64"].tokens[:4]
        for m_name in MODEL_NAMES:
            seed_torch(17)
            model: Stage8aCausalModel = build_model(m_name)
            model.eval()

            # 1) Finite perturbation future-peek check
            with torch.no_grad():
                xp = toks.clone()
                xp[:, 25] = FILL_START + 5
                y1 = model.forward_all(toks)[:, :25]
                y2 = model.forward_all(xp)[:, :25]
                peek_diff = float((y1 - y2).abs().max().item())
                self.assertEqual(peek_diff, 0.0, msg=f"{m_name} finite future peek={peek_diff}")

            # 2) Explicit autograd gradient future-peek check at multiple t
            for t_probe in (0, 15, 31, 55, 62):
                h0 = model.emb(toks).detach().requires_grad_(True)
                logits = model.forward_from_emb(h0)
                loss_t = logits[:, t_probe, :].sum()
                loss_t.backward()
                assert h0.grad is not None
                future_grad = float(h0.grad[:, t_probe + 1 :, :].abs().max().item())
                self.assertEqual(
                    future_grad,
                    0.0,
                    msg=f"{m_name} autograd future peek at t={t_probe}: {future_grad}",
                )

    def test_imm_spectral_bound_and_hybrid_kv_gate_shape(self) -> None:
        b = build_mq_niah_bundle(
            split_counts={"train": 4, "val": 4, "test_L64": 4, "test_L128": 4, "test_L256": 4, "test_L512": 4}
        )
        for m_name in ("8a-IMM-PureStable", "8a-IMM-HybridKV"):
            seed_torch(42)
            m = build_model(m_name).eval()
            rep = m.imm_spectral_report()
            self.assertLessEqual(rep["max_eig_mag"], 1.0 + 1e-5)
            self.assertLessEqual(rep["max_spectral_norm"], 1.0 + 1e-5)

        m_kv = build_model("8a-IMM-HybridKV").eval()
        logits, gates = m_kv.forward_all(b.splits["test_L128"].tokens, return_gates=True)
        self.assertEqual(tuple(logits.shape), (4, 128, N_VALS))
        self.assertEqual(len(gates), 2)
        for g in gates:
            self.assertEqual(tuple(g.shape), (4, 128))
            self.assertTrue(bool(((g >= 0.0) & (g <= 1.0)).all().item()))


if __name__ == "__main__":
    unittest.main()
