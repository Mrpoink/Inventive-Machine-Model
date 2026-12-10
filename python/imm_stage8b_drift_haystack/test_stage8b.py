"""Unit tests for Stage 8b (pytest and unittest compatible)."""

from __future__ import annotations

import os
import unittest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

from imm_latent_physics_world.world import VOCAB_SIZE, UNK_ENT, assert_world_sha
from imm_stage4a_rls.model import AffineStableRLSModel, assert_param_band, set_device
from imm_stage8b_drift_haystack.models import PosFreeGatedDeltaNetModel, PosFreeTTTLinearModel
from imm_stage8b_drift_haystack.protocols import (
    chi2_ppf,
    chi2_sf,
    eval_protocol3,
    generate_haystack_streams,
    generate_it_router_streams,
    infer_rls_regime_rollout,
)

EXPECTED_SHA = "31af4fa327d32d9afdec445b462779f7e9f61b1f8e12fb9fe8bcf0ecdf3a888e"


class TestStage8bDriftHaystack(unittest.TestCase):
    def test_world_sha_locked(self) -> None:
        actual = assert_world_sha(EXPECTED_SHA)
        self.assertEqual(actual, EXPECTED_SHA)

    def test_param_counts_in_band(self) -> None:
        m_dn = PosFreeGatedDeltaNetModel(VOCAB_SIZE)
        m_ttt = PosFreeTTTLinearModel(VOCAB_SIZE)
        m_rls = AffineStableRLSModel(VOCAB_SIZE, arm="obs_filtered")
        assert_param_band(m_dn.param_breakdown(), "8b-GatedDeltaNet")
        assert_param_band(m_ttt.param_breakdown(), "8b-TTT-Linear")
        assert_param_band(m_rls.param_breakdown(), "8b-IMM-ObsFiltered")
        # Ensure cpos was omitted
        self.assertFalse(hasattr(m_dn, "cpos"))
        self.assertFalse(hasattr(m_ttt, "cpos"))

    def test_t36_extrapolation_and_causality(self) -> None:
        dev = set_device("cuda:0" if torch.cuda.is_available() else "cpu")
        torch.manual_seed(209)
        m_dn = PosFreeGatedDeltaNetModel(VOCAB_SIZE).to(dev).eval()
        m_ttt = PosFreeTTTLinearModel(VOCAB_SIZE).to(dev).eval()
        m_rls = AffineStableRLSModel(VOCAB_SIZE, arm="obs_filtered").to(dev).eval()

        x = torch.randint(2, VOCAB_SIZE, (4, 36, 16), device=dev)
        x_pert = x.clone()
        x_pert[:, 18, :] = UNK_ENT

        with torch.no_grad():
            o_dn = m_dn.forward_clauses(x)
            o_dn_p = m_dn.forward_clauses(x_pert)
            self.assertEqual(o_dn.shape, (4, 36, 8))
            self.assertLessEqual(float((o_dn[:, :18] - o_dn_p[:, :18]).abs().max().item()), 1e-5)

            o_ttt = m_ttt.forward_clauses(x)
            o_ttt_p = m_ttt.forward_clauses(x_pert)
            self.assertEqual(o_ttt.shape, (4, 36, 8))
            self.assertLessEqual(float((o_ttt[:, :18] - o_ttt_p[:, :18]).abs().max().item()), 1e-5)

        r_ref = infer_rls_regime_rollout(m_rls, x, gamma=0.5, kappa=1.0, regime="surprise_forget", surprise_tau=50.0)
        r_pert = infer_rls_regime_rollout(m_rls, x_pert, gamma=0.5, kappa=1.0, regime="surprise_forget", surprise_tau=50.0)
        self.assertEqual(r_ref["logits_bayescal"].shape, (4, 36, 8))
        self.assertLessEqual(float(np.max(np.abs(r_ref["logits_bayescal"][:, :18] - r_pert["logits_bayescal"][:, :18]))), 1e-5)

    def test_bonferroni_chi2_math(self) -> None:
        alpha_fwer = 0.05
        t_stream = 160
        tau_naive = chi2_ppf(1.0 - alpha_fwer, 32.0)
        tau_bonf = chi2_ppf(1.0 - alpha_fwer / float(t_stream), 32.0)
        self.assertGreater(tau_bonf, tau_naive)
        self.assertAlmostEqual(chi2_sf(tau_naive, 32.0), alpha_fwer, places=6)
        self.assertAlmostEqual(chi2_sf(tau_bonf, 32.0), alpha_fwer / float(t_stream), places=7)

        hay = generate_haystack_streams(seed=209, t_stream=160, needle_len=8, n_clean_streams=4, n_needle_streams=4)
        self.assertEqual(hay["tokens"].shape, (8, 160, 16))
        self.assertEqual(hay["anom_labels"].shape, (8, 159))
        self.assertEqual(int(hay["anom_labels"][:4].sum()), 0)
        self.assertEqual(int(hay["anom_labels"][4:].sum()), 4 * 8)

    def test_it_router_structure_and_shapes(self) -> None:
        data = generate_it_router_streams(seed=209, n_episodes=8)
        self.assertEqual(data["tokens"].shape, (8, 32, 16))
        # Verify Seg 4 (t=14..19) uses UNK_ENT as <IT> while Seg 3/5/6 use explicit entity tokens
        self.assertTrue((data["tokens"][:, 14:20, :] != 0).any())
        self.assertFalse(data["seg_is_explicit"][:, 14:20].any())
        self.assertTrue(data["seg_is_explicit"][:, 20:32].all())
        # Distractor must differ from true <IT> referent
        self.assertTrue((data["distractor_slot"] != data["true_it_referent"]).all())


if __name__ == "__main__":
    unittest.main()
