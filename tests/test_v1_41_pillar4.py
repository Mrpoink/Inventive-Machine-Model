"""CPU-only fast test suite for IMM v1.41 Pillar IV (Tracks D1, D2, D3)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import zlib

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
PYTHON_ROOT = REPO_ROOT / "python"
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

from imm_v1_40_zero_crutch import BOS_ID, VOCAB_SIZE_V140  # noqa: E402
from imm_v1_40_zero_crutch.models_1_40 import build_v140_model  # noqa: E402
from imm_v1_40_zero_crutch.triton_kernels_1_40 import pack_tril_d, unpack_tril_d  # noqa: E402
from imm_v1_41_inhouse import E_EXT_RING_MAX_SLOTS  # noqa: E402
from imm_v1_41_inhouse.ast_zero_crutch_v141 import scan_directory, scan_python_file  # noqa: E402
from imm_v1_41_inhouse.track_d1_bayesian_merge import (  # noqa: E402
    bayesian_merge_l1_states,
    naive_average_l1_states,
    pd_cholesky_floor,
    run_gate_d1,
    verify_pd_cholesky_validity,
)
from imm_v1_41_inhouse.track_d2_fork_ponder import (  # noqa: E402
    LearnedPonderHead,
    StateForkPool,
    build_synthetic_h150m_trunk_state,
    compute_fork_pool_bytes,
    run_gate_d2,
)
from imm_v1_41_inhouse.track_d3_epistemic_sleep_handoff import (  # noqa: E402
    CorruptStatePacketError,
    FLAG_ZLIB,
    MAX_RAW_PACKET_BYTES,
    PACKET_HEADER_STRUCT,
    PACKET_MAGIC,
    PACKET_SCHEMA_VER,
    QuantizedLinearINT4,
    QuantizedLinearINT8,
    SPD8EpistemicHead,
    compute_model_hash,
    compute_roc_auc,
    consolidate_session_state,
    deserialize_imm_state_packet,
    proper_scoring_loss,
    quantize_v140_model,
    run_gate_d3,
    serialize_imm_state_packet,
)


def test_ast_zero_crutch_pillar4_and_tests() -> None:
    """Verify 0 AST crutch violations across track_d1, track_d2, track_d3, and this test file."""
    inhouse_dir = PYTHON_ROOT / "imm_v1_41_inhouse"
    for fname in (
        "track_d1_bayesian_merge.py",
        "track_d2_fork_ponder.py",
        "track_d3_epistemic_sleep_handoff.py",
    ):
        viols = scan_python_file(inhouse_dir / fname)
        assert viols == [], f"AST violations in {fname}: {viols}"

    full_audit = scan_directory(inhouse_dir)
    assert full_audit["passed"] is True
    assert full_audit["violations_count"] == 0

    self_viols = scan_python_file(Path(__file__))
    assert self_viols == [], f"AST violations in test_v1_41_pillar4.py: {self_viols}"


def test_d1_exact_bayesian_merge_math_and_e_ext_dedup() -> None:
    """Verify Lambda_AB = Lambda_A + Lambda_B - Lambda_0, PD Cholesky, orthogonal recovery, and E_ext <= 256."""
    d_dim = 8
    gen = torch.Generator(device="cpu").manual_seed(11)
    q_mat = torch.linalg.qr(torch.randn((d_dim, d_dim), generator=gen, dtype=torch.float32))[0]
    u_a = q_mat[:, 0]
    u_b = q_mat[:, 1]

    lam_0_mat = torch.eye(d_dim, dtype=torch.float32) * 0.5
    l_0_mat = torch.linalg.cholesky(lam_0_mat)
    l_0_vec = pack_tril_d(l_0_mat, d_dim).view(1, 1, 1, 36)
    mu_0 = torch.zeros((1, 1, 1, d_dim), dtype=torch.float32)

    # Branch A learns fact along u_a; Branch B learns orthogonal fact along u_b
    lam_a = lam_0_mat + 50.0 * torch.outer(u_a, u_a)
    eta_a = 50.0 * torch.outer(u_a, u_a) @ (3.0 * u_a)
    mu_a = torch.linalg.solve(lam_a, eta_a).view(1, 1, 1, d_dim)
    l_a_vec = pack_tril_d(torch.linalg.cholesky(lam_a), d_dim).view(1, 1, 1, 36)

    lam_b = lam_0_mat + 50.0 * torch.outer(u_b, u_b)
    eta_b = 50.0 * torch.outer(u_b, u_b) @ (-2.5 * u_b)
    mu_b = torch.linalg.solve(lam_b, eta_b).view(1, 1, 1, d_dim)
    l_b_vec = pack_tril_d(torch.linalg.cholesky(lam_b), d_dim).view(1, 1, 1, 36)

    # Include E_ext duplicates + >256 overflow to test cosine/hash dedup union & M <= 256 cap
    dup_vec = F.normalize(torch.randn((1, 64), generator=gen), p=2, dim=-1)
    emb_0 = torch.cat([dup_vec, torch.randn((150, 64), generator=gen)], dim=0)
    emb_a = torch.cat([dup_vec * 1.0001, torch.randn((150, 64), generator=gen)], dim=0)
    emb_b = torch.randn((150, 64), generator=gen)

    st_0 = {"mu": mu_0, "L": l_0_vec, "e_ext_emb": emb_0, "e_ext_util": torch.ones((151,))}
    st_a = {"mu": mu_a, "L": l_a_vec, "e_ext_emb": emb_a, "e_ext_util": torch.full((151,), 2.0)}
    st_b = {"mu": mu_b, "L": l_b_vec, "e_ext_emb": emb_b, "e_ext_util": torch.full((150,), 1.5)}

    merged = bayesian_merge_l1_states(st_0, [st_a, st_b], lambda_min=1e-4)
    naive = naive_average_l1_states([st_a, st_b])

    # Exact precision check: Lambda_AB == Lambda_A + Lambda_B - Lambda_0
    l_merged_mat = unpack_tril_d(merged["L"], d_dim, apply_softplus_diag=False)[0, 0, 0]
    lam_merged = l_merged_mat @ l_merged_mat.T
    lam_expected = lam_a + lam_b - lam_0_mat
    assert torch.allclose(lam_merged, lam_expected, atol=1e-4, rtol=1e-4)

    # Orthogonal fact recovery vs naive averaging halving degradation
    mu_m = merged["mu"][0, 0, 0]
    mu_n = naive["mu"][0, 0, 0]
    assert abs(float(torch.dot(mu_m, u_a).item()) - float(torch.dot(mu_a[0, 0, 0], u_a).item())) < 1e-3
    assert abs(float(torch.dot(mu_m, u_b).item()) - float(torch.dot(mu_b[0, 0, 0], u_b).item())) < 1e-3
    assert abs(float(torch.dot(mu_n, u_a).item())) < 0.55 * abs(float(torch.dot(mu_a[0, 0, 0], u_a).item()))

    # 100% PD Cholesky validity (including adversarial non-PD difference test)
    pd_res = verify_pd_cholesky_validity(merged)
    assert pd_res["pd_validity_rate"] == 1.0
    bad_sym = torch.diag(torch.tensor([-2.0, -0.5, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0]))
    lam_pd, l_pd = pd_cholesky_floor(bad_sym, lambda_min=1e-4)
    assert bool((torch.linalg.eigvalsh(lam_pd) >= 1e-4 - 1e-6).all())
    assert torch.isfinite(l_pd).all()

    # Bounded E_ext cap M <= 256
    assert int(merged["e_ext_emb"].shape[0]) <= E_EXT_RING_MAX_SLOTS


def test_d2_state_fork_pool_h150m_budget_and_learned_ponder() -> None:
    """Verify StateForkPool 0.0 parent diff, H_150M B=16 <= 45 MiB, and differentiable ACT ponder."""
    budget = compute_fork_pool_bytes("H_150M", n_branches=16, cow_e_ext=True)
    assert budget["total_mib"] <= 45.0

    trunk_h150m = build_synthetic_h150m_trunk_state(device="cpu")
    pool = StateForkPool(reuse_buffers=True)

    conv_snap = trunk_h150m["conv_ring"].clone()
    l0_snap = trunk_h150m["layer_states"][0][0].clone()
    l1_snap = trunk_h150m["layer_states"][2][0].clone()

    p_state = pool.clone_state(trunk_h150m, n_branches=16)
    assert float(pool.allocated_bytes()) / float(1024 * 1024) <= 45.0
    p_state["conv_ring"].add_(7.25)
    p_state["layer_states"][0][0].fill_(4.0)
    p_state["layer_states"][2][0][5].fill_(-3.0)
    pool.discard_branches()

    assert float(torch.amax(torch.abs(trunk_h150m["conv_ring"] - conv_snap)).item()) == 0.0
    assert float(torch.amax(torch.abs(trunk_h150m["layer_states"][0][0] - l0_snap)).item()) == 0.0
    assert float(torch.amax(torch.abs(trunk_h150m["layer_states"][2][0] - l1_snap)).item()) == 0.0

    # Atomic commit_branch writes winning branch slice into trunk
    p_state2 = pool.clone_state(trunk_h150m, n_branches=16)
    p_state2["h_last"][9].fill_(2.25)
    committed = pool.commit_branch(9)
    assert float(torch.amax(torch.abs(committed["h_last"] - 2.25)).item()) == 0.0

    # Differentiable LearnedPonderHead (K <= 3, zero hardcoded entropy cutoffs)
    ponder = LearnedPonderHead(d_model=64, max_ticks=3, lambda_ponder=0.05)
    h_ticks = [torch.randn((4, 64), requires_grad=True) for _ in range(3)]
    out = ponder.forward_ticks(h_ticks)
    assert torch.allclose(out["weights"].sum(dim=-1), torch.ones((4,)), atol=1e-5)
    loss = out["h_out"].pow(2).mean() + out["ponder_penalty"]
    loss.backward()
    assert ponder.halt_proj.weight.grad is not None
    assert float(ponder.halt_proj.weight.grad.abs().sum().item()) > 0.0


def test_d3_epistemic_sleep_packet_crc32_and_quant_roundtrip() -> None:
    """Verify SPD8EpistemicHead, 5-cycle sleep, H_150M packet <= 2.5/1.5 MiB, CRC32 flip, INT8/INT4."""
    # 1. SPD8EpistemicHead proper scoring training
    head = SPD8EpistemicHead(h_l1=2, hidden_dim=32)
    opt = torch.optim.AdamW(head.parameters(), lr=2e-2)
    gen = torch.Generator(device="cpu").manual_seed(91)
    n_b, n_booths, d_b = 48, 8, 8
    mu = torch.zeros((n_b, 2, n_booths, d_b))
    diag = torch.ones((n_b, 2, n_booths, d_b))
    diag[:24, :, 0, :] = 4.0  # stored high precision
    diag[24:, :, :, :] = 0.3  # unseen diffuse
    l_vec = torch.cat([diag, torch.zeros((n_b, 2, n_booths, 28))], dim=-1)
    v_obs = torch.zeros((n_b, 2, d_b))
    v_obs[24:] = 3.0 + torch.randn((24, 2, d_b), generator=gen)
    h_ln = torch.randn((n_b, 64), generator=gen) * 0.1
    y = torch.cat([torch.zeros((24,), dtype=torch.long), torch.ones((24,), dtype=torch.long)])
    for _ in range(40):
        opt.zero_grad()
        logits, _ = head(mu, l_vec, v_obs, h_ln)
        loss = proper_scoring_loss(logits, y)
        loss.backward()
        opt.step()
    with torch.no_grad():
        _, probs = head(mu, l_vec, v_obs, h_ln)
        auroc = compute_roc_auc((1.0 - probs[:, 0]).tolist(), [int(v.item()) for v in y])
        assert auroc >= 0.85

    # 2. 5-cycle consolidate_session_state
    model = build_v140_model("XS_250k", device="cpu", vocab_size=VOCAB_SIZE_V140)
    model.eval()
    st = model.encode_prefix(torch.full((1, 4), BOS_ID, dtype=torch.long))
    st["e_ext_emb"] = torch.randn((20, 64), generator=gen)
    st["e_ext_util"] = torch.linspace(0.1, 2.0, 20)
    for cyc in range(5):
        st["conv_ring"].add_(0.5)
        st = consolidate_session_state(st, model=model, n_micro_steps=16, seed=41 + cyc)
        assert float(torch.amax(torch.abs(st["conv_ring"])).item()) == 0.0
    assert int(st["e_ext_emb"].shape[0]) < 20
    assert verify_pd_cholesky_validity(st)["pd_validity_rate"] == 1.0

    # 3. H_150M IMMStatePacket raw/packed byte cap + deterministic CRC32 rejection
    m_hash = compute_model_hash(model)
    h150m_st = build_synthetic_h150m_trunk_state(device="cpu", e_ext_slots=E_EXT_RING_MAX_SLOTS)
    h150m_st["e_ext_emb"] = torch.randn(h150m_st["e_ext_emb"].shape, generator=gen).to(dtype=torch.bfloat16)
    pkt, stats = serialize_imm_state_packet(h150m_st, model_hash=m_hash)
    assert stats["raw_payload_bytes"] <= int(2.5 * 1024 * 1024)
    assert stats["packed_packet_bytes"] <= int(1.5 * 1024 * 1024)

    restored = deserialize_imm_state_packet(pkt, expected_model_hash=m_hash, device="cpu")
    assert restored["tier_name"] == "H_150M"
    assert verify_pd_cholesky_validity(restored)["pd_validity_rate"] == 1.0

    for flip_pos in (0, 12, 45, len(pkt) // 2, len(pkt) - 1):
        bad = bytearray(pkt)
        bad[flip_pos] ^= 0x01
        raised = False
        try:
            deserialize_imm_state_packet(bytes(bad), expected_model_hash=m_hash, device="cpu")
        except CorruptStatePacketError:
            raised = True
        assert raised, f"Expected CorruptStatePacketError at bitflip byte {flip_pos}"

    def _pack_for_security_test(raw_payload: bytes) -> bytes:
        comp = zlib.compress(raw_payload, level=6)
        hdr_no_crc = struct.pack(
            "<4sHH32sI",
            PACKET_MAGIC,
            PACKET_SCHEMA_VER,
            FLAG_ZLIB,
            m_hash,
            len(comp),
        )
        crc = zlib.crc32(hdr_no_crc + comp) & 0xFFFFFFFF
        return PACKET_HEADER_STRUCT.pack(
            PACKET_MAGIC,
            PACKET_SCHEMA_VER,
            FLAG_ZLIB,
            m_hash,
            len(comp),
            crc,
        ) + comp

    # 3b. Zip-bomb rejection (valid CRC32, valid header, exceeds MAX_RAW_PACKET_BYTES)
    bomb_pkt = _pack_for_security_test(b"\x00" * (MAX_RAW_PACKET_BYTES + 1024))
    assert len(bomb_pkt) < 64 * 1024
    bomb_rejected = False
    try:
        deserialize_imm_state_packet(bomb_pkt, expected_model_hash=m_hash, device="cpu")
    except CorruptStatePacketError:
        bomb_rejected = True
    assert bomb_rejected, "Zip-bomb packet must raise CorruptStatePacketError"

    # 3c. Crafted manifest attack rejection (valid CRC32, malicious manifest entries)
    crafted_manifests = [
        # Negative tensor dimension
        {
            "n_layers": 1,
            "batch_size": 1,
            "step_count": 0,
            "l1_indices": [0],
            "tensors": [
                {"name": "h0", "shape": [-1, 4], "dtype": "float32", "nbytes": 16, "q_mode": "raw"}
            ],
        },
        # Non-whitelisted dtype
        {
            "n_layers": 1,
            "batch_size": 1,
            "step_count": 0,
            "l1_indices": [0],
            "tensors": [
                {"name": "h0", "shape": [2, 2], "dtype": "complex128", "nbytes": 64, "q_mode": "raw"}
            ],
        },
        # Declared nbytes mismatch vs shape * itemsize
        {
            "n_layers": 1,
            "batch_size": 1,
            "step_count": 0,
            "l1_indices": [0],
            "tensors": [
                {"name": "h0", "shape": [2, 2], "dtype": "float32", "nbytes": 8, "q_mode": "raw"}
            ],
        },
        # Missing required state_T tensors despite valid metadata
        {
            "n_layers": 1,
            "batch_size": 1,
            "step_count": 0,
            "l1_indices": [0],
            "tensors": [],
        },
    ]
    for idx_case, bad_manifest in enumerate(crafted_manifests):
        m_bytes = json.dumps(bad_manifest).encode("utf-8")
        crafted_pkt = _pack_for_security_test(struct.pack("<I", len(m_bytes)) + m_bytes + (b"\x00" * 64))
        crafted_rejected = False
        try:
            deserialize_imm_state_packet(crafted_pkt, expected_model_hash=m_hash, device="cpu")
        except CorruptStatePacketError:
            crafted_rejected = True
        assert crafted_rejected, f"Crafted manifest case {idx_case} must raise CorruptStatePacketError"

    # 4. INT8 & INT4 (group-128) linear round-trip + model quantization
    lin = torch.nn.Linear(256, 128)
    x_in = torch.randn((4, 256), generator=gen)
    y_ref = lin(x_in)
    y_i8 = QuantizedLinearINT8(lin)(x_in)
    y_i4 = QuantizedLinearINT4(lin, group_size=128)(x_in)
    assert float((y_ref - y_i8).abs().mean().item()) < 0.02
    assert float((y_ref - y_i4).abs().mean().item()) < 0.08
    q_m8 = quantize_v140_model(model, mode="int8")
    q_m4 = quantize_v140_model(model, mode="int4", group_size=32, calib_tokens=torch.full((2, 16), BOS_ID, dtype=torch.long))
    assert isinstance(q_m8.layers[0].in_proj, QuantizedLinearINT8)
    assert isinstance(q_m4.layers[0].ff1, QuantizedLinearINT4)
    assert isinstance(q_m4.layers[0].in_proj, QuantizedLinearINT8)


def test_smoke_gate_runners_and_signed_receipts(tmp_path: Path | None = None) -> None:
    """Verify Gate G-D1, G-D2, G-D3 smoke CLI entrypoints pass and emit signed receipts."""
    if tmp_path is None:
        with tempfile.TemporaryDirectory() as td:
            test_smoke_gate_runners_and_signed_receipts(Path(td))
        return

    r1 = run_gate_d1(tier="XS_250k", out_dir=str(tmp_path / "d1"), device="cpu", doc_tokens=256, smoke=True)
    assert r1["signed_by_model"] == "Gemini 4 Flash"
    assert r1["criteria"]["pd_cholesky_validity_rate"] == 1.0
    assert r1["criteria"]["min_retention_ratio"] >= 0.90
    assert r1["criteria"]["min_pp_gain_vs_naive"] > 0.0
    assert r1["criteria"]["speedup_2doc_x"] > 1.0
    assert r1["criteria"]["speedup_4doc_x"] > 1.0
    r1_disk = json.loads((tmp_path / "d1" / "gate_g_d1_receipt.json").read_text(encoding="utf-8"))
    assert r1_disk["signed_by_model"] == "Gemini 4 Flash"
    assert r1_disk["criteria"]["pd_cholesky_validity_rate"] == 1.0

    r2 = run_gate_d2(tier="XS_250k", out_dir=str(tmp_path / "d2"), device="cpu", smoke=True)
    assert r2["passed"] is True
    assert r2["signed_by_model"] == "Gemini 4 Flash"
    assert json.loads((tmp_path / "d2" / "gate_g_d2_receipt.json").read_text(encoding="utf-8"))["passed"] is True

    r3 = run_gate_d3(tier="XS_250k", out_dir=str(tmp_path / "d3"), device="cpu", smoke=True)
    assert r3["passed"] is True
    assert r3["signed_by_model"] == "Gemini 4 Flash"
    assert json.loads((tmp_path / "d3" / "gate_g_d3_receipt.json").read_text(encoding="utf-8"))["passed"] is True
    tel = json.loads((tmp_path / "d3" / "packet_health_telemetry.json").read_text(encoding="utf-8"))
    assert tel["healthy"] is True
    assert tel["signed_by_model"] == "Gemini 4 Flash"


def main() -> None:
    test_ast_zero_crutch_pillar4_and_tests()
    print("[PASS] test_ast_zero_crutch_pillar4_and_tests")
    test_d1_exact_bayesian_merge_math_and_e_ext_dedup()
    print("[PASS] test_d1_exact_bayesian_merge_math_and_e_ext_dedup")
    test_d2_state_fork_pool_h150m_budget_and_learned_ponder()
    print("[PASS] test_d2_state_fork_pool_h150m_budget_and_learned_ponder")
    test_d3_epistemic_sleep_packet_crc32_and_quant_roundtrip()
    print("[PASS] test_d3_epistemic_sleep_packet_crc32_and_quant_roundtrip")
    with tempfile.TemporaryDirectory() as tmp_dir:
        test_smoke_gate_runners_and_signed_receipts(Path(tmp_dir))
    print("[PASS] test_smoke_gate_runners_and_signed_receipts")
    print("ALL 5 PILLAR IV TESTS PASSED")


if __name__ == "__main__":
    main()
