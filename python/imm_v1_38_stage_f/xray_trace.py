"""Fast Single-Prompt CPU X-Ray Tracer for IMM-PureLM & Friday Dashboard."""

from __future__ import annotations

import argparse
import json
import re
import time
from typing import Any

import torch
import torch.nn.functional as F

from imm_v1_36_scaling.models_1_36 import K_CAB, K_STAGES, enforce_strict_fp32
from imm_v1_38_precursor.models_1_38 import _fp64_tied_logits
from imm_v1_38_stage_f import SCHEMA_XRAY_TRACE, SIGNED_BY_MODEL
from imm_v1_38_stage_f.tomography_core import (
    LoadedCheckpoint,
    TomographyConfig,
    XRAY_ALLOWED_CHECKPOINTS,
    decode_booth_vocabulary,
    instrumented_forward,
    load_imm_purelm_checkpoint,
    run_zero_grad_verified,
)

_PY_KW_RE = re.compile(r"\b(def|class|return|for|while|if|elif|else|import|from|in|and|or|not|True|False|None)\b|[=+\-*/:()\[\]{}]")
_CORR_RE = re.compile(r"\b(actually|correction|updated|instead|moved|changed|now)\b", re.IGNORECASE)
_STOP_RE = re.compile(r"^(<BOS>|<EOS>|<PAD>|the|a|an|is|are|was|were|in|on|at|to|of|and|or|[.,!?;:\s]+)$", re.IGNORECASE)


def _classify_token_role(tok_text: str, prev_context: str) -> str:
    s = tok_text.strip()
    if not s or _STOP_RE.match(s):
        return "stopword_punct"
    if _CORR_RE.search(prev_context[-48:] + tok_text):
        return "fact_correction"
    if _PY_KW_RE.search(s):
        return "python_kw_op"
    if s[0].isupper() or s.isdigit():
        return "entity_def"
    return "distractor"


def _compute_xray_trace_inner(
    lc: LoadedCheckpoint,
    prompt: str,
    cfg: TomographyConfig,
    max_tokens: int,
    compare_intact: bool,
) -> dict[str, Any]:
    ids = lc.tokenizer.encode(prompt, add_bos=True)[: int(max_tokens)]
    if not ids:
        ids = [lc.tokenizer.bos_id]
    xb = torch.tensor([ids], dtype=torch.long)

    logits, trace = instrumented_forward(lc.model, xb, cfg)
    probs = F.softmax(logits[0, -1, :].to(torch.float64), dim=-1)
    log_probs = F.log_softmax(logits[0, -1, :].to(torch.float64), dim=-1)

    if compare_intact and cfg.mode != "intact":
        lg_intact, _ = instrumented_forward(
            lc.model, xb, TomographyConfig(mode="intact", record_per_token_cabinet=False)
        )
        probs_intact = F.softmax(lg_intact[0, -1, :].to(torch.float64), dim=-1)
    else:
        probs_intact = probs

    top_vals, top_idxs = torch.topk(probs, k=10, dim=-1)
    top_next_tokens = []
    for k_i in range(10):
        tid = int(top_idxs[k_i].item())
        p_val = float(top_vals[k_i].item())
        lp_val = float(log_probs[tid].item())
        dp_val = float(p_val - float(probs_intact[tid].item())) if cfg.mode != "intact" else 0.0
        top_next_tokens.append(
            {
                "token": lc.tokenizer.id_to_token(tid),
                "prob": p_val,
                "logprob": lp_val,
                "delta_prob_vs_intact": dp_val,
            }
        )

    tel = trace["telemetry"]
    wg = tel["write_gate"][0].mean(dim=0).cpu().tolist()
    maha = tel["innovation_mahalanobis_sq"][0].mean(dim=0).cpu().tolist()
    dlog = tel["delta_logdet_lambda"][0].mean(dim=0).cpu().tolist()
    vip = tel["vip_repulsion"][0].mean(dim=0).cpu().tolist()

    tokens_out: list[dict[str, Any]] = []
    prev_ctx = ""
    for idx, tid in enumerate(ids):
        t_text = lc.tokenizer.id_to_token(int(tid))
        role = _classify_token_role(t_text, prev_ctx)
        prev_ctx += t_text
        tokens_out.append(
            {
                "idx": int(idx),
                "text": t_text,
                "role": role,
                "write_gate": float(wg[idx]),
                "innovation_sq": float(maha[idx]),
                "delta_logdet": float(dlog[idx]),
                "vip_repulsion": float(vip[idx]),
            }
        )

    # Layer logit lens
    hl = trace["head_logits"]
    p_final = F.softmax(logits[0, -1, :].to(torch.float64), dim=-1)
    log_p_final = F.log_softmax(logits[0, -1, :].to(torch.float64), dim=-1)
    l0_n = float(torch.linalg.vector_norm(hl["logits_l0"][0, -1, :].to(torch.float64)).item())
    l1_n = float(torch.linalg.vector_norm(hl["logits_l1"][0, -1, :].to(torch.float64)).item())
    ffn_n = float(torch.linalg.vector_norm(hl["logits_ffn"][0, -1, :].to(torch.float64)).item())
    tot_n = l0_n + l1_n + ffn_n + 1e-12
    l0_top_id = int(torch.topk(hl["logits_l0"][0, -1, :], k=1).indices[0].item())
    l1_top_id = int(torch.topk(hl["logits_l1"][0, -1, :], k=1).indices[0].item())

    layer_logit_lens: list[dict[str, Any]] = []
    for pl in trace["per_layer"]:
        resid_lg = _fp64_tied_logits(
            pl["resid_out"][:, -1, :], lc.model.emb.weight, lc.model.lm_scale
        )[0]
        log_p_r = F.log_softmax(resid_lg.to(torch.float64), dim=-1)
        kl_val = float((p_final * (log_p_final - log_p_r)).sum().item())
        resid_top_id = int(torch.topk(resid_lg, k=1).indices[0].item())
        layer_logit_lens.append(
            {
                "layer": int(pl["layer"]),
                "kl_to_final": kl_val,
                "l0_share": float(l0_n / tot_n),
                "l1_share": float(l1_n / tot_n),
                "ffn_share": float(ffn_n / tot_n),
                "top_resid_tok": lc.tokenizer.id_to_token(resid_top_id),
                "top_l0_tok": lc.tokenizer.id_to_token(l0_top_id),
                "top_l1_tok": lc.tokenizer.id_to_token(l1_top_id),
            }
        )

    # Cabinets [layer 0, head 0..H-1, booth 0..7]
    decoded_heads = decode_booth_vocabulary(lc.model, lc.tokenizer, tel["el_T"], top_k=5)
    occ_T = tel["occ_T"][0].cpu().tolist()  # [H, 8]
    sig_T = tel["Sigma_T"][0].to(torch.float64)  # [H, 8, 8]
    tr_sig_T = torch.diagonal(sig_T, dim1=-2, dim2=-1).sum(dim=-1).cpu().tolist()  # [H]

    cabinets: list[dict[str, Any]] = []
    for h_i, h_dec in enumerate(decoded_heads):
        sig_h = sig_T[h_i]
        d_diag = torch.diagonal(sig_h)
        d_sqrt = torch.sqrt(torch.where(d_diag > 1e-12, d_diag, sig_h.new_full((), 1e-12)))
        corr_h = (sig_h / (d_sqrt.unsqueeze(-1) * d_sqrt.unsqueeze(-2) + 1e-12)).cpu().numpy()
        # Ensure exact unit diagonal for clean JSON visualization
        for k_d in range(K_STAGES):
            corr_h[k_d, k_d] = 1.0
        corr_list = [[round(float(v), 5) for v in row] for row in corr_h.tolist()]

        booths_out = []
        for b_i in range(K_CAB):
            toks_b = [
                {"token": t_info["token"], "score": float(t_info["score"])}
                for t_info in h_dec["booths"][b_i]["top_tokens"]
            ]
            booths_out.append(
                {
                    "booth": int(b_i),
                    "occupancy": float(occ_T[h_i][b_i]),
                    "trace_sigma": float(tr_sig_T[h_i]),
                    "top_tokens": toks_b,
                    "corr_8x8": corr_list,
                }
            )
        cabinets.append({"layer": 0, "head": int(h_i), "booths": booths_out})

    return {
        "tokens": tokens_out,
        "top_next_tokens": top_next_tokens,
        "layer_logit_lens": layer_logit_lens,
        "cabinets": cabinets,
    }


def run_xray_trace(
    *,
    checkpoint_id: str = "stage_e_M_1M",
    prompt: str,
    mode: str = "intact",
    mute_layer: int = 0,
    mute_head: int = 0,
    mute_booth: int = 0,
    ablate_band: str | None = None,
    max_tokens: int = 96,
    compare_intact: bool = False,
    loaded_ckpt: LoadedCheckpoint | None = None,
) -> dict[str, Any]:
    """Run fast single-prompt CPU white-box trace with strict allowlist & zero-grad verification."""
    enforce_strict_fp32()
    if checkpoint_id not in XRAY_ALLOWED_CHECKPOINTS:
        raise ValueError(
            f"checkpoint_id={checkpoint_id!r} not in xray allowlist {XRAY_ALLOWED_CHECKPOINTS}"
        )
    t0 = time.perf_counter()
    lc = loaded_ckpt if loaded_ckpt is not None else load_imm_purelm_checkpoint(checkpoint_id)
    cfg = TomographyConfig(
        mode=str(mode),
        mute_layer=int(mute_layer),
        mute_head=int(mute_head),
        mute_booth=int(mute_booth),
        ablate_band=ablate_band,
        bypass_wy=(str(mode) == "bypass_wy"),
        record_per_token_cabinet=False,
    )
    payload_body, zg_info = run_zero_grad_verified(
        lc.model,
        _compute_xray_trace_inner,
        lc,
        str(prompt),
        cfg,
        int(max_tokens),
        bool(compare_intact or (str(mode) != "intact")),
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "schema": SCHEMA_XRAY_TRACE,
        "checkpoint_id": str(checkpoint_id),
        "mode": str(mode),
        "zero_grad_enforced": bool(zg_info["zero_grad_enforced"]),
        "elapsed_ms": round(float(elapsed_ms), 2),
        **payload_body,
        "signed_by_model": SIGNED_BY_MODEL,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="IMM v1.38 Stage F Single-Prompt CPU X-Ray Tracer")
    parser.add_argument("--checkpoint-id", default="stage_e_M_1M", choices=list(XRAY_ALLOWED_CHECKPOINTS))
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--mode", default="intact")
    parser.add_argument("--mute-layer", type=int, default=0)
    parser.add_argument("--mute-head", type=int, default=0)
    parser.add_argument("--mute-booth", type=int, default=0)
    parser.add_argument("--ablate-band", default=None, choices=["low", "mid", "high"])
    parser.add_argument("--max-tokens", type=int, default=96)
    parser.add_argument("--compare-intact", action="store_true")
    args = parser.parse_args(argv)

    out = run_xray_trace(
        checkpoint_id=str(args.checkpoint_id),
        prompt=str(args.prompt),
        mode=str(args.mode),
        mute_layer=int(args.mute_layer),
        mute_head=int(args.mute_head),
        mute_booth=int(args.mute_booth),
        ablate_band=args.ablate_band,
        max_tokens=int(args.max_tokens),
        compare_intact=bool(args.compare_intact),
    )
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
