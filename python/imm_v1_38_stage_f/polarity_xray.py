"""Fast (< 3s) Single-Request CPU Polarity X-Ray & Cabinet Matrix CLI for IMM-PureLM."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from imm_v1_36_scaling.models_1_36 import D_STATE, K_CAB, K_STAGES, enforce_strict_fp32
from imm_v1_38_precursor.models_1_38 import _fp64_tied_logits
from imm_v1_38_stage_f import SCHEMA_POLARITY_XRAY, SIGNED_BY_MODEL
from imm_v1_38_stage_f.stage_f2_deep_geometry import (
    DEFAULT_F2_OUT_DIR,
    _cosine_np,
    _extract_depth_stage_vectors,
    _fit_ridge_map,
    _load_domain_split_sequences,
)
from imm_v1_38_stage_f.tomography_core import (
    LoadedCheckpoint,
    TomographyConfig,
    instrumented_forward,
    load_imm_purelm_checkpoint,
    run_zero_grad_verified,
)

POLARITY_XRAY_ALLOWED_CHECKPOINTS: tuple[str, ...] = (
    "stage_e_XL_10M_200M_s101",
    "stage_e_XL_10M_200M_s102",
    "stage_e_XL_10M_200M_s103",
    "stage_e_M_1M",
    "stage_e_XL_10M_50M",
    "stage_e_XL_10M_100M",
)


def _safe_pca_2d(vecs: np.ndarray) -> np.ndarray:
    """Deterministic 2D SVD projection safe for any M >= 1 and D >= 2."""
    m, d = vecs.shape
    centered = vecs - vecs.mean(axis=0, keepdims=True)
    if m == 0:
        return np.zeros((0, 2), dtype=np.float64)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    coords = np.zeros((m, 2), dtype=np.float64)
    n_comp = min(2, vt.shape[0])
    for r in range(n_comp):
        comp = vt[r].copy()
        idx_max = int(np.argmax(np.abs(comp)))
        if comp[idx_max] < 0.0:
            comp = -comp
        coords[:, r] = centered @ comp
    return coords


def _parse_pairs_payload(raw_json: str) -> list[tuple[str, str]]:
    if not isinstance(raw_json, str) or "\x00" in raw_json:
        raise ValueError("--pairs-json must be a valid string without NUL bytes")
    parsed = json.loads(raw_json)
    if not isinstance(parsed, list) or not (1 <= len(parsed) <= 12):
        raise ValueError("--pairs-json must be a JSON list with 1..12 pairs")
    out: list[tuple[str, str]] = []
    for item in parsed:
        if isinstance(item, dict):
            raw_p = item.get("pos")
            raw_n = item.get("neg")
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            raw_p = item[0]
            raw_n = item[1]
        else:
            raise ValueError(f"Invalid pair entry: {item!r}")
        if not isinstance(raw_p, str) or not isinstance(raw_n, str):
            raise ValueError(f"pos and neg must be strings in pair entry: {item!r}")
        if "\x00" in raw_p or "\x00" in raw_n:
            raise ValueError("NUL byte not allowed in pair terms")
        if len(raw_p) > 48 or len(raw_n) > 48:
            raise ValueError("Pair term exceeds 48 characters")
        p = raw_p.strip()
        n = raw_n.strip()
        if not p or not n:
            raise ValueError(f"Empty pos/neg string in pair entry: {item!r}")
        out.append((p, n))
    return out


def _load_cached_cabinet_matrix(
    checkpoint_id: str,
    summary_dir: Path,
) -> list[dict[str, Any]] | None:
    """Load precomputed All-Layer Booth Cabinet Matrix if available (zero disk mutation)."""
    ckpt_file = summary_dir / f"{checkpoint_id}.json"
    if ckpt_file.exists():
        try:
            data = json.loads(ckpt_file.read_text(encoding="utf-8"))
            cm = data.get("f10", {}).get("cabinet_matrix")
            if isinstance(cm, list) and cm:
                return cm
        except Exception:
            pass
    sum_file = summary_dir / "stage_f2_summary.json"
    if sum_file.exists():
        try:
            data = json.loads(sum_file.read_text(encoding="utf-8"))
            cm = data.get("checkpoints", {}).get(checkpoint_id, {}).get("f10", {}).get("cabinet_matrix")
            if isinstance(cm, list) and cm:
                return cm
        except Exception:
            pass
    return None


def _fast_cabinet_matrix_fallback(lc: LoadedCheckpoint) -> list[dict[str, Any]]:
    """Fast (< 0.8s) on-the-fly fallback Cabinet Matrix with disjoint Tuned Booth Lens."""
    xb_fit = _load_domain_split_sequences(lc, "val.bin", 4, 24, offset_frac=0.05)
    stages_tr, h_fin_tr, _ = _extract_depth_stage_vectors(lc, xb_fit[:2])
    valid_tr = (xb_fit[:2] != lc.tokenizer.pad_id).cpu().numpy().ravel()
    y_tr = h_fin_tr.cpu().to(torch.float64).numpy().reshape(-1, int(lc.model.d_model))[valid_tr]

    dom_files = [("Web", "test_web_edu.bin"), ("Code", "test_code.bin"), ("Math", "test_math.bin"), ("Chat", "test_chat.bin")]
    xb_dom = torch.cat([_load_domain_split_sequences(lc, fn, 1, 24, offset_frac=0.1) for _, fn in dom_files], dim=0)
    _, tr_dom = instrumented_forward(
        lc.model, xb_dom, TomographyConfig(mode="intact", record_per_token_cabinet=False, compute_organ_logits=False, skip_logits=True)
    )

    emb_w64 = lc.model.emb.weight.to(dtype=torch.float64)
    lm_scale = float(lc.model.lm_scale)
    l1_scale = float(lc.model.l1_scale)
    cabinet_matrix: list[dict[str, Any]] = []

    for li, l1_layer in enumerate(lc.model.layers):
        x_st = stages_tr[f"layers.{li}_lie_booth"].cpu().to(torch.float64).numpy().reshape(-1, int(lc.model.d_model))[valid_tr]
        w_t, b_t = _fit_ridge_map(x_st, y_tr)
        w_torch = torch.from_numpy(w_t).to(dtype=torch.float64)
        b_torch = torch.from_numpy(b_t).to(dtype=torch.float64)

        tel = tr_dom["per_layer"][li]["telemetry"]
        rw = tel["r_write"].cpu().numpy()
        el_T = tel["el_T"].mean(dim=0)
        sig_T = tel["Sigma_T"].mean(dim=0).to(torch.float64)
        w_xv = l1_layer.w_xattn_v.to(dtype=torch.float64)
        rms_w = l1_layer.rms_lie_out.weight.to(dtype=torch.float64)
        rms_eps = float(l1_layer.rms_lie_out.eps)
        w_out_lie = l1_layer.out_proj_lie.weight.to(dtype=torch.float64)

        for hi in range(int(l1_layer.h_cab)):
            argmax_b = np.argmax(rw[:, hi], axis=-1).ravel()
            counts = np.bincount(argmax_b, minlength=K_CAB).astype(np.float64)
            freq_hard = counts / max(1.0, float(counts.sum()))
            p_ent = np.clip(freq_hard, 1e-12, 1.0)
            norm_ent = float(-np.sum(p_ent * np.log(p_ent)) / math.log(float(K_CAB)))
            sb = int(np.argmax(freq_hard))

            mu_h = el_T[hi].to(dtype=torch.float64)
            v_state_h = torch.einsum("dk,bk->bd", w_xv[hi], mu_h)
            scale = torch.rsqrt((v_state_h * v_state_h).mean(dim=-1, keepdim=True) + rms_eps)
            v_norm_h = v_state_h * scale * rms_w[hi].unsqueeze(0)
            w_slice = w_out_lie[:, hi * D_STATE : (hi + 1) * D_STATE]
            proj_d = F.linear(v_norm_h, w_slice).to(dtype=lc.model.emb.weight.dtype)
            h_ln = (l1_scale * lc.model.ln_out(proj_d)).to(dtype=torch.float64)
            lg_raw = F.linear(h_ln, emb_w64) * lm_scale
            lg_tun = F.linear(h_ln @ w_torch + b_torch, emb_w64) * lm_scale
            _, idx_raw = torch.topk(lg_raw, k=10, dim=-1)
            _, idx_tun = torch.topk(lg_tun, k=10, dim=-1)

            lam_h = torch.linalg.inv(0.5 * (sig_T[hi] + sig_T[hi].T) + 1e-8 * torch.eye(K_STAGES, dtype=torch.float64))
            lam_eigs = sorted([float(v) for v in torch.linalg.eigvalsh(lam_h).tolist()], reverse=True)
            tr_sig_h = float(torch.trace(sig_T[hi]).item())

            booths = [
                {
                    "booth": int(bi),
                    "routing_share": float(freq_hard[bi]),
                    "is_sink": bool(bi == sb),
                    "trace_sigma": tr_sig_h,
                    "lambda_eigs": [round(x, 4) for x in lam_eigs],
                    "raw_tokens": [lc.tokenizer.id_to_token(int(idx_raw[bi, k].item())) for k in range(10)],
                    "tuned_tokens": [lc.tokenizer.id_to_token(int(idx_tun[bi, k].item())) for k in range(10)],
                }
                for bi in range(K_CAB)
            ]
            cabinet_matrix.append(
                {
                    "layer": int(li),
                    "head": int(hi),
                    "stage": f"layers.{li}",
                    "sink_booth": int(sb),
                    "sink_share": float(freq_hard[sb]),
                    "routing_entropy": norm_ent,
                    "booths": booths,
                }
            )
    return cabinet_matrix


def _format_cabinet_matrix_schema(raw_cm: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize cabinet_matrix entries to exact polarity_xray_v1 schema."""
    formatted: list[dict[str, Any]] = []
    for row in raw_cm:
        booths_out = [
            {
                "booth": int(b["booth"]),
                "routing_share": float(b["routing_share"]),
                "is_sink": bool(b["is_sink"]),
                "trace_sigma": float(b["trace_sigma"]),
                "lambda_eigs": [float(v) for v in b["lambda_eigs"]],
                "raw_tokens": [str(t) for t in b["raw_tokens"]],
                "tuned_tokens": [str(t) for t in b["tuned_tokens"]],
            }
            for b in row["booths"]
        ]
        formatted.append(
            {
                "layer": int(row["layer"]),
                "head": int(row["head"]),
                "stage": str(row.get("stage", f"layers.{int(row['layer'])}")),
                "sink_booth": int(row["sink_booth"]),
                "sink_share": float(row["sink_share"]),
                "routing_entropy": float(row["routing_entropy"]),
                "booths": booths_out,
            }
        )
    return formatted


def _compute_polarity_xray_inner(
    lc: LoadedCheckpoint,
    pairs: list[tuple[str, str]],
    layer: int,
    head: int,
    summary_dir: Path,
) -> dict[str, Any]:
    l_cnt = len(lc.model.layers)
    li = int(layer)
    if not (0 <= li < l_cnt):
        raise ValueError(f"--layer={li} out of range [0, {l_cnt - 1}]")
    h_cab = int(lc.model.layers[li].h_cab)
    hi = int(head)
    if not (0 <= hi < h_cab):
        raise ValueError(f"--head={hi} out of range [0, {h_cab - 1}]")

    unk_id = 3 if lc.vocab_size >= 16384 else -1
    emb_w = lc.model.emb.weight.detach().cpu().to(torch.float64).numpy()

    e_pos_list: list[np.ndarray] = []
    e_neg_list: list[np.ndarray] = []
    pair_meta: list[dict[str, Any]] = []
    sim_seqs: list[list[int]] = []
    s1_ends: list[int] = []
    s2_ends: list[int] = []

    for pos_s, neg_s in pairs:
        pos_ids = lc.tokenizer.encode(pos_s, add_bos=False) or [lc.tokenizer.eos_id]
        neg_ids = lc.tokenizer.encode(neg_s, add_bos=False) or [lc.tokenizer.eos_id]
        has_unk = (unk_id in pos_ids) or (unk_id in neg_ids) or (0 in pos_ids) or (0 in neg_ids)
        is_single = (len(pos_ids) == 1) and (len(neg_ids) == 1)
        e_pos_list.append(emb_w[pos_ids].mean(axis=0))
        e_neg_list.append(emb_w[neg_ids].mean(axis=0))
        pair_meta.append(
            {
                "pos": pos_s,
                "neg": neg_s,
                "is_single_token": bool(is_single),
                "has_unk": bool(has_unk),
            }
        )

        p1 = lc.tokenizer.encode("Entity1 is ", add_bos=True)
        mid = lc.tokenizer.encode(", Entity2 is ", add_bos=False)
        end = lc.tokenizer.encode(".", add_bos=False)
        s1_ends.append(len(p1) + len(pos_ids) - 1)
        s2_ends.append(len(p1) + len(pos_ids) + len(mid) + len(neg_ids) - 1)
        sim_seqs.append(p1 + pos_ids + mid + neg_ids + end)

    e_pos_arr = np.stack(e_pos_list, axis=0)
    e_neg_arr = np.stack(e_neg_list, axis=0)
    n_p = len(pairs)
    static_2d = _safe_pca_2d(np.concatenate([e_pos_arr, e_neg_arr], axis=0))

    max_l = max(len(s) for s in sim_seqs)
    xb = torch.full((n_p, max_l), lc.tokenizer.pad_id, dtype=torch.long)
    for idx, s in enumerate(sim_seqs):
        xb[idx, : len(s)] = torch.tensor(s, dtype=torch.long)

    _, tr = instrumented_forward(
        lc.model, xb, TomographyConfig(mode="intact", record_per_token_cabinet=True, compute_organ_logits=False, skip_logits=True)
    )
    tel = tr["per_layer"][li]["telemetry"]
    rw = tel["r_write"].cpu().numpy()
    el_seq = tel["mu_8x8"].cpu().numpy()
    tr_seq = tel["trace_sigma"].cpu().numpy()

    mu_pos_arr = np.zeros((n_p, K_STAGES), dtype=np.float64)
    mu_neg_arr = np.zeros((n_p, K_STAGES), dtype=np.float64)
    b_pos_list: list[int] = []
    b_neg_list: list[int] = []
    tr_pos_list: list[float] = []
    tr_neg_list: list[float] = []

    for i in range(n_p):
        t1 = s1_ends[i]
        t2 = s2_ends[i]
        b1 = int(np.argmax(rw[i, hi, t1]))
        b2 = int(np.argmax(rw[i, hi, t2]))
        mu_pos_arr[i] = el_seq[i, hi, t1, b1]
        mu_neg_arr[i] = el_seq[i, hi, t2, b2]
        b_pos_list.append(b1)
        b_neg_list.append(b2)
        tr_pos_list.append(float(tr_seq[i, hi, t1]))
        tr_neg_list.append(float(tr_seq[i, hi, t2]))

    l1_2d = _safe_pca_2d(np.concatenate([mu_pos_arr, mu_neg_arr], axis=0))

    pairs_out: list[dict[str, Any]] = []
    for i, meta in enumerate(pair_meta):
        pairs_out.append(
            {
                "pos": meta["pos"],
                "neg": meta["neg"],
                "is_single_token": meta["is_single_token"],
                "has_unk": meta["has_unk"],
                "static_cos": round(float(_cosine_np(e_pos_arr[i], e_neg_arr[i])), 6),
                "l1_cos": round(float(_cosine_np(mu_pos_arr[i], mu_neg_arr[i])), 6),
                "static_xy": {
                    "pos": [round(float(static_2d[i, 0]), 5), round(float(static_2d[i, 1]), 5)],
                    "neg": [round(float(static_2d[n_p + i, 0]), 5), round(float(static_2d[n_p + i, 1]), 5)],
                },
                "l1_xy": {
                    "pos": [round(float(l1_2d[i, 0]), 5), round(float(l1_2d[i, 1]), 5)],
                    "neg": [round(float(l1_2d[n_p + i, 0]), 5), round(float(l1_2d[n_p + i, 1]), 5)],
                },
                "pos_tr_sigma": round(tr_pos_list[i], 5),
                "neg_tr_sigma": round(tr_neg_list[i], 5),
                "pos_booth": int(b_pos_list[i]),
                "neg_booth": int(b_neg_list[i]),
                "same_booth": bool(b_pos_list[i] == b_neg_list[i]),
            }
        )

    cached_cm = _load_cached_cabinet_matrix(lc.checkpoint_id, summary_dir)
    raw_cm = cached_cm if cached_cm is not None else _fast_cabinet_matrix_fallback(lc)
    cabinet_matrix = _format_cabinet_matrix_schema(raw_cm)
    return {"pairs": pairs_out, "cabinet_matrix": cabinet_matrix}


def run_polarity_xray(
    *,
    checkpoint_id: str = "stage_e_XL_10M_200M_s101",
    pairs_json: str,
    layer: int = 0,
    head: int = 0,
    summary_dir: Path = DEFAULT_F2_OUT_DIR,
    loaded_ckpt: LoadedCheckpoint | None = None,
) -> dict[str, Any]:
    """Run fast (< 3s) live polarity X-Ray + All-Layer Cabinet Matrix under zero_grad."""
    enforce_strict_fp32()
    if checkpoint_id not in POLARITY_XRAY_ALLOWED_CHECKPOINTS:
        raise ValueError(
            f"checkpoint_id={checkpoint_id!r} not in allowlist {POLARITY_XRAY_ALLOWED_CHECKPOINTS}"
        )
    pairs = _parse_pairs_payload(pairs_json)
    if not (0 <= int(layer) <= 15):
        raise ValueError(f"--layer={layer} out of range [0, 15]")
    if not (0 <= int(head) <= 15):
        raise ValueError(f"--head={head} out of range [0, 15]")
    t0 = time.perf_counter()
    lc = loaded_ckpt if loaded_ckpt is not None else load_imm_purelm_checkpoint(checkpoint_id)
    l_cnt = len(lc.model.layers)
    if not (0 <= int(layer) < l_cnt):
        raise ValueError(f"--layer={layer} out of range [0, {l_cnt - 1}] for {checkpoint_id}")
    h_cab = int(lc.model.layers[int(layer)].h_cab)
    if not (0 <= int(head) < h_cab):
        raise ValueError(f"--head={head} out of range [0, {h_cab - 1}] for {checkpoint_id}")
    body, zg_info = run_zero_grad_verified(
        lc.model,
        _compute_polarity_xray_inner,
        lc,
        pairs,
        int(layer),
        int(head),
        Path(summary_dir),
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "schema": SCHEMA_POLARITY_XRAY,
        "checkpoint_id": str(checkpoint_id),
        "zero_grad_enforced": bool(zg_info["zero_grad_enforced"]),
        "elapsed_ms": round(float(elapsed_ms), 2),
        "pairs": body["pairs"],
        "cabinet_matrix": body["cabinet_matrix"],
        "signed_by_model": SIGNED_BY_MODEL,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="IMM v1.38 Stage F2 Fast Polarity X-Ray & Cabinet Matrix")
    parser.add_argument(
        "--checkpoint-id",
        default="stage_e_XL_10M_200M_s101",
        choices=list(POLARITY_XRAY_ALLOWED_CHECKPOINTS),
    )
    parser.add_argument("--pairs-json", required=True)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--head", type=int, default=0)
    parser.add_argument("--summary-dir", type=Path, default=DEFAULT_F2_OUT_DIR)
    args = parser.parse_args(argv)

    try:
        out = run_polarity_xray(
            checkpoint_id=str(args.checkpoint_id),
            pairs_json=str(args.pairs_json),
            layer=int(args.layer),
            head=int(args.head),
            summary_dir=Path(args.summary_dir),
        )
    except (ValueError, json.JSONDecodeError) as exc:
        print(f"polarity_xray validation error: {exc}", file=sys.stderr)
        sys.exit(2)
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
