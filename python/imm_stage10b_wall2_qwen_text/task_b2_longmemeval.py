"""Task B2: LongMemEval-Oracle (16 chronological sessions) with Frozen Qwen3-0.6B Upper Half."""

from __future__ import annotations

import re
import time
from collections import Counter, defaultdict
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from transformers.masking_utils import create_causal_mask

from imm_stage10b_wall2_qwen_text.cache_qwen_hmid import load_frozen_qwen3
from imm_stage10b_wall2_qwen_text.models import (
    GatedDeltaNetAdapterB2,
    IMMv2HybridAdapterB2,
)
from imm_stage10b_wall2_qwen_text.stats_utils import (
    HMID_CACHE_DIR,
    count_trainable_params,
    seed_everything,
)

_REFUSAL_CUES = (
    "i don't know",
    "i do not know",
    "not enough information",
    "not provided",
    "not mentioned",
    "no information",
    "cannot determine",
    "can't determine",
    "insufficient information",
    "don't have enough",
    "do not have enough",
    "wasn't mentioned",
    "was not mentioned",
)


def _norm_text(s: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", str(s).lower()).split())


def _token_f1(pred: str, gold: str) -> float:
    p_toks = _norm_text(pred).split()
    g_toks = _norm_text(gold).split()
    if not p_toks and not g_toks:
        return 1.0
    if not p_toks or not g_toks:
        return 0.0
    common = sum((Counter(p_toks) & Counter(g_toks)).values())
    if common == 0:
        return 0.0
    prec = common / float(len(p_toks))
    rec = common / float(len(g_toks))
    return float(2.0 * prec * rec / (prec + rec))


def _is_refusal_text(pred: str) -> bool:
    low = str(pred).lower()
    return any(cue in low for cue in _REFUSAL_CUES)


def prepare_b2_inputs(
    items: list[dict[str, Any]],
    unique_turn_hmid: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Strictly oracle-free input builder returning identical tensors to every neural adapter."""
    b = len(items)
    t_max = max(int(it["turn_indices"].shape[0]) for it in items)
    lq_max = max(int(it["h_q_mid"].shape[0]) for it in items)
    d = int(unique_turn_hmid.shape[1])

    turn_hmid = torch.zeros(b, t_max, d, dtype=torch.bfloat16, device=device)
    turn_sids = torch.zeros(b, t_max, dtype=torch.long, device=device)
    turn_mask = torch.zeros(b, t_max, dtype=torch.bool, device=device)
    h_q_pad = torch.zeros(b, lq_max, d, dtype=torch.bfloat16, device=device)
    h_q_pool = torch.zeros(b, d, dtype=torch.bfloat16, device=device)

    for i, it in enumerate(items):
        t_len = int(it["turn_indices"].shape[0])
        lq = int(it["h_q_mid"].shape[0])
        turn_hmid[i, :t_len] = unique_turn_hmid[it["turn_indices"]].to(device)
        turn_sids[i, :t_len] = it["turn_session_ids"].to(device)
        turn_mask[i, :t_len] = True
        h_q_pad[i, :lq] = it["h_q_mid"].to(device)
        h_q_pool[i] = it["h_q_pool"].to(device)

    return turn_hmid, turn_sids, turn_mask, h_q_pad, h_q_pool


def _upper_qwen_ce_loss(
    qwen: AutoModelForCausalLM,
    l_split: int,
    s_pref: torch.Tensor | None,  # [B, P, 1024] bf16
    items: list[dict[str, Any]],
    device: torch.device,
) -> torch.Tensor:
    """Compute exact next-token cross-entropy through frozen Qwen3 layers[14:28] + norm + lm_head."""
    b = len(items)
    p_len = int(s_pref.shape[1]) if s_pref is not None else 0
    seq_lens = [p_len + int(it["h_q_mid"].shape[0]) + int(it["h_ans_mid"].shape[0]) for it in items]
    max_l = max(seq_lens)
    d = int(qwen.config.hidden_size)

    h_cat = torch.zeros(b, max_l, d, dtype=torch.bfloat16, device=device)
    attn = torch.zeros(b, max_l, dtype=torch.long, device=device)
    labels = torch.full((b, max_l), -100, dtype=torch.long, device=device)
    pos_ids = torch.zeros(b, max_l, dtype=torch.long, device=device)

    for bi, it in enumerate(items):
        lq = int(it["h_q_mid"].shape[0])
        la = int(it["h_ans_mid"].shape[0])
        cur = 0
        if s_pref is not None and p_len > 0:
            h_cat[bi, :p_len] = s_pref[bi]
            pos_ids[bi, :p_len] = torch.arange(-p_len, 0, device=device)
            cur = p_len
        h_cat[bi, cur : cur + lq] = it["h_q_mid"].to(device)
        h_cat[bi, cur + lq : cur + lq + la] = it["h_ans_mid"].to(device)
        # Preserve exact lower-layer position_ids [0 .. lq + la - 1]
        pos_ids[bi, cur : cur + lq + la] = torch.arange(lq + la, device=device)
        attn[bi, : cur + lq + la] = 1
        # Position (cur + lq - 1 + j) predicts ans_ids[j] -> align shifted logits below
        ans_t = it["ans_ids"] if "ans_ids" in it else it["ans_ids_t"]
        labels[bi, cur + lq : cur + lq + la] = ans_t.to(device)

    mask = create_causal_mask(
        config=qwen.config,
        inputs_embeds=h_cat,
        attention_mask=attn,
        cache=None,
        position_ids=pos_ids,
    )
    pe = qwen.model.rotary_emb(h_cat, pos_ids)
    x = h_cat
    for layer in qwen.model.layers[l_split:]:
        x = layer(x, attention_mask=mask, position_ids=pos_ids, position_embeddings=pe)

    shift_labels = labels[:, 1:]
    active = shift_labels != -100
    x_active = x[:, :-1, :][active]
    y_active = shift_labels[active]
    logits_active = qwen.lm_head(qwen.model.norm(x_active)).float()
    return F.cross_entropy(logits_active, y_active)


def _session_vicreg_loss(e_raw: torch.Tensor, sess_ids: torch.Tensor, turn_mask: torch.Tensor) -> torch.Tensor:
    """VICReg whitening + same-session contrastive attraction on E_obs_raw."""
    valid_e = e_raw[turn_mask]  # [M, D]
    if valid_e.shape[0] < 8:
        return torch.zeros((), device=e_raw.device, dtype=e_raw.dtype)
    std = torch.sqrt(valid_e.var(dim=0, unbiased=False) + 1e-4)
    var_loss = F.relu(1.0 - std).mean()
    centered = valid_e - valid_e.mean(dim=0, keepdim=True)
    cov = (centered.T @ centered) / float(max(valid_e.shape[0] - 1, 1))
    off_diag = cov - torch.diag(torch.diag(cov))
    cov_loss = (off_diag ** 2).sum() / float(valid_e.shape[1])

    # Within-item session InfoNCE (turns in same session attract, turns in other sessions repel)
    b, t_len, _ = e_raw.shape
    z = F.normalize(e_raw, p=2, dim=-1)
    eye = torch.eye(t_len, dtype=torch.bool, device=e_raw.device).unsqueeze(0)
    valid_pair = turn_mask.unsqueeze(1) & turn_mask.unsqueeze(2) & (~eye)
    same_sess = (sess_ids.unsqueeze(1) == sess_ids.unsqueeze(2)) & valid_pair
    sim = torch.bmm(z, z.transpose(-1, -2)) / 0.25
    sim = sim.masked_fill(~valid_pair, -1e9)
    log_p = sim - torch.logsumexp(sim, dim=-1, keepdim=True)
    pos_cnt = same_sess.float().sum(dim=-1).clamp_min(1.0)
    has_pos = same_sess.any(dim=-1)
    nce = (-(log_p * same_sess.float()).sum(dim=-1) / pos_cnt)
    nce_loss = nce[has_pos].mean() if has_pos.any() else torch.zeros((), device=e_raw.device, dtype=e_raw.dtype)
    return 2.0 * var_loss + 0.5 * cov_loss + 0.5 * nce_loss


@torch.no_grad()
def split_greedy_decode(
    qwen: AutoModelForCausalLM,
    tok: AutoTokenizer,
    l_split: int,
    q_ids_list: list[torch.Tensor],
    s_pref: torch.Tensor | None,  # [B, P, 1024] bf16 or None
    max_new_tokens: int,
    device: torch.device,
) -> list[str]:
    """Fast batched greedy decoding across frozen L_split=14 with DynamicCache."""
    bsz = len(q_ids_list)
    pad_id = int(tok.pad_token_id)
    eos_id = int(tok.eos_token_id)
    lq_max = max(int(q.shape[0]) for q in q_ids_list)

    # Left-pad q_ids for clean generation
    input_ids = torch.full((bsz, lq_max), pad_id, dtype=torch.long, device=device)
    attn_q = torch.zeros((bsz, lq_max), dtype=torch.long, device=device)
    for bi, q in enumerate(q_ids_list):
        lq = int(q.shape[0])
        input_ids[bi, lq_max - lq :] = q.to(device)
        attn_q[bi, lq_max - lq :] = 1

    cache_low = DynamicCache(config=qwen.config)
    cache_high = DynamicCache(config=qwen.config)

    # 1. Lower half layers[:l_split]
    emb_q = qwen.model.embed_tokens(input_ids)
    pos_low = (attn_q.long().cumsum(-1) - 1).clamp_min(0)
    mask_low = create_causal_mask(
        config=qwen.config, inputs_embeds=emb_q, attention_mask=attn_q, cache=cache_low, position_ids=pos_low
    )
    pe_low = qwen.model.rotary_emb(emb_q, pos_low)
    h = emb_q
    for layer in qwen.model.layers[:l_split]:
        h = layer(h, attention_mask=mask_low, position_ids=pos_low, position_embeddings=pe_low, cache=cache_low, use_cache=True)
    h_q_mid = h

    # 2. Upper half layers[l_split:] on [S_pref, H_q_mid], keeping exact lower-layer position_ids
    if s_pref is not None and s_pref.shape[1] > 0:
        p_len = int(s_pref.shape[1])
        h_cat = torch.cat([s_pref.to(torch.bfloat16), h_q_mid], dim=1)
        attn_cat = torch.cat([torch.ones(bsz, p_len, device=device, dtype=attn_q.dtype), attn_q], dim=1)
        pref_pos = torch.arange(-p_len, 0, device=device).unsqueeze(0).expand(bsz, -1)
        pos_high = torch.cat([pref_pos, pos_low], dim=1)
    else:
        h_cat = h_q_mid
        attn_cat = attn_q
        pos_high = pos_low

    mask_high = create_causal_mask(
        config=qwen.config, inputs_embeds=h_cat, attention_mask=attn_cat, cache=None, position_ids=pos_high
    )
    pe_high = qwen.model.rotary_emb(h_cat, pos_high)
    for layer in qwen.model.layers[l_split:]:
        h_cat = layer(h_cat, attention_mask=mask_high, position_ids=pos_high, position_embeddings=pe_high, cache=cache_high, use_cache=True)

    logits = qwen.lm_head(qwen.model.norm(h_cat[:, -1:, :]))[:, 0, :]
    next_tok = logits.argmax(dim=-1, keepdim=True)
    gen_tokens = [next_tok]
    finished = next_tok[:, 0] == eos_id

    cur_low_pos = pos_low[:, -1:] + 1
    cur_high_pos = pos_low[:, -1:] + 1
    cur_attn_low = torch.cat([attn_q, torch.ones(bsz, 1, device=device, dtype=attn_q.dtype)], dim=1)
    cur_attn_high = torch.cat([attn_cat, torch.ones(bsz, 1, device=device, dtype=attn_q.dtype)], dim=1)

    for _ in range(int(max_new_tokens) - 1):
        if bool(finished.all().item()):
            break
        emb_t = qwen.model.embed_tokens(next_tok)
        m_l = cur_attn_low.bool()[:, None, None, :].contiguous()
        pe_l = qwen.model.rotary_emb(emb_t, cur_low_pos)
        h_t = emb_t
        for layer in qwen.model.layers[:l_split]:
            h_t = layer(h_t, attention_mask=m_l, position_ids=cur_low_pos, position_embeddings=pe_l, cache=cache_low, use_cache=True)

        m_h = cur_attn_high.bool()[:, None, None, :].contiguous()
        pe_h = qwen.model.rotary_emb(h_t, cur_high_pos)
        for layer in qwen.model.layers[l_split:]:
            h_t = layer(h_t, attention_mask=m_h, position_ids=cur_high_pos, position_embeddings=pe_h, cache=cache_high, use_cache=True)

        logits = qwen.lm_head(qwen.model.norm(h_t))[:, 0, :]
        next_tok = logits.argmax(dim=-1, keepdim=True)
        next_tok = torch.where(finished.unsqueeze(-1), torch.full_like(next_tok, eos_id), next_tok)
        gen_tokens.append(next_tok)
        finished = finished | (next_tok[:, 0] == eos_id)
        cur_low_pos = cur_low_pos + 1
        cur_high_pos = cur_high_pos + 1
        cur_attn_low = torch.cat([cur_attn_low, torch.ones(bsz, 1, device=device, dtype=attn_q.dtype)], dim=1)
        cur_attn_high = torch.cat([cur_attn_high, torch.ones(bsz, 1, device=device, dtype=attn_q.dtype)], dim=1)

    out_ids = torch.cat(gen_tokens, dim=1).cpu()
    return [tok.decode(out_ids[i], skip_special_tokens=True).strip() for i in range(bsz)]


def _train_b2_adapter(
    name: str,
    model: nn.Module,
    train_items: list[dict[str, Any]],
    val_items: list[dict[str, Any]],
    gen_chat_items: list[dict[str, Any]],
    unique_turn_hmid: torch.Tensor,
    qwen: AutoModelForCausalLM,
    gates: dict[str, Any],
    seed: int,
    seed_off: int,
    device: torch.device,
) -> tuple[nn.Module, dict[str, Any]]:
    seed_everything(int(seed) * 100 + int(seed_off))
    model = model.to(device)
    pinfo = count_trainable_params(model)
    assert int(gates["b2_param_lo"]) <= pinfo["trainable"] <= int(gates["b2_param_hi"]), (
        f"{name} trainable={pinfo['trainable']} outside [{gates['b2_param_lo']}, {gates['b2_param_hi']}]"
    )

    l_split = int(gates["l_split"])
    epochs = int(gates["b2_epochs"])
    bs = int(gates["b2_batch_size"])
    opt = torch.optim.AdamW(model.parameters(), lr=float(gates["b2_lr"]), weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=float(gates["b2_lr_min"]))
    gen = torch.Generator(device="cpu").manual_seed(int(seed) * 100 + int(seed_off))

    train_abs_y = torch.tensor(
        [1.0 if it["gt_meta"]["is_abs"] else 0.0 for it in train_items], dtype=torch.float32, device=device
    )
    pos_weight = torch.tensor([4.0], dtype=torch.float32, device=device)

    best_val_ce = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()

    n_tr = len(train_items)
    n_gc = len(gen_chat_items)
    is_imm = isinstance(model, IMMv2HybridAdapterB2)

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n_tr, generator=gen).tolist()
        for step_i, s0 in enumerate(range(0, n_tr, bs)):
            b_idx = perm[s0 : s0 + bs]
            b_items = [train_items[i] for i in b_idx]
            t_hmid, t_sids, t_mask, h_q_pad, h_q_pool = prepare_b2_inputs(b_items, unique_turn_hmid, device)

            out = model(t_hmid, t_sids, h_q_pool, turn_mask=t_mask)
            loss_ce = _upper_qwen_ce_loss(qwen, l_split, out["s_pref"], b_items, device)
            loss_abs = F.binary_cross_entropy_with_logits(
                out["abs_logit"], train_abs_y[b_idx], pos_weight=pos_weight
            )
            loss_rel_pos = F.binary_cross_entropy(
                out["rel_gate"].clamp(1e-4, 1.0 - 1e-4), torch.ones_like(out["rel_gate"])
            )

            # General-Chat zero-drift regularization on disjoint gen_chat_train queries
            gc_idx = [(step_i * bs + k) % n_gc for k in range(len(b_items))]
            gc_q = torch.stack([gen_chat_items[k]["h_q_pool"] for k in gc_idx], dim=0).to(device)
            out_gc = model(t_hmid, t_sids, gc_q, turn_mask=t_mask)
            loss_gc = (
                0.5 * (out_gc["s_pref"].float() ** 2).mean()
                + 0.5 * F.binary_cross_entropy(out_gc["rel_gate"].clamp(1e-4, 1.0 - 1e-4), torch.zeros_like(out_gc["rel_gate"]))
            )

            loss = loss_ce + 0.35 * loss_abs + 0.1 * loss_rel_pos + loss_gc
            if is_imm:
                e_raw = model.encode_e_obs_raw(t_hmid)
                loss = loss + 0.3 * _session_vicreg_loss(e_raw, t_sids, t_mask)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        if (ep + 1) % 4 == 0 or ep == epochs - 1:
            model.eval()
            with torch.no_grad():
                val_losses = []
                for s0 in range(0, len(val_items), bs):
                    v_items = val_items[s0 : s0 + bs]
                    t_hmid, t_sids, t_mask, _, h_q_pool = prepare_b2_inputs(v_items, unique_turn_hmid, device)
                    v_out = model(t_hmid, t_sids, h_q_pool, turn_mask=t_mask)
                    val_losses.append(float(_upper_qwen_ce_loss(qwen, l_split, v_out["s_pref"], v_items, device).item()))
                v_ce = float(np.mean(val_losses))
                if v_ce < best_val_ce:
                    best_val_ce = v_ce
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    return model, {
        "params": pinfo,
        "wall_clock_s": float(time.perf_counter() - t0),
        "peak_vram_bytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0,
        "best_val_ce": float(best_val_ce),
    }


@torch.no_grad()
def _tune_immv2_scan_on_val(
    model: IMMv2HybridAdapterB2,
    val_items: list[dict[str, Any]],
    unique_turn_hmid: torch.Tensor,
    qwen: AutoModelForCausalLM,
    gates: dict[str, Any],
    device: torch.device,
) -> dict[str, float]:
    """Symmetrically tune CUSUM/HardChi2 thresholds on Val (60 items)."""
    model.eval()
    l_split = int(gates["l_split"])
    best_cfg = {"cusum_nu": 2.5, "cusum_h": 6.0, "chi2_thresh": 6.0}
    best_ce = float("inf")
    t_hmid, t_sids, t_mask, _, h_q_pool = prepare_b2_inputs(val_items, unique_turn_hmid, device)
    for nu in gates["b2_cusum_nu_grid"]:
        for h_c in gates["b2_cusum_h_grid"]:
            for c2 in gates["b2_chi2_gate_grid"]:
                ces = []
                for s0 in range(0, len(val_items), 15):
                    sl = slice(s0, s0 + 15)
                    out = model(
                        t_hmid[sl],
                        t_sids[sl],
                        h_q_pool[sl],
                        turn_mask=t_mask[sl],
                        cusum_nu=float(nu),
                        cusum_h=float(h_c),
                        chi2_thresh=float(c2),
                    )
                    ces.append(float(_upper_qwen_ce_loss(qwen, l_split, out["s_pref"], val_items[sl], device).item()))
                ce = float(np.mean(ces))
                if ce < best_ce:
                    best_ce = ce
                    best_cfg = {"cusum_nu": float(nu), "cusum_h": float(h_c), "chi2_thresh": float(c2)}
    return best_cfg


@torch.no_grad()
def _tune_abstain_thresh_on_val(
    model: nn.Module,
    val_items: list[dict[str, Any]],
    unique_turn_hmid: torch.Tensor,
    gates: dict[str, Any],
    device: torch.device,
    scan_cfg: dict[str, float] | None = None,
) -> float:
    """Select abstention probability threshold on Val maximizing balanced abstention accuracy."""
    model.eval()
    t_hmid, t_sids, t_mask, _, h_q_pool = prepare_b2_inputs(val_items, unique_turn_hmid, device)
    kw = scan_cfg if (isinstance(model, IMMv2HybridAdapterB2) and scan_cfg is not None) else {}
    out = model(t_hmid, t_sids, h_q_pool, turn_mask=t_mask, **kw)
    probs = torch.sigmoid(out["abs_logit"]).cpu().numpy()
    y_abs = np.asarray([1 if it["gt_meta"]["is_abs"] else 0 for it in val_items], dtype=np.int64)

    best_th = 0.50
    best_bal = -1.0
    best_min_side = -1.0
    best_acc = -1.0
    for th in gates["b2_abstain_thresh_grid"]:
        pred = (probs >= float(th)).astype(np.int64)
        tpr = float(np.mean(pred[y_abs == 1] == 1)) if np.any(y_abs == 1) else 1.0
        tnr = float(np.mean(pred[y_abs == 0] == 0)) if np.any(y_abs == 0) else 1.0
        bal = 0.5 * tpr + 0.5 * tnr
        min_side = min(tpr, tnr)
        acc = float(np.mean(pred == y_abs))
        # Maximize balanced accuracy; break ties by min(tpr, tnr) then overall acc (never prefer tpr==0)
        if (
            bal > best_bal + 1e-9
            or (abs(bal - best_bal) <= 1e-9 and min_side > best_min_side + 1e-9)
            or (abs(bal - best_bal) <= 1e-9 and abs(min_side - best_min_side) <= 1e-9 and acc > best_acc + 1e-9)
        ):
            best_bal = bal
            best_min_side = min_side
            best_acc = acc
            best_th = float(th)
    return best_th


@torch.no_grad()
def _compute_gen_chat_ppl(
    qwen: AutoModelForCausalLM,
    l_split: int,
    gen_chat_items: list[dict[str, Any]],
    adapter: nn.Module | None,
    ref_items: list[dict[str, Any]],
    unique_turn_hmid: torch.Tensor,
    device: torch.device,
    scan_cfg: dict[str, float] | None = None,
) -> float:
    """Measure perplexity on held-out disjoint gen_chat_test Q&A pairs."""
    losses: list[float] = []
    bs = 25
    for s0 in range(0, len(gen_chat_items), bs):
        gc_b = gen_chat_items[s0 : s0 + bs]
        s_pref = None
        if adapter is not None:
            mem_items = [ref_items[(s0 + k) % len(ref_items)] for k in range(len(gc_b))]
            t_hmid, t_sids, t_mask, _, _ = prepare_b2_inputs(mem_items, unique_turn_hmid, device)
            gc_q = torch.stack([it["h_q_pool"] for it in gc_b], dim=0).to(device)
            kw = scan_cfg if (isinstance(adapter, IMMv2HybridAdapterB2) and scan_cfg is not None) else {}
            s_pref = adapter(t_hmid, t_sids, gc_q, turn_mask=t_mask, **kw)["s_pref"]
        ce = _upper_qwen_ce_loss(qwen, l_split, s_pref, gc_b, device)
        losses.append(float(ce.item()))
    return float(np.exp(np.mean(losses)))


@torch.no_grad()
def _compute_turnrag_gen_chat_ppl(
    qwen: AutoModelForCausalLM,
    tok: AutoTokenizer,
    gen_chat_items: list[dict[str, Any]],
    ref_items: list[dict[str, Any]],
    unique_turn_hmid: torch.Tensor,
    unique_turn_texts: list[str],
    zca_mu: torch.Tensor,
    zca_mat: torch.Tensor,
    device: torch.device,
) -> float:
    """Measure real Qwen3 perplexity for 0-param TurnRAG-Top4 on disjoint gen_chat_test."""
    losses: list[float] = []
    for k, gc_it in enumerate(gen_chat_items):
        mem_it = ref_items[k % len(ref_items)]
        th = unique_turn_hmid[mem_it["turn_indices"]].to(device=device, dtype=torch.float32)
        qp = gc_it["h_q_pool"].to(device=device, dtype=torch.float32)
        t_whit = torch.matmul(th - zca_mu, zca_mat)
        q_whit = torch.matmul(qp - zca_mu, zca_mat)
        sims = F.cosine_similarity(t_whit, q_whit.unsqueeze(0), dim=-1)
        top4 = sorted(sims.topk(4).indices.cpu().tolist())
        snippets = []
        for t_pos in top4:
            uid = int(mem_it["turn_indices"][t_pos].item())
            sid = int(mem_it["turn_session_ids"][t_pos].item())
            snippets.append(f"[Session {sid}] {unique_turn_texts[uid][:220]}")
        raw_prompt = tok.decode(gc_it["q_ids_t"], skip_special_tokens=False)
        # Extract user turn text cleanly from chat template
        user_txt = raw_prompt.split("<|im_start|>user\n", 1)[-1].split("<|im_end|>", 1)[0].strip()
        ctx_prompt = "Relevant conversation excerpts:\n" + "\n".join(snippets) + f"\n\n{user_txt}"
        msg = [{"role": "user", "content": ctx_prompt}]
        rag_p = tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        p_ids = tok(rag_p, truncation=True, max_length=512, add_special_tokens=False)["input_ids"]
        a_ids = gc_it["ans_ids_t"].tolist()
        full_ids = torch.tensor([p_ids + a_ids], dtype=torch.long, device=device)
        attn = torch.ones_like(full_ids)
        logits = qwen(input_ids=full_ids, attention_mask=attn).logits
        lp = len(p_ids)
        la = len(a_ids)
        shift_logits = logits[:, lp - 1 : lp + la - 1, :].float()
        shift_labels = torch.tensor([a_ids], dtype=torch.long, device=device)
        ce = F.cross_entropy(shift_logits.reshape(-1, shift_logits.shape[-1]), shift_labels.reshape(-1))
        losses.append(float(ce.item()))
    return float(np.exp(np.mean(losses)))


def _score_b2_responses(
    test_items: list[dict[str, Any]],
    preds: list[str],
    pred_abstain: list[bool],
    ppl_model: float,
    ppl_base: float,
    extra_context_tokens: float,
    query_latency_ms: float,
    params: dict[str, int],
) -> dict[str, Any]:
    """External GT metrics for Task B2."""
    recalls: list[float] = []
    f1s: list[float] = []
    cat_recalls: dict[str, list[float]] = defaultdict(list)
    cat_f1s: dict[str, list[float]] = defaultdict(list)
    abs_correct: list[float] = []
    abs_only_correct: list[float] = []
    non_abs_correct: list[float] = []
    stale_intrusions: list[float] = []

    for it, resp, p_abs in zip(test_items, preds, pred_abstain):
        gt = it["gt_meta"]
        is_abs = bool(gt["is_abs"])
        qtype = str(gt["question_type"])
        gold = str(gt["gold_answer"])
        norm_p = _norm_text(resp)
        norm_g = _norm_text(gold)

        abs_hit = 1.0 if (bool(p_abs) == is_abs) else 0.0
        abs_correct.append(abs_hit)
        if is_abs:
            abs_only_correct.append(abs_hit)
        else:
            non_abs_correct.append(abs_hit)
            sub_hit = 1.0 if (norm_g and norm_g in norm_p) else 0.0
            f1 = _token_f1(resp, gold)
            recalls.append(sub_hit)
            f1s.append(f1)
            cat_recalls[qtype].append(sub_hit)
            cat_f1s[qtype].append(f1)

            if qtype == "knowledge-update" and gt["stale_candidates"]:
                intr = any((c in norm_p) for c in gt["stale_candidates"]) and (norm_g not in norm_p)
                stale_intrusions.append(1.0 if intr else 0.0)

    per_cat = {
        k: {
            "n": int(len(cat_recalls[k])),
            "substring_recall": float(np.mean(cat_recalls[k])),
            "token_f1": float(np.mean(cat_f1s[k])),
        }
        for k in sorted(cat_recalls.keys())
    }
    drift_pct = (ppl_model - ppl_base) / max(ppl_base, 1e-6) * 100.0
    abs_rec = float(np.mean(abs_only_correct) * 100.0) if abs_only_correct else 0.0
    nonabs_spec = float(np.mean(non_abs_correct) * 100.0) if non_abs_correct else 0.0
    return {
        "params": params,
        "substring_recall": float(np.mean(recalls)) if recalls else 0.0,
        "token_f1": float(np.mean(f1s)) if f1s else 0.0,
        "stale_fact_intrusion_pct": float(np.mean(stale_intrusions) * 100.0) if stale_intrusions else 0.0,
        "abstention_acc_pct": float(np.mean(abs_correct) * 100.0) if abs_correct else 0.0,
        "balanced_abstention_acc_pct": float(0.5 * (abs_rec + nonabs_spec)),
        "abstention_abs_recall_pct": abs_rec,
        "abstention_nonabs_spec_pct": nonabs_spec,
        "general_chat_ppl": float(ppl_model),
        "general_chat_ppl_drift_pct": float(drift_pct),
        "extra_context_tokens": float(extra_context_tokens),
        "query_latency_ms": float(query_latency_ms),
        "per_category": per_cat,
    }


def run_task_b2(
    seed: int,
    gates: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    """Run Task B2 LongMemEval across NoMemory, TurnRAG-Top4, GatedDeltaNet-Adapter, IMMv2-Hybrid."""
    cache = torch.load(HMID_CACHE_DIR / "longmemeval_hmid.pt", map_location="cpu", weights_only=False)
    unique_turn_hmid = cache["unique_turn_hmid"]
    unique_turn_texts = cache["unique_turn_texts"]
    train_items = cache["train"]
    val_items = cache["val"]
    test_items = cache["test"]
    gen_chat = cache["gen_chat"]

    # Deterministic strictly disjoint 50/50 split of gen_chat (interleaved across prompt types)
    gen_chat_train_idx = [i for i in range(len(gen_chat)) if i % 2 == 0]
    gen_chat_test_idx = [i for i in range(len(gen_chat)) if i % 2 == 1]
    assert set(gen_chat_train_idx).isdisjoint(set(gen_chat_test_idx))
    assert len(gen_chat_train_idx) == 50 and len(gen_chat_test_idx) == 50
    gen_chat_train = [gen_chat[i] for i in gen_chat_train_idx]
    gen_chat_test = [gen_chat[i] for i in gen_chat_test_idx]

    l_split = int(gates["l_split"])
    max_new = int(gates["lme_gen_max_new_tokens"])
    tok, qwen = load_frozen_qwen3(str(gates["qwen_model_id"]), device)

    # Baseline PPL on held-out disjoint 50 gen_chat_test items (NoMemory)
    ppl_base = _compute_gen_chat_ppl(qwen, l_split, gen_chat_test, None, test_items, unique_turn_hmid, device)
    # Verify zero-prefix RoPE position alignment matches NoMemory cleanly
    with torch.no_grad():
        zero_p = torch.zeros(len(gen_chat_test[:25]), int(gates["b2_p_prefix"]), int(gates["qwen_hidden_size"]), dtype=torch.bfloat16, device=device)
        ce_nomem_check = float(_upper_qwen_ce_loss(qwen, l_split, None, gen_chat_test[:25], device).item())
        ce_zpref_check = float(_upper_qwen_ce_loss(qwen, l_split, zero_p, gen_chat_test[:25], device).item())
        zero_prefix_ce_diff = abs(ce_nomem_check - ce_zpref_check)

    arms_out: dict[str, Any] = {}
    all_preds: dict[str, list[str]] = {}

    # 1. 0-param 10b-Qwen3-NoMemory
    t0 = time.perf_counter()
    nomem_preds: list[str] = []
    for s0 in range(0, len(test_items), 32):
        chunk = test_items[s0 : s0 + 32]
        nomem_preds.extend(
            split_greedy_decode(qwen, tok, l_split, [it["q_ids"] for it in chunk], None, max_new, device)
        )
    nomem_ms = (time.perf_counter() - t0) * 1000.0 / float(len(test_items))
    all_preds["10b-Qwen3-NoMemory"] = nomem_preds
    arms_out["10b-Qwen3-NoMemory"] = _score_b2_responses(
        test_items,
        nomem_preds,
        [_is_refusal_text(p) for p in nomem_preds],
        ppl_base,
        ppl_base,
        extra_context_tokens=0.0,
        query_latency_ms=nomem_ms,
        params={"trainable": 0},
    )

    print(f"[task_b2] NoMemory done ({nomem_ms:.2f} ms/q)", flush=True)
    # 2. 0-param 10b-Qwen3-TurnRAG-Top4 (train-ZCA whitened H_mid cosine similarity, full Qwen3 decode)
    t_hmid_te, _, t_mask_te, _, h_q_pool_te = prepare_b2_inputs(test_items, unique_turn_hmid, device)
    zca_mu = cache["train_zca_mu"].to(device=device, dtype=torch.float32)
    zca_mat = cache["train_zca_mat"].to(device=device, dtype=torch.float32)
    t_whit = torch.matmul(t_hmid_te.float() - zca_mu, zca_mat)
    q_whit = torch.matmul(h_q_pool_te.float() - zca_mu, zca_mat)
    t_norm = F.normalize(t_whit, p=2, dim=-1)
    q_norm = F.normalize(q_whit, p=2, dim=-1).unsqueeze(-1)
    sims = torch.bmm(t_norm, q_norm).squeeze(-1).masked_fill(~t_mask_te, -1e9)
    top4_idx = sims.topk(k=4, dim=-1).indices.cpu().tolist()

    rag_q_ids: list[torch.Tensor] = []
    extra_toks: list[int] = []
    for i, it in enumerate(test_items):
        chosen = sorted(top4_idx[i])
        snippets = []
        for t_pos in chosen:
            uid = int(it["turn_indices"][t_pos].item())
            sid = int(it["turn_session_ids"][t_pos].item())
            snippets.append(f"[Session {sid}] {unique_turn_texts[uid][:220]}")
        ctx_prompt = (
            "Relevant conversation excerpts:\n"
            + "\n".join(snippets)
            + f"\n\nBased on our prior conversations, answer concisely: {it['gt_meta']['question']}"
        )
        msg = [{"role": "user", "content": ctx_prompt}]
        txt = tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids_t = tok(txt, truncation=True, max_length=512, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
        rag_q_ids.append(ids_t)
        extra_toks.append(max(0, int(ids_t.shape[0]) - int(it["q_ids"].shape[0])))

    t0 = time.perf_counter()
    rag_preds: list[str] = []
    for s0 in range(0, len(test_items), 16):
        rag_preds.extend(split_greedy_decode(qwen, tok, l_split, rag_q_ids[s0 : s0 + 16], None, max_new, device))
    rag_ms = (time.perf_counter() - t0) * 1000.0 / float(len(test_items))
    all_preds["10b-Qwen3-TurnRAG-Top4"] = rag_preds
    rag_ppl = _compute_turnrag_gen_chat_ppl(
        qwen, tok, gen_chat_test, test_items, unique_turn_hmid, unique_turn_texts, zca_mu, zca_mat, device
    )
    arms_out["10b-Qwen3-TurnRAG-Top4"] = _score_b2_responses(
        test_items,
        rag_preds,
        [_is_refusal_text(p) for p in rag_preds],
        rag_ppl,
        ppl_base,
        extra_context_tokens=float(np.mean(extra_toks)),
        query_latency_ms=rag_ms,
        params={"trainable": 0},
    )

    print(f"[task_b2] TurnRAG-Top4 done ({rag_ms:.2f} ms/q, gc_ppl={rag_ppl:.2f})", flush=True)
    # 3. 10b-Qwen3-GatedDeltaNet-Adapter (~1.20M params)
    gdn_mdl = GatedDeltaNetAdapterB2(
        d_qwen=int(gates["qwen_hidden_size"]),
        d_model=int(gates["b2_d_model"]),
        p_prefix=int(gates["b2_p_prefix"]),
    )
    gdn_mdl, gdn_meta = _train_b2_adapter(
        "10b-Qwen3-GatedDeltaNet-Adapter",
        gdn_mdl,
        train_items,
        val_items,
        gen_chat_train,
        unique_turn_hmid,
        qwen,
        gates,
        seed,
        31,
        device,
    )
    gdn_th = _tune_abstain_thresh_on_val(gdn_mdl, val_items, unique_turn_hmid, gates, device)
    gdn_ppl = _compute_gen_chat_ppl(qwen, l_split, gen_chat_test, gdn_mdl, test_items, unique_turn_hmid, device)

    gdn_preds: list[str] = []
    gdn_abs_flags: list[bool] = []
    t0 = time.perf_counter()
    gdn_mdl.eval()
    with torch.no_grad():
        for s0 in range(0, len(test_items), 32):
            chunk = test_items[s0 : s0 + 32]
            th, ts, tm, _, qp = prepare_b2_inputs(chunk, unique_turn_hmid, device)
            out = gdn_mdl(th, ts, qp, turn_mask=tm)
            p_abs = torch.sigmoid(out["abs_logit"]).cpu().numpy()
            decs = split_greedy_decode(qwen, tok, l_split, [it["q_ids"] for it in chunk], out["s_pref"], max_new, device)
            for dec, pa in zip(decs, p_abs):
                flag = bool(pa >= gdn_th) or _is_refusal_text(dec)
                gdn_abs_flags.append(flag)
                gdn_preds.append(
                    "I don't know; the conversation does not provide enough information." if bool(pa >= gdn_th) else dec
                )
    gdn_ms = (time.perf_counter() - t0) * 1000.0 / float(len(test_items))
    all_preds["10b-Qwen3-GatedDeltaNet-Adapter"] = gdn_preds
    arms_out["10b-Qwen3-GatedDeltaNet-Adapter"] = _score_b2_responses(
        test_items,
        gdn_preds,
        gdn_abs_flags,
        gdn_ppl,
        ppl_base,
        extra_context_tokens=0.0,
        query_latency_ms=gdn_ms,
        params=gdn_meta["params"],
    )
    arms_out["10b-Qwen3-GatedDeltaNet-Adapter"]["train_wall_clock_s"] = gdn_meta["wall_clock_s"]
    arms_out["10b-Qwen3-GatedDeltaNet-Adapter"]["peak_vram_bytes"] = gdn_meta["peak_vram_bytes"]
    arms_out["10b-Qwen3-GatedDeltaNet-Adapter"]["abstain_thresh"] = float(gdn_th)
    print(f"[task_b2] GatedDeltaNet-Adapter done (train {gdn_meta['wall_clock_s']:.1f}s)", flush=True)
    del gdn_mdl

    # 4. 10b-Qwen3-IMMv2-Hybrid (~1.20M params)
    imm_mdl = IMMv2HybridAdapterB2(
        d_qwen=int(gates["qwen_hidden_size"]),
        d_model=int(gates["b2_d_model"]),
        d_obs=int(gates["b2_d_obs"]),
        d_m=int(gates["b2_d_m"]),
        k_cab=int(gates["b2_k_cab"]),
        m_kv=int(gates["b2_m_kv"]),
        p_prefix=int(gates["b2_p_prefix"]),
    )
    imm_mdl, imm_meta = _train_b2_adapter(
        "10b-Qwen3-IMMv2-Hybrid",
        imm_mdl,
        train_items,
        val_items,
        gen_chat_train,
        unique_turn_hmid,
        qwen,
        gates,
        seed,
        37,
        device,
    )
    print(f"[task_b2] IMMv2-Hybrid trained ({imm_meta['wall_clock_s']:.1f}s)", flush=True)
    scan_cfg = _tune_immv2_scan_on_val(imm_mdl, val_items, unique_turn_hmid, qwen, gates, device)
    imm_th = _tune_abstain_thresh_on_val(imm_mdl, val_items, unique_turn_hmid, gates, device, scan_cfg=scan_cfg)
    imm_ppl = _compute_gen_chat_ppl(
        qwen, l_split, gen_chat_test, imm_mdl, test_items, unique_turn_hmid, device, scan_cfg=scan_cfg
    )

    imm_preds: list[str] = []
    imm_abs_flags: list[bool] = []
    diag_list: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    imm_mdl.eval()
    with torch.no_grad():
        for s0 in range(0, len(test_items), 32):
            chunk = test_items[s0 : s0 + 32]
            th, ts, tm, _, qp = prepare_b2_inputs(chunk, unique_turn_hmid, device)
            out = imm_mdl(th, ts, qp, turn_mask=tm, return_diagnostics=True, **scan_cfg)
            p_abs = torch.sigmoid(out["abs_logit"]).cpu().numpy()
            decs = split_greedy_decode(qwen, tok, l_split, [it["q_ids"] for it in chunk], out["s_pref"], max_new, device)
            for bi, (dec, pa) in enumerate(zip(decs, p_abs)):
                flag = bool(pa >= imm_th) or _is_refusal_text(dec)
                imm_abs_flags.append(flag)
                imm_preds.append(
                    "I don't know; the conversation does not provide enough information." if bool(pa >= imm_th) else dec
                )
                diag_list.append(
                    {
                        "cusum_spikes": out["cusum_spikes"][bi].cpu(),
                        "cusum_triggers": out["cusum_triggers"][bi].cpu(),
                        "write_gates": out["write_gates"][bi].cpu(),
                        "chi2_pass": out["chi2_pass"][bi].cpu(),
                        "active_cabs": int(out["active_cabs"][bi].item()),
                        "resp_seq": out["resp_seq"][bi].cpu(),
                        "xray_meta": chunk[bi]["xray_meta"],
                        "qtype": chunk[bi]["gt_meta"]["question_type"],
                        "is_abs": chunk[bi]["gt_meta"]["is_abs"],
                    }
                )
    imm_ms = (time.perf_counter() - t0) * 1000.0 / float(len(test_items))
    all_preds["10b-Qwen3-IMMv2-Hybrid"] = imm_preds
    arms_out["10b-Qwen3-IMMv2-Hybrid"] = _score_b2_responses(
        test_items,
        imm_preds,
        imm_abs_flags,
        imm_ppl,
        ppl_base,
        extra_context_tokens=0.0,
        query_latency_ms=imm_ms,
        params=imm_meta["params"],
    )
    arms_out["10b-Qwen3-IMMv2-Hybrid"]["train_wall_clock_s"] = imm_meta["wall_clock_s"]
    arms_out["10b-Qwen3-IMMv2-Hybrid"]["peak_vram_bytes"] = imm_meta["peak_vram_bytes"]
    arms_out["10b-Qwen3-IMMv2-Hybrid"]["abstain_thresh"] = float(imm_th)
    arms_out["10b-Qwen3-IMMv2-Hybrid"]["scan_cfg"] = scan_cfg

    # Assert strict B2 parameter parity within ±5%
    p_gdn = arms_out["10b-Qwen3-GatedDeltaNet-Adapter"]["params"]["trainable"]
    p_imm = arms_out["10b-Qwen3-IMMv2-Hybrid"]["params"]["trainable"]
    rel_diff = abs(p_gdn - p_imm) / float(max(p_gdn, p_imm))
    assert rel_diff <= 0.05, f"B2 param mismatch: {p_gdn} vs {p_imm} ({rel_diff:.4f})"

    # Capture 6 real side-by-side Qwen3 generated responses (2 knowledge-update, 2 multi-session, 2 _abs)
    sample_indices: list[int] = []
    for target_type, target_abs in (("knowledge-update", False), ("multi-session", False), (None, True)):
        picked = 0
        for idx, it in enumerate(test_items):
            gt = it["gt_meta"]
            if target_abs and gt["is_abs"]:
                sample_indices.append(idx)
                picked += 1
            elif (not target_abs) and (not gt["is_abs"]) and gt["question_type"] == target_type:
                sample_indices.append(idx)
                picked += 1
            if picked >= 2:
                break

    side_by_side = []
    for idx in sample_indices:
        gt = test_items[idx]["gt_meta"]
        side_by_side.append(
            {
                "question_id": gt["question_id"],
                "question_type": gt["question_type"],
                "is_abs": gt["is_abs"],
                "question": gt["question"],
                "gold_answer": gt["gold_answer"],
                "stale_candidates": gt["stale_candidates"],
                "responses": {arm: all_preds[arm][idx] for arm in all_preds},
            }
        )

    del imm_mdl, qwen
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "arms": arms_out,
        "side_by_side_examples": side_by_side,
        "xray_b2": diag_list,
        "zero_prefix_ce_diff": float(zero_prefix_ce_diff),
    }
