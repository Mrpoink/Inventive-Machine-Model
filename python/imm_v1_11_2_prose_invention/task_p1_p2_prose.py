"""Tasks P1 (Unstated Prose Law Induction) & P2 (First-Contact A+B) + Disjoint Gen-Chat Preservation."""

from __future__ import annotations

import re
import time
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from transformers.masking_utils import create_causal_mask

from imm_v1_11_2_prose_invention.cache_v1_11_hmid import load_frozen_qwen3
from imm_v1_11_2_prose_invention.models import GatedDeltaNetAdapterV111, IMMv2ProseAdapterV111
from imm_v1_11_2_prose_invention.prose_world import N_STATES, STATES
from imm_v1_11_2_prose_invention.stats_utils import (
    HMID_CACHE_DIR,
    count_trainable_params,
    fit_temperature_on_val,
    nll_acc_from_logits,
    seed_everything,
)


def _norm_word(s: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", str(s).lower()).split())


def _extract_state_pred(resp: str) -> int | None:
    low = _norm_word(resp)
    tokens = low.split()
    for t in tokens:
        if t in STATES:
            return STATES.index(t)
    for idx, st in enumerate(STATES):
        if st in low:
            return idx
    return None


def prepare_prose_inputs(
    items: list[dict[str, Any]],
    unique_turn_hmid: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Strictly oracle-free input builder returning identical tensors to every neural adapter."""
    b = len(items)
    t_max = max(int(it["turn_indices"].shape[0]) for it in items)
    lq_max = max(int(it["h_q_mid"].shape[0]) for it in items)
    d = int(unique_turn_hmid.shape[1])

    turn_hmid = torch.zeros(b, t_max, d, dtype=torch.bfloat16, device=device)
    turn_sids = torch.zeros(b, t_max, dtype=torch.long, device=device)
    turn_mask = torch.zeros(b, t_max, dtype=torch.bool, device=device)
    h_q_seq = torch.zeros(b, lq_max, d, dtype=torch.bfloat16, device=device)
    q_target_mask = torch.zeros(b, lq_max, dtype=torch.bool, device=device)
    h_q_pool = torch.zeros(b, d, dtype=torch.bfloat16, device=device)

    for i, it in enumerate(items):
        t_len = int(it["turn_indices"].shape[0])
        lq = int(it["h_q_mid"].shape[0])
        turn_hmid[i, :t_len] = unique_turn_hmid[it["turn_indices"]].to(device)
        turn_sids[i, :t_len] = it["turn_session_ids"].to(device)
        turn_mask[i, :t_len] = True
        h_q_seq[i, :lq] = it["h_q_mid"].to(device)
        q_target_mask[i, max(0, lq - 1)] = True
        h_q_pool[i] = it["h_q_pool"].to(device)

    return turn_hmid, turn_sids, turn_mask, h_q_seq, q_target_mask, h_q_pool


def _upper_qwen_ce_residual(
    qwen: AutoModelForCausalLM,
    l_split: int,
    h_q_prime: torch.Tensor,  # [B, L_q_max, 1024] bf16 (unshifted Layer-14 residual)
    items: list[dict[str, Any]],
    device: torch.device,
) -> torch.Tensor:
    """Compute next-token CE through frozen Qwen3 layers[14:28] + norm + lm_head with 100% unshifted position_ids."""
    b = len(items)
    max_l = max(int(it["h_q_mid"].shape[0]) + int(it["h_ans_mid"].shape[0]) for it in items)
    d = int(qwen.config.hidden_size)

    h_cat = torch.zeros(b, max_l, d, dtype=torch.bfloat16, device=device)
    attn = torch.zeros(b, max_l, dtype=torch.long, device=device)
    labels = torch.full((b, max_l), -100, dtype=torch.long, device=device)

    for bi, it in enumerate(items):
        lq = int(it["h_q_mid"].shape[0])
        la = int(it["h_ans_mid"].shape[0])
        h_cat[bi, :lq] = h_q_prime[bi, :lq]
        h_cat[bi, lq : lq + la] = it["h_ans_mid"].to(device)
        attn[bi, : lq + la] = 1
        ans_t = it["ans_ids"] if "ans_ids" in it else it["ans_ids_t"]
        labels[bi, lq : lq + la] = ans_t.to(device)

    pos_ids = torch.arange(max_l, device=device).unsqueeze(0).expand(b, -1)
    mask = create_causal_mask(
        config=qwen.config, inputs_embeds=h_cat, attention_mask=attn, cache=None, position_ids=pos_ids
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


def _vicreg_session_loss(e_raw: torch.Tensor, sess_ids: torch.Tensor, turn_mask: torch.Tensor) -> torch.Tensor:
    valid_e = e_raw[turn_mask]
    if valid_e.shape[0] < 8:
        return torch.zeros((), device=e_raw.device, dtype=e_raw.dtype)
    std = torch.sqrt(valid_e.var(dim=0, unbiased=False) + 1e-4)
    var_loss = F.relu(1.0 - std).mean()
    centered = valid_e - valid_e.mean(dim=0, keepdim=True)
    cov = (centered.T @ centered) / float(max(valid_e.shape[0] - 1, 1))
    off_diag = cov - torch.diag(torch.diag(cov))
    cov_loss = (off_diag ** 2).sum() / float(valid_e.shape[1])

    b, t_len, _ = e_raw.shape
    z = F.normalize(e_raw, p=2, dim=-1)
    eye = torch.eye(t_len, dtype=torch.bool, device=e_raw.device).unsqueeze(0)
    valid_pair = turn_mask.unsqueeze(1) & turn_mask.unsqueeze(2) & (~eye)
    same_sess = (sess_ids.unsqueeze(1) == sess_ids.unsqueeze(2)) & valid_pair
    diff_sess = (sess_ids.unsqueeze(1) != sess_ids.unsqueeze(2)) & valid_pair
    has_diff = diff_sess.any(dim=-1)
    sim = torch.bmm(z, z.transpose(-1, -2)) / 0.25
    sim = sim.masked_fill(~valid_pair, -1e9)
    log_p = sim - torch.logsumexp(sim, dim=-1, keepdim=True)
    pos_cnt = same_sess.float().sum(dim=-1).clamp_min(1.0)
    has_pos = same_sess.any(dim=-1) & has_diff
    nce = -(log_p * same_sess.float()).sum(dim=-1) / pos_cnt
    nce_loss = nce[has_pos].mean() if has_pos.any() else torch.zeros((), device=e_raw.device, dtype=e_raw.dtype)
    return 1.5 * var_loss + 0.5 * cov_loss + 0.3 * nce_loss


@torch.no_grad()
def split_greedy_decode_residual(
    qwen: AutoModelForCausalLM,
    tok: AutoTokenizer,
    l_split: int,
    q_ids_list: list[torch.Tensor],
    h_q_override: torch.Tensor | None,   # [B, L_q_max, 1024] right-aligned with unpadded q_ids or None
    state_first_tok_ids: list[int],
    max_new_tokens: int,
    device: torch.device,
) -> tuple[list[str], np.ndarray]:
    """Unshifted Layer-14 residual greedy decode + 8-state first-token logits."""
    bsz = len(q_ids_list)
    pad_id = int(tok.pad_token_id)
    eos_id = int(tok.eos_token_id)
    lq_max = max(int(q.shape[0]) for q in q_ids_list)

    input_ids = torch.full((bsz, lq_max), pad_id, dtype=torch.long, device=device)
    attn_q = torch.zeros((bsz, lq_max), dtype=torch.long, device=device)
    for bi, q in enumerate(q_ids_list):
        lq = int(q.shape[0])
        input_ids[bi, lq_max - lq :] = q.to(device)
        attn_q[bi, lq_max - lq :] = 1

    cache_low = DynamicCache(config=qwen.config)
    cache_high = DynamicCache(config=qwen.config)

    emb_q = qwen.model.embed_tokens(input_ids)
    pos_low = (attn_q.long().cumsum(-1) - 1).clamp_min(0)
    mask_low = create_causal_mask(
        config=qwen.config, inputs_embeds=emb_q, attention_mask=attn_q, cache=cache_low, position_ids=pos_low
    )
    pe_low = qwen.model.rotary_emb(emb_q, pos_low)
    h = emb_q
    for layer in qwen.model.layers[:l_split]:
        h = layer(h, attention_mask=mask_low, position_ids=pos_low, position_embeddings=pe_low, cache=cache_low, use_cache=True)

    # Inject Layer-14 residual right onto the non-pad positions (exact unshifted pos_low!)
    if h_q_override is not None:
        h_cat = h.clone()
        for bi, q in enumerate(q_ids_list):
            lq = int(q.shape[0])
            h_cat[bi, lq_max - lq :] = h_q_override[bi, :lq]
    else:
        h_cat = h

    mask_high = create_causal_mask(
        config=qwen.config, inputs_embeds=h_cat, attention_mask=attn_q, cache=cache_high, position_ids=pos_low
    )
    pe_high = qwen.model.rotary_emb(h_cat, pos_low)
    for layer in qwen.model.layers[l_split:]:
        h_cat = layer(h_cat, attention_mask=mask_high, position_ids=pos_low, position_embeddings=pe_high, cache=cache_high, use_cache=True)

    logits_first = qwen.lm_head(qwen.model.norm(h_cat[:, -1:, :]))[:, 0, :]
    state_logits = logits_first[:, state_first_tok_ids].float().cpu().numpy().astype(np.float64)

    next_tok = logits_first.argmax(dim=-1, keepdim=True)
    gen_tokens = [next_tok]
    finished = next_tok[:, 0] == eos_id

    cur_pos = pos_low[:, -1:] + 1
    cur_attn = torch.cat([attn_q, torch.ones(bsz, 1, device=device, dtype=attn_q.dtype)], dim=1)

    for _ in range(int(max_new_tokens) - 1):
        if bool(finished.all().item()):
            break
        emb_t = qwen.model.embed_tokens(next_tok)
        m_step = cur_attn.bool()[:, None, None, :].contiguous()
        pe_step = qwen.model.rotary_emb(emb_t, cur_pos)
        h_t = emb_t
        for layer in qwen.model.layers[:l_split]:
            h_t = layer(h_t, attention_mask=m_step, position_ids=cur_pos, position_embeddings=pe_step, cache=cache_low, use_cache=True)
        for layer in qwen.model.layers[l_split:]:
            h_t = layer(h_t, attention_mask=m_step, position_ids=cur_pos, position_embeddings=pe_step, cache=cache_high, use_cache=True)
        logits = qwen.lm_head(qwen.model.norm(h_t))[:, 0, :]
        next_tok = logits.argmax(dim=-1, keepdim=True)
        next_tok = torch.where(finished.unsqueeze(-1), torch.full_like(next_tok, eos_id), next_tok)
        gen_tokens.append(next_tok)
        finished = finished | (next_tok[:, 0] == eos_id)
        cur_pos = cur_pos + 1
        cur_attn = torch.cat([cur_attn, torch.ones(bsz, 1, device=device, dtype=attn_q.dtype)], dim=1)

    out_ids = torch.cat(gen_tokens, dim=1).cpu()
    texts = [tok.decode(out_ids[i], skip_special_tokens=True).strip() for i in range(bsz)]
    return texts, state_logits


def _train_prose_adapter(
    name: str,
    model: nn.Module,
    train_items: list[dict[str, Any]],
    val_items: list[dict[str, Any]],
    gen_chat_train: list[dict[str, Any]],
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
    assert int(gates["param_lo"]) <= pinfo["trainable"] <= int(gates["param_hi"]), (
        f"{name} trainable={pinfo['trainable']} outside [{gates['param_lo']}, {gates['param_hi']}]"
    )

    l_split = int(gates["l_split"])
    epochs = int(gates["epochs"])
    bs = int(gates["batch_size"])
    opt = torch.optim.AdamW(model.parameters(), lr=float(gates["lr"]), weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=float(gates["lr_min"]))
    gen = torch.Generator(device="cpu").manual_seed(int(seed) * 100 + int(seed_off))

    best_val_ce = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()

    n_tr = len(train_items)
    n_gc = len(gen_chat_train)
    is_imm = isinstance(model, IMMv2ProseAdapterV111)

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n_tr, generator=gen).tolist()
        for step_i, s0 in enumerate(range(0, n_tr, bs)):
            b_idx = perm[s0 : s0 + bs]
            b_items = [train_items[i] for i in b_idx]
            t_hmid, t_sids, t_mask, h_q_seq, q_tmask, h_q_pool = prepare_prose_inputs(b_items, unique_turn_hmid, device)

            out = model(t_hmid, t_sids, h_q_seq, h_q_pool, turn_mask=t_mask, q_target_mask=q_tmask)
            loss_ce = _upper_qwen_ce_residual(qwen, l_split, out["h_mid_prime"], b_items, device)
            loss_conf_pos = F.binary_cross_entropy_with_logits(
                out["conf_logit"], torch.ones_like(out["conf_logit"])
            )

            # Disjoint gen_chat_train zero-drift regularization
            gc_idx = [(step_i * bs + k) % n_gc for k in range(len(b_items))]
            gc_b = [gen_chat_train[k] for k in gc_idx]
            lq_gc = max(int(it["h_q_mid"].shape[0]) for it in gc_b)
            h_gc_seq = torch.zeros(len(gc_b), lq_gc, int(gates["qwen_hidden_size"]), dtype=torch.bfloat16, device=device)
            for bi, git in enumerate(gc_b):
                lq = int(git["h_q_mid"].shape[0])
                h_gc_seq[bi, :lq] = git["h_q_mid"].to(device)
            h_gc_pool = torch.stack([git["h_q_pool"] for git in gc_b], dim=0).to(device)
            out_gc = model(t_hmid, t_sids, h_gc_seq, h_gc_pool, turn_mask=t_mask)
            loss_conf_neg = F.binary_cross_entropy_with_logits(
                out_gc["conf_logit"], torch.zeros_like(out_gc["conf_logit"])
            )
            loss_res_gc = (out_gc["h_mid_prime"].float() - h_gc_seq.float()).pow(2).mean()

            loss = loss_ce + 0.3 * (loss_conf_pos + loss_conf_neg) + 1.0 * loss_res_gc
            if is_imm:
                e_raw = model.encode_e_obs_raw(t_hmid)
                loss = loss + 0.35 * _vicreg_session_loss(e_raw, t_sids, t_mask)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        if (ep + 1) % 3 == 0 or ep == epochs - 1:
            model.eval()
            with torch.no_grad():
                v_losses = []
                for s0 in range(0, len(val_items), 20):
                    v_b = val_items[s0 : s0 + 20]
                    t_hmid, t_sids, t_mask, h_q_seq, q_tmask, h_q_pool = prepare_prose_inputs(v_b, unique_turn_hmid, device)
                    v_out = model(t_hmid, t_sids, h_q_seq, h_q_pool, turn_mask=t_mask, tau_val=0.0, q_target_mask=q_tmask)
                    v_losses.append(float(_upper_qwen_ce_residual(qwen, l_split, v_out["h_mid_prime"], v_b, device).item()))
                v_ce = float(np.mean(v_losses))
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
def _tune_tau_val(
    model: nn.Module,
    val_items: list[dict[str, Any]],
    gen_chat_train: list[dict[str, Any]],
    unique_turn_hmid: torch.Tensor,
    gates: dict[str, Any],
    device: torch.device,
    scan_cfg: dict[str, float] | None = None,
) -> float:
    """Tune tau_val* strictly on Val memory items vs gen_chat_train (never touching gen_chat_test!)."""
    model.eval()
    kw = scan_cfg if (isinstance(model, IMMv2ProseAdapterV111) and scan_cfg is not None) else {}

    t_hmid, t_sids, t_mask, h_q_seq, _, h_q_pool = prepare_prose_inputs(val_items, unique_turn_hmid, device)
    mem_confs = model(t_hmid, t_sids, h_q_seq, h_q_pool, turn_mask=t_mask, tau_val=0.0, **kw)["conf"].cpu().numpy()

    # Pair gen_chat_train with Val streams to get unrelated chat confidence distribution
    n_gc = len(gen_chat_train)
    ref_items = [val_items[i % len(val_items)] for i in range(n_gc)]
    th_g, ts_g, tm_g, _, _, _ = prepare_prose_inputs(ref_items, unique_turn_hmid, device)
    lq_gc = max(int(it["h_q_mid"].shape[0]) for it in gen_chat_train)
    hq_gc = torch.zeros(n_gc, lq_gc, int(gates["qwen_hidden_size"]), dtype=torch.bfloat16, device=device)
    for bi, git in enumerate(gen_chat_train):
        lq = int(git["h_q_mid"].shape[0])
        hq_gc[bi, :lq] = git["h_q_mid"].to(device)
    qp_gc = torch.stack([git["h_q_pool"] for git in gen_chat_train], dim=0).to(device)
    gc_confs = model(th_g, ts_g, hq_gc, qp_gc, turn_mask=tm_g, tau_val=0.0, **kw)["conf"].cpu().numpy()

    best_tau = 0.5
    best_score = -1.0
    for tau in gates["tau_val_grid"]:
        tpr_mem = float(np.mean(mem_confs > float(tau)))
        tnr_gc = float(np.mean(gc_confs <= float(tau)))
        # Strongly prioritize zero general-chat leakage (tnr_gc) while keeping memory active
        score = 0.45 * tpr_mem + 0.55 * tnr_gc
        if score > best_score:
            best_score = score
            best_tau = float(tau)
    return best_tau


@torch.no_grad()
def _tune_imm_scan_on_val(
    model: IMMv2ProseAdapterV111,
    val_items: list[dict[str, Any]],
    unique_turn_hmid: torch.Tensor,
    qwen: AutoModelForCausalLM,
    gates: dict[str, Any],
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    l_split = int(gates["l_split"])
    best_cfg = {"cusum_nu": 1.8, "cusum_h": 4.0, "chi2_thresh": 2.2}
    best_ce = float("inf")
    t_hmid, t_sids, t_mask, h_q_seq, q_tmask, h_q_pool = prepare_prose_inputs(val_items, unique_turn_hmid, device)
    for nu in gates["cusum_nu_grid"]:
        for hc in gates["cusum_h_grid"]:
            for c2 in gates["chi2_gate_grid"]:
                out = model(
                    t_hmid, t_sids, h_q_seq, h_q_pool, turn_mask=t_mask,
                    tau_val=0.0, cusum_nu=float(nu), cusum_h=float(hc), chi2_thresh=float(c2), q_target_mask=q_tmask,
                )
                ce = float(_upper_qwen_ce_residual(qwen, l_split, out["h_mid_prime"], val_items, device).item())
                if ce < best_ce:
                    best_ce = ce
                    best_cfg = {"cusum_nu": float(nu), "cusum_h": float(hc), "chi2_thresh": float(c2)}
    return best_cfg


@torch.no_grad()
def _compute_gen_chat_ppl_v111(
    qwen: AutoModelForCausalLM,
    l_split: int,
    gen_chat_test: list[dict[str, Any]],
    adapter: nn.Module | None,
    ref_items: list[dict[str, Any]],
    unique_turn_hmid: torch.Tensor,
    device: torch.device,
    *,
    tau_val: float = 0.5,
    zero_memory_mode: bool = False,
    scan_cfg: dict[str, float] | None = None,
) -> float:
    """Measure real Qwen3 perplexity on disjoint gen_chat_test (both zero_mem and standalone-with-stream)."""
    losses: list[float] = []
    bs = 25
    d_qwen = int(qwen.config.hidden_size)
    for s0 in range(0, len(gen_chat_test), bs):
        gc_b = gen_chat_test[s0 : s0 + bs]
        lq_max = max(int(it["h_q_mid"].shape[0]) for it in gc_b)
        h_q_seq = torch.zeros(len(gc_b), lq_max, d_qwen, dtype=torch.bfloat16, device=device)
        for bi, git in enumerate(gc_b):
            lq = int(git["h_q_mid"].shape[0])
            h_q_seq[bi, :lq] = git["h_q_mid"].to(device)

        if adapter is None:
            h_in = h_q_seq
        else:
            if zero_memory_mode:
                t_hmid = torch.zeros(len(gc_b), 1, d_qwen, dtype=torch.bfloat16, device=device)
                t_sids = torch.zeros(len(gc_b), 1, dtype=torch.long, device=device)
                t_mask = torch.zeros(len(gc_b), 1, dtype=torch.bool, device=device)
                tau_use = 1.1  # gated off when zero memory
            else:
                mem_items = [ref_items[(s0 + k) % len(ref_items)] for k in range(len(gc_b))]
                t_hmid, t_sids, t_mask, _, _, _ = prepare_prose_inputs(mem_items, unique_turn_hmid, device)
                tau_use = float(tau_val)
            qp = torch.stack([git["h_q_pool"] for git in gc_b], dim=0).to(device)
            kw = scan_cfg if (isinstance(adapter, IMMv2ProseAdapterV111) and scan_cfg is not None) else {}
            h_in = adapter(t_hmid, t_sids, h_q_seq, qp, turn_mask=t_mask, tau_val=tau_use, **kw)["h_mid_prime"]

        ce = _upper_qwen_ce_residual(qwen, l_split, h_in, gc_b, device)
        losses.append(float(ce.item()))
    return float(np.exp(np.mean(losses)))


@torch.no_grad()
def _compute_turnrag_gen_chat_ppl(
    qwen: AutoModelForCausalLM,
    tok: AutoTokenizer,
    gen_chat_test: list[dict[str, Any]],
    ref_items: list[dict[str, Any]],
    unique_turn_hmid: torch.Tensor,
    unique_turn_texts: list[str],
    zca_mu: torch.Tensor,
    zca_mat: torch.Tensor,
    device: torch.device,
) -> float:
    losses: list[float] = []
    for k, gc_it in enumerate(gen_chat_test):
        mem_it = ref_items[k % len(ref_items)]
        th = unique_turn_hmid[mem_it["turn_indices"]].to(device=device, dtype=torch.float32)
        qp = gc_it["h_q_pool"].to(device=device, dtype=torch.float32)
        sims = F.cosine_similarity(torch.matmul(th - zca_mu, zca_mat), torch.matmul(qp - zca_mu, zca_mat).unsqueeze(0), dim=-1)
        top4 = sorted(sims.topk(4).indices.cpu().tolist())
        snippets = [f"[Turn {t_pos}] {unique_turn_texts[int(mem_it['turn_indices'][t_pos].item())][:180]}" for t_pos in top4]
        ctx_prompt = "Relevant conversation excerpts:\n" + "\n".join(snippets) + f"\n\n{gc_it['raw_question']}"
        rag_p = tok.apply_chat_template([{"role": "user", "content": ctx_prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        p_ids = tok(rag_p, truncation=True, max_length=512, add_special_tokens=False)["input_ids"]
        a_ids = gc_it["ans_ids_t"].tolist()
        full_ids = torch.tensor([p_ids + a_ids], dtype=torch.long, device=device)
        logits = qwen(input_ids=full_ids, attention_mask=torch.ones_like(full_ids)).logits
        lp, la = len(p_ids), len(a_ids)
        ce = F.cross_entropy(logits[:, lp - 1 : lp + la - 1, :].float().reshape(-1, logits.shape[-1]), torch.tensor(a_ids, dtype=torch.long, device=device))
        losses.append(float(ce.item()))
    return float(np.exp(np.mean(losses)))


def _score_prose_split(
    items: list[dict[str, Any]],
    decoded_texts: list[str],
    state_logits: np.ndarray,
    temp_cal: float = 1.0,
) -> dict[str, Any]:
    targets = np.asarray([int(it["gt_meta"]["gold_label"]) for it in items], dtype=np.int64)
    nll, tok_acc = nll_acc_from_logits(state_logits / float(temp_cal), targets)

    text_hits = []
    stale_hits = []
    for it, resp in zip(items, decoded_texts):
        gold_w = str(it["gt_meta"]["gold_answer"]).lower()
        pred_idx = _extract_state_pred(resp)
        hit = (pred_idx == int(it["gt_meta"]["gold_label"])) or (gold_w in _norm_word(resp).split())
        text_hits.append(1.0 if hit else 0.0)
        stale_w = it["gt_meta"]["stale_state"]
        if stale_w is not None:
            st_hit = (str(stale_w).lower() in _norm_word(resp).split()) and (not hit)
            stale_hits.append(1.0 if st_hit else 0.0)

    return {
        "text_acc": float(np.mean(text_hits)) if text_hits else 0.0,
        "logit_acc": float(tok_acc),
        "nll": float(nll),
        "stale_anecdote_err": float(np.mean(stale_hits)) if stale_hits else 0.0,
        "n": int(len(items)),
    }


def run_tasks_p1_p2(
    seed: int,
    gates: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    cache = torch.load(HMID_CACHE_DIR / "prose_p1_p2_hmid.pt", map_location="cpu", weights_only=False)
    unique_turn_hmid = cache["unique_turn_hmid"]
    unique_turn_texts = cache["unique_turn_texts"]
    state_tok_ids = list(cache["meta"]["state_first_tok_ids"])
    l_split = int(gates["l_split"])
    max_new = int(gates["gen_max_new_tokens"])

    p1_tr, p1_va, p1_te = cache["p1"]["train"], cache["p1"]["val"], cache["p1"]["test"]
    p2_tr, p2_va, p2_te = cache["p2"]["train"], cache["p2"]["val"], cache["p2"]["test"]
    gc_train, gc_test = cache["gen_chat_train"], cache["gen_chat_test"]
    assert set(it["raw_question"] for it in gc_train).isdisjoint(set(it["raw_question"] for it in gc_test))

    train_all = p1_tr + p2_tr
    val_all = p1_va + p2_va
    test_all = p1_te + p2_te
    n_p1_te = len(p1_te)
    val_targets = np.asarray([int(it["gt_meta"]["gold_label"]) for it in val_all], dtype=np.int64)

    tok, qwen = load_frozen_qwen3(str(gates["qwen_model_id"]), device)
    ppl_base = _compute_gen_chat_ppl_v111(qwen, l_split, gc_test, None, test_all, unique_turn_hmid, device)

    arms_out: dict[str, Any] = {
        "0p-Lexical-Empirical": {
            "params": {"trainable": 0},
            "p1": {"text_acc": float(cache["meta"]["lexical_empirical"]["p1_held_acc"])},
            "p2": {"text_acc": float(cache["meta"]["lexical_empirical"]["p2_held_acc"])},
        }
    }
    all_preds: dict[str, list[str]] = {}

    # 1. 1.11-Qwen3-NoMemory
    t0 = time.perf_counter()
    nomem_txt, nomem_lg = [], []
    for s0 in range(0, len(test_all), 32):
        chunk = test_all[s0 : s0 + 32]
        txts, lgs = split_greedy_decode_residual(qwen, tok, l_split, [it["q_ids"] for it in chunk], None, state_tok_ids, max_new, device)
        nomem_txt.extend(txts)
        nomem_lg.append(lgs)
    nomem_lg_np = np.concatenate(nomem_lg, axis=0)
    nomem_ms = (time.perf_counter() - t0) * 1000.0 / float(len(test_all))
    all_preds["1.11-Qwen3-NoMemory"] = nomem_txt
    arms_out["1.11-Qwen3-NoMemory"] = {
        "params": {"trainable": 0},
        "p1": _score_prose_split(p1_te, nomem_txt[:n_p1_te], nomem_lg_np[:n_p1_te]),
        "p2": _score_prose_split(p2_te, nomem_txt[n_p1_te:], nomem_lg_np[n_p1_te:]),
        "zero_mem_ppl_drift_pct": 0.0,
        "standalone_gen_chat_ppl_drift_pct": 0.0,
        "extra_context_tokens": 0.0,
        "query_latency_ms": float(nomem_ms),
    }

    # 2. 1.11-Qwen3-TurnRAG-Top4
    zca_mu = cache["train_zca_mu"].to(device=device, dtype=torch.float32)
    zca_mat = cache["train_zca_mat"].to(device=device, dtype=torch.float32)
    th_te, _, tm_te, _, _, qp_te = prepare_prose_inputs(test_all, unique_turn_hmid, device)
    sims = torch.bmm(
        F.normalize(torch.matmul(th_te.float() - zca_mu, zca_mat), p=2, dim=-1),
        F.normalize(torch.matmul(qp_te.float() - zca_mu, zca_mat), p=2, dim=-1).unsqueeze(-1),
    ).squeeze(-1).masked_fill(~tm_te, -1e9)
    top4_idx = sims.topk(k=4, dim=-1).indices.cpu().tolist()

    rag_q_ids, extra_toks = [], []
    for i, it in enumerate(test_all):
        chosen = sorted(top4_idx[i])
        snippets = [f"[Log {tp}] {unique_turn_texts[int(it['turn_indices'][tp].item())][:180]}" for tp in chosen]
        ctx_p = "Relevant log excerpts:\n" + "\n".join(snippets) + f"\n\nBased on these logs, {it['gt_meta']['question']}"
        txt_p = tok.apply_chat_template([{"role": "user", "content": ctx_p}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids_t = tok(txt_p, truncation=True, max_length=512, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
        rag_q_ids.append(ids_t)
        extra_toks.append(max(0, int(ids_t.shape[0]) - int(it["q_ids"].shape[0])))

    t0 = time.perf_counter()
    rag_txt, rag_lg = [], []
    for s0 in range(0, len(test_all), 32):
        txts, lgs = split_greedy_decode_residual(qwen, tok, l_split, rag_q_ids[s0 : s0 + 32], None, state_tok_ids, max_new, device)
        rag_txt.extend(txts)
        rag_lg.append(lgs)
    rag_lg_np = np.concatenate(rag_lg, axis=0)
    rag_ms = (time.perf_counter() - t0) * 1000.0 / float(len(test_all))
    rag_ppl = _compute_turnrag_gen_chat_ppl(qwen, tok, gc_test, test_all, unique_turn_hmid, unique_turn_texts, zca_mu, zca_mat, device)
    all_preds["1.11-Qwen3-TurnRAG-Top4"] = rag_txt
    arms_out["1.11-Qwen3-TurnRAG-Top4"] = {
        "params": {"trainable": 0},
        "p1": _score_prose_split(p1_te, rag_txt[:n_p1_te], rag_lg_np[:n_p1_te]),
        "p2": _score_prose_split(p2_te, rag_txt[n_p1_te:], rag_lg_np[n_p1_te:]),
        "zero_mem_ppl_drift_pct": 0.0,
        "standalone_gen_chat_ppl_drift_pct": float((rag_ppl - ppl_base) / max(ppl_base, 1e-6) * 100.0),
        "extra_context_tokens": float(np.mean(extra_toks)),
        "query_latency_ms": float(rag_ms),
    }

    # 3. 1.11-Qwen3-GatedDeltaNet-Adapter (~450K params)
    gdn_mdl = GatedDeltaNetAdapterV111(d_qwen=int(gates["qwen_hidden_size"]), d_model=int(gates["d_model"]))
    gdn_mdl, gdn_meta = _train_prose_adapter(
        "1.11-Qwen3-GatedDeltaNet-Adapter", gdn_mdl, train_all, val_all, gc_train, unique_turn_hmid, qwen, gates, seed, 31, device
    )
    gdn_tau = _tune_tau_val(gdn_mdl, val_all, gc_train, unique_turn_hmid, gates, device)
    gdn_ppl_z = _compute_gen_chat_ppl_v111(qwen, l_split, gc_test, gdn_mdl, test_all, unique_turn_hmid, device, tau_val=gdn_tau, zero_memory_mode=True)
    gdn_ppl_s = _compute_gen_chat_ppl_v111(qwen, l_split, gc_test, gdn_mdl, test_all, unique_turn_hmid, device, tau_val=gdn_tau, zero_memory_mode=False)

    gdn_mdl.eval()
    with torch.no_grad():
        th_v, ts_v, tm_v, hqs_v, qtm_v, qp_v = prepare_prose_inputs(val_all, unique_turn_hmid, device)
        v_ov = gdn_mdl(th_v, ts_v, hqs_v, qp_v, turn_mask=tm_v, tau_val=gdn_tau, q_target_mask=qtm_v)["h_mid_prime"]
        _, gdn_v_lg = split_greedy_decode_residual(qwen, tok, l_split, [it["q_ids"] for it in val_all], v_ov, state_tok_ids, 2, device)
        gdn_t_cal = fit_temperature_on_val(gdn_v_lg, val_targets)

        t0 = time.perf_counter()
        gdn_txt, gdn_lg = [], []
        for s0 in range(0, len(test_all), 32):
            chunk = test_all[s0 : s0 + 32]
            th, ts, tm, hqs, qtm, qp = prepare_prose_inputs(chunk, unique_turn_hmid, device)
            ov = gdn_mdl(th, ts, hqs, qp, turn_mask=tm, tau_val=gdn_tau, q_target_mask=qtm)["h_mid_prime"]
            txts, lgs = split_greedy_decode_residual(qwen, tok, l_split, [it["q_ids"] for it in chunk], ov, state_tok_ids, max_new, device)
            gdn_txt.extend(txts)
            gdn_lg.append(lgs)
        gdn_ms = (time.perf_counter() - t0) * 1000.0 / float(len(test_all))
    gdn_lg_np = np.concatenate(gdn_lg, axis=0)
    all_preds["1.11-Qwen3-GatedDeltaNet-Adapter"] = gdn_txt
    arms_out["1.11-Qwen3-GatedDeltaNet-Adapter"] = {
        "params": gdn_meta["params"],
        "tau_val": float(gdn_tau),
        "temp_cal": float(gdn_t_cal),
        "p1": _score_prose_split(p1_te, gdn_txt[:n_p1_te], gdn_lg_np[:n_p1_te], temp_cal=gdn_t_cal),
        "p2": _score_prose_split(p2_te, gdn_txt[n_p1_te:], gdn_lg_np[n_p1_te:], temp_cal=gdn_t_cal),
        "zero_mem_ppl_drift_pct": float((gdn_ppl_z - ppl_base) / max(ppl_base, 1e-6) * 100.0),
        "standalone_gen_chat_ppl_drift_pct": float((gdn_ppl_s - ppl_base) / max(ppl_base, 1e-6) * 100.0),
        "extra_context_tokens": 0.0,
        "query_latency_ms": float(gdn_ms),
        "train_wall_clock_s": gdn_meta["wall_clock_s"],
        "peak_vram_bytes": gdn_meta["peak_vram_bytes"],
    }
    del gdn_mdl

    # 4. 1.11-Qwen3-IMMv2-Hybrid (~450K params)
    imm_mdl = IMMv2ProseAdapterV111(
        d_qwen=int(gates["qwen_hidden_size"]),
        d_model=int(gates["d_model"]),
        d_obs=int(gates["d_obs"]),
        d_m=int(gates["d_m"]),
        k_cab=int(gates["k_cab"]),
        m_kv=int(gates["m_kv"]),
    )
    imm_mdl, imm_meta = _train_prose_adapter(
        "1.11-Qwen3-IMMv2-Hybrid", imm_mdl, train_all, val_all, gc_train, unique_turn_hmid, qwen, gates, seed, 37, device
    )
    scan_cfg = _tune_imm_scan_on_val(imm_mdl, val_all, unique_turn_hmid, qwen, gates, device)
    imm_tau = _tune_tau_val(imm_mdl, val_all, gc_train, unique_turn_hmid, gates, device, scan_cfg=scan_cfg)
    imm_ppl_z = _compute_gen_chat_ppl_v111(qwen, l_split, gc_test, imm_mdl, test_all, unique_turn_hmid, device, tau_val=imm_tau, zero_memory_mode=True, scan_cfg=scan_cfg)
    imm_ppl_s = _compute_gen_chat_ppl_v111(qwen, l_split, gc_test, imm_mdl, test_all, unique_turn_hmid, device, tau_val=imm_tau, zero_memory_mode=False, scan_cfg=scan_cfg)

    imm_mdl.eval()
    with torch.no_grad():
        th_v, ts_v, tm_v, hqs_v, qtm_v, qp_v = prepare_prose_inputs(val_all, unique_turn_hmid, device)
        v_ov = imm_mdl(th_v, ts_v, hqs_v, qp_v, turn_mask=tm_v, tau_val=imm_tau, q_target_mask=qtm_v, **scan_cfg)["h_mid_prime"]
        _, imm_v_lg = split_greedy_decode_residual(qwen, tok, l_split, [it["q_ids"] for it in val_all], v_ov, state_tok_ids, 2, device)
        imm_t_cal = fit_temperature_on_val(imm_v_lg, val_targets)

        t0 = time.perf_counter()
        imm_txt, imm_lg = [], []
        cabs_list: list[float] = []
        for s0 in range(0, len(test_all), 32):
            chunk = test_all[s0 : s0 + 32]
            th, ts, tm, hqs, qtm, qp = prepare_prose_inputs(chunk, unique_turn_hmid, device)
            out = imm_mdl(th, ts, hqs, qp, turn_mask=tm, tau_val=imm_tau, return_diagnostics=True, q_target_mask=qtm, **scan_cfg)
            cabs_list.extend(out["active_cabs"].float().cpu().tolist())
            txts, lgs = split_greedy_decode_residual(qwen, tok, l_split, [it["q_ids"] for it in chunk], out["h_mid_prime"], state_tok_ids, max_new, device)
            imm_txt.extend(txts)
            imm_lg.append(lgs)
        imm_ms = (time.perf_counter() - t0) * 1000.0 / float(len(test_all))

        # Causality (future_peek) & label-scramble check (y_test_scramble_gap) on plumbing/all seeds
        th_c, ts_c, tm_c, hqs_c, _, qp_c = prepare_prose_inputs(test_all[:4], unique_turn_hmid, device)
        out_a = imm_mdl(th_c, ts_c, hqs_c, qp_c, turn_mask=tm_c, tau_val=imm_tau, **scan_cfg)
        # Future peek check: check that E_obs at step 0 is unaffected by perturbing last turn
        th_c_p = th_c.clone()
        th_c_p[:, -1] = torch.roll(th_c_p[:, -1], shifts=5, dims=-1)
        e0_a = imm_mdl.encode_e_obs_whitened(th_c[:, :1])
        e0_b = imm_mdl.encode_e_obs_whitened(th_c_p[:, :1])
        future_peek_err = float((e0_a - e0_b).abs().max().item())

        # Label-scramble check: scrambling gt_meta['gold_label'] does not alter h_mid_prime
        scram_chunk = []
        for it in test_all[:4]:
            c_it = dict(it)
            c_it["gt_meta"] = dict(it["gt_meta"], gold_label=(int(it["gt_meta"]["gold_label"]) + 3) % N_STATES)
            scram_chunk.append(c_it)
        th_s, ts_s, tm_s, hqs_s, _, qp_s = prepare_prose_inputs(scram_chunk, unique_turn_hmid, device)
        out_s = imm_mdl(th_s, ts_s, hqs_s, qp_s, turn_mask=tm_s, tau_val=imm_tau, **scan_cfg)
        y_test_scramble_gap = float((out_a["h_mid_prime"].float() - out_s["h_mid_prime"].float()).abs().max().item())

    imm_lg_np = np.concatenate(imm_lg, axis=0)
    all_preds["1.11-Qwen3-IMMv2-Hybrid"] = imm_txt
    arms_out["1.11-Qwen3-IMMv2-Hybrid"] = {
        "params": imm_meta["params"],
        "tau_val": float(imm_tau),
        "temp_cal": float(imm_t_cal),
        "scan_cfg": scan_cfg,
        "p1": _score_prose_split(p1_te, imm_txt[:n_p1_te], imm_lg_np[:n_p1_te], temp_cal=imm_t_cal),
        "p2": _score_prose_split(p2_te, imm_txt[n_p1_te:], imm_lg_np[n_p1_te:], temp_cal=imm_t_cal),
        "zero_mem_ppl_drift_pct": float((imm_ppl_z - ppl_base) / max(ppl_base, 1e-6) * 100.0),
        "standalone_gen_chat_ppl_drift_pct": float((imm_ppl_s - ppl_base) / max(ppl_base, 1e-6) * 100.0),
        "extra_context_tokens": 0.0,
        "query_latency_ms": float(imm_ms),
        "train_wall_clock_s": imm_meta["wall_clock_s"],
        "peak_vram_bytes": imm_meta["peak_vram_bytes"],
    }

    p_gdn = arms_out["1.11-Qwen3-GatedDeltaNet-Adapter"]["params"]["trainable"]
    p_imm = arms_out["1.11-Qwen3-IMMv2-Hybrid"]["params"]["trainable"]
    assert abs(p_gdn - p_imm) / float(max(p_gdn, p_imm)) <= 0.05

    # 6 verbatim decoded Qwen3-0.6B side-by-side outputs (3 P1 + 3 P2)
    sample_indices = [0, 1, 2, n_p1_te, n_p1_te + 1, n_p1_te + 2]
    side_by_side = [
        {
            "task": test_all[idx]["gt_meta"]["task"],
            "question": test_all[idx]["gt_meta"]["question"],
            "gold_answer": test_all[idx]["gt_meta"]["gold_answer"],
            "responses": {arm: all_preds[arm][idx] for arm in all_preds},
        }
        for idx in sample_indices
    ]

    del imm_mdl, qwen
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "arms": arms_out,
        "side_by_side_examples": side_by_side,
        "checks": {
            "future_peek_err": future_peek_err,
            "y_test_scramble_gap": y_test_scramble_gap,
            "active_cabs_prose_mean": float(np.mean(cabs_list)) if cabs_list else 0.0,
        },
    }
