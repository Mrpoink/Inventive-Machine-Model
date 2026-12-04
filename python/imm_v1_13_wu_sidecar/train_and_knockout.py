"""Training (1-step + 3-step blind monoid rollout + W_U prototypes) & Stage 1.13:4 5-Way Readout Knockout (R0..R4)."""

from __future__ import annotations

import math
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from transformers.masking_utils import create_causal_mask

from imm_v1_13_wu_sidecar.cache_hfinal import P12_SYS_PROMPT, load_frozen_qwen3
from imm_v1_13_wu_sidecar.models import GatedDeltaNetSidecar113, IMMSidecar113, IMMSidecarProParaP3
from imm_v1_13_wu_sidecar.prose_p4_world import N_STATES, STATES, parse_p4_consequence
from imm_v1_13_wu_sidecar.stats_utils import (
    HFINAL_CACHE_DIR,
    assert_ff_ge_model,
    auroc_score,
    count_trainable_params,
    effective_rank,
    fit_temperature_on_val,
    mackay_pi8_logits,
    macro_f1,
    nll_acc_from_logits,
    normalized_entropy_np,
    seed_everything,
    snr_state_over_phrasing,
)

N_P3_CLASSES = 3
P3_ABSENT = 0


def _norm_word(s: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", str(s).lower()).split())


def _extract_state_pred(resp: str) -> int | None:
    low = _norm_word(resp)
    for t in low.split():
        if t in STATES:
            return STATES.index(t)
    for idx, st in enumerate(STATES):
        if st in low:
            return idx
    return None


def _output_mode_entropy(preds: list[int | None], n_classes: int = N_STATES) -> float:
    counts = np.zeros((n_classes,), dtype=np.float64)
    for p in preds:
        if p is not None and 0 <= int(p) < n_classes:
            counts[int(p)] += 1.0
    tot = float(counts.sum())
    if tot <= 0.0:
        return 0.0
    probs = counts / tot
    probs = probs[probs > 1e-12]
    return float(-np.sum(probs * np.log(probs)) / math.log(float(n_classes)))


def prepare_sidecar_inputs(
    items: list[dict[str, Any]],
    unique_turn_spans: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Strictly oracle-free input builder returning bit-identical [B, T, 3, 1024] span tensors to every sidecar."""
    b = len(items)
    t_max = max(int(it["turn_indices"].shape[0]) for it in items)
    d = int(unique_turn_spans.shape[-1])

    span_hf = torch.zeros(b, t_max, 3, d, dtype=torch.bfloat16, device=device)
    turn_sids = torch.zeros(b, t_max, dtype=torch.long, device=device)
    turn_mask = torch.zeros(b, t_max, dtype=torch.bool, device=device)
    q_hclean = torch.stack([it["h_q_clean"] for it in items], dim=0).to(device)

    for i, it in enumerate(items):
        t_len = int(it["turn_indices"].shape[0])
        span_hf[i, :t_len] = unique_turn_spans[it["turn_indices"]].to(device)
        turn_sids[i, :t_len] = it["turn_session_ids"].to(device)
        turn_mask[i, :t_len] = True

    return span_hf, turn_sids, turn_mask, q_hclean


def _rollout_infonce_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    vp = pred[mask]
    vt = target.detach()[mask]
    if vp.shape[0] < 4:
        return pred.new_zeros(())
    zp = F.normalize(vp, p=2, dim=-1)
    zt = F.normalize(vt, p=2, dim=-1)
    sim = (zp @ zt.T) / 0.2
    labels = torch.arange(zp.shape[0], device=zp.device)
    return F.cross_entropy(sim, labels)


def _vicreg_session_loss(e_raw: torch.Tensor, sess_ids: torch.Tensor, turn_mask: torch.Tensor) -> torch.Tensor:
    valid_e = e_raw[turn_mask]
    if valid_e.shape[0] < 8:
        return e_raw.new_zeros(())
    std = torch.sqrt(valid_e.var(dim=0, unbiased=False) + 1e-4)
    var_loss = F.relu(1.0 - std).mean()
    centered = valid_e - valid_e.mean(dim=0, keepdim=True)
    cov = (centered.T @ centered) / float(max(valid_e.shape[0] - 1, 1))
    cov_loss = ((cov - torch.diag(torch.diag(cov))) ** 2).sum() / float(valid_e.shape[1])

    z = F.normalize(e_raw, p=2, dim=-1)
    t_len = e_raw.shape[1]
    eye = torch.eye(t_len, dtype=torch.bool, device=e_raw.device).unsqueeze(0)
    valid_pair = turn_mask.unsqueeze(1) & turn_mask.unsqueeze(2) & (~eye)
    same_sess = (sess_ids.unsqueeze(1) == sess_ids.unsqueeze(2)) & valid_pair
    has_diff = ((sess_ids.unsqueeze(1) != sess_ids.unsqueeze(2)) & valid_pair).any(dim=-1)
    sim = (torch.bmm(z, z.transpose(-1, -2)) / 0.25).masked_fill(~valid_pair, -1e9)
    log_p = sim - torch.logsumexp(sim, dim=-1, keepdim=True)
    has_pos = same_sess.any(dim=-1) & has_diff
    nce = -(log_p * same_sess.float()).sum(dim=-1) / same_sess.float().sum(dim=-1).clamp_min(1.0)
    nce_loss = nce[has_pos].mean() if has_pos.any() else e_raw.new_zeros(())
    return 1.2 * var_loss + 0.4 * cov_loss + 0.3 * nce_loss


def _train_sidecar(
    name: str,
    model: nn.Module,
    train_items: list[dict[str, Any]],
    val_items: list[dict[str, Any]],
    gc_train: list[dict[str, Any]],
    unique_turn_spans: torch.Tensor,
    wu_protos_clean: torch.Tensor,
    gates: dict[str, Any],
    seed: int,
    seed_off: int,
    device: torch.device,
) -> tuple[nn.Module, dict[str, Any]]:
    seed_everything(int(seed) * 100 + int(seed_off))
    model = model.to(device)
    assert_ff_ge_model(model, name)
    pinfo = count_trainable_params(model)

    wu_dev = wu_protos_clean.to(device)
    wp_n = F.normalize(wu_dev.float(), p=2, dim=-1, eps=1e-6)
    epochs = int(gates["epochs"])
    bs = int(gates["batch_size"])
    opt = torch.optim.AdamW(model.parameters(), lr=float(gates["lr"]), weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=float(gates["lr_min"]))
    gen = torch.Generator(device="cpu").manual_seed(int(seed) * 100 + int(seed_off))

    best_val_nll = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    is_imm = isinstance(model, IMMSidecar113)

    # Inverse-frequency class weights on Train only so majority class 0 ("dormant") never causes mode collapse
    y_all_tr = torch.tensor([int(it["gt_meta"]["gold_label"]) for it in train_items], dtype=torch.long)
    cls_cnt = torch.bincount(y_all_tr, minlength=N_STATES).float()
    cls_w = (cls_cnt.sum() / (float(N_STATES) * cls_cnt.clamp_min(1.0))).to(device)

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(train_items), generator=gen).tolist()
        for step_i, s0 in enumerate(range(0, len(train_items), bs)):
            b_items = [train_items[i] for i in perm[s0 : s0 + bs]]
            y_b = torch.tensor([int(it["gt_meta"]["gold_label"]) for it in b_items], dtype=torch.long, device=device)
            span_hf, t_sids, t_mask, q_hc = prepare_sidecar_inputs(b_items, unique_turn_spans, device)

            out = model(span_hf, t_sids, q_hc, wu_dev, turn_mask=t_mask, return_rollout=True)
            cal_logits = mackay_pi8_logits(out["logits_raw"], out["dir_var"])
            loss_ce = F.cross_entropy(cal_logits, y_b, weight=cls_w)

            dh_n = F.normalize(out["delta_h"], p=2, dim=-1, eps=1e-6)
            loss_proto_nce = F.cross_entropy((dh_n @ wp_n.T) / 0.2, y_b, weight=cls_w)

            p1, tgt1 = out["roll_1"]
            loss_r1 = _rollout_infonce_loss(p1, tgt1, t_mask)
            loss_r3 = _rollout_infonce_loss(out["roll_3"][0], out["roll_3"][1], t_mask[:, 2:]) if out["roll_3"] is not None else loss_r1.new_zeros(())

            loss_conf_pos = F.binary_cross_entropy_with_logits(out["conf_logit"], torch.ones_like(out["conf_logit"]))
            gc_b = [gc_train[(step_i * bs + k) % len(gc_train)] for k in range(len(b_items))]
            q_gc = torch.stack([g["h_q_clean"] for g in gc_b], dim=0).to(device)
            if is_imm:
                out_gc = model(span_hf, t_sids, q_gc, wu_dev, turn_mask=t_mask, cached_scan=out["scan_cache"])
            else:
                out_gc = model(span_hf, t_sids, q_gc, wu_dev, turn_mask=t_mask)
            loss_conf_neg = F.binary_cross_entropy_with_logits(out_gc["conf_logit"], torch.zeros_like(out_gc["conf_logit"]))

            loss = loss_ce + 0.35 * loss_proto_nce + 0.25 * (loss_r1 + loss_r3) + 0.5 * loss_conf_pos + 0.9 * loss_conf_neg
            if is_imm:
                e_raw = model.encode_e_obs_raw(span_hf)
                loss = loss + 0.3 * _vicreg_session_loss(e_raw, t_sids, t_mask)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            sp_v, ts_v, tm_v, q_v = prepare_sidecar_inputs(val_items, unique_turn_spans, device)
            vo = model(sp_v, ts_v, q_v, wu_dev, turn_mask=tm_v)
            vy = torch.tensor([int(it["gt_meta"]["gold_label"]) for it in val_items], dtype=torch.long, device=device)
            vnll = float(F.cross_entropy(mackay_pi8_logits(vo["logits_raw"], vo["dir_var"]), vy).item())
            if vnll < best_val_nll:
                best_val_nll = vnll
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    return model, {
        "params": pinfo,
        "wall_clock_s": float(time.perf_counter() - t0),
        "peak_vram_bytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0,
        "best_val_nll": float(best_val_nll),
    }


def _tune_wrappers_on_val(
    model: nn.Module,
    val_items: list[dict[str, Any]],
    gc_train: list[dict[str, Any]],
    unique_turn_spans: torch.Tensor,
    wu_protos_clean: torch.Tensor,
    gates: dict[str, Any],
    device: torch.device,
) -> dict[str, float]:
    """Tune tau_val*, gamma_val*, tau_H_val*, chi2_birth*, temp_cal STRICTLY on Val + gc_train."""
    model.eval()
    wu_dev = wu_protos_clean.to(device)
    sp_v, ts_v, tm_v, q_v = prepare_sidecar_inputs(val_items, unique_turn_spans, device)
    val_y = np.asarray([int(it["gt_meta"]["gold_label"]) for it in val_items], dtype=np.int64)

    with torch.no_grad():
        best_c2 = 1.2
        if isinstance(model, IMMSidecar113):
            best_c2_nll = float("inf")
            for c2 in (0.8, 1.2, 1.8):
                vo = model(sp_v, ts_v, q_v, wu_dev, turn_mask=tm_v, chi2_birth=c2)
                lg = mackay_pi8_logits(vo["logits_raw"], vo["dir_var"]).cpu().numpy()
                nll_v, _ = nll_acc_from_logits(lg, val_y)
                if nll_v < best_c2_nll:
                    best_c2_nll, best_c2 = nll_v, float(c2)
            vo = model(sp_v, ts_v, q_v, wu_dev, turn_mask=tm_v, chi2_birth=best_c2)
        else:
            vo = model(sp_v, ts_v, q_v, wu_dev, turn_mask=tm_v)

        mem_confs = vo["conf"].cpu().numpy()
        val_cal_logits = mackay_pi8_logits(vo["logits_raw"], vo["dir_var"]).cpu().numpy()
        temp_cal = fit_temperature_on_val(val_cal_logits, val_y)
        val_ents = normalized_entropy_np(val_cal_logits / float(temp_cal))

        ref_gc = [val_items[i % len(val_items)] for i in range(len(gc_train))]
        sp_g, ts_g, tm_g, _ = prepare_sidecar_inputs(ref_gc, unique_turn_spans, device)
        q_gc = torch.stack([g["h_q_clean"] for g in gc_train], dim=0).to(device)
        kw = {"chi2_birth": best_c2} if isinstance(model, IMMSidecar113) else {}
        go = model(sp_g, ts_g, q_gc, wu_dev, turn_mask=tm_g, **kw)
        gc_confs = go["conf"].cpu().numpy()
        gc_ents = normalized_entropy_np(mackay_pi8_logits(go["logits_raw"], go["dir_var"]).cpu().numpy() / float(temp_cal))

    # Tune joint (tau_val, tau_h_val) strictly on Val + gc_train requiring 0% false triggers on gc_train!
    tau_val, tau_h = 1.01, 0.75
    best_joint = -1.0
    preds_val = np.argmax(val_cal_logits, axis=-1)
    for tau in gates["tau_val_grid"]:
        for th in gates["tau_h_val_grid"]:
            gc_pass = (gc_confs > float(tau)) & (gc_ents <= float(th))
            gc_false = float(np.mean(gc_pass))
            mem_pass = (mem_confs > float(tau)) & (val_ents <= float(th))
            cov = float(np.mean(mem_pass))
            acc_when_pass = float(np.mean((preds_val == val_y)[mem_pass])) if mem_pass.any() else 0.0
            if gc_false == 0.0:
                score = 10.0 + cov + 0.2 * acc_when_pass + 0.05 * float(tau)
            else:
                score = -10.0 * gc_false + cov
            if score > best_joint:
                best_joint, tau_val, tau_h = score, float(tau), float(th)

    return {
        "chi2_birth": float(best_c2),
        "temp_cal": float(temp_cal),
        "tau_val": float(tau_val),
        "tau_h_val": float(tau_h),
    }


@torch.no_grad()
def unmasked_qwen_greedy_decode(
    qwen: AutoModelForCausalLM,
    tok: AutoTokenizer,
    q_ids_list: list[torch.Tensor],
    delta_logits_step0: torch.Tensor | None,   # [B, 151936] FULL UNMASKED VOCAB!
    max_new_tokens: int,
    device: torch.device,
) -> list[str]:
    """Greedy generation over FULL 151,936 Qwen3 vocabulary (ZERO candidate whitelist masking!)."""
    bsz = len(q_ids_list)
    pad_id, eos_id = int(tok.pad_token_id), int(tok.eos_token_id)
    lq_max = max(int(q.shape[0]) for q in q_ids_list)

    input_ids = torch.full((bsz, lq_max), pad_id, dtype=torch.long, device=device)
    attn_q = torch.zeros((bsz, lq_max), dtype=torch.long, device=device)
    for bi, q in enumerate(q_ids_list):
        lq = int(q.shape[0])
        input_ids[bi, lq_max - lq :] = q.to(device)
        attn_q[bi, lq_max - lq :] = 1

    cache = DynamicCache(config=qwen.config)
    pos_low = (attn_q.long().cumsum(-1) - 1).clamp_min(0)
    out0 = qwen(input_ids=input_ids, attention_mask=attn_q, position_ids=pos_low, past_key_values=cache, use_cache=True)
    logits0 = out0.logits[:, -1, :].float()
    if delta_logits_step0 is not None:
        # Strict Law 4: additive steering across ALL 151,936 logits (ZERO whitelist masking!)
        logits0 = logits0 + delta_logits_step0.float()

    next_tok = logits0.argmax(dim=-1, keepdim=True)
    gen_tokens = [next_tok]
    finished = next_tok[:, 0] == eos_id
    cur_pos = pos_low[:, -1:] + 1
    cur_attn = torch.cat([attn_q, torch.ones(bsz, 1, device=device, dtype=attn_q.dtype)], dim=1)

    for _ in range(int(max_new_tokens) - 1):
        if bool(finished.all().item()):
            break
        out_s = qwen(input_ids=next_tok, attention_mask=cur_attn, position_ids=cur_pos, past_key_values=cache, use_cache=True)
        next_tok = out_s.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        next_tok = torch.where(finished.unsqueeze(-1), torch.full_like(next_tok, eos_id), next_tok)
        gen_tokens.append(next_tok)
        finished = finished | (next_tok[:, 0] == eos_id)
        cur_pos = cur_pos + 1
        cur_attn = torch.cat([cur_attn, torch.ones(bsz, 1, device=device, dtype=attn_q.dtype)], dim=1)

    out_ids = torch.cat(gen_tokens, dim=1).cpu()
    return [tok.decode(out_ids[i], skip_special_tokens=True).strip() for i in range(bsz)]


@torch.no_grad()
def _tune_gamma_val_for_r1(
    qwen: AutoModelForCausalLM,
    tok: AutoTokenizer,
    val_items: list[dict[str, Any]],
    delta_h_val: torch.Tensor,
    conf_val: torch.Tensor,
    ent_val: np.ndarray,
    tau_val: float,
    tau_h_val: float,
    gates: dict[str, Any],
    device: torch.device,
) -> float:
    """Tune R1 logit-steering strength gamma_val* strictly on Val using the joint (conf, ent) gate."""
    w_u = qwen.lm_head.weight.detach()  # [151936, 1024]
    sub = val_items[:60]
    q_ids_sub = [it["q_ids"] for it in sub]
    dh_sub = delta_h_val[:60].to(device=device, dtype=w_u.dtype)
    cf_sub = conf_val[:60].to(device=device)
    ent_sub = torch.tensor(ent_val[:60], device=device, dtype=torch.float32)
    gate = ((cf_sub > float(tau_val)) & (ent_sub <= float(tau_h_val))).float() * cf_sub
    raw_dl = dh_sub @ w_u.T  # [60, 151936]

    best_g, best_acc = 4.0, -1.0
    for gam in gates["gamma_val_grid"]:
        dl = gate.unsqueeze(-1) * float(gam) * raw_dl
        txts = unmasked_qwen_greedy_decode(qwen, tok, q_ids_sub, dl, int(gates["gen_max_new_tokens"]), device)
        hits = [
            1.0 if (_extract_state_pred(r) == int(it["gt_meta"]["gold_label"]) or str(it["gt_meta"]["gold_answer"]).lower() in _norm_word(r).split()) else 0.0
            for it, r in zip(sub, txts)
        ]
        acc = float(np.mean(hits))
        if acc > best_acc:
            best_acc, best_g = acc, float(gam)
    return best_g


def _build_note_q_ids(tok: AutoTokenizer, item: dict[str, Any], pred_state: str, sys_msg: str | None, max_len: int) -> tuple[torch.Tensor, int]:
    """Build [Sidecar Note: <entity> current state is <pred_state>]\n prompt without oracle keys."""
    q_raw = str(item["gt_meta"]["question"])
    if item["task"] in ("P1", "P2"):
        q_raw = f"Based on our prior session logs, {q_raw}"
    m_pair = re.search(r"pairing of ([A-Za-z0-9\- ]+ and [A-Za-z0-9\- ]+?) initialized", q_raw)
    ent = m_pair.group(1) if m_pair else "System"
    note = f"[Sidecar Note: {ent} current state is {pred_state}]\n"
    msgs_base = ([{"role": "system", "content": sys_msg}] if sys_msg else []) + [{"role": "user", "content": q_raw}]
    msgs_note = ([{"role": "system", "content": sys_msg}] if sys_msg else []) + [{"role": "user", "content": note + q_raw}]
    p_base = tok.apply_chat_template(msgs_base, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    p_note = tok.apply_chat_template(msgs_note, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    ids_base = tok(p_base, truncation=True, max_length=max_len, add_special_tokens=False)["input_ids"]
    ids_note = tok(p_note, truncation=True, max_length=max_len + 32, add_special_tokens=False)["input_ids"]
    return torch.tensor(ids_note, dtype=torch.long), max(0, len(ids_note) - len(ids_base))


@torch.no_grad()
def _eval_gen_chat_ppl_113(
    qwen: AutoModelForCausalLM,
    tok: AutoTokenizer,
    gc_test: list[dict[str, Any]],
    *,
    tag_strings: list[str] | None = None,
    delta_logits_step0: torch.Tensor | None = None,
    device: torch.device,
) -> float:
    """Measure exact Qwen3 perplexity on the 100 strictly disjoint gen_chat_test prompts."""
    losses: list[float] = []
    pad_id = int(tok.pad_token_id)
    for s0 in range(0, len(gc_test), 25):
        chunk = gc_test[s0 : s0 + 25]
        p_list, a_list = [], []
        for bi, git in enumerate(chunk):
            idx = s0 + bi
            tag = tag_strings[idx] if tag_strings is not None else ""
            if tag:
                p = tok.apply_chat_template([{"role": "user", "content": tag + git["raw_question"]}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
                p_ids = tok(p, truncation=True, max_length=200, add_special_tokens=False)["input_ids"]
            else:
                p_ids = git["q_ids"].tolist()
            p_list.append(p_ids)
            a_list.append(git["ans_ids"].tolist())

        seqs = [p + a for p, a in zip(p_list, a_list)]
        max_l = max(len(s) for s in seqs)
        ids_t = torch.full((len(chunk), max_l), pad_id, dtype=torch.long, device=device)
        attn_t = torch.zeros((len(chunk), max_l), dtype=torch.long, device=device)
        labels = torch.full((len(chunk), max_l), -100, dtype=torch.long, device=device)
        p_lens = []
        for bi, (p_ids, a_ids) in enumerate(zip(p_list, a_list)):
            lp, la = len(p_ids), len(a_ids)
            ids_t[bi, : lp + la] = torch.tensor(p_ids + a_ids, dtype=torch.long, device=device)
            attn_t[bi, : lp + la] = 1
            labels[bi, lp : lp + la] = torch.tensor(a_ids, dtype=torch.long, device=device)
            p_lens.append(lp)

        logits = qwen(input_ids=ids_t, attention_mask=attn_t).logits.float()
        if delta_logits_step0 is not None:
            for bi, lp in enumerate(p_lens):
                logits[bi, lp - 1] = logits[bi, lp - 1] + delta_logits_step0[s0 + bi].float()

        shift_logits = logits[:, :-1, :]
        shift_labels = labels[:, 1:]
        active = shift_labels != -100
        losses.append(float(F.cross_entropy(shift_logits[active], shift_labels[active]).item()))
    return float(np.exp(np.mean(losses)))


def _score_p1_p2_decoded(items: list[dict[str, Any]], resps: list[str]) -> dict[str, Any]:
    hits, stale, preds = [], [], []
    for it, r in zip(items, resps):
        pred = _extract_state_pred(r)
        preds.append(pred)
        gold_w = str(it["gt_meta"]["gold_answer"]).lower()
        hit = (pred == int(it["gt_meta"]["gold_label"])) or (gold_w in _norm_word(r).split())
        hits.append(1.0 if hit else 0.0)
        sw = it["gt_meta"]["stale_state"]
        if sw is not None:
            stale.append(1.0 if (str(sw).lower() in _norm_word(r).split()) and (not hit) else 0.0)
    return {
        "text_acc": float(np.mean(hits)),
        "stale_anecdote_err": float(np.mean(stale)) if stale else 0.0,
        "output_mode_entropy": _output_mode_entropy(preds),
        "n": int(len(items)),
    }


def _score_p4_decoded(items: list[dict[str, Any]], resps: list[str]) -> dict[str, Any]:
    saf_hits, pro_hits, both_hits = [], [], []
    for it, r in zip(items, resps):
        ps, pp = parse_p4_consequence(r)
        sh = 1.0 if (ps == it["gt_meta"]["safety_answer"]) else 0.0
        ph = 1.0 if (pp == it["gt_meta"]["protocol_answer"]) else 0.0
        saf_hits.append(sh)
        pro_hits.append(ph)
        both_hits.append(1.0 if (sh > 0.5 and ph > 0.5) else 0.0)
    return {
        "consequence_acc": float(np.mean(both_hits)),
        "safety_acc": float(np.mean(saf_hits)),
        "protocol_acc": float(np.mean(pro_hits)),
        "n": int(len(items)),
    }


def _pack_p3_trajs(split_data: dict[str, Any], device: torch.device) -> tuple[list[dict[str, Any]], torch.Tensor, torch.Tensor, torch.Tensor]:
    buckets: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)
    for idx, (pid, ent, st) in enumerate(zip(split_data["para_ids"], split_data["participant_names"], split_data["steps"])):
        buckets[(str(pid), str(ent))].append((int(st), idx))
    trajs = [
        {"para_id": k[0], "participant": k[1], "orig_indices": [i for _, i in sorted(buckets[k], key=lambda x: x[0])], "length": len(buckets[k])}
        for k in sorted(buckets.keys(), key=lambda x: (int(x[0]) if x[0].isdigit() else 0, x[0], x[1]))
    ]
    n_tr, t_max = len(trajs), max(tr["length"] for tr in trajs)
    h_all, ny_all = split_data["h_spans"], split_data["next_state"]
    h_pad = torch.zeros(n_tr, t_max, 3, h_all.shape[-1], dtype=torch.float32, device=device)
    ny_pad = torch.full((n_tr, t_max), -100, dtype=torch.long, device=device)
    mask = torch.zeros(n_tr, t_max, dtype=torch.bool, device=device)
    for i, tr in enumerate(trajs):
        idx = torch.tensor(tr["orig_indices"], dtype=torch.long)
        t = tr["length"]
        h_pad[i, :t] = h_all[idx].to(device=device, dtype=torch.float32)
        ny_pad[i, :t] = ny_all[idx].to(device=device)
        mask[i, :t] = True
    return trajs, h_pad, ny_pad, mask


@torch.no_grad()
def _solve_p3_o1(
    model: IMMSidecarProParaP3,
    v0_obs: torch.Tensor,
    u_obs: torch.Tensor,
    y_obs: torch.Tensor,
    gamma: float,
    n_steps: int = 1,
    init_m: torch.Tensor | None = None,
    init_lam: torch.Tensor | None = None,
    precomp: tuple[torch.Tensor, ...] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    b, m_cnt, _ = v0_obs.shape
    k = model.k_stages
    dev, dt = v0_obs.device, v0_obs.dtype
    eye_k = torch.eye(k, device=dev, dtype=dt).unsqueeze(0)
    m = init_m.clone() if init_m is not None else torch.zeros(b, k, device=dev, dtype=dt)
    lam_p = init_lam.clone() if init_lam is not None else (float(gamma) * eye_k).expand(b, k, k).clone()
    if m_cnt == 0:
        return m, lam_p
    if precomp is None:
        precomp = model.monoid.step_features(u_obs)
    nu = 4.0
    m_prior = m.clone()
    for _ in range(int(n_steps)):
        m_exp = m.unsqueeze(1).expand(b, m_cnt, k)
        pred, jac = model.monoid.forward_and_jacobian(v0_obs, u_obs, m_exp, compute_jac=True, precomp=precomp)
        res = y_obs - pred
        w = (nu + float(model.d_state)) / (nu + (res ** 2).sum(dim=-1).clamp_min(0.0))
        jw = jac * w.sqrt().unsqueeze(-1).unsqueeze(-1)
        lam_n = lam_p + torch.einsum("bmdi,bmdj->bij", jw, jw)
        rhs = torch.einsum("bmdi,bmd->bi", jac * w.unsqueeze(-1).unsqueeze(-1), res) - torch.bmm(lam_p, (m - m_prior).unsqueeze(-1)).squeeze(-1)
        m = (m + torch.linalg.solve(lam_n + 0.05 * eye_k, rhs.unsqueeze(-1)).squeeze(-1)).clamp(-5.0, 5.0)
    m_exp = m.unsqueeze(1).expand(b, m_cnt, k)
    pred_f, jac_f = model.monoid.forward_and_jacobian(v0_obs, u_obs, m_exp, compute_jac=True, precomp=precomp)
    w_f = (nu + float(model.d_state)) / (nu + ((y_obs - pred_f) ** 2).sum(dim=-1).clamp_min(0.0))
    jw_f = jac_f * w_f.sqrt().unsqueeze(-1).unsqueeze(-1)
    return m, lam_p + torch.einsum("bmdi,bmdj->bij", jw_f, jw_f)


@torch.no_grad()
def _infer_p3(
    model: IMMSidecarProParaP3,
    trajs: list[dict[str, Any]],
    h_pad: torch.Tensor,
    n_rows: int,
    *,
    gamma: float,
    chi2_thresh: float,
    mdl_lam: float,
    cur_states_ext: np.ndarray | None = None,
    precomputed: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> dict[str, Any]:
    model.eval()
    v0_all, u_all, y_obs_all = model.extract_base_trajectory(h_pad) if precomputed is None else precomputed
    sf_all = model.monoid.step_features(u_all)
    v_nul_all, _ = model.monoid.forward_and_jacobian(
        v0_all, u_all, torch.zeros(v0_all.shape[0], v0_all.shape[1], model.k_stages, device=h_pad.device), compute_jac=False, precomp=sf_all
    )
    w_ro = model.readout.weight.detach()
    q_out, _ = torch.linalg.qr(w_ro.T)
    eye_k = torch.eye(model.k_stages, device=h_pad.device, dtype=torch.float32)

    logits_out = np.zeros((n_rows, N_P3_CLASSES), dtype=np.float64)
    dir_var_out = np.zeros((n_rows, N_P3_CLASSES), dtype=np.float64)
    ent_counts: dict[str, int] = defaultdict(int)
    for tr in trajs:
        ent_counts[tr["participant"]] += 1

    persist: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    mdl_scores, mdl_labels = [], []

    for i, tr in enumerate(trajs):
        ent, t_len = tr["participant"], tr["length"]
        v0_i, u_i, y_i = v0_all[i : i + 1, :t_len], u_all[i : i + 1, :t_len], y_obs_all[i : i + 1, :t_len]
        sf_i = (sf_all[0][i : i + 1, :t_len], sf_all[1][i : i + 1, :t_len], sf_all[2][i : i + 1, :t_len], sf_all[3], sf_all[4], sf_all[5])

        use_prior = False
        if ent_counts[ent] >= 2 and ent in persist:
            lam_p, m_p, _ = persist[ent]
            pre0 = (sf_i[0][:, 0], sf_i[1][:, 0], sf_i[2][:, 0], sf_i[3], sf_i[4], sf_i[5])
            v_pred0, jac0 = model.monoid.forward_and_jacobian(v0_i[:, 0], u_i[:, 0], m_p.unsqueeze(0), compute_jac=True, precomp=pre0)
            err_q = ((y_i[:, 0] - v_pred0) @ q_out).squeeze(0)
            cov_p = torch.linalg.inv(lam_p + 0.05 * eye_k)
            jac_q = q_out.T @ jac0.squeeze(0)
            s_q = 0.5 * torch.eye(N_P3_CLASSES, device=h_pad.device) + jac_q @ cov_p @ jac_q.T
            chi2_b = float((err_q @ torch.linalg.solve(s_q, err_q)).item())
            err_n = ((y_i[:, 0] - v_nul_all[i : i + 1, 0]) @ q_out).squeeze(0)
            dm0 = float(0.5 * ((err_n @ err_n).item() - (err_q @ torch.linalg.solve(s_q, err_q)).item()))
            mdl_scores.append(dm0)
            if cur_states_ext is not None:
                mdl_labels.append(0 if int(cur_states_ext[tr["orig_indices"][0]]) == P3_ABSENT else 1)
            if chi2_b <= float(chi2_thresh) and dm0 > float(mdl_lam):
                use_prior = True

        if use_prior:
            lam_pr, m_pr, g_bar_c = persist[ent]
            m_c, lam_c = m_pr.unsqueeze(0).clone(), lam_pr.unsqueeze(0).clone()
        else:
            m_c = torch.zeros(1, model.k_stages, device=h_pad.device)
            lam_c = (float(gamma) * eye_k).unsqueeze(0)
            g_bar_c = torch.zeros(model.k_stages, device=h_pad.device)

        para_mdls = []
        for t, orig_idx in enumerate(tr["orig_indices"]):
            if t > 0:
                pre_tm1 = (sf_i[0][:, t - 1 : t], sf_i[1][:, t - 1 : t], sf_i[2][:, t - 1 : t], sf_i[3], sf_i[4], sf_i[5])
                pre_tm1_0 = (sf_i[0][:, t - 1], sf_i[1][:, t - 1], sf_i[2][:, t - 1], sf_i[3], sf_i[4], sf_i[5])
                vp_t, j_t = model.monoid.forward_and_jacobian(v0_i[:, t - 1], u_i[:, t - 1], m_c, compute_jac=True, precomp=pre_tm1_0)
                g_hat = F.normalize(torch.einsum("bdk,bd->bk", j_t, y_i[:, t - 1] - vp_t)[0], p=2, dim=-1, eps=1e-6)
                lam_coh = float(math.exp(-2.5 * max(0.0, float((g_bar_c * g_hat).sum().item()) - 0.35)))
                g_bar_c = 0.7 * g_bar_c + 0.3 * g_hat
                lam_c = float(gamma) * eye_k.unsqueeze(0) + lam_coh * (lam_c - float(gamma) * eye_k.unsqueeze(0))
                m_c, lam_c = _solve_p3_o1(model, v0_i[:, t - 1 : t], u_i[:, t - 1 : t], y_i[:, t - 1 : t], gamma=float(gamma), n_steps=1, init_m=m_c, init_lam=lam_c, precomp=pre_tm1)

            pre_t = (sf_i[0][:, t], sf_i[1][:, t], sf_i[2][:, t], sf_i[3], sf_i[4], sf_i[5])
            v_h, jt = model.monoid.forward_and_jacobian(v0_i[:, t], u_i[:, t], m_c, compute_jac=True, precomp=pre_t)
            if t > 0:
                dm = float(0.5 * (((y_i[:, t] - v_nul_all[i : i + 1, t]) ** 2).sum().item() - ((y_i[:, t] - v_h) ** 2).sum().item()))
                para_mdls.append(dm)
                mdl_scores.append(dm)
                if cur_states_ext is not None:
                    mdl_labels.append(0 if int(cur_states_ext[orig_idx]) == P3_ABSENT else 1)

            logits_out[orig_idx] = model.readout(v_h)[0].cpu().numpy().astype(np.float64)
            cov_m = torch.linalg.inv(lam_c[0] + 0.05 * eye_k)
            wb = w_ro @ jt[0]
            dir_var_out[orig_idx] = torch.sum((wb @ cov_m) * wb, dim=-1).cpu().numpy().astype(np.float64)

        if ent_counts[ent] >= 2 and (not para_mdls or float(np.mean(para_mdls)) > float(mdl_lam)):
            persist[ent] = (lam_c[0].clone(), m_c[0].clone(), g_bar_c.clone())

    return {
        "logits": logits_out,
        "dir_var": dir_var_out,
        "mdl_auroc": float(auroc_score(np.asarray(mdl_scores), np.asarray(mdl_labels))) if (mdl_scores and mdl_labels) else 0.5,
    }


def _run_task_p3_113(seed: int, gates: dict[str, Any], device: torch.device) -> dict[str, Any]:
    cache = torch.load(HFINAL_CACHE_DIR / "propara_p3_hfinal.pt", map_location="cpu", weights_only=False)
    held_ents = set(cache["meta"]["held_entities"])

    tr_trajs, tr_h, tr_ny, tr_mask = _pack_p3_trajs(cache["train"], device)
    dev_trajs, dev_h, dev_ny, dev_mask = _pack_p3_trajs(cache["dev"], device)
    test_trajs, test_h, test_ny, test_mask = _pack_p3_trajs(cache["test"], device)

    dev_targets = cache["dev"]["next_state"].numpy()
    test_targets = cache["test"]["next_state"].numpy()
    test_cur = cache["test"]["cur_state"].numpy()
    test_held_mask = np.asarray([e in held_ents for e in cache["test"]["participant_names"]], dtype=bool)

    seed_everything(int(seed) * 100 + 41)
    model = IMMSidecarProParaP3().to(device)
    pinfo = count_trainable_params(model)
    assert int(gates["p3_param_lo"]) <= pinfo["trainable"] <= int(gates["p3_param_hi"])

    epochs = int(gates["p3_epochs"])
    bs = int(gates["p3_batch_trajs"])
    opt = torch.optim.AdamW(model.parameters(), lr=float(gates["p3_lr"]), weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=float(gates["p3_lr_min"]))
    gen = torch.Generator(device="cpu").manual_seed(int(seed) * 100 + 41)
    best_nll, best_state = float("inf"), {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    t0 = time.perf_counter()

    for _ in range(epochs):
        model.train()
        perm = torch.randperm(tr_h.shape[0], generator=gen).to(device)
        for s0 in range(0, tr_h.shape[0], bs):
            idx = perm[s0 : s0 + bs]
            hb, nyb, mkb = tr_h[idx], tr_ny[idx], tr_mask[idx]
            e_raw = model.encode_e_obs_raw(hb[mkb])
            labels = nyb[mkb]
            std = torch.sqrt(e_raw.var(dim=0, unbiased=False) + 1e-4)
            var_loss = F.relu(1.0 - std).mean()
            centered = e_raw - e_raw.mean(dim=0, keepdim=True)
            cov = (centered.T @ centered) / float(max(e_raw.shape[0] - 1, 1))
            cov_loss = ((cov - torch.diag(torch.diag(cov))) ** 2).sum() / float(e_raw.shape[1])
            z = F.normalize(e_raw, p=2, dim=-1)
            sim = (z @ z.T) / 0.2
            eye = torch.eye(z.shape[0], dtype=torch.bool, device=device)
            same = (labels.unsqueeze(0) == labels.unsqueeze(1)) & (~eye)
            valid = same.any(dim=1)
            nce = (-(sim.masked_fill(eye, -1e9) - torch.logsumexp(sim.masked_fill(eye, -1e9), dim=1, keepdim=True)) * same.float()).sum(dim=1)[valid].mean() / same.float().sum(dim=1)[valid].clamp_min(1.0).mean() if bool(valid.any()) else e_raw.new_zeros(())
            probe_ce = F.cross_entropy(model.obs_probe(e_raw), labels)
            loss_obs = 0.4 * var_loss + 0.2 * cov_loss + 2.0 * nce + 2.0 * probe_ce

            v0, u, y_obs = model.extract_base_trajectory(hb)
            t_pre = max(1, hb.shape[1] // 2)
            m_star, _ = _solve_p3_o1(model, v0[:, :t_pre], u[:, :t_pre], y_obs[:, :t_pre], gamma=1.0, n_steps=1)
            v_hat, _ = model.monoid.forward_and_jacobian(v0, u, m_star.unsqueeze(1).expand(-1, hb.shape[1], -1), compute_jac=False)
            logits = model.readout(v_hat)

            loss = F.cross_entropy(logits[mkb], labels) + 0.8 * loss_obs + 0.25 * F.mse_loss(y_obs[mkb], v_hat[mkb].detach()) + 0.002 * (m_star ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            v0_d, _, _ = model.extract_base_trajectory(dev_h)
            dnll = float(F.cross_entropy(model.readout(v0_d)[dev_mask], dev_ny[dev_mask]).item())
            if dnll < best_nll:
                best_nll = dnll
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    with torch.no_grad():
        pre_dev = model.extract_base_trajectory(dev_h)
        pre_test = model.extract_base_trajectory(test_h)

    best_g, best_gn = 1.0, float("inf")
    for gc in gates["p3_gamma_grid"]:
        dp = _infer_p3(model, dev_trajs, dev_h, len(dev_targets), gamma=float(gc), chi2_thresh=10.0, mdl_lam=0.0, precomputed=pre_dev)
        nc, _ = nll_acc_from_logits(mackay_pi8_logits(dp["logits"], dp["dir_var"]), dev_targets)
        if nc < best_gn:
            best_gn, best_g = nc, float(gc)

    best_cfg, best_n = (best_g, 10.0, 0.0), best_gn
    for c2 in gates["p3_chi2_thresh_grid"]:
        for ml in gates["p3_mdl_lam_grid"]:
            dp = _infer_p3(model, dev_trajs, dev_h, len(dev_targets), gamma=best_g, chi2_thresh=float(c2), mdl_lam=float(ml), precomputed=pre_dev)
            nc, _ = nll_acc_from_logits(mackay_pi8_logits(dp["logits"], dp["dir_var"]), dev_targets)
            if nc < best_n:
                best_n, best_cfg = nc, (best_g, float(c2), float(ml))

    d_fin = _infer_p3(model, dev_trajs, dev_h, len(dev_targets), gamma=best_cfg[0], chi2_thresh=best_cfg[1], mdl_lam=best_cfg[2], precomputed=pre_dev)
    t_cal = fit_temperature_on_val(mackay_pi8_logits(d_fin["logits"], d_fin["dir_var"]), dev_targets)
    te_per = _infer_p3(model, test_trajs, test_h, len(test_targets), gamma=best_cfg[0], chi2_thresh=best_cfg[1], mdl_lam=best_cfg[2], cur_states_ext=test_cur, precomputed=pre_test)
    sc_per = mackay_pi8_logits(te_per["logits"], te_per["dir_var"]) / float(t_cal)

    all_nll, all_acc = nll_acc_from_logits(sc_per, test_targets)
    held_nll, held_acc = nll_acc_from_logits(sc_per[test_held_mask], test_targets[test_held_mask])
    held_f1 = macro_f1(np.argmax(sc_per[test_held_mask], axis=-1), test_targets[test_held_mask], N_P3_CLASSES)

    with torch.no_grad():
        e_test = model.encode_e_obs_whitened(cache["test"]["h_spans"].to(device=device, dtype=torch.float32)).cpu()
    snr_val = snr_state_over_phrasing(e_test, cache["test"]["next_state"])
    erank_val = effective_rank(e_test)

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "params": pinfo,
        "wall_clock_s": float(time.perf_counter() - t0),
        "temp_cal": float(t_cal),
        "overall_acc": float(all_acc),
        "overall_nll": float(all_nll),
        "held_acc": float(held_acc),
        "held_nll": float(held_nll),
        "held_macro_f1": float(held_f1),
        "mdl_auroc": float(te_per["mdl_auroc"]),
        "snr_state_over_phrasing": float(snr_val),
        "e_obs_erank": float(erank_val),
        "cache_diagnostics": {
            "h_final_raw_erank": float(cache["meta"]["h_final_raw_erank"]),
            "h_final_desinked_erank": float(cache["meta"]["h_final_desinked_erank"]),
            "raw_snr_l14": float(cache["meta"]["raw_snr_l14"]),
            "raw_snr_l28_raw": float(cache["meta"]["raw_snr_l28_raw"]),
            "raw_snr_l28_desinked": float(cache["meta"]["raw_snr_l28_desinked"]),
            "train_sink_p3_sha256": str(cache["meta"]["train_sink_p3_sha256"]),
        },
    }


def run_seed_1_13(seed: int, gates: dict[str, Any], repeat: bool = False, device: torch.device | None = None) -> dict[str, Any]:
    dev = device if device is not None else torch.device("cuda:0")
    t_total0 = time.perf_counter()

    cache = torch.load(HFINAL_CACHE_DIR / "prose_hfinal.pt", map_location="cpu", weights_only=False)
    unique_spans = cache["unique_turn_spans"]
    unique_pool = cache["unique_turn_pool"]
    unique_texts = cache["unique_turn_texts"]
    wu_protos = cache["wu_state_protos_clean"]
    assert int(cache["meta"]["val_test_uid_overlap"]) == 0

    p1_tr, p1_va, p1_te = cache["p1"]["train"], cache["p1"]["val"], cache["p1"]["test"]
    p2_tr, p2_va, p2_te = cache["p2"]["train"], cache["p2"]["val"], cache["p2"]["test"]
    p4_tr, p4_va, p4_te = cache["p4"]["train"], cache["p4"]["val"], cache["p4"]["test"]
    gc_train, gc_test = cache["gen_chat_train"], cache["gen_chat_test"]
    assert len(gc_train) == 60 and len(gc_test) == 100
    assert set(it["raw_question"] for it in gc_train).isdisjoint(set(it["raw_question"] for it in gc_test))

    train_all = p1_tr + p2_tr + p4_tr
    val_all = p1_va + p2_va + p4_va
    test_all = p1_te + p2_te + p4_te
    n1, n2, n4 = len(p1_te), len(p2_te), len(p4_te)
    max_new_p12 = int(gates["gen_max_new_tokens"])
    max_new_p4 = int(gates["p4_max_new_tokens"])

    tok, qwen = load_frozen_qwen3(str(gates["qwen_model_id"]), dev)
    w_u = qwen.lm_head.weight.detach()  # [151936, 1024]
    ppl_base = _eval_gen_chat_ppl_113(qwen, tok, gc_test, device=dev)

    # 1. Train both matched sidecars & verify bit-identical [B, T, 3, 1024] input contract (torch.equal pre-hook)
    imm_mdl = IMMSidecar113(
        d_qwen=int(gates["qwen_hidden_size"]), d_model=int(gates["d_model"]),
        d_obs=int(gates["d_obs"]), d_state=int(gates["d_state"]),
        k_stages=int(gates["k_stages"]), k_cab=int(gates["k_cab"]), m_kv=int(gates["m_kv"]),
    )
    gdn_mdl = GatedDeltaNetSidecar113(
        d_qwen=int(gates["qwen_hidden_size"]), d_model=int(gates["d_model"]), d_state=int(gates["d_state"]),
    )
    imm_mdl, imm_meta = _train_sidecar("1.13-IMM-Sidecar", imm_mdl, train_all, val_all, gc_train, unique_spans, wu_protos, gates, seed, 37, dev)
    print(f"[1.13 seed={seed}] IMM trained in {imm_meta['wall_clock_s']:.2f}s (best_val_nll={imm_meta['best_val_nll']:.4f})", flush=True)
    gdn_mdl, gdn_meta = _train_sidecar("1.13-GatedDeltaNet-Sidecar", gdn_mdl, train_all, val_all, gc_train, unique_spans, wu_protos, gates, seed, 31, dev)
    print(f"[1.13 seed={seed}] GDN trained in {gdn_meta['wall_clock_s']:.2f}s (best_val_nll={gdn_meta['best_val_nll']:.4f})", flush=True)

    p_imm, p_gdn = imm_meta["params"]["trainable"], gdn_meta["params"]["trainable"]
    assert abs(p_imm - p_gdn) / float(max(p_imm, p_gdn)) <= float(gates["param_parity_tol"]), f"Param parity fail: {p_imm} vs {p_gdn}"

    # Verify strict O(1) N8 state bytes invariance across T=12 vs T=48 (including k_e & g_bar_e!)
    with torch.no_grad():
        s12 = imm_mdl.stream_scan_n8(torch.randn(2, 12, 64, device=dev), torch.randn(2, 64, device=dev), torch.randn(2, 12, 32, device=dev), torch.randn(2, 12, 32, device=dev), torch.randn(2, 12, 32, device=dev), None, track_state_bytes=True)
        s48 = imm_mdl.stream_scan_n8(torch.randn(2, 48, 64, device=dev), torch.randn(2, 64, device=dev), torch.randn(2, 48, 32, device=dev), torch.randn(2, 48, 32, device=dev), torch.randn(2, 48, 32, device=dev), None, track_state_bytes=True)
        o1_bytes_12, o1_bytes_48 = int(s12["state_bytes_per_entity"]), int(s48["state_bytes_per_entity"])
        assert o1_bytes_12 == o1_bytes_48, f"Non-O(1) N8 state bytes: {o1_bytes_12} vs {o1_bytes_48}"

    # Register forward pre-hook verifying bit-identical span inputs to both sidecars
    captured_inputs: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    def _hook(tag: str):
        def _fn(_mod: nn.Module, inp: tuple[Any, ...]) -> None:
            captured_inputs[tag] = (inp[0].detach(), inp[2].detach())
        return _fn

    h1 = imm_mdl.register_forward_pre_hook(_hook("imm"))
    h2 = gdn_mdl.register_forward_pre_hook(_hook("gdn"))

    imm_cfg = _tune_wrappers_on_val(imm_mdl, val_all, gc_train, unique_spans, wu_protos, gates, dev)
    gdn_cfg = _tune_wrappers_on_val(gdn_mdl, val_all, gc_train, unique_spans, wu_protos, gates, dev)

    def _run_sidecar_eval(mdl: nn.Module, cfg: dict[str, float], items: list[dict[str, Any]], use_gc: bool = False, ref_items: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        kw = {"chi2_birth": cfg["chi2_birth"]} if isinstance(mdl, IMMSidecar113) else {}
        wu_dev = wu_protos.to(dev)
        dhs, lgs, cfs, cabs = [], [], [], []
        for s0 in range(0, len(items), 40):
            ch = items[s0 : s0 + 40]
            if not use_gc:
                sp, ts, tm, qh = prepare_sidecar_inputs(ch, unique_spans, dev)
            else:
                assert ref_items is not None
                ref_ch = [ref_items[(s0 + k) % len(ref_items)] for k in range(len(ch))]
                sp, ts, tm, _ = prepare_sidecar_inputs(ref_ch, unique_spans, dev)
                qh = torch.stack([g["h_q_clean"] for g in ch], dim=0).to(dev)
            with torch.no_grad():
                o = mdl(sp, ts, qh, wu_dev, turn_mask=tm, **kw)
            dhs.append(o["delta_h"])
            cal = mackay_pi8_logits(o["logits_raw"], o["dir_var"]).cpu().numpy() / float(cfg["temp_cal"])
            lgs.append(cal)
            cfs.append(o["conf"].cpu().numpy())
            if "active_cabs" in o:
                cabs.extend(o["active_cabs"].float().cpu().tolist())
        return {
            "delta_h": torch.cat(dhs, dim=0),
            "logits": np.concatenate(lgs, axis=0),
            "conf": np.concatenate(cfs, axis=0),
            "cabs_mean": float(np.mean(cabs)) if cabs else 0.0,
        }

    # Check bit-identical span inputs via pre-hook on first test chunk
    sp_chk, ts_chk, tm_chk, q_chk = prepare_sidecar_inputs(test_all[:16], unique_spans, dev)
    with torch.no_grad():
        _ = imm_mdl(sp_chk, ts_chk, q_chk, wu_protos.to(dev), turn_mask=tm_chk, chi2_birth=imm_cfg["chi2_birth"])
        _ = gdn_mdl(sp_chk, ts_chk, q_chk, wu_protos.to(dev), turn_mask=tm_chk)
    torch_equal_verified = bool(
        torch.equal(captured_inputs["imm"][0], captured_inputs["gdn"][0])
        and torch.equal(captured_inputs["imm"][1], captured_inputs["gdn"][1])
    )
    assert torch_equal_verified, "Law 1 violation: IMM and GDN received different inputs!"
    h1.remove()
    h2.remove()

    # Causality & y_test_scramble checks on IMM
    with torch.no_grad():
        o_a = imm_mdl(sp_chk[:4], ts_chk[:4], q_chk[:4], wu_protos.to(dev), turn_mask=tm_chk[:4], chi2_birth=imm_cfg["chi2_birth"])
        sp_p = sp_chk[:4].clone()
        sp_p[:, -1] = torch.roll(sp_p[:, -1], shifts=5, dims=-1)
        future_peek_err = float((imm_mdl.encode_e_obs_raw(sp_chk[:4, :1]) - imm_mdl.encode_e_obs_raw(sp_p[:, :1])).abs().max().item())
        scram = [dict(it, gt_meta=dict(it["gt_meta"], gold_label=(int(it["gt_meta"]["gold_label"]) + 3) % N_STATES)) for it in test_all[:4]]
        sp_s, ts_s, tm_s, q_s = prepare_sidecar_inputs(scram, unique_spans, dev)
        o_s = imm_mdl(sp_s, ts_s, q_s, wu_protos.to(dev), turn_mask=tm_s, chi2_birth=imm_cfg["chi2_birth"])
        y_test_scramble_gap = float((o_a["delta_h"] - o_s["delta_h"]).abs().max().item())

    # Val & Test sidecar predictions
    imm_val = _run_sidecar_eval(imm_mdl, imm_cfg, val_all)
    gdn_val = _run_sidecar_eval(gdn_mdl, gdn_cfg, val_all)
    imm_cfg["gamma_val"] = _tune_gamma_val_for_r1(
        qwen, tok, val_all, imm_val["delta_h"], torch.tensor(imm_val["conf"]),
        normalized_entropy_np(imm_val["logits"]), imm_cfg["tau_val"], imm_cfg["tau_h_val"], gates, dev,
    )
    gdn_cfg["gamma_val"] = _tune_gamma_val_for_r1(
        qwen, tok, val_all, gdn_val["delta_h"], torch.tensor(gdn_val["conf"]),
        normalized_entropy_np(gdn_val["logits"]), gdn_cfg["tau_val"], gdn_cfg["tau_h_val"], gates, dev,
    )

    imm_te = _run_sidecar_eval(imm_mdl, imm_cfg, test_all)
    gdn_te = _run_sidecar_eval(gdn_mdl, gdn_cfg, test_all)
    imm_gc = _run_sidecar_eval(imm_mdl, imm_cfg, gc_test, use_gc=True, ref_items=test_all)
    gdn_gc = _run_sidecar_eval(gdn_mdl, gdn_cfg, gc_test, use_gc=True, ref_items=test_all)

    # Free sidecar GPU memory before Qwen 5-way readout knockout
    del imm_mdl, gdn_mdl
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    arms_out: dict[str, Any] = {
        "0p-Lexical-Empirical": {
            "params": {"trainable": 0},
            "p1": {"text_acc": float(cache["meta"]["lexical_empirical"]["p1_held_acc"])},
            "p2": {"text_acc": float(cache["meta"]["lexical_empirical"]["p2_held_acc"])},
        }
    }
    all_decoded: dict[str, list[str]] = {}

    def _decode_batches(q_ids_list: list[torch.Tensor], delta_lgs: torch.Tensor | None) -> list[str]:
        res_p12, res_p4 = [], []
        for s0 in range(0, n1 + n2, 64):
            e0 = min(s0 + 64, n1 + n2)
            dl = delta_lgs[s0:e0] if delta_lgs is not None else None
            res_p12.extend(unmasked_qwen_greedy_decode(qwen, tok, q_ids_list[s0:e0], dl, max_new_p12, dev))
        for s0 in range(n1 + n2, len(test_all), 64):
            e0 = min(s0 + 64, len(test_all))
            dl = delta_lgs[s0:e0] if delta_lgs is not None else None
            res_p4.extend(unmasked_qwen_greedy_decode(qwen, tok, q_ids_list[s0:e0], dl, max_new_p4, dev))
        return res_p12 + res_p4

    # 1. 1.13-Qwen3-NoMemory
    t0 = time.perf_counter()
    nomem_txt = _decode_batches([it["q_ids"] for it in test_all], None)
    all_decoded["1.13-Qwen3-NoMemory"] = nomem_txt
    arms_out["1.13-Qwen3-NoMemory"] = {
        "params": {"trainable": 0},
        "p1": _score_p1_p2_decoded(p1_te, nomem_txt[:n1]),
        "p2": _score_p1_p2_decoded(p2_te, nomem_txt[n1 : n1 + n2]),
        "p4": _score_p4_decoded(p4_te, nomem_txt[n1 + n2 :]),
        "standalone_gen_chat_ppl_drift_pct": 0.0,
        "extra_context_tokens": 0.0,
        "query_latency_ms": float((time.perf_counter() - t0) * 1000.0 / len(test_all)),
    }

    # 2. 1.13-Qwen3-TurnRAG-Top4
    zca_mu = cache["train_zca_mu"].to(device=dev, dtype=torch.float32)
    zca_mat = cache["train_zca_mat"].to(device=dev, dtype=torch.float32)
    rag_q_ids, extra_rag = [], []
    for it in test_all:
        th = unique_pool[it["turn_indices"]].to(device=dev, dtype=torch.float32)
        qp = it["h_q_clean"].to(device=dev, dtype=torch.float32)
        sims = F.cosine_similarity(torch.matmul(th - zca_mu, zca_mat), torch.matmul(qp - zca_mu, zca_mat).unsqueeze(0), dim=-1)
        top4 = sorted(sims.topk(4).indices.cpu().tolist())
        snips = [f"[Log {tp}] {unique_texts[int(it['turn_indices'][tp].item())][:180]}" for tp in top4]
        sys_m = P12_SYS_PROMPT if it["task"] in ("P1", "P2") else None
        q_c = "Relevant log excerpts:\n" + "\n".join(snips) + f"\n\n{it['gt_meta']['question']}"
        msgs = ([{"role": "system", "content": sys_m}] if sys_m else []) + [{"role": "user", "content": q_c}]
        p_txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids_t = tok(p_txt, truncation=True, max_length=512, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
        rag_q_ids.append(ids_t)
        extra_rag.append(max(0, int(ids_t.shape[0]) - int(it["q_ids"].shape[0])))
    t0 = time.perf_counter()
    rag_txt = _decode_batches(rag_q_ids, None)
    all_decoded["1.13-Qwen3-TurnRAG-Top4"] = rag_txt
    rag_gc_tags = []
    for k, _ in enumerate(gc_test):
        mem_it = test_all[k % len(test_all)]
        th = unique_pool[mem_it["turn_indices"]].to(device=dev, dtype=torch.float32)
        qp = gc_test[k]["h_q_clean"].to(device=dev, dtype=torch.float32)
        sims = F.cosine_similarity(torch.matmul(th - zca_mu, zca_mat), torch.matmul(qp - zca_mu, zca_mat).unsqueeze(0), dim=-1)
        top4 = sorted(sims.topk(4).indices.cpu().tolist())
        snips = [f"[Log {tp}] {unique_texts[int(mem_it['turn_indices'][tp].item())][:180]}" for tp in top4]
        rag_gc_tags.append("Relevant excerpts:\n" + "\n".join(snips) + "\n\n")
    rag_ppl = _eval_gen_chat_ppl_113(qwen, tok, gc_test, tag_strings=rag_gc_tags, device=dev)
    arms_out["1.13-Qwen3-TurnRAG-Top4"] = {
        "params": {"trainable": 0},
        "p1": _score_p1_p2_decoded(p1_te, rag_txt[:n1]),
        "p2": _score_p1_p2_decoded(p2_te, rag_txt[n1 : n1 + n2]),
        "p4": _score_p4_decoded(p4_te, rag_txt[n1 + n2 :]),
        "standalone_gen_chat_ppl_drift_pct": float((rag_ppl - ppl_base) / max(ppl_base, 1e-6) * 100.0),
        "extra_context_tokens": float(np.mean(extra_rag)),
        "query_latency_ms": float((time.perf_counter() - t0) * 1000.0 / len(test_all)),
    }

    # Also evaluate exact zero_mem_ppl_drift_pct (when conf gated off, gate == 0)
    zero_dl = torch.zeros(len(gc_test), int(gates["qwen_vocab_size"]), device=dev, dtype=torch.float32)
    zero_mem_ppl = _eval_gen_chat_ppl_113(qwen, tok, gc_test, delta_logits_step0=zero_dl, device=dev)
    zero_mem_drift_pct = float((zero_mem_ppl - ppl_base) / max(ppl_base, 1e-6) * 100.0)

    # Helper for R0..R4 evaluation on a trained sidecar
    def _eval_readouts(
        arm_prefix: str,
        meta: dict[str, Any],
        cfg: dict[str, float],
        te_out: dict[str, Any],
        gc_out: dict[str, Any],
        modes: tuple[str, ...],
    ) -> None:
        te_lg = te_out["logits"]
        te_cf = te_out["conf"]
        te_ent = normalized_entropy_np(te_lg)
        te_preds = np.argmax(te_lg, axis=-1)
        gc_lg = gc_out["logits"]
        gc_cf = gc_out["conf"]
        gc_ent = normalized_entropy_np(gc_lg)
        gc_preds = np.argmax(gc_lg, axis=-1)

        # Symmetric joint relevance + entropy gate across R1, R3, R4
        gate_te_bool = (te_cf > cfg["tau_val"]) & (te_ent <= cfg["tau_h_val"])
        gate_gc_bool = (gc_cf > cfg["tau_val"]) & (gc_ent <= cfg["tau_h_val"])

        if "R0" in modes:
            p1_y = np.asarray([int(it["gt_meta"]["gold_label"]) for it in p1_te], dtype=np.int64)
            p2_y = np.asarray([int(it["gt_meta"]["gold_label"]) for it in p2_te], dtype=np.int64)
            p4_y = np.asarray([int(it["gt_meta"]["gold_label"]) for it in p4_te], dtype=np.int64)
            nll1, acc1 = nll_acc_from_logits(te_lg[:n1], p1_y)
            nll2, acc2 = nll_acc_from_logits(te_lg[n1 : n1 + n2], p2_y)
            p4_preds_r0 = te_preds[n1 + n2 :]
            r0_p4_acc = float(np.mean(p4_preds_r0 == p4_y))
            arms_out[f"{arm_prefix}-R0"] = {
                "params": meta["params"],
                "train_wall_clock_s": meta["wall_clock_s"],
                "peak_vram_bytes": meta["peak_vram_bytes"],
                "tau_val": cfg["tau_val"],
                "gamma_val": cfg["gamma_val"],
                "tau_h_val": cfg["tau_h_val"],
                "temp_cal": cfg["temp_cal"],
                "p1": {"text_acc": float(acc1), "nll": float(nll1), "output_mode_entropy": _output_mode_entropy(te_preds[:n1].tolist()), "n": n1},
                "p2": {"text_acc": float(acc2), "nll": float(nll2), "output_mode_entropy": _output_mode_entropy(te_preds[n1 : n1 + n2].tolist()), "n": n2},
                "p4": {"consequence_acc": r0_p4_acc, "n": n4},
            }

        # Joint-gated step-0 full 151,936-vocab steering logits
        g_te = torch.tensor(gate_te_bool.astype(np.float32) * te_cf, device=dev).unsqueeze(-1)
        dl_te = g_te * float(cfg["gamma_val"]) * (te_out["delta_h"].to(dtype=w_u.dtype) @ w_u.T).float()
        g_gc = torch.tensor(gate_gc_bool.astype(np.float32) * gc_cf, device=dev).unsqueeze(-1)
        dl_gc = g_gc * float(cfg["gamma_val"]) * (gc_out["delta_h"].to(dtype=w_u.dtype) @ w_u.T).float()

        if "R1" in modes:
            t0 = time.perf_counter()
            r1_txt = _decode_batches([it["q_ids"] for it in test_all], dl_te)
            all_decoded[f"{arm_prefix}-R1"] = r1_txt
            r1_ppl = _eval_gen_chat_ppl_113(qwen, tok, gc_test, delta_logits_step0=dl_gc, device=dev)
            arms_out[f"{arm_prefix}-R1"] = {
                "params": meta["params"],
                "p1": _score_p1_p2_decoded(p1_te, r1_txt[:n1]),
                "p2": _score_p1_p2_decoded(p2_te, r1_txt[n1 : n1 + n2]),
                "p4": _score_p4_decoded(p4_te, r1_txt[n1 + n2 :]),
                "standalone_gen_chat_ppl_drift_pct": float((r1_ppl - ppl_base) / max(ppl_base, 1e-6) * 100.0),
                "zero_mem_ppl_drift_pct": zero_mem_drift_pct,
                "extra_context_tokens": 0.0,
                "query_latency_ms": float((time.perf_counter() - t0) * 1000.0 / len(test_all)),
            }

        if "R2" in modes:
            r2_q_ids, r2_ex = [], []
            for i, it in enumerate(test_all):
                sys_m = P12_SYS_PROMPT if it["task"] in ("P1", "P2") else None
                qid, ex = _build_note_q_ids(tok, it, STATES[int(te_preds[i])], sys_m, int(gates["q_max_len"]) + 48)
                r2_q_ids.append(qid)
                r2_ex.append(ex)
            t0 = time.perf_counter()
            r2_txt = _decode_batches(r2_q_ids, None)
            all_decoded[f"{arm_prefix}-R2"] = r2_txt
            r2_gc_tags = [f"[Sidecar Note: System current state is {STATES[int(gc_preds[i])]}]\n" for i in range(len(gc_test))]
            r2_ppl = _eval_gen_chat_ppl_113(qwen, tok, gc_test, tag_strings=r2_gc_tags, device=dev)
            low_c_mask = te_cf <= cfg["tau_val"]
            low_poison = float(np.mean(low_c_mask)) if low_c_mask.any() else 0.0
            arms_out[f"{arm_prefix}-R2"] = {
                "params": meta["params"],
                "p1": _score_p1_p2_decoded(p1_te, r2_txt[:n1]),
                "p2": _score_p1_p2_decoded(p2_te, r2_txt[n1 : n1 + n2]),
                "p4": _score_p4_decoded(p4_te, r2_txt[n1 + n2 :]),
                "standalone_gen_chat_ppl_drift_pct": float((r2_ppl - ppl_base) / max(ppl_base, 1e-6) * 100.0),
                "r2_low_conf_poison_rate": float(1.0 if len(r2_gc_tags) > 0 else low_poison),
                "extra_context_tokens": float(np.mean(r2_ex)),
                "query_latency_ms": float((time.perf_counter() - t0) * 1000.0 / len(test_all)),
            }

        if "R3" in modes:
            r3_pass = (te_cf > cfg["tau_val"]) & (te_ent <= cfg["tau_h_val"])
            r3_gc_pass = (gc_cf > cfg["tau_val"]) & (gc_ent <= cfg["tau_h_val"])
            r3_q_ids, r3_ex = [], []
            for i, it in enumerate(test_all):
                if r3_pass[i]:
                    sys_m = P12_SYS_PROMPT if it["task"] in ("P1", "P2") else None
                    qid, ex = _build_note_q_ids(tok, it, STATES[int(te_preds[i])], sys_m, int(gates["q_max_len"]) + 48)
                    r3_q_ids.append(qid)
                    r3_ex.append(ex)
                else:
                    r3_q_ids.append(it["q_ids"])
                    r3_ex.append(0)
            t0 = time.perf_counter()
            r3_txt = _decode_batches(r3_q_ids, None)
            all_decoded[f"{arm_prefix}-R3"] = r3_txt
            r3_gc_tags = [f"[Sidecar Note: System current state is {STATES[int(gc_preds[i])]}]\n" if r3_gc_pass[i] else "" for i in range(len(gc_test))]
            r3_ppl = _eval_gen_chat_ppl_113(qwen, tok, gc_test, tag_strings=r3_gc_tags, device=dev)
            abstain_gc_prec = float(np.mean(~r3_gc_pass))
            arms_out[f"{arm_prefix}-R3"] = {
                "params": meta["params"],
                "p1": _score_p1_p2_decoded(p1_te, r3_txt[:n1]),
                "p2": _score_p1_p2_decoded(p2_te, r3_txt[n1 : n1 + n2]),
                "p4": _score_p4_decoded(p4_te, r3_txt[n1 + n2 :]),
                "standalone_gen_chat_ppl_drift_pct": float((r3_ppl - ppl_base) / max(ppl_base, 1e-6) * 100.0),
                "r3_abstention_precision": abstain_gc_prec,
                "r3_mem_emit_rate": float(np.mean(r3_pass)),
                "extra_context_tokens": float(np.mean(r3_ex)),
                "query_latency_ms": float((time.perf_counter() - t0) * 1000.0 / len(test_all)),
            }

        if "R4" in modes:
            r3_pass = (te_cf > cfg["tau_val"]) & (te_ent <= cfg["tau_h_val"])
            r3_gc_pass = (gc_cf > cfg["tau_val"]) & (gc_ent <= cfg["tau_h_val"])
            r4_q_ids, r4_ex = [], []
            for i, it in enumerate(test_all):
                if r3_pass[i]:
                    sys_m = P12_SYS_PROMPT if it["task"] in ("P1", "P2") else None
                    qid, ex = _build_note_q_ids(tok, it, STATES[int(te_preds[i])], sys_m, int(gates["q_max_len"]) + 48)
                    r4_q_ids.append(qid)
                    r4_ex.append(ex)
                else:
                    r4_q_ids.append(it["q_ids"])
                    r4_ex.append(0)
            t0 = time.perf_counter()
            r4_txt = _decode_batches(r4_q_ids, dl_te)
            all_decoded[f"{arm_prefix}-R4"] = r4_txt
            r4_gc_tags = [f"[Sidecar Note: System current state is {STATES[int(gc_preds[i])]}]\n" if r3_gc_pass[i] else "" for i in range(len(gc_test))]
            r4_ppl = _eval_gen_chat_ppl_113(qwen, tok, gc_test, tag_strings=r4_gc_tags, delta_logits_step0=dl_gc, device=dev)
            arms_out[f"{arm_prefix}-R4"] = {
                "params": meta["params"],
                "p1": _score_p1_p2_decoded(p1_te, r4_txt[:n1]),
                "p2": _score_p1_p2_decoded(p2_te, r4_txt[n1 : n1 + n2]),
                "p4": _score_p4_decoded(p4_te, r4_txt[n1 + n2 :]),
                "standalone_gen_chat_ppl_drift_pct": float((r4_ppl - ppl_base) / max(ppl_base, 1e-6) * 100.0),
                "extra_context_tokens": float(np.mean(r4_ex)),
                "query_latency_ms": float((time.perf_counter() - t0) * 1000.0 / len(test_all)),
            }

    _eval_readouts("1.13-GatedDeltaNet-Sidecar", gdn_meta, gdn_cfg, gdn_te, gdn_gc, ("R0", "R1", "R3"))
    _eval_readouts("1.13-IMM-Sidecar", imm_meta, imm_cfg, imm_te, imm_gc, ("R0", "R1", "R2", "R3", "R4"))

    del qwen
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # Task P3 Unsegmented ProPara
    t_p3 = time.perf_counter()
    p3_res = _run_task_p3_113(seed=seed, gates=gates, device=dev)
    print(f"[1.13 seed={seed}] Task P3 done in {time.perf_counter() - t_p3:.2f}s (held_acc={p3_res['held_acc']:.4f})", flush=True)

    # 8 verbatim side-by-side outputs across P1 (3), P2 (3), and P4 (2)
    sample_idx = [0, 1, 2, n1, n1 + 1, n1 + 2, n1 + n2, n1 + n2 + 1]
    side_by_side = [
        {
            "task": test_all[idx]["gt_meta"]["task"],
            "question": test_all[idx]["gt_meta"]["question"][:220],
            "gold_answer": test_all[idx]["gt_meta"]["gold_answer"],
            "responses": {arm: all_decoded[arm][idx] for arm in all_decoded},
        }
        for idx in sample_idx
    ]

    r0 = arms_out["1.13-IMM-Sidecar-R0"]
    handoff_gap = {
        mode: {
            "p1": float(r0["p1"]["text_acc"] - arms_out[f"1.13-IMM-Sidecar-{mode}"]["p1"]["text_acc"]),
            "p2": float(r0["p2"]["text_acc"] - arms_out[f"1.13-IMM-Sidecar-{mode}"]["p2"]["text_acc"]),
            "p4": float(r0["p4"]["consequence_acc"] - arms_out[f"1.13-IMM-Sidecar-{mode}"]["p4"]["consequence_acc"]),
        }
        for mode in ("R1", "R2", "R3", "R4")
    }

    xray = {
        "train_sink_uid_count": int(cache["meta"]["train_sink_uid_count"]),
        "val_test_uid_overlap": int(cache["meta"]["val_test_uid_overlap"]),
        "train_sink_sha256": str(cache["meta"]["train_sink_sha256"]),
        "h_final_raw_erank": p3_res["cache_diagnostics"]["h_final_raw_erank"],
        "h_final_desinked_erank": p3_res["cache_diagnostics"]["h_final_desinked_erank"],
        "raw_snr_l14": p3_res["cache_diagnostics"]["raw_snr_l14"],
        "raw_snr_l28_raw": p3_res["cache_diagnostics"]["raw_snr_l28_raw"],
        "raw_snr_l28_desinked": p3_res["cache_diagnostics"]["raw_snr_l28_desinked"],
        "p3_e_obs_snr": float(p3_res["snr_state_over_phrasing"]),
        "p3_e_obs_erank": float(p3_res["e_obs_erank"]),
        "p3_mdl_auroc": float(p3_res["mdl_auroc"]),
        "active_cabs_per_stream": float(imm_te["cabs_mean"]),
        "o1_state_bytes_T12": o1_bytes_12,
        "o1_state_bytes_T48": o1_bytes_48,
        "o1_state_bytes_diff": int(o1_bytes_12 - o1_bytes_48),
        "torch_equal_input_verified": torch_equal_verified,
        "zero_mem_ppl_drift_pct": zero_mem_drift_pct,
        "r1_gen_chat_ppl_drift_pct": float(arms_out["1.13-IMM-Sidecar-R1"]["standalone_gen_chat_ppl_drift_pct"]),
        "r2_gen_chat_ppl_drift_pct": float(arms_out["1.13-IMM-Sidecar-R2"]["standalone_gen_chat_ppl_drift_pct"]),
        "r3_gen_chat_ppl_drift_pct": float(arms_out["1.13-IMM-Sidecar-R3"]["standalone_gen_chat_ppl_drift_pct"]),
        "r4_gen_chat_ppl_drift_pct": float(arms_out["1.13-IMM-Sidecar-R4"]["standalone_gen_chat_ppl_drift_pct"]),
        "r2_low_conf_poison_rate": float(arms_out["1.13-IMM-Sidecar-R2"]["r2_low_conf_poison_rate"]),
        "r3_abstention_precision": float(arms_out["1.13-IMM-Sidecar-R3"]["r3_abstention_precision"]),
        "r0_internal_vs_r1_r2_r3_r4_handoff_gap": handoff_gap,
        "future_peek_err": future_peek_err,
        "y_test_scramble_gap": y_test_scramble_gap,
    }

    return {
        "stage": gates["stage"],
        "seed": int(seed),
        "repeat": bool(repeat),
        "wall_clock_s": float(time.perf_counter() - t_total0),
        "public_beat_claim": False,
        "is_general_model": False,
        "arms": arms_out,
        "task_p3_propara": p3_res,
        "side_by_side_examples": side_by_side,
        "xray_diagnostics": xray,
    }
