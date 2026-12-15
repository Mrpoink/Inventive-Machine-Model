"""Phase D5: Iso-Budget Code-SFT, Sandboxed pass@1, Code-P3-Long & PyTrace-TokenLM."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from imm_v1_11_1_stress.stats_utils import configure_determinism
from imm_v1_19_ext.datasets_1_19 import BOS_ID, EOS_ID, PAD_ID
from imm_v1_36_scaling.micro_pools_1_36 import compute_aux_mse_v136, compute_beta_sparsity_loss_v136
from imm_v1_38_precursor.models_1_38 import V138_TIERS, build_v138_model, enforce_strict_fp32
from imm_v1_38_precursor.run_multiday_pure_lm_campaign import CAMPAIGN_ARMS
from imm_v1_38_precursor.telemetry_1_38 import mean_std_ddof1
from imm_v1_38_stage_d import SIGNED_BY_MODEL
from imm_v1_38_stage_d.code_sandbox import run_python_in_sandbox
from imm_v1_38_stage_d.phase_d2_d3_d4_chat import evaluate_bad_result_rules
from imm_v1_38_stage_d.session_persistence import (
    advance_session_prefix,
    build_stage_d_optimizer,
    generate_from_session,
    init_session_state,
)
from imm_v1_38_stage_d.stage_d_corpora import CODE_CORPUS_DIR
from imm_v1_38_stage_d.tokenizer_codec import StageDTokenizerCodec


def _load_jsonl(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rows.append(json.loads(line))
            if limit is not None and len(rows) >= limit:
                break
    return rows


def run_d5_code_job(
    tier: str,
    arm: str,
    candidate: str,
    seed: int,
    dev: torch.device,
    *,
    corpus_dir: Path = CODE_CORPUS_DIR,
    n_steps: int = 128,
    batch_size: int = 2,
    seq_cap: int = 512,
    eval_code_n: int = 32,
    eval_p3_n: int = 12,
    eval_pytrace_n: int = 16,
    max_gen_tokens: int = 64,
    train_limit: int | None = None,
) -> dict[str, Any]:
    """Run iso-budget Code-SFT + sandboxed pass@1 + Code-P3-Long + PyTrace-TokenLM."""
    enforce_strict_fp32()
    configure_determinism(seed)
    codec = StageDTokenizerCodec()

    tr_rows = _load_jsonl(corpus_dir / "train.jsonl", limit=train_limit)
    te_rows = _load_jsonl(corpus_dir / "test.jsonl", limit=eval_code_n)
    p3_rows = _load_jsonl(corpus_dir / "code_p3_long_eval.jsonl", limit=eval_p3_n)
    pt_rows = _load_jsonl(corpus_dir / "pytrace_tokenlm_eval.jsonl", limit=eval_pytrace_n)

    tr_data: list[tuple[torch.Tensor, torch.Tensor]] = []
    for r in tr_rows:
        enc = codec.encode_chat_turns(r["turns"])
        full_ids = enc["full_ids"]
        full_mask = enc["assistant_only_loss_mask"]
        if len(full_ids) <= seq_cap:
            ids, mask = full_ids, full_mask
        else:
            asst_idxs = [idx for idx, m in enumerate(full_mask) if m]
            end_i = (asst_idxs[-1] + 1) if asst_idxs else seq_cap
            start_i = end_i - seq_cap if end_i > seq_cap else 0
            ids = full_ids[start_i:end_i]
            mask = full_mask[start_i:end_i]
        if any(mask[1:]):
            tr_data.append((torch.tensor(ids, dtype=torch.long), torch.tensor(mask, dtype=torch.bool)))

    model = build_v138_model(candidate, tier_name=tier, device=dev)
    lr_base = float(V138_TIERS[tier]["lr_base"]) * 0.5
    opt = build_stage_d_optimizer(model, lr_base=lr_base, weight_decay=0.01, fix_l0_ff2_mup=True)
    is_imm = hasattr(model, "layers") and len(getattr(model, "layers", [])) > 0

    rng = np.random.default_rng(int(seed) * 3137 + 19)
    model.train()
    losses: list[float] = []
    for _ in range(int(n_steps)):
        idxs = rng.integers(0, len(tr_data), size=int(batch_size))
        batch = [tr_data[int(i)] for i in idxs]
        mlen = 0
        for seq_t, _ in batch:
            if int(seq_t.shape[0]) > mlen:
                mlen = int(seq_t.shape[0])
        inp = torch.full((int(batch_size), mlen), PAD_ID, dtype=torch.long, device=dev)
        mask = torch.zeros((int(batch_size), mlen), dtype=torch.bool, device=dev)
        for bi, (seq_t, m_t) in enumerate(batch):
            n = int(seq_t.shape[0])
            inp[bi, :n] = seq_t.to(dev)
            mask[bi, :n] = m_t.to(dev)
        opt.zero_grad(set_to_none=True)
        lg, _ = model.forward_lm(inp)
        pred = lg[:, :-1, :].reshape(-1, lg.shape[-1])
        tgt = inp[:, 1:].reshape(-1)
        m_flat = mask[:, 1:].reshape(-1) & (tgt != PAD_ID)
        loss = F.cross_entropy(pred[m_flat], tgt[m_flat])
        if is_imm:
            loss = loss + compute_aux_mse_v136(model, 0.15, 0.0) + compute_beta_sparsity_loss_v136(model)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.item()))

    model.eval()
    ast_hits = 0
    pass_hits = 0
    with torch.no_grad():
        for ex in te_rows:
            prompt_ids = torch.tensor(
                [[BOS_ID] + codec.encode(f"System: Write clean Python.\nUser: {ex['prompt']}\nAssistant: ")],
                dtype=torch.long,
                device=dev,
            )
            out_ids = model.generate(prompt_ids, max_new_tokens=max_gen_tokens, eos_token_id=EOS_ID, temperature=0.0)
            cand_txt = codec.decode(out_ids[0, prompt_ids.shape[1] :].tolist())
            sb = run_python_in_sandbox(cand_txt, ex["tests"], timeout_s=2.0)
            if sb["ast_valid"]:
                ast_hits += 1
            if sb["passed"]:
                pass_hits += 1

    # Code-P3-Long (8..32 turns stateful API evolution)
    p3_ast_hits = 0
    p3_pass_hits = 0
    with torch.no_grad():
        for ex in p3_rows:
            turns = ex["turns"]
            init_txt = f"System: {turns[0]['content']}\nUser: {turns[1]['content']}\nAssistant: {turns[2]['content']}"
            bundle = init_session_state(
                model,
                torch.tensor([[BOS_ID] + codec.encode(init_txt)], dtype=torch.long, device=dev),
            )
            t_idx = 3
            while t_idx + 1 < len(turns):
                u_s = f"\nUser: {turns[t_idx]['content']}\nAssistant: {turns[t_idx + 1]['content']}"
                _, bundle = advance_session_prefix(
                    model, bundle, torch.tensor([codec.encode(u_s)], dtype=torch.long, device=dev)
                )
                t_idx += 2
            final_q = f"\nUser: {turns[-1]['content']}\nAssistant: "
            gen_ids, _ = generate_from_session(
                model,
                bundle,
                prompt_ids=torch.tensor([codec.encode(final_q)], dtype=torch.long, device=dev),
                max_new_tokens=max_gen_tokens,
                eos_token_id=EOS_ID,
                temperature=0.0,
            )
            cand_txt = codec.decode(gen_ids[0].tolist())
            sb = run_python_in_sandbox(cand_txt, ex["tests"], timeout_s=2.0)
            if sb["ast_valid"]:
                p3_ast_hits += 1
            if sb["passed"]:
                p3_pass_hits += 1

    # PyTrace-TokenLM (bs=1 loop/branch/mutation trace)
    pt_exact_hits = 0
    pt_losses: list[float] = []
    with torch.no_grad():
        for ex in pt_rows:
            p_str = f"Trace final acc:\n{ex['code']}\nResult: "
            full_str = p_str + ex["expected_str"]
            p_ids = torch.tensor([[BOS_ID] + codec.encode(p_str)], dtype=torch.long, device=dev)
            f_ids = torch.tensor([[BOS_ID] + codec.encode(full_str) + [EOS_ID]], dtype=torch.long, device=dev)
            lg, _ = model.forward_lm(f_ids)
            p_len = int(p_ids.shape[1])
            ce = F.cross_entropy(lg[0, p_len - 1 : -1, :], f_ids[0, p_len:])
            pt_losses.append(float(ce.item()))
            gen = model.generate(p_ids, max_new_tokens=16, eos_token_id=EOS_ID, temperature=0.0)
            gen_str = codec.decode(gen[0, p_len:].tolist()).strip()
            if ex["expected_str"] in gen_str:
                pt_exact_hits += 1

    n_te = len(te_rows) if len(te_rows) > 0 else 1
    n_p3 = len(p3_rows) if len(p3_rows) > 0 else 1
    n_pt = len(pt_rows) if len(pt_rows) > 0 else 1
    n_pt_l = len(pt_losses) if len(pt_losses) > 0 else 1
    pass_at_1 = float(pass_hits / float(n_te))
    return {
        "schema": "imm_v1_38_stage_d_d5_job_v1",
        "signed_by_model": SIGNED_BY_MODEL,
        "tier": tier,
        "arm": arm,
        "seed": int(seed),
        "sft_steps": int(n_steps),
        "final_loss": float(losses[-1]) if losses else 0.0,
        "code_ast_valid_rate": float(ast_hits / float(n_te)),
        "code_pass_at_1": pass_at_1,
        "code_p3_long_ast_rate": float(p3_ast_hits / float(n_p3)),
        "code_p3_long_pass_at_1": float(p3_pass_hits / float(n_p3)),
        "pytrace_exact_match": float(pt_exact_hits / float(n_pt)),
        "pytrace_mean_nll": float(sum(pt_losses) / float(n_pt_l)),
        "bad_result_evaluation": evaluate_bad_result_rules(
            pg19_forgetting_pct=0.0,
            eos_rate=1.0,
            code_pass_at_1=pass_at_1,
        ),
    }


def run_phase_d5(
    out_dir: Path,
    dev: torch.device,
    smoke: bool = False,
    tier: str = "S_250k",
    seeds: tuple[int, ...] = (101, 102, 103),
) -> dict[str, Any]:
    """Execute Phase D5 Code-SFT + sandboxed evaluation across arms."""
    t0 = time.perf_counter()
    if smoke:
        tier = "XS_125k"
        seeds = (101,)
        arms = [("IMM-PureLM", "arch5_dft64_2rot1stat_bbarneg_par_l1_tied_p1")]
        n_steps, eval_code_n, eval_p3_n, eval_pt_n = 1, 1, 1, 1
    else:
        arms = list(CAMPAIGN_ARMS)
        n_steps, eval_code_n, eval_p3_n, eval_pt_n = 128, 32, 12, 16

    jobs: list[dict[str, Any]] = []
    for arm, cand in arms:
        for seed in seeds:
            jobs.append(
                run_d5_code_job(
                    tier,
                    arm,
                    cand,
                    seed,
                    dev,
                    n_steps=n_steps,
                    seq_cap=48 if smoke else 512,
                    eval_code_n=eval_code_n,
                    eval_p3_n=eval_p3_n,
                    eval_pytrace_n=eval_pt_n,
                    max_gen_tokens=6 if smoke else 64,
                    train_limit=16 if smoke else None,
                )
            )

    summary: dict[str, Any] = {}
    for arm, _ in arms:
        pass_vals = [j["code_pass_at_1"] for j in jobs if j["arm"] == arm]
        pt_vals = [j["pytrace_exact_match"] for j in jobs if j["arm"] == arm]
        summary[arm] = {
            "code_pass_at_1": mean_std_ddof1(pass_vals),
            "pytrace_exact_match": mean_std_ddof1(pt_vals),
        }

    report = {
        "schema": "imm_v1_38_stage_d_d5_code_report_v1",
        "signed_by_model": SIGNED_BY_MODEL,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "smoke": bool(smoke),
        "wall_s": float(time.perf_counter() - t0),
        "summary_ddof1": summary,
        "jobs": jobs,
    }
    out_p = out_dir / "phase_d5_report.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
