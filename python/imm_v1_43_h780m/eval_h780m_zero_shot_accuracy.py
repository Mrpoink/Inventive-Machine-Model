"""Zero-Grad IMM v1.43 H_780M Downstream Zero-Shot Accuracy Evaluator.

Reuses `imm_v1_38_stage_e.e2_evaluators` (BLiMP, PIQA, ARC-Easy, LAMBADA) and
`milestone_sidecar_promoter._gate1_val_mixed_bpb_ppl` strictly inside
`assert_zero_grad_eval` with bit-exact parameter & grad SHA-256 immutability.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path
import sys
import time
from typing import Any

import torch
import torch.nn as nn
from tokenizers import Tokenizer

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

_PYTHON_ROOT = Path(__file__).resolve().parent.parent
if str(_PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(_PYTHON_ROOT))

try:
    from imm_v1_38_stage_e.chat_session_cli import resolve_tok_path
    from imm_v1_38_stage_e.e2_evaluators import (
        assert_zero_grad_eval,
        evaluate_arc_easy,
        evaluate_blimp,
        evaluate_lambada,
        evaluate_piqa,
    )
    from imm_v1_38_stage_e.stage_e_corpus import (
        DEFAULT_E2_DIR,
        DEFAULT_STAGE_E_CORPUS_DIR,
    )
    from imm_v1_40_zero_crutch.models_1_40 import enforce_strict_fp32_v140
    from imm_v1_43_h780m import DEFAULT_LIVE_DIR, V143_VERSION
    from imm_v1_43_h780m.milestone_sidecar_promoter import (
        DEFAULT_TOK_PATH,
        _atomic_write_json,
        _gate1_val_mixed_bpb_ppl,
        _load_model_for_promotion,
        _round_f,
        _sha256_file,
        sanitize_home_paths,
    )
except ImportError:
    from python.imm_v1_38_stage_e.chat_session_cli import resolve_tok_path
    from python.imm_v1_38_stage_e.e2_evaluators import (
        assert_zero_grad_eval,
        evaluate_arc_easy,
        evaluate_blimp,
        evaluate_lambada,
        evaluate_piqa,
    )
    from python.imm_v1_38_stage_e.stage_e_corpus import (
        DEFAULT_E2_DIR,
        DEFAULT_STAGE_E_CORPUS_DIR,
    )
    from python.imm_v1_40_zero_crutch.models_1_40 import enforce_strict_fp32_v140
    from python.imm_v1_43_h780m import DEFAULT_LIVE_DIR, V143_VERSION
    from python.imm_v1_43_h780m.milestone_sidecar_promoter import (
        DEFAULT_TOK_PATH,
        _atomic_write_json,
        _gate1_val_mixed_bpb_ppl,
        _load_model_for_promotion,
        _round_f,
        _sha256_file,
        sanitize_home_paths,
    )


SIGNED_BY_MODEL = "Gemini 4 Flash"
DEFAULT_EVAL_CKPT = DEFAULT_LIVE_DIR / "latest_verified.pt"


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class H780MEvalAdapter(nn.Module):
    """Thin nn.Module adapter exposing E2 evaluator forward_lm/generate on IMMH780MTrunkLM & IMMPureLM_v1_40."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    @property
    def emb(self) -> Any:
        return self.model.emb

    @property
    def lm_scale(self) -> float:
        return float(self.model.lm_scale)

    @property
    def vocab_size(self) -> int:
        return int(self.model.vocab_size)

    @property
    def tier_name(self) -> str:
        return str(getattr(self.model, "tier_name", "H_780M"))

    def forward_lm(
        self,
        input_ids: torch.Tensor,
        *,
        ext_emb: torch.Tensor | None = None,
        debug_fp32: bool | None = None,
        return_logits: bool = True,
    ) -> tuple[torch.Tensor | None, dict[str, Any]]:
        is_cuda = bool(input_ids.is_cuda)
        eff_debug_fp32 = (not is_cuda) if debug_fp32 is None else bool(debug_fp32)
        use_bf16 = bool(is_cuda and (not eff_debug_fp32))
        logits, info = self.model.forward_lm(
            input_ids,
            ext_emb=ext_emb,
            bf16_k1=use_bf16,
            bf16_ffn=use_bf16,
            debug_fp32=eff_debug_fp32,
            return_logits=bool(return_logits),
        )
        return logits, info

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 1,
        eos_token_id: int | None = None,
        temperature: float = 0.0,
    ) -> torch.Tensor:
        cur = input_ids
        steps = int(max_new_tokens)
        if steps <= 0:
            return cur
        for _ in range(steps):
            logits, _ = self.forward_lm(cur, return_logits=True)
            assert logits is not None
            last_logits = logits[:, -1, :].to(dtype=torch.float32)
            if not bool(torch.isfinite(last_logits).all().item()):
                raise RuntimeError("Non-finite logits encountered during H780MEvalAdapter.generate")
            if float(temperature) <= 0.0:
                _, next_tok = torch.topk(last_logits, k=1, dim=-1)
            else:
                probs = torch.softmax(last_logits / float(temperature), dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1)
            cur = torch.cat([cur, next_tok], dim=-1)
            if (
                eos_token_id is not None
                and int(cur.shape[0]) == 1
                and int(next_tok[0, 0].item()) == int(eos_token_id)
            ):
                break
        return cur


def _resolve_tokenizer_path(corpus_dir: Path, tok_path: Path | None) -> Path:
    if tok_path is not None:
        resolved = resolve_tok_path(tok_path)
        if resolved.is_file():
            return resolved
    cand = Path(corpus_dir) / "tokenizer_1_38_bpe16k.json"
    if cand.is_file():
        return cand
    return resolve_tok_path(DEFAULT_TOK_PATH)


def _sanitize_public_value(value: Any, *, key: str = "") -> Any:
    if isinstance(value, str):
        if key.endswith(("_path", "_dir")) or value.startswith("/"):
            return Path(value).name or "sanitized_path"
        return value
    if isinstance(value, dict):
        return {str(k): _sanitize_public_value(v, key=str(k)) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_public_value(v, key=key) for v in value]
    return value


def _limit_or_none(val: int) -> int | None:
    return None if int(val) <= 0 else int(val)


def run_h780m_zero_shot_eval(
    *,
    ckpt_path: Path,
    device_str: str = "cuda:0",
    batch_size: int = 8,
    blimp_per_paradigm: int = 50,
    piqa_examples: int = 0,
    arc_examples: int = 0,
    lambada_examples: int = 500,
    corpus_dir: Path = DEFAULT_STAGE_E_CORPUS_DIR,
    e2_dir: Path = DEFAULT_E2_DIR,
    tok_path: Path | None = None,
    out_json: Path | None = None,
    public_json: Path | None = None,
    smoke: bool = False,
) -> dict[str, Any]:
    """Run strict zero-grad val_mixed + BLiMP/PIQA/ARC-Easy/LAMBADA on H_780M or legacy v1.40 ckpt."""
    enforce_strict_fp32_v140()
    t0 = time.perf_counter()
    ckpt_p = Path(ckpt_path)
    if not ckpt_p.is_file():
        raise FileNotFoundError(f"Checkpoint file does not exist: {ckpt_p}")
    if (not smoke) and (not (Path(corpus_dir) / "val.bin").is_file()):
        raise FileNotFoundError(
            f"Missing required val.bin in {corpus_dir} for non-smoke evaluation"
        )
    ckpt_sha256 = _sha256_file(ckpt_p)

    dev = torch.device(device_str)
    model, _, tokens_m = _load_model_for_promotion(ckpt_p, dev)
    model.zero_grad(set_to_none=True)
    if hasattr(model, "p_l0_reset"):
        model.p_l0_reset = 0.0
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    adapter = H780MEvalAdapter(model)
    tok_resolved = _resolve_tokenizer_path(Path(corpus_dir), tok_path)
    tok = Tokenizer.from_file(str(tok_resolved))

    eff_blimp = 2 if smoke else _limit_or_none(blimp_per_paradigm)
    eff_piqa = 4 if smoke else _limit_or_none(piqa_examples)
    eff_arc = 4 if smoke else _limit_or_none(arc_examples)
    eff_lambada = 4 if smoke else _limit_or_none(lambada_examples)

    def _run_suite(eval_mod: nn.Module) -> dict[str, Any]:
        val_mixed = _gate1_val_mixed_bpb_ppl(
            eval_mod,
            Path(corpus_dir),
            dev,
            smoke=bool(smoke),
        )
        blimp = evaluate_blimp(
            eval_mod,
            tok,
            dev,
            e2_dir=Path(e2_dir),
            batch_size=int(batch_size),
            max_per_paradigm=eff_blimp,
        )
        piqa = evaluate_piqa(
            eval_mod,
            tok,
            dev,
            e2_dir=Path(e2_dir),
            batch_size=int(batch_size),
            max_examples=eff_piqa,
        )
        arc_easy = evaluate_arc_easy(
            eval_mod,
            tok,
            dev,
            e2_dir=Path(e2_dir),
            batch_size=int(batch_size),
            max_examples=eff_arc,
        )
        lambada = evaluate_lambada(
            eval_mod,
            tok,
            dev,
            e2_dir=Path(e2_dir),
            batch_size=int(batch_size),
            max_examples=eff_lambada,
        )
        return {
            "val_mixed": val_mixed,
            "blimp": blimp,
            "piqa": piqa,
            "arc_easy": arc_easy,
            "lambada": lambada,
        }

    suite_res, zg_meta = assert_zero_grad_eval(adapter, _run_suite)

    val_mixed = suite_res["val_mixed"]
    blimp = suite_res["blimp"]
    piqa = suite_res["piqa"]
    arc_easy = suite_res["arc_easy"]
    lambada = suite_res["lambada"]

    blimp_pct = _round_f(float(blimp["macro_accuracy"]) * 100.0, 4)
    piqa_pct = _round_f(float(piqa["acc_norm"]) * 100.0, 4)
    arc_pct = _round_f(float(arc_easy["acc_norm"]) * 100.0, 4)
    lambada_pct = _round_f(float(lambada["exact_match_accuracy"]) * 100.0, 4)
    mean_4bench = _round_f((blimp_pct + piqa_pct + arc_pct + lambada_pct) / 4.0, 4)

    summary = {
        "blimp_macro_acc_pct": blimp_pct,
        "piqa_acc_norm_pct": piqa_pct,
        "arc_easy_acc_norm_pct": arc_pct,
        "lambada_em_pct": lambada_pct,
        "lambada_final_word_ppl": _round_f(float(lambada["final_word_ppl"]), 4),
        "val_ppl": float(val_mixed["val_ppl"]),
        "val_bpb": float(val_mixed["val_bpb"]),
        "mean_4bench_acc_pct": mean_4bench,
    }

    payload: dict[str, Any] = {
        "schema": "imm_v1_43_h780m_zero_shot_eval_v1",
        "version": V143_VERSION,
        "signed_by_model": SIGNED_BY_MODEL,
        "timestamp_utc": _utc_now_iso(),
        "smoke": bool(smoke),
        "device": str(dev),
        "ckpt_path": str(ckpt_p),
        "ckpt_sha256": ckpt_sha256,
        "model_class": type(model).__name__,
        "tier": adapter.tier_name,
        "tokens_m": float(tokens_m),
        "o1_state_bytes": int(model.o1_state_bytes(1)),
        "zero_grad_verified": bool(zg_meta["zero_grad_verified"]),
        "param_sha256": str(zg_meta["param_sha256"]),
        "grad_sha256": str(zg_meta["grad_sha256"]),
        "corpus_dir": str(corpus_dir),
        "e2_dir": str(e2_dir),
        "tok_path": str(tok_resolved),
        "macro_accuracy_summary": summary,
        "val_mixed": val_mixed,
        "blimp": blimp,
        "piqa": piqa,
        "arc_easy": arc_easy,
        "lambada": lambada,
        "wall_s": _round_f(time.perf_counter() - t0, 3),
    }

    if out_json is not None:
        _atomic_write_json(Path(out_json), payload, sanitize=False)
    if public_json is not None:
        pub_payload = sanitize_home_paths(_sanitize_public_value(payload))
        _atomic_write_json(Path(public_json), pub_payload, sanitize=True)
    return payload


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Zero-Grad IMM v1.43 H_780M Downstream Zero-Shot Accuracy Evaluator"
    )
    p.add_argument("--ckpt", type=Path, default=DEFAULT_EVAL_CKPT)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--blimp-per-paradigm", type=int, default=50)
    p.add_argument("--piqa-examples", type=int, default=0)
    p.add_argument("--arc-examples", type=int, default=0)
    p.add_argument("--lambada-examples", type=int, default=500)
    p.add_argument("--corpus-dir", type=Path, default=DEFAULT_STAGE_E_CORPUS_DIR)
    p.add_argument("--e2-dir", type=Path, default=DEFAULT_E2_DIR)
    p.add_argument("--tok-path", type=Path, default=None)
    p.add_argument("--out-json", type=Path, default=None)
    p.add_argument("--public-json", type=Path, default=None)
    p.add_argument("--smoke", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    res = run_h780m_zero_shot_eval(
        ckpt_path=Path(args.ckpt),
        device_str=str(args.device),
        batch_size=int(args.batch_size),
        blimp_per_paradigm=int(args.blimp_per_paradigm),
        piqa_examples=int(args.piqa_examples),
        arc_examples=int(args.arc_examples),
        lambada_examples=int(args.lambada_examples),
        corpus_dir=Path(args.corpus_dir),
        e2_dir=Path(args.e2_dir),
        tok_path=args.tok_path,
        out_json=args.out_json,
        public_json=args.public_json,
        smoke=bool(args.smoke),
    )
    print(json.dumps(sanitize_home_paths(_sanitize_public_value(res)), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
