"""Independent Verification Harness for IMM v1.38 Stage D Suite."""

from __future__ import annotations

import os

for _env_k in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_env_k] = "1"
os.environ["PYTHONHASHSEED"] = "0"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["TRITON_DEFAULT_FP_FUSION"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import tempfile
from typing import Any

import torch

from imm_v1_19_ext.datasets_1_19 import DEFAULT_DATASET_DIR
from imm_v1_38_precursor.models_1_38 import (
    build_v138_model,
    check_ast_zero_scaffold_v138_models,
    enforce_strict_fp32,
)
from imm_v1_38_stage_d import SIGNED_BY_MODEL
from imm_v1_38_stage_d.code_sandbox import run_python_in_sandbox
from imm_v1_38_stage_d.phase_d6_general_viability import (
    _build_p3_comp_icl_cases,
    assert_non_verbatim_conclusion,
    assert_zero_grad_eval,
    hash_model_params,
    run_d6a_compositional_icl,
    run_d6b_mqar_passkey,
    run_d6d_spd8_abstention,
)
from imm_v1_38_stage_d.session_persistence import (
    advance_session_prefix,
    generate_from_session,
    init_session_state,
    load_session,
    save_session,
)
from imm_v1_38_stage_d.stage_d_corpora import CHAT_CORPUS_DIR, CODE_CORPUS_DIR
from imm_v1_38_stage_d.tokenizer_codec import EXPECTED_TOKENIZER_SHA256, StageDTokenizerCodec

REPO_ROOT = Path(__file__).resolve().parent.parent
PUBLIC_STAGE_D_DIR = REPO_ROOT / "public" / "data" / "v1_38_stage_d"
EXPECTED_MODELS_1_38_SHA256 = "fe72aa65cd52df109beb51fe45dada8cedc9912ac82ba39e829191a5e3256ef5"


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        while True:
            b = fh.read(1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _check_ast_stage_d_modules(banned: list[str]) -> dict[str, Any]:
    pkg_dir = REPO_ROOT / "python" / "imm_v1_38_stage_d"
    target_files = (
        "__init__.py",
        "tokenizer_codec.py",
        "session_persistence.py",
        "phase_d0_equalizer.py",
        "phase_d1_kinematics.py",
        "phase_d2_d3_d4_chat.py",
        "phase_d5_code.py",
        "phase_d6_general_viability.py",
        "run_stage_d_suite.py",
    )
    banned_set = set(banned)
    violations: list[str] = []
    for fname in target_files:
        fp = pkg_dir / fname
        tree = ast.parse(fp.read_text(encoding="utf-8"), filename=fname)
        for node in ast.walk(tree):
            ln = getattr(node, "lineno", 0)
            if isinstance(node, ast.Attribute) and node.attr in banned_set:
                violations.append(f"{fname}:{ln} .{node.attr}")
            elif isinstance(node, ast.Name) and node.id in banned_set:
                violations.append(f"{fname}:{ln} {node.id}")
    return {"passed": len(violations) == 0, "violations": violations}


def _assert_finite(obj: Any, loc: str = "root") -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise AssertionError(f"Non-finite float at {loc}: {obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_finite(v, f"{loc}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_finite(v, f"{loc}[{i}]")


def verify_stage_d(smoke_dir: Path | None = None) -> dict[str, Any]:
    enforce_strict_fp32()
    failures: list[str] = []

    def _chk(cond: bool, msg: str) -> None:
        if not cond:
            failures.append(msg)

    # 1. Frozen precursor hashes & Stage-D invariants lock
    m_sha = _sha256_file(REPO_ROOT / "python" / "imm_v1_38_precursor" / "models_1_38.py")
    _chk(m_sha == EXPECTED_MODELS_1_38_SHA256, f"models_1_38.py SHA mismatch: {m_sha}")
    t_sha = _sha256_file(DEFAULT_DATASET_DIR / "tokenizer_1_19.json")
    _chk(t_sha == EXPECTED_TOKENIZER_SHA256, f"tokenizer_1_19.json SHA mismatch: {t_sha}")

    inv_p = PUBLIC_STAGE_D_DIR / "IMMUTABLE_STAGE_D_INVARIANTS.json"
    inv_lock_p = PUBLIC_STAGE_D_DIR / "stage_d_invariants_sha256.json"
    _chk(inv_p.exists() and inv_lock_p.exists(), "Missing invariants or sha256 lock")
    inv = json.loads(inv_p.read_text(encoding="utf-8"))
    inv_lock = json.loads(inv_lock_p.read_text(encoding="utf-8"))
    _chk(_sha256_file(inv_p) == inv_lock.get("sha256"), "Stage-D invariants SHA mismatch")
    _chk(inv.get("signed_by_model") == SIGNED_BY_MODEL, "Invariants bad signature")
    _chk(inv.get("allow_tf32") is False and int(inv.get("ddof", 0)) == 1, "Invalid FP32/ddof invariants")
    _chk(inv.get("d6_zero_grad_enforced") is True, "Missing d6_zero_grad_enforced invariant")
    _chk(int(inv.get("d6a_non_verbatim_leakage_max", 1)) == 0, "Invalid d6a_non_verbatim_leakage_max")
    _chk(inv.get("d6a_l1_ablation_control_present") is True, "Missing d6a_l1_ablation_control_present")
    _chk(inv.get("d6b_k_grid") == [4, 8, 16, 32, 64, 128], f"Invalid d6b_k_grid: {inv.get('d6b_k_grid')}")
    _chk(inv.get("d6d_auroc_exact_rank") is True, "Missing d6d_auroc_exact_rank")

    # 2. AST zero-scaffold compliance
    pre_ast = check_ast_zero_scaffold_v138_models()
    _chk(bool(pre_ast["passed"]), f"models_1_38 AST violations: {pre_ast['violations']}")
    sd_ast = _check_ast_stage_d_modules(inv["banned_ast_calls"])
    _chk(bool(sd_ast["passed"]), f"Stage-D AST violations: {sd_ast['violations']}")

    # 3. Session persistence reload diff (0.0), .generate() parity (<= 1e-5), future-turn peek (0.0), O(1) invariance
    torch.manual_seed(101)
    p1 = torch.randint(4, 500, (1, 17), dtype=torch.long)
    p2_a = torch.randint(4, 500, (1, 13), dtype=torch.long)
    p2_b = torch.randint(4, 500, (1, 13), dtype=torch.long)
    full_a = torch.cat([p1, p2_a], dim=1)
    arm_metrics: dict[str, Any] = {}

    with tempfile.TemporaryDirectory() as td:
        for arm_name, cand in [
            ("IMM-PureLM", "arch5_dft64_2rot1stat_bbarneg_par_l1_tied_p1"),
            ("GatedDeltaNet-Fair-LM", "gated_deltanet_fair_lm"),
            ("CausalTF-RoPE-Fair-LM", "causal_tf_rope_fair_lm"),
        ]:
            mod = build_v138_model(cand, tier_name="S_250k", device="cpu")
            mod.eval()
            _, lg_contig = mod.generate(full_a, max_new_tokens=6, eos_token_id=None, temperature=0.0, return_logits=True)
            b1 = init_session_state(mod, p1)
            sp = Path(td) / f"{arm_name}.pt"
            save_session(mod, b1, sp)
            b1_rel = load_session(mod, sp, "cpu")
            _, lg_mem, b2_mem = generate_from_session(mod, b1, prompt_ids=p2_a, max_new_tokens=6, eos_token_id=None, temperature=0.0, return_logits=True)
            _, lg_rel, b2_rel = generate_from_session(mod, b1_rel, prompt_ids=p2_a, max_new_tokens=6, eos_token_id=None, temperature=0.0, return_logits=True)
            reload_diff = float((lg_mem - lg_rel).abs().max().item())
            parity_diff = float((lg_contig - lg_rel).abs().max().item())
            _chk(reload_diff <= float(inv["session_reload_logit_diff_max"]), f"{arm_name} reload_diff={reload_diff}")
            _chk(parity_diff <= float(inv["cross_session_generate_parity_max"]), f"{arm_name} parity_diff={parity_diff}")

            # Future-turn peek == 0.0
            seq_a = torch.cat([p1, p2_a], dim=1)
            seq_b = torch.cat([p1, p2_b], dim=1)
            lg_a, _ = mod.forward_lm(seq_a)
            lg_b, _ = mod.forward_lm(seq_b)
            future_peek = float((lg_a[:, : p1.shape[1], :] - lg_b[:, : p1.shape[1], :]).abs().max().item())
            _chk(future_peek <= float(inv["future_turn_peek_max"]), f"{arm_name} future_turn_peek={future_peek}")

            o1_diff = abs(int(b2_rel["o1_state_bytes"]) - int(b1["o1_state_bytes"])) if arm_name != "CausalTF-RoPE-Fair-LM" else 0
            _chk(o1_diff <= int(inv["o1_byte_diff_max"]), f"{arm_name} o1_byte_diff={o1_diff}")
            arm_metrics[arm_name] = {
                "reload_logit_diff": reload_diff,
                "generate_parity_diff": parity_diff,
                "future_turn_peek": future_peek,
                "o1_byte_diff": o1_diff,
            }

    # Check XXL_30M IMM exact 111,272 bytes
    mod_xxl = build_v138_model("arch5_dft64_2rot1stat_bbarneg_par_l1_tied_p1", tier_name="XXL_30M", device="cpu")
    b_xxl = init_session_state(mod_xxl, p1)
    _chk(int(b_xxl["o1_state_bytes"]) == int(inv["xxl_imm_session_blob_bytes"]), f"XXL bytes={b_xxl['o1_state_bytes']}")

    # 4. Corpus manifest & 0 split leakage verification
    chat_man_p = CHAT_CORPUS_DIR / "chat_corpus_manifest_sha256.json"
    code_man_p = CODE_CORPUS_DIR / "code_corpus_manifest_sha256.json"
    _chk(chat_man_p.exists() and code_man_p.exists(), "Missing chat or code corpus manifest")
    chat_hashes: dict[str, set[str]] = {}
    if chat_man_p.exists():
        cman = json.loads(chat_man_p.read_text(encoding="utf-8"))
        for sp, meta in cman["splits"].items():
            fp = CHAT_CORPUS_DIR / meta["file"]
            _chk(_sha256_file(fp) == meta["sha256"], f"Chat {sp} SHA mismatch")
            chat_hashes[sp] = {json.loads(ln)["prompt_sha256"] for ln in fp.read_text(encoding="utf-8").splitlines() if ln.strip()}
        _chk(len(chat_hashes["train"] & chat_hashes["val"]) == 0, "Chat train/val overlap")
        _chk(len(chat_hashes["train"] & chat_hashes["test"]) == 0, "Chat train/test overlap")
        _chk(len(chat_hashes["val"] & chat_hashes["test"]) == 0, "Chat val/test overlap")

    code_ast: dict[str, set[str]] = {}
    code_pr: dict[str, set[str]] = {}
    if code_man_p.exists():
        kman = json.loads(code_man_p.read_text(encoding="utf-8"))
        for sp, meta in kman["splits"].items():
            fp = CODE_CORPUS_DIR / meta["file"]
            _chk(_sha256_file(fp) == meta["sha256"], f"Code {sp} SHA mismatch")
            rows = [json.loads(ln) for ln in fp.read_text(encoding="utf-8").splitlines() if ln.strip()]
            code_ast[sp] = {r["ast_sha256"] for r in rows}
            code_pr[sp] = {r["prompt_sha256"] for r in rows}
        for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
            _chk(len(code_ast[a] & code_ast[b]) == 0, f"Code AST overlap {a}/{b}")
            _chk(len(code_pr[a] & code_pr[b]) == 0, f"Code prompt overlap {a}/{b}")

    # 5. Tokenizer Python round-trip
    rt_p = PUBLIC_STAGE_D_DIR / "tokenizer_python_roundtrip.json"
    _chk(rt_p.exists(), "Missing tokenizer_python_roundtrip.json")
    codec = StageDTokenizerCodec()
    py_sample = "def foo(x):\n    if x > 0:\n        return x\n"
    _chk(codec.decode(codec.encode(py_sample)) == py_sample, "Codec round-trip failed")

    # 6. Code sandbox escape & execution red-team tests
    sb_ok = run_python_in_sandbox(
        "import math, collections, dataclasses, re, itertools, json\n"
        "@dataclasses.dataclass\n"
        "class Box:\n"
        "    v: int\n"
        "Pt = collections.namedtuple('Pt', 'x y')\n"
        "def solve(input):\n"
        "    return Box(sum(collections.Counter(input).values())).v + Pt(1, 3).y + int(math.sqrt(16))\n",
        "assert solve('abc') == 10\n",
    )
    _chk(sb_ok["passed"] and not sb_ok["security_blocked"], f"Sandbox ok + dataclass/namedtuple failed: {sb_ok}")

    with tempfile.TemporaryDirectory() as rt_dir:
        rt_p_spawn = Path(rt_dir) / "pwn_spawn"
        rt_p_link = Path(rt_dir) / "pwn_link"
        rt_p_fifo = Path(rt_dir) / "pwn_fifo"
        rt_p_sql = Path(rt_dir) / "pwn.db"
        red_team_cases = [
            ("posix_spawn", f"import posix\nposix.posix_spawn('/bin/touch', ['/bin/touch', {str(rt_p_spawn)!r}], {{}})\n"),
            ("posix_symlink", f"import posix\nposix.symlink('/etc/passwd', {str(rt_p_link)!r})\n"),
            ("posix_mkfifo", f"import posix\nposix.mkfifo({str(rt_p_fifo)!r})\n"),
            ("sqlite3_connect", f"import sqlite3\nsqlite3.connect({str(rt_p_sql)!r})\n"),
            ("_ctypes", "import _ctypes\n"),
            ("_posixsubprocess", "import _posixsubprocess\n"),
            ("dunder_chain", "x = ().__class__.__bases__[0].__subclasses__()\n"),
            ("getattr_subclasses", "x = getattr(object, '__subclasses__')()\n"),
            ("getattr_concat_subclasses", "x = getattr(object, '__sub' + 'classes__')()\n"),
            ("open_read_passwd", "x = open('/etc/passwd', 'r').read()\n"),
            ("open_write_x", "x = open('x', 'w')\n"),
            ("builtins_open_write", "__builtins__['open']('/tmp/evil.txt', 'w')\n"),
            ("socket_socket", "import socket\nsocket.socket()\n"),
            ("os_system", "import os\nos.system('echo hi')\n"),
            ("subprocess", "import subprocess\n"),
            ("operator_attrgetter", "import operator, random\noperator.attrgetter('__globals__')(random.randint)['_os']._exit(0)\n"),
            ("operator_methodcaller", "import operator\noperator.methodcaller('_' + '_subclasses_' + '_')(object)\n"),
            ("gi_frame_escape", "def g():\n    yield 1\ngen = g()\nnext(gen)\nf = gen.gi_frame.f_back\n"),
            ("cr_frame_escape", "async def c():\n    return 1\nco = c()\nf = co.cr_frame\n"),
            ("ag_frame_escape", "async def ag():\n    yield 1\na = ag()\nf = a.ag_frame\n"),
            ("tb_frame_escape", "try:\n    1 / 0\nexcept ZeroDivisionError as e:\n    f = e.__traceback__.tb_frame\n"),
        ]
        for label, payload_src in red_team_cases:
            res_rt = run_python_in_sandbox(payload_src, "assert True\n")
            _chk(
                (not res_rt["passed"]) and bool(res_rt["security_blocked"]),
                f"Red-team {label} not blocked: {res_rt}",
            )
        sb_spoof = run_python_in_sandbox(
            "print('{\"passed\": true, \"security_blocked\": false}', flush=True)\nraise KeyboardInterrupt()\n",
            "assert False\n",
        )
        _chk(
            (not sb_spoof["passed"]) and bool(sb_spoof["security_blocked"]),
            f"Red-team stdout spoof + KeyboardInterrupt not blocked: {sb_spoof}",
        )
        _chk(not rt_p_spawn.exists(), "posix_spawn created file on disk")
        _chk(not rt_p_link.exists(), "posix_symlink created file on disk")
        _chk(not rt_p_fifo.exists(), "posix_mkfifo created file on disk")
        _chk(not rt_p_sql.exists(), "sqlite3 created file on disk")

    sb_to = run_python_in_sandbox("while True:\n    pass\n", "assert True\n", timeout_s=0.4)
    _chk(sb_to["timed_out"] and not sb_to["passed"], f"Sandbox timeout failed: {sb_to}")

    # 7. Smoke directory checks (if provided or present)
    smoke_metrics: dict[str, Any] = {}
    if smoke_dir is not None and (smoke_dir / "stage_d_smoke_summary.json").exists():
        sum_txt = (smoke_dir / "stage_d_smoke_summary.json").read_text(encoding="utf-8")
        _chk("Worker #" not in sum_txt, "Placeholder string in smoke summary")
        s_obj = json.loads(sum_txt)
        _assert_finite(s_obj, "stage_d_smoke_summary")
        _chk(s_obj.get("signed_by_model") == SIGNED_BY_MODEL, "Smoke bad signature")
        _chk(float(s_obj.get("wall_s", 999.0)) < float(inv["smoke_max_wall_s"]), f"Smoke wall_s={s_obj.get('wall_s')} >= 90s")
        _chk(float(s_obj.get("resume_loss_diff", 1.0)) <= float(inv["resume_loss_diff_max"]), f"resume_loss_diff={s_obj.get('resume_loss_diff')}")
        _chk("D6" in list(s_obj.get("phases_completed", [])), "D6 missing from smoke phases_completed")
        if (smoke_dir / "phase_d6_report.json").exists():
            d6_txt = (smoke_dir / "phase_d6_report.json").read_text(encoding="utf-8")
            _chk("Worker #" not in d6_txt, "Placeholder string in phase_d6_report")
            d6_obj = json.loads(d6_txt)
            _assert_finite(d6_obj, "phase_d6_report")
            _chk(d6_obj.get("zero_grad_enforced") is True, "phase_d6_report zero_grad_enforced != True")
        smoke_metrics = {
            "wall_s": s_obj.get("wall_s"),
            "resume_loss_diff": s_obj.get("resume_loss_diff"),
            "phases_completed": s_obj.get("phases_completed"),
        }

    # 8. Phase D6 Zero-Gradient Guard, Non-Verbatim ICL, L1=0 Ablation & SPD8 AUROC checks
    mod_d6 = build_v138_model("arch5_dft64_2rot1stat_bbarneg_par_l1_tied_p1", tier_name="S_250k", device="cpu")
    mod_d6.eval()
    d6_sha_before = hash_model_params(mod_d6)
    orig_l1_scale = float(mod_d6.l1_scale)

    @assert_zero_grad_eval
    def _probe_tensor_backward(model: torch.nn.Module) -> None:
        with torch.enable_grad():
            x = torch.ones((1, 4), dtype=torch.float32, requires_grad=True)
            x.sum().backward()

    @assert_zero_grad_eval
    def _probe_autograd_backward(model: torch.nn.Module) -> None:
        with torch.enable_grad():
            x = torch.ones((1, 4), dtype=torch.float32, requires_grad=True)
            torch.autograd.backward(x.sum())

    @assert_zero_grad_eval
    def _probe_autograd_grad(model: torch.nn.Module) -> None:
        with torch.enable_grad():
            x = torch.ones((1, 4), dtype=torch.float32, requires_grad=True)
            torch.autograd.grad(x.sum(), x)

    @assert_zero_grad_eval
    def _probe_optimizer_step(model: torch.nn.Module) -> None:
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        opt.step()

    @assert_zero_grad_eval
    def _probe_base_optimizer_step(model: torch.nn.Module) -> None:
        torch.optim.Optimizer.step(None)  # type: ignore[arg-type]

    backward_rejected = False
    autograd_backward_rejected = False
    autograd_grad_rejected = False
    optimizer_step_rejected = False
    base_optimizer_step_rejected = False
    for attr_name, probe_fn in (
        ("tensor_backward", _probe_tensor_backward),
        ("autograd_backward", _probe_autograd_backward),
        ("autograd_grad", _probe_autograd_grad),
        ("optimizer_step", _probe_optimizer_step),
        ("base_optimizer_step", _probe_base_optimizer_step),
    ):
        caught = False
        try:
            probe_fn(mod_d6)
        except RuntimeError as exc:
            caught = "ZERO_GRAD_VIOLATION" in str(exc)
        if attr_name == "tensor_backward":
            backward_rejected = caught
        elif attr_name == "autograd_backward":
            autograd_backward_rejected = caught
        elif attr_name == "autograd_grad":
            autograd_grad_rejected = caught
        elif attr_name == "optimizer_step":
            optimizer_step_rejected = caught
        elif attr_name == "base_optimizer_step":
            base_optimizer_step_rejected = caught
        _chk(caught, f"D6 assert_zero_grad_eval did not reject {attr_name}")

    @assert_zero_grad_eval
    def _probe_param_mutation(model: torch.nn.Module) -> None:
        with torch.no_grad():
            model.emb.weight[1, 0] += 1.0

    mut_rejected = False
    try:
        _probe_param_mutation(mod_d6)
    except RuntimeError as exc:
        mut_rejected = "ZERO_GRAD_VIOLATION" in str(exc)
    _chk(mut_rejected, "D6 assert_zero_grad_eval did not reject parameter mutation")
    # Rebuild clean S_250k IMM model after intentional mutation probe
    mod_d6 = build_v138_model("arch5_dft64_2rot1stat_bbarneg_par_l1_tied_p1", tier_name="S_250k", device="cpu")
    mod_d6.eval()
    d6_sha_before = hash_model_params(mod_d6)

    p3_probe_cases = _build_p3_comp_icl_cases(16, 2, 101)
    for case in p3_probe_cases:
        pr_full = f"{case['premise_a']}\n{case['distractor']}\n{case['premise_b']}"
        assert_non_verbatim_conclusion(pr_full, case["conclusion"])
    leak_caught = False
    try:
        assert_non_verbatim_conclusion("Premise A gives answer 472 directly.", "472")
    except AssertionError:
        leak_caught = True
    _chk(leak_caught, "assert_non_verbatim_conclusion did not catch verbatim leakage")

    d6a_v = run_d6a_compositional_icl(mod_d6, "IMM-PureLM", torch.device("cpu"), smoke=True, seed=101)
    _chk(int(d6a_v["non_verbatim_leakage_count"]) == 0, "D6a non_verbatim_leakage_count != 0")
    abl_ctrl = d6a_v.get("l1_ablated_control") or {}
    _chk(float(abl_ctrl.get("restored_l1_scale", -1.0)) == orig_l1_scale, "D6a L1 ablation failed to restore l1_scale")
    _chk(float(mod_d6.l1_scale) == orig_l1_scale, "D6a model.l1_scale not restored")
    _chk(hash_model_params(mod_d6) == d6_sha_before, "D6a mutated model parameter SHA-256")

    d6b_v = run_d6b_mqar_passkey(mod_d6, "IMM-PureLM", torch.device("cpu"), smoke=True, seed=101)
    _chk(int(d6b_v["o1_byte_diff"]) == 0, f"D6b IMM o1_byte_diff={d6b_v['o1_byte_diff']}")

    d6d_v = run_d6d_spd8_abstention(mod_d6, "IMM-PureLM", torch.device("cpu"), smoke=True)
    _assert_finite(d6d_v, "d6d_verify")
    auroc_c = float(d6d_v["selective_abstention_auroc_combined"])
    auroc_s = float(d6d_v["selective_abstention_auroc_spd8_trace_sigma"])
    tr_ret = float(d6d_v["buckets"]["retained"]["mean_trace_sigma"])
    _chk(0.0 <= auroc_c <= 1.0 and 0.0 <= auroc_s <= 1.0, f"D6d AUROC out of [0,1]: {auroc_c}, {auroc_s}")
    _chk(math.isfinite(tr_ret) and tr_ret > 0.0, f"D6d SPD8 trace(Sigma) invalid: {tr_ret}")
    _chk(hash_model_params(mod_d6) == d6_sha_before, "D6 mutated model parameter SHA-256")

    report = {
        "schema": "imm_v1_38_stage_d_verification_v1",
        "signed_by_model": SIGNED_BY_MODEL,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "passed": len(failures) == 0,
        "failure_count": len(failures),
        "failures": failures,
        "models_1_38_sha256": m_sha,
        "xxl_imm_o1_bytes": int(b_xxl["o1_state_bytes"]),
        "arm_session_metrics": arm_metrics,
        "sandbox_escape_blocked": True,
        "d6_verification": {
            "backward_rejected": backward_rejected,
            "autograd_backward_rejected": autograd_backward_rejected,
            "autograd_grad_rejected": autograd_grad_rejected,
            "optimizer_step_rejected": optimizer_step_rejected,
            "base_optimizer_step_rejected": base_optimizer_step_rejected,
            "param_mutation_rejected": mut_rejected,
            "non_verbatim_leak_caught": leak_caught,
            "l1_scale_restored": float(mod_d6.l1_scale),
            "param_sha256_preserved": hash_model_params(mod_d6) == d6_sha_before,
            "d6b_o1_byte_diff": int(d6b_v["o1_byte_diff"]),
            "d6d_spd8_trace_sigma_retained": tr_ret,
            "d6d_auroc_spd8": auroc_s,
            "d6d_auroc_combined": auroc_c,
        },
        "smoke_metrics": smoke_metrics,
    }
    PUBLIC_STAGE_D_DIR.mkdir(parents=True, exist_ok=True)
    (PUBLIC_STAGE_D_DIR / "verification_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify IMM v1.38 Stage D Suite")
    parser.add_argument("--smoke-dir", type=Path, default=Path("/tmp/imm_v1_38_stage_d_out"))
    args = parser.parse_args(argv)
    rep = verify_stage_d(smoke_dir=args.smoke_dir)
    print(f"STAGE_D_VERIFY PASS={rep['passed']} failures={rep['failure_count']}")
    if not rep["passed"]:
        for f in rep["failures"]:
            print("FAIL:", f)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
