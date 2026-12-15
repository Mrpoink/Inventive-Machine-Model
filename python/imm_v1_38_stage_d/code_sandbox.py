"""Hardened 5-layer pure-Python subprocess execution sandbox for Stage D Phase D5."""

from __future__ import annotations

import ast
import json
import os
import resource
import secrets
import signal
import subprocess
import sys
import tempfile
from typing import Any

DEFAULT_TIMEOUT_S = 2.0
DEFAULT_MEM_LIMIT_BYTES = 384 * 1024 * 1024  # 384 MiB RLIMIT_AS for isolated Python

ALLOWED_STDLIB_MODULES: frozenset[str] = frozenset(
    {
        "math",
        "cmath",
        "collections",
        "itertools",
        "functools",
        "heapq",
        "bisect",
        "typing",
        "dataclasses",
        "re",
        "string",
        "json",
        "copy",
        "operator",
        "fractions",
        "decimal",
        "statistics",
        "enum",
        "abc",
        "array",
        "random",
        "datetime",
        "numbers",
    }
)

_SAFE_MAGIC_DUNDERS: frozenset[str] = frozenset(
    {
        "__init__",
        "__add__",
        "__contains__",
        "__lt__",
        "__le__",
        "__gt__",
        "__ge__",
        "__eq__",
        "__ne__",
        "__len__",
        "__iter__",
        "__next__",
        "__repr__",
        "__str__",
        "__hash__",
        "__getitem__",
        "__setitem__",
        "__bool__",
    }
)

_BLOCKED_DUNDERS: frozenset[str] = frozenset(
    {
        "__subclasses__",
        "__bases__",
        "__base__",
        "__mro__",
        "__globals__",
        "__builtins__",
        "__code__",
        "__closure__",
        "__import__",
        "__loader__",
        "__spec__",
        "__dict__",
        "__class__",
        "__getattribute__",
        "__setattr__",
        "__delattr__",
        "__reduce__",
        "__reduce_ex__",
        "__init_subclass__",
        "__set_name__",
        "__func__",
        "__self__",
        "__wrapped__",
        "__annotations__",
        "__traceback__",
    }
)

_BLOCKED_FRAME_ATTRS: frozenset[str] = frozenset(
    {
        "gi_frame",
        "gi_code",
        "gi_running",
        "gi_yieldfrom",
        "cr_frame",
        "cr_code",
        "cr_running",
        "cr_await",
        "cr_origin",
        "ag_frame",
        "ag_code",
        "ag_running",
        "ag_await",
        "f_back",
        "f_locals",
        "f_globals",
        "f_builtins",
        "f_code",
        "f_trace",
        "tb_frame",
        "tb_next",
        "tb_lineno",
        "tb_lasti",
        "co_code",
        "co_consts",
        "co_freevars",
        "co_names",
        "co_varnames",
        "co_cellvars",
        "func_globals",
        "func_code",
        "func_closure",
        "func_defaults",
    }
)

_BLOCKED_CALL_NAMES: frozenset[str] = frozenset(
    {
        "open",
        "exec",
        "eval",
        "compile",
        "__import__",
        "breakpoint",
        "input",
        "globals",
        "locals",
        "vars",
        "dir",
        "attrgetter",
        "methodcaller",
    }
)

_BLOCKED_NAME_IDS: frozenset[str] = frozenset(
    {
        "open",
        "exec",
        "eval",
        "compile",
        "__import__",
        "breakpoint",
        "globals",
        "locals",
        "vars",
        "dir",
        "attrgetter",
        "methodcaller",
        "__builtins__",
        "__loader__",
        "__spec__",
    }
)

_BLOCKED_ATTRS: frozenset[str] = (
    _BLOCKED_DUNDERS
    | _BLOCKED_FRAME_ATTRS
    | frozenset(
        {
            "system",
            "popen",
            "Popen",
            "spawn",
            "posix_spawn",
            "posix_spawnp",
            "fork",
            "dlopen",
            "symlink",
            "mkfifo",
            "connect",
            "socket",
            "attrgetter",
            "methodcaller",
            "bltns",
            "_os",
            "_sys",
            "sys",
        }
    )
)


def check_candidate_ast_safety(code_src: str) -> tuple[bool, bool, str]:
    """Layer 1: Strict pre-exec AST allowlist & introspection/escape dunder gate.

    Returns (ast_valid, security_blocked, reason).
    """
    try:
        tree = ast.parse(code_src, mode="exec")
    except SyntaxError as exc:
        return False, False, f"SyntaxError: {exc}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in ALLOWED_STDLIB_MODULES:
                    return True, True, f"SANDBOX_BLOCKED: disallowed import {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0 or not node.module:
                return True, True, "SANDBOX_BLOCKED: relative import disallowed"
            root = node.module.split(".")[0]
            if root not in ALLOWED_STDLIB_MODULES:
                return True, True, f"SANDBOX_BLOCKED: disallowed import-from {node.module}"
            for alias in node.names:
                if alias.name in ("attrgetter", "methodcaller") or alias.name.startswith("_"):
                    return True, True, f"SANDBOX_BLOCKED: disallowed import symbol {alias.name}"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in _BLOCKED_CALL_NAMES:
                return True, True, f"SANDBOX_BLOCKED: disallowed builtin call {node.func.id}"
            if isinstance(node.func, ast.Name) and node.func.id in ("getattr", "hasattr"):
                for arg in node.args[1:2]:
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                        if (
                            arg.value in _BLOCKED_DUNDERS
                            or arg.value in _BLOCKED_FRAME_ATTRS
                            or arg.value.startswith("_")
                        ):
                            return True, True, f"SANDBOX_BLOCKED: {node.func.id} on {arg.value!r}"
        elif isinstance(node, ast.Name):
            if node.id in _BLOCKED_NAME_IDS:
                return True, True, f"SANDBOX_BLOCKED: disallowed name {node.id}"
        elif isinstance(node, ast.Attribute):
            if node.attr in _BLOCKED_ATTRS or ("__" in node.attr and node.attr not in _SAFE_MAGIC_DUNDERS):
                return True, True, f"SANDBOX_BLOCKED: blocked attribute .{node.attr}"
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            val = node.value
            if "__" in val or "attrgetter" in val or "methodcaller" in val:
                return True, True, f"SANDBOX_BLOCKED: blocked string literal {val!r}"
            for fa in _BLOCKED_FRAME_ATTRS:
                if fa in val:
                    return True, True, f"SANDBOX_BLOCKED: blocked frame string literal {fa!r}"
    return True, False, ""


_RUNNER_SCRIPT = r"""
import builtins as _py_builtins
import io as _io_mod
import json
import os as _os_mod
import posix as _posix_mod
import subprocess as _subprocess_mod
import sys
import traceback
import types as _types_mod

# Pre-import all allowlisted pure-compute modules BEFORE arming the strict audit hook
import abc
import array
import bisect
import cmath
import collections
import collections.abc
import copy
import dataclasses
import datetime
import decimal
import enum
import fractions
import functools
import heapq
import itertools
import json as _json_mod
import math
import numbers
import operator
import random
import re
import string
import statistics
import typing

ALLOWED_MODULES = frozenset({
    "math", "cmath", "collections", "itertools", "functools", "heapq", "bisect",
    "typing", "dataclasses", "re", "string", "json", "copy", "operator",
    "fractions", "decimal", "statistics", "enum", "abc", "array", "random",
    "datetime", "numbers",
})

BLOCKED_DUNDERS = frozenset({
    "__subclasses__", "__bases__", "__base__", "__mro__", "__globals__",
    "__builtins__", "__code__", "__closure__", "__import__", "__loader__",
    "__spec__", "__dict__", "__class__", "__getattribute__", "__setattr__",
    "__delattr__", "__reduce__", "__reduce_ex__", "__init_subclass__",
    "__set_name__", "__func__", "__self__", "__wrapped__", "__annotations__",
    "__traceback__",
})

BLOCKED_FRAME_ATTRS = frozenset({
    "gi_frame", "gi_code", "gi_running", "gi_yieldfrom",
    "cr_frame", "cr_code", "cr_running", "cr_await", "cr_origin",
    "ag_frame", "ag_code", "ag_running", "ag_await",
    "f_back", "f_locals", "f_globals", "f_builtins", "f_code", "f_trace",
    "tb_frame", "tb_next", "tb_lineno", "tb_lasti",
    "co_code", "co_consts", "co_freevars", "co_names", "co_varnames", "co_cellvars",
    "func_globals", "func_code", "func_closure", "func_defaults",
})

_ORIG_IMPORT = _py_builtins.__import__
_ORIG_GETATTR = _py_builtins.getattr
_ORIG_HASATTR = _py_builtins.hasattr
_BLOCKED_MOD_REFS = (_os_mod, _posix_mod, sys, _subprocess_mod, _io_mod, _py_builtins)
_SAFE_MOD_CACHE = {}
_SYS_MODULES = sys.modules
_SYS_GETFRAME = sys._getframe
_SYS_ADDAUDITHOOK = sys.addaudithook
_ALLOWED_STDLIB_COMPILE_FILES = frozenset({dataclasses.__file__, collections.__file__})


def _blocked_operator_helper(*_args, **_kwargs):
    raise PermissionError("SANDBOX_BLOCKED: operator attrgetter/methodcaller disallowed")


def _make_safe_module(mod):
    safe_m = _types_mod.ModuleType(mod.__name__)
    for k, v in vars(mod).items():
        if k.startswith("_") and k != "__name__":
            continue
        if any(v is bm for bm in _BLOCKED_MOD_REFS):
            continue
        if getattr(v, "__name__", "") in ("os", "posix", "sys", "subprocess", "io", "_io", "builtins"):
            continue
        if mod.__name__ == "operator" and k in ("attrgetter", "methodcaller"):
            continue
        setattr(safe_m, k, v)
    return safe_m


def _prewarm_safe_modules() -> None:
    for m_name in tuple(ALLOWED_MODULES) + ("collections.abc",):
        if m_name in _SYS_MODULES:
            _SAFE_MOD_CACHE[m_name] = _make_safe_module(_SYS_MODULES[m_name])


def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    name_s = str(name)
    root = name_s.split(".")[0]
    if level != 0 or root not in ALLOWED_MODULES:
        raise PermissionError(f"SANDBOX_BLOCKED: disallowed import {name!r}")
    mod = _ORIG_IMPORT(name_s, globals, locals, fromlist, level)
    if fromlist:
        for attr in fromlist:
            attr_s = str(attr)
            if root == "operator" and attr_s in ("attrgetter", "methodcaller"):
                raise PermissionError(f"SANDBOX_BLOCKED: operator.{attr_s} disallowed")
            if attr_s.startswith("_"):
                raise PermissionError(f"SANDBOX_BLOCKED: private symbol import {name_s}.{attr_s}")
        if name_s not in _SAFE_MOD_CACHE:
            _SAFE_MOD_CACHE[name_s] = _make_safe_module(mod)
        return _SAFE_MOD_CACHE[name_s]
    if root not in _SAFE_MOD_CACHE:
        _SAFE_MOD_CACHE[root] = _make_safe_module(_SYS_MODULES[root])
    return _SAFE_MOD_CACHE[root]


def _safe_getattr(obj, name, *default):
    name_s = str(name)
    if name_s in BLOCKED_DUNDERS or name_s in BLOCKED_FRAME_ATTRS or name_s.startswith("_"):
        raise PermissionError(f"SANDBOX_BLOCKED: getattr blocked for {name_s!r}")
    return _ORIG_GETATTR(obj, name, *default)


def _safe_hasattr(obj, name):
    name_s = str(name)
    if name_s in BLOCKED_DUNDERS or name_s in BLOCKED_FRAME_ATTRS or name_s.startswith("_"):
        raise PermissionError(f"SANDBOX_BLOCKED: hasattr blocked for {name_s!r}")
    return _ORIG_HASATTR(obj, name)


def _build_safe_builtins() -> dict:
    keep = (
        "abs", "all", "any", "ascii", "bin", "bool", "bytearray", "bytes",
        "callable", "chr", "classmethod", "complex", "dict", "divmod",
        "enumerate", "filter", "float", "format", "frozenset", "hash", "hex",
        "int", "isinstance", "issubclass", "iter", "len", "list", "map",
        "max", "min", "next", "object", "oct", "ord", "pow", "print",
        "property", "range", "repr", "reversed", "round", "set", "slice",
        "sorted", "staticmethod", "str", "sum", "super", "tuple", "type", "zip",
        "__build_class__",
        "Exception", "BaseException", "ArithmeticError", "AssertionError",
        "AttributeError", "EOFError", "FloatingPointError", "GeneratorExit",
        "ImportError", "IndexError", "KeyError", "KeyboardInterrupt",
        "LookupError", "MemoryError", "NameError", "NotImplementedError",
        "OSError", "OverflowError", "PermissionError", "RecursionError",
        "RuntimeError", "StopIteration", "SyntaxError", "SystemError",
        "TypeError", "ValueError", "ZeroDivisionError",
    )
    safe = {k: _ORIG_GETATTR(_py_builtins, k) for k in keep}
    safe["__import__"] = _safe_import
    safe["getattr"] = _safe_getattr
    safe["hasattr"] = _safe_hasattr
    return safe


def _install_audit_hook(allowed_code_objs: tuple) -> None:
    blocked_exact = frozenset({"open", "code.__new__"})
    blocked_prefixes = (
        "os.",
        "posix.",
        "subprocess.",
        "socket.",
        "urllib.",
        "http.",
        "ftplib.",
        "smtplib.",
        "open.",
        "sqlite3.",
        "ctypes.",
        "cffi.",
        "shutil.",
        "tempfile.",
        "pathlib.",
        "mmap.",
        "fcntl.",
        "pty.",
        "signal.",
        "gc.",
        "sys._getframe.",
        "code.__new__",
    )
    getframe = _SYS_GETFRAME
    allowed_files = _ALLOWED_STDLIB_COMPILE_FILES
    collections_file = collections.__file__
    in_hook = False

    def _hook(event: str, args: tuple) -> None:
        nonlocal in_hook
        if in_hook:
            return
        in_hook = True
        try:
            if event in blocked_exact:
                raise PermissionError(f"SANDBOX_BLOCKED: audit event={event}")
            for pref in blocked_prefixes:
                if event.startswith(pref):
                    raise PermissionError(f"SANDBOX_BLOCKED: audit event={event}")
            if event == "sys._getframe":
                caller = getframe(1)
                if caller.f_code.co_filename == collections_file and caller.f_code.co_name == "namedtuple":
                    return
                raise PermissionError("SANDBOX_BLOCKED: audit event=sys._getframe")
            if event == "compile":
                src_fname = args[1] if len(args) > 1 else None
                caller = getframe(1)
                if (
                    src_fname == "<string>"
                    and caller.f_code.co_filename in allowed_files
                    and caller.f_code.co_name in ("_create_fn", "namedtuple")
                ):
                    return
                raise PermissionError("SANDBOX_BLOCKED: audit event=compile")
            if event == "exec":
                code_arg = args[0] if args else None
                if any(code_arg is co for co in allowed_code_objs):
                    return
                caller = getframe(1)
                if (
                    caller.f_code.co_filename in allowed_files
                    and caller.f_code.co_name in ("_create_fn", "namedtuple")
                ):
                    return
                raise PermissionError("SANDBOX_BLOCKED: nested exec disallowed")
            if event == "import":
                mod_name = str(args[0]) if args else ""
                root = mod_name.split(".")[0]
                if root not in ALLOWED_MODULES:
                    raise PermissionError(f"SANDBOX_BLOCKED: audit import={mod_name}")
        finally:
            in_hook = False

    _SYS_ADDAUDITHOOK(_hook)


def _exec_isolated(code_obj, tests_obj, ns) -> tuple[bool, bool, str]:
    try:
        exec(code_obj, ns, ns)
        exec(tests_obj, ns, ns)
        return True, False, ""
    except PermissionError as exc:
        return False, True, f"PermissionError: {exc}"
    except (SystemExit, KeyboardInterrupt, GeneratorExit) as exc:
        return False, True, f"SANDBOX_BLOCKED: {type(exc).__name__}: {exc}"
    except BaseException:
        tb = traceback.format_exc(limit=4)
        return False, ("SANDBOX_BLOCKED" in tb), tb


def main() -> None:
    payload = json.loads(sys.stdin.read())
    code_src = payload["code"]
    tests_src = payload["tests"]
    nonce_fd = int(payload["nonce_fd"])
    del payload

    # Redirect fd 1/2 to /dev/null and keep private result pipe handle
    res_fd = _os_mod.dup(1)
    devnull_fd = _os_mod.open(_os_mod.devnull, _os_mod.O_WRONLY)
    _os_mod.dup2(devnull_fd, 1)
    _os_mod.dup2(devnull_fd, 2)
    _os_mod.close(devnull_fd)
    result_stream = _os_mod.fdopen(res_fd, "w", encoding="utf-8")
    nonce_stream = _os_mod.fdopen(nonce_fd, "r", encoding="utf-8")

    code_obj = compile(code_src, "<candidate>", "exec")
    tests_obj = compile(tests_src, "<tests>", "exec")
    del code_src, tests_src

    _prewarm_safe_modules()
    operator.attrgetter = _blocked_operator_helper
    operator.methodcaller = _blocked_operator_helper
    if hasattr(random, "_os"):
        delattr(random, "_os")

    _install_audit_hook((code_obj, tests_obj))
    ns = {"__name__": "__sandbox__", "__builtins__": _build_safe_builtins()}
    sys_ref = sys
    stringio_cls = _io_mod.StringIO

    # Scrub privileged module references from harness globals before untrusted execution
    g = globals()
    for _priv_k in (
        "_os_mod", "_posix_mod", "_subprocess_mod", "_io_mod", "_types_mod",
        "_py_builtins", "_BLOCKED_MOD_REFS", "_SYS_MODULES", "_SYS_GETFRAME",
        "_SYS_ADDAUDITHOOK", "_make_safe_module", "_prewarm_safe_modules",
        "_install_audit_hook", "_build_safe_builtins", "sys", "operator", "random",
    ):
        g.pop(_priv_k, None)

    orig_out = sys_ref.stdout
    orig_err = sys_ref.stderr
    sys_ref.stdout = stringio_cls()
    sys_ref.stderr = stringio_cls()
    try:
        passed, sec_blk, err_msg = _exec_isolated(code_obj, tests_obj, ns)
    finally:
        sys_ref.stdout = orig_out
        sys_ref.stderr = orig_err

    nonce_val = nonce_stream.read().strip()
    nonce_stream.close()
    result_stream.write(
        json.dumps(
            {
                "nonce": nonce_val,
                "passed": passed,
                "security_blocked": sec_blk,
                "stderr": err_msg,
            }
        )
        + "\n"
    )
    result_stream.flush()


if __name__ == "__main__":
    main()
"""


def _make_preexec_limits(mem_limit_bytes: int, cpu_limit_s: int):
    def _apply() -> None:
        resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_limit_s, cpu_limit_s))
        resource.setrlimit(resource.RLIMIT_NPROC, (0, 0))
        try:
            _, hard = resource.getrlimit(resource.RLIMIT_AS)
            target = mem_limit_bytes if hard == resource.RLIM_INFINITY else min(mem_limit_bytes, hard)
            resource.setrlimit(resource.RLIMIT_AS, (target, target))
        except Exception:
            pass

    return _apply


def run_python_in_sandbox(
    code_src: str,
    tests_src: str,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    mem_limit_bytes: int = DEFAULT_MEM_LIMIT_BYTES,
) -> dict[str, Any]:
    """Execute candidate code + unit tests inside 5-layer isolated subprocess sandbox."""
    ast_valid, sec_ast, ast_msg = check_candidate_ast_safety(code_src)
    if not ast_valid:
        return {
            "ast_valid": False,
            "passed": False,
            "timed_out": False,
            "security_blocked": False,
            "stderr": ast_msg,
        }
    if sec_ast:
        return {
            "ast_valid": True,
            "passed": False,
            "timed_out": False,
            "security_blocked": True,
            "stderr": ast_msg,
        }
    try:
        ast.parse(tests_src, mode="exec")
    except SyntaxError as exc:
        return {
            "ast_valid": True,
            "passed": False,
            "timed_out": False,
            "security_blocked": False,
            "stderr": f"Test SyntaxError: {exc}",
        }

    clean_env = {
        "PATH": "",
        "PYTHONHASHSEED": "0",
        "PYTHONDONTWRITEBYTECODE": "1",
        "CUDA_VISIBLE_DEVICES": "",
    }
    cpu_lim = max(1, min(2, int(timeout_s + 0.99)))
    nonce = secrets.token_hex(16)
    nonce_r, nonce_w = os.pipe()
    os.write(nonce_w, nonce.encode("utf-8"))
    os.close(nonce_w)

    payload = json.dumps({"code": code_src, "tests": tests_src, "nonce_fd": nonce_r})

    try:
        with tempfile.TemporaryDirectory() as sandbox_cwd:
            try:
                proc = subprocess.run(
                    [sys.executable, "-I", "-S", "-c", _RUNNER_SCRIPT],
                    input=payload,
                    text=True,
                    capture_output=True,
                    timeout=float(timeout_s),
                    env=clean_env,
                    cwd=sandbox_cwd,
                    pass_fds=(nonce_r,),
                    preexec_fn=_make_preexec_limits(int(mem_limit_bytes), cpu_lim),
                    check=False,
                )
            except subprocess.TimeoutExpired:
                return {
                    "ast_valid": True,
                    "passed": False,
                    "timed_out": True,
                    "security_blocked": False,
                    "stderr": f"TimeoutExpired after {timeout_s}s",
                }
    finally:
        try:
            os.close(nonce_r)
        except OSError:
            pass

    if proc.returncode == -signal.SIGXCPU:
        return {
            "ast_valid": True,
            "passed": False,
            "timed_out": True,
            "security_blocked": False,
            "stderr": f"RLIMIT_CPU ({cpu_lim}s) exceeded",
        }

    stdout_lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    if proc.returncode == 0 and len(stdout_lines) == 1:
        try:
            res = json.loads(stdout_lines[0])
            if res.get("nonce") == nonce:
                return {
                    "ast_valid": True,
                    "passed": bool(res.get("passed", False)),
                    "timed_out": False,
                    "security_blocked": bool(res.get("security_blocked", False)),
                    "stderr": str(res.get("stderr", "")),
                }
        except json.JSONDecodeError:
            pass

    sec_err = "PermissionError" in proc.stderr or "SANDBOX_BLOCKED" in proc.stderr
    return {
        "ast_valid": True,
        "passed": False,
        "timed_out": False,
        "security_blocked": sec_err,
        "stderr": (proc.stderr or proc.stdout or f"Exit code {proc.returncode}")[:500],
    }
