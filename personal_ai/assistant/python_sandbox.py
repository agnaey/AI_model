"""Restricted/sandboxed local Python execution using AST allowlisting."""

from __future__ import annotations

import ast
import collections
from contextlib import redirect_stdout
import datetime
import io
import itertools
import json
import math
import re
import statistics
import threading
from typing import Any

ALLOWED_MODULES = {
    "math": math,
    "statistics": statistics,
    "datetime": datetime,
    "json": json,
    "re": re,
    "collections": collections,
    "itertools": itertools,
}

BLOCKED_NAMES = {
    "__import__",
    "eval",
    "exec",
    "compile",
    "open",
    "input",
    "getattr",
    "setattr",
    "delattr",
    "globals",
    "locals",
    "vars",
    "dir",
    "breakpoint",
    "exit",
    "quit",
    "os",
    "sys",
    "subprocess",
    "socket",
    "shutil",
    "pathlib",
    "ctypes",
}

SAFE_BUILTINS = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "filter": filter,
    "float": float,
    "int": int,
    "len": len,
    "list": list,
    "map": map,
    "max": max,
    "min": min,
    "pow": pow,
    "print": print,
    "range": range,
    "round": round,
    "set": set,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
}


def _safe_import(name: str, *args: Any, **kwargs: Any) -> Any:
    if name in ALLOWED_MODULES:
        return ALLOWED_MODULES[name]
    raise ImportError(f"Import of '{name}' is blocked in sandbox.")


def _validate_ast(code: str) -> ast.Module:
    tree = ast.parse(code, mode="exec")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in ALLOWED_MODULES:
                    raise ValueError(f"Module '{alias.name}' is not allowed in sandbox.")
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if mod not in ALLOWED_MODULES:
                raise ValueError(f"Module '{node.module}' is not allowed in sandbox.")
        elif isinstance(node, ast.Name):
            if node.id in BLOCKED_NAMES or node.id.startswith("__"):
                raise ValueError(f"Identifier '{node.id}' is blocked in sandbox.")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__") or node.attr in {"format", "format_map"}:
                raise ValueError(f"Attribute '{node.attr}' is blocked in sandbox.")
    return tree


def run_restricted_python(code: str, timeout_seconds: float = 3.0) -> dict[str, Any]:
    """Execute a restricted Python snippet safely with AST checks and timeout."""
    if not code.strip():
        return {"success": False, "output": "", "error": "Code cannot be empty."}

    try:
        tree = _validate_ast(code)
    except (SyntaxError, ValueError) as exc:
        return {"success": False, "output": "", "error": f"Validation error: {exc}"}

    sandbox_builtins = dict(SAFE_BUILTINS)
    sandbox_builtins["__import__"] = _safe_import
    sandbox_globals: dict[str, Any] = {"__builtins__": sandbox_builtins}
    sandbox_locals: dict[str, Any] = {}

    stdout_buf = io.StringIO()
    exec_error: list[str] = []

    def _target() -> None:
        try:
            compiled = compile(tree, "<sandbox>", "exec")
            with redirect_stdout(stdout_buf):
                exec(compiled, sandbox_globals, sandbox_locals)
        except Exception as exc:  # noqa: BLE001
            exec_error.append(f"{type(exc).__name__}: {exc}")

    worker = threading.Thread(target=_target, daemon=True)
    worker.start()
    worker.join(timeout=timeout_seconds)

    if worker.is_alive():
        return {
            "success": False,
            "output": stdout_buf.getvalue(),
            "error": f"Execution timed out after {timeout_seconds}s.",
        }

    if exec_error:
        return {
            "success": False,
            "output": stdout_buf.getvalue(),
            "error": exec_error[0],
        }

    preview = {
        k: repr(v)[:200]
        for k, v in sandbox_locals.items()
        if not k.startswith("_") and not callable(v)
    }
    return {
        "success": True,
        "output": stdout_buf.getvalue().strip(),
        "error": "",
        "variables": preview,
    }
