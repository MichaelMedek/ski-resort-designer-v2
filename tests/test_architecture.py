# Copyright (c) 2026 Michael Medek
"""Architecture: skicore runs unchanged in Pyodide, so it imports only the standard library, numpy and scipy."""

import ast
import importlib
import inspect
import sys
from pathlib import Path

import pytest

import skicore

SRC = Path(skicore.__file__).parent
ROOT = Path(__file__).parent.parent
UNREACHABLE = "unreachable"  # the message every unreachable ValueError starts with
ALLOWED = {"numpy", "scipy", "skicore"}
# terrain_file is the CPython-only reader of the cached DEM: it may use the documented user data dir helper.
CPYTHON_ONLY = {"terrain_file.py": {"platformdirs"}}


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module is not None and node.level == 0:
            out.add(node.module.split(".")[0])
    return out


@pytest.mark.parametrize("path", sorted(SRC.glob("*.py")), ids=lambda p: p.name)
def test_skicore_imports_only_stdlib_numpy_and_scipy(path: Path) -> None:
    if path.name in CPYTHON_ONLY:
        extra = CPYTHON_ONLY[path.name]
    elif path.name not in CPYTHON_ONLY:
        extra = set()
    else:
        msg = f"unreachable: {path.name} is CPython-only or not"
        raise ValueError(msg)
    bad = {m for m in _imports(path) if m not in sys.stdlib_module_names and m not in ALLOWED | extra}
    assert not bad, f"{path.name} imports {bad}"


def test_every_public_function_is_fully_annotated() -> None:
    for path in sorted(SRC.glob("*.py")):
        mod = importlib.import_module(f"skicore.{path.stem}")
        for name, fn in inspect.getmembers(mod, inspect.isfunction):
            if fn.__module__ != mod.__name__ or name.startswith("_"):
                continue
            sig = inspect.signature(fn)
            assert sig.return_annotation is not inspect.Signature.empty, f"{path.stem}.{name} return"
            for p in sig.parameters.values():
                assert p.annotation is not inspect.Parameter.empty, f"{path.stem}.{name}({p.name})"


def _unreachable_text(node: ast.expr) -> bool:
    if isinstance(node, ast.Constant):
        return isinstance(node.value, str) and node.value.startswith(UNREACHABLE)
    if isinstance(node, ast.JoinedStr):
        head = node.values[0]
        return isinstance(head, ast.Constant) and isinstance(head.value, str) and head.value.startswith(UNREACHABLE)
    return False


def _raises_unreachable(stmt: ast.stmt, msg: ast.expr | None) -> bool:
    """`raise ValueError(<unreachable text>)`, the text given inline or bound to `msg` just before."""
    if not isinstance(stmt, ast.Raise) or not isinstance(stmt.exc, ast.Call):
        return False
    call = stmt.exc
    if not isinstance(call.func, ast.Name) or call.func.id != "ValueError" or len(call.args) != 1 or call.keywords:
        return False
    arg = call.args[0]
    if isinstance(arg, ast.Name) and arg.id == "msg" and msg is not None:
        return _unreachable_text(msg)
    return _unreachable_text(arg)


def _is_unreachable_else(body: list[ast.stmt]) -> bool:
    """`assert_never(subject)`, `msg = "unreachable: ..."` then `raise ValueError(msg)`, or that raise inline."""
    *setup, last = body
    if not setup and isinstance(last, ast.Expr):
        call = last.value
        return (
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Name)
            and call.func.id == "assert_never"
            and len(call.args) == 1
            and not call.keywords
        )
    if not setup:
        return _raises_unreachable(last, None)
    if len(setup) == 1:
        first = setup[0]
        if not isinstance(first, ast.Assign) or len(first.targets) != 1:
            return False
        target = first.targets[0]
        if not isinstance(target, ast.Name) or target.id != "msg":
            return False
        return _raises_unreachable(last, first.value)
    return False


def _final_else(node: ast.If) -> list[ast.stmt]:
    tail = node
    while len(tail.orelse) == 1 and isinstance(tail.orelse[0], ast.If):
        tail = tail.orelse[0]
    return tail.orelse


def _branch_violations(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    # Every `elif` is judged with the chain it continues, so a chain is judged once at its head.
    elifs = {
        id(n.orelse[0])
        for n in ast.walk(tree)
        if isinstance(n, ast.If) and len(n.orelse) == 1 and isinstance(n.orelse[0], ast.If)
    }
    where = path.relative_to(ROOT)
    out: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.IfExp):
            out.append(f"{where}:{node.lineno}: conditional expression")
        elif isinstance(node, ast.For | ast.AsyncFor | ast.While | ast.Try | ast.TryStar) and node.orelse:
            out.append(f"{where}:{node.lineno}: {type(node).__name__.lower()} ... else")
        elif isinstance(node, ast.If) and id(node) not in elifs:
            body = _final_else(node)
            if body and not _is_unreachable_else(body):
                out.append(f"{where}:{body[0].lineno}: else that is not the unreachable error")
    return sorted(out, key=lambda line: int(line.split(":")[1]))


def test_every_else_is_the_unreachable_error_and_no_conditional_expression_exists() -> None:
    """CLAUDE.md core principle 6, the gate over every Python file of the package, the scripts and the tests."""
    paths = [
        *sorted(SRC.glob("*.py")),
        *sorted((ROOT / "scripts").glob("*.py")),
        *sorted((ROOT / "tests").glob("*.py")),
    ]
    found = [line for path in paths for line in _branch_violations(path)]
    assert not found, "\n".join(found)
