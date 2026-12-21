# Copyright (c) 2026 Michael Medek
"""Reject every branch form that core principle 6 of CLAUDE.md forbids, in the Python files given.

Forbidden: a conditional expression, a `for` / `while` / `try` with an `else`, and a final `else` of an `if` chain
that holds anything but the unreachable error: `assert_never(subject)` where the type checker proves the cases
exhaustive, otherwise `raise ValueError("unreachable: ...")`, optionally through `msg`.
"""

import argparse
import ast
import sys
from pathlib import Path

UNREACHABLE = "unreachable"


def _starts_unreachable(*, node: ast.expr) -> bool:
    """Whether a message expression is a string literal or f-string that starts with the unreachable marker."""
    if isinstance(node, ast.Constant):
        return isinstance(node.value, str) and node.value.startswith(UNREACHABLE)
    if isinstance(node, ast.JoinedStr):
        head = node.values[0]
        return isinstance(head, ast.Constant) and isinstance(head.value, str) and head.value.startswith(UNREACHABLE)
    return False


def _raises_value_error(*, stmt: ast.stmt, msg: ast.expr | None) -> bool:
    """Whether a statement raises ValueError with an unreachable message, given inline or as the bound `msg`."""
    if not isinstance(stmt, ast.Raise) or not isinstance(stmt.exc, ast.Call):
        return False
    call = stmt.exc
    if not isinstance(call.func, ast.Name) or call.func.id != "ValueError" or len(call.args) != 1 or call.keywords:
        return False
    arg = call.args[0]
    if isinstance(arg, ast.Name) and arg.id == "msg" and msg is not None:
        return _starts_unreachable(node=msg)
    return _starts_unreachable(node=arg)


def _is_assert_never(*, node: ast.expr) -> bool:
    """Whether an expression is a call of `assert_never` on one subject."""
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "assert_never"
        and len(node.args) == 1
        and not node.keywords
    )


def is_unreachable_error(*, body: list[ast.stmt]) -> bool:
    """Whether an `else` body is nothing but the unreachable error.

    Args:
        body: The statements of the `else`.
    """
    *setup, last = body
    if not setup and isinstance(last, ast.Expr):
        return _is_assert_never(node=last.value)
    if not setup:
        return _raises_value_error(stmt=last, msg=None)
    if len(setup) == 1:  # `msg = "unreachable: ..."` then `raise ValueError(msg)`, the form ruff EM demands
        first = setup[0]
        if not isinstance(first, ast.Assign) or len(first.targets) != 1:
            return False
        target = first.targets[0]
        if not isinstance(target, ast.Name) or target.id != "msg":
            return False
        return _raises_value_error(stmt=last, msg=first.value)
    return False


def _final_else(*, node: ast.If) -> list[ast.stmt]:
    """The body of the final `else` of the `if` chain that starts at node (empty when the chain has none)."""
    tail = node
    while len(tail.orelse) == 1 and isinstance(tail.orelse[0], ast.If):
        tail = tail.orelse[0]
    return tail.orelse


def _elif_heads(*, tree: ast.Module) -> set[int]:
    """The ids of every `if` node that is an `elif` of another chain, so each chain is judged once at its head."""
    heads: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and len(node.orelse) == 1 and isinstance(node.orelse[0], ast.If):
            heads.add(id(node.orelse[0]))
    return heads


def violations(*, path: Path) -> list[str]:
    """Every forbidden branch form in one file, as `path:line: what` lines.

    Args:
        path: The Python file.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    elifs = _elif_heads(tree=tree)
    out: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.IfExp):
            out.append(f"{path}:{node.lineno}: conditional expression")
        elif isinstance(node, ast.For | ast.AsyncFor | ast.While | ast.Try | ast.TryStar) and node.orelse:
            out.append(f"{path}:{node.lineno}: {type(node).__name__.lower()} ... else")
        elif isinstance(node, ast.If) and id(node) not in elifs:
            body = _final_else(node=node)
            if body and not is_unreachable_error(body=body):
                out.append(f"{path}:{body[0].lineno}: else that is not the unreachable error")
    return sorted(out, key=lambda line: int(line.split(":")[1]))


def main() -> None:
    """Report every violation in the given files and exit non-zero when there is one."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    args = parser.parse_args()
    found = [line for path in args.paths for line in violations(path=path)]
    sys.stdout.write("".join(line + "\n" for line in found))
    sys.stdout.write(f"{len(found)} violations\n")
    sys.stdout.flush()
    if found:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
