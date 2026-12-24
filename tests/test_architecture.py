# Copyright (c) 2026 Michael Medek
"""Architecture: skicore runs unchanged in Pyodide, so it imports only the standard library, numpy and scipy."""

import ast
import builtins
import importlib
import inspect
import itertools
import json
import re
import sys
from pathlib import Path
from typing import assert_never

import numpy as np
import pytest

import skicore

SRC = Path(skicore.__file__).parent
ROOT = Path(__file__).parent.parent
UNREACHABLE = "unreachable"  # the message every unreachable ValueError starts with
ALLOWED = {"numpy", "scipy", "skicore"}
# terrain_file is the CPython-only reader of the cached DEM: it may use the documented user data dir helper.
CPYTHON_ONLY = {"terrain_file.py": {"platformdirs"}}


def _imports(*, path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    plain = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    froms = {
        n.module.split(".")[0]
        for n in ast.walk(tree)
        if isinstance(n, ast.ImportFrom) and n.module is not None and n.level == 0
    }
    return plain | froms


@pytest.mark.parametrize("path", sorted(SRC.glob("*.py")), ids=lambda p: p.name)
def test_skicore_imports_only_stdlib_numpy_and_scipy(path: Path) -> None:
    if path.name in CPYTHON_ONLY:
        extra = CPYTHON_ONLY[path.name]
    elif path.name not in CPYTHON_ONLY:
        extra = set()
    else:
        msg = f"unreachable: {path.name} is CPython-only or not"
        raise ValueError(msg)
    bad = {m for m in _imports(path=path) if m not in sys.stdlib_module_names and m not in ALLOWED | extra}
    assert not bad, f"{path.name} imports {bad}"


def test_every_public_function_is_fully_annotated() -> None:
    for path in sorted(SRC.glob("*.py")):
        mod = importlib.import_module(f"skicore.{path.stem}")
        public = [
            (name, fn)
            for name, fn in inspect.getmembers(mod, inspect.isfunction)
            if fn.__module__ == mod.__name__ and not name.startswith("_")
        ]
        for name, fn in public:
            sig = inspect.signature(fn)
            assert sig.return_annotation is not inspect.Signature.empty, f"{path.stem}.{name} return"
            for p in sig.parameters.values():
                assert p.annotation is not inspect.Parameter.empty, f"{path.stem}.{name}({p.name})"


def _unreachable_text(*, node: ast.expr) -> bool:
    """A string, or an f-string whose literal head, that starts with the unreachable text."""
    return _starts_unreachable(node=node) or (
        isinstance(node, ast.JoinedStr) and _starts_unreachable(node=node.values[0])
    )


def _starts_unreachable(*, node: ast.expr) -> bool:
    return isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.startswith(UNREACHABLE)


def _message(*, arg: ast.expr, bound: ast.expr | None) -> ast.expr:
    """The text a ValueError carries: the one bound to `msg` just before when its argument names `msg`."""
    if isinstance(arg, ast.Name) and arg.id == "msg" and isinstance(bound, ast.expr):
        return bound
    elif not isinstance(arg, ast.Name) or arg.id != "msg" or bound is None:
        return arg
    else:
        msg = "unreachable: the argument is the bound msg or not"
        raise ValueError(msg)


def _raises_unreachable(*, stmt: ast.stmt, msg: ast.expr | None) -> bool:
    """`raise ValueError(<unreachable text>)`, the text given inline or bound to `msg` just before."""
    return (
        isinstance(stmt, ast.Raise)
        and isinstance(stmt.exc, ast.Call)
        and isinstance(stmt.exc.func, ast.Name)
        and stmt.exc.func.id == "ValueError"
        and len(stmt.exc.args) == 1
        and not stmt.exc.keywords
        and _unreachable_text(node=_message(arg=stmt.exc.args[0], bound=msg))
    )


def _is_assert_never(*, stmt: ast.stmt) -> bool:
    return (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Call)
        and isinstance(stmt.value.func, ast.Name)
        and stmt.value.func.id == "assert_never"
        and len(stmt.value.args) == 1
        and not stmt.value.keywords
    )


def _is_unreachable_else(*, body: list[ast.stmt]) -> bool:
    """`assert_never(subject)`, `msg = "unreachable: ..."` then `raise ValueError(msg)`, or that raise inline."""
    *setup, last = body
    if not setup:
        return _is_assert_never(stmt=last) or _raises_unreachable(stmt=last, msg=None)
    elif len(setup) == 1:
        first = setup[0]
        return (
            isinstance(first, ast.Assign)
            and len(first.targets) == 1
            and isinstance(first.targets[0], ast.Name)
            and first.targets[0].id == "msg"
            and _raises_unreachable(stmt=last, msg=first.value)
        )
    elif len(setup) > 1:
        return False
    else:
        msg = "unreachable: the setup before the raise is empty, one statement or more"
        raise ValueError(msg)


def _final_else(*, node: ast.If) -> list[ast.stmt]:
    tail = node
    while len(tail.orelse) == 1 and isinstance(tail.orelse[0], ast.If):
        tail = tail.orelse[0]
    return tail.orelse


def _branch_violations(*, source: str, where: str) -> list[str]:
    """Every conditional expression, loop or try else, and if/elif chain whose final else is not the unreachable error.

    A lone `if` guards; an `if` continued by `elif` enumerates a closed set, so it must end in the unreachable else.
    """
    tree = ast.parse(source, filename=where)
    # Every `elif` is judged with the chain it continues, so a chain is judged once at its head.
    elifs = {
        id(n.orelse[0])
        for n in ast.walk(tree)
        if isinstance(n, ast.If) and len(n.orelse) == 1 and isinstance(n.orelse[0], ast.If)
    }
    nodes = list(ast.walk(tree))
    loops = (ast.For, ast.AsyncFor, ast.While, ast.Try, ast.TryStar)
    out = [f"{where}:{n.lineno}: conditional expression" for n in nodes if isinstance(n, ast.IfExp)]
    out += [
        f"{where}:{n.lineno}: {type(n).__name__.lower()} ... else" for n in nodes if isinstance(n, loops) and n.orelse
    ]
    heads = [n for n in nodes if isinstance(n, ast.If) and id(n) not in elifs]
    out += [line for n in heads for line in _chain_violations(node=n, elifs=elifs, where=where)]
    return sorted(out, key=lambda line: int(line.split(":")[1]))


def _chain_violations(*, node: ast.If, elifs: set[int], where: str) -> list[str]:
    """The findings of one if/elif chain: an else that does work, or a chain that ends without its else."""
    body = _final_else(node=node)
    chained = bool(node.orelse) and id(node.orelse[0]) in elifs
    working = [f"{where}:{b[0].lineno}: else that is not the unreachable error" for b in [body] if b]
    working *= bool(body) and not _is_unreachable_else(body=body)
    open_chain = [f"{where}:{node.lineno}: if/elif chain without the unreachable else"] * (not body and chained)
    return working + open_chain


# The statements a guard `if` ends in: each leaves its block early.
EXITS = (ast.Return, ast.Raise, ast.Continue, ast.Break)


def _one_sided_violations(*, source: str, where: str) -> list[str]:
    """Every lone `if` that does work: it names one case of a closed set without the other.

    A lone `if` may only guard, which the guard rule judges; one that does work spells out both cases instead and ends
    in the unreachable else.
    """
    tree = ast.parse(source, filename=where)
    lines = sorted(n.lineno for n in ast.walk(tree) if isinstance(n, ast.If) and not n.orelse and not _is_guard(stmt=n))
    return [f"{where}:{line}: if that does work without its complementary case" for line in lines]


def _is_guard(*, stmt: ast.stmt) -> bool:
    """An `if` without `elif` or `else` whose body ends in return, raise, continue or break."""
    return isinstance(stmt, ast.If) and not stmt.orelse and isinstance(stmt.body[-1], EXITS)


def _blocks(*, tree: ast.AST) -> list[list[ast.stmt]]:
    """Every statement list of the tree but an `elif`, which the rule of its chain judges."""
    return [
        value
        for node in ast.walk(tree)
        for name, value in ast.iter_fields(node)
        if isinstance(value, list)
        and value
        and isinstance(value[0], ast.stmt)
        and not (isinstance(node, ast.If) and name == "orelse" and len(value) == 1 and isinstance(value[0], ast.If))
    ]


def _unclosed_guard(*, block: list[ast.stmt]) -> ast.stmt | None:
    """The first guard of a block unless only guards follow it and the unreachable error closes them."""
    start = next((i for i, stmt in enumerate(block) if _is_guard(stmt=stmt)), len(block))
    tail = list(itertools.dropwhile(lambda stmt: _is_guard(stmt=stmt), block[start:]))
    closed = start == len(block) or (bool(tail) and _is_unreachable_else(body=tail))
    if closed:
        return None
    elif not closed:
        return block[start]
    else:
        assert_never(closed)


def _guard_violations(*, source: str, where: str) -> list[str]:
    """Every block whose guard `if` is followed by work instead of only further guards and then the unreachable error.

    A guard leaves its block early, so its block is one closed set only when no case falls through.
    """
    found = [_unclosed_guard(block=block) for block in _blocks(tree=ast.parse(source, filename=where))]
    lines = sorted(stmt.lineno for stmt in found if stmt is not None)
    return [f"{where}:{line}: guard if followed by work instead of the unreachable error" for line in lines]


# A template literal of a JS module that holds Python: it starts on a new line with an import.
EMBEDDED_PYTHON = re.compile(r"`\n((?:import|from) [^`]*)`")


def _python_sources() -> list[tuple[str, str]]:
    """Every Python source the rules govern: package, scripts, tests, hooks and the Python embedded in JS modules."""
    files = [
        *sorted(SRC.glob("*.py")),
        *sorted((ROOT / "scripts").glob("*.py")),
        *sorted((ROOT / "tests").glob("*.py")),
        *sorted((ROOT / ".claude" / "hooks").glob("*.py")),
    ]
    out = [(p.read_text(encoding="utf-8"), str(p.relative_to(ROOT))) for p in files]
    for js in sorted((ROOT / "docs" / "js").rglob("*.mjs")):
        text = js.read_text(encoding="utf-8")
        out += [(m.group(1), f"{js.relative_to(ROOT)} (embedded Python)") for m in EMBEDDED_PYTHON.finditer(text)]
    return out


def test_every_else_is_the_unreachable_error_and_no_conditional_expression_exists() -> None:
    """CLAUDE.md's closed-sets principle, the gate over every Python source of the repo, embedded ones included."""
    found = [line for source, where in _python_sources() for line in _branch_violations(source=source, where=where)]
    assert not found, "\n".join(found)


def test_a_chain_without_its_final_else_and_embedded_python_are_judged() -> None:
    """Regression: an if/elif chain without an else passed, and Python embedded in a JS module was never read.

    Regression: a lone `if` that does work passed as if it were a guard, so a one-sided branch followed by ordinary work
    (`if uphill: xy = xy[::-1]`) slipped through the closed-sets rule.
    """
    missing = "if a:\n    x = 1\nelif b:\n    x = 2\n"
    one_sided = "if a:\n    x = 1\ng(x)\n"
    guard = "def f(a):\n    if a:\n        return 1\n    assert_never(a)\n"
    both = "if a:\n    x = 1\nelif not a:\n    x = 2\nelse:\n    assert_never(a)\n"
    assert _branch_violations(source=missing, where="m") == ["m:1: if/elif chain without the unreachable else"]
    assert _one_sided_violations(source=one_sided, where="m") == [
        "m:1: if that does work without its complementary case"
    ]
    assert _one_sided_violations(source=guard, where="m") == []
    assert _one_sided_violations(source=both, where="m") == []
    worker = (ROOT / "docs" / "js" / "worker.mjs").read_text(encoding="utf-8")
    assert [m.group(1) for m in EMBEDDED_PYTHON.finditer(worker)]


def test_every_if_names_both_cases_or_guards() -> None:
    """CLAUDE.md's closed-sets principle for a lone `if` over every project Python source but the hooks."""
    found = [
        line
        for source, where in _python_sources()
        if not where.startswith(".claude")
        for line in _one_sided_violations(source=source, where=where)
    ]
    assert not found, "\n".join(found)


def test_every_guard_is_closed_by_the_unreachable_error() -> None:
    """CLAUDE.md's closed-sets principle for guards over every project Python source but the hooks."""
    found = [
        line
        for source, where in _python_sources()
        if not where.startswith(".claude")
        for line in _guard_violations(source=source, where=where)
    ]
    assert not found, "\n".join(found)


# Each case: the source as its lines, then the lines of the guards the rule flags.
GUARD_CASES = [
    (("def f(a):", "    if a:", "        return 1", "    return 2"), [2]),
    (("def f(a):", "    g()", "    if a:", "        return 1"), [3]),
    (("for x in xs:", "    if x:", "        continue", "    g(x)"), [2]),
    (("while a:", "    g()", "    if a:", "        break"), [3]),
    (("def f(a):", "    if a:", "        raise KeyError(a)", "    if b:", "        return 2", "    return 3"), [2]),
    (("def f(a):", "    if a:", "        return 1", "    g()", "    raise ValueError('unreachable: a')"), [2]),
    (("def f(a):", "    if a:", "        return 1", "    raise ValueError('a is false')"), [2]),
    (
        (
            "def f(a):",
            "    if a:",
            "        if b:",
            "            return 1",
            "        g()",
            "    elif not a:",
            "        return 2",
            "    else:",
            "        assert_never(a)",
        ),
        [3],
    ),
    (
        (
            "def f(a):",
            "    x = g()",
            "    if a:",
            "        return x",
            "    if not a:",
            "        return 2",
            "    msg = 'unreachable: a'",
            "    raise ValueError(msg)",
        ),
        [],
    ),
    (
        (
            "def f(a):",
            "    if a:",
            "        return 1",
            "    elif not a:",
            "        return 2",
            "    else:",
            "        assert_never(a)",
        ),
        [],
    ),
    (("def f(a):", "    if a:", "        return 1", "    assert_never(a)"), []),
    (("def f(a):", "    if a:", "        x = 1", "    return x"), []),
    (
        (
            "for x in xs:",
            "    if x:",
            "        continue",
            "    elif not x:",
            "        g(x)",
            "    else:",
            "        assert_never(x)",
        ),
        [],
    ),
]


@pytest.mark.parametrize(("lines", "flagged"), GUARD_CASES)
def test_a_guard_followed_by_work_is_judged(lines: tuple[str, ...], flagged: list[int]) -> None:
    """The guard rule flags a guard followed by work, by a raise other than the unreachable error, or by nothing."""
    found = _guard_violations(source="\n".join(lines) + "\n", where="m")
    assert [int(line.split(":")[1]) for line in found] == flagged


_PROJECT_DIRS = (SRC, ROOT / "scripts", ROOT / "tests")


def _module_name(*, path: Path) -> str:
    if path.parent == SRC:
        return f"skicore.{path.stem}"
    elif path.parent != SRC:
        return path.stem
    else:
        msg = f"unreachable: {path} is in the package or not"
        raise ValueError(msg)


def _project_trees() -> dict[str, tuple[Path, ast.Module]]:
    files = [p for d in _PROJECT_DIRS for p in sorted(d.glob("*.py"))]
    return {_module_name(path=p): (p, ast.parse(p.read_text(encoding="utf-8"))) for p in files}


def _defs(*, tree: ast.AST) -> list[ast.FunctionDef | ast.AsyncFunctionDef]:
    return [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef)]


def _callee(*, func: ast.expr, own: set[str], modules: dict[str, str], top: dict[str, set[str]]) -> str | None:
    """The project function a call names: a def or project import of the module, or a project module's function."""
    if isinstance(func, ast.Name) and func.id in own:
        return func.id
    if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) and func.value.id in modules:
        return _module_callee(name=func.value.id, attr=func.attr, modules=modules, top=top)
    if not isinstance(func, ast.Attribute) or not isinstance(func.value, ast.Name) or func.value.id not in modules:
        return None
    msg = "unreachable: a call names an own function, a project module attribute or neither"
    raise ValueError(msg)


def _module_callee(*, name: str, attr: str, modules: dict[str, str], top: dict[str, set[str]]) -> str | None:
    """`name.attr` when the project module bound to `name` defines the function `attr` at its top level."""
    if attr in top[modules[name]]:
        return f"{name}.{attr}"
    elif attr not in top[modules[name]]:
        return None
    else:
        msg = "unreachable: the module defines the function or not"
        raise ValueError(msg)


def _bindings(
    *, tree: ast.Module, trees: dict[str, tuple[Path, ast.Module]], top: dict[str, set[str]]
) -> tuple[set[str], dict[str, str]]:
    """The names a module binds to project functions, and the names it binds to project modules."""
    froms = [n for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.level == 0]
    own = {d.name for d in _defs(tree=tree)}
    own |= {a.asname or a.name for n in froms if n.module in trees for a in n.names if a.name in top[n.module]}
    modules = {
        a.asname or a.name: f"skicore.{a.name}"
        for n in froms
        if n.module == "skicore"
        for a in n.names
        if f"skicore.{a.name}" in trees
    }
    plain = [n for n in ast.walk(tree) if isinstance(n, ast.Import)]
    modules |= {a.asname or a.name: a.name for n in plain for a in n.names if a.name in trees}
    return own - set(dir(builtins)), modules


def _call_violations() -> list[str]:
    """Every positional call of a project function, and every default of a project function project code calls.

    A function whose defaults an external protocol prescribes is handed to that library and never called here.
    """
    trees = _project_trees()
    top = {
        m: {n.name for n in t.body if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef)}
        for m, (_, t) in trees.items()
    }
    out: list[str] = []
    for path, tree in trees.values():
        own, modules = _bindings(tree=tree, trees=trees, top=top)
        where = path.relative_to(ROOT)
        calls = [
            (n, _callee(func=n.func, own=own, modules=modules, top=top))
            for n in ast.walk(tree)
            if isinstance(n, ast.Call)
        ]
        # A name handed to a call of no project function is a callback of that library, whose defaults it sets.
        handed = {
            v.id
            for n, callee in calls
            if callee is None
            for v in [*n.args, *(k.value for k in n.keywords)]
            if isinstance(v, ast.Name)
        }
        out += [
            f"{where}:{n.lineno}: positional call of {callee}" for n, callee in calls if callee is not None and n.args
        ]
        defaulted = [d for d in _defs(tree=tree) if d.args.defaults or any(x is not None for x in d.args.kw_defaults)]
        out.extend(f"{where}:{d.lineno}: default parameter of {d.name}" for d in defaulted if d.name not in handed)
    return sorted(out)


def test_every_project_function_is_called_with_keywords_and_has_no_hidden_default() -> None:
    """CLAUDE.md style: every project-owned function is called with complete, explicit keyword arguments."""
    found = _call_violations()
    assert not found, "\n".join(found)


# The methods of the builtin containers and of numpy arrays: a call of one of them is no call of a project method.
LIBRARY_METHODS = frozenset(
    name for kind in (list, tuple, dict, set, str, bytes, np.ndarray) for name in dir(kind) if not name.startswith("_")
)


def _library_names(*, tree: ast.Module, trees: dict[str, tuple[Path, ast.Module]]) -> set[str]:
    """The names a module binds by importing from outside the project: their attributes are no project methods."""
    plain = {a.asname or a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    froms = [n for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.level == 0 and n.module not in trees]
    outside = {a.asname or a.name for n in froms if n.module != "skicore" for a in n.names}
    return (plain | outside) - set(trees)


def _chain_root(*, node: ast.expr) -> ast.expr:
    """The expression an attribute chain starts from: `np` of `np.minimum.at`, so nested library names stay library."""
    root = node
    while isinstance(root, ast.Attribute):
        root = root.value
    return root


def _method_call_violations() -> list[str]:
    """Every positional call of a project method, on any receiver but a library module or a name of one.

    A method shares its name with a builtin container's or a numpy array's only where the project defines no such
    method under that name for its own objects, so those names are left to the library.
    """
    trees = _project_trees()
    methods = {
        f.name
        for _, tree in trees.values()
        for c in ast.walk(tree)
        if isinstance(c, ast.ClassDef)
        for f in c.body
        if isinstance(f, ast.FunctionDef | ast.AsyncFunctionDef) and not f.name.startswith("__")
    } - LIBRARY_METHODS
    out: list[str] = []
    for path, tree in trees.values():
        library = _library_names(tree=tree, trees=trees)
        calls = [
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.Call)
            and n.args
            and isinstance(n.func, ast.Attribute)
            and n.func.attr in methods
            and not (isinstance(root := _chain_root(node=n.func.value), ast.Name) and root.id in library)
        ]
        out += [f"{path.relative_to(ROOT)}:{n.lineno}: positional call of {ast.unparse(n.func)}" for n in calls]
    return sorted(out)


def test_every_project_method_is_called_with_keywords() -> None:
    """Regression: the keyword rule judged module functions only, so a method took positional arguments unseen.

    The session's protocol table called every session method through `Args.call(s.edit, ...)`, positionally.
    """
    found = _method_call_violations()
    assert not found, "\n".join(found)


# The hand designs of the owner validate Extend in the review only; learning from them would fit the planner to them.
VALIDATION_ONLY = ("demo_maps", "valfimba", "Ischgl_Scuol_ValFimba")


@pytest.mark.parametrize("name", ["learn.py", "calibrate.py", "sets.py"])
def test_no_learning_script_reads_a_hand_design(name: str) -> None:
    text = (ROOT / "scripts" / name).read_text(encoding="utf-8")
    assert not [v for v in VALIDATION_ONLY if v in text]


# CLAUDE.md's provenance principle: every planning value is learned or derived; CHOICE tags architecture and protocol.
HAND_SET = re.compile(r"CHOICE|hand-set|hand-tuned|not fitted", re.IGNORECASE)


@pytest.mark.parametrize("rel", ["rules.json", "docs/rules.json"])
def test_no_planning_value_in_rules_is_hand_set(rel: str) -> None:
    """Every calibration entry of the shipped rules names the statistic, fit or derivation that reproduces it."""
    calibration = json.loads((ROOT / rel).read_text(encoding="utf-8"))["calibration"]
    bad = [k for k, v in calibration.items() if HAND_SET.search(f"{v['objective']} {v['fitted_on']}")]
    assert not bad, f"{rel}: {bad}"


def test_the_fit_starts_from_no_hand_set_planning_value() -> None:
    """The calibration defaults hold only start values of the fit, which the fit replaces."""
    defaults = json.loads((ROOT / "scripts" / "calibration_defaults.json").read_text(encoding="utf-8"))
    assert not [k for k, v in defaults.items() if HAND_SET.search(v["objective"])]


def test_every_choice_constant_is_architecture_or_protocol() -> None:
    """A CHOICE tag in the constants module names an architecture or protocol value, never a planning value."""
    lines = (SRC / "constants.py").read_text(encoding="utf-8").splitlines()
    bad = [x for x in lines if "CHOICE" in x and not re.search(r"CHOICE (architecture|protocol)", x)]
    assert not bad, "\n".join(bad)
