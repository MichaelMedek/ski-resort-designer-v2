# Copyright (c) 2026 Michael Medek
"""Architecture: skicore runs unchanged in Pyodide, so it imports only the standard library, numpy and scipy."""

import ast
import importlib
import inspect
import sys
from pathlib import Path

import pytest
from check_branches import violations

import skicore

SRC = Path(skicore.__file__).parent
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


@pytest.mark.parametrize(
    ("source", "found"),
    [
        ("x = 1 if c else 2\n", 1),
        ("for i in r:\n    pass\nelse:\n    pass\n", 1),
        ("while c:\n    pass\nelse:\n    pass\n", 1),
        ("try:\n    pass\nexcept E:\n    pass\nelse:\n    pass\n", 1),
        ("if c:\n    x = 1\nelse:\n    x = 2\n", 1),
        ("if c:\n    x = 1\nelif d:\n    x = 2\nelse:\n    raise ContractError(m)\n", 1),
        ("if c:\n    x = 1\nelse:\n    raise ValueError('bad input')\n", 1),
        ("if c:\n    x = 1\nelif not c:\n    x = 2\nelse:\n    raise ValueError('unreachable: c')\n", 0),
        ("if c:\n    x = 1\nelse:\n    msg = f'unreachable: {c}'\n    raise ValueError(msg)\n", 0),
        ("if c:\n    x = 1\nelif not c:\n    x = 2\nelse:\n    assert_never(c)\n", 0),
        ("if c:\n    x = 1\nelse:\n    assert_never(c)\n    x = 2\n", 1),
        ("if c:\n    x = 1\nelse:\n    print(c)\n", 1),
        ("if c:\n    x = 1\n", 0),
    ],
)
def test_the_branch_gate_rejects_every_else_but_the_unreachable_error(tmp_path: Path, source: str, found: int) -> None:
    path = tmp_path / "case.py"
    path.write_text(source, encoding="utf-8")
    assert len(violations(path=path)) == found
