# Copyright (c) 2026 Michael Medek
"""The shipped runtime matches the repository.

rules.json is copied byte for byte, the vendored skicore wheel holds the planner sources, and numpy and scipy are
pinned to the vendored Pyodide versions.
"""

import json
import re
import tomllib
import zipfile

import pytest
from conftest import ROOT

from skicore.constants import EXTENSION_MARGIN_DEG, WINDOW_MARGIN_DEG
from skicore.jsonvalue import load_json


def test_docs_rules_json_equals_the_learned_rules() -> None:
    assert (ROOT / "docs" / "rules.json").read_bytes() == (ROOT / "rules.json").read_bytes()


def test_the_vendored_skicore_wheel_holds_exactly_the_planner_sources() -> None:
    """The app runs the wheel, not src/: a planner change that is not re-vendored would ship untested code."""
    version = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    with zipfile.ZipFile(ROOT / "docs" / "vendor" / "skicore" / f"skicore-{version}-py3-none-any.whl") as wheel:
        shipped = {n: wheel.read(n) for n in wheel.namelist() if n.startswith("skicore/")}
    src = ROOT / "src"
    sources = {
        p.relative_to(src).as_posix(): p.read_bytes()
        for p in (src / "skicore").rglob("*")
        if p.is_file() and not any(n == "__pycache__" or n.startswith(".") for n in p.relative_to(src).parts)
    }
    assert sorted(shipped) == sorted(sources)
    assert [n for n in sources if shipped[n] != sources[n]] == []


def test_numpy_and_scipy_pins_equal_the_vendored_runtime() -> None:
    versions = ROOT / "docs" / "vendor" / "VERSIONS.json"
    if not versions.exists():
        pytest.fail("docs/vendor/VERSIONS.json is missing: run scripts/vendor_runtime.py")
    vendored = load_json(text=versions.read_text(encoding="utf-8"))
    text = json.dumps(vendored)
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    for pkg in ("numpy", "scipy"):
        pin = re.search(rf'"{pkg}==([\d.]+)"', pyproject)
        assert pin is not None, pkg
        assert re.search(rf"{pkg}[^0-9]{{1,40}}{re.escape(pin.group(1))}", text), (pkg, pin.group(1))


def test_the_app_window_margins_equal_the_constants_module() -> None:
    """The main thread pads terrain windows itself; its margins must stay the documented ones."""
    main = (ROOT / "docs" / "js" / "main.mjs").read_text(encoding="utf-8")
    for name, value in (("WINDOW_MARGIN_DEG", WINDOW_MARGIN_DEG), ("GROWTH_MARGIN_DEG", EXTENSION_MARGIN_DEG)):
        found = re.search(rf"const {name} = ([\d.]+);", main)
        assert found is not None, name
        assert float(found.group(1)) == pytest.approx(value, rel=0.0, abs=0.0), name  # exactly the documented value
