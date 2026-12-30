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

from skicore.constants import (
    DEM_BITS,
    DEM_CELL_ARCSEC,
    DEM_COMPRESSION_LZW,
    DEM_HEIGHT,
    DEM_NODATA,
    DEM_PREDICTOR_NONE,
    DEM_SAMPLE_FORMAT_INT,
    DEM_TIE_X_ARCSEC,
    DEM_TIE_Y_ARCSEC,
    DEM_WIDTH,
    EXTENSION_MARGIN_DEG,
    RETRIES,
    RETRY_BACKOFF_S,
    THREE_S_SCALE,
    WINDOW_MARGIN_DEG,
)
from skicore.jsonvalue import load_json
from skicore.kinds import LiftType, RunClass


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
    elif versions.exists():
        pass  # the other case leaves everything as it is
    else:
        msg = "unreachable: the condition holds or not"
        raise ValueError(msg)
    vendored = load_json(text=versions.read_text(encoding="utf-8"))
    text = json.dumps(vendored)
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    for pkg in ("numpy", "scipy"):
        pin = re.search(rf'"{pkg}==([\d.]+)"', pyproject)
        assert pin is not None, pkg
        assert re.search(rf"{pkg}[^0-9]{{1,40}}{re.escape(pin.group(1))}", text), (pkg, pin.group(1))


def test_every_python_tool_version_is_pinned() -> None:
    """Regression: the dev, data and build requirements took open ranges, so a learning run was not reproducible."""
    doc = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    extras = doc["project"]["optional-dependencies"]
    requirements = [*doc["build-system"]["requires"], *doc["project"]["dependencies"], *extras["dev"], *extras["data"]]
    assert [r for r in requirements if not re.fullmatch(r"[A-Za-z0-9_.-]+==[\d.]+", r)] == []


def test_the_app_window_margins_equal_the_constants_module() -> None:
    """The browser pads the terrain rectangles itself; its margins must stay the documented ones."""
    reader = (ROOT / "docs" / "js" / "eurodem.mjs").read_text(encoding="utf-8")
    for name, value in (("RESORT_MARGIN_DEG", WINDOW_MARGIN_DEG), ("GROWTH_MARGIN_DEG", EXTENSION_MARGIN_DEG)):
        found = re.search(rf"export const {name} = ([\d.]+);", reader)
        assert found is not None, name
        assert float(found.group(1)) == pytest.approx(value, rel=0.0, abs=0.0), name  # exactly the documented value


@pytest.mark.parametrize(
    ("module", "name", "value"),
    [
        ("hf.mjs", "RETRIES", RETRIES),
        ("meshes.mjs", "THREE_S_SCALE", THREE_S_SCALE),
        ("hf.mjs", "BACKOFF_S", RETRY_BACKOFF_S),
        ("eurodem.mjs", "width", DEM_WIDTH),
        ("eurodem.mjs", "height", DEM_HEIGHT),
        ("eurodem.mjs", "cellArcsec", DEM_CELL_ARCSEC),
        ("eurodem.mjs", "tieX", DEM_TIE_X_ARCSEC),
        ("eurodem.mjs", "tieY", DEM_TIE_Y_ARCSEC),
        ("eurodem.mjs", "nodata", DEM_NODATA),
        ("eurodem.mjs", "compression", DEM_COMPRESSION_LZW),
        ("eurodem.mjs", "bits", DEM_BITS),
        ("eurodem.mjs", "sampleFormat", DEM_SAMPLE_FORMAT_INT),
        ("eurodem.mjs", "predictor", DEM_PREDICTOR_NONE),
    ],
)
def test_the_browser_constants_equal_the_constants_module(module: str, name: str, value: float) -> None:
    """The browser reads the DEM and retries downloads itself; each value it writes again is the planner's exactly."""
    text = (ROOT / "docs" / "js" / module).read_text(encoding="utf-8")
    found = re.findall(rf"(?:export const {name} =|^  {name}:) ([\d_.]+)[;,]$", text, flags=re.MULTILINE)
    assert len(found) == 1, (module, name, found)
    assert float(found[0].replace("_", "")) == pytest.approx(value, rel=0.0, abs=0.0), (module, name)


@pytest.mark.parametrize(
    ("name", "values"),
    [("COLOURS", tuple(c.value for c in RunClass)), ("LIFT_TYPES", tuple(t.value for t in LiftType))],
)
def test_the_browser_closed_sets_equal_the_planner_enums(name: str, values: tuple[str, ...]) -> None:
    """Regression: the app held its own run-class table, unchecked against the planner's classes it renders.

    The app's run classes are its difficulty colours and its lift types the lift-type table, in the planner's order.
    """
    text = (ROOT / "docs" / "js" / "planner.mjs").read_text(encoding="utf-8")
    found = re.findall(
        rf"^export const {name} = Object\.freeze\((?:/\*\* @type \{{const\}} \*/ \()?\[([^\]]*)\]",
        text,
        flags=re.MULTILINE,
    )
    assert len(found) == 1, (name, found)
    assert tuple(re.findall(r'"([a-z_]+)"', found[0])) == values
