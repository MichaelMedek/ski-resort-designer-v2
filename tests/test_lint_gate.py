# Copyright (c) 2026 Michael Medek
"""The lint gate holds both languages to one bar: the JavaScript size limits are the Python ones."""

import re
import tomllib

from conftest import ROOT


def test_the_javascript_size_limits_equal_the_python_ones() -> None:
    ruff = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["ruff"]["lint"]
    python = {
        "MAX_COMPLEXITY": ruff["mccabe"]["max-complexity"],
        "MAX_STATEMENTS": ruff["pylint"]["max-statements"],
        "MAX_PARAMS": ruff["pylint"]["max-args"],
        "MAX_DEPTH": ruff["pylint"]["max-nested-blocks"],
    }
    config = (ROOT / "tests" / "web" / "lint.config.mjs").read_text()
    javascript = {}
    for name in python:
        found = re.search(rf"^const {name} = (\d+);$", config, re.MULTILINE)
        assert found is not None, name
        javascript[name] = int(found[1])
    assert javascript == python
