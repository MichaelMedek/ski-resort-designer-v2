# Copyright (c) 2026 Michael Medek
"""The markdown math gate: every expression in the repository's markdown renders on GitHub exactly as written."""

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _checker() -> ModuleType:
    """The standalone script, loaded from its file: it is a laptop tool, not a package module."""
    spec = importlib.util.spec_from_file_location("check_markdown_math", ROOT / "scripts" / "check_markdown_math.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CHECKER = _checker()
FENCE = "```"


def test_the_fixed_algorithm_theory_renders_on_github() -> None:
    text = (ROOT / "documentation" / "ALGORITHM.md").read_text(encoding="utf-8")
    assert CHECKER.check(text=text, where="ALGORITHM.md") == []


def test_operatorname_is_rejected_inline_and_in_a_fence() -> None:
    """Regression: GitHub showed "The following macros are not allowed: operatorname" in place of the fall line."""
    inline = r"The fall line $`\theta = \operatorname{atan2}(-\partial_x z, -\partial_y z)`$ points down."
    fenced = f"{FENCE}math\n\\theta = \\operatorname{{atan2}}(x, y)\n{FENCE}\n"
    for text in (inline, fenced):
        assert CHECKER.check(text=text, where="m") == ["m:1: \\operatorname does not render on GitHub"]


def test_every_allowed_sample_passes_the_gate() -> None:
    samples = [*CHECKER.MACROS.values(), *CHECKER.SYMBOLS.values(), *CHECKER.ENVIRONMENTS.values()]
    text = "".join(f"{FENCE}math\n{s}\n{FENCE}\n\n" for s in samples)
    assert CHECKER.check(text=text, where="m") == []


@pytest.mark.parametrize(
    ("text", "finding"),
    [
        pytest.param("a $x_1 * y_2$ b", "inline math must be $`...`$", id="plain inline math, * read as emphasis"),
        pytest.param(r"a $100\,\%$ b", "inline math must be $`...`$", id="plain inline math loses its escapes"),
        pytest.param("a $ x$ b", "inline math must be $`...`$", id="plain inline math opened by $ and a space"),
        pytest.param("costs 5$x$ b", "inline math must be $`...`$", id="plain inline math touching a digit"),
        pytest.param("a\n\n$$\nx\n$$\n", "display math must be a ```math fence", id="a $$ block on its own lines"),
        pytest.param("text $$x$$ text", "display math must be a ```math fence", id="a $$ block inside a line"),
        pytest.param("a$`x`$ b", "a letter before the opening $", id="a letter before the opening $"),
        pytest.param("*see $`x`$* b", "touches an emphasis or link closer", id="math closing an emphasis"),
        pytest.param(
            "[see $`x`$](https://example.com)", "touches an emphasis or link closer", id="math closing a link"
        ),
        pytest.param("| a |\n|---|\n| $`\\|x\\|`$ |", "splits the cell", id="| inside math in a table"),
        pytest.param(f"{FENCE}math\na \\\\\nb\n{FENCE}", "ends with a backslash", id="\\\\ line break at a line end"),
        pytest.param(f"t\n\n    {FENCE}math\n    x\n    {FENCE}", "is shown as code", id="a fence indented as code"),
        pytest.param(f"{FENCE}math\nx", "unclosed fence", id="an unclosed fence"),
        pytest.param(
            f"- a\n- {FENCE}math\nx\n{FENCE}\n- b", "ends the list item", id="a list item's fence with unindented lines"
        ),
        pytest.param("a $`100%`$ b", "starts a TeX comment", id="an unescaped percent sign"),
        pytest.param(r"a $`v_{\text{aerial_tram}}`$ b", "in text mode", id="an underscore in text mode"),
        pytest.param(r"a $`\newcommand{a}{b}`$ b", "\\newcommand does not render", id="a macro outside the list"),
        pytest.param(r"a $`\href{https://a.b}{x}`$ b", "\\href does not render", id="a link macro"),
        pytest.param(r"a $`\unicode{x41}`$ b", "\\unicode does not render", id="a blocked macro"),
        pytest.param(r"a $`x \tag{1}`$ b", "\\tag does not render", id="a numbered equation"),
        pytest.param(
            f"{FENCE}math\n\\begin{{align}} a &= b \\end{{align}}\n{FENCE}", "environment align", id="a numbered align"
        ),
        pytest.param("a $`\\frac{a}{b`$ b", "unbalanced braces", id="unbalanced braces"),
        pytest.param("a $`{x}`$ b\n" * 1001, "over the page budget", id="a page over GitHub's brace budget"),
    ],
)
def test_every_markdown_pitfall_is_rejected(text: str, finding: str) -> None:
    found = CHECKER.check(text=text, where="m")
    assert found
    assert all(finding in f for f in found), found
