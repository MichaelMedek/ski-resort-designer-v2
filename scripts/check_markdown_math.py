# Copyright (c) 2026 Michael Medek
r"""Fails on every math expression in the repository's markdown that GitHub would not render exactly as written.

GitHub runs its markdown pass before MathJax sees the math: plain `$...$` and `$$...$$` lose their backslash escapes
(`\,` arrives as `,`, `\%` as `%`, `\{` as `{`, `\\` as `\`) and `*` turns into emphasis, while `` $`...`$ `` and a
```` ```math ```` fence reach MathJax byte for byte, so inline math is written `` $`...`$ `` and display math fenced.
"""

import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from itertools import accumulate
from pathlib import Path
from typing import assert_never

ROOT = Path(__file__).resolve().parents[1]
# Markdown that is not the repository's own prose: installed packages, the vendored runtime and the agent tooling.
SKIPPED = re.compile(r"(^|/)node_modules/|^docs/vendor/|^\.claude/")

# GitHub's math-renderer refuses a whole expression whose source contains `\` and one of these names anywhere, with
# "The following macros are not allowed: ...", read from its bundle `chunk-lazy-element-math-renderer` on 2026-12-24.
BLOCKED = (
    "DeclareMathOperator",
    "DeclarePairedDelimiters",
    "renewtagform",
    "newtagform",
    "colorbox",
    "fcolorbox",
    "hphantom",
    "vphantom",
    "phantom",
    "operatorname",
    "Newextarrow",
    "definecolor",
    "mathchoice",
    "unicode",
    "mmlToken",
)
# GitHub renders nothing when one expression holds over 1000 `{`-separated parts or a page over 2000 in all.
ELEMENT_BRACE_BUDGET = 1000
PAGE_BRACE_BUDGET = 2000

# Every macro allowed in math, each with the sample that GitHub's own math-renderer element on a public github.com page
# turned into MathML with no error and no red undefined control sequence on 2026-12-24. GitHub loads the TeX packages
# base, ams, amscd, boldsymbol, braket, bussproofs, cancel, cases, centernot, color, empheq, enclose, extpfeil, gensymb,
# mathtools, native-mhchem, noundefined, upgreek, unicode, verb, configmacros, tagformat, textcomp and textmacros only,
# so `\newcommand`, `\def`, `\let`, `\require`, `\href`, `\url`, `\class`, `\style`, `\cssId`, `\html` and `\bm` show as
# red undefined text, and BLOCKED refuses `\operatorname`, `\DeclareMathOperator`, `\unicode` and `\mathchoice`.
# Left out although they render: `\label`, `\ref`, `\eqref` and `\tag`, since a numbered equation is a volatile
# reference, and `\hspace`, `\mspace` and `\kern`, whose lengths GitHub silently caps.
MACROS: dict[str, str] = {
    "alpha": r"\alpha",
    "beta": r"\beta",
    "gamma": r"\gamma",
    "delta": r"\delta",
    "epsilon": r"\epsilon",
    "varepsilon": r"\varepsilon",
    "zeta": r"\zeta",
    "eta": r"\eta",
    "theta": r"\theta",
    "vartheta": r"\vartheta",
    "iota": r"\iota",
    "kappa": r"\kappa",
    "lambda": r"\lambda",
    "mu": r"\mu",
    "nu": r"\nu",
    "xi": r"\xi",
    "pi": r"\pi",
    "rho": r"\rho",
    "sigma": r"\sigma",
    "tau": r"\tau",
    "upsilon": r"\upsilon",
    "phi": r"\phi",
    "varphi": r"\varphi",
    "chi": r"\chi",
    "psi": r"\psi",
    "omega": r"\omega",
    "Gamma": r"\Gamma",
    "Delta": r"\Delta",
    "Theta": r"\Theta",
    "Lambda": r"\Lambda",
    "Xi": r"\Xi",
    "Pi": r"\Pi",
    "Sigma": r"\Sigma",
    "Phi": r"\Phi",
    "Psi": r"\Psi",
    "Omega": r"\Omega",
    "sin": r"\sin x",
    "cos": r"\cos x",
    "tan": r"\tan x",
    "arcsin": r"\arcsin x",
    "arccos": r"\arccos x",
    "arctan": r"\arctan x",
    "sinh": r"\sinh x",
    "cosh": r"\cosh x",
    "tanh": r"\tanh x",
    "exp": r"\exp x",
    "ln": r"\ln x",
    "log": r"\log x",
    "min": r"\min_i x",
    "max": r"\max_i x",
    "sup": r"\sup_i x",
    "inf": r"\inf_i x",
    "arg": r"\arg\max_x f",
    "lim": r"\lim_{x \to 0} x",
    "le": r"a \le b",
    "leq": r"a \leq b",
    "ge": r"a \ge b",
    "geq": r"a \geq b",
    "ne": r"a \ne b",
    "neq": r"a \neq b",
    "ll": r"a \ll b",
    "gg": r"a \gg b",
    "approx": r"a \approx b",
    "sim": r"a \sim b",
    "propto": r"a \propto b",
    "equiv": r"a \equiv b",
    "in": r"a \in B",
    "notin": r"a \notin B",
    "subset": r"A \subset B",
    "subseteq": r"A \subseteq B",
    "cup": r"A \cup B",
    "cap": r"A \cap B",
    "mid": r"\{a \mid b\}",
    "to": r"a \to b",
    "mapsto": r"a \mapsto b",
    "leftarrow": r"a \leftarrow b",
    "rightarrow": r"a \rightarrow b",
    "Leftarrow": r"a \Leftarrow b",
    "Rightarrow": r"a \Rightarrow b",
    "iff": r"a \iff b",
    "implies": r"a \implies b",
    "uparrow": r"\uparrow",
    "downarrow": r"\downarrow",
    "forall": r"\forall x",
    "exists": r"\exists x",
    "neg": r"\neg a",
    "cdot": r"a \cdot b",
    "times": r"a \times b",
    "div": r"a \div b",
    "pm": r"a \pm b",
    "mp": r"a \mp b",
    "ast": r"a^\ast",
    "star": r"a^\star",
    "circ": r"f \circ g",
    "dagger": r"a^\dagger",
    "sum": r"\sum_{i=1}^{n} x_i",
    "prod": r"\prod_i x_i",
    "int": r"\int_a^b f\,dx",
    "left": r"\left( x \right)",
    "right": r"\left[ x \right]",
    "big": r"\big( x \big)",
    "Big": r"\Big( x \Big)",
    "bigl": r"\bigl( x \bigr)",
    "bigr": r"\bigl[ x \bigr]",
    "Bigl": r"\Bigl( x \Bigr)",
    "Bigr": r"\Bigl[ x \Bigr]",
    "lvert": r"\lvert x \rvert",
    "rvert": r"\lvert x \rvert",
    "lVert": r"\lVert x \rVert",
    "rVert": r"\lVert x \rVert",
    "vert": r"\vert x \vert",
    "Vert": r"\Vert x \Vert",
    "lfloor": r"\lfloor x \rfloor",
    "rfloor": r"\lfloor x \rfloor",
    "lceil": r"\lceil x \rceil",
    "rceil": r"\lceil x \rceil",
    "langle": r"\langle x \rangle",
    "rangle": r"\langle x \rangle",
    "partial": r"\partial_x z",
    "nabla": r"\nabla z",
    "infty": r"\infty",
    "ell": r"\ell",
    "varnothing": r"\varnothing",
    "emptyset": r"\emptyset",
    "dots": r"a, \dots, b",
    "ldots": r"a, \ldots, b",
    "cdots": r"a + \cdots + b",
    "prime": r"f^\prime",
    "quad": r"a \quad b",
    "qquad": r"a \qquad b",
    "text": r"\text{a\_b (c)}",
    "textrm": r"\textrm{a}",
    "textbf": r"\textbf{a}",
    "textit": r"\textit{a}",
    "mbox": r"\mbox{a}",
    "mathrm": r"\mathrm{atan2}(x)",
    "mathbf": r"\mathbf{p}",
    "mathcal": r"\mathcal{L}",
    "mathbb": r"\mathbb{R}",
    "mathit": r"\mathit{x}",
    "mathsf": r"\mathsf{x}",
    "boldsymbol": r"\boldsymbol{x}",
    "mathop": r"\mathop{\mathrm{atan2}}(x)",
    "bar": r"\bar{x}",
    "hat": r"\hat{u}",
    "tilde": r"\tilde{x}",
    "vec": r"\vec{x}",
    "dot": r"\dot{x}",
    "ddot": r"\ddot{x}",
    "widehat": r"\widehat{xy}",
    "overline": r"\overline{x}",
    "underline": r"\underline{x}",
    "frac": r"\frac{a}{b}",
    "tfrac": r"\tfrac{a}{b}",
    "dfrac": r"\dfrac{a}{b}",
    "sqrt": r"\sqrt{x}",
    "binom": r"\binom{n}{k}",
    "displaystyle": r"\displaystyle \sum_i x",
    "textstyle": r"\textstyle \sum_i x",
    "limits": r"\sum\limits_i x",
    "substack": r"\sum_{\substack{i \\ j}} x",
    "begin": r"\begin{cases} a & b \end{cases}",
    "end": r"\begin{cases} a & b \end{cases}",
}
# Every control symbol allowed in math (a backslash and one non-letter), with its sample, proven like MACROS. A
# backslash that ends a fence line is rejected apart: GitHub doubles it, so `\\` at a line end arrives as `\\\`.
SYMBOLS: dict[str, str] = {
    ",": r"a\,b",
    ";": r"a\;b",
    ":": r"a\:b",
    "!": r"a\!b",
    " ": r"a\ b",
    "{": r"\{a\}",
    "}": r"\{a\}",
    "%": r"100\%",
    "#": r"\#a",
    "&": r"a \& b",
    "_": r"\text{a\_b}",
    "$": r"\$a",
    "|": r"\|x\|",
    "\\": r"\begin{aligned} a &= b \\ c &= d \end{aligned}",
}
# Every environment allowed in `\begin{...}`, with its sample, proven like MACROS. The numbered `align` and `gather`
# render as well but are left out with `\tag`.
ENVIRONMENTS: dict[str, str] = {
    "aligned": r"\begin{aligned} a &= b \\ c &= d \end{aligned}",
    "gathered": r"\begin{gathered} a \\ b \end{gathered}",
    "cases": r"\begin{cases} a & b \\ c & d \end{cases}",
    "array": r"\begin{array}{cc} a & b \end{array}",
    "matrix": r"\begin{matrix} a & b \end{matrix}",
    "pmatrix": r"\begin{pmatrix} a & b \end{pmatrix}",
    "bmatrix": r"\begin{bmatrix} a & b \end{bmatrix}",
}
# The text-mode macros, where MathJax refuses `_` and `^` with "'_' allowed only in math mode".
TEXT_MODE = ("text", "textrm", "textbf", "textit", "mbox")

TOKEN = re.compile(r"\\([A-Za-z]+|.)", re.DOTALL)
ENVIRONMENT = re.compile(r"\\(?:begin|end)\{([^}]*)\}")
TEXT_GROUP = re.compile(r"\\(?:" + "|".join(TEXT_MODE) + r")\{")
# A fence on a line of its own or right after a list item's marker, whose text column it then stands at.
FENCE = re.compile(r"^(?P<indent> *)(?P<item>(?:(?:[-*+]|\d+[.)]) +)?)(?P<marker>`{3,}|~{3,})\s*(?P<info>[^\s`]*)")
# In a prose line: inline math, a code span, an escaped dollar, or a bare dollar that starts plain math.
PROSE = re.compile(r"\$`(?P<math>[^`]*)`\$|(?P<ticks>`+).+?(?P=ticks)|\\\$|(?P<dollar>\$\$?)")
# GitHub drops inline math whose closing `$` touches the closer of emphasis or of link text.
CLOSERS = frozenset({"*", "_", "]"})
# A fence indented this far is an indented code block on GitHub, so its math is shown as code.
CODE_INDENT = 4
# How a brace changes the nesting depth.
BRACE_STEP = {"{": 1, "}": -1}

assert all(re.search(rf"\\{re.escape(m)}(?![A-Za-z])", s) for m, s in MACROS.items()), "a sample lacks its macro"
assert all(s.count(f"\\{c}") > 0 for c, s in SYMBOLS.items()), "a sample lacks its control symbol"
assert all(f"\\begin{{{e}}}" in s for e, s in ENVIRONMENTS.items()), "a sample lacks its environment"
assert not [m for m in MACROS if any(m.startswith(b) for b in BLOCKED)], "an allowed macro is blocked on GitHub"
assert all(m in MACROS for m in TEXT_MODE), "a text-mode macro is not allowed"


@dataclass(frozen=True)
class Math:
    """One math expression: its TeX, the line it starts on, and whether it sits in a table row."""

    tex: str
    line: int
    table: bool


@dataclass
class _Fence:
    """An open fenced block: its start, column and marker, whether it holds math, and its math lines so far."""

    line: int
    column: int
    marker: str
    math: bool
    body: list[str] = field(default_factory=list)


def _when(*, holds: bool, finding: str) -> list[str]:
    """The finding when its condition holds, else none."""
    if holds:
        return [finding]
    elif not holds:
        return []
    else:
        assert_never(holds)


def _closes(*, fence: _Fence, line: str) -> bool:
    """Whether a line closes the fence: the fence's character, at least as many times, and nothing else."""
    bare = line.strip()
    return len(bare) >= len(fence.marker) and bare == fence.marker[0] * len(bare)


def _outdented(*, fence: _Fence, line: str, at: str) -> list[str]:
    """A fence line left of its fence's column, where GitHub ends the list item and the fence there.

    Args:
        fence: The open fence.
        line: One of its lines, the closing one included.
        at: The file and line number, for the finding.
    """
    return _when(
        holds=bool(line.strip()) and len(line) - len(line.lstrip(" ")) < fence.column,
        finding=f"{at}: a fence line indented less than its fence ends the list item and the fence there",
    )


def _fenced(*, lines: list[str], where: str) -> tuple[list[Math], list[tuple[int, str]], list[str]]:
    """Splits a file into its math fences, its prose lines outside every fence, and the fence findings.

    Args:
        lines: The file's lines.
        where: The file, for the findings.
    """
    maths: list[Math] = []
    prose: list[tuple[int, str]] = []
    found: list[str] = []
    fence: _Fence | None = None
    for number, line in enumerate(lines, start=1):
        opened = FENCE.match(line)
        if fence is None and opened is None:
            prose.append((number, line))
        elif fence is None and isinstance(opened, re.Match):
            column = len(opened["indent"]) + len(opened["item"])
            fence = _Fence(line=number, column=column, marker=opened["marker"], math=opened["info"] == "math")
            found += _when(
                holds=fence.math and len(opened["indent"]) >= CODE_INDENT,
                finding=f"{where}:{number}: a math fence indented {CODE_INDENT} or more spaces is shown as code",
            )
        elif isinstance(fence, _Fence) and _closes(fence=fence, line=line):
            found += _outdented(fence=fence, line=line, at=f"{where}:{number}")
            maths += [Math(tex="\n".join(fence.body), line=fence.line, table=False) for f in [fence] if f.math]
            fence = None
        elif isinstance(fence, _Fence):
            found += _outdented(fence=fence, line=line, at=f"{where}:{number}")
            fence.body.append(line)
            found += _when(
                holds=fence.math and line.rstrip().endswith("\\"),
                finding=f"{where}:{number}: a math line ends with a backslash, which GitHub doubles",
            )
        else:
            msg = "unreachable: a line is prose, opens, closes or continues a fence"
            raise ValueError(msg)
    found += [f"{where}:{fence.line}: unclosed fence" for fence in [fence] if fence is not None]
    return maths, prose, found


def _inline(*, number: int, line: str, where: str) -> tuple[list[Math], list[str]]:
    """Inline math of one prose line, and the findings of its delimiters.

    Args:
        number: The line's number.
        line: The line.
        where: The file, for the findings.
    """
    table = line.lstrip().startswith("|")
    maths: list[Math] = []
    found: list[str] = []
    for m in PROSE.finditer(line):
        at = f"{where}:{number}:{m.start() + 1}:"
        if m["math"] is not None:
            maths.append(Math(tex=m["math"], line=number, table=table))
            found += _when(
                holds=m.start() > 0 and line[m.start() - 1].isalpha(),
                finding=f"{at} a letter before the opening $ keeps GitHub from rendering it",
            )
            found += _when(
                holds=line[m.end() : m.end() + 1] in CLOSERS,
                finding=f"{at} the closing $ touches an emphasis or link closer, so GitHub does not render it",
            )
            found += _when(
                holds=table and "|" in m["math"],
                finding=f"{at} a | inside math in a table row splits the cell; use \\lvert, \\rvert or \\mid",
            )
        elif m["dollar"] == "$$":
            found.append(f"{at} display math must be a ```math fence; $$ loses backslash escapes to markdown")
        elif m["dollar"] == "$":
            found.append(f"{at} inline math must be $`...`$; plain $ loses backslash escapes and * to markdown")
        elif m["dollar"] is None:
            pass  # a code span or an escaped dollar is no math
        else:
            msg = f"unreachable: a prose token is math, a dollar, code or an escaped dollar: {m[0]!r}"
            raise ValueError(msg)
    return maths, found


def _group(*, tex: str, start: int) -> str:
    """The content of the brace group whose opening brace ends just before `start`, or the rest when it never closes."""
    braces = [b for b in re.finditer(r"\\.|[{}]", tex[start:], re.DOTALL) if b[0] in BRACE_STEP]
    depths = accumulate((BRACE_STEP[b[0]] for b in braces), initial=1)
    ends = [b.start() for b, d in zip(braces, list(depths)[1:], strict=True) if d == 0]
    return tex[start : start + min([len(tex) - start, *ends])]


def _tex_findings(*, math: Math, where: str) -> list[str]:
    """Every macro, symbol, environment and construct of one expression that GitHub would not render as written.

    Args:
        math: The expression.
        where: The file, for the findings.
    """
    at = f"{where}:{math.line}:"
    tokens = [t[1] for t in TOKEN.finditer(math.tex)]
    found = [f"{at} \\{t} does not render on GitHub" for t in tokens if t.isalpha() and t not in MACROS]
    found += [f"{at} \\{t} does not render on GitHub" for t in tokens if not t.isalpha() and t not in SYMBOLS]
    found += [
        f"{at} environment {e} does not render on GitHub"
        for e in ENVIRONMENT.findall(math.tex)
        if e not in ENVIRONMENTS
    ]
    bare = TOKEN.sub("", math.tex)
    depths = list(accumulate(BRACE_STEP[c] for c in bare if c in BRACE_STEP))
    found += _when(holds=min([0, *depths]) < 0 or sum(depths[-1:]) != 0, finding=f"{at} unbalanced braces")
    found += _when(holds="%" in bare, finding=f"{at} an unescaped % starts a TeX comment; write \\%")
    texts = [TOKEN.sub("", _group(tex=math.tex, start=m.end())) for m in TEXT_GROUP.finditer(math.tex)]
    found += _when(
        holds=any("_" in t or "^" in t for t in texts),
        finding=f"{at} _ or ^ in text mode does not render on GitHub; write \\_",
    )
    found += _when(
        holds=math.tex.count("{") + 1 > ELEMENT_BRACE_BUDGET,
        finding=f"{at} over {ELEMENT_BRACE_BUDGET} brace parts, GitHub renders nothing",
    )
    return found


def check(*, text: str, where: str) -> list[str]:
    """Every finding of one markdown file; none means GitHub renders all its math exactly as written.

    Args:
        text: The file's content.
        where: The file, for the findings.
    """
    maths, prose, found = _fenced(lines=text.split("\n"), where=where)
    for number, line in prose:
        inline, findings = _inline(number=number, line=line, where=where)
        maths += inline
        found += findings
    for math in maths:
        found += _tex_findings(math=math, where=where)
    braces = sum(m.tex.count("{") + 1 for m in maths)
    found += _when(
        holds=braces > PAGE_BRACE_BUDGET,
        finding=f"{where}: {braces} brace parts over the page budget of {PAGE_BRACE_BUDGET}, GitHub renders nothing",
    )
    return found


def _tracked() -> list[str]:
    """Every markdown file git tracks, relative to the repository root.

    Raises:
        ValueError: git is missing.
    """
    git = shutil.which("git")
    if git is None:
        msg = "git is needed to list the tracked markdown files"
        raise ValueError(msg)
    elif isinstance(git, str):
        out = subprocess.run([git, "ls-files", "*.md"], capture_output=True, text=True, check=True, cwd=ROOT).stdout
        return out.splitlines()
    else:
        assert_never(git)


def main() -> None:
    """Check the markdown files named on the command line, or every tracked one; exit 1 on any finding."""
    named = sys.argv[1:]
    if len(named) > 0:
        paths = [Path(p).resolve().relative_to(ROOT).as_posix() for p in named]
    elif len(named) == 0:
        paths = _tracked()
    else:
        msg = "unreachable: files are named or not"
        raise ValueError(msg)
    found = [f for p in paths if not SKIPPED.search(p) for f in check(text=(ROOT / p).read_text("utf-8"), where=p)]
    sys.stdout.write("".join(f"{f}\n" for f in found))
    if len(found) > 0:
        raise SystemExit(1)
    elif len(found) == 0:
        pass  # every file renders as written
    else:
        msg = "unreachable: findings exist or not"
        raise ValueError(msg)


if __name__ == "__main__":
    main()
elif __name__ != "__main__":
    pass  # the other case leaves everything as it is
else:
    msg = "unreachable: the condition holds or not"
    raise ValueError(msg)
