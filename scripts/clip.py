# Copyright (c) 2026 Michael Medek
"""Clipping a polyline to a square box (Liang-Barsky), as the tile reading clips every feature to its tile."""

from itertools import pairwise
from typing import Final, assert_never

LINE_MIN_POINTS: Final = 2  # a line needs two distinct positions
Point = tuple[float, float]


def _segment(*, x0: float, y0: float, x1: float, y1: float, ext: float) -> tuple[float, float] | None:
    """The parameter interval of a segment inside the box [0, ext]^2 (Liang-Barsky).

    Returns:
        The interval (t0, t1), or None when the segment misses the box.
    """
    dx, dy = x1 - x0, y1 - y0
    span: tuple[float, float] | None = (0.0, 1.0)
    for p, q in ((-dx, x0), (dx, ext - x0), (-dy, y0), (dy, ext - y0)):
        span = _narrowed(span=span, p=p, q=q)
    return span


def _narrowed(*, span: tuple[float, float] | None, p: float, q: float) -> tuple[float, float] | None:
    """One Liang-Barsky boundary applied to the interval; None once the segment misses the box, and from then on."""
    if span is None or (p == 0 and q < 0):
        return None
    elif p == 0:
        return span
    elif p < 0:
        return _nonempty(t0=max(span[0], q / p), t1=span[1])
    elif p > 0:
        return _nonempty(t0=span[0], t1=min(span[1], q / p))
    else:
        msg = f"unreachable: a direction {p} is zero, negative or positive"
        raise ValueError(msg)


def _nonempty(*, t0: float, t1: float) -> tuple[float, float] | None:
    """The interval, None when it is empty."""
    if t0 > t1:
        return None
    elif not t0 > t1:
        return t0, t1
    else:
        msg = "unreachable: an interval is empty or not"
        raise ValueError(msg)


def clip(*, pts: list[Point], ext: float) -> list[list[Point]]:
    """Clip a polyline to the exact box [0, ext]^2.

    Every piece is closed where the line leaves the box; the pieces too short to be a line are dropped at the end.
    """
    out: list[list[Point]] = []
    cur: list[Point] = []
    for (x0, y0), (x1, y1) in pairwise(pts):
        span = _segment(x0=x0, y0=y0, x1=x1, y1=y1, ext=ext)
        if span is None:
            out.append(cur)
            cur = []
        elif isinstance(span, tuple):
            t0, t1 = span
            a = (x0 + t0 * (x1 - x0), y0 + t0 * (y1 - y0))
            b = (x0 + t1 * (x1 - x0), y0 + t1 * (y1 - y0))
            starts = not cur or cur[-1] != a
            if starts:
                out.append(cur)
                cur = [a]
            elif not starts:
                pass  # the segment continues the piece where the last one ended
            else:
                assert_never(starts)
            cur.append(b)
            leaves = t1 < 1.0
            if leaves:
                out.append(cur)
                cur = []
            elif not leaves:
                pass  # the line goes on inside the box
            else:
                assert_never(leaves)
        else:
            assert_never(span)
    out.append(cur)
    return [c for c in out if len(set(c)) >= LINE_MIN_POINTS]
