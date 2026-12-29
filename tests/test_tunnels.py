# Copyright (c) 2026 Michael Medek
"""Ski tunnels: found from the mapped line and the terrain alone, skied on their floor, never on a surface run."""

import itertools
import json
from typing import assert_never

import numpy as np
import pytest
from backtest import session_for
from conftest import call
from numpy.typing import NDArray
from sets import ROOT, area, area_json, area_window, index, learning_set, validation_set

from skicore.api import Session
from skicore.areas import RealRun
from skicore.geo import F64, LocalFrame, frame_for
from skicore.grading import graded_triangles
from skicore.kinds import RunClass
from skicore.loading import mapped_uphill
from skicore.rules import Rules
from skicore.ski import ski_signs
from skicore.state import slope_json
from skicore.terrain import DemWindow, elevation
from skicore.tunnels import find_tunnels

SOELDEN = "Sölden"
# The tunnels of the learning, validation and connect sets, by resort and run name: Sölden's between the Rettenbach and
# Tiefenbach glaciers, Silvretta Montafon's, La Plagne's and Alpe d'Huez's under the Pic Blanc.
SET_TUNNELS = frozenset(
    {
        (SOELDEN, "Skitunnel"),
        ("Silvretta Montafon", "Skitunnel"),
        ("La Plagne", "Le Tunnel"),
        ("Alpe d'Huez Grand Domaine", "Tunnel"),
    }
)


def _set_resorts() -> list[tuple[str, str]]:
    """The id and name of every resort of the learning, validation and connect sets, once each."""
    cases = json.loads((ROOT / "scripts" / "connect_cases.json").read_text(encoding="utf-8"))["cases"]
    connect = {str(end[0]) for case in cases for end in case["ends"]}
    rows = {r.id: r.name for r in (*learning_set(), *validation_set())}
    rows |= {r.id: r.name for r in index() if r.name in connect}
    return sorted(rows.items())


def _resort_id(*, name: str) -> str:
    """The search index id of the resort of a name with the most piste."""
    return max((r for r in index() if r.name == name), key=lambda r: r.km).id


@pytest.mark.slow
@pytest.mark.timeout(3600)
def test_set_tunnels_are_found_and_no_surface_run_is_taken_for_one(rules: Rules) -> None:
    """The rule rather misses a tunnel than takes a surface run for one: of every set run, the four tunnels only."""
    found: set[tuple[str, str]] = set()
    for area_id, name in _set_resorts():
        a = area(area_id=area_id)
        win = area_window(boxes=(a.bbox,))
        found |= {
            (name, str(run.name))
            for run in a.runs
            if find_tunnels(
                lonlat=_skiing_line(run=run, win=win, rules=rules),
                window=win,
                eps=rules.hubs.level_eps_m,
                step=rules.calibration.learn_resample_m,
            )
        }
    assert found == SET_TUNNELS


def _skiing_line(*, run: RealRun, win: DemWindow, rules: Rules) -> F64:
    """A mapped run's line in its skiing direction, by the orientation rule import uses."""
    ends = run.lonlat[[0, -1]]
    uphill = mapped_uphill(z_ends=elevation(window=win, lon=ends[:, 0], lat=ends[:, 1]), eps=rules.hubs.level_eps_m)
    if uphill:
        return run.lonlat[::-1]
    elif not uphill:
        return run.lonlat
    else:
        assert_never(uphill)


def _soelden(*, rules_text: str) -> Session:
    a = area(area_id=_resort_id(name=SOELDEN))
    return session_for(rules_text=rules_text, areas=[area_json(area_id=a.id)], win=area_window(boxes=(a.bbox,)))


@pytest.mark.slow
@pytest.mark.timeout(1800)
def test_soelden_ski_tunnel_is_a_blue_run_through_the_rock(rules_text: str) -> None:
    """Regression: run 38's tunnel followed the ridge over it, so its joined slope came out black and unusable.

    On its floor between the portals the joined slope keeps its published blue, states its tunnel and its length, and
    in the ski view takes no earthwork or piste markers inside the rock and shows both portals.
    """
    s = _soelden(rules_text=rules_text)
    a = area(area_id=_resort_id(name=SOELDEN))
    tunnel_ids = {r.source_id for r in a.runs if r.name == "Skitunnel"}
    d = s.der()
    (sid,) = [k for k, x in s.model.slopes.items() if {src.id for src in x.sources} & tunnel_ids]
    info = d.slopes[sid]
    assert info.run_class == RunClass.BLUE
    assert info.earthwork is None
    (tunnel,) = info.tunnels
    stats = slope_json(sid=sid, model=s.model, d=d)["stats"]
    assert isinstance(stats, dict)
    assert stats["tunnel"] == round(tunnel.length)
    assert abs(tunnel.length - 192) < 10  # alpinfans maps the tunnel 192 m long
    signs = ski_signs(model=s.model, derived=d, land=(s.win(), []), rules=s.rules, progress=s.progress)
    tunnels = signs["tunnels"]
    assert isinstance(tunnels, list)
    assert [t["slope"] for t in tunnels] == [sid]


# The rows carry heights to a centimetre and positions to about a centimetre; a point of a tunnel's line lies beyond
# its portals farther than this from both, m.
HEIGHT_TOL_M = 0.011
PLAN_TOL_M = 0.05
BEYOND_M = 1.0
# The tunnel's line is sampled this often per segment for the earthwork over it.
LINE_SAMPLES = 400


def _apart(*, a: F64, b: F64) -> F64:
    """The horizontal distance from every point of a to every point of b, (len(a), len(b)) m."""
    d = a[:, None, :2] - b[None, :, :2]
    return np.asarray(np.hypot(d[..., 0], d[..., 1]))


def _middles(*, rows: F64, at: tuple[int, ...]) -> F64:
    """The middle of a piece's belt at the given rows, between its two edges, lon, lat, z."""
    return np.asarray((rows[list(at), 1] + rows[list(at), 2]) / 2)


def _covered(*, rows: list[F64], points: F64, frame: LocalFrame) -> NDArray[np.bool_]:
    """Per point in the frame, whether a triangle of the rows covers it in plan; one of no area covers nothing."""
    tris = graded_triangles(rows=rows).reshape(-1, 3, 3)
    xy = frame.xy_of(lonlat=tris[:, :, :2].reshape(-1, 2)).reshape(-1, 3, 2)
    a, b, c = xy[:, 0], xy[:, 1], xy[:, 2]
    area2 = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    keep = np.abs(area2) > 0.0
    a, b, c, area2 = a[keep], b[keep], c[keep], area2[keep]
    p = points[:, None, :]
    wb = ((p[..., 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (p[..., 1] - a[:, 1]) * (c[:, 0] - a[:, 0])) / area2
    wc = ((b[:, 0] - a[:, 0]) * (p[..., 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (p[..., 0] - a[:, 0])) / area2
    return np.asarray(((wb >= 0) & (wc >= 0) & (wb + wc <= 1)).any(axis=1))


def _beyond_portals(*, line: F64, portals: F64) -> F64:
    """The points of a tunnel's line, in a frame, farther than the tolerance from both its portals on the run."""
    share = np.linspace(0.0, 1.0, LINE_SAMPLES)[:, None]
    points = np.concatenate([a + share * (b - a) for a, b in itertools.pairwise(line)])
    return np.asarray(points[_apart(a=points, b=portals).min(axis=1) > BEYOND_M])


def _assert_run_reaches_its_platforms(*, belts: list[F64], platforms: list[F64], frame: LocalFrame) -> None:
    """Where the run runs on out of a portal, it reaches the platform's front at the platform's level.

    Neither has an end bank where they meet: each end row there repeats its vertex's row. Regression: the platform's
    front ran a fill bank tens of metres out over the run, a spike beside the portal.
    """
    fronts = np.vstack([_middles(rows=r, at=(-2,)) for r in platforms])
    ends = np.vstack([_middles(rows=r, at=(1, -2)) for r in belts])
    gaps = _apart(a=frame.xy_of(lonlat=fronts[:, :2]), b=frame.xy_of(lonlat=ends[:, :2]))
    front, end = np.nonzero(gaps < PLAN_TOL_M)
    assert front.size > 0
    assert np.allclose(ends[end, 2], fronts[front, 2], atol=HEIGHT_TOL_M)
    for f, e in zip(front.tolist(), end.tolist(), strict=True):
        assert np.allclose(platforms[f][-1], platforms[f][-2])
        row, vertex = ((0, 1), (-1, -2))[e % 2]
        assert np.allclose(belts[e // 2][row], belts[e // 2][vertex])


def test_each_soelden_portal_stands_on_a_level_platform_and_no_earthwork_digs_over_the_tunnel(
    rules_text: str,
) -> None:
    """Regression: a portal stood half buried in end banks that cut along the tunnel into the mountain.

    They were its own run's and those of the runs meeting it at the entry portal's junction. Owner rule: each portal
    stands on a level platform at its height, graded as a station's, the run reaching it there at that height, while
    behind the portal the tunnel runs on under the ground: no earthwork reaches over the tunnel's line beyond it.
    """
    s = _soelden(rules_text=rules_text)
    signs = call(session=s, method="ski_signs", args={"water": []}, buf=None)
    (tunnel,) = signs["tunnels"].items
    sid = tunnel["slope"].text
    portals = tunnel["portals"].floats
    every = signs["earthwork"].items
    pieces = [p for p in every if p["id"].text == sid]
    platforms = [p["rows"].floats for p in pieces if p["kind"].text == "portal_platform"]
    belts = [p["rows"].floats for p in pieces if p["kind"].text == "slope"]
    frame = frame_for(lonlat=portals[:, :2])
    at = frame.xy_of(lonlat=portals[:, :2])
    assert len(platforms) == len(portals)
    for portal, xy, rows in zip(portals, at, platforms, strict=True):
        # Level at the portal's height over its whole belt, its back edge's middle at the portal, no bank behind it.
        assert np.allclose(rows[1:-1, 1:3, 2], portal[2], atol=HEIGHT_TOL_M)
        back = frame.xy_of(lonlat=_middles(rows=rows, at=(1,))[:, :2])
        assert _apart(a=back, b=xy[None]).item() < PLAN_TOL_M
        assert np.allclose(rows[0], rows[1])
    _assert_run_reaches_its_platforms(belts=belts, platforms=platforms, frame=frame)
    (t,) = s.der().slopes[sid].tunnels
    beyond = _beyond_portals(line=frame.xy_of(lonlat=t.line), portals=at)
    assert not _covered(rows=[p["rows"].floats for p in every], points=beyond, frame=frame).any()
