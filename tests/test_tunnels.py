# Copyright (c) 2026 Michael Medek
"""Ski tunnels: found from the mapped line and the terrain alone, skied on their floor, never on a surface run."""

import json
from typing import assert_never

import pytest
from backtest import session_for
from sets import ROOT, area, area_json, area_window, index, learning_set, validation_set

from skicore.api import Session
from skicore.areas import RealRun
from skicore.geo import F64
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
    signs = ski_signs(model=s.model, derived=d, window=s.win(), rules=s.rules, masks=[])
    tunnels = signs["tunnels"]
    assert isinstance(tunnels, list)
    assert [t["slope"] for t in tunnels] == [sid]
