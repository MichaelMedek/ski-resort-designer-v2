# Copyright (c) 2026 Michael Medek
"""Automatic extension and resort connection on the fixture resorts (one extension per module, shared).

The showcase extensions run on the local data build and the cached DEM.
"""

import itertools
import json
import math
from collections.abc import Iterator
from dataclasses import replace
from typing import TypeVar, assert_never

import numpy as np
import pytest
from backtest import mix_most, proposed_shared_pistes, session_for
from conftest import J, call, decoded, load_area, load_window, loaded_session, pair_session, shared_fixture
from numpy.typing import NDArray
from scipy.sparse.csgraph import shortest_path
from sets import area_json, area_window, index

from skicore import edits, fields
from skicore.api import Session
from skicore.areas import validate
from skicore.commonness import log_lower, log_two_sided, log_type_posterior, log_upper
from skicore.constants import (
    BANK_SLOPE,
    COMMON_TAIL_PCT,
    DEM_CELL_ARCSEC,
    DEM_TIE_X_ARCSEC,
    DEM_TIE_Y_ARCSEC,
    PERCENT,
    TYPICAL_PCT,
)
from skicore.derive import measure_slope, new_cache
from skicore.errors import Done, Refusal
from skicore.extension import design_black
from skicore.fields import cells_near, lasso_fits, local_maxima, plan_grid
from skicore.geo import (
    LocalFrame,
    common_stretch_separation,
    frame_for,
    polyline_inside_polygon,
    segment_inside_polygon,
)
from skicore.glide import entry_heads, new_glide_memo, node_head, push_head
from skicore.graph import EdgeKind, SkiGraph, adjacency, build_graph, reached, scc_labels, skiable_labels
from skicore.junctions import crossings, node_stops, runs_of, search_of
from skicore.kinds import (
    GENERATABLE,
    PLANNED_AS,
    LiftMeasure,
    LiftOrigin,
    LiftType,
    Outcome,
    RefusalReason,
    Stage,
)
from skicore.lifts import LiftLine, Lines, build, crest_top, final_type, straight
from skicore.model import Model, Slope
from skicore.patterns import edge_adjacency, non_black_edges, ski_edges
from skicore.progress import Recorder
from skicore.propose import (
    LEADS_SOMEWHERE,
    PREFERRED_TYPES,
    Ctx,
    beside_runs,
    design_networks,
    lasso_networks,
    lift_id,
    log_mix,
    preferred_masks,
    runs_serve,
    scc_gate,
    segments_of,
    ways_on,
    working_model,
)
from skicore.rules import Quantiles, Rules, generated_share
from skicore.terrain import DemRect, DemWindow, elevation

T = TypeVar("T")


def lasso_of(*, name: str, shrink: float) -> list[list[float]]:
    b = load_window(name=name).bounds()
    dx, dy = (b.east - b.west) * shrink, (b.north - b.south) * shrink
    return [
        [b.west + dx, b.south + dy],
        [b.east - dx, b.south + dy],
        [b.east - dx, b.north - dy],
        [b.west + dx, b.north - dy],
    ]


# CHOICE protocol: the share of the loaded terrain's width and height a lasso reaching to its edge stays inside it.
EDGE_SHRINK = 0.02
# Owner rule: every Extend end-to-end test runs on every extension scenario with the very same assertions: the
# Hochzeiger fixture, and the Fimbatal and Flumserberg showcases on the local data build, slow as each takes minutes.
_EXTENSIONS = (
    "hochzeiger",
    pytest.param("fimbatal", marks=pytest.mark.slow),
    pytest.param("flumserberg", marks=pytest.mark.slow),
)


@pytest.fixture(scope="module", params=_EXTENSIONS)
def extension(request: pytest.FixtureRequest) -> str:
    """The name of one extension scenario."""
    name = request.param
    assert isinstance(name, str)
    return name


def extension_session(*, rules_text: str, name: str) -> tuple[Session, list[list[float]]]:
    """An extension scenario's design loaded on its terrain, and its lasso."""
    if name == "hochzeiger":
        s = loaded_session(
            rules_text=rules_text, areas=[load_area(name="hochzeiger")], win=load_window(name="hochzeiger")
        )
        return s, lasso_of(name="hochzeiger", shrink=0.10)
    elif name in _SHOWCASE_EXTENSIONS:
        resort, lasso = _SHOWCASE_EXTENSIONS[name]
        return _showcase_extension_session(rules_text=rules_text, resort=resort, lasso=lasso), [list(v) for v in lasso]
    else:
        msg = f"unreachable: unknown extension scenario {name!r}"
        raise ValueError(msg)


@shared_fixture
def extended(rules_text: str, extension: str) -> tuple[Session, J, list[list[float]], Recorder]:
    s, lasso = extension_session(rules_text=rules_text, name=extension)
    rec = Recorder(events=[])
    s.progress = rec
    return s, call(session=s, method="extend", args={"lasso": lasso}, buf=None), lasso, rec


def test_every_generated_element_lies_strictly_inside_the_lasso(
    extended: tuple[Session, J, list[list[float]], Recorder],
) -> None:
    _, out, lasso, _ = extended
    assert out["state"]["proposals"]
    assert_inside(out=out, lasso=lasso)


def assert_inside(*, out: J, lasso: list[list[float]]) -> None:
    frame = frame_for(lonlat=np.asarray(lasso, dtype=np.float64))
    poly = frame.xy_of(lonlat=np.asarray(lasso, dtype=np.float64))
    for p in out["state"]["proposals"]:
        for sl in p["slopes"]:
            line = frame.xy_of(lonlat=sl["coords"].floats[:, :2])
            assert polyline_inside_polygon(line_xy=line, polygon_xy=poly), sl["id"].value
        for lift in p["lifts"]:
            ends = frame.xy_of(lonlat=lift["cable"].floats[[0, -1], :2])
            assert segment_inside_polygon(a=ends[0], b=ends[1], polygon_xy=poly), lift["id"].value


def test_every_proposal_brings_runs_to_terrain_no_earlier_run_serves(
    extended: tuple[Session, J, list[list[float]], Recorder],
) -> None:
    """Regression: once percentile gates ranked, Extend stacked every valid system; one that serves nothing new goes.

    Served is within the learned serving radius of a run; each proposal, in order, serves a cell that neither the
    design's runs nor an earlier proposal's runs serve.
    """
    s, out, lasso, _ = extended
    ll = np.asarray(lasso, dtype=np.float64)
    frame = frame_for(lonlat=ll)
    pg = plan_grid(window=s.win(), frame=frame, lasso_xy=frame.xy_of(lonlat=ll), rules=s.rules)
    radius = s.rules.commonness.serve_radius_m
    design = [frame.xy_of(lonlat=x.coords[:, :2]) for x in s.model.slopes.values()]
    served = cells_near(pg=pg, xy=np.vstack(design), radius=radius)
    assert out["state"]["proposals"]
    for p in out["state"]["proposals"]:
        runs = np.vstack([frame.xy_of(lonlat=sl["coords"].floats[:, :2]) for sl in p["slopes"]])
        near = cells_near(pg=pg, xy=runs, radius=radius)
        assert np.any(near & ~served), p["id"].text
        served |= near


def test_generated_lifts_are_typical_real_types_within_the_quota(
    extended: tuple[Session, J, list[list[float]], Recorder],
) -> None:
    s, out, _, _ = extended
    types = [lift["type"].text for p in out["state"]["proposals"] for lift in p["lifts"]]
    # A proposed lift is of a generatable type, or of one the planner plans as it (a 3S lift from a gondola).
    planned = [PLANNED_AS[LiftType(t)].value for t in types]
    assert set(planned) <= {t.value for t in GENERATABLE}
    assert LiftType.SURFACE_LIFT.value not in types
    for p in out["state"]["proposals"]:
        for lift in p["lifts"]:
            assert lift["warnings"].value == []  # inside p1-p99 of real lifts of its type
    for t in GENERATABLE:
        # The learned mix within its extreme binomial room (the documented bar), whatever the terrain favours.
        assert planned.count(t.value) <= mix_most(rules=s.rules, lift_type=t, n=len(types))


def test_no_two_generated_runs_of_any_classes_are_one_piste(
    extended: tuple[Session, J, list[list[float]], Recorder],
) -> None:
    """Regression (owner review of the Fimbatal Extend): runs piled up side by side, a red a few metres from a blue.

    One piste per run, whatever the classes: no generated run lies beside another generated run or a design slope as
    one piste longer than the short window, the same rule and measure Connect merges its runs by (backtest bar: 0).
    """
    s, _, lasso, _ = extended
    assert s.proposals
    assert proposed_shared_pistes(s=s, lasso=[[np.float64(x) for x in v] for v in lasso]) == 0


def test_extension_progress_is_monotonic_and_ends_at_its_total(
    extended: tuple[Session, J, list[list[float]], Recorder],
) -> None:
    _, _, _, rec = extended
    rounds = [e for e in rec.events if e[0] == Stage.ROUNDS]
    assert rounds
    assert rounds[-1][1] == rounds[-1][2]
    assert [e[1] for e in rounds] == sorted(e[1] for e in rounds)


def test_accepting_a_proposal_first_takes_what_it_builds_on_in_one_undo_step(rules_text: str, extension: str) -> None:
    """Owner rule, regression: a proposal built on another was refused until that one was accepted.

    A proposal built on the extension's first is arranged here, whatever the extension delivers, so accepting it first
    always takes the first with it. Each scenario extends its own design on its own lasso.
    """
    s, lasso = extension_session(rules_text=rules_text, name=extension)
    call(session=s, method="extend", args={"lasso": lasso}, buf=None)
    base = s.proposals[0]
    s.proposals = [*s.proposals, replace(base, id="dependent", depends_on=(base.id,), nodes={}, runs=(), lifts=())]
    before, depth = len(s.model.lifts), len(s.undo_stack)
    out = call(session=s, method="accept", args={"proposal_ids": ["dependent"]}, buf=None)
    assert "state" in out
    assert len(s.model.lifts) == before + len(base.lifts)
    assert len(s.undo_stack) == depth + 1
    assert {p.id for p in s.proposals}.isdisjoint({base.id, "dependent"})
    call(session=s, method="undo", args={}, buf=None)
    assert len(s.model.lifts) == before


def test_every_accepted_system_is_in_the_core(rules_text: str, extension: str) -> None:
    """Every lift an accepted extension builds joins the design's core, each scenario on its own design and lasso."""
    s, lasso = extension_session(rules_text=rules_text, name=extension)
    before = set(s.model.lifts)
    out = call(session=s, method="extend", args={"lasso": lasso}, buf=None)
    call(session=s, method="accept", args={"proposal_ids": [p["id"].text for p in out["state"]["proposals"]]}, buf=None)
    d = s.der()
    labels = scc_labels(graph=d.graph)
    core = int(np.argmax(np.bincount(labels)))
    for lid, x in s.model.lifts.items():
        if lid not in before:
            assert labels[d.graph.index(node_id=x.bottom)] == core
            assert labels[d.graph.index(node_id=x.top)] == core
        elif not (lid not in before):
            pass  # the other case leaves everything as it is
        else:
            msg = "unreachable: the condition holds or not"
            raise ValueError(msg)


def test_a_lasso_without_room_has_no_valid_extension(rules_text: str, extension: str) -> None:
    hochzeiger, _ = extension_session(rules_text=rules_text, name=extension)
    node = next(iter(hochzeiger.model.nodes.values()))
    d = 0.0008
    tiny = [
        [node.lon - d, node.lat - d],
        [node.lon + d, node.lat - d],
        [node.lon + d, node.lat + d],
        [node.lon - d, node.lat + d],
    ]
    before = hochzeiger.state()
    assert (
        call(session=hochzeiger, method="extend", args={"lasso": tiny}, buf=None)["refused"]["reason"].text
        == "no_valid_extension"
    )
    assert hochzeiger.state() == before


def components(*, graph: SkiGraph, riding_down: bool) -> NDArray[np.int32]:
    """The strongly connected components of a graph, with the lifts ridden down or without."""
    if riding_down:
        return scc_labels(graph=graph)
    elif not riding_down:
        return skiable_labels(graph=graph)
    else:
        assert_never(riding_down)


def test_a_connect_lasso_over_one_resort_has_nothing_to_connect(rules_text: str, extension: str) -> None:
    hochzeiger, _ = extension_session(rules_text=rules_text, name=extension)
    b = hochzeiger.win().bounds()
    w, e = b.west + 0.2 * (b.east - b.west), b.west + 0.8 * (b.east - b.west)
    so, n = b.south + 0.2 * (b.north - b.south), b.south + 0.8 * (b.north - b.south)
    before = hochzeiger.state()
    out = call(session=hochzeiger, method="connect", args={"lasso": [[w, so], [e, so], [e, n], [w, n]]}, buf=None)
    assert out["refused"]["reason"].text == "nothing_to_connect"
    assert hochzeiger.state() == before


@shared_fixture
def connected(rules_text: str) -> tuple[Session, J, list[list[float]]]:
    s = pair_session(rules_text=rules_text)
    lasso = lasso_of(name="pair", shrink=0.15)
    return s, call(session=s, method="connect", args={"lasso": lasso}, buf=None), lasso


def closest_stations(*, s: Session) -> tuple[tuple[float, float], tuple[float, float]]:
    """The closest pair of stations of the two fixture resorts, Lermoos first."""
    ends: list[list[tuple[float, float]]] = []
    for name in ("lermoos", "biberwier"):
        own = {x.source_id for x in validate(geojson=load_area(name=name)).lifts}
        stations = [n for x in s.model.lifts.values() if x.source_id in own for n in (x.bottom, x.top)]
        ends.append([(s.model.nodes[n].lon, s.model.nodes[n].lat) for n in stations])
    pairs = [(p, q) for p in ends[0] for q in ends[1]]
    frame = LocalFrame(lon0=pairs[0][0][0], lat0=pairs[0][0][1])

    def gap(*, pq: tuple[tuple[float, float], tuple[float, float]]) -> float:
        xy = frame.xy_of(lonlat=np.asarray(pq, dtype=np.float64))
        return float(np.hypot(xy.item(0, 0) - xy.item(1, 0), xy.item(0, 1) - xy.item(1, 1)))

    return min(pairs, key=lambda pq: gap(pq=pq))


def strip_between(*, a: tuple[float, float], b: tuple[float, float], half_width_m: float) -> list[list[float]]:
    """A thin rectangle along the segment from a to b, reaching just past both ends."""
    frame = LocalFrame(lon0=a[0], lat0=a[1])
    pa, pb = frame.xy_of(lonlat=np.asarray([a, b], dtype=np.float64))
    along = (pb - pa) / float(np.hypot(*(pb - pa)))
    side = np.asarray([-along[1], along[0]]) * half_width_m
    lo, hi = pa - along * half_width_m, pb + along * half_width_m
    corners = np.asarray([lo - side, hi - side, hi + side, lo + side])
    rows: list[list[float]] = frame.lonlat_of(xy=corners).tolist()
    return rows


def resort_nodes(*, s: Session, name: str) -> list[str]:
    """The stations of the lifts of one fixture resort whose bottom and top lie in one skiable network, sorted."""
    own = {x.source_id for x in validate(geojson=load_area(name=name)).lifts}
    graph = build_graph(model=s.model, window=s.win(), rules=s.rules)
    labels = skiable_labels(graph=graph)
    whole = [
        x
        for x in s.model.lifts.values()
        if x.source_id in own and labels[graph.index(node_id=x.bottom)] == labels[graph.index(node_id=x.top)]
    ]
    return sorted({n for x in whole for n in (x.bottom, x.top)})


def joined(*, s: Session, a: str, b: str) -> bool:
    """Whether two nodes lie in one network of the design with the open proposals, riding lifts down included."""
    model = working_model(base=s.model, proposals=s.proposals)
    graph = build_graph(model=model, window=s.win(), rules=s.rules)
    labels = scc_labels(graph=graph)
    return bool(labels[graph.index(node_id=a)] == labels[graph.index(node_id=b)])


def joins_on_accept(*, s: Session, out: J) -> bool:
    """Whether accepting every proposal of a Connect answer puts the two fixture resorts into one network."""
    ids = [p["id"].text for p in out["state"]["proposals"]]
    call(session=s, method="accept", args={"proposal_ids": ids}, buf=None)
    graph = build_graph(model=s.model, window=s.win(), rules=s.rules)
    labels = scc_labels(graph=graph)
    ends = [resort_nodes(s=s, name=n) for n in ("lermoos", "biberwier")]
    sides = [{int(labels[graph.index(node_id=n)]) for n in nodes} for nodes in ends]
    return bool(sides[0] & sides[1])


def assert_placed_join(*, s: Session, lasso: list[list[float]]) -> None:
    """A Connect lasso over the two fixture resorts joins them by two-way lifts placed as the user would place them.

    The join is a gondola or aerial tram skiers also ride down, with no run, and accepting it joins the two networks.
    """
    out = call(session=s, method="connect", args={"lasso": lasso}, buf=None)
    assert "state" in out, out.value
    lifts = [x for p in s.proposals for x in p.lifts]
    assert lifts
    assert all(PLANNED_AS[x.geo.lift_type] in {LiftType.GONDOLA, LiftType.AERIAL_TRAM} for x in lifts)
    assert any(x.rides_down for x in lifts)
    assert not any(p.runs for p in s.proposals)
    assert joins_on_accept(s=s, out=out)


def test_a_connect_lasso_too_tight_for_a_planned_lift_joins_by_a_placed_two_way_lift(rules_text: str) -> None:
    """Regression: a Connect lasso over two resorts is never refused for want of a lift (owner rule).

    A strip a few metres wide between the closest stations of the two resorts holds both networks, no run and only
    their straight line, whose ground no generated lift climbs.
    """
    s = pair_session(rules_text=rules_text)
    a, b = closest_stations(s=s)
    assert_placed_join(s=s, lasso=strip_between(a=a, b=b, half_width_m=5.0))


# CHOICE protocol: the padding of a Connect box round the closest stations of the two fixture resorts, in degrees of
# longitude and of latitude, a few hundred metres either way.
_BOX_PAD = (0.004, 0.003)


def box_round(*, s: Session) -> tuple[float, float, float, float]:
    """The padded box round the closest stations of the two fixture resorts: west, south, east and north."""
    a, b = closest_stations(s=s)
    dx, dy = _BOX_PAD
    return min(a[0], b[0]) - dx, min(a[1], b[1]) - dy, max(a[0], b[0]) + dx, max(a[1], b[1]) + dy


def test_a_connect_lasso_partly_off_the_loaded_terrain_plans_on_its_known_part(rules_text: str) -> None:
    """Regression: a Connect lasso with a vertex off the loaded terrain was refused as outside it (owner rule).

    The box round the closest stations of the two resorts with a thin arm reaching past the terrain's east edge plans
    on its known cells, the unknown ones masked, and accepting the join puts the two networks into one.
    """
    s = pair_session(rules_text=rules_text)
    w, so, e, n = box_round(s=s)
    mid, arm, far = 0.5 * (so + n), 0.2 * _BOX_PAD[1], s.win().bounds().east + _BOX_PAD[0]
    lasso = [[w, so], [e, so], [e, mid], [far, mid], [far, mid + arm], [e, mid + arm], [e, n], [w, n]]
    ll = np.asarray(lasso, dtype=np.float64)
    assert not np.isfinite(elevation(window=s.win(), lon=ll[:, 0], lat=ll[:, 1])).all()
    out = call(session=s, method="connect", args={"lasso": lasso}, buf=None)
    assert "state" in out, out.value
    assert joins_on_accept(s=s, out=out)


def test_a_connect_lasso_too_large_to_plan_joins_by_a_placed_two_way_lift(
    rules_text: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: a Connect lasso beyond the planning memory budget was refused as too large (owner rule).

    With the budget shrunk below a single cell, the box round the closest stations of the two resorts plans on no cell,
    so the slope search finds nothing and the join is the lifts a user could place.
    """
    s = pair_session(rules_text=rules_text)
    w, so, e, n = box_round(s=s)
    lasso = [[w, so], [e, so], [e, n], [w, n]]
    monkeypatch.setattr(fields, "PLAN_VALUES", 0)
    ll = np.asarray(lasso, dtype=np.float64)
    assert not lasso_fits(lasso_xy=frame_for(lonlat=ll).xy_of(lonlat=ll), rules=s.rules)
    assert_placed_join(s=s, lasso=lasso)


def test_a_connect_lasso_thinner_than_the_planning_grid_joins_by_a_placed_two_way_lift(rules_text: str) -> None:
    """Regression: a Connect lasso holding no planning cell was refused as having nothing to connect (owner rule).

    Handed to the search, its grid without a station crashed on concatenating no systems; a strip under a metre wide
    between the closest stations of the two resorts holds both networks but no planning cell.
    """
    s = pair_session(rules_text=rules_text)
    a, b = closest_stations(s=s)
    lasso = strip_between(a=a, b=b, half_width_m=0.3)
    ll = np.asarray(lasso, dtype=np.float64)
    frame = frame_for(lonlat=ll)
    assert plan_grid(window=s.win(), frame=frame, lasso_xy=frame.xy_of(lonlat=ll), rules=s.rules).n == 0
    assert_placed_join(s=s, lasso=lasso)


def along_across(
    *, frame: LocalFrame, a: NDArray[np.float64], b: NDArray[np.float64], uv: list[tuple[float, float]]
) -> list[list[float]]:
    """A lasso given in (along, across) metres of the line from a to b, a at the origin, as (lon, lat) rows."""
    pa, pb = frame.xy_of(lonlat=np.asarray([a, b], dtype=np.float64))
    along = (pb - pa) / float(np.hypot(*(pb - pa)))
    across = np.asarray([-along[1], along[0]])
    xy = np.asarray([pa + u * along + v * across for u, v in uv], dtype=np.float64)
    rows: list[list[float]] = frame.lonlat_of(xy=xy).tolist()
    return rows


def connect_lasso(*, s: Session, seed: int) -> tuple[list[list[float]], str, str]:
    """A seeded random Connect lasso round a station of each fixture resort, with the two stations.

    It is a box, a C whose gap the straight line between the two stations crosses, or a star polygon.
    """
    rng = np.random.default_rng(seed)
    p, q = (str(rng.choice(resort_nodes(s=s, name=n))) for n in ("lermoos", "biberwier"))
    a, b = s.model.nodes[p].lonlat, s.model.nodes[q].lonlat
    frame = LocalFrame(lon0=float(a[0]), lat0=float(a[1]))
    pa, pb = frame.xy_of(lonlat=np.asarray([a, b], dtype=np.float64))
    uv = lasso_shape(rng=rng, length=float(np.hypot(*(pb - pa))), kind=seed % 3)
    return along_across(frame=frame, a=a, b=b, uv=uv), p, q


def lasso_shape(*, rng: np.random.Generator, length: float, kind: int) -> list[tuple[float, float]]:
    """A lasso's corners in (along, across) metres round a line of a length: a box, a C or a star polygon."""
    m = float(rng.uniform(150.0, 400.0))
    if kind == 0:
        uv = [(-m, -m), (length + m, -m), (length + m, m), (-m, m)]
    elif kind == 1:
        h = float(rng.uniform(2.0 * m + 100.0, 1500.0))
        uv = [(-m, m), (-m, -h - m), (length + m, -h - m), (length + m, m)]
        uv += [(length - m, m), (length - m, -h + m), (m, -h + m), (m, m)]
    elif kind == 2:
        turns = np.sort(rng.uniform(0.0, 2.0 * math.pi, size=int(rng.integers(5, 10))))
        mid = 0.5 * length
        reach = rng.uniform(m, mid + m, size=turns.size)
        uv = [(mid + r * math.cos(t), r * math.sin(t)) for r, t in zip(reach.tolist(), turns.tolist(), strict=True)]
        uv = sorted([*uv, (-m, 0.0), (length + m, 0.0)], key=lambda w: math.atan2(w[1], w[0] - mid))
    else:
        msg = "unreachable: a lasso kind is one of three"
        raise ValueError(msg)
    return uv


@shared_fixture
def fuzzed_pair(rules_text: str) -> Session:
    return pair_session(rules_text=rules_text)


@pytest.mark.parametrize("seed", range(8))
def test_every_connect_lasso_over_two_resorts_joins_them_and_never_raises(fuzzed_pair: Session, seed: int) -> None:
    """Owner rule: a Connect lasso holding nodes of two resorts joins them, by slopes or by lifts ridden down."""
    lasso, p, q = connect_lasso(s=fuzzed_pair, seed=seed)
    out = call(session=fuzzed_pair, method="connect", args={"lasso": lasso}, buf=None)
    assert "state" in out, out.value
    assert joined(s=fuzzed_pair, a=p, b=q)


def extend_lasso(*, s: Session, seed: int) -> list[list[float]]:
    """A seeded random Extend lasso over the Hochzeiger fixture: a box or a star polygon of a few hundred metres."""
    rng = np.random.default_rng(seed)
    b = s.win().bounds()
    lon, lat = float(rng.uniform(b.west, b.east)), float(rng.uniform(b.south, b.north))
    frame = LocalFrame(lon0=lon, lat0=lat)
    w, h = (float(v) for v in rng.uniform(200.0, 1500.0, size=2))
    if seed % 2 == 0:
        xy = np.asarray([(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)], dtype=np.float64)
    elif seed % 2 == 1:
        turns = np.sort(rng.uniform(0.0, 2.0 * math.pi, size=int(rng.integers(5, 10))))
        reach = rng.uniform(0.2 * w, w, size=turns.size)
        xy = np.column_stack((reach * np.cos(turns), reach * np.sin(turns)))
    else:
        msg = "unreachable: a seed is even or odd"
        raise ValueError(msg)
    rows: list[list[float]] = frame.lonlat_of(xy=xy).tolist()
    return rows


@pytest.mark.parametrize("seed", range(8))
def test_every_extend_lasso_answers_a_state_or_a_refusal_and_never_raises(hochzeiger: Session, seed: int) -> None:
    """Owner rule: Extend never raises on any lasso; where it finds nothing to build it proposes nothing."""
    out = call(session=hochzeiger, method="extend", args={"lasso": extend_lasso(s=hochzeiger, seed=seed)}, buf=None)
    assert "state" in out or "refused" in out, out.value


def lifts_without_own_way_down(*, s: Session) -> list[str]:
    """The proposed lifts whose top does not reach their bottom by runs and walks alone, riding no lift."""
    model = working_model(base=s.model, proposals=s.proposals)
    graph = build_graph(model=model, window=s.win(), rules=s.rules)
    skied = np.asarray([k not in {EdgeKind.LIFT, EdgeKind.LIFT_DOWN} for k in graph.edge_kind], dtype=np.bool_)
    adj = adjacency(n=graph.n_nodes, u=graph.edge_u[skied], v=graph.edge_v[skied])
    proposed = [x for lid, x in model.lifts.items() if lid not in s.model.lifts]
    tops = [graph.index(node_id=x.top) for x in proposed]
    hops = shortest_path(adj, indices=tops, unweighted=True)
    return [x.id for k, x in enumerate(proposed) if not np.isfinite(hops[k, graph.index(node_id=x.bottom)])]


def test_every_proposed_lift_has_its_own_way_down_riding_no_lift(
    extended: tuple[Session, J, list[list[float]], Recorder],
) -> None:
    """Owner rule, non-negotiable: every lift Extend or Connect proposes leads from its top to its bottom on skis.

    Its top reaches its bottom over runs and walks alone, never riding another lift up or any lift down; only a
    two-way lift of Connect's exception has no way down of its own, and the way-back check sets it to ride down.
    """
    s, out, _, _ = extended
    assert "state" in out, out.value
    assert any(p.lifts for p in s.proposals)
    down = {lift_id(proposal_id=p.id, k=k) for p in s.proposals for k, x in enumerate(p.lifts) if x.rides_down}
    assert set(lifts_without_own_way_down(s=s)) <= down


def hand_ctx(*, s: Session, lasso: list[list[float]], n_generated: dict[LiftType, int]) -> Ctx:
    """The extension context of a lasso, with the generated lifts admitted so far."""
    ll = np.asarray(lasso, dtype=np.float64)
    frame = frame_for(lonlat=ll)
    lasso_xy = frame.xy_of(lonlat=ll)
    networks = design_networks(model=s.model, window=s.win(), rules=s.rules)
    pg = plan_grid(window=s.win(), frame=frame, lasso_xy=lasso_xy, rules=s.rules)
    return Ctx(
        model=s.model,
        window=s.win(),
        rules=s.rules,
        frame=frame,
        lasso_xy=lasso_xy,
        pg=pg,
        cache=s.cache,
        proposals=[],
        n_generated=n_generated,
        routed={},
        searches={},
        snapped={},
        lifts={},
        types={},
        gates={},
        entries={},
        grown={},
        connectors={},
        pistes={},
        braids={},
        served_before=runs_serve(pg=pg, frame=frame, model=s.model, rules=s.rules),
        anchors=lasso_networks(model=s.model, networks=networks, frame=frame, lasso_xy=lasso_xy),
        networks=networks,
        black=design_black(model=s.model, window=s.win(), rules=s.rules, cache=s.cache),
    )


def test_every_proposed_run_glides_from_the_head_its_start_has_in_the_design_with_every_proposal(
    extended: tuple[Session, J, list[list[float]], Recorder],
) -> None:
    """Regression: a new lift's run was gated with the head its top had before, though a lift top is left at rest.

    In the design grown by every proposal, each proposed run glides from the head its start node carries there.
    """
    s, _, _, _ = extended
    model = working_model(base=s.model, proposals=s.proposals)
    measures = {
        k: measure_slope(slope=v, window=s.win(), rules=s.rules, cache=s.cache) for k, v in model.slopes.items()
    }
    graph = build_graph(model=model, window=s.win(), rules=s.rules)
    heads = entry_heads(model=model, graph=graph, measures=measures, memo=new_glide_memo())
    proposed = [k for k in model.slopes if k not in s.model.slopes]
    assert proposed
    for k in proposed:
        entry = node_head(heads=heads, node=model.slopes[k].nodes[0])
        assert push_head(m=measures[k], entry_head=entry) <= s.rules.hubs.level_eps_m, k


Line = tuple[tuple[float, float], tuple[float, float]]


def lift_lines(*, s: Session) -> tuple[list[Line], int]:
    """Every lift as (bottom, top) lon/lat, the model's first, then the proposed ones; and the model's count.

    The proposed lifts are read from the planner's own proposals: the answer rounds coordinates, so a station shared
    with a real lift would no longer touch it exactly and seem a short stretch beside it.
    """
    nodes = s.model.nodes
    lines = [
        ((nodes[x.bottom].lon, nodes[x.bottom].lat), (nodes[x.top].lon, nodes[x.top].lat))
        for x in s.model.lifts.values()
    ]
    n_real = len(lines)
    lines += [
        ((x.geo.bottom.item(0), x.geo.bottom.item(1)), (x.geo.top.item(0), x.geo.top.item(1)))
        for p in s.proposals
        for x in p.lifts
    ]
    return lines, n_real


def assert_no_close_side_by_side(*, s: Session) -> None:
    """No proposed lift runs beside another lift closer than real lifts do, in either direction."""
    cal = s.rules.calibration
    frame = s.der().graph.frame
    lines, n_real = lift_lines(s=s)
    bottoms = frame.xy_of(lonlat=np.asarray([b for b, _ in lines], dtype=np.float64))
    tops = frame.xy_of(lonlat=np.asarray([t for _, t in lines], dtype=np.float64))
    for k in range(n_real, len(lines)):
        others = np.arange(len(lines)) != k
        b0, b1, a0, a1 = bottoms[others], tops[others], bottoms[k], tops[k]
        sep, same = common_stretch_separation(a0=a0, a1=a1, b0=b0, b1=b1)
        assert not ((~same) & (sep < cal.ext_opposite_gap_m)).any(), k
        assert not (same & (sep < cal.ext_parallel_gap_m)).any(), k


def test_no_extended_lift_runs_beside_another_closer_than_real_lifts_do(
    extended: tuple[Session, J, list[list[float]], Recorder],
) -> None:
    s, out, _, _ = extended
    assert out["state"]["proposals"]
    assert_no_close_side_by_side(s=s)


def test_every_proposed_run_ends_on_its_nodes_with_the_heights_of_its_final_line(
    extended: tuple[Session, J, list[list[float]], Recorder],
) -> None:
    s, _, _, _ = extended
    grown = working_model(base=s.model, proposals=s.proposals)  # a run may end at an earlier proposal's station
    for p in s.proposals:
        for r in p.runs:
            for ref, k in ((r.start, 0), (r.end, -1)):
                node = grown.nodes[ref]
                assert np.array_equal(r.lonlat[k, :], node.lonlat), (p.id, ref)
            assert len(r.run.m.z) == len(r.lonlat)
            assert r.run.m.length == pytest.approx(float(np.sum(np.hypot(*np.diff(r.run.m.xy, axis=0).T))))


def kept_node_merges(*, s: Session) -> Iterator[tuple[Done[Model] | Refusal, str, str]]:
    """Each merge of a node with one of its five nearest nodes where the kept node has a slope the other is not on."""
    model = s.model
    ids = sorted(model.nodes)
    xy = s.der().graph.frame.xy_of(lonlat=np.asarray([model.nodes[n].lonlat for n in ids]))
    for i, a in enumerate(ids):
        d = np.hypot(*(xy - xy[i]).T)
        near = [
            j
            for j in np.argsort(d).tolist()[1:6]
            if d.item(j) > 0
            and not all(max(a, ids[j]) in sl.nodes for sl in model.slopes.values() if min(a, ids[j]) in sl.nodes)
        ]
        for j in near:
            res = edits.merge_nodes(
                model=model,
                node_ids=[a, ids[j]],
                ctx=edits.EditContext(window=s.win(), rules=s.rules, cache=new_cache()),
            )
            yield res, min(a, ids[j]), max(a, ids[j])


def first_merge_moving_a_kept_node(*, s: Session) -> tuple[Model, str, str]:
    """The first merge of two nearby nodes that moves the kept node, which has a slope the other node is not on."""
    found = next(
        ((res.value, target, other) for res, target, other in kept_node_merges(s=s) if res.kind == Outcome.DONE), None
    )
    if found is None:
        msg = "no merge of two nearby nodes applies"
        raise AssertionError(msg)
    elif isinstance(found, tuple):
        return found
    else:
        assert_never(found)


def test_a_merge_that_moves_the_kept_node_moves_every_slope_attached_to_it(hochzeiger: Session) -> None:
    """Regression: a slope through the kept node whose chain did not change kept its old end beside the moved node."""
    merged, target, other = first_merge_moving_a_kept_node(s=hochzeiger)
    node = merged.nodes[target]
    assert other not in merged.nodes
    assert not np.array_equal(node.lonlat, hochzeiger.model.nodes[target].lonlat)
    touching = [sl for sl in merged.slopes.values() if target in sl.nodes]
    assert touching
    for sl in touching:
        k = sl.breaks[sl.nodes.index(target)]
        assert np.array_equal(sl.coords[k, :2], node.lonlat), sl.id
        assert sl.coords[k, 2] == node.z, sl.id
        # The segments at the moved node are re-routed and still descend; a mapped slope's others stay as mapped.
        at = sl.nodes.index(target)
        moved = edits.segments(slope=sl)[max(at - 1, 0) : at + 1]
        assert all(seg[0, 2] > seg[-1, 2] for seg in moved), sl.id


def test_an_extension_whose_corridors_reach_past_the_loaded_terrain_plans_on_the_loaded_terrain_only(
    rules_text: str, extension: str
) -> None:
    """Regression: a route job past the loaded terrain asked for more; terrain outside the mosaic is no ground at all.

    Every generated element then lies on loaded terrain, so every height it carries is a finite height of the mosaic.
    The lasso is the box of the scenario's own lasso carried down to just inside the terrain's south edge, so its
    corridors reach past that edge while the extension stays the size of the scenario's own.
    """
    s, own = extension_session(rules_text=rules_text, name=extension)
    b = s.win().bounds()
    ring = np.asarray(own, dtype=np.float64)
    west, east, north = float(ring[:, 0].min()), float(ring[:, 0].max()), float(ring[:, 1].max())
    south = b.south + (b.north - b.south) * EDGE_SHRINK
    edge = [[west, south], [east, south], [east, north], [west, north]]
    out = call(session=s, method="extend", args={"lasso": edge}, buf=None)
    assert out.keys() & {"state", "refused"}
    for p in s.proposals:
        for r in p.runs:
            assert np.isfinite(r.run.m.z).all(), p.id


def test_a_merge_leaves_a_slope_that_cannot_descend_to_the_merged_node_where_it_was(hochzeiger: Session) -> None:
    """Owner rule: a merge moves each node as a drag moves it, so a slope that cannot follow stays behind.

    It keeps its exact line, on a node where its end was; nothing is refused or interpolated.
    """
    s = hochzeiger
    model = s.model
    ids = sorted(model.nodes)
    xy = s.der().graph.frame.xy_of(lonlat=np.asarray([model.nodes[n].lonlat for n in ids]))
    at = {n: xy[i] for i, n in enumerate(ids)}

    def gap(*, a: str, b: str) -> float:
        return float(np.hypot(*(at[a] - at[b])))

    def near_above(*, sl: Slope) -> list[str]:
        """The nodes so far above the slope's top that the median of each and the bottom lies above the top too."""
        top, bottom = sl.nodes[0], sl.nodes[-1]
        drop = model.nodes[top].z - model.nodes[bottom].z
        above = [n for n in ids if n not in sl.nodes and model.nodes[n].z > model.nodes[top].z + drop]
        return [n for n in above if gap(a=n, b=bottom) < s.rules.hubs.walk_m]

    def stays(*, sl: Slope, pair: list[str]) -> bool:
        res = edits.merge_nodes(
            model=model, node_ids=pair, ctx=edits.EditContext(window=s.win(), rules=s.rules, cache=new_cache())
        )
        assert res.kind == Outcome.DONE, res
        left = res.value.slopes[sl.id]
        end = res.value.nodes[left.nodes[-1]]
        kept = np.array_equal(left.coords, sl.coords) and left.nodes[-1] not in pair
        return kept and np.array_equal(end.lonlat, model.nodes[sl.nodes[-1]].lonlat)

    # Lazily, slope by slope, so the merges run in the order and number the first one left behind needs.
    nears = ((sl, near_above(sl=sl)) for sl in sorted(model.slopes.values(), key=lambda x: x.id))
    pairs = ((sl, [sl.nodes[-1], min(near, key=lambda n: gap(a=n, b=sl.nodes[-1]))]) for sl, near in nears if near)
    found = next(((sl, pair) for sl, pair in pairs if stays(sl=sl, pair=pair)), None)
    assert found is not None
    # The session applies the same merge, never refusing it.
    out = call(session=s, method="merge_nodes", args={"node_ids": found[1]}, buf=None)
    assert "state" in out, out.value
    assert "state" in call(session=s, method="undo", args={}, buf=None)


def test_extend_admits_nothing_that_joins_two_networks(connected: tuple[Session, J, list[list[float]]]) -> None:
    """Regression: the gate asked only for a component holding a starting network, so a join of two passed it."""
    s, out, lasso = connected
    assert "state" in out, out.value
    ctx = hand_ctx(s=s, lasso=lasso, n_generated=dict.fromkeys(GENERATABLE, 0))
    assert len([net for net in ctx.networks if net <= ctx.anchors]) >= 2
    assert scc_gate(ctx=replace(ctx, networks=()), proposals=list(s.proposals))  # what the gate saw before
    assert not scc_gate(ctx=ctx, proposals=list(s.proposals))


def test_a_sketch_whose_ends_snap_to_one_node_is_refused_as_a_loop(hochzeiger: Session) -> None:
    """Regression: a loop sketch was refused as a sketch without two distinct points."""
    s = hochzeiger
    node = s.model.nodes[next(iter(sorted(s.model.slopes.values(), key=lambda x: x.id))).nodes[0]]
    d = 0.0001  # about 10 m, inside the snap distance
    sketch = [[node.lon + d, node.lat], [node.lon + 20 * d, node.lat - 20 * d], [node.lon, node.lat - d]]
    before = s.state()
    out = call(session=s, method="route_slope", args={"sketch": sketch}, buf=None)
    assert out["refused"]["reason"].text == "sketch_loop"
    assert s.state() == before


def one_line(*, length: float, inclination: float) -> Lines:
    """One straight lift line on level station terrain at a low top, of a length and an inclination."""
    one = np.ones(1)
    return Lines(
        length=length * one,
        rise=length * inclination / PERCENT * one,
        top_z=1500.0 * one,
        bottom_slope=0 * one,
        top_slope=0 * one,
    )


def test_an_aerial_tram_serves_only_a_line_beyond_the_chairlift_and_gondola_extremes(rules: Rules) -> None:
    chair, gondola, tram = (rules.lifts[t] for t in (LiftType.CHAIRLIFT, LiftType.GONDOLA, LiftType.AERIAL_TRAM))
    beyond = max(chair.extreme.inclination[1], gondola.extreme.inclination[1])
    incl = (beyond + tram.inclination[1]) / 2
    assert incl < tram.inclination[1]
    length = tram.vertical[1] / incl * PERCENT * 0.9  # a vertical inside the tram's typical range
    lines = one_line(length=length, inclination=incl)
    assert tram.length[0] <= length <= tram.length[1]
    masks = preferred_masks(lines=lines, rules=rules)
    assert [t for t in GENERATABLE if masks[t].item(0)] == [LiftType.AERIAL_TRAM]


def test_station_terrain_and_top_elevation_rank_a_line_and_never_gate_it(rules: Rules) -> None:
    """Regression: the p75 station slopes and the p95 top elevation gated chairlifts and gondolas, so trams won."""
    chair = rules.lifts[LiftType.CHAIRLIFT]
    lines = one_line(length=(chair.length[0] + chair.length[1]) / 2, inclination=sum(chair.inclination) / 2)
    harsh = replace(
        lines, top_z=lines.top_z + 2000.0, top_slope=lines.top_slope + 80.0, bottom_slope=lines.top_slope + 80.0
    )
    masks = preferred_masks(lines=harsh, rules=rules)
    assert masks[LiftType.CHAIRLIFT].item(0)
    assert not masks[LiftType.AERIAL_TRAM].item(0)


def test_every_extended_lift_leads_somewhere(extended: tuple[Session, J, list[list[float]], Recorder]) -> None:
    """Owner rule, regression: short lifts ended on open slope with nothing but their own run at the top.

    A lift through which a later proposal reaches the network leads to that proposal whatever its top holds.
    """
    s, out, lasso, _ = extended
    assert "state" in out, out.value
    ctx = hand_ctx(s=s, lasso=lasso, n_generated=dict.fromkeys(GENERATABLE, 0))
    model = working_model(base=s.model, proposals=s.proposals)
    needed = {d for p in s.proposals for d in p.depends_on}
    for p in s.proposals:
        for k in range(len(p.lifts)):
            ways = ways_on(ctx=ctx, model=model, lift=model.lifts[lift_id(proposal_id=p.id, k=k)])
            assert ways >= LEADS_SOMEWHERE or p.id in needed, p.id


JITTERS = 2  # lassos whose vertices each move by up to one planning cell; each extension is one Hochzeiger Extend
JITTER_SEED = 15
STABLE_BAND = 0.2  # every jittered lift count within this share of the mean count, the owner's stability bar


@pytest.mark.timeout(1800)  # its JITTERS + 1 Hochzeiger Extends, each minutes on a 4-core test runner
def test_lassos_that_differ_by_a_planning_cell_give_extensions_of_about_as_many_lifts(
    rules_text: str, extension: str
) -> None:
    """Regression: a share switch and a per-system stop made a sub-pixel lasso change give 4 to 32 lifts.

    The extension holds the number of lifts real domains hold per skiable area, so a lasso whose vertices move by up
    to one planning cell holds about as many lifts as the drawn one.
    """
    _, base = extension_session(rules_text=rules_text, name=extension)
    ll = np.asarray(base, dtype=np.float64)
    frame = frame_for(lonlat=ll)
    rng = np.random.default_rng(JITTER_SEED)
    counts: list[int] = []
    for k in range(JITTERS + 1):
        s, _ = extension_session(rules_text=rules_text, name=extension)
        step = s.rules.calibration.grid_plan_m
        moved = frame.xy_of(lonlat=ll) + rng.uniform(-step, step, size=ll.shape) * int(k > 0)
        lasso = frame.lonlat_of(xy=moved).tolist()
        out = call(session=s, method="extend", args={"lasso": lasso}, buf=None)
        counts.append(sum(len(p["lifts"]) for p in out["state"]["proposals"]))
    assert min(counts) > 0
    mean = float(np.mean(counts))
    assert all(abs(c - mean) <= max(1.0, STABLE_BAND * mean) for c in counts), counts


def test_the_extension_holds_as_many_lifts_as_real_domains_hold_per_skiable_area(
    rules_text: str, extension: str
) -> None:
    """Regression: a learned bar on what a system serves per length of lift rejected systems, then a retry relaxed it.

    No learned measure rejects a system: every round admits its best one while the lift count real domains hold per
    skiable area leaves room for another lift, so no room proposes nothing and ample room still proposes.
    """
    _, lasso = extension_session(rules_text=rules_text, name=extension)
    out = {}
    for density in (1e-9, 1e9):
        d = json.loads(rules_text)
        d["commonness"]["lifts_per_km2"] = density
        s, _ = extension_session(rules_text=json.dumps(d), name=extension)
        out[density] = call(session=s, method="extend", args={"lasso": lasso}, buf=None)
    assert out[1e-9]["refused"]["reason"].text == "no_valid_extension"
    assert out[1e9]["state"]["proposals"]
    assert_inside(out=out[1e9], lasso=lasso)


# The accepted design's session, the design before, the lasso and the extension's answer that showed the proposals.
Accepted = tuple[Session, Model, list[list[float]], J]


@shared_fixture
def accepted(rules_text: str, extension: str) -> Accepted:
    """An extension scenario's design with every proposal accepted, the design before, the lasso and the answer.

    One Extend serves every test that only reads the accepted design, as each Extend takes minutes.
    """
    s, lasso = extension_session(rules_text=rules_text, name=extension)
    before = s.model
    out = call(session=s, method="extend", args={"lasso": lasso}, buf=None)
    call(session=s, method="accept", args={"proposal_ids": [p["id"].text for p in out["state"]["proposals"]]}, buf=None)
    return s, before, lasso, out


def test_a_proposal_draws_its_lifts_straight_and_accepting_lays_out_their_pylons(accepted: Accepted) -> None:
    """Owner rule: a proposal computes no pylons; they are laid out once it is accepted, as for a lift the user places.

    Regression (owner): a proposed lift drawn as the straight chord between its stations passed through a ridge. Each
    proposed lift lies straight in plan between its stations, at the station height over the terrain under it, so it
    never passes through the ground, and carries no pylons; each accepted one is built with its full layout.
    """
    s, before, _, shown = accepted
    window = s.win()
    proposed = [x for p in shown["state"]["proposals"] for x in p["lifts"]]
    assert proposed
    for x in proposed:
        assert "pylons" not in x
        assert "n_pylons" not in x["stats"]
        cable = x["cable"].floats
        plan = frame_for(lonlat=cable[:, :2]).xy_of(lonlat=cable[:, :2])
        chord = plan[-1, :] - plan[0, :]
        across = np.abs(np.cross(chord, plan - plan[0, :])) / np.hypot(*chord)
        assert across.max() < 1.0, x["id"].text  # straight in plan to the rounding of the answer
        ground = elevation(window=window, lon=cable[:, 0], lat=cable[:, 1])
        assert np.all(cable[:, 2] > ground), x["id"].text  # never through the ground
    built = [x for x in decoded(text=json.dumps(s.state()), where="state")["lifts"] if x["id"].text not in before.lifts]
    assert len(built) == len(proposed)
    for x in built:
        assert x["strict"].value is True, x["id"].text
        assert len(x["pylons"]) == len(x["pylon_along"]) == x["stats"]["n_pylons"].num
    assert sum(len(x["pylons"]) for x in built) > 0


def test_an_accepted_lifts_platforms_stand_on_their_own_terrain_not_on_a_far_station_level(accepted: Accepted) -> None:
    """Owner rule: only neighbouring platforms within the merge distance share a level, never chained beyond it.

    Regression (owner): the Hochzeiger extension's top stations chained over two kilometres onto the highest top, so
    platforms stood up to 1.3 km above their own terrain on fill banks falling to the valley, and no cable cleared
    them; every platform now stands within a norm bank across the merge distance of its own terrain.
    """
    s, before, _, _ = accepted
    reach = BANK_SLOPE * s.rules.hubs.merge_m
    for key, info in s.der().lifts.items():
        terrain = (info.geo.bottom.item(2), info.geo.top.item(2))
        assert all(abs(level - z) <= reach for level, z in zip(info.levels, terrain, strict=True)), key
        assert info.geo.strict or key in before.lifts, key


def test_every_new_station_is_skied_to_from_the_runs_above_it_and_skis_to_the_runs_below(
    accepted: Accepted,
) -> None:
    """Owner rule (the Bidnerspitze case): no dead end stays beside a new station.

    A run within the longest walk that a skier skis down from to a new station, or down to from a new top, is joined to
    it on skis, by a walk or a connecting slope; a skier leaves a bottom station by its lift, never walking out of it.
    """
    s, before, lasso, _ = accepted
    ctx = hand_ctx(s=s, lasso=lasso, n_generated=dict.fromkeys(GENERATABLE, 0))
    graph = build_graph(model=s.model, window=s.win(), rules=s.rules)
    adj = edge_adjacency(graph=graph, edges=ski_edges(graph=graph), reverse=False)
    new = [
        ref
        for lid, x in s.model.lifts.items()
        if lid not in before.lifts
        for ref in (x.bottom, x.top)
        if ref not in before.nodes
    ]
    tops = {x.top for x in s.model.lifts.values()}
    pairs = [
        (
            ref,
            slope,
            beside_runs(
                ctx=ctx,
                segs=segments_of(lines=[ctx.frame.xy_of(lonlat=slope.coords[:, :2])]),
                node=s.model.nodes[ref],
            ),
        )
        for ref in new
        for slope in s.model.slopes.values()
        if ref not in slope.nodes
    ]
    for ref, slope, near in pairs:
        k = graph.index(node_id=ref)
        start, end = graph.index(node_id=slope.nodes[0]), graph.index(node_id=slope.nodes[-1])
        assert not len(near.down_from) or reached(adj=adj, sources=np.asarray([start], dtype=np.intp)).item(k), slope.id
        left = ref in tops and len(near.down_to)
        assert not left or reached(adj=adj, sources=np.asarray([k], dtype=np.intp)).item(end), slope.id


def test_accepting_an_extension_shares_one_node_at_every_crossing_and_no_vertex_holds_two(
    accepted: Accepted,
) -> None:
    """Regression: accept crashed with a slope whose breaks (0, 1, 1, ...) repeated a vertex.

    A crossing on a vertex that already holds a chain node is that node; accepted runs that cross the design's runs
    share one node with them, and every slope still has one chain node per vertex at most.
    """
    s, _, _, _ = accepted
    assert all(list(x.breaks) == sorted(set(x.breaks)) for x in s.model.slopes.values())
    ids = sorted(s.model.nodes)
    runs = runs_of(model=s.model, index={n: k for k, n in enumerate(ids)})
    search = search_of(runs=runs, nodes=s.model.lonlats(ids=ids))
    merge_m = s.rules.hubs.merge_m
    left = crossings(
        search=search,
        spacing=s.rules.calibration.grid_route_m,
        stops=node_stops(search=search, merge_m=merge_m),
        merge_m=merge_m,
    )
    assert left.on_a.run.size == 0


def test_no_generated_lift_top_is_reached_only_over_black_runs(
    accepted: Accepted,
) -> None:
    """Owner rule (never black-only connections): every proposed lift's top is reached without skiing a black run."""
    s, before, _, _ = accepted
    graph = build_graph(model=s.model, window=s.win(), rules=s.rules)
    black = design_black(model=s.model, window=s.win(), rules=s.rules, cache=s.cache)
    adj = edge_adjacency(graph=graph, edges=non_black_edges(graph=graph, black=black), reverse=False)
    # The design's objects keep their ids through the accept; a station beside a slope now stands on its line.
    design = {n for k, sl in s.model.slopes.items() if k in before.slopes for n in sl.nodes}
    design |= {n for k, x in s.model.lifts.items() if k in before.lifts for n in (x.bottom, x.top)}
    at = reached(adj=adj, sources=np.asarray([graph.index(node_id=n) for n in sorted(design)], dtype=np.intp))
    for lid, x in s.model.lifts.items():
        if lid not in before.lifts:
            assert at[graph.index(node_id=x.top)]
        elif not (lid not in before.lifts):
            pass  # the other case leaves everything as it is
        else:
            msg = "unreachable: the condition holds or not"
            raise ValueError(msg)


# Owner rule: an extension builds at least this many slopes per lift.
EXTENSION_SLOPES_PER_LIFT = 1.5
# The showcase extensions, reference designs of the README and the guide: the resort a search loads and the lasso the
# app closes over it.
_SHOWCASE_EXTENSIONS = {
    "fimbatal": (
        "Ischgl/Samnaun \u2013 Silvretta Arena",
        (
            (10.268, 46.963),
            (10.3, 46.963),
            (10.3, 46.945),
            (10.296, 46.922),
            (10.288, 46.905),
            (10.29, 46.89),
            (10.276, 46.879),
            (10.258, 46.868),
            (10.246, 46.861),
            (10.235, 46.864),
            (10.233, 46.88),
            (10.231, 46.9),
            (10.238, 46.92),
            (10.243, 46.94),
            (10.25, 46.956),
        ),
    ),
    "flumserberg": (
        "Flumserberg",
        (
            (9.262, 47.074),
            (9.262, 47.058),
            (9.266, 47.036),
            (9.258, 47.02),
            (9.24, 47.014),
            (9.222, 47.016),
            (9.208, 47.026),
            (9.205, 47.04),
            (9.207, 47.052),
            (9.215, 47.064),
            (9.228, 47.074),
        ),
    ),
}


def _showcase_extension_session(*, rules_text: str, resort: str, lasso: tuple[tuple[float, float], ...]) -> Session:
    """The resort as a search loads it, on its terrain grown over the lasso as the app's edge clicks grow it."""
    named = [r for r in index() if r.name == resort]
    assert len(named) == 1, named
    ring = np.asarray(lasso, dtype=np.float64)
    box = (float(ring[:, 0].min()), float(ring[:, 1].min()), float(ring[:, 0].max()), float(ring[:, 1].max()))
    return session_for(
        rules_text=rules_text, areas=[area_json(area_id=named[0].id)], win=area_window(boxes=(named[0].bbox, box))
    )


def test_every_extension_builds_lifts_each_with_its_own_runs_and_half_again_as_many_runs_as_lifts(
    extended: tuple[Session, J, list[list[float]], Recorder],
) -> None:
    """Owner rule, rough fingerprint only: no proposal of lifts alone, and a realistic share of runs per lift."""
    s, out, _, _ = extended
    assert "state" in out
    proposed = [([str(x.geo.lift_type) for x in p.lifts], len(p.runs)) for p in s.proposals]
    assert proposed
    assert all(runs for _, runs in proposed), proposed
    lifts = sum(len(types) for types, _ in proposed)
    assert sum(runs for _, runs in proposed) >= EXTENSION_SLOPES_PER_LIFT * lifts, proposed


def test_a_generated_lift_over_a_crest_is_refused_and_the_same_line_placed_by_hand_is_built(rules: Rules) -> None:
    """The climb rule binds only the planner: a hand-placed lift may cross a crest, a proposed one may not."""
    n = 60
    crest = 40
    cols = np.mgrid[0:n, 0:n][1]
    ridge = np.where(cols <= crest, 1000.0 + 25.0 * cols, 2000.0 - 25.0 * (cols - crest))
    win = DemWindow(rects=(DemRect(values=ridge.astype(np.float32), row0=5000, col0=10000),))
    lat = (DEM_TIE_Y_ARCSEC - DEM_CELL_ARCSEC * (5000 + n / 2)) / 3600.0
    a, b = (np.asarray([(DEM_TIE_X_ARCSEC + DEM_CELL_ARCSEC * (10000 + j + 0.5)) / 3600.0, lat]) for j in (2, 55))
    generated = straight(
        line=LiftLine(a=a, b=b, lift_type=LiftType.GONDOLA, origin=LiftOrigin.GENERATED), window=win, rules=rules
    )
    assert generated.kind == Outcome.REFUSED
    assert generated.reason == RefusalReason.LINE_PROFILE
    placed = build(
        line=LiftLine(a=a, b=b, lift_type=LiftType.GONDOLA, origin=LiftOrigin.PLACED), window=win, rules=rules
    )
    assert placed.kind == Outcome.DONE


def test_a_generated_chairlift_whose_top_lies_beyond_the_crest_of_its_line_stands_on_the_crest(rules: Rules) -> None:
    """Real chairlift tops are the highest ground of their line: a top two cells past a ridge moves back onto it."""
    n = 60
    crest = 40
    cols = np.mgrid[0:n, 0:n][1]
    ridge = np.where(cols <= crest, 1000.0 + 10.0 * cols, 1400.0 - 10.0 * (cols - crest))
    win = DemWindow(rects=(DemRect(values=ridge.astype(np.float32), row0=5000, col0=10000),))
    lat = (DEM_TIE_Y_ARCSEC - DEM_CELL_ARCSEC * (5000 + n / 2)) / 3600.0

    def col_of(*, lon: float) -> float:
        return lon * 3600.0 / DEM_CELL_ARCSEC - DEM_TIE_X_ARCSEC / DEM_CELL_ARCSEC - 10000.5

    a, b = (np.asarray([(DEM_TIE_X_ARCSEC + DEM_CELL_ARCSEC * (10000 + j + 0.5)) / 3600.0, lat]) for j in (2, 42))
    chair = LiftType.CHAIRLIFT
    beyond = straight(line=LiftLine(a=a, b=b, lift_type=chair, origin=LiftOrigin.GENERATED), window=win, rules=rules)
    assert beyond.kind == Outcome.REFUSED
    assert beyond.reason == RefusalReason.LINE_PROFILE
    top = crest_top(window=win, bottom_ll=a, top_ll=b, rules=rules)
    assert top.item(1) == lat
    assert crest - 1 < col_of(lon=top.item(0)) <= crest
    on = straight(line=LiftLine(a=a, b=top, lift_type=chair, origin=LiftOrigin.GENERATED), window=win, rules=rules)
    assert on.kind == Outcome.DONE
    assert np.array_equal(crest_top(window=win, bottom_ll=a, top_ll=top, rules=rules), top)  # the crest stays


def test_lasso_containment_excludes_the_boundary() -> None:
    """Regression: boundary endpoints, a vertex touching a segment and overlaps along an edge counted as inside."""
    square = np.asarray([[0.0, 0.0], [100.0, 0.0], [100.0, 100.0], [0.0, 100.0]])
    notch = np.asarray([[0.0, 0.0], [100.0, 0.0], [100.0, 100.0], [50.0, 50.0], [0.0, 100.0]])

    def seg(
        *, polygon: np.ndarray[tuple[int, int], np.dtype[np.float64]], a: tuple[float, float], b: tuple[float, float]
    ) -> bool:
        return segment_inside_polygon(a=np.asarray(a), b=np.asarray(b), polygon_xy=polygon)

    assert seg(polygon=square, a=(10.0, 10.0), b=(90.0, 20.0))
    assert not seg(polygon=square, a=(0.0, 50.0), b=(50.0, 50.0))  # an end on an edge
    assert not seg(polygon=square, a=(50.0, 40.0), b=(100.0, 100.0))  # an end on a vertex
    assert seg(polygon=notch, a=(10.0, 40.0), b=(90.0, 40.0))
    assert not seg(polygon=notch, a=(10.0, 50.0), b=(90.0, 50.0))  # the reflex vertex touches the segment's interior
    along = np.asarray([[50.0, 50.0], [10.0, 0.0], [90.0, 0.0], [50.0, 50.0]])
    assert not polyline_inside_polygon(line_xy=along, polygon_xy=square)  # a stretch along an edge
    assert not polyline_inside_polygon(
        line_xy=np.asarray([[10.0, 10.0], [110.0, 50.0], [10.0, 90.0]]), polygon_xy=square
    )
    assert polyline_inside_polygon(line_xy=np.asarray([[10.0, 10.0], [90.0, 50.0], [10.0, 90.0]]), polygon_xy=square)


def test_a_line_within_the_chairlift_extremes_is_never_an_aerial_tram(rules: Rules) -> None:
    """Owner rule: generated lifts are chairlifts and gondolas; atypical is fine within the p1-p99 extremes."""
    chair, tram = rules.lifts[LiftType.CHAIRLIFT], rules.lifts[LiftType.AERIAL_TRAM]
    incl = (chair.inclination[1] + chair.extreme.inclination[1]) / 2  # steeper than typical, within the extremes
    length = (chair.length[0] + chair.length[1]) / 2
    lines = one_line(length=length, inclination=incl)
    assert chair.extreme.vertical[0] <= lines.rise.item(0) <= chair.extreme.vertical[1]
    assert tram.inclination[0] <= incl <= tram.inclination[1]  # a tram would be typical here
    masks = preferred_masks(lines=lines, rules=rules)
    assert masks[LiftType.CHAIRLIFT].item(0)
    assert not masks[LiftType.AERIAL_TRAM].item(0)


def test_a_long_line_rising_as_long_chairlifts_do_is_a_chairlift_first(rules: Rules) -> None:
    """Regression: the separate tails made a long line near the chairlift p95 vertical a gondola.

    Long lines rise more, so a vertical rare among all chairlifts is common among long ones; the joint density of
    length and vertical, not the least common marginal, picks the type.
    """
    q = rules.commonness.lifts[LiftType.CHAIRLIFT]
    length = np.asarray([q[LiftMeasure.LENGTH].values[TYPICAL_PCT]])
    vertical = np.asarray([q[LiftMeasure.VERTICAL].values[COMMON_TAIL_PCT]])
    lines = one_line(length=length.item(0), inclination=PERCENT * vertical.item(0) / length.item(0))
    masks = preferred_masks(lines=lines, rules=rules)
    assert masks[LiftType.CHAIRLIFT].item(0)
    assert masks[LiftType.GONDOLA].item(0)
    post = {
        t: log_type_posterior(lift_type=t, length=lines.length, vertical=lines.rise, rules=rules).item(0)
        for t in PREFERRED_TYPES
    }
    assert post[LiftType.CHAIRLIFT] > post[LiftType.GONDOLA]
    marginal = {
        t: math.log(generated_share(rules=rules, lift_type=t))
        + min(
            log_two_sided(x=x, q=rules.commonness.lifts[t][m]).item(0)
            for m, x in (
                (LiftMeasure.LENGTH, length),
                (LiftMeasure.VERTICAL, vertical),
                (LiftMeasure.INCLINATION, PERCENT * vertical / length),
            )
        )
        for t in PREFERRED_TYPES
    }
    assert marginal[LiftType.CHAIRLIFT] < marginal[LiftType.GONDOLA]  # the old rule's choice


def test_a_line_shorter_than_every_real_tram_is_no_aerial_tram_however_steep(rules: Rules) -> None:
    """Regression: a tram took every steep line beyond the chairlift and gondola extremes, so 60 m trams appeared."""
    chair, gondola, tram = (rules.lifts[t] for t in (LiftType.CHAIRLIFT, LiftType.GONDOLA, LiftType.AERIAL_TRAM))
    beyond = max(chair.extreme.inclination[1], gondola.extreme.inclination[1])
    lines = one_line(length=tram.extreme.length[0] / 2, inclination=(beyond + tram.extreme.inclination[1]) / 2)
    masks = preferred_masks(lines=lines, rules=rules)
    assert not any(masks[t].item(0) for t in GENERATABLE)


def test_each_plateau_of_equal_maxima_is_one_peak() -> None:
    """Regression: equal maxima made every cell of a lake or a flat summit a station.

    A flat summit, a sharp summit and the flat plain around them, beyond the radius of both, are three peaks.
    """
    grid = np.full((20, 30), 1000.0)
    grid[2:8, 2:10] = 1500.0  # a flat summit of 48 equal cells
    grid[14, 25] = 1400.0  # a sharp summit far from it
    peaks = local_maxima(grid=grid, radius=3)
    assert int(np.count_nonzero(peaks)) == 3
    assert int(np.count_nonzero(peaks[2:8, 2:10])) == 1
    assert peaks[14, 25]


def test_a_tail_probability_has_its_defining_share(rules: Rules) -> None:
    """At the median of a measure the two-sided tail probability is 1, at its p10 and p90 it is 0.2."""
    q = rules.commonness.lifts[LiftType.CHAIRLIFT][LiftMeasure.LENGTH]
    at = np.asarray([q.values[50], q.values[10], q.values[90]], dtype=np.float64)
    assert np.allclose(np.exp(log_two_sided(x=at, q=q)), [1.0, 0.2, 0.2], atol=0.02)


def test_the_common_stretch_separation_needs_no_angle() -> None:
    """Parallel lines keep their gap, a slanted pair its mean, a perpendicular pair a wide one, a disjoint pair none."""
    a0, a1 = np.asarray([0.0, 0.0]), np.asarray([1000.0, 0.0])
    b0 = np.asarray([[0.0, 100.0], [0.0, 50.0], [2000.0, 0.0], [500.0, 100.0]])
    b1 = np.asarray([[1000.0, 100.0], [1000.0, 150.0], [3000.0, 0.0], [500.0, 900.0]])
    sep, same = common_stretch_separation(a0=a0, a1=a1, b0=b0, b1=b1)
    assert np.isclose(sep.item(0), 100.0)
    assert 95.0 < sep.item(1) < 105.0
    assert np.isinf(sep.item(2))
    assert sep.item(3) > 250.0
    assert same.tolist() == [True, True, True, False]
    # Regression: two lifts of a zigzag that only touch at their shared station measured a separation of 0.
    touch, _ = common_stretch_separation(a0=a0, a1=a1, b0=np.asarray([[1900.0, 450.0]]), b1=np.asarray([[1000.0, 0.0]]))
    assert np.isinf(touch.item(0))


def test_the_mix_quantile_holds_for_any_number_of_lifts(rules: Rules) -> None:
    """Regression: the binomial coefficients of many lifts overflowed a float, so the mix raised past about 1000."""
    for t in GENERATABLE:
        counts = [mix_most(rules=rules, lift_type=t, n=n) for n in (0, 1, 10, 100, 5000)]
        assert counts[0] == 0
        assert all(0 <= c <= n for c, n in zip(counts, (0, 1, 10, 100, 5000), strict=True))
        assert counts == sorted(counts)


def test_a_type_further_above_its_learned_share_ranks_lower_and_is_never_refused(rules: Rules) -> None:
    """Owner rule: the type mix ranks and never gates; it replaced a cap at the binomial p99 room.

    The commonness of the mix with one more lift of a type is 1 while the type stays at its share and falls with every
    further lift of it, however many there are, and never reaches 0.
    """
    for t in GENERATABLE:
        logs = [log_mix(rules=rules, lift_type=t, counts={u: k * (u == t) for u in GENERATABLE}) for k in range(40)]
        assert logs[0] <= 0.0
        assert all(b < a for a, b in itertools.pairwise(logs[2:]))
        assert all(math.isfinite(x) for x in logs)
    below = {LiftType.CHAIRLIFT: 10, LiftType.GONDOLA: 3, LiftType.AERIAL_TRAM: 7}  # both below their shares of 20
    assert all(log_mix(rules=rules, lift_type=t, counts=below) >= 0.0 for t in (LiftType.CHAIRLIFT, LiftType.GONDOLA))


def test_a_tail_joins_the_interior_and_only_falls_where_percentiles_tie() -> None:
    """Regression: a tail started at the fixed extreme mass, so tied top percentiles made S rise beyond p99.

    With p99 == p100 the interior leaves half a percent at p99, and the tail starts there; a degenerate table without
    a spread from p95 to p99 has nothing beyond p99.
    """
    values = [float(k) for k in range(99)] + [99.0, 99.0]
    q = Quantiles(values=tuple(values))
    x = np.linspace(90.0, 140.0, 501)
    upper = log_upper(x=x, q=q)
    assert bool(np.all(np.diff(upper) <= 0.0))
    assert math.isclose(math.exp(log_upper(x=np.asarray([99.0 + 1e-9]), q=q).item(0)), 0.005, rel_tol=1e-6)
    lower = log_lower(x=-x + 99.0, q=Quantiles(values=tuple(99.0 - v for v in reversed(values))))
    assert bool(np.all(np.diff(lower) <= 0.0))
    flat = Quantiles(values=tuple([float(k) for k in range(95)] + [95.0] * 6))
    assert np.isneginf(log_upper(x=np.asarray([96.0]), q=flat).item(0))


def test_a_proposed_gondola_becomes_a_3s_lift_only_where_its_line_fits_the_3s_lifts_own_ranges_strictly_better(
    rules: Rules,
) -> None:
    """Owner rule: a proposed gondola takes a type its final line fits strictly better, else it stays a gondola.

    Fit is fewer warnings and then fewer notes of a lift's details; no other planned type is ever retyped. The lines are
    read off the learned ranges, so the test holds for every learning run.
    """
    gondola, three_s = rules.lifts[LiftType.GONDOLA], rules.lifts[LiftType.THREE_S]
    typical = (0.5 * sum(gondola.length), 0.5 * sum(gondola.vertical))
    assert final_type(line=typical, planned=LiftType.GONDOLA, rules=rules) == LiftType.GONDOLA
    # Beyond the gondola's longest real lifts but within the 3S lift's, rising a 3S lift's middle vertical.
    assert three_s.extreme.length[1] > gondola.extreme.length[1]
    length = 0.5 * (gondola.extreme.length[1] + three_s.extreme.length[1])
    rise = 0.5 * sum(three_s.vertical)
    assert three_s.extreme.inclination[0] <= 100.0 * rise / length <= three_s.extreme.inclination[1]
    assert final_type(line=(length, rise), planned=LiftType.GONDOLA, rules=rules) == LiftType.THREE_S
    assert all(PLANNED_AS[t] == t for t in (LiftType.CHAIRLIFT, LiftType.AERIAL_TRAM, LiftType.SURFACE_LIFT))
    assert final_type(line=(length, rise), planned=LiftType.CHAIRLIFT, rules=rules) == LiftType.CHAIRLIFT
