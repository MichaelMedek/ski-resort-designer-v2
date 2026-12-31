# Copyright (c) 2026 Michael Medek
"""Every real resort of the learning, validation and connect sets passes the connectivity test of its resort summary."""

import json
import operator
import sys
from typing import assert_never

import numpy as np
import pytest
from backtest import session_for
from conftest import J, call, decoded
from sets import ROOT, area, area_json, area_window, full_area, index, learning_set, validation_set

from skicore.api import Session
from skicore.areas import base_id
from skicore.geo import F64, frame_for, pair_distance
from skicore.graph import scc_labels
from skicore.kinds import Reach
from skicore.lifts import long_enough
from skicore.loading import lift_stations
from skicore.passes import needed_by_lifts, pass_nodes

# The connectivity test (owner rule): a resort passes where at least the first share of its slope and lift length, by
# the lengths its resort summary lists, is not Disconnected, and at least the second share neither that nor Dead ends.
CONNECTED_SHARE = 0.90
REACHED_SHARE = 0.75
# The resorts the owner names, which are among the set resorts and pass like every other one.
NAMED: frozenset[str] = frozenset({"Ischgl/Samnaun \u2013 Silvretta Arena", "Flumserberg"})


def _set_resorts() -> list[tuple[str, str]]:
    """The id and name of every resort of the learning, validation and connect sets, once each."""
    cases = json.loads((ROOT / "scripts" / "connect_cases.json").read_text(encoding="utf-8"))["cases"]
    connect = {str(end[0]) for case in cases for end in case["ends"]}
    rows = {r.id: r.name for r in (*learning_set(), *validation_set())}
    rows |= {r.id: r.name for r in index() if r.name in connect}
    return sorted(rows.items(), key=operator.itemgetter(1))


def _loaded(*, rules_text: str, area_id: str) -> Session:
    """A session holding one resort loaded as the app loads it."""
    a = area(area_id=area_id)
    return session_for(rules_text=rules_text, areas=[area_json(area_id=area_id)], win=area_window(boxes=(a.bbox,)))


def _length(*, figures: J) -> float:
    """The slope and lift length a summary figure block holds, m."""
    return float(figures["total_slope_length"].num + figures["total_lift_length"].num)


def connectivity(*, s: Session) -> tuple[float, float]:
    """The shares of a loaded resort's slope and lift length that are not Disconnected, and neither that nor Dead ends.

    Both are read from the resort summary of the state message, the app's own lists and their lengths, the measure the
    island rule judges a resort's parts by.
    """
    summary = decoded(text=json.dumps(s.state()), where="state")["summary"]
    total = _length(figures=summary["whole"])
    loose = [core["loose"] for core in summary["cores"]]
    gone, dead = (sum(_length(figures=lo[key]) for lo in loose) for key in ("disconnected", "dead_ends"))
    return (total - gone) / total, (total - gone - dead) / total


@pytest.mark.slow
@pytest.mark.timeout(3600)
# Regression (Villars): a station plan beyond a short candidate span overflowed cosh in the pylon cover verdict; loading
# every set resort raises no floating-point warning.
@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_every_set_resort_passes_the_connectivity_test(rules_text: str) -> None:
    """Owner rule: every resort of the sets, Ischgl and Flumserberg among them, passes the connectivity test.

    At least the connected share of its slope and lift length is not Disconnected and at least the reached share neither
    Disconnected nor Dead ends, both by the lengths its resort summary lists; each failing resort is printed with both.
    Its nodes stand only where they matter: a pass-through node, where just one slope piece arrives and one leaves, is
    left only where its walks give two lifts the only way between them, or where joining its pieces would lead a slope
    back to a node of its own (4 Vallées' Tacoin and Tête de la Payanne runs close a level loop between two nodes).
    """
    failing: dict[str, tuple[float, float]] = {}
    passes: list[tuple[str, str]] = []
    resorts = _set_resorts()
    for area_id, name in resorts:
        s = _loaded(rules_text=rules_text, area_id=area_id)
        connected, reached = connectivity(s=s)
        if connected < CONNECTED_SHARE or reached < REACHED_SHARE:
            failing[name] = (connected, reached)
        elif connected >= CONNECTED_SHARE and reached >= REACHED_SHARE:
            pass  # the resort passes
        else:
            msg = "unreachable: a resort passes the connectivity test or not"
            raise ValueError(msg)
        left = pass_nodes(model=s.model, among=frozenset(s.model.nodes), link_m=s.rules.hubs.link_m)
        needed = needed_by_lifts(graph=s.der().graph, nodes=left)
        passes += [(name, n) for n in sorted(set(left) - needed) if not _closes_loop(s=s, node=n)]
    for name, (connected, reached) in sorted(failing.items()):
        sys.stdout.write(f"fails connectivity: {name}: not disconnected {connected:.1%}, reached {reached:.1%}\n")
    assert {name for _, name in resorts} >= NAMED
    assert not failing, failing
    assert not passes, passes


def _closes_loop(*, s: Session, node: str) -> bool:
    """Whether a slope leaving a node leads back to a node of a slope arriving there, ending where it began."""
    arriving = [x for x in s.model.slopes.values() if x.nodes[-1] == node]
    leaving = [x for x in s.model.slopes.values() if x.nodes[0] == node]
    return any(set(b.nodes[1:]) & set(a.nodes) for a in arriving for b in leaving)


# Level real lifts mapped against the lower-first order: the Obertor connector of Lenzerheide's two valley sides and
# Alta Badia's Pradüc connector at La Crusc.
LEVEL_LIFTS = (
    ("4ae9b0cba5454d6f0921bf413c33a267f1d63cca", "Obertor"),
    ("04d84a3789b94eba19ce3c951fece8117d931c03", "Pradüc"),
)


def _closer(*, at: F64, than: F64, to: F64) -> bool:
    """Whether the point `at` lies closer to `to` than to `than`, each given by its lon and lat first."""
    near, far = (pair_distance(a=at[None, :2], b=p[None, :2]).item(0) for p in (to, than))
    return near < far


@pytest.mark.parametrize(("area_id", "lift_name"), LEVEL_LIFTS)
def test_a_level_real_lift_runs_the_way_it_is_mapped(rules_text: str, area_id: str, lift_name: str) -> None:
    """Regression: a real lift whose stations lie within the height noise keeps its mapped direction.

    Both were turned lower-first against the mapper by a fraction of a metre of terrain; the model's bottom and the
    built lift's bottom are the mapped first station.
    """
    s = _loaded(rules_text=rules_text, area_id=area_id)
    lid, lift = next((k, x) for k, x in s.model.lifts.items() if x.name == lift_name)
    mapped = lift_stations(lift=next(x for x in full_area(area_id=area_id).lifts if x.name == lift_name))
    bottom, top = s.model.nodes[lift.bottom], s.model.nodes[lift.top]
    assert abs(bottom.z - top.z) <= s.rules.hubs.level_eps_m
    assert _closer(at=bottom.lonlat, than=mapped[1], to=mapped[0])
    assert _closer(at=s.der().lifts[lid].geo.bottom, than=top.lonlat, to=bottom.lonlat)


# Lifts the import left in separate circuits (owner diagnoses), each pair now ridden in one strong component.
JOINED_CIRCUITS = (
    ("Artesina", "Trucca Turra", "Mirafiori"),  # a run ending at a valley station walks into the next one's
    ("Parsenn", "Parsenn Rapid", "Schwarzseealp"),  # a run ending at Weissfluhjoch walks up into its station
    ("Folgarida-Marilleva", "Pinzolo Campiglio express III", "Spinale Express"),  # a top beside 5 Laghi
    ("Monterosa Ski", "Champoluc - Crest", "Bettaforca"),  # Champoluc joins the main area both ways
)


def _area_named(*, name: str) -> str:
    return max((r for r in index() if r.name == name), key=lambda r: r.km).id


@pytest.mark.parametrize(("name", "first", "second"), JOINED_CIRCUITS)
def test_the_import_joins_a_real_resorts_lift_circuits_both_ways(
    *, rules_text: str, name: str, first: str, second: str
) -> None:
    """Regression (owner): a run end beside a station, a top no run reached and a valley station inside a lift line.

    Owner rules: the second walk pass leaves a real run's end and enters a station where a real run starts; a real
    station at which no run ends gets a node on the nearest real run; a lift line through a valley is two lifts.
    """
    s = _loaded(rules_text=rules_text, area_id=_area_named(name=name))
    graph = s.der().graph
    label = scc_labels(graph=graph)
    lifts = [x for x in s.model.lifts.values() if x.name in {first, second}]
    assert {x.name for x in lifts} == {first, second}
    assert len({int(label[graph.index(node_id=n)]) for x in lifts for n in (x.bottom, x.top)}) == 1


def test_livignos_unclassified_upper_stambecco_continues_its_red_piste(rules_text: str) -> None:
    """Regression (owner, Livigno): the unclassified top of Stambecco was left out, its red piste a dead end.

    Owner rule (import): an unclassified piece that continues an imported graded piste of its name shares its node and
    takes the terrain's class.
    """
    s = _loaded(rules_text=rules_text, area_id=_area_named(name="Livigno"))
    upper = [x for x in s.model.slopes.values() if any(src.id.startswith("670ea5f75d") for src in x.sources)]
    red = [x for x in s.model.slopes.values() if any(src.id.startswith("238dab6718") for src in x.sources)]
    assert upper
    assert red
    assert set(upper[0].nodes) & set(red[0].nodes)


ZERMATT = "Zermatt - Breuil-Cervinia, Breuil-Cervinia Ski Paradise"
TRE_CIME = "3 Zinnen Dolomites (Dobbiaco - San Candido - Braies - Sesto - Alta Pusteria)"
# The lifts whose stations stand on the Klein Matterhorn and Plateau Rosa glacier top, with the slopes starting there.
GLACIER_TOP = (
    "Trockener Steg - Klein Matterhorn Glacier Ride",
    "Matterhorn Glacier Ride II",
    "Trockener Steg - Matterhorn glacier paradise",
)
GLACIER_SLOPES = ("Gobba di Rollin", "Matterhorn Glacier Paradise")


@pytest.mark.parametrize(
    ("name", "lift_name", "parts"),
    [
        (ZERMATT, "Matterhorn Glacier Ride II", 1),
        (ZERMATT, "Matterhorn Express 1", 1),
        ("Monterosa Ski", "Lago Ciarcerio - Belvedere", 2),
        ("Serfaus Fiss Ladis", "Sonnenbahn Ladis-Fiss", 2),
        (TRE_CIME, "Stiergarten - Orto del Toro, Stiergarten, Orto del Toro", 2),
        ("Les Deux Alpes", "Dôme Express", 1),
    ],
)
def test_a_lift_is_split_only_at_a_valley_station_a_run_ends_at(
    *, rules_text: str, name: str, lift_name: str, parts: int
) -> None:
    """Regression (owner, Zermatt): Matterhorn Glacier Ride II, whose line only dips across the glacier, was split.

    Owner rule (data contracts): only a chairlift or gondola gets a mid station, where a real run of its resort ends or
    starts and both sections hold their shares (Lago Ciarcerio, Stiergarten); a line that only dips stays one lift, and
    so does every tram and funicular (Les Deux Alpes' Dôme Express). Each mapped feature of the name is judged on its
    own, by its source, and one shorter than its type's minimum is never imported (the Dôme Express' short piece).
    """
    area_id = _area_named(name=name)
    s = _loaded(rules_text=rules_text, area_id=area_id)
    mapped = [x for x in full_area(area_id=area_id).lifts if x.name == lift_name]
    real = [x for x in mapped if long_enough(lift_type=x.lift_type, stations=lift_stations(lift=x))]
    assert real
    for x in mapped:
        n = len([y for y in s.model.lifts.values() if [base_id(source_id=z.id) for z in y.sources] == [x.source_id]])
        assert n == parts * int(x in real), (x.source_id, n)


def test_every_lift_on_the_klein_matterhorn_top_reaches_its_slope_starts_both_ways(rules_text: str) -> None:
    """Regression (owner, Zermatt): from the Klein Matterhorn lifts no route led to the glacier's slope starts.

    The Glacier Ride II station node sits at the median of two lifts' stations, 111 m from the Plateau Breithorn bottom,
    while its own mapped station stands within the link distance; the transfer up to it is measured there. Plateau
    Breithorn is then no One-way trip.
    """
    s = _loaded(rules_text=rules_text, area_id=_area_named(name=ZERMATT))
    graph = s.der().graph
    label = scc_labels(graph=graph)
    tops = [x.top for x in s.model.lifts.values() if x.name in GLACIER_TOP]
    starts = [x.nodes[0] for x in s.model.slopes.values() if x.name in GLACIER_SLOPES]
    assert len(tops) == len(GLACIER_TOP)
    assert len(starts) >= len(GLACIER_SLOPES)
    assert len({int(label[graph.index(node_id=n)]) for n in tops + starts}) == 1
    breithorn = [k for k, x in s.model.lifts.items() if x.name == "Plateau Breithorn"]
    assert [s.der().lifts[k].reach for k in breithorn] == [Reach.CORE]


def test_soeldens_seiterjoechl_keeps_its_mapped_bottom(rules_text: str) -> None:
    """Owner rule (data contracts): a station stays where its move would take more than the section share of its lift.

    The Seiterjöchl's slope passes a third of the way up its line, so its bottom stands where it is mapped.
    """
    s = _loaded(rules_text=rules_text, area_id=_area_named(name="Sölden"))
    (lift,) = [x for x in s.model.lifts.values() if x.name == "Seiterjöchl"]
    bottom = s.model.nodes[lift.bottom].lonlat
    assert pair_distance(a=bottom[None, :], b=lift.sources[0].line[:1]).item(0) <= s.rules.hubs.merge_m


def test_the_sonnbergbahn_runs_straight_through_its_slight_bend(rules_text: str) -> None:
    """Owner rule (data contracts): an angle station needs a bend beyond the merge distance with a run start or end.

    Hochkönig's Sonnbergbahn bends a few metres off its straight line, where no run starts or ends: it is one lift.
    """
    s = _loaded(rules_text=rules_text, area_id=_area_named(name="Hochkönig"))
    assert len([x for x in s.model.lifts.values() if x.name == "Sonnbergbahn"]) == 1


WILDKOGEL = "df2bd5abc7c60af896261373af4d7b9d6085e5bf"


@pytest.mark.slow
def test_wildkogels_talabfahrt_bramberg_is_judged_by_its_longest_stretch(rules_text: str) -> None:
    """Regression (owner, Wildkogel): the run feeding the Smaragdbahn I through a branch was a One-way trip.

    Talabfahrt Bramberg runs over 5 km from the top, feeds the Smaragdbahn I through the Weichseldorf Run, and runs on
    a short tail to a village end that no walk joins back. Owner rule: a slope is Disconnected or a One-way trip
    exactly where its longest stretch between two of its nodes is, so the tail leaves it without a warning.
    """
    s = _loaded(rules_text=rules_text, area_id=WILDKOGEL)
    d = s.der()
    run = max((k for k, x in d.slopes.items() if x.name == "Talabfahrt Bramberg"), key=lambda k: d.slopes[k].m.length)
    nodes = s.model.slopes[run].nodes
    label = scc_labels(graph=d.graph)
    assert label[d.graph.index(node_id=nodes[-1])] != label[d.graph.index(node_id=nodes[0])]  # its tail is a dead end
    assert d.slopes[run].reach == Reach.CORE


@pytest.mark.parametrize(("name", "source"), [("Crans-Montana", "deb6bd46a0"), (TRE_CIME, "58b99295b3")])
def test_a_freeride_route_or_childrens_lift_that_joins_its_resort_is_imported(
    *, rules_text: str, name: str, source: str
) -> None:
    """Regression (owner): Crans-Montana's Les Bosses and the Kreuzberg carpet at 3 Zinnen each make their runs whole.

    Owner rule (import): a freeride route or a children's lift joins where it takes slopes and lifts at least as long
    as itself out of Disconnected and Dead ends, judged alone against the resort without any of them.
    """
    s = _loaded(rules_text=rules_text, area_id=_area_named(name=name))
    joined = [x.source_id for a in s.areas.values() for x in a.joining_runs]
    joined += [x.source_id for a in s.areas.values() for x in a.joining_lifts]
    assert any(x.startswith(source) for x in joined)
    sources = [src.id for x in s.model.slopes.values() for src in x.sources]
    sources += [src.id for x in s.model.lifts.values() for src in x.sources]
    assert any(k.startswith(source) for k in sources)


@pytest.mark.slow
@pytest.mark.timeout(3600)
def test_every_courchevel_node_dropped_onto_its_nearest_node_merges_or_is_refused_and_never_crashes(
    rules_text: str,
) -> None:
    """Regression (owner, Courchevel): a node dropped beside another merges with it, and two kinds crashed.

    The landing after the merge moved a slope's end where its next node stood, a segment of no length, and a merge whose
    kept node had every segment left behind fused the nodes into one that had gone. Every drop onto a node within the
    merge distance now applies or is refused, and an undo takes back each that applies.
    """
    rid = next(r.id for r in index() if r.name == "Courchevel")
    s = session_for(
        rules_text=rules_text, areas=[area_json(area_id=rid)], win=area_window(boxes=(area(area_id=rid).bbox,))
    )
    m = s.model
    ids = sorted(m.nodes)
    xy = frame_for(lonlat=np.asarray([m.nodes[n].lonlat for n in ids])).xy_of(
        lonlat=np.asarray([m.nodes[n].lonlat for n in ids])
    )
    gap = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1])
    np.fill_diagonal(gap, np.inf)
    nearest = gap.argmin(axis=1).tolist()
    near = [(ids[i], ids[j]) for i, j in enumerate(nearest) if gap[i, j] <= s.rules.hubs.merge_m]
    assert near, "Courchevel has nodes within the merge distance of each other"
    for node, onto in near:
        out = call(session=s, method="move_node", args={"node_id": node, "to": m.nodes[onto].lonlat.tolist()}, buf=None)
        assert out.keys() & {"state", "refused"}, out.value
        applied = "state" in out
        if applied:
            assert "state" in call(session=s, method="undo", args={}, buf=None)
        elif not applied:
            pass  # a drop the design cannot take is refused and changes nothing
        else:
            assert_never(applied)
