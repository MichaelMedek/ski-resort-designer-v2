# Copyright (c) 2026 Michael Medek
"""Every real resort of the learning, validation and connect sets passes the connectivity test of its resort summary."""

import json
import operator
import sys

import pytest
from backtest import session_for
from conftest import decoded
from sets import ROOT, area, area_json, area_window, full_area, index, learning_set, validation_set

from skicore.api import Session
from skicore.geo import F64, pair_distance
from skicore.loading import lift_stations
from skicore.passes import needed_by_lifts, pass_nodes

# The connectivity test (owner rule): a resort passes where at least the first share of its slopes and lifts, as its
# resort summary lists them, are not Disconnected, and at least the second share are neither Disconnected nor Dead ends.
CONNECTED_SHARE = 0.95
REACHED_SHARE = 0.85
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


def connectivity(*, s: Session) -> tuple[float, float]:
    """The shares of a loaded resort's slopes and lifts that are not Disconnected, and neither that nor Dead ends.

    Both are read from the resort summary of the state message, the app's own lists.
    """
    summary = decoded(text=json.dumps(s.state()), where="state")["summary"]
    whole = summary["whole"]
    n = whole["n_slopes"].num + whole["n_lifts"].num
    loose = [core["loose"] for core in summary["cores"]]
    gone, dead = (sum(len(lo[key]["objects"]) for lo in loose) for key in ("disconnected", "dead_ends"))
    return (n - gone) / n, (n - gone - dead) / n


@pytest.mark.slow
@pytest.mark.timeout(3600)
# Regression (Villars): a station plan beyond a short candidate span overflowed cosh in the pylon cover verdict; loading
# every set resort raises no floating-point warning.
@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_every_set_resort_passes_the_connectivity_test(rules_text: str) -> None:
    """Owner rule: every resort of the sets, Ischgl and Flumserberg among them, passes the connectivity test.

    At least the connected share of its slopes and lifts are not Disconnected and at least the reached share neither
    Disconnected nor Dead ends, both as its resort summary lists them; each failing resort is printed with both shares.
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
        left = pass_nodes(model=s.model, among=frozenset(s.model.nodes))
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
