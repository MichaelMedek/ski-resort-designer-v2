# Copyright (c) 2026 Michael Medek
"""Every real resort of the learning, validation and connect sets loads as one network a skier crosses lift to lift."""

import json
import operator
from collections import Counter

import pytest
from backtest import session_for
from sets import ROOT, area, area_json, area_window, full_area, index, learning_set, validation_set

from skicore.api import Session
from skicore.geo import F64, pair_distance
from skicore.graph import core_labels
from skicore.loading import lift_stations
from skicore.passes import needed_by_lifts, pass_nodes

ZINNEN = "3 Zinnen Dolomites (Dobbiaco - San Candido - Braies - Sesto - Alta Pusteria)"
VALLEES = "4 Vallées \u2013 Verbier/La Tzoumaz/Nendaz/Veysonnaz/Thyon"
LIVIGNO = "Livigno"
PORTES = "Les Portes du Soleil"
MOTTOLINO = (
    "Easy Lift (6)",
    "Monte Sponda (5)",
    "Mottolino Gondola (3)",
    "Planon Skilift (2)",
    "Teola Pianoni Bassi (1)",
    "Trepalle (8)",
    "Valfin Monte della Neve (4)",
    "Yepi Lift (7)",
)
# Les Gets and Morzine's Pléney side; its "Stade" shares its name with a lift of Châtel's Linga and stays out.
GETS_MORZINE = (
    "Atray",
    "Belvédère",
    "Bouchet",
    "Boule de Gomme",
    "Chamossière Express",
    "Charniaz Express",
    "Chavannes",
    "Chavannes Express",
    "Chéry Nord",
    "Croix",
    "Crusaz",
    "Folliets du Golf",
    "Fys",
    "Grand Cry",
    "La Pointe",
    "Mas Verjus",
    "Mont Chéry",
    "Mouille au Roy",
    "Mouilles",
    "Nabor",
    "Nauchets Express",
    "Nyon",
    "Perrières Express",
    "Pléney",
    "Pointe Chery Express",
    "Pointe de Nyon",
    "Poireaux 1",
    "Poireaux 2",
    "Pré Favre",
    "Ranfoilly Express",
    "Raverettes",
    "Rosta",
    "Troncs Express",
    "Turche",
    "Tête des Crêts",
    "Têtes",
    "Vieux Chêne",
)
# The (resort, lift) pairs of the sets that skiers reach only by other transport, each with the real fact justifying it.
BY_OTHER_TRANSPORT: frozenset[tuple[str, str]] = frozenset(
    [
        # Skiers ride up to the Kreuzbergpass on the SALTO 610 ski bus: https://www.openstreetmap.org/relation/20032386
        (ZINNEN, "Kreuzberg"),
        # Verbier's Moulins lift stands in the village on its ski buses: https://www.openstreetmap.org/relation/2165537
        (VALLEES, "Moulins"),
        # Livigno's Mottolino side meets Carosello by the Skilink bus: https://www.openstreetmap.org/relation/16859088
        *((LIVIGNO, lift) for lift in MOTTOLINO),
        # Pléney and Super-Morzine meet across Morzine by its shuttle: https://www.openstreetmap.org/relation/9629471
        *((PORTES, lift) for lift in GETS_MORZINE),
    ]
)
# The pairs whose real access the data does not map, each with the fact (owner decision).
UNMAPPED_ACCESS: frozenset[tuple[str, str]] = frozenset(
    [
        # Skiers board the Seiterjöchl T-bar at an entrance halfway along its line; no run reaches its valley station.
        ("Sölden", "Seiterjöchl"),
    ]
)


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


def _lifts_apart(*, s: Session) -> list[str]:
    """The names of the lifts of a loaded resort outside the core area holding the most lifts."""
    graph = s.der().graph
    labels, _ = core_labels(graph=graph, model=s.model)
    ends = {
        k: (int(labels[graph.index(node_id=x.bottom)]), int(labels[graph.index(node_id=x.top)]))
        for k, x in s.model.lifts.items()
    }
    per = Counter(b for b, t in ends.values() if b == t)
    main = per.most_common(1)[0][0]
    return sorted(str(s.model.lifts[k].name) for k, (b, t) in ends.items() if not b == t == main)


@pytest.mark.slow
@pytest.mark.timeout(3600)
# Regression (Villars): a station plan beyond a short candidate span overflowed cosh in the pylon cover verdict; loading
# every set resort raises no floating-point warning.
@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_every_set_resort_is_one_network_of_all_its_lifts(rules_text: str) -> None:
    """Owner rule: a real resort is one network in which every lift reaches every other, as on site.

    Its nodes stand only where they matter: a pass-through node, where just one slope piece arrives and one leaves, is
    left only where its walks give two lifts the only way between them.
    """
    apart: list[tuple[str, str]] = []
    passes: list[tuple[str, str]] = []
    for area_id, name in _set_resorts():
        s = _loaded(rules_text=rules_text, area_id=area_id)
        apart += [(name, x) for x in _lifts_apart(s=s) if (name, x) not in BY_OTHER_TRANSPORT | UNMAPPED_ACCESS]
        left = pass_nodes(model=s.model, among=frozenset(s.model.nodes))
        passes += [(name, n) for n in sorted(set(left) - needed_by_lifts(graph=s.der().graph, nodes=left))]
    assert not apart, apart
    assert not passes, passes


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
