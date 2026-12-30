# Copyright (c) 2026 Michael Medek
"""Where two lift lines cross, the one whose rope runs higher there carries its carriers over the other's rope.

Owner rule: it keeps its type's clearance above the other's rope and carriers beyond its boxes, with none of its pylons
in the other's lane, and the lift it passes over is laid out first; where no layout reaches that clearance it passes as
high over the other as its tallest pylons allow, and a crossing no layout passes over never stops a design loading.
"""

import numpy as np
from backtest import session_for
from sets import area, area_json, area_window

from skicore.constants import (
    CARRIER_HANG_M,
    DEM_CELL_ARCSEC,
    DEM_TIE_X_ARCSEC,
    DEM_TIE_Y_ARCSEC,
    LIFT_PARAMS,
    STATION_PLAN,
)
from skicore.derive import LiftInfo, Loaded, derive, new_cache
from skicore.geo import F64, LocalFrame, cross2, frame_for, line_shares
from skicore.kinds import LiftType
from skicore.lifts import LiftGeometry, cable_heights
from skicore.model import Builder, Lift, empty_model
from skicore.progress import Recorder
from skicore.rules import Rules
from skicore.terrain import DemRect, DemWindow, elevation

ROW0, COL0, CELLS = 5000, 10000, 60
GRADE = 0.25  # how far the constructed plane rises per metre north
ISCHGL = "af-pin26"
# A lift from its bottom to its top station at local points on the plane, m, and its type.
Line = tuple[tuple[float, float], tuple[float, float], LiftType]
CHAIR: Line = ((0.0, -600.0), (0.0, 600.0), LiftType.CHAIRLIFT)
GONDOLA: Line = ((-600.0, -600.0), (600.0, 600.0), LiftType.GONDOLA)


def _plane() -> tuple[DemWindow, LocalFrame]:
    """A plane rising evenly to the north, and a frame at its centre."""
    lon = (DEM_TIE_X_ARCSEC + DEM_CELL_ARCSEC * (COL0 + np.arange(CELLS) + 0.5)) / 3600.0
    lat = (DEM_TIE_Y_ARCSEC - DEM_CELL_ARCSEC * (ROW0 + np.arange(CELLS) + 0.5)) / 3600.0
    frame = LocalFrame(lon0=float(lon.mean()), lat0=float(lat.mean()))
    north = frame.xy_of(lonlat=np.column_stack((np.full(CELLS, lon.mean()), lat)))[:, 1]
    values = np.tile((2000.0 + GRADE * north)[:, None], (1, CELLS)).astype(np.float32)
    return DemWindow(rects=(DemRect(values=values, row0=ROW0, col0=COL0),)), frame


def _derived(*, lines: dict[str, Line], rules: Rules) -> dict[str, LiftInfo]:
    """Lifts placed between local points on the plane, derived as one design, by name."""
    window, frame = _plane()
    b = Builder.of(model=empty_model(alpinfans_version="test"))
    ids: dict[str, str] = {}
    for name, (bottom, top, lift_type) in lines.items():
        ends = frame.lonlat_of(xy=np.asarray([bottom, top]))
        z = elevation(window=window, lon=ends[:, 0], lat=ends[:, 1])
        nodes = [b.new_node(lon=float(ends[k, 0]), lat=float(ends[k, 1]), z=float(z[k])) for k in (0, 1)]
        ids[name] = b.new_lift_id()
        b.lifts[ids[name]] = Lift(
            id=ids[name],
            name=name,
            placeholder=False,
            sources=(),
            lift_type=lift_type,
            bottom=nodes[0],
            top=nodes[1],
            capacity=None,
            persons=None,
            rides_down=False,
        )
    der = derive(
        model=b.done(),
        loaded=Loaded(window=window, homes={}),
        rules=rules,
        cache=new_cache(),
        progress=Recorder(events=[]),
    )
    return {name: der.lifts[lift_id] for name, lift_id in ids.items()}


def _axes(*, upper: LiftGeometry, lower: LiftGeometry) -> tuple[F64, F64, F64, F64]:
    """Both lines in the frame of their four stations: the crossing, each line's unit direction, and each length, m."""
    ends = np.vstack([upper.bottom[:2], upper.top[:2], lower.bottom[:2], lower.top[:2]])
    xy = frame_for(lonlat=ends).xy_of(lonlat=ends)
    r, w = xy[1] - xy[0], xy[3] - xy[2]
    t, _u = line_shares(p=xy[0], r=r, q=xy[2], w=w)
    return xy[0] + float(t) * r, r / np.hypot(*r), w / np.hypot(*w), np.asarray([xy[0], xy[2]])


def _parting(*, upper: LiftGeometry, lower: LiftGeometry) -> float:
    """How far the upper rope stands above the lower rope wherever the upper lane covers the lower lane, the least, m.

    Each lane is its line widened by its station plan's half width; every point of the upper lane over the lower lane
    is sampled, the upper rope's height at its place along the upper line against the lower rope's along the lower.
    """
    crossing, u_up, u_low, starts = _axes(upper=upper, lower=lower)
    wu, wl = STATION_PLAN[upper.lift_type].half, STATION_PLAN[lower.lift_type].half
    sin = abs(float(cross2(u=u_up, v=u_low)))
    reach = (wl + wu) / sin
    a, t = np.meshgrid(np.linspace(-reach, reach, 801), np.linspace(-wu, wu, 41))
    points = crossing + a.ravel()[:, None] * u_up + t.ravel()[:, None] * np.asarray([-u_up[1], u_up[0]])
    off = (points - crossing) @ np.asarray([-u_low[1], u_low[0]])
    inside = np.abs(off) <= wl
    over = (points[inside] - starts[0]) @ u_up
    under = (points[inside] - starts[1]) @ u_low
    return float(np.min(cable_heights(geo=upper, at=over) - cable_heights(geo=lower, at=under)))


def _gap(*, upper: LiftGeometry, lower: LiftGeometry) -> float:
    """How far the upper rope stands above the lower rope right where the two lines cross, m."""
    crossing, u_up, u_low, starts = _axes(upper=upper, lower=lower)
    high = cable_heights(geo=upper, at=np.asarray([(crossing - starts[0]) @ u_up]))
    return float((high - cable_heights(geo=lower, at=np.asarray([(crossing - starts[1]) @ u_low]))).item(0))


def _pylons_in_lane(*, upper: LiftGeometry, lower: LiftGeometry) -> F64:
    """The upper lift's pylons standing inside the lower lift's lane, by their distance off the lower line, m."""
    crossing, u_up, u_low, starts = _axes(upper=upper, lower=lower)
    points = starts[0] + upper.pylon_s[:, None] * u_up
    off = np.abs((points - crossing) @ np.asarray([-u_low[1], u_low[0]]))
    # A pylon may stand at the lane's edge, never inside it.
    return np.asarray(off[off < STATION_PLAN[lower.lift_type].half - 1e-6])


def test_a_gondola_crossing_a_chairlift_carries_its_cabins_over_the_chairs_by_its_clearance(rules: Rules) -> None:
    """Owner rule: where two lift lines cross, the one whose rope runs higher there clears the other's by its clearance.

    Regression (owner, Ischgl): every lift was laid out over the terrain and the other lifts' stations alone, so two
    lifts crossing at their middles ran their ropes 7 m apart there and the gondola's cabins swung through the chairs.
    """
    alone = {**_derived(lines={"chair": CHAIR}, rules=rules), **_derived(lines={"gondola": GONDOLA}, rules=rules)}
    both = _derived(lines={"chair": CHAIR, "gondola": GONDOLA}, rules=rules)
    need = LIFT_PARAMS[LiftType.GONDOLA].clearance
    assert 0.0 < _gap(upper=alone["gondola"].geo, lower=alone["chair"].geo) < need
    assert _parting(upper=both["gondola"].geo, lower=both["chair"].geo) >= need - 1e-6
    assert _pylons_in_lane(upper=both["gondola"].geo, lower=both["chair"].geo).size == 0
    # The lift passed over keeps its own layout, which the one passing over clears, and both keep their clearance.
    chair = both["chair"].geo.solution
    own = alone["chair"].geo.solution
    assert chair is not None
    assert own is not None
    assert np.array_equal(chair.attach_z, own.attach_z)
    assert both["chair"].geo.strict
    assert both["gondola"].geo.strict


def test_two_surface_lifts_crossing_at_a_glancing_angle_load_each_with_its_own_layout(rules: Rules) -> None:
    """A crossing no layout passes over leaves the lift its layout without it; a design always loads (owner rule).

    Regression (Ski Arlberg's Maienseelift I and II): two T-bars mapped crossing at a glancing angle lie in each other's
    lane over a stretch longer than any surface lift span, so no pylon may stand there, and the search for the greatest
    clearance any layout keeps found none even below the whole relief, an unreachable error on load.
    """
    crossing = {
        "east": ((-5.0, -300.0), (5.0, 300.0), LiftType.SURFACE_LIFT),
        "west": ((5.0, -300.0), (-5.0, 300.0), LiftType.SURFACE_LIFT),
    }
    both = _derived(lines=crossing, rules=rules)
    for info in both.values():
        assert info.geo.solution is not None
        assert info.geo.strict
    assert abs(_parting(upper=both["east"].geo, lower=both["west"].geo)) < LIFT_PARAMS[LiftType.SURFACE_LIFT].clearance


def test_the_flimjochbahn_chairs_pass_over_the_hoellbodenbahn_rope_at_ischgl(rules_text: str) -> None:
    """Regression (owner, Ischgl): the Höllbodenbahn and Flimjochbahn chairs clipped through each other.

    Their ropes ran 1 m apart where the lines cross. The Flimjochbahn's runs higher there on its own layout, so it
    passes over, laid out after the Höllbodenbahn, which passes over the Idjochbahn by its clearance first; no
    chairlift layout of the tallest chairlift pylons keeps that clearance over the Höllbodenbahn as well, so the one
    keeping the most stands, its chairs above the Höllbodenbahn's rope, and none of its pylons in that lane.
    """
    a = area(area_id=ISCHGL)
    s = session_for(rules_text=rules_text, areas=[area_json(area_id=ISCHGL)], win=area_window(boxes=(a.bbox,)))
    lifts = {x.name: x.geo for x in s.der().lifts.values()}
    flim, hoell, idjoch = lifts["Flimjochbahn"], lifts["Höllbodenbahn"], lifts["Idjochbahn"]
    assert _parting(upper=hoell, lower=idjoch) >= LIFT_PARAMS[LiftType.CHAIRLIFT].clearance - 1e-6
    assert _parting(upper=flim, lower=hoell) > CARRIER_HANG_M[LiftType.CHAIRLIFT]
    assert _pylons_in_lane(upper=flim, lower=hoell).size == 0
    assert _pylons_in_lane(upper=hoell, lower=idjoch).size == 0
