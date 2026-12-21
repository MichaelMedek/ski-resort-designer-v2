# Copyright (c) 2026 Michael Medek
"""Connectivity of the data against reality (laptop only), written to output/hub_audit.txt.

Per validation resort: the core share and every end outside the core, classified. Per named resort: the resort loaded
exactly as the app loads it, with every slope outside the core and the walks of its two ends.

    python scripts/hub_audit.py                    # every validation resort
    python scripts/hub_audit.py af-pin26 ...       # named resorts as the app loads them
"""

import sys
from collections import Counter
from dataclasses import dataclass
from typing import assert_never

import numpy as np
from backtest import session_for, window_for
from sets import HF_DIR, OUTPUT, ROOT, IndexRow, area, area_json, report, validation_set

from skicore.api import Session
from skicore.constants import EXTENSION_MARGIN_DEG, WINDOW_MARGIN_DEG
from skicore.geo import F64
from skicore.graph import EdgeKind, SkiGraph, core, scc_labels
from skicore.jsonvalue import Json, json_arr, json_nums, json_obj, json_rows, json_str, load_json
from skicore.terrain import Bounds, DemWindow
from skicore.terrain_file import cache_path, read_window

Box = tuple[float, float, float, float]


def _segments_meet_box(*, line: F64, box: Box) -> bool:
    """Whether any segment of a lon/lat line meets the box (Liang-Barsky clipping, vectorised over the segments)."""
    a, b = line[:-1], line[1:]
    lo = np.asarray(box[:2])
    hi = np.asarray(box[2:])
    d = b - a
    with np.errstate(divide="ignore", invalid="ignore"):  # an axis-parallel segment has no crossing on that axis
        t1, t2 = (lo - a) / d, (hi - a) / d
    inside_axis = (a >= lo) & (a <= hi)
    enter = np.where(d == 0, np.where(inside_axis, 0.0, np.inf), np.minimum(t1, t2))
    leave = np.where(d == 0, np.where(inside_axis, 1.0, -np.inf), np.maximum(t1, t2))
    first = np.maximum(np.amax(enter, axis=1), 0.0)
    last = np.minimum(np.amin(leave, axis=1), 1.0)
    return bool(np.any(first <= last))


def _lines(*, feature: Json) -> list[F64]:
    geometry = json_obj(value=json_obj(value=feature, where="feature")["geometry"], where="geometry")
    kind = json_str(value=geometry["type"], where="geometry type")
    coords = geometry["coordinates"]
    if kind == "LineString":
        return [np.asarray(json_rows(value=coords, where="coordinates"), dtype=np.float64)]
    elif kind == "MultiLineString":
        return [
            np.asarray(json_rows(value=p, where="part"), dtype=np.float64)
            for p in json_arr(value=coords, where="parts")
        ]
    else:
        msg = f"unreachable: geometry {kind}"
        raise ValueError(msg)


@dataclass(frozen=True)
class AppLoad:
    """One resort as the app loads it: its area, the clipped unassigned cells it touches, and the terrain window."""

    areas: list[Json]
    window: DemWindow


def app_load(*, area_id: str) -> AppLoad:
    """The area plus every unassigned cell its box touches, each cell clipped to the features with a segment inside the
    area box plus the window margin, on the window of that padded box and the kept features plus the extension margin.

    Args:
        area_id: The alpinfans area id.

    Returns:
        The load.
    """
    doc = json_obj(value=area_json(area_id=area_id), where=area_id)
    w, s, e, n = json_nums(value=doc["bbox"], where="bbox")
    pad: Box = (w - WINDOW_MARGIN_DEG, s - WINDOW_MARGIN_DEG, e + WINDOW_MARGIN_DEG, n + WINDOW_MARGIN_DEG)
    areas: list[Json] = [doc]
    kept: list[F64] = []
    for row in json_arr(value=load_json(text=(HF_DIR / "unassigned.json").read_text()), where="unassigned.json"):
        cell_id = json_str(value=json_arr(value=row, where="cell")[0], where="cell id")
        cw, cs, ce, cn = json_nums(value=json_arr(value=row, where="cell")[1], where="cell box")
        if cw <= e and ce >= w and cs <= n and cn >= s:
            cell = json_obj(
                value=load_json(text=(HF_DIR / "unassigned" / f"{cell_id}.geojson").read_text()), where=cell_id
            )
            features = [
                f
                for f in json_arr(value=cell["features"], where="features")
                if any(_segments_meet_box(line=ln, box=pad) for ln in _lines(feature=f))
            ]
            kept += [ln for f in features for ln in _lines(feature=f)]
            areas.append({**cell, "features": features})
    lo, hi = np.asarray(pad[:2]), np.asarray(pad[2:])
    if kept:
        points = np.vstack(kept)
        lo = np.minimum(lo, np.amin(points, axis=0) - EXTENSION_MARGIN_DEG)
        hi = np.maximum(hi, np.amax(points, axis=0) + EXTENSION_MARGIN_DEG)
    window = read_window(
        path=cache_path(), bounds=Bounds(west=float(lo[0]), south=float(lo[1]), east=float(hi[0]), north=float(hi[1]))
    )
    return AppLoad(areas=areas, window=window)


def flagged_slopes(*, s: Session) -> list[str]:
    """The slopes outside every core area, as the panel flags them "Disconnected from the core area".

    Args:
        s: A loaded session.

    Returns:
        Their ids, sorted.
    """
    d = s.der()
    return sorted(sid for sid, info in d.slopes.items() if info.in_core is False)


def classify_end(*, kind: str, at_top: bool, has_out: bool, has_in: bool) -> str:
    """Why an end lies outside the core.

    Args:
        kind: "run" or "lift".
        at_top: Whether the end is a lift top.
        has_out: Whether any edge leaves the end.
        has_in: Whether any edge arrives at the end.

    Returns:
        Isolated, a lift top without a leaving run, a run end whose next element is uphill, a start nothing arrives
        at, or outside the core.
    """
    if not has_out and not has_in:
        return "isolated"
    elif kind == "lift" and at_top and not has_out:
        return "lift top without a leaving run"
    elif kind == "run" and not at_top and not has_out:
        return "run end whose next element is uphill"
    elif not has_in:
        return "start nothing arrives at"
    elif has_in:
        return "outside the core"
    else:
        assert_never(has_in)


def _walks_at(*, g: SkiGraph, node: int) -> str:
    walks = [k for k, kind in enumerate(g.edge_kind) if kind == EdgeKind.WALK]
    out = [f"to {g.node_ids[g.edge_v[k]]} {g.edge_length[k]:.0f} m" for k in walks if g.edge_u[k] == node]
    arrive = [f"from {g.node_ids[g.edge_u[k]]} {g.edge_length[k]:.0f} m" for k in walks if g.edge_v[k] == node]
    return ", ".join(out + arrive) or "no walk"


def resort_lines(*, area_id: str, rules_text: str) -> list[str]:
    """A named resort loaded as the app loads it: its counts and every flagged slope with the walks at its ends.

    Args:
        area_id: The alpinfans area id.
        rules_text: The rules.json text.

    Returns:
        The report lines.
    """
    load = app_load(area_id=area_id)
    s = session_for(rules_text=rules_text, areas=load.areas, win=load.window)
    g = s.der().graph
    the_core = core(graph=g, model=s.model)
    flagged = flagged_slopes(s=s)
    one_way = [
        x
        for x in flagged
        if the_core.one_way(
            u=g.index(node_id=s.model.slopes[x].nodes[0]), v=g.index(node_id=s.model.slopes[x].nodes[-1])
        )
    ]
    lines = [
        f"{area_id}: {len(s.model.slopes)} slopes, {len(s.model.lifts)} lifts, {len(g.hub_links)} walked pairs, "
        f"{len(flagged)} flagged, {len(one_way)} of them one-way"
    ]
    for sid in flagged:
        sl = s.model.slopes[sid]
        top, bottom = g.index(node_id=sl.nodes[0]), g.index(node_id=sl.nodes[-1])
        lines.append(
            f"  {sid} {s.der().slopes[sid].name}: top {_walks_at(g=g, node=top)}; bottom {_walks_at(g=g, node=bottom)}"
        )
    return lines


def audit_line(*, row: IndexRow, rules_text: str) -> str:
    """The audit of one validation resort.

    Args:
        row: The resort.
        rules_text: The rules.json text.

    Returns:
        Its ends outside the largest strong component and its walks, with the reasons counted.
    """
    a = area(row.id)
    s = session_for(
        rules_text=rules_text,
        areas=[area_json(area_id=row.id)],
        win=window_for(((a.bbox[0], a.bbox[1], a.bbox[2], a.bbox[3]),)),
    )
    g = s.der().graph
    labels = scc_labels(graph=g)
    largest = int(np.argmax(np.bincount(labels)))
    out_deg = np.bincount(g.edge_u, minlength=g.n_nodes)
    in_deg = np.bincount(g.edge_v, minlength=g.n_nodes)
    reasons: Counter[str] = Counter()
    ends = [("run", x.nodes[0], False) for x in s.model.slopes.values()]
    ends += [("run", x.nodes[-1], False) for x in s.model.slopes.values()]
    ends += [("lift", x.bottom, False) for x in s.model.lifts.values()]
    ends += [("lift", x.top, True) for x in s.model.lifts.values()]
    outside = 0
    for kind, n, at_top in ends:
        i = g.index(node_id=n)
        if labels[i] != largest:
            outside += 1
            why = classify_end(kind=kind, at_top=at_top, has_out=bool(out_deg[i]), has_in=bool(in_deg[i]))
            reasons[why] += 1
    walks = sum(1 for k in g.edge_kind if k == EdgeKind.WALK)
    return f"{row.name}: {outside}/{len(ends)} ends outside the core, {walks} walks; " + ", ".join(
        f"{k} {v}" for k, v in sorted(reasons.items())
    )


def main() -> None:
    """Audit every validation resort, or the named resorts as the app loads them, and write the report."""
    rules_text = (ROOT / "rules.json").read_text()
    named = sys.argv[1:]
    lines: list[str] = []
    if named:
        for area_id in named:
            lines += resort_lines(area_id=area_id, rules_text=rules_text)
    elif not named:
        for row in validation_set():
            lines.append(audit_line(row=row, rules_text=rules_text))
    else:
        msg = "unreachable: resorts are named or not"
        raise ValueError(msg)
    for line in lines:
        report(line=line)
    OUTPUT.mkdir(exist_ok=True)
    (OUTPUT / "hub_audit.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
