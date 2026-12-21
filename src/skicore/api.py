# Copyright (c) 2026 Michael Medek
"""The Session behind the worker protocol: the one public entry point of the planner.

Every method returns a JSON-ready result: {"state", ...}, {"refused": {reason, detail}} with the session unchanged,
or {"needs_window": bbox} with the session unchanged; a ContractError propagates to the crash screen.
"""

import json
from collections.abc import Callable, Generator
from dataclasses import dataclass, replace
from typing import ParamSpec, TypeVar, assert_never, cast

import numpy as np
from numpy.typing import NDArray

from skicore import edits, extension, project
from skicore.areas import AreaData, validate
from skicore.constants import SNAP_M, UNASSIGNED_ID_PREFIX
from skicore.derive import DeriveCache, Derived, derive, new_cache, renamed, with_names
from skicore.errors import ContractError, NeedsWindowError, Refusal
from skicore.geo import F64, LocalFrame
from skicore.graph import EdgeKind
from skicore.jsonvalue import (
    Json,
    json_arr,
    json_num,
    json_nums,
    json_obj,
    json_rows,
    json_str,
    json_strs,
    load_json,
)
from skicore.junctions import slope_arc
from skicore.kinds import EXTENSION_CLASSES, LiftType, RefusalReason, RunClass
from skicore.loading import AreaLoad, import_areas, merged_area
from skicore.model import Model, empty_model
from skicore.places import Place, index_places, object_names
from skicore.progress import CallbackProgress, Progress
from skicore.propose import Proposal, RouteBatch, accept, proposal_json
from skicore.route_plan import Route, plan, walk_leg
from skicore.router import class_path
from skicore.rules import Rules, load_rules
from skicore.state import StateMeta, ll, state_json
from skicore.terrain import DemWindow, coverage, window_from_meta

Response = dict[str, object]
P = ParamSpec("P")
R = TypeVar("R")


@dataclass
class Session:
    """One user's design: the model, its derivation, the terrain window, undo history and open proposals."""

    rules: Rules
    progress: Progress
    window: DemWindow | None
    model: Model
    derived: Derived | None
    undo_stack: list[tuple[Model, dict[str, AreaData]]]  # each with the areas loaded at that point
    proposals: list[Proposal]
    accepted: dict[str, str]  # proposal-local node id -> accepted model node id, within one proposal set
    areas: dict[str, AreaData]  # every loaded area and unassigned cell, by id
    cache: DeriveCache
    version: int
    index: tuple[Place, ...]  # the places the search index names, kept from boot

    # --- internals ------------------------------------------------------------------------------------------------

    def win(self) -> DemWindow:
        """The loaded terrain window; reading it before one is loaded is a contract violation."""
        if self.window is None:
            msg = "no terrain window is loaded"
            raise ContractError(msg)
        return self.window

    def _win_at(self, *, lonlat: list[list[float]]) -> DemWindow | Refusal:
        """The window, or, while none is loaded yet, NeedsWindowError for the action's covered points.

        Work on a blank map loads its terrain exactly like work beyond the window; points wholly beyond the coverage
        have no terrain.
        """
        if self.window is not None:
            return self.window
        pts = np.asarray(lonlat, dtype=np.float64).reshape(-1, 2)
        cov = coverage()
        lo = np.maximum(np.amin(pts, axis=0), (cov.west, cov.south))
        hi = np.minimum(np.amax(pts, axis=0), (cov.east, cov.north))
        if np.any(lo > hi):
            return Refusal(reason=RefusalReason.OUTSIDE_TERRAIN, detail={})
        raise NeedsWindowError(west=lo.item(0), south=lo.item(1), east=hi.item(0), north=hi.item(1))

    def der(self) -> Derived:
        """The derived design; reading it before the first derive is a contract violation."""
        if self.derived is None:
            msg = "the design has not been derived yet"
            raise ContractError(msg)
        return self.derived

    def _derive_named(self, *, model: Model) -> tuple[Model, Derived]:
        """Name every unnamed object after its nearest place, then derive; the name is the object's from then on.

        The same object thus always keeps its name, through type changes, drags, save and load.
        """
        named = with_names(model=model, names=object_names(model=model, index=self.index, rules=self.rules.names))
        derived = derive(model=named, window=self.win(), rules=self.rules, cache=self.cache, progress=self.progress)
        return named, derived

    def _commit(self, *, model: Model, undoable: bool) -> None:
        named, derived = self._derive_named(model=model)
        self._keep(model=named, derived=derived, undoable=undoable)

    def _commit_edit(self, *, model: Model, then: "Callable[[], Response]") -> Response:
        """Commit a user's edit and answer with `then`, or refuse it when it leaves a slope no piste may be.

        A slope steeper over 300 m than the expert cap is no safe piste, so no edit builds one; the session stays
        unchanged. Slopes the edit did not change keep their mapped or set difficulty and are not judged here.
        """
        named, derived = self._derive_named(model=model)
        steep = edits.beyond_expert(
            before=self.model,
            after=named,
            steep300={k: v.m.steep300 for k, v in derived.slopes.items()},
            rules=self.rules,
        )
        if steep is not None:
            return self._refused(r=steep)
        self._keep(model=named, derived=derived, undoable=True)
        return then()

    def _keep(self, *, model: Model, derived: Derived, undoable: bool) -> None:
        """Make a named model and its derivation the session's design."""
        if undoable:
            self.undo_stack.append((self.model, dict(self.areas)))
        self.model, self.derived = model, derived
        self.proposals, self.accepted = [], {}
        self.version += 1

    def state(self) -> Response:
        """The state message; before any terrain is loaded, an empty design without derivation or window."""
        return state_json(
            model=self.model,
            derived=self.derived,
            window=self.window,
            meta=StateMeta(
                version=self.version,
                undo_depth=len(self.undo_stack),
                area_ids=sorted(self.areas),
                proposals=[proposal_json(p=p, rules=self.rules) for p in self.proposals],
            ),
        )

    def _edit_ctx(self, *, window: DemWindow) -> edits.EditContext:
        return edits.EditContext(window=window, rules=self.rules, cache=self.cache)

    def _ok(self, **extra: object) -> Response:
        return {"state": self.state(), **extra}

    @staticmethod
    def _refused(*, r: Refusal) -> Response:
        return {"refused": {"reason": r.reason.value, "detail": r.detail}}

    def _set_window(self, *, dem_meta: dict[str, Json], buf: NDArray[np.float32]) -> None:
        w = window_from_meta(meta=dem_meta, values=np.asarray(buf, dtype=np.float32))
        if self.window is not None:
            old, new = self.window.bounds(), w.bounds()
            if new.west > old.west or new.south > old.south or new.east < old.east or new.north < old.north:
                msg = "a new terrain window must contain the loaded one"
                raise ContractError(msg)
        self.window = w

    # --- protocol methods -----------------------------------------------------------------------------------------

    def boot(self, *, index: list[Json]) -> Response:
        """The first state of a fresh session, which keeps the places the search index names."""
        self.index = index_places(rows=index, rules=self.rules.names)
        return self._ok()

    def load_areas(self, *, areas: list[Json], dem_meta: dict[str, Json], buf: NDArray[np.float32]) -> Response:
        """Import resorts or unassigned cells onto the design so far, on the grown terrain window."""
        data = [validate(geojson=a) for a in areas]
        self._set_window(dem_meta=dem_meta, buf=buf)
        # The design so far is kept, whether it started on a blank map or not; the loaded data names the version.
        base = replace(
            self.model,
            alpinfans_version=json_str(value=dem_meta["alpinfans_version"], where="DEM meta alpinfans_version"),
        )
        load = AreaLoad(areas=data, loaded=list(self.areas.values()))
        model = import_areas(model=base, load=load, window=self.win(), rules=self.rules, progress=self.progress)
        self._commit(model=model, undoable=bool(self.model.resort_ids) or bool(self.model.nodes))
        for a in data:
            known = a.id in self.areas
            if known:
                self.areas[a.id] = merged_area(old=self.areas[a.id], new=a)
            elif not known:
                self.areas[a.id] = a
            else:
                assert_never(known)
        return self._ok(excluded=sorted({x for a in data for x in a.excluded}))

    def set_dem(self, *, dem_meta: dict[str, Json], buf: NDArray[np.float32]) -> Response:
        """Grow the terrain window and derive the design on it again."""
        self._set_window(dem_meta=dem_meta, buf=buf)
        self.derived = derive(
            model=self.model, window=self.win(), rules=self.rules, cache=self.cache, progress=self.progress
        )
        return self._ok()

    def route_slope(self, *, sketch: list[list[float]]) -> Response:
        """Route a sketch into a new slope."""
        win = self._win_at(lonlat=sketch)
        if isinstance(win, Refusal):
            return self._refused(r=win)
        res = edits.route_slope(
            model=self.model,
            sketch=np.asarray(sketch, dtype=np.float64),
            window=win,
            rules=self.rules,
        )
        if isinstance(res, Refusal):
            return self._refused(r=res)
        return self._commit_edit(model=res.model, then=lambda: self._ok(slope_id=res.new_id))

    def place_lift(self, *, a: list[float], b: list[float], lift_type: str) -> Response:
        """Place a lift of the given type between two clicked stations."""
        win = self._win_at(lonlat=[a, b])
        if isinstance(win, Refusal):
            return self._refused(r=win)
        res = edits.place_lift(
            model=self.model,
            a=np.asarray(a, dtype=np.float64),
            b=np.asarray(b, dtype=np.float64),
            lift_type=LiftType(lift_type),
            ctx=self._edit_ctx(window=win),
        )
        if isinstance(res, Refusal):
            return self._refused(r=res)
        return self._commit_edit(model=res.model, then=lambda: self._ok(lift_id=res.new_id))

    def change_lift_type(self, *, lift_id: str, lift_type: str) -> Response:
        """Rebuild a lift as another type between the same stations."""
        res = edits.change_lift_type(
            model=self.model,
            lift_id=lift_id,
            lift_type=LiftType(lift_type),
            ctx=self._edit_ctx(window=self.win()),
        )
        if isinstance(res, Refusal):
            return self._refused(r=res)
        return self._commit_edit(model=res, then=self._ok)

    def edit(self, *, object_id: str, name: str, difficulty: RunClass | None, capacity: float | None) -> Response:
        """Set an object's name, and a slope's difficulty or a lift's capacity."""
        if not name.strip():
            msg = "an empty name never reaches the planner"
            raise ContractError(msg)
        res = edits.edit(
            model=self.model,
            object_id=object_id,
            name=name.strip(),
            difficulty=difficulty,
            capacity=capacity,
        )
        if isinstance(res, Refusal):
            return self._refused(r=res)
        if self._name_only(edited=res, object_id=object_id):
            # A name feeds no other derived quantity, so the derivation is kept and only the name changes.
            derived = renamed(derived=self.der(), object_id=object_id, name=name.strip())
            self._keep(model=res, derived=derived, undoable=True)
            return self._ok()
        return self._commit_edit(model=res, then=self._ok)

    def _name_only(self, *, edited: Model, object_id: str) -> bool:
        """Whether an edit changed nothing of the object but its name."""
        if object_id in edited.slopes:
            return edited.slopes[object_id].difficulty == self.model.slopes[object_id].difficulty
        if object_id in edited.lifts:
            return edited.lifts[object_id].capacity == self.model.lifts[object_id].capacity
        msg = f"unknown object {object_id}"
        raise ContractError(msg)

    def delete_object(self, *, object_id: str) -> Response:
        """Delete a slope or a lift."""
        return self._commit_edit(model=edits.delete_object(model=self.model, object_id=object_id), then=self._ok)

    def move_node(self, *, node_id: str, to: list[float]) -> Response:
        """Move a node; dropped within the snap distance of another node, it lands exactly on it.

        The other node is a slope end or a lift station; the two become one node, so the dragged objects connect there.
        """
        target = np.asarray(to, dtype=np.float64)
        near = edits.nearest_node(model=self.model, lonlat=target, within=SNAP_M, besides=frozenset({node_id}))
        if near is not None:
            target = self.model.nodes[near].lonlat
        res = edits.move_node(
            model=self.model,
            graph=self.der().graph,
            node_id=node_id,
            to=target,
            ctx=self._edit_ctx(window=self.win()),
        )
        if isinstance(res, Refusal):
            return self._refused(r=res)
        model = res.model
        # Every slope at the dragged node may have detached, which leaves no node to connect at the drop.
        if near is not None and node_id in model.nodes and near in model.nodes:
            merged = edits.merge_nodes(model=model, node_ids=[near, node_id], ctx=self._edit_ctx(window=self.win()))
            if isinstance(merged, Refusal):
                return self._refused(r=merged)  # the drop would stack two nodes that cannot become one
            model = merged
        return self._commit_edit(model=model, then=lambda: self._ok(detached=list(res.detached)))

    def merge_nodes(self, *, node_ids: list[str]) -> Response:
        """Merge nodes into one."""
        res = edits.merge_nodes(model=self.model, node_ids=list(node_ids), ctx=self._edit_ctx(window=self.win()))
        if isinstance(res, Refusal):
            return self._refused(r=res)
        return self._commit_edit(model=res, then=self._ok)

    def delete_nodes(self, *, node_ids: list[str]) -> Response:
        """Delete nodes from their paths."""
        res = edits.delete_nodes(model=self.model, node_ids=list(node_ids))
        if isinstance(res, Refusal):
            return self._refused(r=res)
        return self._commit_edit(model=res, then=self._ok)

    def cut_connection(self, *, a: str, b: str) -> Response:
        """Cut the segment joining two adjacent nodes."""
        res = edits.cut_connection(model=self.model, a=a, b_node=b)
        if isinstance(res, Refusal):
            return self._refused(r=res)
        return self._commit_edit(model=res, then=self._ok)

    def insert_node(self, *, object_id: str, at: list[float]) -> Response:
        """Split a slope with a new node at a point."""
        res = edits.insert_node(model=self.model, slope_id=object_id, at=np.asarray(at, dtype=np.float64))
        if isinstance(res, Refusal):
            return self._refused(r=res)
        return self._commit_edit(model=res.model, then=lambda: self._ok(node_id=res.new_id))

    def extend(self, *, lasso: list[list[float]]) -> Generator[RouteBatch, list[F64 | None], Response]:
        """Propose every valid new system inside the lasso."""
        return (yield from self._lasso_tool(lasso=lasso, connecting=False))

    def connect(self, *, lasso: list[list[float]]) -> Generator[RouteBatch, list[F64 | None], Response]:
        """Propose the joining of the networks the lasso touches."""
        return (yield from self._lasso_tool(lasso=lasso, connecting=True))

    def _lasso_tool(
        self, *, lasso: list[list[float]], connecting: bool
    ) -> Generator[RouteBatch, list[F64 | None], Response]:
        """One lasso tool's proposals replace the open ones."""
        win = self._win_at(lonlat=lasso)
        if isinstance(win, Refusal):
            return self._refused(r=win)
        inputs = extension.LassoInputs(
            model=self.model, lasso=np.asarray(lasso, dtype=np.float64), window=win, rules=self.rules, cache=self.cache
        )
        if connecting:
            res = yield from extension.connect(inputs=inputs, progress=self.progress)
        elif not connecting:
            res = yield from extension.extend(inputs=inputs, progress=self.progress)
        else:
            assert_never(connecting)
        if isinstance(res, Refusal):
            return self._refused(r=res)
        self.proposals, self.accepted = res, {}
        self.version += 1
        return self._ok()

    def route_path(self, *, frame: list[float], sketch: list[list[float]], run_class: str) -> Response:
        """One route job of an extension's batch, on this session's terrain window."""
        if run_class not in {c.value for c in EXTENSION_CLASSES}:
            msg = f"route_path: unknown run class {run_class!r}"
            raise ContractError(msg)
        path = class_path(
            window=self.win(),
            frame=LocalFrame(lon0=float(frame[0]), lat0=float(frame[1])),
            sketch_xy=np.asarray(sketch, dtype=np.float64).reshape(-1, 2),
            run_class=RunClass(run_class),
            rules=self.rules,
        )
        if path is None:
            return {"path": None}
        rows: list[list[float]] = path.tolist()
        return {"path": rows}

    def accept(self, *, proposal_ids: list[str]) -> Response:
        """Turn proposals into normal objects."""
        res = accept(model=self.model, proposals=self.proposals, ids=list(proposal_ids), accepted=self.accepted)
        if isinstance(res, Refusal):
            return self._refused(r=res)
        model, mapping = res
        remaining = [p for p in self.proposals if p.id not in proposal_ids]
        self._commit(model=model, undoable=True)
        self.proposals, self.accepted = remaining, mapping  # later proposals stay acceptable after their basis
        return self._ok()

    def discard_proposals(self, *, proposal_ids: list[str]) -> Response:
        """Drop the given proposals and every proposal built on one of them, which could no longer be accepted."""
        known = {p.id for p in self.proposals}
        if not set(proposal_ids) <= known:
            msg = f"unknown proposals {sorted(set(proposal_ids) - known)}"
            raise ContractError(msg)
        gone = set(proposal_ids)
        grew = True
        while grew:
            more = {p.id for p in self.proposals if p.id not in gone and gone & set(p.depends_on)}
            grew = bool(more)
            gone |= more
        self.proposals = [p for p in self.proposals if p.id not in gone]
        if not self.proposals:
            self.accepted = {}
        self.version += 1
        return self._ok()

    def route_plan(self, *, start: str, end: str) -> Response:
        """The best routes between two nodes, per difficulty cap and criterion."""
        d = self.der()
        classes = {sid: info.run_class for sid, info in d.slopes.items()}
        res = plan(graph=d.graph, classes=classes, start=start, end=end)
        if isinstance(res, Refusal):
            return self._refused(r=res)
        routes: dict[str, dict[str, object]] = {}
        for cap, by in res.items():
            routes[cap.value] = {}
            for crit, route in by.items():
                if route is None:
                    routes[cap.value][crit.value] = None
                elif isinstance(route, Route):
                    routes[cap.value][crit.value] = _route_json(model=self.model, derived=d, route=route)
                else:
                    assert_never(route)
        return {"routes": routes}

    def undo(self) -> Response:
        """Restore the design before the last undoable action."""
        if not self.undo_stack:
            return self._refused(r=Refusal(reason=RefusalReason.NOTHING_TO_UNDO, detail={}))
        model, areas = self.undo_stack.pop()
        self.areas = areas  # an undone load forgets its areas, so loading them again imports them
        derived = derive(model=model, window=self.win(), rules=self.rules, cache=self.cache, progress=self.progress)
        self._keep(model=model, derived=derived, undoable=False)
        return self._ok()

    def save(self) -> Response:
        """The design's project file."""
        return {"project_json": project.save(model=self.model)}

    def load_project(
        self,
        *,
        project_json: str,
        areas: list[Json],
        dem_meta: dict[str, Json] | None,
        buf: NDArray[np.float32] | None,
    ) -> Response:
        """Replace the session by a saved design, re-matched to the loaded data."""
        data = [validate(geojson=a) for a in areas]
        stored = project.parse(text=project_json)
        if {a.id for a in data if not a.id.startswith(UNASSIGNED_ID_PREFIX)} != set(stored.resort_ids):
            msg = "the project's resorts and the loaded areas differ"
            raise ContractError(msg)
        if dem_meta is None:
            # A design without any resort or object needs no terrain: the session starts empty.
            if stored.nodes or stored.resort_ids:
                msg = "a design with objects needs its terrain window"
                raise ContractError(msg)
            self.window, self.model, self.derived = None, stored, None
            self.areas, self.undo_stack, self.proposals, self.accepted = {}, [], [], {}
            self.version += 1
            return self._ok()
        if buf is None:
            msg = "load_project: needs the terrain buffer"
            raise ContractError(msg)
        self.window = None
        self._set_window(dem_meta=dem_meta, buf=buf)
        model = project.rematch(
            stored=stored,
            areas=data,
            rules=self.rules,
            alpinfans_version=json_str(value=dem_meta["alpinfans_version"], where="DEM meta alpinfans_version"),
        )
        self.areas = {a.id: a for a in data}
        self.undo_stack = []
        self._commit(model=model, undoable=False)
        return self._ok()


def _route_json(*, model: Model, derived: Derived, route: Route) -> dict[str, object]:
    """One planned route as the map draws it: its 3D line and its steps."""
    g = derived.graph
    steps: list[dict[str, str | list[list[float]]]] = []
    coords: list[list[float]] = []
    for e in route.edges:
        kind = g.edge_kind[e]
        if kind == EdgeKind.SLOPE:
            s = model.slopes[g.edge_entity[e]]
            cum = slope_arc(slope=s)
            s0, s1 = g.edge_s0.item(e), g.edge_s1.item(e)
            # This sub-edge's stretch from its exact ends: an attachment point lies between vertices.
            at = np.concatenate(([s0], cum[(cum > s0) & (cum < s1)], [s1]))
            coords += ll(a=np.column_stack(tuple(np.interp(at, cum, s.coords[:, k]) for k in range(3))))
            steps.append({"kind": "slope", "id": s.id})
        elif kind in {EdgeKind.LIFT, EdgeKind.LIFT_DOWN}:
            geo = derived.lifts[g.edge_entity[e]].geo
            if kind == EdgeKind.LIFT:
                coords += ll(a=geo.cable)
            elif kind == EdgeKind.LIFT_DOWN:
                coords += ll(a=geo.cable[::-1])
            else:
                assert_never(kind)
            steps.append({"kind": kind.value, "id": g.edge_entity[e]})  # a ride down is shown as such
        elif kind == EdgeKind.WALK:
            leg = ll(a=walk_leg(graph=g, edge=e))
            coords += leg
            steps.append({"kind": "walk", "id": "", "coords": leg})  # a walk has no object, only its two ends
        else:
            assert_never(kind)
    return {
        "coords": coords,
        "steps": steps,
        "n_lifts": route.n_lifts,
        "slope_length": round(route.slope_length),
    }


@dataclass(frozen=True)
class Args:
    """One request's arguments, each narrowed to its JSON type as the method reads it.

    The call itself checks that the method read exactly the arguments the request holds.
    """

    method: str
    raw: dict[str, Json]
    buf: NDArray[np.float32] | None
    read: set[str]

    def _get(self, *, key: str) -> Json:
        if key not in self.raw:
            msg = f"{self.method}: arguments {sorted(self.raw)} lack {key!r}"
            raise ContractError(msg)
        self.read.add(key)
        return self.raw[key]

    def _where(self, *, key: str) -> str:
        return f"{self.method}.{key}"

    def text(self, *, key: str) -> str:
        """A text argument."""
        return json_str(value=self._get(key=key), where=self._where(key=key))

    def opt_run_class(self, *, key: str) -> RunClass | None:
        """A run class name or null."""
        return project.json_opt_run_class(value=self._get(key=key), where=self._where(key=key))

    def opt_number(self, *, key: str) -> float | None:
        """A number argument or null."""
        v = self._get(key=key)
        if v is None:
            return None
        return json_num(value=v, where=self._where(key=key))

    def texts(self, *, key: str) -> list[str]:
        """A list of text, such as ids."""
        return json_strs(value=self._get(key=key), where=self._where(key=key))

    def point(self, *, key: str) -> list[float]:
        """A list of numbers, such as one lon/lat point."""
        return json_nums(value=self._get(key=key), where=self._where(key=key))

    def points(self, *, key: str) -> list[list[float]]:
        """A list of points, such as a sketch or a lasso."""
        return json_rows(value=self._get(key=key), where=self._where(key=key))

    def objects(self, *, key: str) -> list[Json]:
        """A list of JSON values, validated by the method itself (the area files)."""
        return json_arr(value=self._get(key=key), where=self._where(key=key))

    def obj(self, *, key: str) -> dict[str, Json]:
        """A JSON object argument."""
        return json_obj(value=self._get(key=key), where=self._where(key=key))

    def opt_obj(self, *, key: str) -> dict[str, Json] | None:
        """A JSON object argument or null."""
        v = self._get(key=key)
        if v is None:
            return None
        return json_obj(value=v, where=self._where(key=key))

    def buffer(self) -> NDArray[np.float32]:
        """The terrain buffer the request carries beside its JSON arguments."""
        if self.buf is None:
            msg = f"{self.method}: needs the terrain buffer"
            raise ContractError(msg)
        return self.buf

    def opt_buffer(self) -> NDArray[np.float32] | None:
        """The terrain buffer, where a request needs it only with terrain metadata."""
        return self.buf

    def call(self, fn: Callable[P, R], /, *args: P.args, **kwargs: P.kwargs) -> R:
        """Call the method once every argument is read: any argument it did not read is a broken message."""
        if self.read != set(self.raw):
            msg = f"{self.method}: arguments {sorted(self.raw)} do not match {sorted(self.read)}"
            raise ContractError(msg)
        return fn(*args, **kwargs)


METHODS: dict[str, Callable[[Session, Args], Response]] = {
    "boot": lambda s, q: q.call(s.boot, index=q.objects(key="index")),
    "load_areas": lambda s, q: q.call(
        s.load_areas, areas=q.objects(key="areas"), dem_meta=q.obj(key="dem_meta"), buf=q.buffer()
    ),
    "set_dem": lambda s, q: q.call(s.set_dem, dem_meta=q.obj(key="dem_meta"), buf=q.buffer()),
    "route_slope": lambda s, q: q.call(s.route_slope, sketch=q.points(key="sketch")),
    "place_lift": lambda s, q: q.call(
        s.place_lift, a=q.point(key="a"), b=q.point(key="b"), lift_type=q.text(key="type")
    ),
    "change_lift_type": lambda s, q: q.call(
        s.change_lift_type, lift_id=q.text(key="lift_id"), lift_type=q.text(key="type")
    ),
    "edit": lambda s, q: q.call(
        s.edit,
        object_id=q.text(key="object_id"),
        name=q.text(key="name"),
        difficulty=q.opt_run_class(key="difficulty"),
        capacity=q.opt_number(key="capacity"),
    ),
    "delete_object": lambda s, q: q.call(s.delete_object, object_id=q.text(key="object_id")),
    "move_node": lambda s, q: q.call(s.move_node, node_id=q.text(key="node_id"), to=q.point(key="to")),
    "merge_nodes": lambda s, q: q.call(s.merge_nodes, node_ids=q.texts(key="node_ids")),
    "delete_nodes": lambda s, q: q.call(s.delete_nodes, node_ids=q.texts(key="node_ids")),
    "cut_connection": lambda s, q: q.call(s.cut_connection, a=q.text(key="a"), b=q.text(key="b")),
    "insert_node": lambda s, q: q.call(s.insert_node, object_id=q.text(key="object_id"), at=q.point(key="at")),
    "route_path": lambda s, q: q.call(
        s.route_path, frame=q.point(key="frame"), sketch=q.points(key="sketch"), run_class=q.text(key="run_class")
    ),
    "accept": lambda s, q: q.call(s.accept, proposal_ids=q.texts(key="proposal_ids")),
    "discard_proposals": lambda s, q: q.call(s.discard_proposals, proposal_ids=q.texts(key="proposal_ids")),
    "route_plan": lambda s, q: q.call(s.route_plan, start=q.text(key="start"), end=q.text(key="end")),
    "undo": lambda s, q: q.call(s.undo),
    "save": lambda s, q: q.call(s.save),
    "load_project": lambda s, q: q.call(
        s.load_project,
        project_json=q.text(key="project_json"),
        areas=q.objects(key="areas"),
        dem_meta=q.opt_obj(key="dem_meta"),
        buf=q.opt_buffer(),
    ),
}
# Requests that hand out route batches while they run.
STEPPED: dict[str, Callable[[Session, Args], Generator[RouteBatch, list[F64 | None], Response]]] = {
    "extend": lambda s, q: q.call(s.extend, lasso=q.points(key="lasso")),
    "connect": lambda s, q: q.call(s.connect, lasso=q.points(key="lasso")),
}
assert not set(STEPPED) & set(METHODS)


def new_session(*, rules_json: str, progress: Callable[[str, float], None]) -> Session:
    """A fresh session on the given rules, posting progress through the callback."""
    rules = load_rules(text=rules_json)
    return Session(
        rules=rules,
        progress=CallbackProgress(post=progress),
        window=None,
        model=empty_model(alpinfans_version=rules.meta.alpinfans_version),
        derived=None,
        undo_stack=[],
        proposals=[],
        accepted={},
        areas={},
        cache=new_cache(),
        version=0,
        index=(),
    )


@dataclass(frozen=True, eq=False)
class Batch:
    """Route jobs a request hands out while it runs: one route_path argument string per job.

    `tick(done)` reports that `done` of them are answered.
    """

    jobs: list[str]
    tick: Callable[[int], None]


def _jobs(*, batch: RouteBatch) -> list[str]:
    """Each route job of a batch as the arguments of one route_path request."""
    jobs = []
    for job in batch.jobs:
        sketch: list[list[float]] = job.sketch_xy.tolist()
        args = {"frame": [batch.frame.lon0, batch.frame.lat0], "sketch": sketch, "run_class": job.run_class.value}
        jobs.append(json.dumps(args))
    return jobs


def _paths(*, answers_json: str, n: int) -> list[F64 | None]:
    """The paths of a batch's route_path results, in job order."""
    answers = json_arr(value=load_json(text=answers_json), where="route batch")
    if len(answers) != n:
        msg = "a route batch needs one route_path result per job"
        raise ContractError(msg)
    paths: list[F64 | None] = []
    for a in answers:
        answer = json_obj(value=a, where="route_path")
        if "needs_window" in answer:
            # A corridor reaches past the loaded terrain: the whole lasso request asks for it, like any other action.
            box = json_obj(value=answer["needs_window"], where="route_path needs_window")
            where = "route_path needs_window"
            raise NeedsWindowError(
                west=json_num(value=box["west"], where=where),
                south=json_num(value=box["south"], where=where),
                east=json_num(value=box["east"], where=where),
                north=json_num(value=box["north"], where=where),
            )
        if "path" not in answer:
            msg = f"route_path: an answer holds a path or needs_window, not {sorted(answer)}"
            raise ContractError(msg)
        paths.append(_opt_path(value=answer["path"]))
    return paths


def _opt_path(*, value: Json) -> F64 | None:
    """One route_path result's path: its rows, or null where no route exists."""
    if value is None:
        return None
    return np.asarray(json_rows(value=value, where="route_path"), dtype=np.float64)


def _batches(*, inner: Generator[RouteBatch, list[F64 | None], Response]) -> Generator[Batch, str, Response]:
    """The planner's route batches as route_path requests.

    The answer to a batch is the JSON array of their results in job order.
    """
    try:
        batch = next(inner)
        while True:
            jobs = _jobs(batch=batch)
            batch = inner.send(_paths(answers_json=(yield Batch(jobs=jobs, tick=batch.tick)), n=len(jobs)))
    except StopIteration as stop:
        return cast("Response", stop.value)


@dataclass(frozen=True)
class _Snapshot:
    """Everything a request may change, so terrain beyond the window leaves the session exactly as before."""

    model: Model
    derived: Derived | None
    window: DemWindow | None
    undo_stack: list[tuple[Model, dict[str, AreaData]]]
    proposals: list[Proposal]
    accepted: dict[str, str]
    areas: dict[str, AreaData]
    version: int

    @staticmethod
    def of(*, session: Session) -> "_Snapshot":
        return _Snapshot(
            model=session.model,
            derived=session.derived,
            window=session.window,
            undo_stack=list(session.undo_stack),
            proposals=session.proposals,
            accepted=dict(session.accepted),
            areas=dict(session.areas),
            version=session.version,
        )

    def restore(self, *, session: Session) -> None:
        session.model, session.derived, session.window = self.model, self.derived, self.window
        session.undo_stack, session.proposals, session.accepted = self.undo_stack, self.proposals, self.accepted
        session.areas, session.version = self.areas, self.version


def _run(*, session: Session, method: str, args: Args) -> Generator[Batch, str, Response]:
    if method in STEPPED:
        return (yield from _batches(inner=STEPPED[method](session, args)))
    return METHODS[method](session, args)


def steps(
    *, session: Session, method: str, args_json: str, buf: NDArray[np.float32] | None
) -> Generator[Batch, str, str]:
    """One worker request: hands out the route batches of an extension, then returns the JSON result string.

    A broken message raises a ContractError. The worker's one entry point.
    """
    if method not in METHODS and method not in STEPPED:
        msg = f"unknown method {method!r}"
        raise ContractError(msg)
    raw = json_obj(value=load_json(text=args_json), where=f"{method} arguments")
    args = Args(method=method, raw=raw, buf=buf, read=set())
    snapshot = _Snapshot.of(session=session)
    try:
        result = yield from _run(session=session, method=method, args=args)
    except NeedsWindowError as nw:
        # Terrain beyond the window: the session is exactly as before and the main thread grows the window.
        snapshot.restore(session=session)
        w, s, e, n = nw.bbox
        result = {"needs_window": {"west": w, "south": s, "east": e, "north": n}}
    return json.dumps(result, allow_nan=False)


def _answer(*, session: Session, batch: Batch) -> str:
    """A batch answered job after job by the same session, as the JSON array of the results."""
    answers = []
    for k, job in enumerate(batch.jobs):
        answers.append(dispatch(session=session, method="route_path", args_json=job, buf=None))
        batch.tick(k + 1)
    return "[" + ",".join(answers) + "]"


def dispatch(*, session: Session, method: str, args_json: str, buf: NDArray[np.float32] | None) -> str:
    """One request in CPython: every route batch is answered by the same session, job after job."""
    gen = steps(session=session, method=method, args_json=args_json, buf=buf)
    try:
        batch = next(gen)
        while True:
            batch = gen.send(_answer(session=session, batch=batch))
    except StopIteration as stop:
        return cast("str", stop.value)
