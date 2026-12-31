# Copyright (c) 2026 Michael Medek
"""The Session behind the worker protocol: the one public entry point of the planner.

Every method returns a JSON-ready result: {"state", ...} or {"refused": {reason, detail}} with the session
unchanged; a ContractError propagates to the crash screen.
"""

import itertools
import json
from collections.abc import Callable, Generator, Mapping
from dataclasses import dataclass, replace
from functools import partial
from typing import Final, TypeVar, assert_never, cast

import numpy as np
from numpy.typing import NDArray

from skicore import edits, extension, landing, project
from skicore.areas import AreaData, validate
from skicore.cores import NameInputs, core_names
from skicore.derive import DeriveCache, Derived, Loaded, cached_homes, derive, new_cache, own_name, renamed, with_names
from skicore.errors import ContractError, Done, Refusal
from skicore.geo import F64, LocalFrame
from skicore.graph import EdgeKind, build_graph
from skicore.joining import with_joining
from skicore.jsonvalue import (
    Json,
    json_arr,
    json_nums,
    json_obj,
    json_opt_bool,
    json_opt_int,
    json_opt_num,
    json_opt_run_class,
    json_opt_str,
    json_rows,
    json_str,
    json_strs,
    load_json,
)
from skicore.kinds import RUN_CLASS_ORDER, Kind, LiftType, Outcome, RefusalReason, RunClass
from skicore.lakes import water_masks
from skicore.loading import (
    AreaLoad,
    at_crossings,
    import_areas,
    same_object_tol,
    with_inner_stations,
    without_short_lifts,
)
from skicore.model import Lift, Model, Slope, empty_model, frozen_map, id_kind, id_number, successor
from skicore.passes import without_passes
from skicore.patterns import no_way_back
from skicore.placeholders import placeholders
from skicore.places import (
    IndexPlaces,
    ObjectNames,
    index_places,
    object_names,
)
from skicore.progress import CallbackProgress, Progress
from skicore.propose import (
    Proposal,
    RouteBatch,
    accept,
    node_refs,
    proposal_json,
    with_dependants,
    with_dependencies,
)
from skicore.route_plan import Criterion, Route, plan
from skicore.router import class_path
from skicore.rules import Rules, load_rules
from skicore.ski import edge_line, ski_signs
from skicore.state import StateMeta, ll, state_json
from skicore.terrain import DemWindow, window_from_meta

Response = dict[str, object]
R = TypeVar("R")
# The kinds of id each queued edit names.
_NODES: Final = frozenset({Kind.NODE})
_SLOPES: Final = frozenset({Kind.SLOPE})
_LIFTS: Final = frozenset({Kind.LIFT})
_OBJECTS: Final = frozenset({Kind.SLOPE, Kind.LIFT})


@dataclass
class Session:
    """One user's design: the model, its derivation, the terrain window, undo history and open proposals."""

    rules: Rules
    progress: Progress
    window: DemWindow | None
    model: Model
    derived: Derived | None
    undo_stack: "list[UndoStep]"
    proposals: list[Proposal]
    accepted: dict[str, str]  # proposal-local node id -> accepted model node id, within one proposal set
    areas: dict[str, AreaData]  # every loaded resort area, by id
    cache: DeriveCache
    version: int
    index: IndexPlaces  # the places the search index names, kept from boot
    core_memo: "CoreMemo | None"  # the core names of the last derivation and loaded areas they were given for

    # --- internals ------------------------------------------------------------------------------------------------

    def win(self) -> DemWindow:
        """The loaded terrain window; reading it before one is loaded is a contract violation."""
        if self.window is None:
            msg = "no terrain window is loaded"
            raise ContractError(msg)
        elif isinstance(self.window, DemWindow):
            return self.window
        else:
            assert_never(self.window)

    def _win_at(self) -> Done[DemWindow] | Refusal:
        """The loaded terrain, or the refusal of an action before any terrain is loaded: it has no ground to plan on."""
        if self.window is None:
            return Refusal(reason=RefusalReason.OUTSIDE_TERRAIN, detail={})
        elif isinstance(self.window, DemWindow):
            return Done(value=self.window)
        else:
            assert_never(self.window)

    def der(self) -> Derived:
        """The derived design; reading it before the first derive is a contract violation."""
        if self.derived is None:
            msg = "the design has not been derived yet"
            raise ContractError(msg)
        elif isinstance(self.derived, Derived):
            return self.derived
        else:
            assert_never(self.derived)

    def _crossed(self, *, model: Model) -> Model:
        """The design with every station and slope end beside a slope line on it, and a shared node where slopes meet.

        Owner rule: slopes join only by a shared node, so what lies within the merge distance of a slope line lands on
        it as a chain node, and slopes that cross, touch or pass within it of each other share a node there.
        """
        return at_crossings(model=model, window=self.win(), rules=self.rules)

    def _derive(self, *, model: Model, areas: Mapping[str, AreaData]) -> Derived:
        """Derive a design on the loaded terrain, each real lift matched to the loaded resorts that list its feature."""
        homes = cached_homes(
            cache=self.cache,
            model=model,
            areas=areas,
            tol=same_object_tol(rules=self.rules),
            merge_m=self.rules.hubs.merge_m,
        )
        loaded = Loaded(window=self.win(), homes=homes)
        return derive(model=model, loaded=loaded, rules=self.rules, cache=self.cache, progress=self.progress)

    def _derive_named(self, *, model: Model, areas: Mapping[str, AreaData]) -> tuple[Model, Derived]:
        """Name every unnamed object after its nearest place, then derive; the name is the object's from then on.

        The same object thus always keeps its name, through type changes, drags, save and load. The places come from
        the areas the design is loaded with, so a load names its objects after the data it brings.
        """
        crossed = self._crossed(model=model)
        names = object_names(model=crossed, areas=list(areas.values()))
        named = with_names(model=crossed, names=names)
        return named, self._derive(model=named, areas=areas)

    def _commit(self, *, model: Model, undoable: bool, areas: Mapping[str, AreaData]) -> None:
        """Make a model, named after the places of the areas it is loaded with, the session's design.

        A load adds objects and moves none, so the open proposals it touches nothing of stay open.
        """
        named, derived = self._derive_named(model=model, areas=areas)
        kept = self._untouched(after=named)
        self._keep(model=named, derived=derived, undoable=undoable, proposals=kept, accepted=self.accepted)

    def _commit_edit(self, *, model: Model, then: "Callable[[], Response]") -> Response:
        """Commit a user's edit and answer with `then`, or refuse it when it leaves a slope no piste may be.

        A slope steeper over 300 m than black's cap is no piste of any class, so no edit makes one steeper than it was;
        the session stays unchanged. Slopes the edit did not change are not judged here. An edit discards, without
        asking (owner rule), the open proposals it touches; its undo brings them back.
        """
        named, derived = self._derive_named(model=model, areas=self.areas)
        steep = edits.beyond_black(
            before=self.model,
            after=named,
            steep300=(
                {k: v.m.steep300 for k, v in self.der().slopes.items()},
                {k: v.m.steep300 for k, v in derived.slopes.items()},
            ),
            rules=self.rules,
        )
        if isinstance(steep, Refusal):
            return self._refused(r=steep)
        elif steep is None:
            kept = self._untouched(after=named)
            self._keep(model=named, derived=derived, undoable=True, proposals=kept, accepted=self.accepted)
            return then()
        else:
            assert_never(steep)

    def _untouched(self, *, after: Model) -> list[Proposal]:
        """The open proposals an edit leaves as they were, with none of the proposals they build on discarded.

        A proposal attaches to design nodes; an edit touches it where it moves or removes one of them, or changes or
        removes a slope or lift at one of them.
        """
        disturbed = disturbed_nodes(before=self.model, after=after)
        hit = {p.id for p in self.proposals if attachments(proposal=p, accepted=self.accepted) & disturbed}
        gone = with_dependants(proposals=self.proposals, ids=hit)
        return [p for p in self.proposals if p.id not in gone]

    def _keep(
        self, *, model: Model, derived: Derived, undoable: bool, proposals: list[Proposal], accepted: dict[str, str]
    ) -> None:
        """Make a named model and its derivation the session's design, with the proposals that stay open on it."""
        if undoable:
            self.undo_stack.append(
                UndoStep(model=self.model, areas=dict(self.areas), proposals=self.proposals, accepted=self.accepted)
            )
        elif not undoable:
            pass  # the other case leaves everything as it is
        else:
            assert_never(undoable)
        self.model, self.derived = model, derived
        self._open(proposals=proposals, accepted=accepted)
        self.version += 1

    def _open(self, *, proposals: list[Proposal], accepted: dict[str, str]) -> None:
        """The open proposals and the accepted nodes they build on; with none open, nothing builds on an accept."""
        some = bool(proposals)
        if some:
            self.proposals, self.accepted = list(proposals), dict(accepted)
        elif not some:
            self.proposals, self.accepted = [], {}
        else:
            assert_never(some)

    def _core_names(self) -> tuple[str, ...]:
        """The names of the derivation's core areas; none before any terrain is loaded.

        They follow from the derivation and the loaded areas alone, so a state that changes neither, such as the
        answer of Connect or Extend, reuses them and names nothing.
        """
        if self.derived is None:
            return ()
        elif isinstance(self.derived, Derived):
            memo = self.core_memo
            areas = tuple(sorted(self.areas))
            if memo is None or memo.derived is not self.derived or memo.areas != areas:
                inputs = NameInputs(model=self.model, areas=self.areas.values(), index=self.index)
                memo = CoreMemo(
                    derived=self.derived, areas=areas, names=core_names(groups=self.derived.cores, inputs=inputs)
                )
                self.core_memo = memo
            elif isinstance(memo, CoreMemo):
                pass  # the memo holds the names of this derivation and these areas
            else:
                assert_never(memo)
            return memo.names
        else:
            assert_never(self.derived)

    def _placeholder_ids(self) -> list[str]:
        """The objects that hold a placeholder: accepted ones the place rule has not named yet."""
        slopes = [k for k, s in self.model.slopes.items() if s.placeholder]
        return slopes + [k for k, x in self.model.lifts.items() if x.placeholder]

    def _rename(self) -> None:
        """Give every object that holds a placeholder its place name; the derivation keeps all but the names."""
        pending = self._placeholder_ids()
        if pending:
            slopes, lifts = dict(self.model.slopes), dict(self.model.lifts)
            for k in (k for k in pending if k in slopes):
                slopes[k] = replace(slopes[k], name=None, placeholder=False)
            for k in (k for k in pending if k in lifts):
                lifts[k] = replace(lifts[k], name=None, placeholder=False)
            unnamed = replace(self.model, slopes=frozen_map(d=slopes), lifts=frozen_map(d=lifts))
            names = object_names(model=unnamed, areas=list(self.areas.values()))
            given = {**names.slopes, **names.lifts}
            derived = renamed(derived=self.der(), names={k: given[k] for k in pending})
            self.model, self.derived = with_names(model=unnamed, names=names), derived
            self.version += 1
        elif not pending:
            return
        else:
            msg = "unreachable: some object holds a placeholder or none does"
            raise ValueError(msg)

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
                proposals=[
                    proposal_json(p=p, builds_on=self._builds_on(proposal_id=p.id), rules=self.rules)
                    for p in self.proposals
                ],
                core_names=self._core_names(),
            ),
        )

    def _builds_on(self, *, proposal_id: str) -> list[str]:
        """Every open proposal a proposal builds on, also through others, in admission order: what its accept takes."""
        taken = with_dependencies(proposals=self.proposals, ids={proposal_id})
        return [p.id for p in self.proposals if p.id in taken and p.id != proposal_id]

    def _edit_ctx(self, *, window: DemWindow) -> edits.EditContext:
        return edits.EditContext(window=window, rules=self.rules, cache=self.cache)

    def _ok(self, **extra: object) -> Response:
        return {"state": self.state(), **extra}

    @staticmethod
    def _refused(*, r: Refusal) -> Response:
        return {"refused": {"reason": r.reason.value, "detail": r.detail}}

    def _on_held(self, *, ids: list[str], kinds: frozenset[Kind], then: "Callable[[], Response]") -> Response:
        """Carry out an edit on the nodes or objects it names, or refuse it where an edit before it took one away.

        Owner rule: edits queue as fast as they are clicked, so one may name what an edit queued before it removed, as
        an accept may name a proposal an accept before it closed; an id the design never handed out is a broken
        contract.
        """
        holds = [self._holds(object_id=i, kinds=kinds) for i in ids]  # every id checked, so a broken one raises
        held = all(holds)
        if held:
            return then()
        elif not held:
            return self._refused(r=Refusal(reason=RefusalReason.GONE, detail={}))
        else:
            assert_never(held)

    def _holds(self, *, object_id: str, kinds: frozenset[Kind]) -> bool:
        """Whether the design holds a node or object of one of the kinds; False for one it handed out and removed since.

        Raises:
            ContractError: The id names another kind, or one the design never handed out.
        """
        kind = id_kind(object_id=object_id)
        handed = id_number(object_id=object_id) <= self.model.counters[kind.value]
        if kind not in kinds:
            msg = f"{object_id} names a {kind.value}, not a {' or '.join(sorted(k.value for k in kinds))}"
            raise ContractError(msg)
        elif object_id in self._of_kind(kind=kind):
            return True
        elif handed:
            return False  # taken away by an edit before this one
        elif not handed:
            msg = f"the design never handed out {object_id}"
            raise ContractError(msg)
        else:
            assert_never(handed)

    def _of_kind(self, *, kind: Kind) -> Mapping[str, object]:
        """The design's nodes, slopes or lifts by id."""
        if kind == Kind.NODE:
            return self.model.nodes
        elif kind == Kind.SLOPE:
            return self.model.slopes
        elif kind == Kind.LIFT:
            return self.model.lifts
        else:
            assert_never(kind)

    def _commit_model(self, *, res: Done[Model] | Refusal) -> Response:
        """Commit an edit that returns the edited model, or answer its refusal."""
        if res.kind == Outcome.REFUSED:
            return self._refused(r=res)
        elif res.kind == Outcome.DONE:
            return self._commit_edit(model=res.value, then=self._ok)
        else:
            assert_never(res)

    def _commit_result(
        self, *, res: Done[landing.EditResult] | Refusal, then: "Callable[[landing.EditResult], Response]"
    ) -> Response:
        """Commit an edit that creates or moves an object and answer with `then` of it, or answer its refusal."""
        if res.kind == Outcome.REFUSED:
            return self._refused(r=res)
        elif res.kind == Outcome.DONE:
            done = res.value
            return self._commit_edit(model=done.model, then=lambda: then(done))
        else:
            assert_never(res)

    def _set_window(self, *, dem_meta: dict[str, Json], buf: NDArray[np.float32]) -> None:
        w = window_from_meta(meta=dem_meta, values=np.asarray(buf, dtype=np.float32))
        grows = self.window is None or w.covers(other=self.window)
        if not grows:
            msg = "a new terrain mosaic must hold every cell of the loaded one"
            raise ContractError(msg)
        elif grows:
            self.window = w
        else:
            assert_never(grows)

    # --- protocol methods -----------------------------------------------------------------------------------------

    def boot(self, *, index: list[Json]) -> Response:
        """The first state of a fresh session, which keeps the places the search index names."""
        self.index = index_places(rows=index)
        return self._ok()

    def load_areas(self, *, areas: list[Json], dem_meta: dict[str, Json], buf: NDArray[np.float32]) -> Response:
        """Import resorts onto the design so far, on the grown terrain window: only the features of their areas."""
        data = [validate(geojson=a) for a in areas]
        foreign = sorted({a.id for a in data} - set(self.index.own))
        if foreign:
            msg = f"load_areas: {foreign} are no resorts of the search index, the only areas a search loads"
            raise ContractError(msg)
        elif not foreign:
            return self._import(data=data, dem_meta=dem_meta, buf=buf)
        else:
            msg = f"unreachable: foreign areas {foreign}"
            raise ValueError(msg)

    def _import(self, *, data: list[AreaData], dem_meta: dict[str, Json], buf: NDArray[np.float32]) -> Response:
        """Import resorts of the search index onto the design so far, on the grown terrain window."""
        self._set_window(dem_meta=dem_meta, buf=buf)
        # The design so far is kept, whether it started on a blank map or not; the loaded data names the version.
        base = replace(
            self.model,
            alpinfans_version=json_str(value=dem_meta["alpinfans_version"], where="DEM meta alpinfans_version"),
        )
        loaded_before = list(self.areas.values())
        data = with_joining(
            areas=with_inner_stations(areas=data, loaded=loaded_before, window=self.win(), rules=self.rules),
            loaded=loaded_before,
            on=(self.win(), self.rules),
            progress=self.progress,
        )
        load = AreaLoad(areas=data, loaded=list(self.areas.values()))
        imported = import_areas(model=base, load=load, window=self.win(), rules=self.rules, progress=self.progress)
        crossed = self._crossed(model=imported)
        # Owner rule (nodes stand only where they matter): the nodes the import made where just two slope pieces pass
        # through are joined away before the commit derives the walks, but those two lifts need for their walks.
        made = frozenset(crossed.nodes) - frozenset(base.nodes)
        joined = without_passes(model=crossed, made=made, ctx=self._edit_ctx(window=self.win()))
        model = self._with_ways_back(model=joined, made=frozenset(joined.lifts) - frozenset(base.lifts))
        loaded = {**self.areas, **{a.id: a for a in data}}  # import_areas refuses a resort loaded already
        self._commit(model=model, undoable=bool(self.model.resort_ids) or bool(self.model.nodes), areas=loaded)
        self.areas = loaded  # after the commit, so its undo step keeps the areas loaded before
        return self._ok(excluded=sorted({x for a in data for x in a.excluded}))

    def _with_ways_back(self, *, model: Model, made: frozenset[str]) -> Model:
        """The design with every lift the import made set to ride down where the way-back check finds no way back.

        Owner rule: decided on the design's graph once its walks are built, every imported lift alike; it is the
        lift's riding down from then on, held until an edit changes its type.
        """
        window = self.win()
        graph = build_graph(model=model, window=window, rules=self.rules)
        black = extension.design_black(model=model, window=window, rules=self.rules, cache=self.cache)
        down = no_way_back(graph=graph, black=black, lifts=[model.lifts[k] for k in sorted(made)])
        checked = {k: replace(x, rides_down=k in down) for k, x in model.lifts.items() if k in made}
        return replace(model, lifts=frozen_map(d={**model.lifts, **checked}))

    def set_dem(self, *, dem_meta: dict[str, Json], buf: NDArray[np.float32]) -> Response:
        """Grow the terrain window and derive the design on it again."""
        self._set_window(dem_meta=dem_meta, buf=buf)
        self.derived = self._derive(model=self.model, areas=self.areas)
        return self._ok()

    def route_slope(self, *, sketch: list[list[float]]) -> Response:
        """Route a sketch into a new slope; an end drawn beside a slope line lands on it, split there by a new node."""
        win = self._win_at()
        if win.kind == Outcome.REFUSED:
            return self._refused(r=win)
        elif win.kind == Outcome.DONE:
            pts = np.asarray(sketch, dtype=np.float64).reshape(-1, 2)
            drawn = bool(len(pts))
            if drawn:
                first, _, at_a = self._landing(model=self.model, at=pts[0], besides=frozenset())
                model, _, at_b = self._landing(model=first, at=pts[-1], besides=frozenset())
                pts = np.vstack((at_a, pts[1:-1], at_b))
            elif not drawn:
                model = self.model
            else:
                assert_never(drawn)
            res = edits.route_slope(model=model, sketch=pts, window=win.value, rules=self.rules)
            return self._commit_result(res=res, then=lambda done: self._ok(slope_id=done.new_id))
        else:
            assert_never(win)

    def place_lift(self, *, a: list[float], b: list[float], lift_type: str) -> Response:
        """Place a lift of the given type between two clicked stations.

        A station clicked beside a slope's line lands on it, split there by a new node, so the slope reaches it.
        """
        win = self._win_at()
        if win.kind == Outcome.REFUSED:
            return self._refused(r=win)
        elif win.kind == Outcome.DONE:
            first, _, at_a = self._landing(model=self.model, at=np.asarray(a, dtype=np.float64), besides=frozenset())
            model, _, at_b = self._landing(model=first, at=np.asarray(b, dtype=np.float64), besides=frozenset())
            res = edits.place_lift(
                model=model,
                a=at_a,
                b=at_b,
                lift_type=LiftType(lift_type),
                ctx=self._edit_ctx(window=win.value),
            )
            return self._commit_result(res=res, then=lambda done: self._ok(lift_id=done.new_id))
        else:
            assert_never(win)

    def change_lift_type(self, *, lift_id: str, lift_type: str) -> Response:
        """Rebuild a lift as another type between the same stations."""
        return self._on_held(
            ids=[lift_id],
            kinds=_LIFTS,
            then=lambda: self._commit_model(
                res=edits.change_lift_type(
                    model=self.model,
                    lift_id=lift_id,
                    lift_type=LiftType(lift_type),
                    ctx=self._edit_ctx(window=self.win()),
                )
            ),
        )

    def edit(self, *, object_id: str, asked: edits.PropertyEdit) -> Response:
        """Set an object's name, and a slope's difficulty or a lift's capacity, persons and riding down; None keeps it.

        A name comes only once typed, so a stale one never replaces the background naming's; a rename always succeeds,
        also beside a refused capacity or riding down.
        """
        return self._on_held(
            ids=[object_id], kinds=_OBJECTS, then=lambda: self._edited(object_id=object_id, asked=asked)
        )

    def _edited(self, *, object_id: str, asked: edits.PropertyEdit) -> Response:
        """The edit of a held object's properties, its typed name set also beside a refused capacity or riding down."""
        typed = _typed_name(name=asked.name)
        props = replace(asked, name=typed)
        res = edits.edit(model=self.model, object_id=object_id, props=props)
        if res.kind == Outcome.REFUSED:
            return self._renamed_despite(refused=res, object_id=object_id, name=typed)
        elif res.kind == Outcome.DONE:
            return self._commit_named(res=res, object_id=object_id)
        else:
            assert_never(res)

    def _renamed_despite(self, *, refused: Refusal, object_id: str, name: str | None) -> Response:
        """A refused capacity or riding down is refused with its reason, while a typed name is set on its own."""
        if name is None:
            return self._refused(r=refused)
        elif isinstance(name, str):
            props = edits.PropertyEdit(name=name, difficulty=None, capacity=None, persons=None, rides_down=None)
            named = edits.edit(model=self.model, object_id=object_id, props=props)
            return {**self._commit_named(res=named, object_id=object_id), **self._refused(r=refused)}
        else:
            assert_never(name)

    def _commit_named(self, *, res: Done[Model] | Refusal, object_id: str) -> Response:
        """Commit an edit of an object's properties, keeping the derivation where only its name changed."""
        if res.kind == Outcome.REFUSED:
            return self._refused(r=res)
        elif res.kind == Outcome.DONE:
            name_only = self._name_only(edited=res.value, object_id=object_id)
            if name_only:
                # A name feeds no other derived quantity, so the derivation is kept and only the name changes.
                name = own_name(name=_object(model=res.value, object_id=object_id).name, object_id=object_id)
                derived = renamed(derived=self.der(), names={object_id: name})
                self._keep(
                    model=res.value, derived=derived, undoable=True, proposals=self.proposals, accepted=self.accepted
                )
                return self._ok()
            elif not name_only:
                return self._commit_edit(model=res.value, then=self._ok)
            else:
                assert_never(name_only)
        else:
            assert_never(res)

    def _name_only(self, *, edited: Model, object_id: str) -> bool:
        """Whether an edit changed nothing of the object but its name."""
        if object_id in edited.slopes:
            return edited.slopes[object_id].difficulty == self.model.slopes[object_id].difficulty
        elif object_id not in edited.slopes:  # edits.edit has checked that the object is a slope or a lift
            after, before = edited.lifts[object_id], self.model.lifts[object_id]
            kept = (before.capacity, before.persons, before.rides_down)
            return (after.capacity, after.persons, after.rides_down) == kept
        else:
            msg = f"unreachable: {object_id} is a slope or not"
            raise ValueError(msg)

    def delete_object(self, *, object_id: str) -> Response:
        """Delete a slope or a lift."""
        return self._on_held(
            ids=[object_id],
            kinds=_OBJECTS,
            then=lambda: self._commit_edit(
                model=edits.delete_object(model=self.model, object_id=object_id), then=self._ok
            ),
        )

    def move_node(self, *, node_id: str, to: list[float]) -> Response:
        """Move a node; dropped within the merge distance of another node or of a slope's line, it lands on it.

        A slope end or lift station and the dropped node become one node; a drop beside a slope's line splits it there
        at the dropped node, so skiers reach it, or at its chain node within the merge distance along its line.
        """
        return self._on_held(ids=[node_id], kinds=_NODES, then=lambda: self._moved(node_id=node_id, to=to))

    def _moved(self, *, node_id: str, to: list[float]) -> Response:
        """The move of a held node, landed where it was dropped and merged into the node it was dropped on."""
        base, near, target = self._landing(
            model=self.model, at=np.asarray(to, dtype=np.float64), besides=frozenset({node_id})
        )
        res = edits.move_node(
            model=base,
            node_id=node_id,
            to=target,
            ctx=self._edit_ctx(window=self.win()),
        )
        if res.kind == Outcome.REFUSED:
            return self._refused(r=res)
        elif res.kind == Outcome.DONE:
            moved = res.value
            merged = self._merge_drop(model=moved.model, node_id=node_id, near=near)
            if merged.kind == Outcome.REFUSED:
                return self._refused(r=merged)  # the drop would stack two nodes that cannot become one
            elif merged.kind == Outcome.DONE:
                return self._commit_edit(model=merged.value, then=lambda: self._ok(detached=list(moved.detached)))
            else:
                assert_never(merged)
        else:
            assert_never(res)

    def _merge_drop(self, *, model: Model, node_id: str, near: str | None) -> Done[Model] | Refusal:
        """The moved design with the dragged node merged into the node it was dropped on: a drop is a connection.

        A drag whose every slope detached has nothing left to connect and is refused; only the dragged node's own
        objects move, so the node dropped on is still there.
        """
        if near is None:
            return Done(value=model)
        elif node_id not in model.nodes:
            return Refusal(reason=RefusalReason.DROP_NOT_FOLLOWED, detail={})
        elif isinstance(near, str):
            return edits.merge_nodes(model=model, node_ids=[near, node_id], ctx=self._edit_ctx(window=self.win()))
        else:
            assert_never(near)

    def _landing(self, *, model: Model, at: F64, besides: frozenset[str]) -> tuple[Model, str | None, F64]:
        """Where a dragged node or a placed station lands, and the design it lands in.

        On the nearest node within the merge distance, else on the nearest slope's line within it (split there, or on
        its chain node within the merge distance along it), else where it was dropped or clicked.

        Args:
            model: The design.
            at: The drop or the click, lon and lat.
            besides: The nodes it never lands on, nor on their slopes (a dragged node runs along its own slopes).

        Returns:
            The design to edit, the node it lands on (None for none) and its place.
        """
        merge_m = self.rules.hubs.merge_m
        near = edits.nearest_node(model=model, lonlat=at, within=merge_m, besides=besides)
        if isinstance(near, str):
            return model, near, model.nodes[near].lonlat
        elif near is None:
            on = landing.nearest_slope(model=model, lonlat=at, within=merge_m, besides=besides)
            return self._onto_slope(model=model, slope_id=on, at=at)
        else:
            assert_never(near)

    def _onto_slope(self, *, model: Model, slope_id: str | None, at: F64) -> tuple[Model, str | None, F64]:
        """A point beside a slope's line: the node of the slope it lands on, new or a chain node; else no node."""
        if slope_id is None:
            return model, None, at
        elif isinstance(slope_id, str):
            on = landing.insert_node(
                model=model, slope_id=slope_id, at=at, merge_m=self.rules.hubs.merge_m, window=self.win()
            )
            return on.model, on.new_id, on.model.nodes[on.new_id].lonlat
        else:
            assert_never(slope_id)

    def merge_nodes(self, *, node_ids: list[str]) -> Response:
        """Merge nodes into one."""
        return self._on_held(
            ids=node_ids,
            kinds=_NODES,
            then=lambda: self._commit_model(
                res=edits.merge_nodes(model=self.model, node_ids=list(node_ids), ctx=self._edit_ctx(window=self.win()))
            ),
        )

    def delete_nodes(self, *, node_ids: list[str]) -> Response:
        """Delete nodes from their paths."""
        return self._on_held(
            ids=node_ids,
            kinds=_NODES,
            then=lambda: self._commit_model(
                res=edits.delete_nodes(model=self.model, node_ids=list(node_ids), ctx=self._edit_ctx(window=self.win()))
            ),
        )

    def cut_connection(self, *, a: str, b: str) -> Response:
        """Cut the segment joining two adjacent nodes."""
        return self._on_held(
            ids=[a, b],
            kinds=_NODES,
            then=lambda: self._commit_model(
                res=edits.cut_connection(model=self.model, a=a, b_node=b, ctx=self._edit_ctx(window=self.win()))
            ),
        )

    def insert_node(self, *, object_id: str, at: list[float]) -> Response:
        """Split a slope with a new node at a point; within the merge distance of a chain node it is that node."""
        return self._on_held(ids=[object_id], kinds=_SLOPES, then=lambda: self._inserted(slope_id=object_id, at=at))

    def _inserted(self, *, slope_id: str, at: list[float]) -> Response:
        """The node inserted on a held slope, or its chain node within the merge distance, which changes nothing."""
        on = landing.insert_node(
            model=self.model,
            slope_id=slope_id,
            at=np.asarray(at, dtype=np.float64),
            merge_m=self.rules.hubs.merge_m,
            window=self.win(),
        )
        created = on.new_id not in self.model.nodes
        if created:
            return self._commit_edit(model=on.model, then=lambda: self._ok(node_id=on.new_id))
        elif not created:  # the existing node: the design stays as it is, so no undo step records nothing
            return self._ok(node_id=on.new_id)
        else:
            assert_never(created)

    def extend(self, *, lasso: list[list[float]]) -> Generator[RouteBatch, list[F64 | None], Response]:
        """Propose every valid new system inside the lasso."""
        return (yield from self._lasso_tool(lasso=lasso, connecting=False))

    def connect(self, *, lasso: list[list[float]]) -> Generator[RouteBatch, list[F64 | None], Response]:
        """Propose the joining of the networks the lasso touches."""
        return (yield from self._lasso_tool(lasso=lasso, connecting=True))

    def _lasso_tool(
        self, *, lasso: list[list[float]], connecting: bool
    ) -> Generator[RouteBatch, list[F64 | None], Response]:
        """One lasso tool's proposals replace the open ones; the lasso is admitted on its shape and size first."""
        admitted = extension.admit_lasso(
            model=self.model, lasso=np.asarray(lasso, dtype=np.float64), rules=self.rules, connecting=connecting
        )
        if admitted.kind == Outcome.REFUSED:
            return self._refused(r=admitted)
        elif admitted.kind == Outcome.DONE:
            win = self._win_at()
            if win.kind == Outcome.REFUSED:
                return self._refused(r=win)
            elif win.kind == Outcome.DONE:
                inputs = extension.LassoInputs(
                    model=self.model, lasso=admitted.value, window=win.value, rules=self.rules, cache=self.cache
                )
                return (yield from self._propose(inputs=inputs, connecting=connecting))
            else:
                assert_never(win)
        else:
            assert_never(admitted)

    def _propose(
        self, *, inputs: extension.LassoInputs, connecting: bool
    ) -> Generator[RouteBatch, list[F64 | None], Response]:
        """One lasso tool's proposals on the admitted lasso, which replace the open ones."""
        if connecting:
            res = yield from extension.connect(inputs=inputs, progress=self.progress)
        elif not connecting:
            res = yield from extension.extend(inputs=inputs, progress=self.progress)
        else:
            assert_never(connecting)
        if res.kind == Outcome.REFUSED:
            return self._refused(r=res)
        elif res.kind == Outcome.DONE:
            self._open(proposals=res.value, accepted={})
            self.version += 1
            return self._ok()
        else:
            assert_never(res)

    def route_path(self, *, frame: list[float], sketch: list[list[float]], run_class: str) -> Response:
        """One route job of an extension's batch, on this session's terrain window."""
        known = run_class in {c.value for c in RUN_CLASS_ORDER}
        if not known:
            msg = f"route_path: unknown run class {run_class!r}"
            raise ContractError(msg)
        elif known:
            path = class_path(
                window=self.win(),
                frame=LocalFrame(lon0=float(frame[0]), lat0=float(frame[1])),
                sketch_xy=np.asarray(sketch, dtype=np.float64).reshape(-1, 2),
                run_class=RunClass(run_class),
                rules=self.rules,
            )
            return {"path": _rows(path=path)}
        else:
            assert_never(known)

    def accept(self, *, proposal_ids: list[str]) -> Response:
        """Turn proposals into normal objects, each with every open proposal it builds on, in one undo step.

        Owner rule: any proposal can be accepted first. The open ones follow the nodes the crossing merged theirs into.
        Accepts queue as fast as they are clicked, so one whose proposal an accept before it closed is refused.
        """
        known = set(proposal_ids) <= {p.id for p in self.proposals}
        if not known:
            return self._refused(r=Refusal(reason=RefusalReason.PROPOSAL_CLOSED, detail={}))
        elif known:
            taken = with_dependencies(proposals=self.proposals, ids=set(proposal_ids))
            built = accept(model=self.model, proposals=self.proposals, ids=taken, accepted=self.accepted)
            return self._accepted(res=built, ids=frozenset(taken))
        else:
            assert_never(known)

    def _accepted(self, *, res: tuple[Model, dict[str, str]], ids: frozenset[str]) -> Response:
        """The accepted proposals landed on the design, their mapping followed through the crossing, then named."""
        built, mapping = res
        crossed = self._crossed(model=built)
        renames = renamed_nodes(before=built, after=crossed)
        accepted = {**mapping, **{k: renames[v] for k, v in mapping.items() if v in renames}}
        open_props = still_open(
            proposals=[p for p in self.proposals if p.id not in ids], renames=renames, after=crossed, accepted=accepted
        )
        # Each accepted object holds a placeholder at once; name_objects names it after this answer, never before.
        named = with_names(model=crossed, names=_placeholder_names(model=crossed))
        derived = self._derive(model=named, areas=self.areas)
        self._keep(model=named, derived=derived, undoable=True, proposals=open_props, accepted=accepted)
        return self._ok()

    def name_objects(self) -> Response:
        """Rename every object that holds a placeholder after its nearest free place: the step after every accept."""
        self._rename()
        return self._ok()

    def discard_proposals(self, *, proposal_ids: list[str]) -> Response:
        """Drop the given proposals and every proposal built on one of them, which could no longer be accepted.

        A discard queued behind an accept that closed its proposal is refused, as such an accept is.
        """
        known = {p.id for p in self.proposals}
        if not set(proposal_ids) <= known:
            return self._refused(r=Refusal(reason=RefusalReason.PROPOSAL_CLOSED, detail={}))
        elif set(proposal_ids) <= known:
            gone = with_dependants(proposals=self.proposals, ids=set(proposal_ids))
            self._open(proposals=[p for p in self.proposals if p.id not in gone], accepted=self.accepted)
            self.version += 1
            return self._ok(dependants=len(gone) - len(set(proposal_ids)))
        else:
            msg = f"unreachable: proposals {sorted(proposal_ids)} are known or not"
            raise ValueError(msg)

    def close_proposals(self) -> Response:
        """Discard every open proposal, unasked, as the user leaves their lasso tool.

        Owner rule: proposals live only while their tool is open, so no undo brings one back after it either; every
        undo step keeps its design and forgets the proposals open then.
        """
        held = bool(self.proposals) or any(step.proposals for step in self.undo_stack)
        if held:
            self._open(proposals=[], accepted={})
            self.undo_stack = [replace(step, proposals=[], accepted={}) for step in self.undo_stack]
            self.version += 1
        elif not held:
            pass  # no proposal is open or kept for an undo, so the state stays the same version
        else:
            assert_never(held)
        return self._ok()

    def route_plan(self, *, start: str, end: str) -> Response:
        """The best routes between two nodes, per difficulty cap and criterion."""
        d = self.der()
        classes = {sid: info.run_class for sid, info in d.slopes.items()}
        res = plan(graph=d.graph, classes=classes, start=start, end=end)
        if res.kind == Outcome.REFUSED:
            return self._refused(r=res)
        elif res.kind == Outcome.DONE:
            return {"routes": self._routes_json(derived=d, plans=res.value)}
        else:
            assert_never(res)

    def ski_signs(self, *, water: list[Json]) -> Response:
        """The guest's ways out of every node and the lifts each leads to next, for the ski simulator's signs.

        Args:
            water: Per landscape cell under the loaded terrain its name, its box and its water mask, as its file holds
                them; a broken one is a broken contract.
        """
        masks = water_masks(docs=water)
        return ski_signs(
            model=self.model, derived=self.der(), land=(self.win(), masks), rules=self.rules, progress=self.progress
        )

    def _routes_json(
        self, *, derived: Derived, plans: dict[RunClass, dict[Criterion, Route | None]]
    ) -> dict[str, dict[str, object]]:
        """Every planned route as the map draws it, per cap and criterion; None where a cap has none.

        Each route names every criterion of its cap it wins, in criterion order: the same edges are the same route.
        """
        d = derived
        routes: dict[str, dict[str, object]] = {}
        for cap, by in plans.items():
            routes[cap.value] = {}
            for crit, route in by.items():
                if route is None:
                    routes[cap.value][crit.value] = None
                elif isinstance(route, Route):
                    wins = [
                        c.value for c, other in by.items() if isinstance(other, Route) and other.edges == route.edges
                    ]
                    routes[cap.value][crit.value] = _route_json(model=self.model, derived=d, route=route, criteria=wins)
                else:
                    assert_never(route)
        return routes

    def undo(self) -> Response:
        """Restore the design before the last undoable action."""
        if not self.undo_stack:
            return self._refused(r=Refusal(reason=RefusalReason.NOTHING_TO_UNDO, detail={}))
        elif self.undo_stack:
            step = self.undo_stack.pop()
            self.areas = step.areas  # an undone load forgets its areas, so loading them again imports them
            # The id counters are the session's high-water mark, which no undo lowers: an id an undone action handed
            # out is never handed out again, so an edit queued behind the undo that names it is refused as gone.
            counters = {k: max(n, self.model.counters[k]) for k, n in step.model.counters.items()}
            model = replace(step.model, counters=frozen_map(d=counters))
            derived = self._derive(model=model, areas=self.areas)
            # The proposals open before the action, on the nodes accepted then.
            self._keep(model=model, derived=derived, undoable=False, proposals=step.proposals, accepted=step.accepted)
            return self._ok()
        else:
            msg = "unreachable: the undo stack is empty or not"
            raise ValueError(msg)

    def save(self) -> Response:
        """The design's project file; an object saved with its placeholder is named again after the load."""
        return {"project_json": project.save(model=self.model)}

    @staticmethod
    def design_summary(*, project_json: str) -> Response:
        """A design file's resorts and every stored line, checked in full and read before any of its terrain loads."""
        stored = project.parse(text=project_json)
        return {"resort_ids": list(stored.resort_ids), "lines": [ll(a=a) for a in project.stored_lines(model=stored)]}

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
        foreign = sorted(set(stored.resort_ids) - set(self.index.own))
        if {a.id for a in data} != set(stored.resort_ids):
            msg = "the project's resorts and the loaded areas differ"
            raise ContractError(msg)
        elif foreign:
            msg = f"load_project: {foreign} are no resorts of the search index, the only areas a design loads"
            raise ContractError(msg)
        elif dem_meta is None:
            return self._load_empty(stored=stored)
        elif buf is None:
            msg = "load_project: needs the terrain buffer"
            raise ContractError(msg)
        elif isinstance(buf, np.ndarray):
            return self._load_on(stored=stored, data=data, dem_meta=dem_meta, buf=buf)
        else:
            assert_never(buf)

    def _load_empty(self, *, stored: Model) -> Response:
        """A saved design without terrain: only one without any resort or object, which starts the session empty."""
        filled = bool(stored.nodes) or bool(stored.resort_ids)
        if filled:
            msg = "a design with objects needs its terrain window"
            raise ContractError(msg)
        elif not filled:
            self.window, self.model, self.derived = None, stored, None
            self.areas, self.undo_stack, self.proposals, self.accepted = {}, [], [], {}
            self.version += 1
            return self._ok()
        else:
            assert_never(filled)

    def _load_on(
        self, *, stored: Model, data: list[AreaData], dem_meta: dict[str, Json], buf: NDArray[np.float32]
    ) -> Response:
        """A saved design on its terrain window, re-matched to the loaded data."""
        self.window = None
        self._set_window(dem_meta=dem_meta, buf=buf)
        # The areas as a resort import reads them, so the stored design re-matches the very features it was built from.
        data = with_joining(
            areas=with_inner_stations(areas=data, loaded=[], window=self.win(), rules=self.rules),
            loaded=[],
            on=(self.win(), self.rules),
            progress=self.progress,
        )
        project.check_heights(model=stored, window=self.win())
        project.check_ends(model=stored, rules=self.rules)
        model = without_short_lifts(
            model=project.rematch(
                stored=stored,
                areas=data,
                rules=self.rules,
                alpinfans_version=json_str(value=dem_meta["alpinfans_version"], where="DEM meta alpinfans_version"),
            )
        )
        self.areas = {a.id: a for a in data}
        self.undo_stack, self.proposals, self.accepted = [], [], {}  # a loaded design replaces the open proposals too
        self._commit(model=model, undoable=False, areas=self.areas)
        return self._ok()


def _rows(*, path: F64 | None) -> list[list[float]] | None:
    """A routed path as JSON rows, or null where no route exists."""
    if path is None:
        return None
    elif isinstance(path, np.ndarray):
        rows: list[list[float]] = path.tolist()
        return rows
    else:
        assert_never(path)


# The step kinds that ride a lift: each ride is a leg of its own, every other step is skied or walked.
_RIDES = frozenset({EdgeKind.LIFT.value, EdgeKind.LIFT_DOWN.value})


def _route_legs(*, steps: list[dict[str, str | list[list[float]]]]) -> list[dict[str, object]]:
    """The legs a skier reads: each lift ride on its own, and the slopes and walks between two rides as one ski leg.

    Consecutive steps on one object are one part of a ski leg, joined by kind and id and never by name: names are not
    unique, so two adjacent slopes of one name stay two parts.
    """
    legs: list[dict[str, object]] = []
    for is_ride, run in itertools.groupby(steps, key=lambda step: step["kind"] in _RIDES):
        group = list(run)
        if is_ride:
            legs.extend({"kind": step["kind"], "id": step["id"]} for step in group)
        elif not is_ride:
            parts = [part for part, _ in itertools.groupby((step["kind"], step["id"]) for step in group)]
            legs.append({"kind": "ski", "parts": [{"kind": kind, "id": oid} for kind, oid in parts]})
        else:
            assert_never(is_ride)
    return legs


def _route_json(*, model: Model, derived: Derived, route: Route, criteria: list[str]) -> dict[str, object]:
    """One planned route as the map draws it: its 3D line, its steps, its legs and the criteria it wins."""
    g = derived.graph
    steps: list[dict[str, str | list[list[float]]]] = []
    coords: list[list[float]] = []
    for e in route.edges:
        kind = g.edge_kind[e]
        line = edge_line(model=model, derived=derived, edge=e)
        coords += line
        if kind == EdgeKind.SLOPE:
            steps.append({"kind": "slope", "id": g.edge_entity[e]})
        elif kind in {EdgeKind.LIFT, EdgeKind.LIFT_DOWN}:
            steps.append({"kind": kind.value, "id": g.edge_entity[e]})  # a ride down is shown as such
        elif kind == EdgeKind.WALK:
            steps.append({"kind": "walk", "id": "", "coords": line})  # a walk has no object, only its two ends
        else:
            assert_never(kind)
    return {
        "coords": coords,
        "steps": steps,
        "legs": _route_legs(steps=steps),
        "criteria": criteria,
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
        elif key in self.raw:
            self.read.add(key)
            return self.raw[key]
        else:
            msg = f"unreachable: {key!r} is an argument or not"
            raise ValueError(msg)

    def _where(self, *, key: str) -> str:
        return f"{self.method}.{key}"

    def text(self, *, key: str) -> str:
        """A text argument."""
        return json_str(value=self._get(key=key), where=self._where(key=key))

    def opt_text(self, *, key: str) -> str | None:
        """A text argument or null."""
        return json_opt_str(value=self._get(key=key), where=self._where(key=key))

    def opt_run_class(self, *, key: str) -> RunClass | None:
        """A run class name or null."""
        return json_opt_run_class(value=self._get(key=key), where=self._where(key=key))

    def opt_bool(self, *, key: str) -> bool | None:
        """A boolean argument or null."""
        return json_opt_bool(value=self._get(key=key), where=self._where(key=key))

    def opt_number(self, *, key: str) -> float | None:
        """A number argument or null."""
        return json_opt_num(value=self._get(key=key), where=self._where(key=key))

    def opt_count(self, *, key: str) -> int | None:
        """A whole number or null, such as a carrier's persons, which the edit checks against the lift's type."""
        return json_opt_int(value=self._get(key=key), where=self._where(key=key))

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
        elif isinstance(v, bool | int | float | str | list | dict):
            return json_obj(value=v, where=self._where(key=key))
        else:
            assert_never(v)

    def buffer(self) -> NDArray[np.float32]:
        """The terrain buffer the request carries beside its JSON arguments."""
        if self.buf is None:
            msg = f"{self.method}: needs the terrain buffer"
            raise ContractError(msg)
        elif isinstance(self.buf, np.ndarray):
            return self.buf
        else:
            assert_never(self.buf)

    def call(self, *, fn: Callable[[], R]) -> R:
        """Call the method, bound to its keyword arguments, once every argument is read: an unread one is broken.

        The arguments are read before this call, where the method is bound to them, so every one is checked here.
        """
        if self.read != set(self.raw):
            msg = f"{self.method}: arguments {sorted(self.raw)} do not match {sorted(self.read)}"
            raise ContractError(msg)
        elif self.read == set(self.raw):
            return fn()
        else:
            msg = f"unreachable: {self.method} read its arguments or not"
            raise ValueError(msg)


METHODS: dict[str, Callable[[Session, Args], Response]] = {
    "boot": lambda s, q: q.call(fn=partial(s.boot, index=q.objects(key="index"))),
    "load_areas": lambda s, q: q.call(
        fn=partial(s.load_areas, areas=q.objects(key="areas"), dem_meta=q.obj(key="dem_meta"), buf=q.buffer())
    ),
    "set_dem": lambda s, q: q.call(fn=partial(s.set_dem, dem_meta=q.obj(key="dem_meta"), buf=q.buffer())),
    "route_slope": lambda s, q: q.call(fn=partial(s.route_slope, sketch=q.points(key="sketch"))),
    "place_lift": lambda s, q: q.call(
        fn=partial(s.place_lift, a=q.point(key="a"), b=q.point(key="b"), lift_type=q.text(key="type"))
    ),
    "change_lift_type": lambda s, q: q.call(
        fn=partial(s.change_lift_type, lift_id=q.text(key="lift_id"), lift_type=q.text(key="type"))
    ),
    "edit": lambda s, q: q.call(
        fn=partial(
            s.edit,
            object_id=q.text(key="object_id"),
            asked=edits.PropertyEdit(
                name=q.opt_text(key="name"),
                difficulty=q.opt_run_class(key="difficulty"),
                capacity=q.opt_number(key="capacity"),
                persons=q.opt_count(key="persons"),
                rides_down=q.opt_bool(key="rides_down"),
            ),
        )
    ),
    "delete_object": lambda s, q: q.call(fn=partial(s.delete_object, object_id=q.text(key="object_id"))),
    "move_node": lambda s, q: q.call(fn=partial(s.move_node, node_id=q.text(key="node_id"), to=q.point(key="to"))),
    "merge_nodes": lambda s, q: q.call(fn=partial(s.merge_nodes, node_ids=q.texts(key="node_ids"))),
    "delete_nodes": lambda s, q: q.call(fn=partial(s.delete_nodes, node_ids=q.texts(key="node_ids"))),
    "cut_connection": lambda s, q: q.call(fn=partial(s.cut_connection, a=q.text(key="a"), b=q.text(key="b"))),
    "insert_node": lambda s, q: q.call(
        fn=partial(s.insert_node, object_id=q.text(key="object_id"), at=q.point(key="at"))
    ),
    "route_path": lambda s, q: q.call(
        fn=partial(
            s.route_path, frame=q.point(key="frame"), sketch=q.points(key="sketch"), run_class=q.text(key="run_class")
        )
    ),
    "accept": lambda s, q: q.call(fn=partial(s.accept, proposal_ids=q.texts(key="proposal_ids"))),
    "name_objects": lambda s, q: q.call(fn=s.name_objects),
    "discard_proposals": lambda s, q: q.call(fn=partial(s.discard_proposals, proposal_ids=q.texts(key="proposal_ids"))),
    "close_proposals": lambda s, q: q.call(fn=s.close_proposals),
    "route_plan": lambda s, q: q.call(fn=partial(s.route_plan, start=q.text(key="start"), end=q.text(key="end"))),
    "ski_signs": lambda s, q: q.call(fn=partial(s.ski_signs, water=q.objects(key="water"))),
    "undo": lambda s, q: q.call(fn=s.undo),
    "save": lambda s, q: q.call(fn=s.save),
    "design_summary": lambda s, q: q.call(fn=partial(s.design_summary, project_json=q.text(key="project_json"))),
    "load_project": lambda s, q: q.call(
        fn=partial(
            s.load_project,
            project_json=q.text(key="project_json"),
            areas=q.objects(key="areas"),
            dem_meta=q.opt_obj(key="dem_meta"),
            buf=q.buf,  # the terrain buffer, which a design load carries only with its terrain metadata
        )
    ),
}
# Requests that hand out route batches while they run.
STEPPED: dict[str, Callable[[Session, Args], Generator[RouteBatch, list[F64 | None], Response]]] = {
    "extend": lambda s, q: q.call(fn=partial(s.extend, lasso=q.points(key="lasso"))),
    "connect": lambda s, q: q.call(fn=partial(s.connect, lasso=q.points(key="lasso"))),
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
        index=IndexPlaces(places=(), own={}),
        core_memo=None,
    )


def _typed_name(*, name: str | None) -> str | None:
    """The name the user typed, trimmed; None when the edit leaves the name alone. A blank one never arrives."""
    if name is None:
        return None
    elif not name.strip():
        msg = "an empty name never reaches the planner"
        raise ContractError(msg)
    elif name.strip():
        return name.strip()
    else:
        msg = f"unreachable: name {name!r} is blank or not"
        raise ValueError(msg)


def _object(*, model: Model, object_id: str) -> Slope | Lift:
    """The slope or lift of an id; any other id is a broken contract."""
    if object_id in model.slopes:
        return model.slopes[object_id]
    elif object_id not in model.slopes:  # edits.edit has checked that the object is a slope or a lift
        return model.lifts[object_id]
    else:
        msg = f"unreachable: {object_id} is a slope or not"
        raise ValueError(msg)


def _placeholder_names(*, model: Model) -> ObjectNames:
    """A placeholder for every unnamed object of an accepted model, unique among the names the model holds."""
    kinds = {k: Kind.SLOPE for k, s in model.slopes.items() if s.name is None}
    kinds.update({k: Kind.LIFT for k, x in model.lifts.items() if x.name is None})
    held = [s.name for s in model.slopes.values() if s.name is not None]
    held += [x.name for x in model.lifts.values() if x.name is not None]
    given = placeholders(kinds=kinds, held=held)
    return ObjectNames(
        slopes={k: n for k, n in given.items() if k in model.slopes},
        lifts={k: n for k, n in given.items() if k in model.lifts},
        placeholders=frozenset(given),
    )


@dataclass(frozen=True, eq=False)
class UndoStep:
    """The session before an undoable action: its design, the areas loaded then and the proposals open then."""

    model: Model
    areas: dict[str, AreaData]
    proposals: list[Proposal]
    accepted: dict[str, str]


def renamed_nodes(*, before: Model, after: Model) -> dict[str, str]:
    """Each slope end or lift station the crossing merged into another node, to that node.

    Landing an end on a line beside it and sharing crossings replace a node by another one everywhere it is
    referenced; the slopes and lifts keep their ids, so a node's successor is read at its place in them.

    Args:
        before: The model with the proposals accepted.
        after: The same model once crossed.

    Raises:
        ValueError: A node gone from the model was replaced by more than one node.
    """
    gone = set(before.nodes) - set(after.nodes)
    ends = [(x.nodes[j], after.slopes[k].nodes[j]) for k, x in before.slopes.items() for j in (0, -1)]
    stations = [
        pair
        for k, x in before.lifts.items()
        for pair in ((x.bottom, after.lifts[k].bottom), (x.top, after.lifts[k].top))
    ]
    into: dict[str, set[str]] = {}
    for old, new in (pair for pair in [*ends, *stations] if pair[0] in gone):
        into.setdefault(old, set()).add(new)
    unclear = sorted(old for old, news in into.items() if len(news) != 1)
    if unclear:
        msg = f"unreachable: nodes {unclear} replaced by more than one node"
        raise ValueError(msg)
    elif not unclear:
        return {old: news.pop() for old, news in into.items()}
    else:
        msg = "unreachable: some node is replaced unclearly or none is"
        raise ValueError(msg)


def still_open(
    *, proposals: list[Proposal], renames: Mapping[str, str], after: Model, accepted: Mapping[str, str]
) -> list[Proposal]:
    """The proposals an accept leaves open, each design node they name followed to the node it was merged into.

    One that still names a node the crossing removed can no longer be accepted, so it closes with those built on it.

    Args:
        proposals: The proposals not accepted.
        renames: The nodes the crossing merged into others, to those.
        after: The crossed design.
        accepted: Proposal-local node ids to the crossed design's node ids.
    """
    moved = [_following(p=p, renames=renames) for p in proposals]
    lost = {p.id for p in moved if not attachments(proposal=p, accepted=accepted) <= set(after.nodes)}
    gone = with_dependants(proposals=moved, ids=lost)
    return [p for p in moved if p.id not in gone]


def _following(*, p: Proposal, renames: Mapping[str, str]) -> Proposal:
    """A proposal naming, for every design node the crossing merged into another, that node instead."""
    runs = tuple(
        replace(r, start=successor(ref=r.start, renames=renames), end=successor(ref=r.end, renames=renames))
        for r in p.runs
    )
    lifts = tuple(
        replace(x, bottom=successor(ref=x.bottom, renames=renames), top=successor(ref=x.top, renames=renames))
        for x in p.lifts
    )
    return replace(p, runs=runs, lifts=lifts)


def attachments(*, proposal: Proposal, accepted: Mapping[str, str]) -> set[str]:
    """The design nodes a proposal attaches to: those it names, and the accepted nodes of proposals it builds on.

    A node of a proposal not accepted yet is no design node; the dependency on that proposal guards it.
    """
    refs = node_refs(prop=proposal)
    return {ref for ref in refs if ":" not in ref} | {accepted[ref] for ref in refs if ref in accepted}


def disturbed_nodes(*, before: Model, after: Model) -> set[str]:
    """The design nodes an edit moves or removes, and every node of a slope or lift it changes or removes."""
    moved = {
        k
        for k, n in before.nodes.items()
        if k not in after.nodes or (n.lon, n.lat, n.z) != (after.nodes[k].lon, after.nodes[k].lat, after.nodes[k].z)
    }
    slopes = [
        s
        for k, s in before.slopes.items()
        if k not in after.slopes
        or s.nodes != after.slopes[k].nodes
        or not np.array_equal(s.coords, after.slopes[k].coords)
    ]
    lifts = [
        x
        for k, x in before.lifts.items()
        if k not in after.lifts
        or (x.bottom, x.top, x.lift_type) != (after.lifts[k].bottom, after.lifts[k].top, after.lifts[k].lift_type)
    ]
    return moved | {n for s in slopes for n in s.nodes} | {n for x in lifts for n in (x.bottom, x.top)}


@dataclass(frozen=True, eq=False)
class CoreMemo:
    """The core names given for one derivation and the loaded areas."""

    derived: Derived
    areas: tuple[str, ...]
    names: tuple[str, ...]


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
    elif len(answers) == n:
        return [_answer_path(value=a) for a in answers]
    else:
        msg = f"unreachable: {len(answers)} answers to {n} jobs"
        raise ValueError(msg)


def _answer_path(*, value: Json) -> F64 | None:
    """The path one route_path result holds."""
    answer = json_obj(value=value, where="route_path")
    if "path" not in answer:
        msg = f"route_path: an answer holds a path, not {sorted(answer)}"
        raise ContractError(msg)
    elif "path" in answer:
        return _opt_path(value=answer["path"])
    else:
        msg = f"unreachable: an answer holds a path or not, {sorted(answer)}"
        raise ValueError(msg)


def _opt_path(*, value: Json) -> F64 | None:
    """One route_path result's path: its rows, or null where no route exists."""
    if value is None:
        return None
    elif isinstance(value, bool | int | float | str | list | dict):
        return np.asarray(json_rows(value=value, where="route_path"), dtype=np.float64)
    else:
        assert_never(value)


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


def _run(*, session: Session, method: str, args: Args) -> Generator[Batch, str, Response]:
    if method in STEPPED:
        return (yield from _batches(inner=STEPPED[method](session, args)))
    elif method not in STEPPED:
        return METHODS[method](session, args)
    else:
        msg = f"unreachable: {method!r} is stepped or not"
        raise ValueError(msg)


def steps(
    *, session: Session, method: str, args_json: str, buf: NDArray[np.float32] | None
) -> Generator[Batch, str, str]:
    """One worker request: hands out the route batches of an extension, then returns the JSON result string.

    A broken message raises a ContractError. The worker's one entry point.
    """
    known = method in METHODS or method in STEPPED
    if not known:
        msg = f"unknown method {method!r}"
        raise ContractError(msg)
    elif known:
        raw = json_obj(value=load_json(text=args_json), where=f"{method} arguments")
        args = Args(method=method, raw=raw, buf=buf, read=set())
        result = yield from _run(session=session, method=method, args=args)
        return json.dumps(result, allow_nan=False)
    else:
        assert_never(known)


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
