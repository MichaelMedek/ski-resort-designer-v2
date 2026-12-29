# Copyright (c) 2026 Michael Medek
"""Shared fixtures: the learned rules, committed DEM windows and areas, and sessions loaded through the protocol."""

import json
import sys
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import ParamSpec, TypeVar, assert_never

import numpy as np
import pytest
from numpy.typing import NDArray

from skicore.api import Session, dispatch, new_session
from skicore.geo import F64
from skicore.jsonvalue import Json, json_arr, json_num, json_obj, json_str, load_json
from skicore.rules import Rules, load_rules
from skicore.terrain import DemRect, DemWindow
from skicore.terrain_file import cache_path

P = ParamSpec("P")
T = TypeVar("T")
ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "tests" / "fixtures"
HF_DATA = ROOT / "data" / "hf"
# The search index of the local alpinfans dataset, read whole at boot like the app does: it lists every loaded resort.
INDEX = HF_DATA / "index.json"
DEM_DOWNLOAD = ".venv/bin/python -c 'from skicore.terrain_file import ensure_cached; ensure_cached()'"
HF_DOWNLOAD = (
    '.venv/bin/python -c "from huggingface_hub import snapshot_download; '
    "snapshot_download('MichaelMedek/alpinfans_ski_areas', repo_type='dataset', local_dir='data/hf')\""
)


def pytest_sessionstart(session: pytest.Session) -> None:
    """The suite needs the cached EuroDEM and the local alpinfans dataset; a missing one stops it with its download."""
    del session
    missing = []
    if not cache_path().is_file():
        missing.append(
            f"the cached EuroDEM file {cache_path()} (MichaelMedek/alps_eurodem, about 300 MB): {DEM_DOWNLOAD}"
        )
    elif cache_path().is_file():
        pass  # the other case leaves everything as it is
    else:
        msg = "unreachable: the condition holds or not"
        raise ValueError(msg)
    if not (HF_DATA / "index.json").is_file():
        missing.append(f"the alpinfans dataset in {HF_DATA} (MichaelMedek/alpinfans_ski_areas): {HF_DOWNLOAD}")
    elif (HF_DATA / "index.json").is_file():
        pass  # the other case leaves everything as it is
    else:
        msg = "unreachable: the condition holds or not"
        raise ValueError(msg)
    if missing:
        pytest.exit(
            "Download once from Hugging Face, then rerun:\n" + "\n".join(f"- {m}" for m in missing), returncode=2
        )
    elif not missing:
        pass  # the other case leaves everything as it is
    else:
        msg = "unreachable: missing holds some or none"
        raise ValueError(msg)


sys.path.insert(0, str(ROOT / "scripts"))

# The module fixtures every test that uses one shares; each is a Hochzeiger Extend, accept or Connect of minutes.
SHARED_FIXTURES: set[str] = set()


def shared_fixture(function: Callable[P, T]) -> object:
    """A module fixture whose tests run on one xdist worker, so `--dist loadgroup` builds it once per run.

    Args:
        function: The fixture function.
    """
    SHARED_FIXTURES.add(function.__name__)
    return pytest.fixture(scope="module")(function)


def _linked(*, sets: list[frozenset[str]]) -> list[frozenset[str]]:
    """The unions of the sets that share a member, directly or through further sets."""
    out: list[frozenset[str]] = []
    for names in sets:
        touching = [c for c in out if c & names]
        out = [*(c for c in out if not c & names), names.union(*touching)]
    return out


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Every test of a shared fixture joins one xdist group with the other tests of its file that use it.

    A test that uses several links their groups, so each shared fixture is built once per run, not once per worker.
    """
    used = [
        (item, item.path.name, frozenset(item.fixturenames) & SHARED_FIXTURES)
        for item in items
        if isinstance(item, pytest.Function)
    ]
    shared = [(item, file, names) for item, file, names in used if names]
    groups = {file: _linked(sets=[n for _, f, n in shared if f == file]) for file in {f for _, f, _ in shared}}
    for item, file, names in shared:
        group = next(g for g in groups[file] if names <= g)
        item.add_marker(pytest.mark.xdist_group(name=f"{file}:{'+'.join(sorted(group))}"))


class J:
    """A strict view of one decoded protocol value: every access names the shape the test expects, or raises."""

    __slots__ = ("value", "where")

    def __init__(self, *, value: Json, where: str) -> None:
        self.value = value
        self.where = where

    def __getitem__(self, key: str | int) -> "J":
        if isinstance(key, str):
            return J(value=json_obj(value=self.value, where=self.where)[key], where=f"{self.where}.{key}")
        elif isinstance(key, int):
            return J(value=json_arr(value=self.value, where=self.where)[key], where=f"{self.where}[{key}]")
        else:
            assert_never(key)

    def __contains__(self, key: str) -> bool:
        return key in json_obj(value=self.value, where=self.where)

    def __len__(self) -> int:
        if isinstance(self.value, dict):
            return len(self.value)
        elif not isinstance(self.value, dict):
            return len(json_arr(value=self.value, where=self.where))
        else:
            assert_never(self.value)

    def __iter__(self) -> Iterator["J"]:
        return iter(self.items)

    def __bool__(self) -> bool:
        return bool(self.value)

    @property
    def items(self) -> list["J"]:
        """The elements of an array."""
        return [
            J(value=v, where=f"{self.where}[{i}]") for i, v in enumerate(json_arr(value=self.value, where=self.where))
        ]

    def keys(self) -> set[str]:
        """The keys of an object."""
        return set(json_obj(value=self.value, where=self.where))

    @property
    def num(self) -> float:
        """A number."""
        return json_num(value=self.value, where=self.where)

    @property
    def text(self) -> str:
        """A string."""
        return json_str(value=self.value, where=self.where)

    @property
    def is_null(self) -> bool:
        """Whether the value is JSON null."""
        return self.value is None

    @property
    def floats(self) -> F64:
        """A (nested) array of numbers."""
        return np.asarray(self.value, dtype=np.float64)


def decoded(*, text: str, where: str) -> J:
    """A JSON document as a strict view."""
    return J(value=load_json(text=text), where=where)


@pytest.fixture(scope="session")
def rules_text() -> str:
    return (ROOT / "rules.json").read_text(encoding="utf-8")


@pytest.fixture(scope="session")
def rules(rules_text: str) -> Rules:
    return load_rules(text=rules_text)


def load_window(*, name: str) -> DemWindow:
    d = np.load(FIX / f"win_{name}.npz")
    values: NDArray[np.float32] = d["values"].astype(np.float32)
    row0: NDArray[np.int64] = d["row0"]
    col0: NDArray[np.int64] = d["col0"]
    return DemWindow(rects=(DemRect(values=values, row0=int(row0), col0=int(col0)),))


def load_area(*, name: str) -> dict[str, Json]:
    where = f"area_{name}.geojson"
    return json_obj(value=load_json(text=(FIX / where).read_text(encoding="utf-8")), where=where)


def load_index() -> list[Json]:
    return json_arr(value=load_json(text=INDEX.read_text(encoding="utf-8")), where=INDEX.name)


def spare_resort_ids() -> tuple[str, str]:
    """Two resorts of the search index no fixture loads: a test's extra loaded areas, as a search only loads resorts."""
    rows = load_index()
    return (
        json_str(value=json_arr(value=rows[-1], where="index row")[0], where="index id"),
        json_str(value=json_arr(value=rows[-2], where="index row")[0], where="index id"),
    )


def booted_session(*, rules_text: str) -> Session:
    """A fresh session booted with the fixture search index."""
    s = new_session(rules_json=rules_text, progress=no_progress)
    call(session=s, method="boot", args={"index": load_index()}, buf=None)
    return s


def call(*, session: Session, method: str, args: Mapping[str, object], buf: NDArray[np.float32] | None) -> J:
    """One request exactly as the worker sends it: JSON in, JSON out."""
    return decoded(text=dispatch(session=session, method=method, args_json=json.dumps(args), buf=buf), where=method)


def meta_of(*, win: DemWindow) -> dict[str, object]:
    return {**win.meta(), "alpinfans_version": "test"}


def no_progress(stage: str, pct: float) -> None:
    """The progress callback of a session nobody watches."""
    del stage, pct


def loaded_session(*, rules_text: str, areas: list[dict[str, Json]], win: DemWindow) -> Session:
    s = booted_session(rules_text=rules_text)
    out = call(session=s, method="load_areas", args={"areas": areas, "dem_meta": meta_of(win=win)}, buf=win.buffer())
    assert "state" in out, out.value
    return s


def pair_session(*, rules_text: str) -> Session:
    """The two neighbouring fixture resorts, Lermoos and Biberwier, loaded on the terrain round both."""
    return loaded_session(
        rules_text=rules_text,
        areas=[load_area(name="lermoos"), load_area(name="biberwier")],
        win=load_window(name="pair"),
    )


@pytest.fixture
def hochzeiger(rules_text: str) -> Session:
    return loaded_session(
        rules_text=rules_text, areas=[load_area(name="hochzeiger")], win=load_window(name="hochzeiger")
    )
