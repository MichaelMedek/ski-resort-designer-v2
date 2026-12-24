# Copyright (c) 2026 Michael Medek
"""Cut the small committed test fixtures from the local dataset build and the cached DEM (laptop only).

python scripts/make_fixtures.py
"""

import json
from typing import TYPE_CHECKING, assert_never

import imagecodecs
import numpy as np
from sets import HF_DIR, ROOT, area_bounds, report

from skicore.constants import DEM_WIDTH
from skicore.jsonvalue import Json, json_arr, json_nums, json_obj, json_str, load_json
from skicore.terrain import Bounds, cell_range
from skicore.terrain_file import cache_path, read_header, read_window

if TYPE_CHECKING:
    from numpy.typing import NDArray
elif not TYPE_CHECKING:
    pass  # the names serve only as annotations, so nothing is imported at run time
else:
    assert_never(TYPE_CHECKING)

FIX = ROOT / "tests" / "fixtures"
# Two neighbouring resorts with a valley between them, and one resort on its own (alpinfans ids, data version below).
AREAS = {
    "hochzeiger": "f3b4e79c767462bfb7b253fd94d2840cc52d7e1a",
    "lermoos": "d5a7de306263a468a29d6d1c9fa093ed27b6452d",
    "biberwier": "8f63ee82162e69c39d10e6a73b73d005b4028fcd",
}
NODATA_BOUNDS = Bounds(west=7.98, south=42.99, east=8.02, north=43.01)  # straddles a no-data edge of the published file
STRIP_ROWS = 4  # the strips of the decoder test, saved as raw0 to raw3
POSITION_DIMS = 2  # a dataset position is [lon, lat]
SAMPLE = np.dtype(np.int16).newbyteorder("<")  # the published file's little-endian 16-bit samples


def _area(*, area_id: str) -> dict[str, Json]:
    text = (HF_DIR / "areas" / area_id[:2] / f"{area_id}.geojson").read_text()
    return json_obj(value=load_json(text=text), where=area_id)


def _box(*, doc: dict[str, Json]) -> list[float]:
    return json_nums(value=doc["bbox"], where="bbox")


def _window(*, name: str, bounds: Bounds) -> None:
    (r,) = read_window(path=cache_path(), bounds=bounds).rects  # one bounding box reads as one rectangle
    np.savez_compressed(FIX / f"win_{name}.npz", values=r.values, row0=r.row0, col0=r.col0)


def _strips() -> None:
    """Raw LZW strips of a few rows plus the reference decode (independent tifffile/imagecodecs) for bit-exactness."""
    path = cache_path()
    header = read_header(path=path)
    row0, _, _, _ = cell_range(bounds=Bounds(west=10.75, south=47.14, east=10.80, north=47.15))
    rows = list(range(row0, row0 + STRIP_ROWS))
    raw: list[NDArray[np.uint8]] = []
    ref: list[NDArray[np.int16]] = []
    with path.open("rb") as f:
        for r in rows:
            f.seek(header.strip_offsets.item(r))
            data = f.read(header.strip_counts.item(r))
            raw.append(np.frombuffer(data, dtype=np.uint8))
            ref.append(np.frombuffer(imagecodecs.lzw_decode(data), dtype=SAMPLE)[:DEM_WIDTH])
    raw0, raw1, raw2, raw3 = raw
    np.savez_compressed(
        FIX / "strips.npz",
        rows=np.asarray(rows, dtype=np.int64),
        ref=np.stack(ref),
        raw0=raw0,
        raw1=raw1,
        raw2=raw2,
        raw3=raw3,
    )
    with path.open("rb") as f:
        (FIX / "dem_header.bin").write_bytes(f.read(1 << 20))


def _check_positions(*, feature: Json, where: str) -> None:
    """Every position of a fixture line is [lon, lat], as the area contract requires.

    Args:
        feature: One GeoJSON feature.
        where: The area named in the error.

    Raises:
        ValueError: The geometry is no line.
        SystemExit: A position is not [lon, lat].
    """
    g = json_obj(value=json_obj(value=feature, where=where)["geometry"], where=where)
    coords = json_arr(value=g["coordinates"], where=where)
    kind = json_str(value=g["type"], where=where)
    parts: list[Json]
    if kind == "LineString":
        parts = [coords]
    elif kind == "MultiLineString":
        parts = coords
    elif kind not in {"LineString", "MultiLineString"}:
        msg = f"{where}: geometry type {kind} is neither LineString nor MultiLineString"
        raise ValueError(msg)
    else:
        msg = f"unreachable: geometry type {kind} is a line, several or neither"
        raise ValueError(msg)
    for part in parts:
        flat = all(len(json_arr(value=p, where=where)) == POSITION_DIMS for p in json_arr(value=part, where=where))
        if not flat:
            msg = f"{where}: a position is not [lon, lat]"
            raise SystemExit(msg)
        elif flat:
            continue
        else:
            assert_never(flat)


def main() -> None:
    """Write the area, terrain window, strip and header fixtures."""
    FIX.mkdir(parents=True, exist_ok=True)
    docs = {k: _area(area_id=v) for k, v in AREAS.items()}
    for k, d in docs.items():
        for f in json_arr(value=d["features"], where=k):
            _check_positions(feature=f, where=k)
        (FIX / f"area_{k}.geojson").write_text(json.dumps(d, indent=4, ensure_ascii=False) + "\n")
    _window(name="hochzeiger", bounds=area_bounds(boxes=[_box(doc=docs["hochzeiger"])]))
    _window(name="pair", bounds=area_bounds(boxes=[_box(doc=docs["lermoos"]), _box(doc=docs["biberwier"])]))
    _window(name="nodata", bounds=NODATA_BOUNDS)
    _strips()
    version = json_obj(value=load_json(text=(HF_DIR / "version.json").read_text()), where="version.json")
    alpinfans = json_str(value=version["alpinfans_version"], where="version.json")
    (FIX / "README.md").write_text(
        f"Test fixtures cut by `scripts/make_fixtures.py` from alpinfans data version {alpinfans} "
        "and the published EuroDEM file.\n"
    )
    total = sum(p.stat().st_size for p in FIX.iterdir())
    report(line=f"fixtures: {total / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
elif __name__ != "__main__":
    pass  # the other case leaves everything as it is
else:
    msg = "unreachable: the condition holds or not"
    raise ValueError(msg)
