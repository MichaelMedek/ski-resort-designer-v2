# Copyright (c) 2026 Michael Medek
"""CPython reader of the published alps_dem.tif (learning and tests only; the worker never imports it).

The file is read exactly as published: a cached copy, its IFD checked against the documented facts, and only the
strips of the needed rows decoded with the same TIFF-LZW algorithm as the browser.
"""

import os
import struct
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final, assert_never, cast

import numpy as np
import platformdirs  # dev extra, laptop only
from numpy.typing import NDArray

from skicore.constants import (
    DEM_BITS,
    DEM_CELL_ARCSEC,
    DEM_COMPRESSION_LZW,
    DEM_DOWNLOAD_CHUNK,
    DEM_DOWNLOAD_TIMEOUT_S,
    DEM_HEIGHT,
    DEM_NODATA,
    DEM_PREDICTOR_NONE,
    DEM_SAMPLE_FORMAT_INT,
    DEM_TIE_X_ARCSEC,
    DEM_TIE_Y_ARCSEC,
    DEM_URL,
    DEM_WIDTH,
)
from skicore.errors import ContractError
from skicore.terrain import Bounds, DemRect, DemWindow, cell_range

if TYPE_CHECKING:
    import http.client
elif not TYPE_CHECKING:
    pass  # the names serve only as annotations, so nothing is imported at run time
else:
    assert_never(TYPE_CHECKING)

APP_DIR = "AlpinArchitect"
HTTPS: Final = "https://"
# TIFF facts: an IFD entry stores its values inline when they fit into its 4-byte value field.
TIFF_INLINE_BYTES: Final = 4
TAG_WIDTH: Final = 256
TAG_HEIGHT: Final = 257
TAG_BITS: Final = 258
TAG_COMPRESSION: Final = 259
TAG_STRIP_OFFSETS: Final = 273
TAG_ROWS_PER_STRIP: Final = 278
TAG_STRIP_COUNTS: Final = 279
TAG_PREDICTOR: Final = 317
TAG_SAMPLE_FORMAT: Final = 339
TAG_PIXEL_SCALE: Final = 33550
TAG_TIE_POINT: Final = 33922
TAG_GDAL_NODATA: Final = 42113
REQUIRED_TAGS: Final = (
    TAG_WIDTH,
    TAG_HEIGHT,
    TAG_BITS,
    TAG_COMPRESSION,
    TAG_STRIP_OFFSETS,
    TAG_ROWS_PER_STRIP,
    TAG_STRIP_COUNTS,
    TAG_PREDICTOR,
    TAG_SAMPLE_FORMAT,
    TAG_PIXEL_SCALE,
    TAG_TIE_POINT,
    TAG_GDAL_NODATA,
)
# TIFF LZW: 9-bit codes after a clear, at most 12 bits, clear and end codes right after the 256 literals.
LZW_CLEAR: Final = 256
LZW_END: Final = 257
LZW_MIN_WIDTH: Final = 9
LZW_MAX_WIDTH: Final = 12
LZW_FIRST_FREE: Final = 258


def cache_path() -> Path:
    """The cached DEM path.

    Returns:
        <user_data_dir>/AlpinArchitect/data/alps_dem.tif, or $SKIRESORT_DATA_ROOT/data/alps_dem.tif when set.
    """
    root = os.environ.get("SKIRESORT_DATA_ROOT")  # the documented override, absent by default
    if isinstance(root, str):
        return Path(root) / "data" / "alps_dem.tif"
    elif root is None:
        return Path(platformdirs.user_data_dir(APP_DIR, appauthor=False)) / "data" / "alps_dem.tif"
    else:
        assert_never(root)


def ensure_cached() -> Path:
    """Stream the published file once in 8 KB chunks.

    It only appears under its name once complete, so an existing file is the complete file and is never fetched again.

    Returns:
        The path of the complete cached file.
    """
    path = cache_path()
    cached = path.exists()
    if cached:
        return path
    elif not cached:
        return _download(path=path)
    else:
        assert_never(cached)


def _download(*, path: Path) -> Path:
    """Stream the published file to a part file and give it its name once it holds every byte.

    Raises:
        ContractError: The DEM URL is not HTTPS, or the download is incomplete or unverifiable.
    """
    https = DEM_URL.startswith(HTTPS)
    if not https:
        msg = f"the DEM URL {DEM_URL} is not an HTTPS URL"
        raise ContractError(msg)
    elif https:
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        total = _stream(part=part)
        complete = part.stat().st_size == total
        if not complete:
            msg = f"DEM download has {part.stat().st_size} bytes, expected {total}"
            raise ContractError(msg)
        elif complete:
            part.replace(path)
            return path
        else:
            assert_never(complete)
    else:
        assert_never(https)


def _stream(*, part: Path) -> int:
    """Stream the published file into the part file in chunks; its announced length, so completeness can be checked."""
    # urlopen is typed loosely; an https URL always answers with an HTTPResponse.
    response = cast(
        "http.client.HTTPResponse",
        urllib.request.urlopen(f"https://{DEM_URL.removeprefix(HTTPS)}", timeout=DEM_DOWNLOAD_TIMEOUT_S),
    )
    with response as r, part.open("wb") as f:
        length = r.headers["Content-Length"]
        if length is None:
            msg = f"the DEM download {DEM_URL} sends no Content-Length, so completeness cannot be checked"
            raise ContractError(msg)
        elif isinstance(length, str):
            total = int(length)
            while chunk := r.read(DEM_DOWNLOAD_CHUNK):
                f.write(chunk)
            return total
        else:
            assert_never(length)


@dataclass(frozen=True)
class TiffHeader:
    """The strip table of the DEM: one LZW strip per row."""

    strip_offsets: NDArray[np.int64]  # (rows,)
    strip_counts: NDArray[np.int64]


def _ifd(*, data: bytes) -> dict[int, tuple[int, int, int]]:
    """Read the first IFD of a little-endian classic TIFF.

    Args:
        data: The leading bytes of the file, holding the first IFD.

    Returns:
        Tag -> (type, count, value-or-offset).

    Raises:
        ContractError: The file is not a little-endian classic TIFF.
    """
    if data[:4] != b"II*\x00":
        msg = "DEM is not a little-endian classic TIFF"
        raise ContractError(msg)
    elif data[:4] == b"II*\x00":
        (off,) = cast("tuple[int]", struct.unpack_from("<I", data, 4))
        (n,) = cast("tuple[int]", struct.unpack_from("<H", data, off))
        tags: dict[int, tuple[int, int, int]] = {}
        for k in range(n):
            tag, typ, cnt, val = cast("tuple[int, int, int, int]", struct.unpack_from("<HHII", data, off + 2 + 12 * k))
            tags[tag] = (typ, cnt, val)
        return tags
    else:
        msg = "unreachable: the file is a little-endian classic TIFF or not"
        raise ValueError(msg)


def _values(*, data: bytes, entry: tuple[int, int, int]) -> list[float]:
    typ, cnt, val = entry
    size = {3: 2, 4: 4, 12: 8, 2: 1}[typ]
    fmt = {3: "H", 4: "I", 12: "d", 2: "B"}[typ]
    if size * cnt <= TIFF_INLINE_BYTES:
        raw = struct.pack("<I", val)[: size * cnt]
    elif size * cnt > TIFF_INLINE_BYTES:
        raw = data[val : val + size * cnt]
    else:
        msg = "unreachable: a TIFF value fits inline or not"
        raise ValueError(msg)
    return list(cast("tuple[float, ...]", struct.unpack(f"<{cnt}{fmt}", raw)))


def _ascii(*, data: bytes, entry: tuple[int, int, int]) -> str:
    """An ASCII tag value without its trailing NULs, read inline or from its offset."""
    _, cnt, val = entry
    if cnt > TIFF_INLINE_BYTES:
        return bytes(data[val : val + cnt]).rstrip(b"\x00").decode()
    elif cnt <= TIFF_INLINE_BYTES:
        return struct.pack("<I", val)[:cnt].rstrip(b"\x00").decode()
    else:
        msg = "unreachable: an ASCII value fits inline or not"
        raise ValueError(msg)


def read_header(*, path: Path) -> TiffHeader:
    """Parse the IFD and assert the documented facts of the file.

    Args:
        path: The cached DEM file.

    Raises:
        ContractError: Any deviation from the documented facts.
    """
    with path.open("rb") as fh:
        data = fh.read(1 << 20)
    tags = _ifd(data=data)
    missing = next((need for need in REQUIRED_TAGS if need not in tags), None)
    if isinstance(missing, int):
        msg = f"DEM header lacks tag {missing}"
        raise ContractError(msg)
    elif missing is None:
        _check_facts(data=data, tags=tags)
        _check_grid(data=data, tags=tags)
        _check_nodata(data=data, tags=tags)
        return _strips(data=data, tags=tags)
    else:
        assert_never(missing)


def _check_facts(*, data: bytes, tags: dict[int, tuple[int, int, int]]) -> None:
    """The documented size, sample layout and compression of the file."""

    def one(*, tag: int) -> float:
        return _values(data=data, entry=tags[tag])[0]

    facts = {
        "width": (one(tag=TAG_WIDTH), DEM_WIDTH),
        "height": (one(tag=TAG_HEIGHT), DEM_HEIGHT),
        "bits": (one(tag=TAG_BITS), DEM_BITS),
        "compression": (one(tag=TAG_COMPRESSION), DEM_COMPRESSION_LZW),
        "rows per strip": (one(tag=TAG_ROWS_PER_STRIP), 1),
        "predictor": (one(tag=TAG_PREDICTOR), DEM_PREDICTOR_NONE),
        "sample format": (one(tag=TAG_SAMPLE_FORMAT), DEM_SAMPLE_FORMAT_INT),
    }
    differs = next(((name, got, want) for name, (got, want) in facts.items() if got != want), None)
    if isinstance(differs, tuple):
        name, got, want = differs
        msg = f"DEM {name} is {got}, documented {want}"
        raise ContractError(msg)
    elif differs is None:
        return
    else:
        assert_never(differs)


def _check_grid(*, data: bytes, tags: dict[int, tuple[int, int, int]]) -> None:
    """The documented cell size and tie point of the grid."""
    scale = _values(data=data, entry=tags[TAG_PIXEL_SCALE])
    tie = _values(data=data, entry=tags[TAG_TIE_POINT])
    documented = scale[:2] == [DEM_CELL_ARCSEC, DEM_CELL_ARCSEC] and tie[3:5] == [DEM_TIE_X_ARCSEC, DEM_TIE_Y_ARCSEC]
    if not documented:
        msg = f"DEM grid {scale[:2]} / tie {tie[3:5]} differs from the documented one"
        raise ContractError(msg)
    elif documented:
        return
    else:
        assert_never(documented)


def _check_nodata(*, data: bytes, tags: dict[int, tuple[int, int, int]]) -> None:
    """The documented no-data value."""
    nodata = _ascii(data=data, entry=tags[TAG_GDAL_NODATA])
    if int(nodata) != DEM_NODATA:
        msg = f"DEM no-data is {nodata}, documented {DEM_NODATA}"
        raise ContractError(msg)
    elif int(nodata) == DEM_NODATA:
        return
    else:
        msg = "unreachable: the no-data value is the documented one or not"
        raise ValueError(msg)


def _strips(*, data: bytes, tags: dict[int, tuple[int, int, int]]) -> TiffHeader:
    """The strip table, one strip per row."""
    offsets = np.asarray(_values(data=data, entry=tags[TAG_STRIP_OFFSETS]), dtype=np.int64)
    counts = np.asarray(_values(data=data, entry=tags[TAG_STRIP_COUNTS]), dtype=np.int64)
    per_row = offsets.size == DEM_HEIGHT and counts.size == DEM_HEIGHT
    if not per_row:
        msg = "DEM strip tables do not hold one strip per row"
        raise ContractError(msg)
    elif per_row:
        return TiffHeader(strip_offsets=offsets, strip_counts=counts)
    else:
        assert_never(per_row)


def _codes(*, data: bytes) -> list[int]:
    """The LZW code stream (MSB-first).

    The width follows the decoder's table size, which grows by one per code except for the first code after a clear;
    with early change it widens when the next entry would not fit.

    Args:
        data: One compressed strip.

    Returns:
        Every code up to and including the end code.

    Raises:
        ContractError: The strip ends early or overflows the 12-bit table.
    """
    out: list[int] = []
    bits = acc = pos = 0
    width, size, first = LZW_MIN_WIDTH, LZW_FIRST_FREE, True
    n = len(data)
    while width <= LZW_MAX_WIDTH:
        while bits < width and pos < n:
            acc = ((acc << 8) | data[pos]) & 0xFFFFFFFF
            pos += 1
            bits += 8
        if bits < width:
            msg = "LZW strip ends without an end code"
            raise ContractError(msg)
        elif bits >= width:
            bits -= width
            code = (acc >> bits) & ((1 << width) - 1)
            out.append(code)
            if code == LZW_END:
                return out
            elif code == LZW_CLEAR:
                width, size, first = LZW_MIN_WIDTH, LZW_FIRST_FREE, True
            elif code != LZW_CLEAR:
                size += not first  # the first code after a clear adds no table entry
                first = False
                width += size + 1 >= (1 << width)  # early change: one bit more once the next entry would not fit
            else:
                msg = "unreachable: a code is the end, a clear or an entry"
                raise ValueError(msg)
        else:
            msg = "unreachable: the strip holds the next code or ends early"
            raise ValueError(msg)
    # The table outgrew 12-bit codes: a width beyond the maximum is the overflow.
    msg = "LZW table overflow without a clear code"
    raise ContractError(msg)


def lzw_decode(*, data: bytes, size: int) -> bytes:
    """TIFF LZW: MSB-first codes of 9-12 bits with early change, clear code 256, end code 257.

    Args:
        data: One compressed strip.
        size: The decoded strip size in bytes.

    Returns:
        The decoded strip, exactly `size` bytes.

    Raises:
        ContractError: An invalid code, or a strip that decodes to more or fewer than `size` bytes.
    """
    out = bytearray()
    table: list[bytes] = [*(bytes([i]) for i in range(LZW_CLEAR)), b"", b""]
    prev = b""
    for code in _codes(data=data)[:-1]:  # the stream ends in its one end code
        if code == LZW_CLEAR:
            del table[LZW_FIRST_FREE:]
            prev = b""
        elif code != LZW_CLEAR:
            if code < len(table):
                entry = table[code]
                if prev:
                    table.append(prev + entry[:1])
                elif not prev:
                    pass  # the other case leaves everything as it is
                else:
                    assert_never(prev)
            elif code == len(table) and prev:
                entry = prev + prev[:1]
                table.append(entry)
            elif code > len(table) or (code == len(table) and not prev):
                msg = f"invalid LZW code {code} at table size {len(table)}"
                raise ContractError(msg)
            else:
                msg = "unreachable: an LZW code is in the table, the next free one or beyond"
                raise ValueError(msg)
            out += entry
            prev = entry
        else:
            msg = "unreachable: a code is the end, a clear or an entry"
            raise ValueError(msg)
    return _exactly(out=out, size=size)


def _exactly(*, out: bytearray, size: int) -> bytes:
    """The decoded strip, which holds exactly the strip size."""
    if len(out) != size:
        msg = f"LZW strip decodes to {len(out)} bytes, expected exactly {size}"
        raise ContractError(msg)
    elif len(out) == size:
        return bytes(out)
    else:
        msg = "unreachable: the strip decodes to its size or not"
        raise ValueError(msg)


def read_window(*, path: Path, bounds: Bounds) -> DemWindow:
    """Decode the DEM cells needed for bilinear sampling inside the bounds.

    Args:
        path: The cached DEM file.
        bounds: The lon/lat bounds to cover.

    Returns:
        The window, NaN for no-data.
    """
    header = read_header(path=path)
    row0, row1, col0, col1 = cell_range(bounds=bounds)
    start = header.strip_offsets.item(row0)
    end = header.strip_offsets.item(row1 - 1) + header.strip_counts.item(row1 - 1)
    with path.open("rb") as fh:
        fh.seek(start)
        blob = fh.read(end - start)
    values = np.empty((row1 - row0, col1 - col0), dtype=np.float32)
    for k, r in enumerate(range(row0, row1)):
        a = header.strip_offsets.item(r) - start
        raw = lzw_decode(data=blob[a : a + header.strip_counts.item(r)], size=2 * DEM_WIDTH)
        row = np.frombuffer(raw, dtype=np.dtype("<i2"))[col0:col1].astype(np.float32)
        nodata: NDArray[np.bool_] = row == DEM_NODATA
        row[nodata] = np.nan
        values[k] = row
    return DemWindow(rects=(DemRect(values=values, row0=row0, col0=col0),))
