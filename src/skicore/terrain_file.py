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
from skicore.terrain import Bounds, DemWindow, cell_range

if TYPE_CHECKING:
    import http.client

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
    if root is not None:
        return Path(root) / "data" / "alps_dem.tif"
    return Path(platformdirs.user_data_dir(APP_DIR, appauthor=False)) / "data" / "alps_dem.tif"


def ensure_cached() -> Path:
    """Stream the published file once in 8 KB chunks.

    It only appears under its name once complete, so an existing file is the complete file and is never fetched again.

    Returns:
        The path of the complete cached file.

    Raises:
        ContractError: The DEM URL is not HTTPS, or the download is incomplete or unverifiable.
    """
    path = cache_path()
    if path.exists():
        return path
    if not DEM_URL.startswith(HTTPS):
        msg = f"the DEM URL {DEM_URL} is not an HTTPS URL"
        raise ContractError(msg)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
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
        total = int(length)
        while chunk := r.read(DEM_DOWNLOAD_CHUNK):
            f.write(chunk)
    if part.stat().st_size != total:
        msg = f"DEM download has {part.stat().st_size} bytes, expected {total}"
        raise ContractError(msg)
    part.replace(path)
    return path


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
    (off,) = cast("tuple[int]", struct.unpack_from("<I", data, 4))
    (n,) = cast("tuple[int]", struct.unpack_from("<H", data, off))
    tags: dict[int, tuple[int, int, int]] = {}
    for k in range(n):
        tag, typ, cnt, val = cast("tuple[int, int, int, int]", struct.unpack_from("<HHII", data, off + 2 + 12 * k))
        tags[tag] = (typ, cnt, val)
    return tags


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
    if cnt <= TIFF_INLINE_BYTES:
        return struct.pack("<I", val)[:cnt].rstrip(b"\x00").decode()
    msg = "unreachable: an ASCII value fits inline or not"
    raise ValueError(msg)


def read_header(*, path: Path) -> TiffHeader:
    """Parse the IFD and assert the documented facts of the file.

    Args:
        path: The cached DEM file.

    Returns:
        The strip table.

    Raises:
        ContractError: Any deviation from the documented facts.
    """
    with path.open("rb") as fh:
        data = fh.read(1 << 20)
    tags = _ifd(data=data)
    for need in REQUIRED_TAGS:
        if need not in tags:
            msg = f"DEM header lacks tag {need}"
            raise ContractError(msg)

    def one(tag: int) -> float:
        return _values(data=data, entry=tags[tag])[0]

    facts = {
        "width": (one(TAG_WIDTH), DEM_WIDTH),
        "height": (one(TAG_HEIGHT), DEM_HEIGHT),
        "bits": (one(TAG_BITS), DEM_BITS),
        "compression": (one(TAG_COMPRESSION), DEM_COMPRESSION_LZW),
        "rows per strip": (one(TAG_ROWS_PER_STRIP), 1),
        "predictor": (one(TAG_PREDICTOR), DEM_PREDICTOR_NONE),
        "sample format": (one(TAG_SAMPLE_FORMAT), DEM_SAMPLE_FORMAT_INT),
    }
    for name, (got, want) in facts.items():
        if got != want:
            msg = f"DEM {name} is {got}, documented {want}"
            raise ContractError(msg)
    scale = _values(data=data, entry=tags[TAG_PIXEL_SCALE])
    tie = _values(data=data, entry=tags[TAG_TIE_POINT])
    if scale[:2] != [DEM_CELL_ARCSEC, DEM_CELL_ARCSEC] or tie[3:5] != [DEM_TIE_X_ARCSEC, DEM_TIE_Y_ARCSEC]:
        msg = f"DEM grid {scale[:2]} / tie {tie[3:5]} differs from the documented one"
        raise ContractError(msg)
    nodata = _ascii(data=data, entry=tags[TAG_GDAL_NODATA])
    if int(nodata) != DEM_NODATA:
        msg = f"DEM no-data is {nodata}, documented {DEM_NODATA}"
        raise ContractError(msg)
    offsets = np.asarray(_values(data=data, entry=tags[TAG_STRIP_OFFSETS]), dtype=np.int64)
    counts = np.asarray(_values(data=data, entry=tags[TAG_STRIP_COUNTS]), dtype=np.int64)
    if offsets.size != DEM_HEIGHT or counts.size != DEM_HEIGHT:
        msg = "DEM strip tables do not hold one strip per row"
        raise ContractError(msg)
    return TiffHeader(strip_offsets=offsets, strip_counts=counts)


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
    while True:
        while bits < width:
            if pos >= n:
                msg = "LZW strip ends without an end code"
                raise ContractError(msg)
            acc = ((acc << 8) | data[pos]) & 0xFFFFFFFF
            pos += 1
            bits += 8
        bits -= width
        code = (acc >> bits) & ((1 << width) - 1)
        out.append(code)
        if code == LZW_END:
            return out
        if code == LZW_CLEAR:
            width, size, first = LZW_MIN_WIDTH, LZW_FIRST_FREE, True
            continue
        if first:
            first = False
        elif not first:
            size += 1
        else:
            assert_never(first)
        if size + 1 >= (1 << width):
            if width == LZW_MAX_WIDTH:
                msg = "LZW table overflow without a clear code"
                raise ContractError(msg)
            width += 1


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
    for code in _codes(data=data):
        if code == LZW_END:
            break
        if code == LZW_CLEAR:
            del table[LZW_FIRST_FREE:]
            prev = b""
            continue
        if code < len(table):
            entry = table[code]
            if prev:
                table.append(prev + entry[:1])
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
    if len(out) != size:
        msg = f"LZW strip decodes to {len(out)} bytes, expected exactly {size}"
        raise ContractError(msg)
    return bytes(out)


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
    return DemWindow(values=values, row0=row0, col0=col0)
