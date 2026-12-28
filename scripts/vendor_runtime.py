# Copyright (c) 2026 Michael Medek
"""Vendor the pinned browser runtime into docs/vendor/ and write docs/vendor/VERSIONS.json.

Pyodide core with the numpy and scipy lock-file closure, MapLibre GL JS, deck.gl and this repo's skicore wheel; each
download is hash-verified and under GitHub's 100 MiB limit, and unchanged pins and sources rewrite no byte.
"""

import argparse
import base64
import hashlib
import io
import json
import shutil
import tarfile
import tempfile
import tomllib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import assert_never, cast

import pyproject_hooks
import requests
from build import ProjectBuilder
from sets import report

from skicore.constants import DEM_DOWNLOAD_TIMEOUT_S
from skicore.jsonvalue import Json, json_arr, json_obj, json_str, load_json

PYODIDE_VERSION = "314.0.8"  # the release whose lock file pins numpy 2.4.6 and scipy 1.18.0 on CPython 3.14
MAPLIBRE_VERSION = "6.22.0"
DECK_VERSION = "9.4.2"
PACKAGES = ("numpy", "scipy")

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
VENDOR = DOCS / "vendor"
VENV_PYTHON = ROOT / ".venv" / "bin" / "python"
NPM = "https://registry.npmjs.org"
PYODIDE_CDN = f"https://cdn.jsdelivr.net/pyodide/v{PYODIDE_VERSION}/full/"
PYODIDE_CORE = ("pyodide.mjs", "pyodide.asm.mjs", "pyodide.asm.wasm", "python_stdlib.zip")
MAX_FILE_BYTES = 100 * 1024 * 1024  # GitHub's hard per-file limit
WHEEL_EPOCH = "315532800"  # 1980-01-01, the earliest zip timestamp, so the wheel bytes depend on content only


def get(*, url: str) -> bytes:
    """One download.

    Args:
        url: What to download.
    """
    r = requests.get(url, timeout=DEM_DOWNLOAD_TIMEOUT_S)
    r.raise_for_status()
    return bytes(r.content)


def npm_tarball(*, package: str, version: str) -> tarfile.TarFile:
    """The npm tarball, verified against the registry's sha512 integrity.

    Args:
        package: The npm package name.
        version: Its pinned version.

    Raises:
        SystemExit: The tarball does not match its integrity.
    """
    where = f"{package}@{version}"
    dist = json_obj(
        value=json_obj(value=load_json(text=get(url=f"{NPM}/{package}/{version}").decode()), where=where)["dist"],
        where=where,
    )
    blob = get(url=json_str(value=dist["tarball"], where=where))
    algo, digest = json_str(value=dist["integrity"], where=where).split("-", 1)
    intact = algo == "sha512" and base64.b64encode(hashlib.sha512(blob).digest()).decode() == digest
    if not intact:
        msg = f"{where}: tarball integrity mismatch"
        raise SystemExit(msg)
    elif intact:
        return tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz")
    else:
        assert_never(intact)


def member(*, tar: tarfile.TarFile, name: str) -> bytes:
    """One file of an npm tarball.

    Args:
        tar: The tarball.
        name: The path below the tarball's package folder.

    Raises:
        SystemExit: The tarball lacks the file.
    """
    f = tar.extractfile(f"package/{name}")
    if f is not None:
        return f.read()
    elif f is None:
        msg = f"tarball lacks {name}"
        raise SystemExit(msg)
    else:
        assert_never(f)


def write_bytes(*, path: Path, data: bytes) -> None:
    """Write only on change, so a re-run leaves file times and bytes untouched.

    Args:
        path: The target file.
        data: Its bytes.

    Raises:
        SystemExit: The file reaches GitHub's per-file limit.
    """
    if len(data) >= MAX_FILE_BYTES:
        msg = f"{path} is {len(data)} bytes, above GitHub's 100 MiB limit"
        raise SystemExit(msg)
    elif len(data) < MAX_FILE_BYTES:
        path.parent.mkdir(parents=True, exist_ok=True)
        same = path.exists() and path.read_bytes() == data
        if not same:
            path.write_bytes(data)
        elif same:
            return
        else:
            assert_never(same)
    else:
        msg = "unreachable: a file reaches the limit or not"
        raise ValueError(msg)


def closure(*, lock: dict[str, Json], roots: tuple[str, ...]) -> list[str]:
    """Every package the roots need, from the lock file's own depends fields.

    Args:
        lock: The lock file's packages by name.
        roots: The packages the app imports.

    Returns:
        The sorted package names.
    """
    seen: list[str] = []
    todo = list(roots)
    while todo:
        name = todo.pop()
        if name not in seen:
            seen.append(name)
            depends = json_arr(value=json_obj(value=lock[name], where=name)["depends"], where=f"{name}.depends")
            todo.extend(json_str(value=d, where=f"{name}.depends") for d in depends)
        elif name in seen:
            continue
        else:
            msg = "unreachable: a package is seen or not"
            raise ValueError(msg)
    return sorted(seen)


def pinned_versions() -> dict[str, str]:
    """The exact pins of pyproject.toml's runtime dependencies.

    Returns:
        The pinned version by package name.
    """
    # pyproject.toml holds only strings, lists and tables, so it parses to the Json shape.
    doc = cast("Json", tomllib.loads((ROOT / "pyproject.toml").read_text()))
    project = json_obj(value=json_obj(value=doc, where="pyproject.toml")["project"], where="pyproject.toml project")
    deps = json_arr(value=project["dependencies"], where="pyproject.toml dependencies")
    pairs = (json_str(value=d, where="pyproject.toml dependencies").split("==") for d in deps)
    return dict(pairs)


def _remove_stale(*, out: Path, wanted: set[str]) -> None:
    """Delete every file of the folder that is not wanted."""
    for stale in out.iterdir():
        if stale.name not in wanted:
            stale.unlink()
        elif not (stale.name not in wanted):
            pass  # the other case leaves everything as it is
        else:
            msg = "unreachable: the condition holds or not"
            raise ValueError(msg)


def vendor_pyodide() -> dict[str, str]:
    """Vendor the Pyodide core and the wheels of the pinned packages' dependency closure.

    Returns:
        The vendored versions of Pyodide, its Python and every package.

    Raises:
        SystemExit: A pin differs from the lock file, or a wheel from its hash.
    """
    tar = npm_tarball(package="pyodide", version=PYODIDE_VERSION)
    out = VENDOR / "pyodide"
    for name in PYODIDE_CORE:
        write_bytes(path=out / name, data=member(tar=tar, name=name))
    lock = json_obj(value=load_json(text=member(tar=tar, name="pyodide-lock.json").decode()), where="pyodide-lock")
    packages = json_obj(value=lock["packages"], where="pyodide-lock packages")
    info = json_obj(value=lock["info"], where="pyodide-lock info")

    def entry(*, name: str) -> dict[str, Json]:
        return json_obj(value=packages[name], where=f"pyodide-lock {name}")

    def field(*, name: str, key: str) -> str:
        return json_str(value=entry(name=name)[key], where=f"pyodide-lock {name}.{key}")

    pins = pinned_versions()
    for pkg in PACKAGES:
        if field(name=pkg, key="version") != pins[pkg]:
            msg = f"Pyodide {PYODIDE_VERSION} ships {pkg} {field(name=pkg, key='version')}, pyproject pins {pins[pkg]}"
            raise SystemExit(msg)
        elif field(name=pkg, key="version") == pins[pkg]:
            continue
        else:
            msg = "unreachable: a package matches its pin or not"
            raise ValueError(msg)
    keep = closure(lock=packages, roots=PACKAGES)
    for name in keep:
        wheel = get(url=PYODIDE_CDN + field(name=name, key="file_name"))
        locked = hashlib.sha256(wheel).hexdigest() == field(name=name, key="sha256")
        if not locked:
            msg = f"{field(name=name, key='file_name')}: sha256 differs from the lock file"
            raise SystemExit(msg)
        elif locked:
            write_bytes(path=out / field(name=name, key="file_name"), data=wheel)
        else:
            assert_never(locked)
    trimmed = {"info": info, "packages": {name: packages[name] for name in keep}}
    write_bytes(path=out / "pyodide-lock.json", data=(json.dumps(trimmed, indent=4, sort_keys=True) + "\n").encode())
    _remove_stale(
        out=out, wanted=set(PYODIDE_CORE) | {"pyodide-lock.json"} | {field(name=n, key="file_name") for n in keep}
    )
    versions = {"pyodide": PYODIDE_VERSION, "python": json_str(value=info["python"], where="pyodide-lock info.python")}
    versions.update({name: field(name=name, key="version") for name in keep})
    return versions


def vendor_maplibre() -> None:
    """Vendor MapLibre GL JS: its module, worker and stylesheet."""
    tar = npm_tarball(package="maplibre-gl", version=MAPLIBRE_VERSION)
    for name in ("maplibre-gl.mjs", "maplibre-gl-worker.mjs", "maplibre-gl.css"):
        write_bytes(path=VENDOR / "maplibre-gl" / name, data=member(tar=tar, name=f"dist/{name}"))


def vendor_deck() -> None:
    """Vendor the deck.gl bundle."""
    tar = npm_tarball(package="deck.gl", version=DECK_VERSION)
    write_bytes(path=VENDOR / "deck.gl" / "dist.min.js", data=member(tar=tar, name="dist.min.js"))


def _no_caches(_folder: str, names: list[str]) -> set[str]:
    """The copytree filter that leaves compiled bytecode and tool or OS caches (.mypy_cache, .DS_Store) behind."""
    return {n for n in names if n == "__pycache__" or n.endswith(".pyc") or n.startswith(".")}


def _reproducible_runner(
    cmd: Sequence[str], cwd: str | None = None, extra_environ: Mapping[str, str] | None = None
) -> None:
    """The quiet backend runner with the fixed zip timestamp, so the wheel bytes depend on content only.

    Its defaults are the ones the build library's runner protocol prescribes.

    Args:
        cmd: The backend command.
        cwd: Its working folder.
        extra_environ: The environment the build library adds.
    """
    environ = {**(extra_environ or {}), "SOURCE_DATE_EPOCH": WHEEL_EPOCH}
    pyproject_hooks.quiet_subprocess_runner(cmd, cwd, environ)


def vendor_skicore() -> str:
    """Build the pure-Python wheel from a clean copy of the sources, so the repo tree gains no build artefacts.

    Raises:
        SystemExit: The build backend's requirements are not installed.
    """
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "src"
        shutil.copy(ROOT / "pyproject.toml", src.parent / "pyproject.toml")
        shutil.copy(ROOT / "README.md", src.parent / "README.md")
        shutil.copy(ROOT / "LICENSE", src.parent / "LICENSE")
        shutil.copytree(ROOT / "src" / "skicore", src / "skicore", ignore=_no_caches)
        dist = Path(tmp) / "dist"
        builder = ProjectBuilder(src.parent, python_executable=str(VENV_PYTHON), runner=_reproducible_runner)
        missing = builder.check_dependencies("wheel")
        if missing:
            msg = f"missing build dependencies: {sorted(missing)}"
            raise SystemExit(msg)
        elif not missing:
            return _build_and_vendor(builder=builder, dist=dist)
        else:
            msg = "unreachable: build dependencies are missing or not"
            raise ValueError(msg)


def _build_and_vendor(*, builder: ProjectBuilder, dist: Path) -> str:
    """Build the wheel into the dist folder and make it the one vendored skicore wheel; its version."""
    builder.build("wheel", dist)
    (wheel,) = dist.glob("skicore-*.whl")
    out = VENDOR / "skicore"
    out.mkdir(parents=True, exist_ok=True)
    for stale in out.iterdir():
        if stale.name != wheel.name:
            stale.unlink()
        elif stale.name == wheel.name:
            pass  # the other case leaves everything as it is
        else:
            msg = "unreachable: the condition holds or not"
            raise ValueError(msg)
    write_bytes(path=out / wheel.name, data=wheel.read_bytes())
    return wheel.name.split("-")[1]


def copy_rules() -> None:
    """Copy rules.json into the app folder."""
    write_bytes(path=DOCS / "rules.json", data=(ROOT / "rules.json").read_bytes())


def manifest(*, versions: dict[str, str]) -> None:
    """Write VERSIONS.json: the versions and every vendored file's size and SHA-256.

    Args:
        versions: The vendored version of every component.
    """
    files: dict[str, dict[str, int | str]] = {}
    for path in sorted(p for p in VENDOR.rglob("*") if p.is_file() and p.name != "VERSIONS.json"):
        data = path.read_bytes()
        files[path.relative_to(VENDOR).as_posix()] = {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    body = {"versions": versions, "files": files}
    write_bytes(path=VENDOR / "VERSIONS.json", data=(json.dumps(body, indent=4, sort_keys=True) + "\n").encode())


def main() -> None:
    """Vendor everything, write the manifest and copy the rules."""
    argparse.ArgumentParser(description=__doc__).parse_args()
    versions = vendor_pyodide()
    vendor_maplibre()
    vendor_deck()
    versions.update({"maplibre-gl": MAPLIBRE_VERSION, "deck.gl": DECK_VERSION, "skicore": vendor_skicore()})
    manifest(versions=versions)
    copy_rules()
    report(line=json.dumps(versions, indent=4))


if __name__ == "__main__":
    main()
elif __name__ != "__main__":
    pass  # the other case leaves everything as it is
else:
    msg = "unreachable: the condition holds or not"
    raise ValueError(msg)
