"""Download both data sets into data/raw/ and check them against the pinned hashes."""

from __future__ import annotations

import hashlib
import shutil
import subprocess
import urllib.request
import zipfile
from pathlib import Path

from . import config


class FetchError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download(url: str, dest: Path) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=120) as resp, open(tmp, "wb") as out:
        shutil.copyfileobj(resp, out, 1 << 20)
    tmp.replace(dest)


def _safe_extract(zip_path: Path, dest: Path) -> None:
    root = dest.resolve()
    with zipfile.ZipFile(zip_path) as zf:
        for member in sorted(zf.namelist()):
            target = (dest / member).resolve()
            if root not in target.parents and target != root:
                raise FetchError(f"{zip_path.name}: unsafe path in archive: {member}")
        zf.extractall(dest)


def fetch_ibean(raw: Path = config.RAW) -> list[str]:
    out = raw / "ibean"
    out.mkdir(parents=True, exist_ok=True)
    lines = []
    for name in sorted(config.IBEAN_ZIPS):
        expected = config.IBEAN_ZIPS[name]
        zip_path = out / f"{name}.zip"
        if not zip_path.exists():
            url = config.IBEAN_URL.format(commit=config.IBEAN_HF_COMMIT, name=name)
            print(f"downloading {url}")
            _download(url, zip_path)
        got = sha256_file(zip_path)
        if got != expected:
            raise FetchError(f"iBean {name}.zip: sha256 {got} does not match the pinned {expected}")
        if not (out / name).is_dir():
            _safe_extract(zip_path, out)
        lines.append(f"ibean {name}.zip sha256 ok {got}")
    return lines


def _git(*args: str, cwd: Path) -> str:
    res = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)
    if res.returncode != 0:
        raise FetchError(f"git {' '.join(args)} failed: {res.stderr.strip()}")
    return res.stdout.strip()


def fetch_plantdoc(raw: Path = config.RAW) -> list[str]:
    out = raw / "plantdoc"
    if not (out / ".git").is_dir():
        out.mkdir(parents=True, exist_ok=True)
        print(f"fetching {config.PLANTDOC_REPO} at {config.PLANTDOC_COMMIT}")
        _git("init", "-q", cwd=out)
        _git("remote", "add", "origin", config.PLANTDOC_REPO, cwd=out)
        _git("fetch", "-q", "--depth", "1", "origin", config.PLANTDOC_COMMIT, cwd=out)
        _git("checkout", "-q", "--detach", "FETCH_HEAD", cwd=out)
    head = _git("rev-parse", "HEAD", cwd=out)
    if head != config.PLANTDOC_COMMIT:
        raise FetchError(f"PlantDoc is at {head}, expected the pinned {config.PLANTDOC_COMMIT}")
    dirty = _git("status", "--porcelain", cwd=out)
    if dirty:
        raise FetchError("PlantDoc checkout has local changes; delete data/raw/plantdoc and fetch again")
    return [f"plantdoc commit ok {head}"]


def fetch(raw: Path = config.RAW) -> list[str]:
    lines = fetch_ibean(raw) + fetch_plantdoc(raw)
    for line in lines:
        print(line)
    return lines
