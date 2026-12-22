"""Records that tie saved files to what produced them.

A script saves its files with ``publish``, which writes a JSON record last. The
record holds each file's hash, so it can't describe files from another run: an
interrupted run leaves no record, and a replaced file no longer matches. Any
script that uses those files opens them through ``read``, which checks both.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            digest.update(chunk)
    return digest.hexdigest()


def replace(path: Path, save: Callable[[Path], object]) -> None:
    """Save to a temporary file beside ``path``, then move it into place."""
    # Keep the suffix: numpy and PyTables both go by it.
    part = path.with_name(f"part-{path.name}")
    try:
        save(part)
        os.replace(part, path)
    finally:
        part.unlink(missing_ok=True)


def publish(
    record: Path, details: dict, files: dict[Path, Callable[[Path], object]]
) -> None:
    """Save files into the record's folder, then the record that describes them."""
    record.parent.mkdir(exist_ok=True)
    record.unlink(missing_ok=True)
    for path, save in files.items():
        if path.parent != record.parent:
            raise ValueError(f"{path.name} isn't in its record's folder")
        replace(path, save)
    saved = {**details, "files": {path.name: sha256(path) for path in files}}
    text = json.dumps(saved, indent=2) + "\n"
    replace(record, lambda part: part.write_text(text))


def read(record: Path, expected: dict, files: list[str] | None = None) -> dict:
    """A record, after checking it against ``expected`` and its files' hashes.

    ``files`` names the files to check; the default is every file.
    """
    if not record.exists():
        raise ValueError(f"{record.name} is missing: its run didn't finish")
    saved = json.loads(record.read_text())
    # Compare as JSON, so tuples and lists match.
    for name, value in json.loads(json.dumps(expected)).items():
        if saved.get(name) != value:
            raise ValueError(
                f"{record.name} has {name} {saved.get(name)!r}, not {value!r}"
            )
    if not saved.get("files"):
        raise ValueError(f"{record.name} doesn't say which files it describes")
    for name in saved["files"] if files is None else files:
        path = record.parent / name
        if not path.exists() or sha256(path) != saved["files"].get(name):
            raise ValueError(f"{name} isn't the file {record.name} describes")
    return saved
