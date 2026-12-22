"""Records that tie saved files to what produced them.

A script saves its files with ``publish``, which also writes a JSON record of
their hashes. Any script that uses those files opens them through ``read``, which
says which files it expects and stops unless the record names exactly those and
their hashes match. So a file from another run can't pass for this one.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable, Iterable
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            digest.update(chunk)
    return digest.hexdigest()


def temporary(path: Path) -> Path:
    """Where a file waits until it's complete. Numpy and PyTables go by the suffix,
    so keep it."""
    return path.with_name(f"part-{path.name}")


def publish(
    record: Path, details: dict, files: dict[Path, Callable[[Path], object]]
) -> None:
    """Save files into the record's folder, with the record that describes them.

    Everything is saved under temporary names first, so a run that fails leaves
    the files and record from the last finished run as they were. Then the files
    move into place and the record follows. If that is cut short, the old record no
    longer matches the files, ``read`` stops and the step has to run again. Only one
    process may write to a folder at a time.
    """
    record.parent.mkdir(exist_ok=True)
    for path in files:
        if path.parent != record.parent:
            raise ValueError(f"{path.name} isn't in its record's folder")
    try:
        for path, save in files.items():
            save(temporary(path))
        # After the saves: ``details`` may hold values that they fill in.
        hashes = {path.name: sha256(temporary(path)) for path in files}
        text = json.dumps({**details, "files": hashes}, indent=2) + "\n"
        temporary(record).write_text(text)
        for path in (*files, record):
            os.replace(temporary(path), path)
    finally:
        for path in (*files, record):
            temporary(path).unlink(missing_ok=True)


def read(
    record: Path,
    expected: dict,
    files: Iterable[str],
    check: Iterable[str] | None = None,
) -> dict:
    """A record, after checking it against ``expected`` and its files' hashes.

    The record must name exactly ``files``. ``check`` limits which of them are
    hashed, for a script that uses only some.
    """
    files = set(files)
    if not record.exists():
        raise ValueError(f"{record.name} is missing: its run didn't finish")
    saved = json.loads(record.read_text())
    # Compare as JSON, so tuples and lists match.
    for name, value in json.loads(json.dumps(expected)).items():
        if saved.get(name) != value:
            raise ValueError(
                f"{record.name} has {name} {saved.get(name)!r}, not {value!r}"
            )
    named = set(saved.get("files", ()))
    if named != files:
        raise ValueError(
            f"{record.name} describes {sorted(named)}, not {sorted(files)}"
        )
    for name in files if check is None else check:
        path = record.parent / name
        if not path.exists() or sha256(path) != saved["files"][name]:
            raise ValueError(f"{name} isn't the file {record.name} describes")
    return saved
