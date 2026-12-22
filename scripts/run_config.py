"""The model and dataset behind every result, read from sources/run_config.json.

To rerun on another model or dataset, change that file and pyproject.toml. The
scripts stop before a simulation starts if the installed policyengine-us, the
dataset file or its columns don't match it.
"""

from __future__ import annotations

import hashlib
import importlib.metadata as metadata
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ROOT / "sources"
CONFIG = json.loads((SOURCES / "run_config.json").read_text())

DATASET = Path(CONFIG["dataset"]["path"]).expanduser()
DATA_BUILD_ID = CONFIG["dataset"]["build_id"]
DATA_SHA256 = CONFIG["dataset"]["sha256"]
BBCE_PARAMS = SOURCES / CONFIG["bbce_params"]

PACKAGES = (
    "policyengine",
    "policyengine-us",
    "policyengine-core",
    "spm-calculator",
    "microdf-python",
)
# Whether a unit reported SNAP in the CPS. Older Microcosm files keep the raw
# annual amount on each person; newer ones store a yes/no answer per SPM unit.
REPORTED_SNAP = (("spm_unit", "receives_snap"), ("person", "SPM_SNAPSUB"))
REQUIRED_COLUMNS = {
    "person": ("person_id", "person_spm_unit_id"),
    "spm_unit": ("spm_unit_id", "takes_up_snap_if_eligible"),
}


def git_blobs(repo: Path, rev: str) -> dict[str, str]:
    """Each policyengine_us source file at a commit, with its git blob id."""
    out = subprocess.run(
        ["git", "-C", str(repo), "ls-tree", "-r", "-z", rev, "--", "policyengine_us"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    blobs = {}
    for entry in filter(None, out.split("\0")):
        meta, path = entry.split("\t", 1)
        if is_model_file(path):
            blobs[path] = meta.split()[2]
    if not blobs:
        raise ValueError(f"no policyengine_us files at {rev} in {repo}")
    return blobs


def is_model_file(path: str) -> bool:
    return path.endswith((".py", ".yaml", ".yml", ".csv")) and "/tests/" not in path


def installed_blobs(site: Path) -> dict[str, str]:
    """The same ids, computed from the installed package's files."""
    blobs = {}
    for file in (site / "policyengine_us").rglob("*"):
        path = file.relative_to(site).as_posix()
        if is_model_file(path) and file.is_file():
            data = file.read_bytes()
            blobs[path] = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
    return blobs


def model_differences(want: dict[str, str], have: dict[str, str]) -> list[str]:
    return sorted(p for p in want.keys() | have.keys() if want.get(p) != have.get(p))


def check_model() -> dict:
    """Stop unless the installed policyengine-us is the configured commit.

    The version string can't show this: a release plus a cherry-picked fix keeps
    the release's version. So compare every installed model file with the commit
    in a local policyengine-us clone.
    """
    want = CONFIG["policyengine_us"]
    dist = metadata.distribution("policyengine-us")
    if dist.version != want["release"]:
        raise ValueError(
            f"policyengine-us {dist.version} is installed; "
            f"run_config.json names {want['release']}"
        )
    repo = Path(os.environ.get("POLICYENGINE_US_REPO", want["clone"])).expanduser()
    differences = model_differences(
        git_blobs(repo, want["rev"]), installed_blobs(Path(dist.locate_file("")))
    )
    if differences:
        raise ValueError(
            f"{len(differences)} installed policyengine-us files differ from "
            f"{want['rev']}, such as {', '.join(differences[:5])}"
        )
    return {
        "version": dist.version,
        "rev": want["rev"],
        "description": want["description"],
    }


def check_dataset() -> None:
    """Stop unless the dataset file is the configured build, byte for byte."""
    digest = hashlib.sha256()
    with open(DATASET, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            digest.update(chunk)
    if digest.hexdigest() != DATA_SHA256:
        raise ValueError(f"{DATASET} is not the {DATA_BUILD_ID} file")


def reported_snap_source(columns: dict[str, set[str]]) -> tuple[str, str]:
    """The (table, column) that says whether a unit reported SNAP."""
    for table, column in REPORTED_SNAP:
        if column in columns.get(table, ()):
            return table, column
    names = " or ".join(f"{t}.{c}" for t, c in REPORTED_SNAP)
    raise ValueError(f"the dataset has no reported SNAP column ({names})")


def dataset_columns() -> dict[str, set[str]]:
    import pandas as pd

    with pd.HDFStore(DATASET, mode="r") as store:
        return {
            table: set(store.select(table, start=0, stop=1).columns)
            for table in ("person", "spm_unit")
        }


def check_columns(columns: dict[str, set[str]]) -> tuple[str, str]:
    """Stop unless the dataset has every column the scripts read from the file."""
    missing = [
        f"{table}.{column}"
        for table, names in REQUIRED_COLUMNS.items()
        for column in names
        if column not in columns[table]
    ]
    if missing:
        raise ValueError(f"the dataset lacks {', '.join(missing)}")
    return reported_snap_source(columns)


def stamp() -> dict:
    """The model, packages, dataset and time to record with a result."""
    return {
        "model": check_model(),
        "packages": {name: metadata.version(name) for name in PACKAGES},
        "dataset": {"build_id": DATA_BUILD_ID, "sha256": DATA_SHA256},
        "run_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
