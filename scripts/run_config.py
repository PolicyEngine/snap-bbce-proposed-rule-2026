"""The model, dataset and scenarios behind every result.

The model and dataset come from sources/run_config.json. To rerun on others,
change that file and pyproject.toml. The scripts stop before a simulation starts
if the installed policyengine-us, the dataset file or its columns don't match it.
"""

from __future__ import annotations

import hashlib
import importlib.metadata as metadata
import importlib.util
import json
import os
import subprocess
import sys
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

sys.path.insert(0, str(Path(__file__).resolve().parent))

import records  # noqa: E402

if TYPE_CHECKING:
    import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ROOT / "sources"
RESULTS = ROOT / "results"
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
GROUPS = ("household", "tax_unit", "spm_unit", "family", "marital_unit")
REQUIRED_COLUMNS = {
    "person": ("person_id", "age", *(f"person_{group}_id" for group in GROUPS)),
    **{group: (f"{group}_id",) for group in GROUPS},
    "household": ("household_id", "household_weight"),
    "spm_unit": ("spm_unit_id", "takes_up_snap_if_eligible"),
}

# The rule reaches the full caseload in fiscal 2029 (RIA). We need the months
# of fiscal 2029 (October 2028 to September 2029) and calendar 2029.
YEAR = 2029
PARTS = {
    "fy2028": {"year": 2028, "months": [f"2028-{m:02d}" for m in (10, 11, 12)]},
    "cy2029": {"year": YEAR, "months": [f"{YEAR}-{m:02d}" for m in range(1, 13)]},
}
REFORMS = {
    "baseline": None,
    "reform": {
        "gov.usda.snap.categorical_eligibility": {
            "2026-01-01.2100-12-31": ["ssi", "tanf"]
        }
    },
}
# The model reads this file from the working directory before its own copy.
COUNTY_OVERRIDE = Path("data/county_fips_2020.csv.gz")


def git_blobs(repo: Path, rev: str) -> dict[str, str]:
    """Each policyengine_us file at a commit, with its git blob id."""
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
    """Everything the package ships except tests: code, parameters and data."""
    return "/tests/" not in path and "/__pycache__/" not in path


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
    in a local policyengine-us clone. Also stop if Python would import another
    copy, or the model would read a county file from the working directory.
    """
    want = CONFIG["policyengine_us"]
    dist = metadata.distribution("policyengine-us")
    if dist.version != want["release"]:
        raise ValueError(
            f"policyengine-us {dist.version} is installed; "
            f"run_config.json names {want['release']}"
        )
    site = Path(dist.locate_file(""))
    found = importlib.util.find_spec("policyengine_us").origin
    if Path(found).resolve().parent != (site / "policyengine_us").resolve():
        raise ValueError(f"Python imports policyengine_us from {found}, not {site}")
    if COUNTY_OVERRIDE.exists():
        raise ValueError(f"{COUNTY_OVERRIDE.absolute()} would replace the model's own")
    repo = Path(os.environ.get("POLICYENGINE_US_REPO", want["clone"])).expanduser()
    differences = model_differences(git_blobs(repo, want["rev"]), installed_blobs(site))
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
    if records.sha256(DATASET) != DATA_SHA256:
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
            for table in REQUIRED_COLUMNS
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


def source() -> dict:
    """The model, packages and dataset that every result must share."""
    return {
        "model": check_model(),
        "packages": {name: metadata.version(name) for name in PACKAGES},
        "dataset": {"build_id": DATA_BUILD_ID, "sha256": DATA_SHA256},
    }


def git(*args: str) -> str:
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True)


def stamp() -> dict:
    """The source, code and time to record with a result."""
    code = ("scripts", "sources", "pyproject.toml", "uv.lock")
    return {
        **source(),
        "analysis": {
            "commit": git("rev-parse", "HEAD").strip(),
            "uncommitted": git("status", "--porcelain", "--", *code).splitlines(),
        },
        "run_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def inputs(read: Iterable[dict], *sources: Path) -> dict[str, str]:
    """The hash of every file a script used: those named by the records it read,
    and files in sources/."""
    files = {f"results/{n}": h for record in read for n, h in record["files"].items()}
    return files | {f"sources/{p.name}": records.sha256(p) for p in sources}


def bbce_params() -> pd.DataFrame:
    """The state table that bbce_params.py wrote from the configured model."""
    import pandas as pd

    table = pd.read_csv(BBCE_PARAMS)
    rev = CONFIG["policyengine_us"]["rev"][:11]
    if not table["source"].str.contains(f" at {rev} ").all():
        raise ValueError(f"{BBCE_PARAMS.name} isn't from policyengine-us {rev}")
    return table


def scenario(name: str, part: str) -> dict:
    """What a national run's record says about its scenario and period."""
    return {
        "scenario": name,
        "part": part,
        "months": PARTS[part]["months"],
        "reform": REFORMS[name],
    }


def national_runs() -> dict[str, dict]:
    """The four national runs' records, checked against the current source."""
    shared = source()
    return {
        f"{name}_{part}": records.read(
            RESULTS / f"run_{name}_{part}.json", {**scenario(name, part), **shared}
        )
        for name in REFORMS
        for part in PARTS
    }
