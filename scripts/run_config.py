"""The model, dataset, scenarios and steps behind every result.

The model and dataset come from sources/run_config.json. To rerun on others,
change that file and pyproject.toml. The scripts stop before a simulation starts
if the installed policyengine-us, the dataset file or its columns don't match it.

``STEPS`` lists every record in results/: the script that writes it, the files it
must describe and what the script reads. Scripts begin with ``start`` and open each
other's files through ``load``, which checks a step and every step before it.
"""

from __future__ import annotations

import hashlib
import importlib.metadata as metadata
import importlib.util
import json
import os
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import records  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
SOURCES = ROOT / "sources"
RESULTS = ROOT / "results"
CONFIG = json.loads((SOURCES / "run_config.json").read_text())

DATASET = Path(CONFIG["dataset"]["path"]).expanduser()
DATA_BUILD_ID = CONFIG["dataset"]["build_id"]
DATA_SHA256 = CONFIG["dataset"]["sha256"]
BBCE_PARAMS = SOURCES / CONFIG["bbce_params"]
USDA_INPUTS = SOURCES / "usda_inputs.json"
# Only summarize.py reads these two, so a change to them doesn't affect the national
# runs: the states whose manuals deny BBCE households over the net income limit, by
# size, and the BBCE limits that USDA lists for each state.
NET_PRACTICE = SOURCES / "net_practice_states.json"
USDA_LIMITS = SOURCES / "usda_listed_bbce_limits.json"
# net_test_gap.py corrects this release's net income tests. Later releases have
# the corrected rules, so its step, columns and tests apply to this one only.
NET_TEST_GAP = CONFIG["policyengine_us"]["release"] == "2.171.3"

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
# What the runs do with each reported-receipt input the dataset may carry. These
# are survey answers, so no reform changes them.
# - receives_snap keeps a unit on WIC and free school meals (and in a few state
#   programs) after the reform ends its SNAP. Both scenarios drop it, so those
#   benefits follow modeled SNAP. Maryland's child care copay reads only this
#   answer, so there the runs miss SNAP's small copay waiver in both scenarios.
# - receives_tanf makes a unit categorically eligible under current law and the
#   proposal, which keeps SNAP for people who get TANF cash.
# - receives_wic can depend on SNAP too, but only a few state programs read it (such
#   as Virginia's child care income waiver), and some have no modeled WIC to use
#   instead. Those benefits don't change when the reform ends a unit's WIC.
# - receives_housing_assistance doesn't depend on SNAP.
# check_columns stops on another receives_ column, because it could change results.
REPORTED_RECEIPT = {
    "receives_snap": "drop",
    "receives_tanf": "keep",
    "receives_wic": "keep",
    "receives_housing_assistance": "keep",
}
DROPPED_INPUTS = [k for k, v in REPORTED_RECEIPT.items() if v == "drop"]
GROUPS = ("household", "tax_unit", "spm_unit", "family", "marital_unit")
REQUIRED_COLUMNS = {
    # Without its last two columns, the model would count nobody as working or as
    # receiving disability benefits, and the runs would save those zeros.
    "person": (
        "person_id",
        "age",
        *(f"person_{group}_id" for group in GROUPS),
        "weekly_hours_worked_before_lsr",
        "social_security_disability",
    ),
    **{group: (f"{group}_id",) for group in GROUPS},
    "household": ("household_id", "household_weight"),
    "spm_unit": ("spm_unit_id", "takes_up_snap_if_eligible"),
}
if NET_TEST_GAP:
    REQUIRED_COLUMNS["person"] += ("meets_ssi_disability_criteria",)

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
# The dataset has no heating, cooling or other utility costs. So SNAP's full utility
# allowance reaches only the units that a state gives it to without looking at their
# costs, and most other units have too much net income and too little SNAP. Each
# policy therefore runs at two ends: on the data as it is, and with a heating or
# cooling cost for every unit, in current law and the proposal alike.
EVERY_UNIT_HEATS = "has_heating_cooling_expense"
ALL_HEATING = "_all_heating"
ENDS = {"": {}, ALL_HEATING: {EVERY_UNIT_HEATS: True}}


@dataclass(frozen=True)
class Scenario:
    """A policy, and the yearly inputs a run sets to one value for every SPM unit."""

    policy: str
    set_inputs: dict = field(default_factory=dict)


SCENARIOS = {
    f"{policy}{end}": Scenario(policy, inputs)
    for end, inputs in ENDS.items()
    for policy in REFORMS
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
    receipt = {
        c for names in columns.values() for c in names if c.startswith("receives_")
    }
    if unknown := sorted(receipt - REPORTED_RECEIPT.keys()):
        raise ValueError(
            f"decide in REPORTED_RECEIPT whether to keep {', '.join(unknown)}"
        )
    return reported_snap_source(columns)


def asset_limits(months: list[str]) -> dict[str, float]:
    """The installed model's SNAP asset limit in each month, for units without an
    elderly or disabled member. It can change each October."""
    from policyengine_us import CountryTaxBenefitSystem

    limit = CountryTaxBenefitSystem().parameters.gov.usda.snap.asset_test.limit
    return {month: float(limit.standard(f"{month}-01")) for month in months}


@cache
def source() -> dict:
    """The model, packages and dataset that every result must share."""
    return {
        "model": check_model(),
        "packages": {name: metadata.version(name) for name in PACKAGES},
        "dataset": {"build_id": DATA_BUILD_ID, "sha256": DATA_SHA256},
    }


def git(*args: str) -> str:
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True)


def uncommitted() -> list[str]:
    """Changes to the code or its inputs that aren't in a commit."""
    code = ("scripts", "sources", "pyproject.toml", "uv.lock")
    # An interrupted bbce_params.py can leave its unfinished files, which nothing
    # reads and its next run replaces.
    unfinished = ":(exclude)sources/part-*"
    return git("status", "--porcelain", "--", *code, unfinished).splitlines()


def check_committed() -> None:
    if changes := uncommitted():
        raise ValueError(f"commit these changes first: {', '.join(changes)}")


def code(*scripts: str) -> dict[str, str]:
    """The hashes of the scripts that decide a result's values.

    This file is always one of them. Changing any of them means running the step
    again, so a set of results can't mix two versions of a calculation.
    """
    return {
        name: records.sha256(SCRIPTS / name)
        for name in sorted({*scripts, "run_config.py"})
    }


def stamp(*scripts: str) -> dict:
    """The source, code and time to record with a result."""
    return {
        **source(),
        "code": code(*scripts),
        "analysis": {
            "commit": git("rev-parse", "HEAD").strip(),
            "uncommitted": uncommitted(),
        },
        "run_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def scenario(name: str, part: str) -> dict:
    """What a national run's record says about its scenario and period."""
    return {
        "scenario": name,
        "part": part,
        "months": PARTS[part]["months"],
        "reform": REFORMS[SCENARIOS[name].policy],
        "dropped_inputs": DROPPED_INPUTS,
        "set_inputs": SCENARIOS[name].set_inputs,
    }


@dataclass(frozen=True)
class Step:
    """What a record in results/ must say."""

    scripts: tuple[str, ...]
    files: tuple[str, ...]
    reads: tuple[str, ...] = ()
    sources: tuple[Path, ...] = ()
    details: dict = field(default_factory=dict)


RUNS = {
    f"run_{name}_{part}.json": Step(
        scripts=("run_scenarios.py",),
        files=(f"arrays_{name}_{part}.npz",),
        details=scenario(name, part),
    )
    for name in SCENARIOS
    for part in PARTS
}
# The runs on the data as it is, which every main result comes from.
MAIN_RUNS = tuple(f"run_{name}_{part}.json" for name in REFORMS for part in PARTS)
HOUSEHOLDS = "record_households.json"
SUMMARY = "record_summarize.json"
UTILITY_ENDS = "record_utility_ends.json"
CHARTS = "record_post_charts.json"
GAP = "record_net_test_gap.json"
STEPS = {
    **RUNS,
    HOUSEHOLDS: Step(
        scripts=("households.py",),
        files=("example_earnings.csv", "example_savings.csv", "example_facts.json"),
    ),
    SUMMARY: Step(
        scripts=("summarize.py", "bbce_params.py"),
        files=(
            "summary.json",
            "states.csv",
            "states_fy2029.csv",
            "states_fy2029_notes.md",
            "deciles.csv",
        ),
        reads=MAIN_RUNS,
        sources=(BBCE_PARAMS, USDA_INPUTS, NET_PRACTICE, USDA_LIMITS),
    ),
    UTILITY_ENDS: Step(
        scripts=("utility_ends.py", "summarize.py", "bbce_params.py"),
        files=("utility_ends.json",),
        reads=tuple(RUNS),
        sources=(USDA_INPUTS,),
    ),
    CHARTS: Step(
        scripts=("post_charts.py",),
        files=("post_charts.json",),
        reads=(HOUSEHOLDS, SUMMARY),
    ),
}
if NET_TEST_GAP:
    STEPS[GAP] = Step(
        scripts=("net_test_gap.py", "summarize.py", "bbce_params.py"),
        files=("net_test_gap.json",),
        reads=MAIN_RUNS,
        sources=(BBCE_PARAMS,),
    )


def inputs(name: str) -> dict[str, str]:
    """The hash of every file a step reads, after checking the steps before it."""
    step = STEPS[name]
    return {
        **{f"results/{f}": h for r in step.reads for f, h in load(r)["files"].items()},
        **{f"sources/{path.name}": records.sha256(path) for path in step.sources},
    }


def start(name: str) -> dict:
    """What a step's record says about its inputs. Call it before reading them."""
    return {**stamp(*STEPS[name].scripts), "inputs": inputs(name)}


def load(name: str) -> dict:
    """A step's record. Stops unless its files, and every step before it, came from
    the configured model and dataset, the current code and the files now here."""
    step = STEPS[name]
    record = records.read(RESULTS / name, {**source(), **step.details}, step.files)
    scripts = {*step.scripts, *(("batches.py",) if "batches" in record else ())}
    if record.get("code") != code(*scripts):
        raise ValueError(f"{name} came from another version of its scripts")
    if record.get("inputs") != (now := inputs(name)):
        saved = record.get("inputs") or {}
        changed = [f for f in {*saved, *now} if saved.get(f) != now.get(f)]
        raise ValueError(
            f"{name} was made from other versions of {', '.join(sorted(changed))}"
        )
    return record


def publish(name: str, details: dict, files: dict) -> None:
    """Save a step's files, by name, with its record."""
    if set(files) != set(STEPS[name].files):
        raise ValueError(f"{name} must describe {STEPS[name].files}")
    records.publish(
        RESULTS / name, details, {RESULTS / file: save for file, save in files.items()}
    )
