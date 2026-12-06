"""Run current law and USDA's proposed rule on PolicyEngine's certified US data.

Each scenario runs through policyengine.py's managed microsimulation in two
parts, one process each, so no process holds two simulated years at once (one
process holding 2028 and 2029 passed the machine's 20 GB per-run ceiling):

- ``fy2028``: October to December 2028, the first three months of fiscal 2029;
- ``cy2029``: the twelve months of 2029 and the annual 2029 outcomes.

Each part saves ``results/arrays_<scenario>_<part>.npz``. Run them under the
machine's heavy-run lock:

    heavy_run.sh bbce-baseline-fy2028 .venv/bin/python -I scripts/run_scenarios.py baseline fy2028
    heavy_run.sh bbce-baseline-cy2029 .venv/bin/python -I scripts/run_scenarios.py baseline cy2029
    heavy_run.sh bbce-reform-fy2028   .venv/bin/python -I scripts/run_scenarios.py reform fy2028
    heavy_run.sh bbce-reform-cy2029   .venv/bin/python -I scripts/run_scenarios.py reform cy2029

The reform removes the non-cash TANF route (broad-based categorical
eligibility) from SNAP's list of categorical eligibility programs,
``gov.usda.snap.categorical_eligibility``, leaving SSI and TANF cash. The
baseline formula for ``meets_snap_categorical_eligibility`` reads that list
directly, so this parametric change is the whole reform.
"""

from __future__ import annotations

import importlib.metadata as metadata
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

# The rule reaches the full caseload in fiscal 2029 (RIA). We need the months
# of fiscal 2029 (October 2028 to September 2029) and calendar 2029.
PARTS = {
    "fy2028": {"year": 2028, "months": [f"2028-{m:02d}" for m in (10, 11, 12)]},
    "cy2029": {"year": 2029, "months": [f"2029-{m:02d}" for m in range(1, 13)]},
}
YEAR = 2029

# The certified Microcosm release that policyengine.py 6.22.2's bundle pins
# (build populace-us-2024-spm-20260915). The bundle certifies it for
# policyengine-us 2.2.2 only, so policyengine.py refuses the managed route for
# 2.171.3. We pass the same file explicitly (allow_unmanaged) after checking
# its SHA-256 against the bundle's certified artifact. The national release is
# not on policyengine.py's legacy-SPM registry, so the explicit route applies
# the same SPM handling as the managed one.
CERTIFIED_SHA256 = "6496cc4393d4d3c6574f76eca231de5898c803b9067645591fd5c4d3e65aee84"
DATA_BUILD_ID = "populace-us-2024-spm-20260915"
DATASET = Path(
    "~/.cache/huggingface/hub/datasets--policyengine--populace-us/snapshots/"
    "8ab57ffc2ca41d8af631ff62ebbce95e966299f3/populace_us_2024.h5"
).expanduser()

REFORMS = {
    "baseline": None,
    "reform": {
        "gov.usda.snap.categorical_eligibility": {
            "2026-01-01.2100-12-31": ["ssi", "tanf"]
        }
    },
}

# Federal SNAP tests do not depend on the categorical eligibility list, so
# they are saved from the baseline run only.
TEST_VARIABLES = [
    "meets_snap_gross_income_test",
    "meets_snap_net_income_test",
    "meets_snap_asset_test",
]


def log(message: str) -> None:
    import resource

    # ru_maxrss is in bytes on macOS.
    peak_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9
    print(
        f"[{time.strftime('%H:%M:%S')}] {message} (peak RSS {peak_gb:.1f} GB)",
        file=sys.stderr,
        flush=True,
    )


def values(sim, variable: str, period) -> np.ndarray:
    return np.asarray(sim.calculate(variable, period).values)


def annual(sim, variable: str, year: int) -> np.ndarray:
    """Annual total of a monthly variable."""
    return (
        np.asarray(sim.calculate_add(variable, year).values)
        if hasattr(sim, "calculate_add")
        else np.asarray(sim.calc(variable, period=year).values)
    )


def check_dataset() -> None:
    import hashlib

    digest = hashlib.sha256()
    with open(DATASET, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            digest.update(chunk)
    if digest.hexdigest() != CERTIFIED_SHA256:
        raise ValueError(f"{DATASET} is not the certified {DATA_BUILD_ID} file")


def reported_snap_by_spm_unit(
    dataset_path: str, spm_unit_ids: np.ndarray
) -> np.ndarray:
    """Whether the SPM unit reported SNAP in the CPS (SPM_SNAPSUB > 0)."""
    import pandas as pd

    with pd.HDFStore(dataset_path, mode="r") as store:
        person = store.select("person", columns=["person_spm_unit_id", "SPM_SNAPSUB"])
    reported = person.groupby("person_spm_unit_id")["SPM_SNAPSUB"].max() > 0
    missing = ~pd.Index(spm_unit_ids).isin(reported.index)
    if missing.any():
        raise ValueError(f"{missing.sum()} SPM units missing from the dataset")
    return reported.reindex(spm_unit_ids).to_numpy(dtype=bool)


def main(scenario: str, part: str) -> None:
    import policyengine as pe

    reform = REFORMS[scenario]
    year, months = PARTS[part]["year"], PARTS[part]["months"]
    log(f"building {scenario} {part} simulation")
    check_dataset()
    kwargs = {} if reform is None else {"reform": reform}
    sim = pe.us.managed_microsimulation(
        dataset=str(DATASET), allow_unmanaged=True, **kwargs
    )
    bundle = dict(getattr(sim, "policyengine_bundle", {}) or {})

    out: dict[str, np.ndarray] = {}
    # Identifiers and structure, in the part's year. Both parts save them so
    # summarize.py can check that the parts line up.
    out["spm_unit_id"] = values(sim, "spm_unit_id", year)
    out["household_id"] = values(sim, "household_id", year)
    out["person_id"] = values(sim, "person_id", year)
    out["person_spm_unit_id"] = values(sim, "person_spm_unit_id", year)
    out["person_household_id"] = values(sim, "person_household_id", year)
    out[f"spm_unit_weight_{year}"] = values(sim, "spm_unit_weight", year)
    if part == "cy2029":
        out["household_state_code"] = values(sim, "state_code_str", YEAR).astype(str)
        out["spm_unit_size"] = values(sim, "spm_unit_size", YEAR)
        out["household_count_people"] = values(sim, "household_count_people", YEAR)
        out["age"] = values(sim, "age", YEAR)
        out["person_weight_2029"] = values(sim, "person_weight", YEAR)
        out["household_weight_2029"] = values(sim, "household_weight", YEAR)

    # Monthly SNAP and eligibility.
    for month in months:
        log(f"{scenario}: SNAP {month}")
        key = month.replace("-", "_")
        out[f"snap_{key}"] = values(sim, "snap", month)
        out[f"categorical_{key}"] = values(
            sim, "meets_snap_categorical_eligibility", month
        )
        if scenario == "baseline":
            for variable in TEST_VARIABLES:
                out[f"{variable}_{key}"] = values(sim, variable, month)

    if part == "cy2029":
        # Annual outcomes.
        log(f"{scenario}: annual outcomes")
        out["snap_2029"] = annual(sim, "snap", YEAR)
        out["school_meal_net_subsidy_2029"] = values(
            sim, "school_meal_net_subsidy", YEAR
        )
        out["wic_2029"] = annual(sim, "wic", YEAR)
        out["tanf_2029"] = annual(sim, "tanf", YEAR)
        out["snap_assets_2029"] = values(sim, "snap_assets", YEAR)
        log(f"{scenario}: household income and poverty")
        out["household_benefits_2029"] = values(sim, "household_benefits", YEAR)
        out["household_net_income_2029"] = values(sim, "household_net_income", YEAR)
        out["household_income_decile_2029"] = values(
            sim, "household_income_decile", YEAR
        )
        out["spm_poverty_2029"] = values(sim, "spm_unit_is_in_spm_poverty", YEAR)
        out["spm_deep_poverty_2029"] = values(
            sim, "spm_unit_is_in_deep_spm_poverty", YEAR
        )

    RESULTS.mkdir(exist_ok=True)
    stem = f"{scenario}_{part}"
    if scenario == "baseline" and part == "cy2029":
        # Save first, so a failure here never loses the simulation output.
        np.savez_compressed(RESULTS / f"arrays_{stem}.npz", **out)
        out["reported_snap"] = reported_snap_by_spm_unit(
            str(DATASET), out["spm_unit_id"]
        )

    np.savez_compressed(RESULTS / f"arrays_{stem}.npz", **out)
    meta = {
        "scenario": scenario,
        "part": part,
        "months": months,
        "reform": reform,
        "packages": {
            name: metadata.version(name)
            for name in (
                "policyengine",
                "policyengine-us",
                "policyengine-core",
                "spm-calculator",
                "microdf-python",
            )
        },
        "dataset": {"build_id": DATA_BUILD_ID, "sha256": CERTIFIED_SHA256},
        "bundle": {
            k: v
            for k, v in bundle.items()
            if isinstance(v, (str, int, float, bool, type(None)))
        },
    }
    (RESULTS / f"run_{stem}.json").write_text(json.dumps(meta, indent=2, default=str))
    log(f"{scenario} {part}: done")


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in REFORMS or sys.argv[2] not in PARTS:
        raise SystemExit("usage: run_scenarios.py baseline|reform fy2028|cy2029")
    main(sys.argv[1], sys.argv[2])
