"""A small national run, start to finish, on made-up families."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import batches  # noqa: E402
import run_config  # noqa: E402
import run_scenarios  # noqa: E402

FAMILIES = 3
# In 2029: about 190% of the poverty guideline for three people, and enough child
# care costs to leave a SNAP benefit.
EARNINGS = 56_000
CHILD_CARE = 18_000


def in_2024(variable: str, amount: float) -> float:
    """The 2024 input that the model projects to an amount in 2029."""
    from policyengine_core.parameters import get_parameter
    from policyengine_us import CountryTaxBenefitSystem

    system = CountryTaxBenefitSystem()
    index = get_parameter(system.parameters, system.variables[variable].uprating)
    return amount * index("2024-01-01") / index("2029-01-01")


def dataset(path: Path) -> None:
    """Philadelphia parents with children of 6 and 3, each reporting SNAP.

    Their income is over 185% of the poverty guideline, the limit for WIC and
    reduced-price meals, and under Pennsylvania's 200% SNAP limit. So SNAP is their
    only way into the other two programs, and the proposal ends their SNAP.
    """
    from policyengine_us.data.dataset_schema import USSingleYearDataset

    earnings = in_2024("employment_income_before_lsr", EARNINGS)
    child_care = in_2024("spm_unit_pre_subsidy_childcare_expenses", CHILD_CARE)
    ids = np.arange(FAMILIES) + 1
    person = pd.DataFrame(
        {
            "person_id": np.arange(3 * FAMILIES) + 1,
            "age": [35, 6, 3] * FAMILIES,
            "employment_income": [earnings, 0.0, 0.0] * FAMILIES,
            "social_security_disability": 0.0,
            "meets_ssi_disability_criteria": False,
        }
    )
    for group in run_config.GROUPS:
        person[f"person_{group}_id"] = np.repeat(ids, 3)
    person["person_marital_unit_id"] = person["person_id"]
    groups = {g: pd.DataFrame({f"{g}_id": ids}) for g in run_config.GROUPS}
    groups["marital_unit"] = pd.DataFrame({"marital_unit_id": person["person_id"]})
    groups["household"] = groups["household"].assign(
        household_weight=1_000.0, state_fips=42, county_fips="42101"
    )
    groups["spm_unit"] = groups["spm_unit"].assign(
        receives_snap=True,
        receives_tanf=[False] * (FAMILIES - 1) + [True],
        takes_up_snap_if_eligible=True,
        spm_unit_pre_subsidy_childcare_expenses=child_care,
    )
    USSingleYearDataset(person=person, **groups, time_period=2024).save(str(path))


@pytest.fixture
def small_run(tmp_path, monkeypatch):
    """Run a scenario's 2029 part on the made-up families; return its arrays."""
    file = tmp_path / "families.h5"
    dataset(file)
    monkeypatch.setattr(run_config, "DATASET", file)
    monkeypatch.setattr(batches, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(batches, "finished", lambda *_: False)
    monkeypatch.setattr(run_scenarios, "check", dict)
    # One month is enough here, and faster.
    parts = {"cy2029": {"year": 2029, "months": ["2029-01"]}}
    monkeypatch.setattr(run_config, "PARTS", parts)
    monkeypatch.setattr(run_scenarios, "PARTS", parts)

    # A batch goes through the model's guard, which can build the reform's copy of
    # current law before anything is calculated.
    monkeypatch.setattr(batches, "BATCHES", tmp_path / "batches")
    monkeypatch.setattr(batches, "count", lambda: 1)
    monkeypatch.setattr(batches, "dataset", lambda batch: (file, {}))

    def run(scenario: str, batch: int | None = None) -> dict:
        run_scenarios.main(scenario, "cy2029", batch)
        arrays, record = batches.outputs(scenario, "cy2029", batch)
        saved = json.loads(record.read_text())
        assert saved["dropped_inputs"] == ["receives_snap"]
        with np.load(arrays, allow_pickle=False) as out:
            return dict(out)

    return run


@pytest.mark.parametrize("batch", [None, 1])
def test_families_that_lose_snap_lose_what_came_with_it(small_run, batch):
    current, proposed = small_run("baseline", batch), small_run("reform", batch)
    # The last family reports TANF cash, so it keeps SNAP and all that follows.
    loses = np.array([True] * (FAMILIES - 1) + [False])
    assert current["reported_snap"].all()
    np.testing.assert_array_equal(current["reported_tanf"], ~loses)
    snap, meals, wic = "snap_2029", "school_meal_net_subsidy_2029", "wic_2029"
    assert (current[snap] > 0).all()
    assert (proposed[snap][loses] == 0).all()
    # Pennsylvania gives every pupil a free breakfast, so some value is left.
    assert (proposed[meals][loses] < current[meals][loses] / 2).all()
    children = np.tile([False, False, True], FAMILIES)
    assert (current[wic][children] > 0).all()
    assert (proposed[wic][children & np.repeat(loses, 3)] == 0).all()
    for name in (snap, meals):
        np.testing.assert_array_equal(proposed[name][~loses], current[name][~loses])
    np.testing.assert_array_equal(proposed[wic][-3:], current[wic][-3:])


def test_a_run_that_keeps_reported_snap_stops(small_run, monkeypatch):
    monkeypatch.setattr(run_scenarios, "drop_inputs", lambda sim: None)
    with pytest.raises(ValueError, match="receives_snap is still set in 2029-01"):
        small_run("reform")
