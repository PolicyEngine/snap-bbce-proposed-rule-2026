"""A small national run, start to finish, on made-up families."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import batches  # noqa: E402
import households  # noqa: E402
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
            "weekly_hours_worked_before_lsr": [40.0, 0.0, 0.0] * FAMILIES,
            # Enough for SNAP to count the last parent as disabled.
            "social_security_disability": [0.0] * (3 * FAMILIES - 3) + [1.0, 0.0, 0.0],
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


def test_a_run_saves_who_the_units_are_and_what_else_they_lose(small_run):
    current, proposed = small_run("baseline"), small_run("reform")
    parents = np.tile([True, False, False], FAMILIES)
    pupils = np.tile([False, True, False], FAMILIES)
    loses = np.array([True] * (FAMILIES - 1) + [False])
    np.testing.assert_array_equal(current["age_2029"], [35, 6, 3] * FAMILIES)
    np.testing.assert_array_equal(current["age_2029"], current["age"])
    np.testing.assert_array_equal(
        current["is_usda_disabled_2029"], parents & np.repeat(~loses, 3)
    )
    np.testing.assert_array_equal(
        current["weekly_hours_worked_before_lsr_2029"], 40 * parents
    )
    np.testing.assert_allclose(current["earned_income_2029"], EARNINGS * parents, 1e-3)
    np.testing.assert_allclose(
        current["snap_earned_income_2029_01"], EARNINGS / 12, 1e-3
    )
    assert not current["is_snap_excluded_member_2029_01"].any()
    np.testing.assert_array_equal(current["is_in_k12_school_2029"], pupils)
    ratio = current["school_meal_fpg_ratio_2029"]
    assert ((ratio > 1.85) & (ratio < 2)).all()
    assert current["takes_up_school_meals_if_eligible_2029"].all()

    # Over 185% of the guideline, lunch is free only through SNAP or TANF cash.
    # Pennsylvania gives every pupil a free breakfast.
    for unit in ("", "child_"):
        lunch, breakfast = (
            f"school_meal_{unit}lunch_tier_2029",
            (f"school_meal_{unit}breakfast_tier_2029"),
        )
        lost = np.repeat(loses, 3) if unit else loses
        assert set(current[lunch]) == {"FREE"}
        np.testing.assert_array_equal(proposed[lunch], np.where(lost, "PAID", "FREE"))
        assert set(current[breakfast]) == set(proposed[breakfast]) == {"FREE"}

    toddlers = np.tile([False, False, True], FAMILIES)
    np.testing.assert_array_equal(current["wic_2029_01"] > 0, toddlers)
    np.testing.assert_array_equal(
        proposed["wic_2029_01"] > 0, toddlers & np.repeat(~loses, 3)
    )
    assert len(proposed["medicaid_enrolled_2029"]) == 3 * FAMILIES
    # The proposal can't change these, so its run leaves them out.
    for name in ("age_2029", "is_usda_disabled_2029", "snap_earned_income_2029_01"):
        assert name not in proposed


# What a run saves about SNAP units ----------------------------------------


def test_every_month_of_fiscal_2029_has_its_details():
    saved = {
        scenario: {
            name
            for part in run_config.PARTS
            for name in run_scenarios.details(scenario, part)
        }
        for scenario in run_config.REFORMS
    }
    months = [f"2028_{m}" for m in (10, 11, 12)] + [
        f"2029_{m:02d}" for m in range(1, 13)
    ]
    person_and_unit = ("lunch", "breakfast", "child_lunch", "child_breakfast")
    both = {
        *(f"wic_{m}" for m in months),
        "medicaid_enrolled_2028",
        "medicaid_enrolled_2029",
        *(f"school_meal_{meal}_tier_2029" for meal in person_and_unit),
    }
    assert saved["reform"] == both
    assert saved["baseline"] == both | {
        *(f"is_snap_excluded_member_{m}" for m in months),
        *(f"snap_earned_income_{m}" for m in months),
        *(
            f"{name}_{year}"
            for year in (2028, 2029)
            for name in (
                "age",
                "is_usda_disabled",
                "weekly_hours_worked_before_lsr",
                "earned_income",
                "is_in_k12_school",
                "school_meal_fpg_ratio",
                "takes_up_school_meals_if_eligible",
            )
        ),
    }


def made_up_variables() -> dict:
    """A model with every variable the runs check, as they expect it."""
    groups = [
        (run_scenarios.MONTHLY_DETAILS, "month"),
        (run_scenarios.ANNUAL_DETAILS | run_scenarios.MEAL_TIERS, "year"),
        (dict.fromkeys(run_scenarios.TEST_VARIABLES, ("spm_unit", ())), "month"),
    ]
    return {
        name: SimpleNamespace(
            entity=SimpleNamespace(key=entity), definition_period=period
        )
        for group, period in groups
        for name, (entity, _) in group.items()
    }


def test_a_model_without_a_needed_variable_stops():
    variables = made_up_variables()
    # Older releases lack countable resources, and the runs do without it.
    assert run_scenarios.COUNTABLE_RESOURCES not in variables
    run_scenarios.check_variables(variables)
    for name in variables:
        others = {k: v for k, v in variables.items() if k != name}
        with pytest.raises(ValueError, match=f"lacks {name}$"):
            run_scenarios.check_variables(others)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"entity": SimpleNamespace(key="household")}, "by household and year"),
        ({"definition_period": "month"}, "by person and month"),
    ],
)
def test_a_variable_of_another_entity_or_period_stops(change, message):
    variables = made_up_variables()
    vars(variables["is_usda_disabled"]).update(change)
    with pytest.raises(ValueError, match=f"is_usda_disabled is {message}, not person"):
        run_scenarios.check_variables(variables)


def test_the_installed_model_has_every_needed_variable():
    from policyengine_us import CountryTaxBenefitSystem

    run_scenarios.check_variables(CountryTaxBenefitSystem().variables)


def test_a_check_stops_on_a_missing_variable_before_a_run(monkeypatch):
    """The start check itself must look at the installed model."""
    monkeypatch.setattr(run_config, "check_committed", lambda: None)
    monkeypatch.setattr(run_config, "check_dataset", lambda: None)
    monkeypatch.setattr(run_config, "stamp", lambda *_: {})
    monkeypatch.setattr(run_config, "dataset_columns", lambda: {"spm_unit": set()})
    monkeypatch.setattr(run_config, "check_columns", lambda _: ("spm_unit", "x"))
    monkeypatch.setattr(batches, "count", lambda: 1)
    monkeypatch.setitem(
        run_scenarios.ANNUAL_DETAILS, "no_such_variable", ("person", ("baseline",))
    )
    with pytest.raises(ValueError, match="lacks no_such_variable"):
        run_scenarios.check()


def test_a_run_that_keeps_reported_snap_stops(small_run, monkeypatch):
    monkeypatch.setattr(run_scenarios, "drop_inputs", lambda sim: None)
    with pytest.raises(ValueError, match="receives_snap is still set in 2029-01"):
        small_run("reform")


def test_reported_snap_would_otherwise_keep_the_other_benefits(small_run, monkeypatch):
    """Why the runs drop it. If this fails, the model no longer needs the drop, or
    these families no longer show the problem."""
    monkeypatch.setattr(run_scenarios, "drop_inputs", lambda sim: None)
    monkeypatch.setattr(run_scenarios, "check_dropped", lambda sim, months: None)
    current, proposed = small_run("baseline"), small_run("reform")
    assert (proposed["snap_2029"][:-1] == 0).all()
    for name in ("school_meal_net_subsidy_2029", "wic_2029"):
        assert current[name].any()
        np.testing.assert_array_equal(proposed[name], current[name])


@pytest.mark.parametrize("limits", [[3_000.0], [3_250.0, 3_500.0]])
def test_the_savings_example_has_a_point_on_each_side_of_the_limit(
    tmp_path, monkeypatch, limits
):
    def point(earnings: float, savings: float = 0) -> dict:
        row = {"earnings": earnings, "savings": savings}
        for name in households.SCENARIOS:
            passes = name == "current" or savings <= limits[0]
            row |= {f"snap_{name}": 100.0 * passes, f"net_income_{name}": earnings}
        return row

    def sweep(variable, start, stop, count, base) -> pd.DataFrame:
        key = "earnings" if variable == "employment_income" else "savings"
        rows = [
            point(**{"earnings": 0, **base, key: float(x)})
            for x in np.linspace(start, stop, count)
        ]
        other = "savings" if key == "earnings" else "earnings"
        return pd.DataFrame(rows).drop(columns=other).rename(columns={key: variable})

    def publish(name, details, files):
        for file, save in files.items():
            save(tmp_path / file)

    edges = [
        f"{kind}_dollar_{w}_snap_2029-{m}"
        for m in ("01", "10")
        for kind, w in (("last", "with"), ("first", "without"))
    ]
    monkeypatch.setattr(households, "cliffs", lambda: dict.fromkeys(edges, 37_488.0))
    monkeypatch.setattr(households, "asset_limits", lambda: limits)
    monkeypatch.setattr(households, "point", point)
    monkeypatch.setattr(households, "sweep", sweep)
    monkeypatch.setattr(run_config, "start", lambda name: {})
    monkeypatch.setattr(run_config, "publish", publish)
    households.main()

    table = pd.read_csv(tmp_path / "example_savings.csv")
    assert table["savings"].is_monotonic_increasing and table["savings"].is_unique
    assert not table.isna().any(axis=None)
    snap = table.set_index("savings")["snap_proposed"]
    assert snap[limits[0]] > 0 == snap[limits[0] + 0.01]
    facts = json.loads((tmp_path / "example_facts.json").read_text())
    assert facts["asset_limits"] == limits
    points = [row["savings"] for row in facts["savings_points"]]
    assert points == sorted({0, *limits, *(x + 0.01 for x in limits), 5_000})
