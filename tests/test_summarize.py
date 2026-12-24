"""The summary's figures, on made-up units whose answers are worked out by hand."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import bbce_params  # noqa: E402
import run_config  # noqa: E402
import summarize  # noqa: E402

FY = summarize.FY_MONTHS
MONTHS = sorted({*FY, *summarize.CY_MONTHS})
FIRST_HALF = FY[:6]
USDA = json.loads(run_config.USDA_INPUTS.read_text())
USDA_LIST = json.loads(run_config.USDA_LIMITS.read_text())


def person(age=40, **changes) -> dict:
    out = {"disabled": False, "excluded": False, "hours": 0.0, "earned": 0.0}
    return {"age": age, "pupil": 5 <= age <= 17, **out, **changes}


# A unit of one person that gets $100 a month under both sets of rules.
KEEPS = {
    "state": "PA",
    "w": 1.0,
    "people": [person()],
    "sb": 100.0,
    "sr": 100.0,
    "gross": True,
    "net": True,
    "asset": True,
    "tanf": False,
    "earnings": 0.0,
    "ratio": 1.0,
    "poor": (False, False),
    "reported": False,
}
OVER_INCOME = {**KEEPS, "sr": 0.0, "gross": False}
OVER_ASSETS = {**KEEPS, "sr": 0.0, "asset": False}
OVER_BOTH = {**OVER_INCOME, "asset": False}
OFF = {**KEEPS, "sb": 0.0, "sr": 0.0}


def during(months, value, otherwise):
    """A value that applies in some months only."""
    return lambda month: value if month in months else otherwise


def loses_in(months, unit, **changes) -> dict:
    """A unit that is like ``unit`` in some months and keeps its SNAP in others."""
    monthly = {k: during(months, unit[k], KEEPS[k]) for k in ("sr", "gross", "asset")}
    return {**KEEPS, **monthly, **changes}


def made_up(units: list[dict]) -> summarize.Runs:
    """Both runs' arrays, with one household per unit. Any monthly value may be a
    function of the month. ``w2028`` sets a different weight in 2028."""

    def at(value, month):
        return value(month) if callable(value) else value

    def unit(name, month=None, dtype=None):
        return np.array([at(u[name], month) for u in units], dtype=dtype)

    ids = np.arange(len(units)) + 1
    people = [(i, p) for i, u in zip(ids, units) for p in u["people"]]
    owner = np.array([i for i, _ in people])

    def each(name, month=None, dtype=None):
        return np.array([at(p[name], month) for _, p in people], dtype=dtype)

    # People come in another order than units, as in the dataset.
    order = np.random.default_rng(0).permutation(len(people))
    weight = unit("w", dtype=np.float32)
    old_weight = np.array([u.get("w2028", u["w"]) for u in units], dtype=np.float32)
    size = np.array([len(u["people"]) for u in units])
    shared = {
        "spm_unit_id": ids,
        "household_id": ids,
        "person_id": np.arange(len(people))[order] + 1,
        "person_spm_unit_id": owner[order],
        "person_household_id": owner[order],
        "spm_unit_weight_2028": old_weight,
        "spm_unit_weight_2029": weight,
        "household_state_code": unit("state", dtype=str),
        "spm_unit_size": size,
        "household_count_people": size,
        "age": each("age", dtype=np.float32)[order],
        "person_weight_2029": weight[owner - 1][order],
        "household_weight_2029": weight,
    }
    b, r = dict(shared), dict(shared)
    b["reported_snap"] = unit("reported", dtype=bool)
    b["reported_tanf"] = unit("tanf", dtype=bool)
    for year in ("2028", "2029"):
        b[f"age_{year}"] = shared["age"]
        b[f"is_usda_disabled_{year}"] = each("disabled", dtype=bool)[order]
        b[f"weekly_hours_worked_before_lsr_{year}"] = each("hours", dtype=float)[order]
        b[f"earned_income_{year}"] = each("earned", dtype=float)[order]
        b[f"is_in_k12_school_{year}"] = each("pupil", dtype=bool)[order]
        b[f"school_meal_fpg_ratio_{year}"] = unit("ratio", dtype=np.float32)
    for month in MONTHS:
        k = summarize.key(month)
        for run, name in ((b, "sb"), (r, "sr")):
            run[f"snap_{k}"] = unit(name, month, np.float32)
        b[f"categorical_{k}"] = np.ones(len(units), dtype=bool)
        r[f"categorical_{k}"] = unit("tanf", month, bool)
        for test, name in (("gross_income", "gross"), ("net_income", "net")):
            b[f"meets_snap_{test}_test_{k}"] = unit(name, month, bool)
        b[f"meets_snap_asset_test_{k}"] = unit("asset", month, bool)
        b[f"snap_earned_income_{k}"] = unit("earnings", month, float)
        b[f"is_snap_excluded_member_{k}"] = each("excluded", month, bool)[order]
    for i, run in enumerate((b, r)):
        run["snap_2029"] = sum(
            run[f"snap_{summarize.key(m)}"] for m in summarize.CY_MONTHS
        )
        poor = np.array([u["poor"][i] for u in units])
        run["spm_poverty_2029"] = run["spm_deep_poverty_2029"] = poor
        for name in ("school_meal_net_subsidy", "tanf", "snap_assets"):
            run[f"{name}_2029"] = np.zeros(len(units))
        run["wic_2029"] = np.zeros(len(people))
        run["household_benefits_2029"] = run["snap_2029"]
        run["household_net_income_2029"] = 20_000 + run["snap_2029"]
        run["household_income_decile_2029"] = np.arange(len(units)) % 10 + 1
    return summarize.Runs(b, r)


# National figures ---------------------------------------------------------


NATIONAL_UNITS = [
    {**KEEPS, "w": 50.0, "reported": True},
    # Over both limits, so it counts under income.
    {**OVER_BOTH, "w": 20.0, "sb": 40.0, "reported": True},
    {**OVER_ASSETS, "w": 30.0, "sb": 200.0},
    # Over the asset limit, but TANF cash keeps it on SNAP.
    {**KEEPS, "w": 10.0, "sb": 10.0, "sr": 10.0, "asset": False, "tanf": True},
    {**OFF, "w": 1_000.0, "asset": False},
]


def test_national_figures_by_hand():
    got = summarize.national(made_up(NATIONAL_UNITS), usda_benefits=1_000.0)
    assert got["avg_month_units"] == 110
    assert got["avg_month_losers"] == 50
    assert got["avg_month_losers_by_test"] == {"income": 20, "asset": 30, "other": 0}
    assert got["share_losing"] == pytest.approx(50 / 110)
    assert got["share_losing_by_test"]["income"] == pytest.approx(20 / 110)
    assert got["share_losing_by_test"]["asset"] == pytest.approx(30 / 110)
    # Each month: 50 x $100, 20 x $40, 30 x $200 and 10 x $10.
    assert got["baseline_snap"] == 12 * 11_900
    assert got["cut"] == 12 * 6_800
    assert got["cut_share_of_baseline_snap"] == pytest.approx(6_800 / 11_900)
    assert got["cut_by_test"] == {"income": 12 * 800, "asset": 12 * 6_000, "other": 0}
    assert got["asset_share_of_cut"] == pytest.approx(6_000 / 6_800)
    points = 100 * 30 / 110
    assert got["cut_per_point_of_asset_only_losers"] == pytest.approx(72_000 / points)
    # No unit loses SNAP while passing every test: no average, not $0.
    benefits = got["avg_monthly_benefit_losers"]
    assert benefits == {"income": 40, "asset": 200, "other": None}
    assert got["loss_rate_reporters"] == pytest.approx(20 / 70)
    assert got["loss_rate_added"] == pytest.approx(30 / 40)
    assert got["share_failing_asset_test"] == pytest.approx(60 / 110)
    assert got["share_keeping_categorical_eligibility"] == pytest.approx(10 / 110)
    assert got["cut_at_our_loss_share_of_usda_benefits"] == pytest.approx(
        1_000 * 6_800 / 11_900
    )


def test_a_unit_that_loses_snap_in_some_months_counts_in_those_months():
    """It loses SNAP from October to December 2028, when its weight is 12, and keeps
    it for the nine months of 2029, when its weight is 24."""
    unit = loses_in(FY[:3], OVER_ASSETS, w=24.0, w2028=12.0)
    got = summarize.national(made_up([unit]), 1.0)
    assert got["avg_month_units"] == (3 * 12 + 9 * 24) / 12
    assert got["avg_month_losers_by_test"] == {"income": 0, "asset": 3, "other": 0}
    assert got["cut"] == 3 * 12 * 100
    assert got["avg_monthly_benefit_losers"]["asset"] == 100


# Household types ----------------------------------------------------------


def test_household_types_by_hand():
    units = [
        {**OVER_ASSETS, "w": 10.0, "people": [person(35), person(10)], "earnings": 1},
        {**KEEPS, "w": 20.0, "people": [person(60)]},
        {**OVER_BOTH, "w": 30.0, "people": [person(59, disabled=True)]},
        # SNAP excludes the older disabled person, so this unit has neither type.
        {
            **KEEPS,
            "w": 40.0,
            "people": [person(40), person(70, disabled=True, excluded=True)],
        },
        # Eighteen isn't a child. An SSI recipient of 62 is disabled to SNAP.
        {
            **KEEPS,
            "w": 30.0,
            "people": [person(18), person(62, disabled=True)],
            "earnings": 500.0,
        },
    ]
    got = summarize.household_types(made_up(units))
    rows = {
        name: (
            row["avg_month_units"],
            row["avg_month_losers_by_test"]["income"],
            row["avg_month_losers_by_test"]["asset"],
        )
        for name, row in got["types"].items()
    }
    assert rows == {
        "with_children": (10, 0, 10),
        "without_children": (120, 30, 0),
        "with_member_60_or_older": (50, 0, 0),
        "with_disabled_member": (60, 30, 0),
        "with_disabled_member_under_60": (30, 30, 0),
        "with_earnings": (40, 0, 10),
    }
    disabled = got["types"]["with_disabled_member"]
    assert disabled["share_losing"] == 0.5
    assert disabled["share_losing_by_test"] == {"income": 0.5, "asset": 0, "other": 0}
    assert got["highest_share_losing"] == "with_children"
    assert got["lowest_share_losing"] == "with_member_60_or_older"


def test_the_ranking_uses_disabled_members_under_60():
    """Older disabled people make the wider group's share neither highest nor lowest."""
    young = [person(30, disabled=True)]
    old = [person(70, disabled=True)]
    child = [person(), person(9)]
    lowest = [
        {**KEEPS, "w": 9.0, "people": young},
        {**OVER_ASSETS, "w": 1.0, "people": young},
        {**OVER_ASSETS, "w": 90.0, "people": old},
        {**OVER_ASSETS, "w": 1.0, "people": child},
        {**KEEPS, "w": 4.0, "people": child},
        {**OVER_ASSETS, "w": 100.0, "earnings": 1.0},
    ]
    got = summarize.household_types(made_up(lowest))
    shares = {name: row["share_losing"] for name, row in got["types"].items()}
    assert shares["with_disabled_member_under_60"] == pytest.approx(0.1)
    assert shares["with_children"] == pytest.approx(0.2)
    assert shares["with_disabled_member"] == pytest.approx(0.91)
    assert got["lowest_share_losing"] == "with_disabled_member_under_60"

    # Now the wider group has the highest share of all the types but the narrower.
    highest = [
        {**OVER_ASSETS, "w": 9.0, "people": young},
        {**KEEPS, "w": 1.0, "people": young},
        {**KEEPS, "w": 90.0, "people": old},
        {**KEEPS, "w": 100.0, "earnings": 1.0},
    ]
    got = summarize.household_types(made_up(highest))
    assert got["highest_share_losing"] == "with_disabled_member_under_60"


def test_a_type_without_units_has_no_share():
    row = summarize.household_types(made_up([KEEPS]))["types"]["with_children"]
    assert row["avg_month_units"] == 0
    assert row["share_losing"] is None
    assert set(row["share_losing_by_test"].values()) == {None}


def test_a_units_type_can_change_during_the_year():
    child = person(10, excluded=during(FIRST_HALF, True, False))
    unit = {**OVER_ASSETS, "w": 12.0, "people": [person(), child]}
    unit["earnings"] = during(FY[:3], 100.0, 0.0)
    types = summarize.household_types(made_up([unit]))["types"]
    assert types["with_children"]["avg_month_units"] == 6
    assert types["without_children"]["avg_month_units"] == 6
    assert types["with_earnings"]["avg_month_losers"] == 3


def test_one_person_units_by_hand():
    units = [
        {**OVER_ASSETS, "w": 5.0, "people": [person(18)]},
        # A year of self-employment at a loss is work.
        {**KEEPS, "w": 7.0, "people": [person(59, earned=-100.0)]},
        {**OVER_INCOME, "w": 3.0, "people": [person(30, hours=20.0)]},
        # Too old, too young, and two people.
        {**OVER_ASSETS, "w": 11.0, "people": [person(60)]},
        {**KEEPS, "w": 13.0, "people": [person(17)]},
        {**OVER_ASSETS, "w": 17.0, "people": [person(30), person(30)]},
    ]
    got = summarize.one_person_units(made_up(units))
    counts = {k: (v["avg_month_units"], v["avg_month_losers"]) for k, v in got.items()}
    assert counts == {"all": (15, 8), "worked": (10, 3), "no_work": (5, 5)}
    idle = got["no_work"]
    assert idle["share_of_all_units"] == pytest.approx(5 / 56)
    assert idle["share_of_all_losers"] == pytest.approx(5 / 36)
    assert idle["avg_month_losers_by_test"] == {"income": 0, "asset": 5, "other": 0}


# School children ----------------------------------------------------------


def pupils(ratio, w, count=1, unit=OVER_ASSETS, **changes) -> dict:
    people = [person(), person(3), *([person(9)] * count)]
    return {**unit, "ratio": ratio, "w": w, "people": people, **changes}


def test_school_children_by_income_with_ratios_at_the_limits():
    just_over = np.nextafter(np.float32(1.3), np.float32(2))
    units = [
        pupils(1.3, 10.0, count=2),
        pupils(just_over, 5.0),
        pupils(1.85, 6.0, sr=during(FIRST_HALF, 0.0, 100.0)),
        pupils(1.86, 4.0),
        pupils(1.0, 100.0, unit=KEEPS),
    ]
    got = summarize.school_children_losing_snap(made_up(units))
    # The unit at 185% loses SNAP in half of the months.
    assert got["children"] == {
        "up_to_130_pct": 20,
        "131_to_185_pct": 5 + 3,
        "above_185_pct": 4,
    }
    assert got["total"] == 32
    assert sum(got["shares"].values()) == pytest.approx(1)


def test_a_child_without_an_income_ratio_stops():
    runs = made_up([pupils(float("nan"), 1.0)])
    with pytest.raises(ValueError, match="income ratio is missing in 2028"):
        summarize.school_children_losing_snap(runs)


# Poverty ------------------------------------------------------------------


ENTERS = (False, True)
LEAVES = (True, False)


def test_the_poverty_table_counts_sampled_units_not_people():
    family = [person(30), person(4), person(9)]
    units = [
        {**OVER_ASSETS, "w": 50_000.0, "poor": ENTERS, "people": family},
        {**OVER_ASSETS, "w": 1.0, "poor": LEAVES, "people": [person(70), person(66)]},
        # No weight, no change in poverty, and poor both before and after.
        {**OVER_ASSETS, "w": 0.0, "poor": ENTERS, "people": [*family, person(80)]},
        {**OVER_ASSETS, "w": 5.0, "people": family},
        {**OVER_ASSETS, "w": 5.0, "poor": (True, True), "people": [person(70)]},
    ]
    runs = made_up(units)
    weight = runs.b["person_weight_2029"].astype(float)
    table = summarize.poverty_table(runs, weight)
    for measure in ("spm", "deep"):
        counts = {
            name: table[f"{measure}_{name}"]["sampled_units_changing"]
            for name in summarize.age_groups(runs.b["age"])
        }
        assert counts == {
            "all": 2,
            "children_under_18": 1,
            "adults_18_64": 1,
            "seniors_65_plus": 1,
        }
    assert table["spm_children_under_18"]["entering"] == 100_000
    assert table["spm_seniors_65_plus"]["exiting"] == 2


# Poverty by the test a unit failed ----------------------------------------


def test_poverty_entry_goes_to_the_first_test_failed():
    january, february = "2029-01", "2029-02"
    units = [
        # Over only assets in January, and over income from February.
        {
            **OVER_ASSETS,
            "gross": during([january], True, False),
            "w": 1.0,
            "poor": ENTERS,
            "people": [person(30), person(8)],
        },
        # Loses SNAP from February, over both limits.
        {
            **OVER_BOTH,
            "sr": during([*FY[:3], january], 100.0, 0.0),
            "w": 10.0,
            "poor": ENTERS,
        },
        {**OVER_INCOME, "w": 100.0, "poor": ENTERS, "people": [person(70)]},
        # Lost SNAP in 2028 only, so its 2029 poverty has another cause.
        loses_in(FY[:3], OVER_ASSETS, w=1_000.0, poor=ENTERS),
        # Poor before and after, and never poor.
        {**OVER_ASSETS, "w": 1e4, "poor": (True, True)},
        {**OVER_ASSETS, "w": 1e5},
    ]
    runs = made_up(units)
    assert summarize.first_loss_group(runs, [january, february]).tolist() == [
        *(1, 0, 0, -1, 1, 1)
    ]
    got = summarize.poverty_entry_by_test(runs)
    assert got["all"]["entering"] == 2 + 10 + 100 + 1_000
    assert got["all"]["entering_by_test"] == {
        "income": 110,
        "asset": 2,
        "other": 0,
        "no_snap_loss": 1_000,
    }
    assert got["all"]["asset_share"] == pytest.approx(2 / 1_112)
    assert got["children_under_18"]["entering_by_test"]["asset"] == 1
    assert got["seniors_65_plus"]["entering_by_test"]["income"] == 100
    table = summarize.poverty_table(runs, runs.b["person_weight_2029"].astype(float))
    for name, row in got.items():
        assert sum(row["entering_by_test"].values()) == row["entering"]
        assert table[f"spm_{name}"]["entering"] == row["entering"]


# USDA's shares ------------------------------------------------------------


TARGETS = (0.054, 0.115)


def class_multipliers(details) -> list[float]:
    return list(details["class_multipliers"].values())


def test_units_already_at_usdas_shares_keep_their_weights():
    """Exactly 5.4% lose SNAP over income and 11.5% over only assets."""
    units = [
        {**OVER_BOTH, "w": 54.0, "poor": ENTERS},
        {**OVER_ASSETS, "w": 115.0, "poor": ENTERS},
        {**KEEPS, "w": 831.0},
        {**OFF, "w": 500.0, "poor": (True, True)},
    ]
    runs = made_up(units)
    multiplier, details = summarize.usda_share_multipliers(runs, TARGETS)
    np.testing.assert_allclose(multiplier, 1, rtol=1e-12)
    assert class_multipliers(details) == pytest.approx([1, 1, 1])
    assert list(details["shares_before"].values()) == pytest.approx(
        [0.054, 0.115, 0.831]
    )


def test_the_multipliers_reach_usdas_shares():
    """Units lose SNAP, not just fail a test: TANF cash keeps the fourth unit on SNAP,
    so it belongs with the units that keep it."""
    units = [
        {**OVER_INCOME, "w": 10.0, "poor": ENTERS},
        {**OVER_ASSETS, "w": 20.0, "poor": ENTERS, "people": [person(), person(4)]},
        {**KEEPS, "w": 60.0},
        {**KEEPS, "w": 10.0, "asset": False, "tanf": True},
        {**OFF, "w": 100.0, "poor": (True, True)},
    ]
    runs = made_up(units)
    multiplier, details = summarize.usda_share_multipliers(runs, TARGETS)
    expected = [0.54, 0.575, 83.1 / 70, 83.1 / 70, 1]
    assert multiplier.tolist() == pytest.approx(expected)
    assert list(details["shares_after"].values()) == pytest.approx([*TARGETS, 0.831])
    totals = summarize.monthly_totals(runs, FY, multiplier=lambda m: multiplier)
    assert totals["units"] == pytest.approx(100)
    assert totals["losers_income"] == pytest.approx(5.4)
    assert totals["losers_asset"] == pytest.approx(11.5)

    unit = runs.person_spm_index()
    weight = runs.b["person_weight_2029"].astype(float) * multiplier[unit]
    everyone = summarize.poverty_table(runs, weight)["spm_all"]
    # 5.4 people in the first unit and twice 11.5 in the second.
    assert everyone["entering"] == pytest.approx(5.4 + 23)
    people = 5.4 + 23 + 83.1 + 100
    assert everyone["population"] == pytest.approx(people)
    assert everyone["baseline_rate"] == pytest.approx(100 / people)


def test_part_year_losses_reach_usdas_shares_with_one_weight_per_unit():
    """The first unit loses SNAP over assets for six months and keeps it for six.
    Its weight must be 2.3 so that 100 x 2.3 / 2 = 115 units lose SNAP that way. The
    third unit's must be 0.895, because 831 - 115 = 716 = 800 x 0.895."""
    units = [
        loses_in(FIRST_HALF, OVER_ASSETS, w=100.0),
        {**OVER_INCOME, "w": 100.0},
        {**KEEPS, "w": 800.0},
    ]
    multiplier, details = summarize.usda_share_multipliers(made_up(units), TARGETS)
    assert multiplier.tolist() == pytest.approx([2.3, 0.54, 0.895])
    assert class_multipliers(details) == pytest.approx([0.54, 3.705, 0.895])


def test_months_without_snap_keep_their_weight():
    """The first unit is on SNAP, and loses it over income, in half of the months. Its
    weight is the average of 1 and the income multiplier x. With 100 units, half the
    time: 100 (1 + x) / 2 / 2 = 5.4% of 1,000, so x = 1.16."""
    months = during(FIRST_HALF, 100.0, 0.0)
    units = [
        {**OVER_INCOME, "sb": months, "w": 100.0},
        {**OVER_ASSETS, "w": 150.0},
        {**KEEPS, "w": 800.0},
    ]
    multiplier, details = summarize.usda_share_multipliers(made_up(units), TARGETS)
    assert class_multipliers(details) == pytest.approx([1.16, 115 / 150, 831 / 800])
    assert multiplier[0] == pytest.approx(1.08)


def test_impossible_shares_stop():
    with pytest.raises(ValueError, match="no SNAP units to reweight"):
        summarize.usda_share_multipliers(made_up([KEEPS, OVER_ASSETS]), TARGETS)
    # Nearly all the units that keep SNAP do so for a quarter of the year only.
    units = [
        {**OVER_INCOME, "w": 90.0},
        loses_in(FY[:9], OVER_ASSETS, w=900.0),
        {**KEEPS, "w": 10.0},
    ]
    with pytest.raises(ValueError, match="negative weights"):
        summarize.usda_share_multipliers(made_up(units), TARGETS)
    with pytest.raises(ValueError, match="leave out a group"):
        summarize.usda_share_multipliers(made_up(units), (0.0, 0.115))


# The net income practice --------------------------------------------------


OVER_NET = {**OVER_INCOME, "gross": True, "net": False, "state": "GA"}
THREE = [person(), person(9), person(4)]
EXCLUDED = person(excluded=True)
NET_UNITS = [
    {**KEEPS, "state": "GA", "w": 1_000.0, "people": THREE},
    {**OVER_NET, "w": 1.0, "people": THREE[:2]},
    {**OVER_NET, "w": 2.0, "people": THREE},
    # Three people, of whom SNAP counts two.
    {**OVER_NET, "w": 4.0, "people": [*THREE[:2], EXCLUDED]},
    # Categorically eligible through TANF cash, so the limit doesn't apply.
    {**OVER_NET, "w": 8.0, "people": THREE, "sr": 100.0, "tanf": True},
    # Over only the asset limit, and over the net limit in another state.
    {**OVER_ASSETS, "state": "GA", "w": 16.0, "people": THREE},
    {**OVER_NET, "state": "KY", "w": 32.0, "people": THREE},
]


def test_the_net_practice_removes_only_units_it_denies():
    runs = made_up(NET_UNITS)
    before = summarize.national(runs, 1.0)
    got = summarize.net_income_practice(runs, runs.spm_state(), {"GA": 3}, 1.0)
    assert got["states"] == {"GA": 3}
    assert got["avg_month_units_removed"] == 2
    assert got["baseline_snap_removed"] == 2 * 100 * 12
    after = got["all"]
    assert before["avg_month_losers"] == 1 + 2 + 4 + 16 + 32
    assert after["avg_month_losers"] == 1 + 4 + 16 + 32
    assert after["avg_month_units"] == before["avg_month_units"] - 2
    assert after["cut"] == before["cut"] - 2 * 100 * 12
    assert after["avg_month_losers_by_test"] == {"income": 37, "asset": 16, "other": 0}
    listed = {"GA": 3, "KY": 3}
    both = summarize.net_income_practice(runs, runs.spm_state(), listed, 1.0)
    assert both["avg_month_units_removed"] == pytest.approx(34)


@pytest.mark.parametrize(
    ("state", "size", "over_net", "denied"),
    [
        ("AR", 1, True, True),
        ("GA", 2, True, False),
        ("GA", 3, True, True),
        ("GA", 4, True, True),
        # Units at or under the net limit pass the federal test.
        ("AR", 1, False, False),
        ("GA", 3, False, False),
    ],
)
def test_each_state_denies_units_from_its_own_size(state, size, over_net, denied):
    unit = {**OVER_NET, "state": state, "w": 1_000.0, "people": [person()] * size}
    unit |= {"net": not over_net, "gross": False}
    runs = made_up([unit, KEEPS])
    listed = {"AL": 3, "AR": 1, "GA": 3, "NM": 3}
    got = summarize.net_income_practice(runs, runs.spm_state(), listed, 1.0)
    assert got["avg_month_units_removed"] == pytest.approx(1_000 * denied)
    assert got["baseline_snap_removed"] == 1_200_000 * denied
    assert got["all"]["avg_month_losers"] == 1_000 * (not denied)


def test_a_unit_exactly_at_the_net_limit_passes_the_models_test():
    """The sensitivity takes the net test from the model: three people, by month."""
    from policyengine_us import Simulation
    from policyengine_us.system import system

    month = "2028-10"
    people = {f"p{i}": {"age": {"2028": 30}} for i in range(9)}
    trios = {f"u{i}": [f"p{3 * i + j}" for j in range(3)] for i in range(3)}
    entity = {name: {"members": ids} for name, ids in trios.items()}
    states = {n: {**u, "state_code": {"2028": "GA"}} for n, u in entity.items()}

    def passes(net_incomes):
        units = {
            name: {
                **unit,
                "snap_unit_size": {month: 3},
                "snap_net_income": {month: income},
            }
            for (name, unit), income in zip(entity.items(), net_incomes, strict=True)
        }
        situation = {"people": people, "spm_units": units, "households": states}
        return Simulation(situation=situation).calculate(
            "meets_snap_net_income_test", month
        )

    guideline = system.parameters(month + "-01").gov.hhs.fpg
    annual = (
        guideline.first_person.CONTIGUOUS_US
        + 2 * guideline.additional_person.CONTIGUOUS_US
    )
    limit = float(np.ceil(round(annual / 12, 6)))
    assert passes([limit - 1, limit, limit + 1]).tolist() == [True, True, False]


def test_the_net_practice_follows_each_months_members():
    third = person(excluded=during(FIRST_HALF, True, False))
    unit = {**OVER_NET, "w": 12.0, "people": [*THREE[:2], third]}
    runs = made_up([unit, {**KEEPS, "state": "GA"}])
    got = summarize.net_income_practice(runs, runs.spm_state(), {"GA": 3}, 1.0)
    assert got["avg_month_units_removed"] == 6
    assert got["all"]["avg_month_losers"] == 6


def test_an_empty_net_practice_list_gives_the_main_results():
    runs = made_up([*NET_UNITS, *NATIONAL_UNITS, loses_in(FY[:3], OVER_BOTH, w=0.1)])
    state = runs.spm_state()
    changed, removed = summarize.with_net_practice(runs, state, {})
    assert removed == {"avg_month_units_removed": 0, "baseline_snap_removed": 0}
    assert changed.b.keys() == runs.b.keys()
    for name, values in runs.b.items():
        assert changed.b[name].dtype == values.dtype
        np.testing.assert_array_equal(changed.b[name], values)
    got = summarize.net_income_practice(runs, state, {}, 1.0)
    assert got["all"] == summarize.national(runs, 1.0)


def test_a_unit_over_the_net_limit_that_keeps_snap_stops():
    """The proposal's run should already deny it, so something else is wrong."""
    runs = made_up([{**OVER_NET, "people": THREE, "sr": 50.0}])
    with pytest.raises(ValueError, match="over the net limit keep SNAP in 2028-10"):
        summarize.with_net_practice(runs, runs.spm_state(), {"GA": 3})


SIZES = ("0", "-1", "2.5", "3.0", "true", "null", '"3"')


@pytest.mark.parametrize(
    ("listed", "message"),
    [
        ('{"GA": 3, "GA": 1}', "appears twice in GA, GA"),
        ('["GA"]', "smallest size denied"),
        ('"GA"', "smallest size denied"),
        ('{"ID": 3}', "lists ID"),
        ('{"ga": 3}', "lists ga"),
        *((f'{{"KY": 1, "GA": {size}}}', "whole number from 1 for GA") for size in SIZES),
    ],
)
def test_a_wrong_net_practice_list_stops(tmp_path, monkeypatch, listed, message):
    path = tmp_path / "list.json"
    monkeypatch.setattr(run_config, "NET_PRACTICE", path)
    for good in ({"GA": 3, "KY": 1}, {}):
        path.write_text(json.dumps({"states": good}))
        assert summarize.net_practice_states({"GA", "KY"}) == good
    path.write_text(f'{{"states": {listed}}}')
    with pytest.raises(ValueError, match=message):
        summarize.net_practice_states({"GA", "KY"})


def test_the_committed_net_practice_list_is_valid():
    params = pd.read_csv(run_config.BBCE_PARAMS)
    summarize.net_practice_states(
        set(params.loc[params["has_bbce_2029_07_01"], "state"])
    )


# States -------------------------------------------------------------------


STATE_UNITS = [
    {**KEEPS, "state": "PA", "w": 60.0},
    {**OVER_BOTH, "state": "PA", "w": 10.0},
    {**OVER_ASSETS, "state": "PA", "w": 30.0, "sb": 200.0},
    loses_in(FY[:3], OVER_ASSETS, state="TX", w=12.0),
    {**OVER_INCOME, "state": "TX", "w": 6.0, "sb": 50.0},
    # Off SNAP, and without a weight: neither is a sampled SNAP unit.
    {**OFF, "state": "TX", "w": 7.0},
    {**OVER_INCOME, "state": "TX", "w": 0.0},
    {**KEEPS, "state": "ID", "w": 5.0},
]


def table_of(units):
    runs = made_up(units)
    params = pd.read_csv(run_config.BBCE_PARAMS)
    table = summarize.state_table(
        runs,
        runs.spm_state(),
        params,
        USDA["state_share_losing"],
        USDA_LIST["states"],
    )
    return runs, table


def test_the_state_table_by_hand():
    runs, table = table_of(STATE_UNITS)
    rows = table.set_index("state")
    pa, tx, idaho = rows.loc["PA"], rows.loc["TX"], rows.loc["ID"]
    assert list(table["state"]) == ["ID", "PA", "TX"]
    assert (pa.avg_month_units, pa.avg_month_losers) == (100, 40)
    assert (pa.share_losing_income, pa.share_losing_asset) == (0.1, 0.3)
    assert pa.share_losing == 0.4
    assert pa.cut == 12 * (10 * 100 + 30 * 200)
    assert (pa.sampled_units, pa.sampled_units_losing) == (3, 2)
    # The first Texas unit loses SNAP in three months of twelve.
    assert (tx.avg_month_losers_asset, tx.avg_month_losers_income) == (3, 6)
    assert tx.cut == 3 * 12 * 100 + 12 * 6 * 50
    assert (tx.sampled_units, tx.sampled_units_losing) == (2, 2)
    assert (idaho.avg_month_losers, idaho.cut, idaho.sampled_units_losing) == (0, 0, 0)
    assert pa.usda_share_losing == USDA["state_share_losing"]["PA"]
    assert pa.has_bbce_2029_07_01 and not idaho.has_bbce_2029_07_01


def test_states_add_up_to_the_nation():
    runs, table = table_of(STATE_UNITS)
    whole = summarize.national(runs, 1.0)
    assert table["cut"].sum() == whole["cut"]
    assert table["baseline_snap"].sum() == whole["baseline_snap"]
    assert table["avg_month_units"].sum() == pytest.approx(whole["avg_month_units"])
    for test, losers in whole["avg_month_losers_by_test"].items():
        assert table[f"avg_month_losers_{test}"].sum() == pytest.approx(losers)
    top = summarize.top_states(table, 2)
    assert top["states"] == ["PA", "TX"]
    assert top["share_of_national_cut"] == 1


def test_a_state_without_rules_or_a_usda_share_stops():
    runs = made_up(STATE_UNITS)
    state, params = runs.spm_state(), pd.read_csv(run_config.BBCE_PARAMS)
    shares = USDA["state_share_losing"]
    with pytest.raises(ValueError, match="no BBCE rules"):
        summarize.state_table(runs, state, params[params.state != "TX"], shares, {})
    with pytest.raises(KeyError, match="TX"):
        summarize.state_table(runs, state, params, {"PA": 0.1, "ID": 0.1}, {})


def limits(gross, hheod, asset) -> dict:
    return dict(zip(summarize.LISTED_LIMITS, (gross, hheod, asset), strict=True))


def test_usdas_limits_are_beside_ours_with_the_differences_marked():
    none = "non-BBCE"
    ours = {
        "AA": ("2", "2", "none"),
        "BB": ("1.65", "none", "25000"),
        "CC": ("2.0", "2", "SNAP limits"),
        "DD": (none, none, none),
        "EE": (none, none, none),
        "FF": ("2", "2", "none"),
    }
    usda = {
        "AA": limits("1.3", "1.3", "none"),
        "BB": limits("1.65", "1.65", "25000"),
        "CC": limits("2", "1.5 with earned income", "none"),
        "EE": limits("2", "2", "none"),
    }
    rules = pd.DataFrame([{"state": st, **limits(*x)} for st, x in ours.items()])
    table = summarize.with_usda_limits(rules, usda).set_index("state")
    differs = table[[f"{name}_differs" for name in summarize.LISTED_LIMITS]]
    assert dict(zip(table.index, differs.to_numpy().tolist())) == {
        "AA": [True, True, False],
        "BB": [False, True, False],
        "CC": [False, True, True],
        # Neither has BBCE, only USDA lists it, and only the model has it.
        "DD": [False, False, False],
        "EE": [True, True, True],
        "FF": [True, True, True],
    }
    for name in summarize.LISTED_LIMITS:
        assert table[name].tolist() == rules[name].tolist()
        assert table[f"usda_{name}"].to_dict() == {
            st: usda[st][name] if st in usda else "not listed" for st in ours
        }
    with pytest.raises(ValueError, match="USDA's list has CC, unknown"):
        summarize.with_usda_limits(rules[rules.state != "CC"], usda)


def test_the_state_table_marks_ohio():
    """The model admits Ohio households up to 200% of the guideline. USDA lists 130%."""
    _, table = table_of([{**KEEPS, "state": "OH"}, {**KEEPS, "state": "PA"}])
    rows = table.set_index("state")
    assert float(rows.gross_limit_share_fpg["OH"]) == 2
    assert float(rows.usda_gross_limit_share_fpg["OH"]) == 1.3
    marks = [f"{name}_differs" for name in summarize.LISTED_LIMITS]
    assert rows.loc["OH", marks].tolist() == [True, True, False]
    assert rows.loc["PA", marks].tolist() == [False] * 3


def test_usdas_list_is_complete():
    listed = USDA_LIST["states"]
    assert len(listed) == 44  # the page's own count
    assert listed.keys() <= set(pd.read_csv(run_config.BBCE_PARAMS)["state"])
    assert USDA_LIST["_notes"].keys() <= listed.keys()
    for row in listed.values():
        assert row.keys() == set(summarize.LISTED_LIMITS)
    with_assets = {st for st, row in listed.items() if row["asset_limit_usd"] != "none"}
    assert with_assets == {"AR", "LA", "NE", "TX"}


def test_the_notes_give_both_loss_rates_and_the_sources():
    whole = {"loss_rate_reporters": 0.1234, "loss_rate_added": None}
    notes = summarize.state_notes(whole, USDA_LIST, "2027-01-20T00:00:00Z")
    assert "- Households that reported SNAP: 12.3%\n" in notes
    assert "- Households we add: not available\n" in notes
    model = run_config.CONFIG["policyengine_us"]
    for fact in (
        "2027-01-20T00:00:00Z",
        f"policyengine-us {model['release']} (commit {model['rev']})",
        run_config.DATA_BUILD_ID,
        f"({USDA_LIST['url']}), updated {USDA_LIST['page_updated']}",
        *USDA_LIST["_notes"].values(),
    ):
        assert fact in notes


# Groups must add up, whatever the units -----------------------------------


@pytest.mark.parametrize("seed", range(5))
def test_groups_add_up_to_the_nation(seed):
    rng = np.random.default_rng(seed)
    kinds = [KEEPS, OVER_INCOME, OVER_ASSETS, OVER_BOTH, OFF, OVER_NET]
    units = [
        {
            **kinds[rng.integers(len(kinds))],
            "w": rng.uniform(1, 9),
            "state": rng.choice(["PA", "TX", "GA"]),
            "ratio": rng.uniform(0, 3),
            "poor": ENTERS if rng.random() < 0.5 else (False, False),
            "people": [
                person(
                    int(rng.integers(0, 90)),
                    disabled=rng.random() < 0.3,
                    hours=10.0 * (rng.random() < 0.5),
                )
                for _ in range(rng.integers(1, 5))
            ],
        }
        for _ in range(200)
    ]
    runs, table = table_of(units)
    whole = summarize.national(runs, 1.0)
    count, tests = whole["avg_month_losers"], whole["avg_month_losers_by_test"]
    assert 0 < count < whole["avg_month_units"]
    assert sum(tests.values()) == pytest.approx(count)
    assert sum(whole["cut_by_test"].values()) == pytest.approx(whole["cut"])
    assert table["avg_month_losers"].sum() == pytest.approx(count)
    types = summarize.household_types(runs)["types"]
    single = summarize.one_person_units(runs)
    for field in ("avg_month_units", "avg_month_losers"):
        halves = types["with_children"][field] + types["without_children"][field]
        assert halves == pytest.approx(whole[field])
        worked = single["worked"][field] + single["no_work"][field]
        assert worked == pytest.approx(single["all"][field])
    entry = summarize.poverty_entry_by_test(runs)
    ages = ("children_under_18", "adults_18_64", "seniors_65_plus")
    assert sum(entry[a]["entering"] for a in ages) == pytest.approx(
        entry["all"]["entering"]
    )
    _, details = summarize.usda_share_multipliers(runs, TARGETS)
    assert list(details["shares_after"].values()) == pytest.approx([*TARGETS, 0.831])


# The whole script ---------------------------------------------------------


@pytest.fixture
def run_main(tmp_path, monkeypatch):
    """Save made-up runs the way the national ones are, run the script on them with a
    net practice list, and return the summary, the 2029 state table and the record's
    details. The committed list isn't used, so it can change without these tests."""
    net_practice = tmp_path / "net_practice.json"
    monkeypatch.setattr(run_config, "NET_PRACTICE", net_practice)
    monkeypatch.setattr(summarize, "RESULTS", tmp_path)
    monkeypatch.setattr(run_config, "start", lambda _: {"run_utc": "2027-01-20"})
    monkeypatch.setattr(
        bbce_params, "read", lambda: pd.read_csv(run_config.BBCE_PARAMS)
    )
    monkeypatch.setattr(
        run_config, "asset_limits", lambda months: dict.fromkeys(months, 3_000.0)
    )
    monkeypatch.setattr(
        summarize, "take_up_flags", lambda ids: np.ones(len(ids), dtype=bool)
    )
    record = {}

    def publish(name, details, files):
        assert set(files) == set(run_config.STEPS[name].files)
        record.update(details)
        for file, save in files.items():
            save(tmp_path / file)

    monkeypatch.setattr(run_config, "publish", publish)

    def run(units, without=(), listed=None):
        net_practice.write_text(json.dumps({"states": listed or {}}))
        runs = made_up(units)
        for scenario, arrays in (("baseline", runs.b), ("reform", runs.r)):
            kept = {
                k: v
                for k, v in arrays.items()
                if not any(k.startswith(w) for w in without)
            }
            of_2028 = {k for k in kept if "2028" in k}
            shared = set(summarize.ID_ARRAYS)
            parts = {"fy2028": of_2028 | shared, "cy2029": kept.keys() - of_2028}
            for part, names in parts.items():
                np.savez(
                    tmp_path / f"arrays_{scenario}_{part}.npz",
                    **{k: kept[k] for k in names},
                )
        summarize.main()
        summary = json.loads((tmp_path / "summary.json").read_text())
        return summary, pd.read_csv(tmp_path / "states_fy2029.csv"), record

    return run


MAIN_UNITS = [
    *STATE_UNITS,
    pupils(1.5, 9.0, reported=True),
    {**OVER_BOTH, "w": 3.0, "poor": ENTERS, "reported": True},
    {**KEEPS, "state": "AK", "w": 40.0, "reported": True, "people": [person(70)]},
    {**OVER_ASSETS, "state": "AR", "w": 5.0},
    *NET_UNITS,
]


def test_the_script_writes_every_output(run_main, tmp_path):
    summary, states, record = run_main(MAIN_UNITS)
    assert summary["unavailable_outputs"] == record["unavailable_outputs"] == {}
    assert summarize.DETAIL_OUTPUTS.keys() <= summary.keys()
    whole = summary["fy2029"]["all"]
    runs = made_up(MAIN_UNITS)
    expected = summarize.national(runs, USDA["baseline_benefits_fy2029"])
    assert whole == json.loads(json.dumps(summarize.to_jsonable(expected)))
    practice = summary["net_income_practice_fy2029"]
    assert practice["states"] == {} and practice["all"] == whole
    notes = (tmp_path / "states_fy2029_notes.md").read_text()
    assert f"that reported SNAP: {whole['loss_rate_reporters']:.1%}\n" in notes
    assert f"we add: {whole['loss_rate_added']:.1%}\n" in notes
    assert "made at 2027-01-20" in notes
    assert states["cut"].sum() == pytest.approx(whole["cut"])
    assert summary["school_children_losing_snap_fy2029"]["total"] == 9 + 2 + 1 + 4 + (
        16 + 32
    )
    at_usda = summary["usda_shares_fy2029"]
    assert at_usda["share_losing_by_test"]["income"] == pytest.approx(0.054)
    assert at_usda["share_losing_by_test"]["asset"] == pytest.approx(0.115)
    assert at_usda["avg_month_units"] == pytest.approx(whole["avg_month_units"])
    main, reweighted = (
        summary[name]["spm_all"]
        for name in ("poverty_cy2029", "poverty_cy2029_at_usda_shares")
    )
    # The one person who enters poverty, for whom the weight is 3, is in a unit over
    # an income limit all year. Those units go to 5.4% of the caseload.
    income = whole["share_losing_by_test"]["income"]
    assert main["entering"] == 3
    assert reweighted["entering"] == pytest.approx(3 * 0.054 / income)
    entry = summary["poverty_entry_by_test_cy2029"]["all"]
    assert entry["entering"] == main["entering"]


def test_a_filled_net_practice_list_changes_only_the_sensitivity(run_main):
    """Units of weight 2 (three people in Georgia) and 7 (one in Arkansas) get $100 a
    month now, fail the net test and are denied. The one-person Georgia unit isn't."""
    units = [
        *MAIN_UNITS,
        {**OVER_NET, "state": "AR", "w": 7.0},
        {**OVER_NET, "w": 64.0},
    ]
    main, main_states, _ = run_main(units)
    listed = {"AL": 3, "AR": 1, "GA": 3, "NM": 3}
    summary, states, _ = run_main(units, listed=listed)
    practice = summary.pop("net_income_practice_fy2029")
    whole = main["fy2029"]["all"]
    assert practice["states"] == listed
    assert practice["avg_month_units_removed"] == pytest.approx(9)
    assert practice["baseline_snap_removed"] == pytest.approx(9 * 1_200)
    after = practice["all"]
    assert after["avg_month_losers"] == pytest.approx(whole["avg_month_losers"] - 9)
    assert after["avg_month_units"] == pytest.approx(whole["avg_month_units"] - 9)
    assert after["cut"] == pytest.approx(whole["cut"] - 9 * 1_200)
    del main["net_income_practice_fy2029"]
    assert summary == main
    pd.testing.assert_frame_equal(states, main_states)


def test_older_runs_name_what_they_cant_give(run_main, capsys):
    """The new outputs are left out by name. None is a zero."""
    new = (
        "age_",
        "is_usda_disabled",
        "weekly_hours",
        "earned_income",
        "is_in_k12",
        "school_meal_fpg_ratio",
        "is_snap_excluded",
        "snap_earned_income",
    )
    summary, states, record = run_main(MAIN_UNITS, without=new)
    missing = summary["unavailable_outputs"]
    assert missing == record["unavailable_outputs"] == summarize.DETAIL_OUTPUTS
    assert not summarize.DETAIL_OUTPUTS.keys() & summary.keys()
    printed = capsys.readouterr().err
    for output, arrays in missing.items():
        assert f"can't make {output}: the baseline runs lack {arrays[0]}" in printed
    # The rest needs only what the older runs have.
    full, full_states, _ = run_main(MAIN_UNITS)
    for name in summary.keys() - {"unavailable_outputs"}:
        assert summary[name] == full[name]
    pd.testing.assert_frame_equal(states, full_states)


@pytest.mark.parametrize("array", ["age_2028", "snap_earned_income_2029_09"])
def test_one_missing_array_is_enough_to_leave_an_output_out(array):
    arrays = set(made_up([KEEPS]).b)
    assert summarize.unavailable(arrays) == {}
    missing = summarize.unavailable(arrays - {array})
    assert missing["household_types_fy2029"] == [array]
    assert "school_children_losing_snap_fy2029" not in missing


def test_the_script_says_what_is_missing_before_it_stops(tmp_path, monkeypatch, capsys):
    """Runs by an older script have records the first check refuses."""
    monkeypatch.setattr(summarize, "RESULTS", tmp_path)
    np.savez(tmp_path / "arrays_baseline_cy2029.npz", age=np.ones(1))

    def refuse(_):
        raise ValueError("came from another version of its scripts")

    monkeypatch.setattr(run_config, "start", refuse)
    with pytest.raises(ValueError, match="another version"):
        summarize.main()
    assert "can't make household_types_fy2029" in capsys.readouterr().err
    assert not (tmp_path / "summary.json").exists()


def test_every_array_the_summary_needs_is_saved():
    """The runs save each array that the new outputs read, under the same name."""
    import run_scenarios

    saved = {
        name
        for part in run_config.PARTS
        for name in run_scenarios.details("baseline", part)
    }
    for arrays in summarize.DETAIL_OUTPUTS.values():
        assert set(arrays) <= saved
