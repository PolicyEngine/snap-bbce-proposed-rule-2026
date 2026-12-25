"""The household example: a Pennsylvania parent with children aged 6 and 9."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import households  # noqa: E402
import run_config  # noqa: E402


# With the installed model -------------------------------------------------


@pytest.fixture(scope="module")
def at_the_limit() -> dict:
    """The model's gross income limit for three people, and SNAP around it."""
    from policyengine_us.system import system

    parameters = system.parameters("2026-10-01").gov
    guideline = parameters.hhs.fpg
    annual = (
        guideline.first_person.CONTIGUOUS_US
        + 2 * guideline.additional_person.CONTIGUOUS_US
    )
    share = parameters.usda.snap.income.limit.gross
    limit = int(np.ceil(round(annual * share / 12, 6)))
    return {"limit": limit, "assets": parameters.usda.snap.asset_test.limit.standard}


def test_the_proposal_ends_snap_just_over_each_limit(at_the_limit):
    limit, assets = at_the_limit["limit"], at_the_limit["assets"]
    earnings = (limit, limit + 0.01, limit + households.RAISE)
    savings = (assets, assets + 1)
    found = households.points(
        *((e, 0) for e in earnings), *((limit, s) for s in savings)
    )
    assert [row["earnings"] for row in found] == [*earnings, limit, limit]
    households.check_points(*found[:3])
    households.check_points(*found[3:])
    # Each family has its own SNAP: $100 more in earnings lowers it.
    assert found[2]["snap_current"] < found[0]["snap_current"]
    assert found[4]["snap_current"] == found[0]["snap_current"]


def test_a_sweep_gives_each_amount_its_own_snap(at_the_limit, monkeypatch):
    limit = at_the_limit["limit"]
    monkeypatch.setitem(households.MOST, "earnings", limit + 1)
    table = households.sweep("earnings")
    last = households.last_before_change(table, "earnings", table["passes_gross_test"])
    assert last == limit
    for row in households.points((0, 0), (2_000, 0), (limit, 0), (limit + 1, 0)):
        for name in ("snap_current", "snap_proposed"):
            assert table[name][row["earnings"]] == row[name]


def test_the_family_is_the_posts():
    family = households.situation((2_000, 500), (0, 0))
    first, second = family["households"].values()
    assert [len(first["members"]), len(second["members"])] == [3, 3]
    assert not set(first["members"]) & set(second["members"])
    assert households.MONTHS[0] == "2026-10" and households.MONTHS[-1] == "2027-09"
    assert len(households.MONTHS) == 12
    people = [family["people"][name] for name in first["members"]]
    parent = people[0]
    for year in households.YEARS:
        assert [p["age"][year] for p in people] == [30, 9, 6]
        assert parent["employment_income"][year] == 24_000
        assert parent["rent"][year] == 18_000
        assert parent["bank_account_assets"][year] == 500
        assert first["state_code"][year] == "PA"


# The script around the model ----------------------------------------------


LIMIT, ASSETS, LAST = 2_960, 3_000.0, 3_700


def rule(earnings, savings) -> dict:
    """SNAP that falls by a dollar for every ten, ends at $3,701 under current law and
    ends over either federal limit under the proposal."""
    current = 100.0 * (earnings <= LAST) + max(LAST - earnings, 0) // 10
    eligible = earnings <= LIMIT and savings <= ASSETS
    return {"snap_current": current, "snap_proposed": current * eligible}


@pytest.fixture
def run_script(tmp_path, monkeypatch):
    """Run the script with the made-up rule; return its two tables and its facts."""

    def points(*families) -> list[dict]:
        return [{"earnings": e, "savings": s, **rule(e, s)} for e, s in families]

    def sweep(name, earnings=0) -> pd.DataFrame:
        rows = [
            {name: x, **rule(**{"earnings": earnings, "savings": 0, name: x})}
            for x in range(households.MOST[name] + 1)
        ]
        table = pd.DataFrame(rows)
        return table.assign(passes_gross_test=table.get("earnings", 0) <= LIMIT)

    def publish(name, details, files):
        assert set(files) == set(run_config.STEPS[name].files)
        for file, save in files.items():
            save(tmp_path / file)

    monkeypatch.setattr(households, "points", points)
    monkeypatch.setattr(households, "sweep", sweep)
    monkeypatch.setattr(run_config, "start", lambda name: {})
    monkeypatch.setattr(run_config, "publish", publish)
    monkeypatch.setattr(
        run_config, "asset_limits", lambda months: dict.fromkeys(months, ASSETS)
    )

    def run():
        households.main()
        tables = [
            pd.read_csv(tmp_path / f"example_{name}.csv")
            for name in ("earnings", "savings")
        ]
        return *tables, json.loads((tmp_path / "example_facts.json").read_text())

    return run


def test_the_script_has_a_point_on_each_side_of_every_limit(run_script):
    earnings, savings, facts = run_script()
    assert facts["gross_income_limit"] == LIMIT
    assert facts["asset_limit"] == ASSETS
    assert facts["lowest_earnings_without_snap"] == 3_701
    assert [p["earnings"] for p in facts["earnings_points"]] == [2_960, 2_960.01, 3_060]
    assert [p["snap_current"] for p in facts["earnings_points"]] == [174, 173, 164]
    assert [p["snap_proposed"] for p in facts["earnings_points"]] == [174, 0, 0]
    assert [p["savings"] for p in facts["savings_points"]] == [3_000, 3_001]
    assert {p["earnings"] for p in facts["savings_points"]} == {LIMIT}
    assert [p["snap_proposed"] for p in facts["savings_points"]] == [174, 0]

    for name, table in (("earnings", earnings), ("savings", savings)):
        assert table[name].is_monotonic_increasing and table[name].is_unique
        assert not table.isna().any(axis=None)
        assert list(table) == [name, "snap_current", "snap_proposed"]
    by_earnings = earnings.set_index("earnings")
    assert by_earnings.snap_proposed[2_960] > 0 == by_earnings.snap_proposed[2_960.01]
    assert by_earnings.snap_current[3_700] > 0 == by_earnings.snap_current[3_701]
    assert {0, 50, 2_950, 3_000, 6_000} <= set(earnings["earnings"])
    by_savings = savings.set_index("savings")
    assert by_savings.snap_proposed[3_000] > 0 == by_savings.snap_proposed[3_001]
    assert (by_savings.snap_current == 174).all()


def test_an_asset_limit_that_changes_during_the_year_stops(run_script, monkeypatch):
    limits = {month: 3_000.0 + 250 * (month > "2027") for month in households.MONTHS}
    monkeypatch.setattr(run_config, "asset_limits", lambda months: limits)
    with pytest.raises(ValueError, match="asset limit changes during the year"):
        run_script()


def test_amounts_that_differ_between_months_stop():
    same = {month: np.array([10.0, 20.0]) for month in households.MONTHS}
    assert households.one_month(same, "snap").tolist() == [10, 20]
    changed = {**same, "2027-01": np.array([10.0, 21.0])}
    with pytest.raises(ValueError, match="snap differs between 2026-10 and 2027-01"):
        households.one_month(changed, "snap")


@pytest.mark.parametrize(
    "holds", [[True] * 4, [False] * 4, [True, False, True, False], [False, True] * 2]
)
def test_a_sweep_without_one_point_of_change_stops(holds):
    table = pd.DataFrame({"earnings": range(4)})
    good = pd.Series([True, True, False, False])
    assert households.last_before_change(table, "earnings", good) == 1
    with pytest.raises(ValueError, match="no single point of change in earnings"):
        households.last_before_change(table, "earnings", pd.Series(holds))


def test_points_that_dont_show_the_proposals_effect_stop():
    at = {"snap_current": 200.0, "snap_proposed": 200.0}
    over = {"snap_current": 190.0, "snap_proposed": 0.0}
    households.check_points(at, over)
    for wrong in ({**at, "snap_proposed": 199.0}, dict.fromkeys(at, 0.0)):
        with pytest.raises(ValueError, match="leave SNAP as it is"):
            households.check_points(wrong, over)
    for wrong in ({**over, "snap_proposed": 1.0}, dict.fromkeys(over, 0.0)):
        with pytest.raises(ValueError, match="only the proposal should end SNAP"):
            households.check_points(at, wrong)
