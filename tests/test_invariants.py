"""Invariants the runs and the summary must satisfy.

    .venv/bin/python -I -m pytest tests

The property tests on the reweighting run anywhere. The data tests need the
four run files in results/ and skip without them.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import net_test_gap  # noqa: E402
import run_config  # noqa: E402
import summarize  # noqa: E402

RESULTS = ROOT / "results"
# States without broad-based categorical eligibility in July 2029 in these runs
# (policyengine-us 2.171.3 with the Indiana, Louisiana and Ohio rules). A test
# checks the list against the parameter table.
NON_BBCE = {"ID", "IN", "KS", "MS", "MO", "SD", "TN", "UT", "WY"}
MONTHS = [f"2028-{m:02d}" for m in (10, 11, 12)] + [
    f"2029-{m:02d}" for m in range(1, 13)
]


# Net income test gap -------------------------------------------------------


gap_only = pytest.mark.skipif(
    not run_config.NET_TEST_GAP, reason="this release has the corrected net tests"
)


def test_the_non_bbce_list_matches_the_state_table():
    params = pd.read_csv(run_config.BBCE_PARAMS).set_index("state")
    listed = params.index[~params["has_bbce_2029_07_01"]]
    assert set(listed) == NON_BBCE


@gap_only
def test_gap_comparison_states_have_no_net_test_or_asset_limit():
    params = pd.read_csv(run_config.BBCE_PARAMS).set_index("state")
    states = net_test_gap.comparison_states(params.reset_index())
    estimated = {*net_test_gap.MAIN, *net_test_gap.SCENARIO, *net_test_gap.COUNTED}
    assert states and not set(states) & estimated
    chosen = params.loc[states]
    assert (chosen["asset_limit_usd"] == "none").all()
    tested = chosen[["net_income_test_non_hheod", "net_income_test_hheod"]]
    assert not tested.to_numpy().any()


@gap_only
def test_gap_covers_every_bbce_state_with_a_net_test():
    """The estimated states are exactly the BBCE states the model tests in July
    2029."""
    params = pd.read_csv(run_config.BBCE_PARAMS).set_index("state")
    bbce = params["has_bbce_2029_07_01"]
    tested = params[["net_income_test_non_hheod", "net_income_test_hheod"]]
    tested = tested.eq(True).any(axis=1)
    assert set(params.index[bbce & tested]) == {
        *net_test_gap.MAIN,
        *net_test_gap.SCENARIO,
        *net_test_gap.COUNTED,
    }
    assert set(net_test_gap.MAIN) == {"AR", "HI", "LA", "ND", "RI"}
    assert set(net_test_gap.SCENARIO) == set(net_test_gap.SCENARIO_BROAD) == {"AL"}
    assert set(net_test_gap.COUNTED) == {"NE", "OK"}


def test_gap_states_use_their_bands_and_asset_groups():
    """Arkansas uses units that pass or are exempt from the gross test, Louisiana
    units that pass the asset test, and Alabama units whose members are all
    elderly or disabled."""
    split = lambda asset: (("gross_test", asset), ("above_gross", asset))  # noqa: E731
    assert net_test_gap.MAIN == {
        "AR": (("gross_test", False),),
        "HI": (("all", False),),
        "LA": (("all", True),),
        "ND": (("all", False),),
        "RI": (("all", False),),
    }
    assert net_test_gap.BANDED == {
        "AR": (("gross_test", False),),
        "HI": split(False),
        "LA": split(True),
        "ND": split(False),
        "RI": split(False),
    }
    assert net_test_gap.SCENARIO == {"AL": (("all_ed", False),)}
    assert net_test_gap.SCENARIO_BROAD == {"AL": (("all_ed_broad", False),)}


@settings(max_examples=300, deadline=None)
@given(
    part=st.floats(min_value=1, max_value=1e6),
    share=st.floats(min_value=0, max_value=0.99),
    cut_per_unit=st.floats(min_value=0, max_value=1e4),
    scale=st.floats(min_value=0.01, max_value=100),
    failing=st.floats(min_value=0, max_value=1e6),
    band=st.sampled_from(net_test_gap.BANDS),
    asset=st.booleans(),
)
def test_gap_ratio_recovers_a_state_that_applied_the_test(
    part, share, cut_per_unit, scale, failing, band, asset
):
    """A state `scale` times a comparison state, but with its units over the net
    limit removed, gets back `scale` times the comparison state's units over it.

    Where the ratio uses units passing the asset test, units failing it in either
    state don't count."""
    over = part * share
    suffix = "_pass_asset" if asset else ""
    row = {f"{kind}_{b}{sfx}": 0.0 for kind in ("part", "over", "over_cut")
           for b in net_test_gap.BANDS for sfx in ("", "_pass_asset")}
    row.update({
        f"part_{band}{suffix}": part,
        f"over_{band}{suffix}": over,
        f"over_cut_{band}{suffix}": over * cut_per_unit,
    })
    target = {k: 0.0 for k in row}
    target[f"part_{band}{suffix}"] = (part - over) * scale
    if asset:
        row[f"part_{band}"] = part + failing
        row[f"over_{band}"] = over + failing * share
        row[f"over_cut_{band}"] = (over + failing * share) * cut_per_unit * 3
        target[f"part_{band}"] = (part - over) * scale + failing
    else:
        target[f"part_{band}_pass_asset"] = failing
    states = pd.DataFrame({"XX": row, "YY": target}).T
    got = net_test_gap.ratio_estimate(
        states, states.loc[["XX"]], {"YY": ((band, asset),)}
    )["YY"]
    assert np.isclose(got["units"], over * scale)
    assert np.isclose(got["cut"], over * cut_per_unit * scale)


def synthetic_runs(units: list[dict]) -> summarize.Runs:
    """One person per unit and household, the same in every fiscal-year month."""
    n = len(units)
    ids = np.arange(1, n + 1)
    col = lambda name: np.array([u[name] for u in units])  # noqa: E731
    b = {
        "spm_unit_id": ids,
        "person_id": ids,
        "household_id": ids,
        "person_spm_unit_id": ids,
        "person_household_id": ids,
        "household_state_code": col("state").astype(object),
        "spm_unit_weight_2028": col("w").astype(float),
        "spm_unit_weight_2029": col("w").astype(float),
    }
    r = {}
    for month in summarize.FY_MONTHS:
        k = summarize.key(month)
        b[f"snap_{k}"] = col("sb").astype(float)
        b[f"categorical_{k}"] = col("cat").astype(bool)
        b[f"meets_snap_net_income_test_{k}"] = col("net").astype(bool)
        b[f"meets_snap_gross_income_test_{k}"] = col("gross").astype(bool)
        b[f"meets_snap_asset_test_{k}"] = col("asset").astype(bool)
        r[f"snap_{k}"] = col("sr").astype(float)
        r[f"categorical_{k}"] = col("cat_reform").astype(bool)
    return summarize.Runs(b, r)


def test_gap_unit_months_selects_only_bbce_units_over_the_net_limit():
    base = dict(sb=100.0, sr=0.0, cat=True, cat_reform=False, net=True,
                gross=True, asset=True, w=1.0)
    units = [
        # Counted: loses BBCE under the proposal and fails the net test.
        {**base, "state": "NE", "w": 10.0, "net": False},
        # Over the limit but keeps categorical eligibility another way.
        {**base, "state": "NE", "w": 20.0, "net": False, "sr": 100.0,
         "cat_reform": True},
        # Within the limit.
        {**base, "state": "NE", "w": 30.0},
        # Exempt from the federal gross test (an elderly or disabled member).
        {**base, "state": "XX", "w": 5.0, "sb": 50.0, "net": False},
        # Fails the gross test and the asset test.
        {**base, "state": "XX", "w": 7.0, "sb": 40.0, "net": False,
         "gross": False, "asset": False},
        # Passes the gross test and fails the asset test.
        {**base, "state": "XX", "w": 11.0, "sb": 30.0, "net": False,
         "asset": False},
        # Fails the gross test and passes the asset test.
        {**base, "state": "XX", "w": 13.0, "sb": 20.0, "net": False,
         "gross": False},
        # Doesn't receive SNAP.
        {**base, "state": "XX", "w": 100.0, "sb": 0.0, "net": False},
        {**base, "state": "OK", "w": 4.0, "sb": 0.0},
    ]
    ed = {
        "narrow": np.array([0, 0, 0, 1, 0, 0, 0, 0, 0], dtype=bool),
        "broad": np.array([0, 0, 0, 1, 1, 0, 0, 0, 0], dtype=bool),
    }
    months = len(summarize.FY_MONTHS)
    got = net_test_gap.unit_months(synthetic_runs(units), ed)
    assert got.at["NE", "part_all"] == 60.0
    assert got.at["NE", "over_all"] == 10.0
    assert got.at["NE", "over_cut_all"] == 10.0 * 100.0 * months
    assert got.at["NE", "lose"] == 40.0
    assert got.at["XX", "over_all"] == 36.0
    assert got.at["XX", "over_gross_test"] == 16.0
    assert got.at["XX", "over_above_gross"] == 20.0
    assert got.at["XX", "over_all_pass_asset"] == 18.0
    assert got.at["XX", "part_all_pass_asset"] == 18.0
    assert got.at["XX", "over_gross_test_pass_asset"] == 5.0
    assert got.at["XX", "over_above_gross_pass_asset"] == 13.0
    assert got.at["XX", "over_cut_above_gross_pass_asset"] == 13.0 * 20.0 * months
    assert got.at["XX", "over_all_ed"] == 5.0
    assert got.at["XX", "over_all_ed_broad"] == 12.0
    assert got.at["OK", "over_all"] == 0.0
    net = net_test_gap.estimate(got, got.loc[["XX"]], rules={})
    assert net["counted"] == {
        "NE": {"units": 10.0, "cut": 10.0 * 100.0 * months},
        "OK": {"units": 0.0, "cut": 0.0},
    }
    assert net["net"] == {"units": -10.0, "cut": -10.0 * 100.0 * months}


def test_gap_estimate_takes_louisiana_among_units_that_pass_the_asset_test():
    """With the production rules, Louisiana's ratio and target units both come
    from units that pass the asset test."""
    base = dict(sb=100.0, sr=0.0, cat=True, cat_reform=False, net=True,
                gross=True, asset=True, w=1.0)
    units = [
        # Comparison state: within the limit and over it, passing and failing
        # the asset test.
        {**base, "state": "XX", "w": 90.0},
        {**base, "state": "XX", "w": 10.0, "net": False},
        {**base, "state": "XX", "w": 50.0, "asset": False},
        {**base, "state": "XX", "w": 50.0, "net": False, "asset": False},
        # Louisiana's units, passing and failing the asset test.
        {**base, "state": "LA", "w": 45.0},
        {**base, "state": "LA", "w": 30.0, "asset": False},
        *({**base, "state": s} for s in ("AR", "HI", "ND", "RI", "NE", "OK")),
    ]
    ed = {k: np.zeros(len(units), dtype=bool) for k in ("narrow", "broad")}
    months = len(summarize.FY_MONTHS)
    got = net_test_gap.unit_months(synthetic_runs(units), ed)
    la = net_test_gap.estimate(got, got.loc[["XX"]])["added"]["LA"]
    assert np.isclose(la["units"], 10.0 * 45.0 / 90.0)
    assert np.isclose(la["cut"], 10.0 * 100.0 * months * 45.0 / 90.0)


def test_gap_every_member_needs_all_members():
    flag = np.array([True, False, True, True, False])
    person_unit = np.array([1, 1, 2, 2, 3])
    assert net_test_gap.every_member(flag, person_unit, np.array([3, 2, 1])).tolist() == [
        False, True, False]
    with pytest.raises(ValueError):
        net_test_gap.every_member(flag, person_unit, np.array([1, 4]))


# Reweighting ---------------------------------------------------------------

simplex3 = st.lists(
    st.floats(min_value=0.01, max_value=1.0), min_size=3, max_size=3
).map(lambda v: np.asarray(v) / np.sum(v))


@settings(max_examples=300, deadline=None)
@given(shares=simplex3, targets=simplex3)
def test_reweighting_hits_targets_and_keeps_total(shares, targets):
    mult = summarize.reweight_multipliers(shares, targets)
    new = shares * mult
    assert np.allclose(new, targets)
    assert np.isclose(new.sum(), 1.0)


@settings(max_examples=100, deadline=None)
@given(shares=simplex3, targets=simplex3, seed=st.integers(0, 2**32 - 1))
def test_reweighting_units_keeps_weighted_count(shares, targets, seed):
    """Applied unit by unit, the multipliers keep the weighted unit count."""
    rng = np.random.default_rng(seed)
    n = 500
    group = rng.choice(3, size=n, p=shares)
    if len(set(group)) < 3:
        return
    w = rng.uniform(1, 100, size=n)
    observed = np.array([w[group == g].sum() for g in range(3)]) / w.sum()
    mult = summarize.reweight_multipliers(observed, targets)
    w2 = w * mult[group]
    assert np.isclose(w2.sum(), w.sum())
    assert np.allclose([w2[group == g].sum() / w2.sum() for g in range(3)], targets)


def test_reweighting_rejects_bad_inputs():
    with pytest.raises(ValueError):
        summarize.reweight_multipliers([0.0, 0.5, 0.5], [0.2, 0.3, 0.5])
    with pytest.raises(ValueError):
        summarize.reweight_multipliers([0.2, 0.3, 0.6], [0.2, 0.3, 0.5])


# Asset share ---------------------------------------------------------------


@pytest.mark.parametrize("countable", [True, False])
def test_the_asset_share_uses_each_months_limit_and_measure(countable):
    """Newer releases save countable resources; older ones only annual assets."""
    unit = dict(state="PA", w=1, cat=True, net=True, gross=True, asset=True)
    unit |= dict(sr=0, cat_reform=False)
    runs = synthetic_runs(
        [unit | {"sb": 1}, unit | {"sb": 1, "w": 2}, unit | {"sb": 0}]
    )
    runs.b["snap_assets_2029"] = np.array([3_000.0, 3_200.0, 9_000.0])
    if countable:
        for month in ("2029_01", "2029_02"):
            runs.b[f"snap_countable_resources_{month}"] = np.array([0.0, 5e3, 9e3])
    limits = {"2029-01": 3_000.0, "2029-02": 3_250.0}
    # Weights are 1 and 2; the third unit doesn't participate.
    expected = 4 / 6 if countable else 2 / 6
    assert summarize.share_above(runs, limits) == pytest.approx(expected)


# Runs ----------------------------------------------------------------------

have_runs = all(
    (RESULTS / f"arrays_{s}_{p}.npz").exists()
    for s in ("baseline", "reform")
    for p in summarize.PARTS
)
needs_runs = pytest.mark.skipif(not have_runs, reason="run files not in results/")


@pytest.fixture(scope="module")
def runs():
    return summarize.Runs.load()


@pytest.fixture(scope="module")
def state(runs):
    return runs.spm_state()


@needs_runs
def test_every_unit_has_a_state(state):
    assert pd.notna(state).all()
    assert len(set(state)) == 51


@needs_runs
@pytest.mark.parametrize("month", MONTHS)
def test_rule_never_raises_snap(runs, month):
    k = summarize.key(month)
    assert np.all(runs.r[f"snap_{k}"] <= runs.b[f"snap_{k}"] + 1e-6)


@needs_runs
@pytest.mark.parametrize("month", MONTHS)
def test_rule_only_removes_categorical_eligibility(runs, month):
    k = summarize.key(month)
    cb, cr = runs.b[f"categorical_{k}"], runs.r[f"categorical_{k}"]
    assert not np.any(cr & ~cb)


@needs_runs
@pytest.mark.parametrize("month", MONTHS)
def test_snap_changes_only_where_categorical_eligibility_is_lost(runs, month):
    k = summarize.key(month)
    changed = runs.r[f"snap_{k}"] < runs.b[f"snap_{k}"] - 1e-6
    lost = runs.b[f"categorical_{k}"] & ~runs.r[f"categorical_{k}"]
    assert not np.any(changed & ~lost)


@needs_runs
@pytest.mark.parametrize("month", MONTHS)
def test_no_change_in_states_without_bbce(runs, state, month):
    k = summarize.key(month)
    mask = np.isin(state, list(NON_BBCE))
    assert mask.any()
    assert np.allclose(runs.r[f"snap_{k}"][mask], runs.b[f"snap_{k}"][mask])


@needs_runs
def test_annual_snap_is_the_sum_of_months(runs):
    for d in (runs.b, runs.r):
        months = sum(d[f"snap_2029_{m:02d}"] for m in range(1, 13))
        assert np.allclose(d["snap_2029"], months, atol=0.01)


@needs_runs
def test_no_household_gains_net_income(runs):
    change = runs.r["household_net_income_2029"] - runs.b["household_net_income_2029"]
    assert change.max() <= 1.0


@needs_runs
def test_nobody_leaves_poverty(runs):
    for var in ("spm_poverty_2029", "spm_deep_poverty_2029"):
        assert not np.any(runs.b[var].astype(bool) & ~runs.r[var].astype(bool))


# Summary -------------------------------------------------------------------

have_summary = (RESULTS / "summary.json").exists()
needs_summary = pytest.mark.skipif(
    not (have_runs and have_summary), reason="summary.json not in results/"
)


@pytest.fixture(scope="module")
def summary():
    return json.loads((RESULTS / "summary.json").read_text())


@needs_summary
def test_states_sum_to_national(summary):
    states = pd.read_csv(RESULTS / "states.csv")
    b = summary["budget_cy2029"]
    assert np.isclose(states["snap_baseline"].sum(), b["snap_baseline"], rtol=1e-9)
    assert np.isclose(states["snap_change"].sum(), b["snap_change"], rtol=1e-9)
    p = summary["participation_cy2029"]
    assert np.isclose(
        states["avg_month_losers"].sum(), p["avg_month_losers"], rtol=1e-9
    )
    assert np.isclose(states["avg_month_units"].sum(), p["avg_month_units"], rtol=1e-9)


@needs_summary
def test_monthly_and_annual_totals_agree(summary):
    # The model stores SNAP as float32, so sums taken in a different order
    # differ in the eighth significant digit.
    b = summary["budget_cy2029"]
    assert np.isclose(
        -b["snap_change"],
        summary["participation_cy2029"]["monthly_total_check"],
        rtol=1e-6,
    )


@needs_summary
def test_losers_split_into_groups(summary):
    p = summary["participation_cy2029"]
    parts = (
        p["avg_month_losers_fail_income"]
        + p["avg_month_losers_fail_asset_only"]
        + p["avg_month_losers_pass_all_tests"]
    )
    assert np.isclose(parts, p["avg_month_losers"], rtol=1e-9)


@needs_summary
def test_deciles_cover_every_household(summary, runs):
    deciles = pd.read_csv(RESULTS / "deciles.csv")
    total = runs.b["household_weight_2029"].astype(float).sum()
    covered = (
        deciles["households"].sum() + summary["deciles_negative_income_households"]
    )
    assert np.isclose(covered, total, rtol=1e-9)


@needs_summary
def test_reweighting_keeps_caseload(summary):
    rw = summary["reweighted_fy2029_excluding_ak_ar"]
    fy = summary["fy2029"]["excluding_ak_ar"]
    assert np.isclose(rw["avg_month_units"], fy["avg_month_units"], rtol=1e-9)
    for g in summarize.GROUPS:
        assert np.isclose(rw["reweighted_group_shares"][g], rw["targets"][g], rtol=1e-6)


@needs_summary
def test_bridge_ends_at_usda(summary):
    usda = json.loads((ROOT / "sources" / "usda_inputs.json").read_text())
    last = summary["bridge"][-1]
    assert np.isclose(-last["snap_change"], usda["benefit_reduction_fy2029"])
    assert np.isclose(
        last["avg_month_households_losing"], usda["households_losing_fy2029"]
    )


@needs_summary
def test_take_up_flags_cover_participants(summary):
    t = summary["take_up_fy2029_excluding_ak_ar"]
    # Every CPS reporter is flagged, and nobody receives SNAP without the flag.
    assert t["reporters_flagged_share"] == 1.0
    assert t["participants_without_flag"] == 0
    assert 0 < t["reporters_receiving_snap_share"] < 1
    assert 0 < t["all_flagged_caseload_share"] < 1
    assert set(t["all_flagged_jurisdictions"]) <= set(
        pd.read_csv(RESULTS / "states.csv")["state"]
    )


@pytest.fixture(scope="module")
def full_summary(summary):
    """A summary with every output, from runs that saved what each one needs."""
    if summary.get("unavailable_outputs") != {}:
        pytest.skip("these results lack the newer outputs")
    return summary


@needs_summary
def test_fiscal_2029_states_sum_to_national(full_summary):
    states = pd.read_csv(RESULTS / "states_fy2029.csv")
    whole = full_summary["fy2029"]["all"]
    for name in ("cut", "baseline_snap", "avg_month_units", "avg_month_losers"):
        assert np.isclose(states[name].sum(), whole[name], rtol=1e-9)
    for test, losers in whole["avg_month_losers_by_test"].items():
        assert np.isclose(states[f"avg_month_losers_{test}"].sum(), losers, rtol=1e-9)


@needs_summary
def test_reweighted_units_lose_snap_at_usdas_shares(full_summary):
    usda = json.loads((ROOT / "sources" / "usda_inputs.json").read_text())["shares"]
    got = full_summary["usda_shares_fy2029"]
    shares, whole = got["share_losing_by_test"], full_summary["fy2029"]["all"]
    assert np.isclose(shares["income"], usda["income_households"], rtol=1e-9)
    assert np.isclose(shares["asset"], usda["asset_households"], rtol=1e-9)
    assert np.isclose(got["avg_month_units"], whole["avg_month_units"], rtol=1e-9)


@needs_summary
def test_groups_sum_to_the_whole(full_summary):
    whole = full_summary["fy2029"]["all"]
    types = full_summary["household_types_fy2029"]["types"]
    for name in ("avg_month_units", "avg_month_losers"):
        halves = types["with_children"][name] + types["without_children"][name]
        assert np.isclose(halves, whole[name], rtol=1e-9)
    for group, row in full_summary["poverty_entry_by_test_cy2029"].items():
        entering = full_summary["poverty_cy2029"][f"spm_{group}"]["entering"]
        assert np.isclose(sum(row["entering_by_test"].values()), entering, rtol=1e-9)
