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
import summarize  # noqa: E402

RESULTS = ROOT / "results"
# States without broad-based categorical eligibility in July 2029 under
# policyengine-us 2.171.3 (Arkansas adopted it in 2025; Idaho ended it in 2026).
NON_BBCE = {"ID", "KS", "MS", "MO", "SD", "TN", "UT", "WY"}
MONTHS = [f"2028-{m:02d}" for m in (10, 11, 12)] + [
    f"2029-{m:02d}" for m in range(1, 13)
]


# Net income test gap -------------------------------------------------------


def test_gap_comparison_states_have_no_net_test_or_asset_limit():
    params = pd.read_csv(net_test_gap.PARAMS).set_index("state")
    states = net_test_gap.comparison_states(params.reset_index())
    assert states and not set(states) & set(net_test_gap.LEFT_OUT)
    chosen = params.loc[states]
    assert (chosen["asset_limit_usd"] == "none").all()
    tested = chosen[["net_income_test_non_hheod", "net_income_test_hheod"]]
    assert not tested.to_numpy().any()


@settings(max_examples=100, deadline=None)
@given(
    counts=st.lists(st.floats(min_value=1, max_value=1e6), min_size=4, max_size=4),
    scale=st.floats(min_value=0.01, max_value=100),
)
def test_gap_estimate_scales_the_comparison_counts(counts, scale):
    """Four states `scale` times a comparison state get its counts times `scale`."""
    small, large, small_pass, large_pass = counts
    units, units_pass = small + large + 1, small_pass + large_pass + 1
    row = {
        "units": units,
        "units_pass_asset": units_pass,
        "lose": units,
        "cut": units,
        "small": small,
        "large": large,
        "small_pass_asset": small_pass,
        "large_pass_asset": large_pass,
    }
    for name in ("small", "large"):
        for suffix in ("", "_pass_asset"):
            row[f"{name}_cut{suffix}"] = row[f"{name}{suffix}"]
    four = pd.DataFrame({s: {"units": units * scale} for s in net_test_gap.LEFT_OUT}).T
    states = pd.concat([pd.DataFrame({"XX": row}).T, four]).fillna(0.0)
    got = net_test_gap.estimate(states, states.loc[["XX"]])["by_state"]
    expected = {
        "HI": small + large,
        "ND": small + large,
        "RI": small,
        "LA": small_pass * units / units_pass,
    }
    for state, value in expected.items():
        assert np.isclose(got[state]["units"], value * scale)
        assert np.isclose(got[state]["cut"], value * scale)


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
