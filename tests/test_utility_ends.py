"""The comparison of the runs with and without a heating cost for every unit."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_config  # noqa: E402
import summarize  # noqa: E402
import utility_ends  # noqa: E402


def end(cut=100.0, losers=100.0, income=0.05) -> dict:
    return {
        "cut": cut,
        "avg_month_losers": losers,
        "baseline_snap": 1_000.0,
        "avg_month_units": 500.0,
        "share_losing_by_test": {"income": income},
    }


@pytest.mark.parametrize(
    ("second", "close"),
    [
        ({}, True),
        ({"cut": 104.9, "losers": 95.1, "income": 0.0599}, True),
        ({"cut": 105.0}, True),
        ({"cut": 95.0, "losers": 105.0}, True),
        ({"income": 0.06}, True),
        ({"income": 0.04}, True),
        ({"cut": 105.1}, False),
        ({"cut": 94.9}, False),
        ({"losers": 105.1}, False),
        ({"losers": 94.9}, False),
        ({"income": 0.0601}, False),
        ({"income": 0.0399}, False),
    ],
)
def test_the_ends_are_close_only_within_every_limit(second, close):
    got = utility_ends.compare(end(), end(**second))
    assert got["close"] is close
    assert got["change_from_first_end"]["cut"] == pytest.approx(
        second.get("cut", 100.0) / 100 - 1
    )
    assert got["income_share_change_points"] == pytest.approx(
        100 * (second.get("income", 0.05) - 0.05)
    )


@pytest.mark.parametrize("missing", ["cut", "losers", "income"])
def test_a_change_that_cant_be_measured_isnt_close(missing):
    first = end(**{missing: None if missing == "income" else 0.0})
    assert utility_ends.compare(first, end())["close"] is False


def made_up_runs(cut_from: float) -> dict[str, dict]:
    """Two one-person units over the asset limit, for current law and the proposal."""
    ids = np.array([1, 2])
    both = {name: ids for name in summarize.ID_ARRAYS} | {
        "household_state_code": np.array(["PA", "TX"]),
        "spm_unit_weight_2028": np.array([10.0, 30.0]),
        "spm_unit_weight_2029": np.array([10.0, 30.0]),
        "reported_snap": np.array([True, False]),
    }
    baseline, reform = dict(both), dict(both)
    for month in summarize.FY_MONTHS:
        k = summarize.key(month)
        baseline[f"snap_{k}"] = np.array([cut_from, 50.0])
        reform[f"snap_{k}"] = np.array([0.0, 50.0])
        for name in ("gross_income", "net_income", "asset"):
            baseline[f"meets_snap_{name}_test_{k}"] = np.array([name != "asset", True])
        reform[f"categorical_{k}"] = np.array([False, False])
    return {"baseline": baseline, "reform": reform}


@pytest.fixture
def saved(tmp_path, monkeypatch):
    monkeypatch.setattr(run_config, "RESULTS", tmp_path)
    monkeypatch.setattr(summarize, "RESULTS", tmp_path)
    monkeypatch.setattr(run_config, "start", lambda _: {})
    for suffix, cut_from in {"": 100.0, run_config.ALL_HEATING: 200.0}.items():
        for policy, arrays in made_up_runs(cut_from).items():
            for part in run_config.PARTS:
                np.savez(tmp_path / f"arrays_{policy}{suffix}_{part}.npz", **arrays)
    return tmp_path


def test_each_end_comes_from_its_own_runs(saved):
    utility_ends.main()
    out = json.loads((saved / "utility_ends.json").read_text())["fy2029"]
    assert out["as_it_is"]["cut"] == 100 * 10 * 12
    assert out["every_unit_heats"]["cut"] == 200 * 10 * 12
    assert out["change_from_first_end"]["cut"] == 1
    assert out["change_from_first_end"]["avg_month_losers"] == 0
    assert out["as_it_is"]["share_losing_by_test"]["asset"] == 0.25
    assert out["close"] is False


@pytest.mark.parametrize("name", ["spm_unit_id", "spm_unit_weight_2028"])
def test_ends_with_other_units_or_weights_stop(saved, name):
    for policy in run_config.REFORMS:
        for part in run_config.PARTS:
            file = saved / f"arrays_{policy}{run_config.ALL_HEATING}_{part}.npz"
            with np.load(file) as old:
                arrays = dict(old)
            np.savez(file, **{**arrays, name: arrays[name] + 1})
    with pytest.raises(ValueError, match=f"{name} differs between the two ends"):
        utility_ends.main()


def test_a_proposal_with_other_weights_stops(saved):
    for part in run_config.PARTS:
        file = saved / f"arrays_reform{run_config.ALL_HEATING}_{part}.npz"
        with np.load(file) as old:
            arrays = dict(old)
        name = "spm_unit_weight_2029"
        np.savez(file, **{**arrays, name: arrays[name] + 1})
    with pytest.raises(ValueError, match="the proposal's spm_unit_weight_2029 differs"):
        utility_ends.main()
