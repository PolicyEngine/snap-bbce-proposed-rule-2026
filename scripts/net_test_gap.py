"""Estimate the units the model leaves out because of four state net income tests.

    .venv/bin/python -I scripts/net_test_gap.py

The model applies a net income test to BBCE households in Hawaii, Louisiana,
North Dakota and Rhode Island. Hawaii and North Dakota have ended that test.
Louisiana and Rhode Island pay one- and two-person households the minimum
benefit above the net limit. So some units that receive SNAP today, and would
lose it under the rule, get nothing in both scenarios.

This is a ratio estimate from the saved runs, not a new run. It takes the share
of SNAP units that are over the net limit in the comparison states: those with
BBCE, gross limits of at least 185% of the poverty guideline, no asset limit and
no net income test. It applies that share to the four states' modeled SNAP units.
Louisiana applies the federal asset limits, so its share comes from units that
pass the federal asset test. State sources conflict on larger units above the net
limit in Louisiana and Rhode Island, so the main estimate leaves those out and
"pooled_with_larger_units" adds them.

Reads the arrays that run_scenarios.py writes and the table that bbce_params.py
writes. Writes results/net_test_gap.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from summarize import FY_MONTHS, RESULTS, SOURCES, Runs, key  # noqa: E402

PARAMS = SOURCES / "pe-us-2.171.3-bbce-params-2029-07.csv"
# State: whether the main estimate counts units of three or more.
LEFT_OUT = {"HI": True, "LA": False, "ND": True, "RI": False}
ASSET_LIMIT = {"LA"}


def comparison_states(params: pd.DataFrame) -> list[str]:
    gross = params[["gross_limit_share_fpg", "gross_limit_hheod_share_fpg"]]
    gross = gross.apply(pd.to_numeric, errors="coerce").min(axis=1)
    tested = params[["net_income_test_non_hheod", "net_income_test_hheod"]]
    keep = (
        params["has_bbce_2029_07_01"]
        & (gross >= 1.85)
        & (params["asset_limit_usd"] == "none")
        & ~tested.any(axis=1)
    )
    return sorted(params.loc[keep, "state"])


def unit_months(runs: Runs) -> pd.DataFrame:
    """Average-month units and fiscal-year SNAP cuts, by state."""
    state, size = runs.spm_state(), runs.b["spm_unit_size"]
    rows = []
    for month in FY_MONTHS:
        x, k = runs.month(month), key(month)
        w = x["w"].astype(float)
        part, cut = x["part"], x["sb"].astype(float) - x["sr"]
        over = (
            part
            & runs.b[f"categorical_{k}"]
            & ~runs.r[f"categorical_{k}"]
            & ~runs.b[f"meets_snap_net_income_test_{k}"]
        )
        passes = runs.b[f"meets_snap_asset_test_{k}"]
        columns = {
            "units": w * part,
            "units_pass_asset": w * (part & passes),
            "lose": w * x["lose"],
            "cut": w * cut * len(FY_MONTHS),
        }
        for label, of_size in (("small", size <= 2), ("large", size > 2)):
            for suffix, sel in (("", over), ("_pass_asset", over & passes)):
                columns[f"{label}{suffix}"] = w * (sel & of_size)
                columns[f"{label}_cut{suffix}"] = (
                    w * cut * (sel & of_size) * len(FY_MONTHS)
                )
        rows.append(pd.DataFrame(columns).groupby(state).sum())
    return sum(rows) / len(FY_MONTHS)


def estimate(states: pd.DataFrame, shares: pd.DataFrame, larger=False) -> dict:
    """Apply the pooled shares in `shares` to the four states."""
    pooled = shares.sum()
    out = {}
    for state, all_sizes in LEFT_OUT.items():
        suffix = "_pass_asset" if state in ASSET_LIMIT else ""
        units = cut = 0.0
        for label in ("small", "large") if all_sizes or larger else ("small",):
            ratio = states.at[state, "units"] / pooled[f"units{suffix}"]
            units += pooled[f"{label}{suffix}"] * ratio
            cut += pooled[f"{label}_cut{suffix}"] * ratio
        out[state] = {"units": units, "cut": cut}
    total = {k: sum(v[k] for v in out.values()) for k in ("units", "cut")}
    return {
        "by_state": out,
        **total,
        "units_share_of_losers": total["units"] / states["lose"].sum(),
        "cut_share_of_total": total["cut"] / states["cut"].sum(),
    }


def main() -> None:
    states = unit_months(Runs.load())
    compare = comparison_states(pd.read_csv(PARAMS))
    each = {s: estimate(states, states.loc[[s]]) for s in compare}
    order = sorted(compare, key=lambda s: each[s]["units"])
    out = {
        "comparison_states": compare,
        "national": {"lose": states["lose"].sum(), "cut": states["cut"].sum()},
        "pooled": estimate(states, states.loc[compare]),
        "pooled_with_larger_units": estimate(states, states.loc[compare], larger=True),
        "lowest_state": {"state": order[0], **each[order[0]]},
        "highest_state": {"state": order[-1], **each[order[-1]]},
        "median_units": float(np.median([each[s]["units"] for s in compare])),
    }
    (RESULTS / "net_test_gap.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
