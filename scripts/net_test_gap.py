"""Estimate how the federal rule on BBCE net income tests would change the results.

    .venv/bin/python -I scripts/net_test_gap.py

Under our reading of federal rules, BBCE households are deemed to meet the net
income limit (7 CFR 273.2(j)(2)(v) and 273.9(a)), except where a state makes net
income a condition of becoming BBCE. In 2029 the model these runs use departs from
that reading in eight states. The estimates describe who qualifies under that
reading, not who receives SNAP today.

It applies a net income test that the reading doesn't allow, so it leaves out units
that qualify now and would lose SNAP under the proposal:

- Arkansas, Hawaii, Louisiana, North Dakota and Rhode Island: every BBCE household.
- Alabama: households in which every member is elderly or disabled, with gross
  income at or below 130% of the poverty guideline. Alabama tests net income only
  for such households above 130%, up to its 200% limit. Its manual also tells
  caseworkers to deny BBCE households over the net limit; the reading puts the
  federal rule first.

It leaves out a test that the reading allows, so it counts units that don't qualify
now as losing SNAP:

- Nebraska, from May 26, 2021: BBCE households without an elderly or disabled
  member. Nebraska raised its BBCE gross income limit to 165% of the guideline but
  left the net income limit in place (Neb. Rev. Stat. 68-1017.02(3)(b)(ii)).
- Oklahoma, from October 2, 2023, on the same reading of its rules. The runs have
  no Oklahoma BBCE units over the net limit, so its count is zero.

The left-out units are a ratio estimate from the saved runs, not a new run. The
comparison states have BBCE, gross limits of at least 185% of the poverty
guideline, no asset limit and no net income test. In them we count the units that
only BBCE makes eligible and that fail the net test: units that receive SNAP, lose
categorical eligibility under the proposal and fail the net test. We divide by all
other units that receive SNAP, because each target state's modeled units include
none of the first kind, and apply that ratio to each target state's units:

- Louisiana applies the federal asset limits, so both the ratio and the target
  units are those that pass the federal asset test.
- Arkansas's gross limits are 130% of the guideline, and 165% for households with
  an elderly or disabled member. Its ratio and target units are those that pass
  the federal gross test or are exempt from it: units at or below 130%, and every
  unit with an elderly or disabled member, at any income. For those units the
  comparison pool runs up to 200%, where Arkansas stops at 165%, and it has no
  asset limit, where the model applies Arkansas's $5,500 limit. Both differences
  may make the unit count lean high; the direction for the cut is unclear.
- Alabama is a separate sensitivity scenario, not a bound. The saved arrays can't
  separate its two routes for households in which every member is elderly or
  disabled, so the scenario applies the ratio to every modeled Alabama SNAP unit
  that meets the proxy, at any income. That includes units above 130%, which face
  the net test under the reading. Whether a member is elderly or disabled comes
  from the dataset: 60 or older, or receives Social Security disability benefits.
  A broader variant also counts members who meet SSI's disability criteria.
  Neither covers every category the model treats as disabled.

"banded" splits Hawaii, Louisiana, North Dakota and Rhode Island into units that
pass or are exempt from the federal gross test and units that fail it, and applies
the ratio to each part separately. "leave_one_out" repeats the main estimate with
each comparison state left out of the pool.

The counted units in Nebraska and Oklahoma come straight from the runs: BBCE units
that receive SNAP, lose categorical eligibility under the proposal and fail the net
test. Units with an elderly or disabled member already face the test in both
states, so these are all units without one.

Unit counts are averages over the months of fiscal 2029, and cuts are fiscal-year
totals. Shares divide by the national totals, Alaska and Arkansas included.

Reads the arrays that run_scenarios.py writes, the table that bbce_params.py
writes and the dataset the runs used. Writes results/net_test_gap.json, then
results/record_net_test_gap.json. The estimate corrects policyengine-us 2.171.3's
state rules, so the script stops on any other release.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import records  # noqa: E402
import run_config  # noqa: E402
from summarize import FY_MONTHS, RESULTS, Runs, key  # noqa: E402

PARAMS = run_config.BBCE_PARAMS
RELEASE = "2.171.3"
# Bands: "gross_test" passes the federal gross test (at or below 130% of the
# guideline, or has an elderly or disabled member); "above_gross" doesn't;
# "all_ed" has every member elderly or disabled ("_broad": the broader variant).
BANDS = ("all", "gross_test", "above_gross", "all_ed", "all_ed_broad")
# State: (band, whether the ratio comes from units passing the federal asset test).
MAIN = {
    "AR": (("gross_test", False),),
    "HI": (("all", False),),
    "LA": (("all", True),),
    "ND": (("all", False),),
    "RI": (("all", False),),
}
BANDED = {
    **MAIN,
    **{
        s: (("gross_test", asset), ("above_gross", asset))
        for s, ((_, asset),) in MAIN.items()
        if s != "AR"
    },
}
SCENARIO = {"AL": (("all_ed", False),)}
SCENARIO_BROAD = {"AL": (("all_ed_broad", False),)}
COUNTED = ("NE", "OK")
ELDERLY_AGE = 60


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


def all_elderly_or_disabled(runs: Runs) -> dict[str, np.ndarray]:
    """Whether every member of each SPM unit is elderly or disabled.

    "narrow": 60 or older, or receives Social Security disability benefits.
    "broad": also counts members who meet SSI's disability criteria.
    """
    run_config.check_dataset()
    columns = [
        "person_id",
        "age",
        "social_security_disability",
        "meets_ssi_disability_criteria",
    ]
    with pd.HDFStore(run_config.DATASET, mode="r") as store:
        people = store.select("person", columns=columns).set_index("person_id")
    people = people.reindex(runs.b["person_id"])
    if people["age"].isna().any():
        raise ValueError("people missing from the dataset")
    narrow = (people["age"].to_numpy() >= ELDERLY_AGE) | (
        people["social_security_disability"].to_numpy() > 0
    )
    broad = narrow | people["meets_ssi_disability_criteria"].to_numpy().astype(bool)
    units = runs.b["person_spm_unit_id"], runs.b["spm_unit_id"]
    return {
        "narrow": every_member(narrow, *units),
        "broad": every_member(broad, *units),
    }


def every_member(
    flag: np.ndarray, person_unit: np.ndarray, unit_ids: np.ndarray
) -> np.ndarray:
    """Whether `flag` holds for every person in each unit, in `unit_ids` order."""
    every = pd.Series(np.asarray(flag, dtype=bool)).groupby(person_unit).all()
    out = every.reindex(unit_ids)
    if out.isna().any():
        raise ValueError("units with no people")
    return out.to_numpy(dtype=bool)


def unit_months(runs: Runs, ed: dict[str, np.ndarray]) -> pd.DataFrame:
    """Average-month units and fiscal-year SNAP cuts, by state and band."""
    state = runs.spm_state()
    rows = []
    for month in FY_MONTHS:
        x, k = runs.month(month), key(month)
        w = x["w"].astype(float)
        part, cut = x["part"], x["sb"].astype(float) - x["sr"]
        gross = runs.b[f"meets_snap_gross_income_test_{k}"]
        bands = {
            "all": np.ones_like(part),
            "gross_test": gross,
            "above_gross": ~gross,
            "all_ed": ed["narrow"],
            "all_ed_broad": ed["broad"],
        }
        over = (
            part
            & runs.b[f"categorical_{k}"]
            & ~runs.r[f"categorical_{k}"]
            & ~runs.b[f"meets_snap_net_income_test_{k}"]
        )
        passes = runs.b[f"meets_snap_asset_test_{k}"]
        columns = {"lose": w * x["lose"], "cut": w * cut * len(FY_MONTHS)}
        for band, sel in bands.items():
            for suffix, asset in (("", True), ("_pass_asset", passes)):
                columns[f"part_{band}{suffix}"] = w * (part & sel & asset)
                columns[f"over_{band}{suffix}"] = w * (over & sel & asset)
                columns[f"over_cut_{band}{suffix}"] = (
                    w * cut * (over & sel & asset) * len(FY_MONTHS)
                )
        rows.append(pd.DataFrame(columns).groupby(state).sum())
    return sum(rows) / len(FY_MONTHS)


def ratio_estimate(states: pd.DataFrame, shares: pd.DataFrame, rules: dict) -> dict:
    """Units over the net limit that each state in `rules` leaves out.

    "over" is units that only BBCE makes eligible and that fail the net test. Each
    target state's modeled units include none of them, so the denominator is all
    other comparison units, and the target is the state's units in the same band
    and asset group.
    """
    pooled = shares.sum()
    out = {}
    for state, bands in rules.items():
        units = cut = 0.0
        for band, asset in bands:
            suffix = "_pass_asset" if asset else ""
            within = pooled[f"part_{band}{suffix}"] - pooled[f"over_{band}{suffix}"]
            ratio = states.at[state, f"part_{band}{suffix}"] / within
            units += pooled[f"over_{band}{suffix}"] * ratio
            cut += pooled[f"over_cut_{band}{suffix}"] * ratio
        out[state] = {"units": units, "cut": cut}
    return out


def total(by_state: dict) -> dict:
    return {k: sum(v[k] for v in by_state.values()) for k in ("units", "cut")}


def estimate(states: pd.DataFrame, shares: pd.DataFrame, rules=MAIN) -> dict:
    """Left-out units in `rules`, less the units counted in COUNTED."""
    added = ratio_estimate(states, shares, rules)
    counted = {
        s: {"units": states.at[s, "over_all"], "cut": states.at[s, "over_cut_all"]}
        for s in COUNTED
    }
    plus, minus = total(added), total(counted)
    net = {k: plus[k] - minus[k] for k in ("units", "cut")}
    return {
        "added": added,
        "counted": counted,
        "net": net,
        "net_units_share_of_losers": net["units"] / states["lose"].sum(),
        "net_cut_share_of_total": net["cut"] / states["cut"].sum(),
    }


def main() -> None:
    if run_config.CONFIG["policyengine_us"]["release"] != RELEASE:
        raise SystemExit(f"net_test_gap.py corrects policyengine-us {RELEASE} only")
    stamp = {
        **run_config.stamp(),
        "inputs": run_config.inputs(run_config.national_runs().values(), PARAMS),
    }
    runs = Runs.load()
    states = unit_months(runs, all_elderly_or_disabled(runs))
    compare = comparison_states(run_config.bbce_params())
    pool = states.loc[compare]
    out = {
        "comparison_states": compare,
        "national": {"lose": states["lose"].sum(), "cut": states["cut"].sum()},
        "main": estimate(states, pool),
        "banded": estimate(states, pool, BANDED),
        "alabama_scenario": ratio_estimate(states, pool, SCENARIO)["AL"],
        "alabama_scenario_broad": ratio_estimate(states, pool, SCENARIO_BROAD)["AL"],
        "leave_one_out": {
            s: estimate(states, pool.drop(index=s))["net"] for s in compare
        },
    }
    records.publish(
        RESULTS / "record_net_test_gap.json",
        stamp,
        {
            RESULTS / "net_test_gap.json": lambda p: p.write_text(
                json.dumps(out, indent=2) + "\n"
            )
        },
    )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
