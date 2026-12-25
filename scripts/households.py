"""Household example: a Philadelphia parent with children aged 6 and 9.

Computes one month's SNAP in fiscal 2027 under current law and under the proposed
rule (BBCE removed from SNAP's categorical eligibility list), by monthly earnings and
by bank balance. The family pays $1,500 a month in rent with utilities included. It
has no savings except where the example varies them.

    .venv/bin/python -I scripts/households.py

The federal limits come from the installed model: the gross income limit is the
highest whole-dollar monthly earnings that pass the model's own test, and the asset
limit is its parameter. Writes to results/:
- example_earnings.csv: monthly SNAP by monthly earnings, every $50 and at the points
  around the gross income limit and the earnings where SNAP ends;
- example_savings.csv: monthly SNAP by savings, with earnings at the gross limit;
- example_facts.json: the limits and the points the post quotes.

Then it writes results/record_households.json. Stops if the installed
policyengine-us isn't the configured commit, if an amount differs between the months of
the fiscal year, or if a point doesn't show what the example is for.
"""

from __future__ import annotations

import json
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
from policyengine_us import Simulation

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_config  # noqa: E402

# Fiscal 2027. The model takes incomes by calendar year, so both years need them.
MONTHS = [f"2026-{m:02d}" for m in (10, 11, 12)] + [
    f"2027-{m:02d}" for m in range(1, 10)
]
YEARS = (2026, 2027)
MONTHLY_RENT = 1_500
SCENARIOS = {"current": None, "proposed": run_config.REFORMS["reform"]}
GROSS_TEST = "meets_snap_gross_income_test"
# The model's input for each amount the example varies, and the inputs per amount:
# earnings are monthly here and annual in the model.
INPUTS = {"earnings": ("employment_income", 12), "savings": ("bank_account_assets", 1)}
# The sweeps cover every whole dollar up to these amounts.
MOST = {"earnings": 6_000, "savings": 10_000}
STEP = {"earnings": 50, "savings": 100}
# How far over the gross income limit the post's comparison goes.
RAISE = 100


def situation(*families: tuple[float, float]) -> dict:
    """The family once for each pair of monthly earnings and savings."""

    def yearly(amount: float) -> dict:
        return dict.fromkeys(YEARS, amount)

    out = {
        "people": {},
        "families": {},
        "marital_units": {},
        "tax_units": {},
        "spm_units": {},
        "households": {},
    }
    for i, (earnings, savings) in enumerate(families):
        people = {
            f"parent_{i}": {
                "age": yearly(30),
                "employment_income": yearly(earnings * 12),
                "rent": yearly(MONTHLY_RENT * 12),
                "bank_account_assets": yearly(savings),
            },
            f"child_9_{i}": {"age": yearly(9)},
            f"child_6_{i}": {"age": yearly(6)},
        }
        members = list(people)
        out["people"] |= people
        out["marital_units"] |= {f"{name}_mu": {"members": [name]} for name in members}
        for group in ("families", "tax_units", "spm_units"):
            out[group][f"{group}_{i}"] = {"members": members}
        out["households"][f"household_{i}"] = {
            "members": members,
            "state_code": yearly("PA"),
            "county_str": yearly("PHILADELPHIA_COUNTY_PA"),
        }
    return out


def one_month(by_month: dict[str, np.ndarray], what: str) -> np.ndarray:
    """The amounts of any month. Stops if the months differ, because the post gives one
    month's amounts for the whole fiscal year."""
    first = by_month[MONTHS[0]]
    for month, values in by_month.items():
        if not np.array_equal(values, first):
            raise ValueError(f"{what} differs between {MONTHS[0]} and {month}")
    return first


def example(family: dict) -> pd.DataFrame:
    """A month's SNAP under both sets of rules and the gross income test's result, for
    each copy of the family in a situation."""
    columns = {}
    for name, reform in SCENARIOS.items():
        # A copy, because building a simulation can change the situation it's given.
        sim = Simulation(situation=deepcopy(family), reform=reform)
        wanted = {f"snap_{name}": "snap"}
        if name == "current":
            wanted["passes_gross_test"] = GROSS_TEST
        for column, variable in wanted.items():
            columns[column] = one_month(
                {m: np.asarray(sim.calculate(variable, m)) for m in MONTHS}, column
            )
    return pd.DataFrame(columns)


def points(*families: tuple[float, float]) -> list[dict]:
    """SNAP for each pair of monthly earnings and savings."""
    snap = example(situation(*families))[[f"snap_{name}" for name in SCENARIOS]]
    return [
        {"earnings": earnings, "savings": savings, **row}
        for (earnings, savings), row in zip(
            families, snap.astype(float).to_dict("records"), strict=True
        )
    ]


def sweep(name: str, earnings: float = 0) -> pd.DataFrame:
    """``example`` at every whole dollar of monthly earnings, or of savings with set
    earnings."""
    variable, per_amount = INPUTS[name]
    most = MOST[name]
    family = situation((earnings, 0))
    family["axes"] = [
        [
            {
                "name": variable,
                "min": 0,
                "max": most * per_amount,
                "count": most + 1,
                "period": year,
            }
            for year in YEARS
        ]
    ]
    out = example(family)
    out.insert(0, name, np.arange(most + 1))
    return out


def last_before_change(table: pd.DataFrame, name: str, holds: pd.Series) -> int:
    """The highest amount in a sweep for which ``holds`` is true. Stops unless it's
    true up to there and false from the next dollar on."""
    count = int(holds.sum())
    if not 0 < count < len(holds) or not holds.iloc[:count].all():
        raise ValueError(f"the example has no single point of change in {name}")
    return int(table[name].iloc[count - 1])


def check_points(at: dict, *over: dict) -> None:
    """Stop unless the proposal changes nothing at a limit and ends SNAP over it."""
    if not at["snap_current"] == at["snap_proposed"] > 0:
        raise ValueError(f"the proposal should leave SNAP as it is at {at}")
    for row in over:
        if not row["snap_current"] > 0 == row["snap_proposed"]:
            raise ValueError(f"only the proposal should end SNAP at {row}")


def thin(table: pd.DataFrame, name: str, extra: list[dict]) -> pd.DataFrame:
    """A sweep's rows at every step, and extra points, in order."""
    columns = [name, "snap_current", "snap_proposed"]
    rows = pd.concat(
        [
            table.loc[table[name] % STEP[name] == 0, columns],
            pd.DataFrame(extra)[columns],
        ]
    )
    return rows.drop_duplicates(name).sort_values(name)


def main() -> None:
    stamp = run_config.start(run_config.HOUSEHOLDS)
    by_earnings = sweep("earnings")
    limit = last_before_change(
        by_earnings, "earnings", by_earnings["passes_gross_test"]
    )
    last_with_snap = last_before_change(
        by_earnings, "earnings", by_earnings["snap_current"] > 0
    )
    asset_limits = set(run_config.asset_limits(MONTHS).values())
    if len(asset_limits) != 1:
        raise ValueError(f"the asset limit changes during the year: {asset_limits}")
    asset_limit = asset_limits.pop()

    around = [(e, 0) for e in (limit, limit + 0.01, limit + RAISE)]
    around += [(limit, s) for s in (asset_limit, asset_limit + 1)]
    around += [(e, 0) for e in (last_with_snap, last_with_snap + 1)]
    found = points(*around)
    earnings_points, savings_points, ends = found[:3], found[3:5], found[5:]
    check_points(*earnings_points)
    check_points(*savings_points)
    earnings = thin(by_earnings, "earnings", [*earnings_points, *ends])
    savings = thin(sweep("savings", earnings=limit), "savings", savings_points)

    facts = {
        "months": MONTHS,
        "gross_income_limit": limit,
        "asset_limit": asset_limit,
        "earnings_points": earnings_points,
        "savings_points": savings_points,
        "lowest_earnings_without_snap": last_with_snap + 1,
    }
    run_config.publish(
        run_config.HOUSEHOLDS,
        stamp,
        {
            "example_earnings.csv": lambda p: earnings.to_csv(p, index=False),
            "example_savings.csv": lambda p: savings.to_csv(p, index=False),
            "example_facts.json": lambda p: p.write_text(json.dumps(facts, indent=2)),
        },
    )
    print(json.dumps(facts, indent=1))


if __name__ == "__main__":
    main()
