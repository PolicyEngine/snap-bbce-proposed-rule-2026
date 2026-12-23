"""Household examples: a Philadelphia single parent of two in 2029.

Computes annual SNAP and household net income under current law and under the
proposed rule (BBCE removed from SNAP's categorical eligibility list) by annual
earnings and by bank balance, plus the federal gross income cliffs.

    .venv/bin/python -I scripts/households.py

Writes results/example_earnings.csv, results/example_savings.csv and
results/example_facts.json, then results/record_households.json. Stops if the
installed policyengine-us isn't the configured commit.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from policyengine_us import Simulation

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_config  # noqa: E402
from run_config import YEAR  # noqa: E402

RENT = 1_500 * 12
REFORM = run_config.REFORMS["reform"]
SCENARIOS = {"current": None, "proposed": REFORM}


def situation(earnings: float = 0, savings: float = 0, axis=None) -> dict:
    people = {
        "parent": {
            "age": {YEAR: 30},
            "employment_income": {YEAR: earnings},
            "rent": {YEAR: RENT},
            "bank_account_assets": {YEAR: savings},
        },
        "child_5": {"age": {YEAR: 5}},
        "child_3": {"age": {YEAR: 3}},
    }
    members = list(people)
    s = {
        "people": people,
        "families": {"family": {"members": members}},
        "marital_units": {
            "parent_mu": {"members": ["parent"]},
            "child_5_mu": {"members": ["child_5"]},
            "child_3_mu": {"members": ["child_3"]},
        },
        "tax_units": {"tax_unit": {"members": members}},
        "spm_units": {"spm_unit": {"members": members}},
        "households": {
            "household": {
                "members": members,
                "state_code": {YEAR: "PA"},
                "county_str": {YEAR: "PHILADELPHIA_COUNTY_PA"},
            }
        },
    }
    if axis is not None:
        s["axes"] = [[axis]]
    return s


def sweep(
    variable: str, start: float, stop: float, count: int, base: dict
) -> pd.DataFrame:
    axis = {"name": variable, "min": start, "max": stop, "count": count, "period": YEAR}
    frames = {}
    for name, reform in SCENARIOS.items():
        sim = Simulation(situation=situation(**base, axis=axis), reform=reform)
        frames[name] = {
            "snap": np.asarray(sim.calculate("snap", YEAR)),
            "net_income": np.asarray(sim.calculate("household_net_income", YEAR)),
        }
    x = np.linspace(start, stop, count)
    return pd.DataFrame(
        {
            variable: x,
            "snap_current": frames["current"]["snap"],
            "snap_proposed": frames["proposed"]["snap"],
            "net_income_current": frames["current"]["net_income"],
            "net_income_proposed": frames["proposed"]["net_income"],
        }
    )


def point(earnings: float, savings: float = 0) -> dict:
    row = {"earnings": earnings, "savings": savings}
    for name, reform in SCENARIOS.items():
        sim = Simulation(situation=situation(earnings, savings), reform=reform)
        row[f"snap_{name}"] = float(sim.calculate("snap", YEAR).sum())
        row[f"net_income_{name}"] = float(
            sim.calculate("household_net_income", YEAR).sum()
        )
        row[f"school_meals_{name}"] = float(
            sim.calculate("school_meal_net_subsidy", YEAR).sum()
        )
        row[f"premium_tax_credit_{name}"] = float(
            sim.calculate("premium_tax_credit", YEAR).sum()
        )
        row[f"parent_medicaid_{name}"] = bool(
            np.asarray(sim.calculate("is_medicaid_eligible", YEAR))[0]
        )
    return row


def cliffs() -> dict:
    """Highest annual earnings with SNAP in January and in October under the rule."""
    out = {}
    axis = {
        "name": "employment_income",
        "min": 36_000,
        "max": 40_000,
        "count": 4_001,
        "period": YEAR,
    }
    sim = Simulation(situation=situation(axis=axis), reform=REFORM)
    x = np.linspace(36_000, 40_000, 4_001)
    for month in ("2029-01", "2029-10"):
        snap = np.asarray(sim.calculate("snap", month))
        out[f"last_dollar_with_snap_{month}"] = float(x[snap > 0].max())
        out[f"first_dollar_without_snap_{month}"] = float(x[snap == 0].min())
    base = Simulation(situation=situation())
    for month in ("2029-01", "2029-10"):
        # snap_fpg is the monthly guideline for the SNAP unit.
        out[f"snap_fpg_annual_{month}"] = (
            float(base.calculate("snap_fpg", month).sum()) * 12
        )
    return out


def asset_limits() -> list[float]:
    """The SNAP asset limits that apply to this family during the year."""
    months = [f"{YEAR}-{m:02d}" for m in range(1, 13)]
    return sorted(set(run_config.asset_limits(months).values()))


def main() -> None:
    stamp = run_config.start(run_config.HOUSEHOLDS)
    earnings = sweep("employment_income", 0, 70_000, 141, {"savings": 0})
    earnings = earnings.rename(columns={"employment_income": "earnings"})
    savings = sweep("bank_account_assets", 0, 10_000, 101, {"earnings": 30_000})
    savings = savings.rename(columns={"bank_account_assets": "savings"})
    facts = cliffs()
    # Points just either side of each cliff and of the asset limit.
    extra_earnings = []
    for month in ("2029-01", "2029-10"):
        last = facts[f"last_dollar_with_snap_{month}"]
        extra_earnings += [last, last + 0.01]
    extra = pd.DataFrame([point(e) for e in extra_earnings])
    earnings = (
        pd.concat([earnings, extra[earnings.columns]])
        .drop_duplicates("earnings")
        .sort_values("earnings")
    )
    limits = asset_limits()
    edges = [s for limit in limits for s in (limit, limit + 0.01)]
    extra_s = pd.DataFrame([point(30_000, s) for s in edges])[
        ["savings"] + [c for c in savings.columns if c != "savings"]
    ]
    savings = (
        pd.concat([savings, extra_s]).drop_duplicates("savings").sort_values("savings")
    )
    facts["table"] = [
        point(e) for e in (30_000, 37_000, 38_500, 40_000, 41_500, 45_000)
    ]
    facts["asset_limits"] = limits
    facts["savings_points"] = [
        point(30_000, s) for s in sorted({0, *edges, max(5_000, *edges)})
    ]
    run_config.publish(
        run_config.HOUSEHOLDS,
        stamp,
        {
            "example_earnings.csv": lambda p: earnings.to_csv(p, index=False),
            "example_savings.csv": lambda p: savings.to_csv(p, index=False),
            "example_facts.json": lambda p: p.write_text(json.dumps(facts, indent=2)),
        },
    )
    print(json.dumps({k: v for k, v in facts.items() if k != "table"}, indent=1))
    for row in facts["table"]:
        print(row)


if __name__ == "__main__":
    main()
