"""Compare the main results with runs that give every unit a heating or cooling cost.

    .venv/bin/python -I scripts/utility_ends.py

The dataset has no utility costs, so the main runs give SNAP's full utility allowance
only where a state gives it without looking at a unit's costs. The second pair of runs
gives every SPM unit a heating or cooling cost, under current law and the proposal. For
most units, net income and the benefit should lie between the two ends. They may not
where separate bills are worth more than the full allowance, as for a phone in Hawaii
in policyengine-us 2.171.3, which has no full allowance there. The number of units that
lose SNAP and the total cut may also lie outside: with a larger deduction, some units
over the net income limit get a benefit under current law, and so have one to lose.

Writes results/utility_ends.json: fiscal 2029 at each end, for all states and DC, the
differences, and whether the ends are close by the limits below. Those were set before
either end ran.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_config  # noqa: E402
import summarize  # noqa: E402

# How far the second end may be from the first for the two to count as close: a share
# of the first end's cut and of its units losing SNAP, and percentage points of the
# share of SNAP units that lose SNAP because of income.
CLOSE_SHARE = 0.05
CLOSE_POINTS = 1.0
# Floating-point subtraction can put a difference just past a limit it equals.
DECIMALS = 9


def compare(first: dict, second: dict) -> dict:
    """How the second end differs from the first, from ``summarize.national``."""

    def change(name: str) -> float | None:
        return summarize.ratio(second[name] - first[name], first[name])

    changes = {
        name: change(name)
        for name in ("cut", "avg_month_losers", "baseline_snap", "avg_month_units")
    }
    income = [end["share_losing_by_test"]["income"] for end in (first, second)]
    points = None if None in income else 100 * (income[1] - income[0])
    limited = (changes["cut"], changes["avg_month_losers"], points)
    limits = (CLOSE_SHARE, CLOSE_SHARE, CLOSE_POINTS)
    close = None not in limited and all(
        bool(round(abs(value), DECIMALS) <= limit)
        for value, limit in zip(limited, limits, strict=True)
    )
    return {
        "change_from_first_end": changes,
        "income_share_change_points": points,
        "limits": {"share": CLOSE_SHARE, "points": CLOSE_POINTS},
        "close": close,
    }


def check_ends(first: summarize.Runs, second: summarize.Runs) -> None:
    """Stop unless the two ends hold the same units, with the same weights."""
    weights = [name for name in first.b if name.startswith("spm_unit_weight_")]
    for name in (*summarize.ID_ARRAYS, "household_state_code", *weights):
        if not np.array_equal(first.b[name], second.b[name]):
            raise ValueError(f"{name} differs between the two ends")
    for name in weights:
        if not np.array_equal(first.r[name], second.r[name]):
            raise ValueError(f"the proposal's {name} differs between the two ends")


def main() -> None:
    stamp = run_config.start(run_config.UTILITY_ENDS)
    usda = json.loads(run_config.USDA_INPUTS.read_text())
    runs = [summarize.Runs.load(end) for end in run_config.ENDS]
    check_ends(*runs)
    ends = [summarize.national(r, usda["baseline_benefits_fy2029"]) for r in runs]
    out = {
        "fy2029": {
            "as_it_is": ends[0],
            "every_unit_heats": ends[1],
            **compare(*ends),
        }
    }
    text = json.dumps(summarize.to_jsonable(out), indent=2)
    run_config.publish(
        run_config.UTILITY_ENDS,
        stamp,
        {"utility_ends.json": lambda path: path.write_text(text)},
    )
    print(json.dumps(summarize.to_jsonable(compare(*ends)), indent=1))


if __name__ == "__main__":
    main()
