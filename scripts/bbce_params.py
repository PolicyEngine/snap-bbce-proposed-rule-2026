"""Write the installed policyengine-us's BBCE parameters by state.

    .venv/bin/python -I scripts/bbce_params.py

Reads gov.hhs.tanf.non_cash at 2029-07-01 and writes
the table that sources/run_config.json names, with a record of the model, script and
file hash beside it. ``read`` opens the table for the other scripts. A state has BBCE when its
gross income limit is finite; non-BBCE states show "non-BBCE" for every
limit. Missing net-test keys read as false. Stops if the installed model isn't
the configured commit, or if a state rule that run_config.json requires (such
as Louisiana's asset limit) is missing.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import records  # noqa: E402
import run_config  # noqa: E402

INSTANT = "2029-07-01"
RECORD = run_config.SOURCES / "record_bbce_params.json"
STATES = [
    "AL",
    "AK",
    "AZ",
    "AR",
    "CA",
    "CO",
    "CT",
    "DE",
    "DC",
    "FL",
    "GA",
    "HI",
    "ID",
    "IL",
    "IN",
    "IA",
    "KS",
    "KY",
    "LA",
    "ME",
    "MD",
    "MA",
    "MI",
    "MN",
    "MS",
    "MO",
    "MT",
    "NE",
    "NV",
    "NH",
    "NJ",
    "NM",
    "NY",
    "NC",
    "ND",
    "OH",
    "OK",
    "OR",
    "PA",
    "RI",
    "SC",
    "SD",
    "TN",
    "TX",
    "UT",
    "VT",
    "VA",
    "WA",
    "WV",
    "WI",
    "WY",
    "GU",
    "VI",
]


def child(node, state):
    try:
        return node[state]
    except (KeyError, AttributeError):
        return None


def share(value) -> str:
    if value is None or value == -np.inf:
        return "non-BBCE"
    if value == np.inf:
        return "none"
    return f"{value:g}"


def uses_snap_asset_limit(p, state) -> bool:
    """Whether a state's BBCE asset test is the federal SNAP test.

    The model keeps this by state in older versions and in the state's own
    folder (la/uses_snap_asset_limit) in newer ones.
    """
    by_state = getattr(p, "uses_snap_asset_limit", None)
    if by_state is not None:
        return bool(child(by_state, state) or False)
    folder = getattr(p, state.lower(), None)
    return bool(getattr(folder, "uses_snap_asset_limit", False))


def hheod_definition(p, state) -> str:
    """Which members must be elderly or disabled for the higher gross limit."""
    if state in getattr(p, "all_adults_hheod_states", ()):
        return "all adults"
    return "all members" if child(p.requires_all_for_hheod, state) else "any member"


def check_limits(state: str, gross, gross_hheod, required: bool) -> None:
    """Stop if a missing or leftover limit makes a state's BBCE status unclear."""
    if required and gross is None:
        raise ValueError(f"the model has no BBCE gross limit for {state}")
    ended = gross is None or gross == -np.inf
    if ended and gross_hheod is not None and gross_hheod > -np.inf:
        raise ValueError(f"{state} has no BBCE gross limit but keeps an HHEOD limit")


def check_rows(rows: list[dict]) -> None:
    """Stop unless each state has one row and the rules the results depend on."""
    if [row["state"] for row in rows] != STATES:
        raise ValueError("the state table doesn't have one row for each state")
    by_state = {row["state"]: row for row in rows}
    wrong = [
        f"{state} {name} is {by_state[state][name]!r}, not {value!r}"
        for state, rules in run_config.CONFIG["required_bbce_params"].items()
        for name, value in rules.items()
        if by_state[state][name] != value
    ]
    if wrong:
        raise ValueError("; ".join(wrong))


def expected() -> dict:
    # No date or commit: an unchanged table must give an unchanged record.
    return {
        "model": run_config.source()["model"],
        "code": run_config.code("bbce_params.py"),
    }


def read() -> pd.DataFrame:
    """The state table, if this script wrote it from the configured model."""
    out = run_config.BBCE_PARAMS
    records.read(RECORD, expected(), [out.name])
    table = pd.read_csv(out)
    check_rows(table.to_dict("records"))
    return table


def main() -> None:
    from policyengine_us import CountryTaxBenefitSystem

    model = run_config.check_model()
    p = CountryTaxBenefitSystem().parameters.gov.hhs.tanf.non_cash(INSTANT)
    source = (
        f"policyengine-us {model['version']} at {model['rev'][:11]} "
        "parameters/gov/hhs/tanf/non_cash, read via "
        f"CountryTaxBenefitSystem at {INSTANT}; missing keys read as 0/false"
    )
    required = run_config.CONFIG["required_bbce_params"]
    rows = []
    for st in STATES:
        gross = child(p.income_limit.gross, st)
        gross_hheod = child(p.income_limit.gross_hheod, st)
        check_limits(st, gross, gross_hheod, required=st in required)
        has_bbce = gross is not None and gross > -np.inf
        asset = child(p.asset_limit, st)
        row = {
            "state": st,
            "has_bbce_2029_07_01": has_bbce,
            "gross_limit_share_fpg": share(gross),
            "gross_limit_hheod_share_fpg": share(gross_hheod),
            "asset_limit_usd": "non-BBCE"
            if not has_bbce or asset is None or asset == -np.inf
            else (
                "SNAP limits"
                if uses_snap_asset_limit(p, st)
                else ("none" if asset == np.inf else f"{asset:.0f}")
            ),
            "net_income_test_non_hheod": "",
            "net_income_test_hheod": "",
            "hheod_definition": "",
            "fpg_year_start_month": int(child(p.income_limit.fpg_year_start_month, st)),
            "source": source,
        }
        if has_bbce:
            row["net_income_test_non_hheod"] = bool(
                child(p.income_limit.net_applies.non_hheod, st) or False
            )
            row["net_income_test_hheod"] = bool(
                child(p.income_limit.net_applies.hheod, st) or False
            )
            row["hheod_definition"] = hheod_definition(p, st)
        rows.append(row)
    check_rows(rows)
    out = run_config.BBCE_PARAMS
    # The first snapshot was written with CRLF line endings; keep them so
    # regenerating an unchanged version is byte-identical.
    table = pd.DataFrame(rows)
    records.publish(
        RECORD,
        expected(),
        {out: lambda path: table.to_csv(path, index=False, lineterminator="\r\n")},
    )
    print(out)


if __name__ == "__main__":
    main()
