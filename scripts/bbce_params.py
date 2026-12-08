"""Write the installed policyengine-us's BBCE parameters by state.

    .venv/bin/python -I scripts/bbce_params.py

Reads gov.hhs.tanf.non_cash at 2029-07-01 and writes
sources/pe-us-<version>-bbce-params-2029-07.csv. A state has BBCE when its
gross income limit is finite; non-BBCE states show "non-BBCE" for every
limit. Missing net-test keys read as false.
"""

from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INSTANT = "2029-07-01"
# The state-fix run installs 2.171.3 plus PolicyEngine/policyengine-us#11969,
# cherry-picked as 9f3b8f3653f on branch snap-bbce-post-2.171.3-state-fix.
PATCH = " + 9f3b8f3653f (IN, LA, OH BBCE updates)"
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


def main() -> None:
    from policyengine_us import CountryTaxBenefitSystem

    pe_version = version("policyengine-us")
    p = CountryTaxBenefitSystem().parameters.gov.hhs.tanf.non_cash(INSTANT)
    source = (
        f"policyengine-us {pe_version}{PATCH} parameters/gov/hhs/tanf/non_cash, read via "
        f"CountryTaxBenefitSystem at {INSTANT}; missing keys read as 0/false"
    )
    rows = []
    for st in STATES:
        gross = child(p.income_limit.gross, st)
        has_bbce = gross is not None and gross > -np.inf
        asset = child(p.asset_limit, st)
        # Louisiana from 2026-11-15: the BBCE asset test is the federal SNAP test.
        uses_snap_limit = bool(
            child(getattr(p, "uses_snap_asset_limit", None), st) or False
        )
        row = {
            "state": st,
            "has_bbce_2029_07_01": has_bbce,
            "gross_limit_share_fpg": share(gross),
            "gross_limit_hheod_share_fpg": share(child(p.income_limit.gross_hheod, st)),
            "asset_limit_usd": "non-BBCE"
            if not has_bbce or asset is None or asset == -np.inf
            else (
                "SNAP limits"
                if uses_snap_limit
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
            row["hheod_definition"] = (
                "all members" if child(p.requires_all_for_hheod, st) else "any member"
            )
        rows.append(row)
    out = ROOT / "sources" / f"pe-us-{pe_version}-bbce-params-2029-07.csv"
    # The first snapshot was written with CRLF line endings; keep them so
    # regenerating an unchanged version is byte-identical.
    pd.DataFrame(rows).to_csv(out, index=False, lineterminator="\r\n")
    print(out)


if __name__ == "__main__":
    main()
