"""Build the chart data the post plots, from the results files.

    .venv/bin/python -I scripts/post_charts.py

Writes results/post_charts.json, then results/record_post_charts.json. Stops
unless households.py and summarize.py finished on the configured model and
dataset. One entry per figure:
- figure_1: annual SNAP by earnings (example_earnings.csv);
- figure_2: annual SNAP by savings (example_savings.csv);
- figure_3: average change in household net income by decile (deciles.csv);
- figure_4: share of SNAP units losing SNAP in an average month by state
  (states.csv), with the national share as the summary value.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import records  # noqa: E402
import run_config  # noqa: E402
from run_config import RESULTS  # noqa: E402


def example(path: Path, x: str) -> list[dict]:
    df = pd.read_csv(path)
    rows = []
    for _, r in df.iterrows():
        value = float(r[x])
        rows.append(
            {
                x: int(value) if value.is_integer() else round(value, 2),
                "current": round(float(r["snap_current"])),
                "proposed": round(float(r["snap_proposed"])),
            }
        )
    return rows


def main() -> None:
    stamp = run_config.stamp()
    source = run_config.source()
    stamp["inputs"] = run_config.inputs(
        records.read(RESULTS / f"record_{script}.json", source)
        for script in ("households", "summarize")
    )
    summary = json.loads((RESULTS / "summary.json").read_text())
    deciles = pd.read_csv(RESULTS / "deciles.csv")
    states = pd.read_csv(RESULTS / "states.csv")
    p = summary["participation_cy2029"]
    out = {
        "figure_1": example(RESULTS / "example_earnings.csv", "earnings"),
        "figure_2": example(RESULTS / "example_savings.csv", "savings"),
        "figure_3": [
            {
                "decile": str(int(r.decile)),
                "change": round(float(r.avg_change_per_household)),
            }
            for r in deciles.itertuples()
        ],
        "figure_4": {
            "data": [
                {"state": r.state, "share": round(100 * float(r.share_units_losing), 1)}
                for r in states.sort_values("state").itertuples()
            ],
            "summary": round(100 * p["avg_month_losers_share"], 1),
        },
    }
    records.publish(
        RESULTS / "record_post_charts.json",
        stamp,
        {
            RESULTS / "post_charts.json": lambda p: p.write_text(
                json.dumps(out, indent=2)
            )
        },
    )
    print(
        {k: (len(v) if isinstance(v, list) else len(v["data"])) for k, v in out.items()}
    )


if __name__ == "__main__":
    main()
