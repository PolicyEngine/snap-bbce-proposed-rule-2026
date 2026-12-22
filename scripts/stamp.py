"""Record what produced each file in results/, as results/PROVENANCE.json.

    .venv/bin/python -I scripts/stamp.py

Run it last. Stops if the four runs don't share one model and dataset, or if a
summary file is older than the runs it summarizes.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
RUNS = [f"{s}_{p}" for s in ("baseline", "reform") for p in ("fy2028", "cy2029")]
# Which script writes each file. A file missing from this list is an error.
SCRIPTS = {
    **{f"arrays_{r}.npz": "run_scenarios.py" for r in RUNS},
    **{f"run_{r}.json": "run_scenarios.py" for r in RUNS},
    "example_earnings.csv": "households.py",
    "example_savings.csv": "households.py",
    "example_facts.json": "households.py",
    "summary.json": "summarize.py",
    "states.csv": "summarize.py",
    "deciles.csv": "summarize.py",
    "post_charts.json": "post_charts.py",
    "net_test_gap.json": "net_test_gap.py",
}


def shared_stamp(runs: list[dict]) -> dict:
    """The model, packages and dataset that every run used."""
    keys = ("model", "packages", "dataset")
    first = {k: runs[0][k] for k in keys}
    if any({k: r[k] for k in keys} != first for r in runs):
        raise ValueError("the runs don't share one model and dataset")
    return first


def utc(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp, timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )


def main() -> None:
    runs = [json.loads((RESULTS / f"run_{r}.json").read_text()) for r in RUNS]
    out = shared_stamp(runs)
    names = sorted(p.name for p in RESULTS.iterdir() if p.name != "PROVENANCE.json")
    unknown = [n for n in names if n not in SCRIPTS]
    if unknown:
        raise ValueError(f"no script is known to write {', '.join(unknown)}")
    newest_run = max((RESULTS / f"arrays_{r}.npz").stat().st_mtime for r in RUNS)
    summaries = ("summarize.py", "post_charts.py", "net_test_gap.py")
    stale = [
        n
        for n in names
        if SCRIPTS[n] in summaries and (RESULTS / n).stat().st_mtime < newest_run
    ]
    if stale:
        raise ValueError(f"older than the runs: {', '.join(stale)}")
    head = ["git", "-C", str(ROOT), "rev-parse", "HEAD"]
    out["analysis_commit"] = subprocess.check_output(head, text=True).strip()
    out["run_utc"] = {r: run["run_utc"] for r, run in zip(RUNS, runs, strict=True)}
    out["files"] = [
        {
            "file": n,
            "sha256": hashlib.sha256((RESULTS / n).read_bytes()).hexdigest(),
            "modified_utc": utc((RESULTS / n).stat().st_mtime),
            "script": f"scripts/{SCRIPTS[n]}",
        }
        for n in names
    ]
    (RESULTS / "PROVENANCE.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
