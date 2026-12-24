"""Check that results/ is one complete set, and list it in PROVENANCE.json.

    .venv/bin/python -I scripts/stamp.py

Run it last. ``run_config.STEPS`` says which records and files there must be. This
stops unless each is there and matches its record, came from the configured model
and dataset and the committed scripts, and was made from the files now in results/
and sources/. It also stops if the summary left out an output that its runs couldn't
give, or if results/ holds anything else, such as an earlier release's results: start
each release with empty results/ and batches/ folders.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bbce_params  # noqa: E402
import records  # noqa: E402
import run_config  # noqa: E402

PROVENANCE = "PROVENANCE.json"


def collect() -> dict[str, dict]:
    """Every record, by file name, after checking it and its files."""
    bbce_params.read()
    found = {name: run_config.load(name) for name in run_config.STEPS}
    if missing := found[run_config.SUMMARY].get("unavailable_outputs"):
        raise ValueError(f"the summary lacks {', '.join(sorted(missing))}")
    known = {PROVENANCE, *found, *(f for r in found.values() for f in r["files"])}
    unknown = {path.name for path in run_config.RESULTS.iterdir()} - known
    if unfinished := {f for f in unknown if f.startswith("part-")}:
        raise ValueError(
            f"{', '.join(sorted(unfinished))} was left by an interrupted run. If "
            "nothing is running, delete it"
        )
    if unknown:
        raise ValueError(f"no step writes {', '.join(sorted(unknown))}")
    return found


def main() -> None:
    # The records match the scripts now here, so those must be the committed ones.
    run_config.check_committed()
    out = run_config.RESULTS / PROVENANCE
    # A run of this script that was killed can leave its unfinished file.
    records.temporary(out).unlink(missing_ok=True)
    found = collect()
    text = json.dumps({**run_config.stamp("stamp.py"), "records": found}, indent=2)
    records.temporary(out).write_text(text + "\n")
    os.replace(records.temporary(out), out)
    print(
        f"{sum(len(r['files']) for r in found.values())} files, one model and dataset"
    )


if __name__ == "__main__":
    main()
