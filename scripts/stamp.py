"""Check that results/ is one complete set, and list it in PROVENANCE.json.

    .venv/bin/python -I scripts/stamp.py

Run it last. Every script records the hashes of the files it read and wrote.
This stops unless each file is there, matches its record, came from the
configured model and dataset and from committed code, and was made from the files
now in results/ and sources/.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import records  # noqa: E402
import run_config  # noqa: E402
from run_config import RESULTS, ROOT  # noqa: E402

PROVENANCE = "PROVENANCE.json"
SCRIPTS = ("households", "summarize", "post_charts", "net_test_gap")


def check_inputs(name: str, record: dict) -> None:
    """Stop if a file has changed since a script read it."""
    for path, digest in record.get("inputs", {}).items():
        if not (ROOT / path).exists() or records.sha256(ROOT / path) != digest:
            raise ValueError(f"{path} changed after {name} read it")


def check_code(name: str, record: dict) -> None:
    """Stop if a result came from code or inputs that aren't in a commit."""
    for analysis in (record["analysis"], *record.get("batch_analysis", ())):
        if analysis["uncommitted"]:
            raise ValueError(f"{name} ran with uncommitted changes")


def collect() -> dict[str, dict]:
    """Every record, by file name, after checking it and its files."""
    source = run_config.source()
    found = {
        f"run_{run}.json": record for run, record in run_config.national_runs().items()
    }
    for script in SCRIPTS:
        name = f"record_{script}.json"
        found[name] = records.read(RESULTS / name, source)
    for name, record in found.items():
        check_inputs(name, record)
        check_code(name, record)
    known = {PROVENANCE, *found, *(f for r in found.values() for f in r["files"])}
    unknown = {path.name for path in RESULTS.iterdir()} - known
    if unknown:
        raise ValueError(f"no record names {', '.join(sorted(unknown))}")
    return found


def main() -> None:
    found = collect()
    out = {**run_config.stamp(), "records": found}
    records.replace(
        RESULTS / PROVENANCE,
        lambda part: part.write_text(json.dumps(out, indent=2) + "\n"),
    )
    print(
        f"{sum(len(r['files']) for r in found.values())} files, one model and dataset"
    )


if __name__ == "__main__":
    main()
