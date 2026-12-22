"""Run a national scenario in household batches when it won't fit in memory.

``households_per_batch`` in ``run_config.json`` sets the size, and the dataset's own
household count sets the number. ``split`` writes one dataset file per batch, each
with whole households. ``run_scenarios.py`` then runs one batch
per process, and ``join`` puts the outputs back together as if one process had
run the whole file.

Every saved output except the income decile depends only on a household's own
members, so batches give the same values as one run. The decile ranks a
household against all others. ``join`` therefore recomputes it for the whole
population, with the installed model's own formula.
"""

from __future__ import annotations

import importlib
import json
import math
import sys
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_config  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
BATCHES = ROOT / "batches"

GROUPS = ("tax_unit", "spm_unit", "family", "marital_unit")
DECILE = "household_income_decile_2029"
# What the model's decile formula reads, and the array that holds each input.
DECILE_INPUTS = {
    "household_net_income": "household_net_income_2029",
    "household_count_people": "household_count_people",
    "household_weight": "household_weight_2029",
}


@cache
def households() -> int:
    """How many households the dataset has."""
    with pd.HDFStore(run_config.DATASET, mode="r") as store:
        return store.get_storer("household").nrows


def count() -> int:
    """How many batches the dataset needs. One means a single whole run."""
    size = run_config.CONFIG.get("households_per_batch")
    return 1 if size is None else math.ceil(households() / size)


def dataset_path(batch: int | None) -> Path:
    """The file a run reads. A batch file's name says which split made it, so a
    run can't pick up a file left from another dataset or batch size."""
    if batch is None:
        return run_config.DATASET
    return BATCHES / f"{run_config.DATA_SHA256[:12]}_batch{batch}of{count()}.h5"


def outputs(scenario: str, part: str, batch: int | None = None) -> tuple[Path, Path]:
    """Where a run saves its arrays and its record."""
    folder, name = RESULTS, f"{scenario}_{part}"
    if batch is not None:
        folder, name = BATCHES, f"{name}_batch{batch}of{count()}"
    folder.mkdir(exist_ok=True)
    return folder / f"arrays_{name}.npz", folder / f"run_{name}.json"


def check_closed(tables: dict[str, pd.DataFrame]) -> None:
    """Stop if a tax unit or other group spans households, or a link is broken."""
    person = tables["person"]
    if not person.person_household_id.isin(tables["household"].household_id).all():
        raise ValueError("some people have no household")
    for group in GROUPS:
        ids = person[f"person_{group}_id"]
        if set(ids) != set(tables[group][f"{group}_id"]):
            raise ValueError(f"{group} rows and members don't match")
        if person.groupby(ids).person_household_id.nunique().max() > 1:
            raise ValueError(f"a {group} spans households")


def take(tables: dict[str, pd.DataFrame], households) -> dict[str, pd.DataFrame]:
    """The rows of every table that belong to these households."""
    person = tables["person"]
    person = person[person.person_household_id.isin(households)]
    out = {
        "person": person,
        "household": tables["household"][
            tables["household"].household_id.isin(households)
        ],
    }
    for group in GROUPS:
        table = tables[group]
        out[group] = table[table[f"{group}_id"].isin(person[f"person_{group}_id"])]
    return {name: table.reset_index(drop=True) for name, table in out.items()}


def split() -> None:
    """Write one dataset file per batch, in the dataset's household order."""
    from policyengine_us.data.dataset_schema import USSingleYearDataset

    run_config.check_dataset()
    source = USSingleYearDataset(file_path=str(run_config.DATASET))
    tables = {name: getattr(source, name) for name in ("person", "household", *GROUPS)}
    check_closed(tables)
    BATCHES.mkdir(exist_ok=True)
    rows = dict.fromkeys(tables, 0)
    for batch, ids in enumerate(
        np.array_split(tables["household"].household_id.to_numpy(), count()), start=1
    ):
        part = take(tables, ids)
        for name, table in part.items():
            rows[name] += len(table)
        USSingleYearDataset(**part, time_period=int(source.time_period)).save(
            str(dataset_path(batch))
        )
        print(f"batch {batch} of {count()}: {len(part['household']):,} households")
    if rows != {name: len(table) for name, table in tables.items()}:
        raise ValueError("the batches don't add up to the dataset")


def income_decile(arrays: dict[str, np.ndarray]) -> np.ndarray:
    """The installed model's household income decile, over all households."""
    module = importlib.import_module(
        "policyengine_us.variables.household.income.household.household_income_decile"
    )

    def household(variable: str, period) -> np.ndarray:
        return arrays[DECILE_INPUTS[variable]]

    return np.asarray(module.household_income_decile.formula(household, 2029, None))


def join_arrays(parts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    names = set(parts[0])
    if any(set(p) != names for p in parts):
        raise ValueError("the batches saved different outputs")
    out = {name: np.concatenate([p[name] for p in parts]) for name in parts[0]}
    for name in ("spm_unit_id", "household_id", "person_id"):
        if len(np.unique(out[name])) != len(out[name]):
            raise ValueError(f"{name} repeats across batches")
    if DECILE in out:
        out[DECILE] = income_decile(out)
    return out


def join_runs(runs: list[dict]) -> dict:
    """One run record. Stops unless the batches differ only in time and data path."""

    def shared(run: dict) -> dict:
        return {k: v for k, v in run.items() if k not in ("run_utc", "batch", "bundle")}

    if any(shared(r) != shared(runs[0]) for r in runs):
        raise ValueError("the batches don't share one model, dataset and scenario")
    if [r["batch"] for r in runs] != [
        f"{b} of {count()}" for b in range(1, count() + 1)
    ]:
        raise ValueError("the batches are not one full set")
    return {
        **shared(runs[0]),
        "batches": count(),
        "run_utc": max(r["run_utc"] for r in runs),
    }


def join(scenario: str, part: str) -> None:
    files = [outputs(scenario, part, batch) for batch in range(1, count() + 1)]
    run = join_runs([json.loads(record.read_text()) for _, record in files])
    parts = []
    for arrays, _ in files:
        with np.load(arrays, allow_pickle=False) as saved:
            parts.append(dict(saved))
    out = join_arrays(parts)
    if len(out["household_id"]) != households():
        raise ValueError("the joined runs don't cover every household in the dataset")
    arrays, record = outputs(scenario, part)
    np.savez_compressed(arrays, **out)
    record.write_text(json.dumps(run, indent=2))


if __name__ == "__main__":
    if sys.argv[1:] == ["count"]:
        print(count())
    elif sys.argv[1:] == ["split"]:
        split()
    elif len(sys.argv) == 4 and sys.argv[1] == "join":
        join(sys.argv[2], sys.argv[3])
    else:
        raise SystemExit(
            "usage: batches.py count | split | join baseline|reform fy2028|cy2029"
        )
