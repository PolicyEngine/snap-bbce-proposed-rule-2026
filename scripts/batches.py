"""Run a national scenario in household batches when it won't fit in memory.

``households_per_batch`` in ``run_config.json`` sets the size, and the dataset's own
household count sets the number. ``split`` writes one dataset file per batch, each
with whole households. ``run_scenarios.py`` then runs one batch per process, and
``join`` puts the outputs back together as if one process had run the whole file.

A finished batch stays good until its model, dataset, rows or script changes. Every
command can be repeated after an interruption: ``split`` keeps files that are still
right, and a batch that already has a good result does nothing. If ``split`` has to
write the files again, batches with the same rows still count, because each is known
by a digest of the rows in its file (two HDF5 files with the same rows differ in
their time stamps). One process at a time may write to a folder.

Batches give the same values as one run only if nothing depends on people in
another household. policyengine-us's own chunking tool knows where the model
breaks that rule, so ``split`` uses its check on the dataset and ``guard`` uses its
check on the formulas. The income decile does rank a household against all
others, so batches leave it out, and ``join`` computes it for the whole population
with the installed model's own formula.
"""

from __future__ import annotations

import hashlib
import importlib
import io
import math
import sys
from collections.abc import Callable
from functools import cache, partial
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import records  # noqa: E402
import run_config  # noqa: E402

RESULTS = run_config.RESULTS
BATCHES = run_config.ROOT / "batches"
SPLIT = BATCHES / "split.json"
RUN_SCRIPT = "run_scenarios.py"

TABLES = ("person", *run_config.GROUPS)
DECILE = "household_income_decile_2029"
# What the model's decile formula reads, and the array that holds each input.
DECILE_INPUTS = {
    "household_net_income": "household_net_income_2029",
    "household_count_people": "household_count_people",
    "household_weight": "household_weight_2029",
}


@cache
def household_ids() -> np.ndarray:
    """The dataset's households, in its order."""
    with pd.HDFStore(run_config.DATASET, mode="r") as store:
        table = store.select("household", columns=["household_id"])
    return table["household_id"].to_numpy()


def count() -> int:
    """How many batches the dataset needs. One means a single whole run."""
    size = run_config.CONFIG.get("households_per_batch")
    if size is None:
        return 1
    if type(size) is not int or size < 1:
        raise ValueError(f"households_per_batch is {size!r}, not a positive integer")
    return math.ceil(len(household_ids()) / size)


def model_tool():
    """policyengine-us's own tool for running households in chunks."""
    tool = importlib.import_module("policyengine_us.tools.calculate_chunked")
    for name in ("_household_positions", "_guard"):
        if not callable(getattr(tool, name, None)):
            raise ValueError(f"the installed policyengine-us has no {name} check")
    return tool


def guard(sim) -> None:
    """Make a batch's simulation stop if a formula needs the whole population.

    Batch records don't hash this file, so that a fix to ``join`` keeps finished
    batches. After a change to this check, delete ``batches/run_*.json``.
    """
    model_tool()._guard(sim)


def batch_file(batch: int) -> Path:
    return BATCHES / f"households_{batch}of{count()}.h5"


def split_expected() -> dict:
    return {
        "dataset_sha256": run_config.DATA_SHA256,
        "batches": count(),
        "code": run_config.code("batches.py"),
    }


def read_split(check: list[str] | None = None) -> dict:
    """The current split's record. ``check`` names the batch files to hash."""
    names = [batch_file(i).name for i in range(1, count() + 1)]
    return records.read(SPLIT, split_expected(), names, check)


def batch_details(split: dict, batch: int) -> dict:
    """What a batch's record says about its rows."""
    return {"batch": f"{batch} of {count()}", "rows": split["rows"][str(batch)]}


def dataset(batch: int | None) -> tuple[Path, dict]:
    """The file a run reads, and what its record says about it."""
    if batch is None:
        return run_config.DATASET, {}
    file = batch_file(batch)
    return file, batch_details(read_split([file.name]), batch)


def outputs(scenario: str, part: str, batch: int | None = None) -> tuple[Path, Path]:
    """Where a run saves its arrays and its record."""
    folder, name = RESULTS, f"{scenario}_{part}"
    if batch is not None:
        folder, name = BATCHES, f"{name}_{batch}of{count()}"
    return folder / f"arrays_{name}.npz", folder / f"run_{name}.json"


def cutter(source, batches: int) -> Callable[[int], dict[str, pd.DataFrame]]:
    """A function that gives one batch's rows of every table, in dataset order.

    Stops if the model could treat a batch differently from the whole dataset: a
    tax unit or other link that crosses households, or a batch with exactly one
    marital unit (the model's SSI spouse rule has a special case for that).
    """
    households = model_tool()._household_positions(source)
    batch_of = np.empty(len(source.household), dtype=int)
    for i, rows in enumerate(np.array_split(np.arange(len(batch_of)), batches), 1):
        batch_of[rows] = i
    marital_units = np.bincount(batch_of[households["marital_unit"]])
    if len(source.marital_unit) > 1 and (marital_units == 1).any():
        raise ValueError("a batch has only one marital unit; use larger batches")

    def cut(batch: int) -> dict[str, pd.DataFrame]:
        return {
            name: getattr(source, name)[
                batch_of[households[name]] == batch
            ].reset_index(drop=True)
            for name in TABLES
        }

    return cut


def digest(tables: dict[str, pd.DataFrame], year: int) -> str:
    """A hash of every value, column name and type in a batch, and its year."""
    out = hashlib.sha256(repr(year).encode())
    for name in TABLES:
        table = tables[name]
        out.update(
            repr((name, len(table), table.dtypes.astype(str).to_dict())).encode()
        )
        rows = pd.util.hash_pandas_object(table, index=False)
        out.update(rows.to_numpy().tobytes())
    return out.hexdigest()


def split() -> None:
    """Write one dataset file per batch, with a record of their rows and hashes."""
    from policyengine_us.data.dataset_schema import USSingleYearDataset

    run_config.check_dataset()
    if SPLIT.exists():
        try:
            read_split()
        except ValueError as problem:
            # The old record stays until the new one replaces it: ``join`` needs
            # its rows, not the files.
            print(f"splitting again: {problem}")
        else:
            print(f"{count()} batches, already split")
            return
    # Any files here can't be used, finished or not, so free their space before
    # writing more. An interrupted first split leaves files without a record.
    for old in BATCHES.glob("*households_*of*.h5"):
        old.unlink()
    source = USSingleYearDataset(file_path=str(run_config.DATASET))
    cut = cutter(source, count())

    rows: dict[str, str] = {}  # publish() records this after the saves fill it in

    def save(batch: int, path: Path) -> None:
        USSingleYearDataset(**cut(batch), time_period=int(source.time_period)).save(
            str(path)
        )
        # Read the file back: the digest must describe what a run will load.
        saved = USSingleYearDataset(file_path=str(path))
        tables = {name: getattr(saved, name) for name in TABLES}
        rows[str(batch)] = digest(tables, int(saved.time_period))

    records.publish(
        SPLIT,
        {**split_expected(), "rows": rows},
        {batch_file(i): partial(save, i) for i in range(1, count() + 1)},
    )
    print(f"{count()} batches, {len(source.household):,} households")


def income_decile(arrays: dict[str, np.ndarray]) -> np.ndarray:
    """The installed model's household income decile, over all households."""
    module = importlib.import_module(
        "policyengine_us.variables.household.income.household.household_income_decile"
    )

    def household(variable: str, period) -> np.ndarray:
        return arrays[DECILE_INPUTS[variable]]

    decile = module.household_income_decile.formula(household, 2029, None)
    # A simulation stores this whole-number variable as int32.
    return np.asarray(decile).astype(np.int32)


def join_arrays(parts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    names = set(parts[0])
    if any(set(p) != names for p in parts):
        raise ValueError("the batches saved different outputs")
    out = {name: np.concatenate([p[name] for p in parts]) for name in parts[0]}
    for name in ("spm_unit_id", "household_id", "person_id"):
        if len(np.unique(out[name])) != len(out[name]):
            raise ValueError(f"{name} repeats across batches")
    if set(DECILE_INPUTS.values()) <= names:
        out[DECILE] = income_decile(out)
    return out


def check_population(out: dict[str, np.ndarray]) -> None:
    """Stop unless the outputs hold every person and group in the dataset once,
    with each person in the same household and SPM unit."""
    links = ["person_id", "person_household_id", "person_spm_unit_id"]
    with pd.HDFStore(run_config.DATASET, mode="r") as store:
        want = {
            "household_id": store.select("household", columns=["household_id"]),
            "spm_unit_id": store.select("spm_unit", columns=["spm_unit_id"]),
            "person_id": store.select("person", columns=links),
        }
    for key, table in want.items():
        have = np.column_stack([out[name] for name in table])
        expected = table.to_numpy()
        if not np.array_equal(
            have[np.argsort(have[:, 0])], expected[np.argsort(expected[:, 0])]
        ):
            raise ValueError(f"the joined {key} values aren't the dataset's")


def read_batch(scenario: str, part: str, batch: int, code: dict) -> dict:
    """A batch's record. Stops unless it ran this scenario on the current model,
    dataset and rows with this code. Doesn't need the batch's dataset file."""
    arrays, record = outputs(scenario, part, batch)
    expected = {
        **run_config.scenario(scenario, part),
        **run_config.source(),
        "code": code,
        **batch_details(read_split(check=[]), batch),
    }
    return records.read(record, expected, [arrays.name])


def finished(scenario: str, part: str, batch: int | None) -> bool:
    """Whether a run already has a result that the next step would accept.

    A joined result doesn't count as a whole run. It has the same values in another
    order, and ``summarize.py`` needs its runs in one order.
    """
    try:
        if batch is None:
            return "batches" not in run_config.load(f"run_{scenario}_{part}.json")
        read_batch(scenario, part, batch, run_config.code(RUN_SCRIPT))
    except ValueError:
        return False
    return True


def join(scenario: str, part: str) -> None:
    """Join the batches' outputs, after checking each one."""
    run_config.check_committed()
    # The code that the batches must match is the code to record, even if a
    # script changes while this runs.
    stamp = run_config.stamp(RUN_SCRIPT, "batches.py")
    code = {k: v for k, v in stamp["code"].items() if k != "batches.py"}
    parts, files = [], {}
    for batch in range(1, count() + 1):
        run = read_batch(scenario, part, batch, code)
        arrays, _ = outputs(scenario, part, batch)
        # Load the bytes that were checked, not whatever has the name by then.
        data = arrays.read_bytes()
        if hashlib.sha256(data).hexdigest() != run["files"][arrays.name]:
            raise ValueError(f"{arrays.name} changed while it was read")
        files |= run["files"]
        with np.load(io.BytesIO(data), allow_pickle=False) as saved:
            parts.append(dict(saved))
    out = join_arrays(parts)
    check_population(out)
    arrays, record = outputs(scenario, part)
    details = {
        **run_config.scenario(scenario, part),
        **stamp,
        "inputs": {},
        "batches": count(),
        "batch_files": files,
    }
    records.publish(
        record, details, {arrays: lambda path: np.savez_compressed(path, **out)}
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["count"]:
        print(count())
    elif sys.argv[1:] == ["split"]:
        split()
    elif (
        len(sys.argv) == 4
        and sys.argv[1] == "join"
        and sys.argv[2] in run_config.SCENARIOS
        and sys.argv[3] in run_config.PARTS
    ):
        join(sys.argv[2], sys.argv[3])
    else:
        raise SystemExit(
            "usage: batches.py count | split | "
            f"join {'|'.join(run_config.SCENARIOS)} fy2028|cy2029"
        )
