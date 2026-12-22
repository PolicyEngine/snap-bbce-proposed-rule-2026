import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import batches  # noqa: E402


def tables(sizes=(1, 3, 2, 4, 1, 2)) -> dict[str, pd.DataFrame]:
    """Made-up households, each with one of every group."""
    household = np.repeat(np.arange(len(sizes)) + 10, sizes)
    person = pd.DataFrame(
        {"person_id": np.arange(len(household)), "person_household_id": household}
    )
    out = {"household": pd.DataFrame({"household_id": np.arange(len(sizes)) + 10})}
    for i, group in enumerate(batches.GROUPS, start=1):
        person[f"person_{group}_id"] = household * 10 + i
        out[group] = pd.DataFrame({f"{group}_id": np.unique(household * 10 + i)})
    return {"person": person, **out}


@pytest.mark.parametrize("count", [1, 2, 4, 6])
def test_batches_hold_every_row_once_in_order(count):
    source = tables()
    parts = [
        batches.take(source, ids)
        for ids in np.array_split(source["household"].household_id.to_numpy(), count)
    ]
    for part in parts:
        batches.check_closed(part)
    for name, table in source.items():
        joined = pd.concat([p[name] for p in parts], ignore_index=True)
        pd.testing.assert_frame_equal(joined, table)


def test_a_group_that_spans_households_is_refused():
    source = tables()
    first = source["person"]["person_spm_unit_id"].iloc[0]
    source["person"].loc[1, "person_spm_unit_id"] = first
    with pytest.raises(ValueError, match="spm_unit spans households"):
        batches.check_closed(source)


def test_a_person_without_a_household_is_refused():
    source = tables()
    source["person"].loc[0, "person_household_id"] = 999
    with pytest.raises(ValueError, match="no household"):
        batches.check_closed(source)


@pytest.mark.parametrize(
    "size, expected",
    [(None, 1), (20_000, 18), (346_000, 1), (345_999, 2), (400_000, 1)],
)
def test_batch_count_comes_from_the_dataset(monkeypatch, size, expected):
    config = {} if size is None else {"households_per_batch": size}
    monkeypatch.setattr(batches.run_config, "CONFIG", config)
    monkeypatch.setattr(batches, "households", lambda: 346_000)
    assert batches.count() == expected


def test_batch_files_name_their_dataset_and_split(monkeypatch):
    monkeypatch.setattr(batches, "count", lambda: 2)
    two = batches.dataset_path(1)
    monkeypatch.setattr(batches, "count", lambda: 3)
    three = batches.dataset_path(1)
    monkeypatch.setattr(batches.run_config, "DATA_SHA256", "f" * 64)
    assert len({two, three, batches.dataset_path(1)}) == 3
    assert batches.dataset_path(None) == batches.run_config.DATASET


def arrays(ids) -> dict[str, np.ndarray]:
    ids = np.asarray(ids)
    return {name: ids for name in ("spm_unit_id", "household_id", "person_id")}


def test_a_repeated_batch_is_refused():
    with pytest.raises(ValueError, match="repeats"):
        batches.join_arrays([arrays([1, 2]), arrays([2, 3])])


def test_batches_with_different_outputs_are_refused():
    with pytest.raises(ValueError, match="different outputs"):
        batches.join_arrays([arrays([1]), {**arrays([2]), "snap": np.array([1.0])}])


def record(batch, **changes) -> dict:
    return {
        "scenario": "baseline",
        "model": {"rev": "a"},
        "batch": f"{batch} of 2",
        "bundle": {"path": f"batch_{batch}.h5"},
        "run_utc": f"2026-12-22T0{batch}:00:00Z",
        **changes,
    }


def test_joined_record_keeps_the_shared_stamp(monkeypatch):
    monkeypatch.setattr(batches, "count", lambda: 2)
    assert batches.join_runs([record(1), record(2)]) == {
        "scenario": "baseline",
        "model": {"rev": "a"},
        "batches": 2,
        "run_utc": "2026-12-22T02:00:00Z",
    }


@pytest.mark.parametrize(
    "runs, message",
    [
        ([record(1), record(2, model={"rev": "b"})], "share one model"),
        ([record(1)], "not one full set"),
        ([record(1), record(1)], "not one full set"),
    ],
)
def test_mismatched_records_are_refused(monkeypatch, runs, message):
    monkeypatch.setattr(batches, "count", lambda: 2)
    with pytest.raises(ValueError, match=message):
        batches.join_runs(runs)


@pytest.mark.parametrize("scenario", ["baseline", "reform"])
def test_recomputed_deciles_match_the_full_run(scenario):
    """Cut a saved national run into batches and join it back."""
    path = batches.RESULTS / f"arrays_{scenario}_cy2029.npz"
    if not path.exists():
        pytest.skip("needs the national runs")
    names = (batches.DECILE, "household_id", *batches.DECILE_INPUTS.values())
    with np.load(path, allow_pickle=False) as saved:
        whole = {name: saved[name] for name in names}
    whole |= {name: whole["household_id"] for name in ("spm_unit_id", "person_id")}
    cuts = np.array_split(np.arange(len(whole["household_id"])), 5)
    parts = [{name: values[cut] for name, values in whole.items()} for cut in cuts]
    for part in parts:
        part[batches.DECILE] = np.zeros_like(part[batches.DECILE])
    joined = batches.join_arrays(parts)
    assert len(np.unique(whole[batches.DECILE])) >= 10
    np.testing.assert_array_equal(joined[batches.DECILE], whole[batches.DECILE])
