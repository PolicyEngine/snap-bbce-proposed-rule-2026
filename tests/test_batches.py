"""Batches must hold the dataset's rows once, and join only what belongs together."""

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import batches  # noqa: E402
import records  # noqa: E402
import run_config  # noqa: E402
import run_scenarios  # noqa: E402

SOURCE = {
    "model": {"rev": "a"},
    "packages": {"policyengine-us": "1"},
    "dataset": {"sha256": "d"},
}


def tables(sizes=(1, 3, 2, 4, 1, 2), seed=0) -> dict[str, pd.DataFrame]:
    """Made-up households. People come in a mixed-up order, and households of
    three or more hold two of every group."""
    rng = np.random.default_rng(seed)
    household = np.repeat(np.arange(len(sizes)) + 10, sizes)
    second = np.concatenate([np.arange(n) >= 2 for n in sizes]).astype(int)
    person = pd.DataFrame(
        {
            "person_id": np.arange(len(household)) + 100,
            "person_household_id": household,
            "age": rng.integers(0, 90, len(household)),
            "employment_income": rng.uniform(0, 1e5, len(household)),
        }
    )
    ids = pd.DataFrame({"household_id": np.arange(len(sizes)) + 10})
    out = {"household": ids.assign(household_weight=rng.uniform(1, 9, len(ids)))}
    for i, group in enumerate(run_config.GROUPS[1:], start=1):
        person[f"person_{group}_id"] = household * 100 + 10 * i + second
        groups = np.unique(person[f"person_{group}_id"])
        out[group] = pd.DataFrame({f"{group}_id": rng.permutation(groups)})
    return {"person": person.sample(frac=1, random_state=seed), **out}


def dataset(**changes):
    return SimpleNamespace(**{**tables(), **changes})


# Splitting ----------------------------------------------------------------


@pytest.mark.parametrize("count", [1, 2, 3])
def test_batches_hold_every_row_once_in_order(count):
    source = tables()
    cut = batches.cutter(SimpleNamespace(**source), count)
    parts = [cut(batch) for batch in range(1, count + 1)]
    for part in parts:
        # The model's own check: every link stays inside the batch.
        batches.model_tool()._household_positions(SimpleNamespace(**part))
    for name, table in source.items():
        key = f"{name}_id"
        joined = pd.concat([part[name] for part in parts])
        assert len(joined) == len(table)
        pd.testing.assert_frame_equal(
            joined.set_index(key).sort_index(), table.set_index(key).sort_index()
        )
        for part in parts:
            kept = table[table[key].isin(part[name][key])]
            pd.testing.assert_frame_equal(part[name], kept.reset_index(drop=True))


def test_a_group_that_spans_households_is_refused():
    person = tables()["person"].sort_values("person_id", ignore_index=True)
    person.loc[1, "person_spm_unit_id"] = person.loc[0, "person_spm_unit_id"]
    with pytest.raises(ValueError, match="spm_unit"):
        batches.cutter(dataset(person=person), 2)


def test_a_person_without_a_household_is_refused():
    person = tables()["person"].reset_index(drop=True)
    person.loc[0, "person_household_id"] = 999
    with pytest.raises(ValueError, match="household"):
        batches.cutter(dataset(person=person), 2)


def test_a_medicaid_claimant_in_another_household_is_refused():
    person = tables()["person"].sort_values("person_id", ignore_index=True)
    claimant = np.zeros(len(person), dtype=int)
    claimant[0] = person.person_tax_unit_id[0]
    own = person.assign(medicaid_claiming_tax_unit_id=claimant)
    batches.cutter(dataset(person=own), 2)
    claimant[0] = person.person_tax_unit_id[1]
    other = person.assign(medicaid_claiming_tax_unit_id=claimant)
    with pytest.raises(ValueError, match="medicaid_claiming_tax_unit_id"):
        batches.cutter(dataset(person=other), 2)


def test_a_batch_with_one_marital_unit_is_refused():
    # The first household has one person, so alone it makes that batch.
    with pytest.raises(ValueError, match="one marital unit"):
        batches.cutter(dataset(), 6)


@pytest.mark.parametrize(
    "size, expected",
    [(None, 1), (20_000, 18), (346_000, 1), (345_999, 2), (400_000, 1)],
)
def test_batch_count_comes_from_the_dataset(monkeypatch, size, expected):
    config = {} if size is None else {"households_per_batch": size}
    monkeypatch.setattr(run_config, "CONFIG", config)
    monkeypatch.setattr(batches, "household_ids", lambda: np.arange(346_000))
    assert batches.count() == expected


@pytest.mark.parametrize("size", [0, -1, 2.5, "20000", True])
def test_a_batch_size_must_be_a_positive_integer(monkeypatch, size):
    monkeypatch.setattr(run_config, "CONFIG", {"households_per_batch": size})
    with pytest.raises(ValueError, match="positive integer"):
        batches.count()


# The files on disk --------------------------------------------------------


@pytest.fixture
def small_split(tmp_path, monkeypatch):
    """A small dataset file, split into two batches."""
    from policyengine_us.data.dataset_schema import USSingleYearDataset

    file = tmp_path / "source.h5"
    source = {k: t.reset_index(drop=True) for k, t in tables().items()}
    USSingleYearDataset(**source, time_period=2024).save(str(file))
    monkeypatch.setattr(run_config, "DATASET", file)
    monkeypatch.setattr(run_config, "DATA_SHA256", records.sha256(file))
    monkeypatch.setattr(run_config, "CONFIG", {"households_per_batch": 3})
    monkeypatch.setattr(run_config, "source", lambda: SOURCE)
    monkeypatch.setattr(run_config, "git", lambda *_: "")
    monkeypatch.setattr(batches, "BATCHES", tmp_path / "batches")
    monkeypatch.setattr(batches, "SPLIT", tmp_path / "batches" / "split.json")
    monkeypatch.setattr(batches, "RESULTS", tmp_path / "results")
    # The real function caches the national file's households.
    monkeypatch.setattr(batches, "household_ids", batches.household_ids.__wrapped__)
    batches.split()
    return source


def test_split_files_read_back_as_the_dataset(small_split):
    from policyengine_us.data.dataset_schema import USSingleYearDataset

    read = [USSingleYearDataset(file_path=str(batches.dataset(b)[0])) for b in (1, 2)]
    assert {int(r.time_period) for r in read} == {2024}
    for name, table in small_split.items():
        joined = pd.concat([getattr(r, name) for r in read])
        key = f"{name}_id"
        pd.testing.assert_frame_equal(
            joined.set_index(key).sort_index(), table.set_index(key).sort_index()
        )


def test_a_changed_batch_file_is_refused(small_split):
    first, second = batches.batch_file(1), batches.batch_file(2)
    first.write_bytes(second.read_bytes())
    with pytest.raises(ValueError, match="households_1of2.h5 isn't the file"):
        batches.dataset(1)
    batches.dataset(2)


def test_a_split_of_another_dataset_or_size_is_refused(small_split, monkeypatch):
    monkeypatch.setattr(run_config, "DATA_SHA256", "f" * 64)
    with pytest.raises(ValueError, match="split.json has dataset_sha256"):
        batches.dataset(1)


def files_now():
    return {p.name: records.sha256(p) for p in batches.BATCHES.iterdir()}


def test_splitting_again_keeps_good_files(small_split, monkeypatch):
    before = files_now()
    # Files written again within the same second can have the same bytes.
    monkeypatch.setattr(batches, "cutter", lambda *_: pytest.fail("split again"))
    batches.split()
    assert files_now() == before


def test_a_damaged_split_is_written_again(small_split):
    batches.batch_file(1).write_bytes(b"")
    (batches.BATCHES / "households_7of9.h5").write_bytes(b"")  # another batch size
    batches.split()
    assert set(files_now()) == {
        "split.json",
        "households_1of2.h5",
        "households_2of2.h5",
    }
    batches.read_split()


def test_a_split_by_other_code_is_written_again(small_split, monkeypatch):
    monkeypatch.setattr(run_config, "code", lambda *_: {"batches.py": "new"})
    with pytest.raises(ValueError, match="split.json has code"):
        batches.dataset(1)
    batches.split()
    batches.dataset(1)


def test_an_unfinished_split_is_refused(small_split, monkeypatch):
    batches.batch_file(1).write_bytes(b"")

    def stop(*_):
        raise KeyboardInterrupt

    monkeypatch.setattr(records.os, "replace", stop)
    with pytest.raises(KeyboardInterrupt):
        batches.split()
    with pytest.raises(ValueError, match="households_1of2.h5 isn't the file"):
        batches.dataset(1)


@pytest.mark.parametrize("left", ["households_1of2.h5", "part-households_1of2.h5"])
def test_files_without_a_record_are_cleared_before_splitting(
    small_split, monkeypatch, left
):
    """Keeping an interrupted first split's files would take twice the space."""
    (batches.BATCHES / "households_1of2.h5").rename(batches.BATCHES / left)
    batches.SPLIT.unlink()
    arrays, record = batches.outputs("reform", "fy2028", 1)
    arrays.write_text("arrays")
    record.write_text("record")
    real = batches.cutter

    def cutter(*args):
        assert not list(batches.BATCHES.glob("*.h5"))
        return real(*args)

    monkeypatch.setattr(batches, "cutter", cutter)
    batches.split()
    batches.read_split()
    assert (arrays.read_text(), record.read_text()) == ("arrays", "record")


def test_a_failed_split_leaves_finished_batches_joinable(small_split, monkeypatch):
    """Joining needs the rows in the split's record, not its files."""
    for batch in (1, 2):
        run_batch(batch)
    batches.batch_file(1).unlink()

    def full(*_):
        raise OSError("no space left on device")

    monkeypatch.setattr(batches, "cutter", full)
    with pytest.raises(OSError, match="no space"):
        batches.split()
    batches.join("reform", "fy2028")


def test_the_split_describes_what_its_files_hold(small_split, monkeypatch):
    """A writer that changes values must not pass its batches to a corrected one."""
    from policyengine_us.data.dataset_schema import USSingleYearDataset

    right = batches.read_split()["rows"]
    real = USSingleYearDataset.save

    def rounds(self, path):
        weight = self.household.household_weight
        changed = self.household.assign(household_weight=weight.round())
        self.tables = tuple(changed if t is self.household else t for t in self.tables)
        real(self, path)

    monkeypatch.setattr(USSingleYearDataset, "save", rounds)
    batches.SPLIT.unlink()
    batches.split()
    run_batch(1)
    monkeypatch.setattr(USSingleYearDataset, "save", real)
    batches.SPLIT.unlink()
    batches.split()
    assert batches.read_split()["rows"] == right
    run_batch(2)
    with pytest.raises(ValueError, match="run_reform_fy2028_1of2.json has rows"):
        batches.join("reform", "fy2028")


@pytest.mark.parametrize("change", ["value", "order", "type", "name"])
def test_the_digest_sees_any_change_to_the_rows(change):
    first, second = tables(), tables()
    assert batches.digest(first, 2024) == batches.digest(second, 2024)
    assert batches.digest(first, 2024) != batches.digest(first, 2025)
    person = second["person"]
    if change == "value":
        person.iloc[0, person.columns.get_loc("age")] += 1
    elif change == "order":
        second["person"] = person.iloc[::-1]
    elif change == "type":
        second["person"] = person.astype({"age": "int32"})
    else:
        second["person"] = person.rename(columns={"age": "years"})
    assert batches.digest(first, 2024) != batches.digest(second, 2024)


def test_a_whole_run_reads_the_dataset_itself():
    assert batches.dataset(None) == (run_config.DATASET, {})


# Joining ------------------------------------------------------------------


LINKS = ("person_id", "person_household_id", "person_spm_unit_id")


def run_batch(batch, changes=None):
    """Save what run_scenarios.py saves for one batch, with changes to its record."""
    scenario, part = "reform", "fy2028"
    file, details = batches.dataset(batch)
    with pd.HDFStore(file, mode="r") as store:
        out = {
            name: store[name.removesuffix("_id")][name].to_numpy()
            for name in ("household_id", "spm_unit_id")
        } | {name: store["person"][name].to_numpy() for name in LINKS}
    arrays, record = batches.outputs(scenario, part, batch)
    details = {
        **run_config.scenario(scenario, part),
        **run_config.stamp("run_scenarios.py"),
        **details,
        **(changes or {}),
    }
    records.publish(record, details, {arrays: lambda path: np.savez(path, **out)})
    return arrays, record


def test_joined_run_covers_the_dataset_and_reads_back(small_split):
    files = [run_batch(b)[0].name for b in (1, 2)]
    batches.join("reform", "fy2028")
    arrays, record = batches.outputs("reform", "fy2028")
    saved = records.read(
        record, {**run_config.scenario("reform", "fy2028"), **SOURCE}, [arrays.name]
    )
    assert saved["batches"] == 2
    assert sorted(saved["batch_files"]) == files
    assert set(saved["code"]) == {"batches.py", "run_config.py", "run_scenarios.py"}
    ids = np.load(arrays)["person_id"]
    assert sorted(ids) == sorted(small_split["person"].person_id)


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"model": {"rev": "b"}}, "has model"),
        ({"dataset": {"sha256": "e"}}, "has dataset"),
        ({"scenario": "baseline"}, "has scenario"),
        ({"part": "cy2029"}, "has part"),
        ({"months": ["2028-10"]}, "has months"),
        ({"reform": None}, "has reform"),
        ({"batch": "1 of 2"}, "has batch"),
        ({"rows": "0"}, "has rows"),
        ({"code": {"run_scenarios.py": "older"}}, "has code"),
    ],
)
def test_a_batch_from_another_run_is_refused(small_split, changes, message):
    run_batch(1)
    run_batch(2, changes)
    with pytest.raises(ValueError, match=message):
        batches.join("reform", "fy2028")


def test_a_full_set_from_another_model_is_refused(small_split):
    """Every batch agrees with the others, but none with the current model."""
    for batch in (1, 2):
        run_batch(batch, {"model": {"rev": "b"}})
    with pytest.raises(ValueError, match="has model"):
        batches.join("reform", "fy2028")


def test_a_missing_or_replaced_batch_is_refused(small_split):
    first, _ = run_batch(1)
    with pytest.raises(ValueError, match="didn't finish"):
        batches.join("reform", "fy2028")
    second, _ = run_batch(2)
    second.write_bytes(first.read_bytes())
    with pytest.raises(ValueError, match="isn't the file"):
        batches.join("reform", "fy2028")


def test_finished_batches_outlive_their_dataset_files(small_split):
    """A split that has to be written again changes the files' bytes, not the rows."""
    for batch in (1, 2):
        run_batch(batch)
    before = files_now()
    time.sleep(1.1)  # HDF5 time stamps count whole seconds
    batches.batch_file(1).unlink()
    batches.join("reform", "fy2028")
    batches.split()
    assert files_now()["households_2of2.h5"] != before["households_2of2.h5"]
    batches.join("reform", "fy2028")


@pytest.mark.parametrize("problem", ["", "no record", "no arrays", "older script"])
def test_only_a_good_batch_counts_as_finished(small_split, monkeypatch, problem):
    """Repeating the commands must rerun every batch that the join would refuse."""
    older = {"code": {"run_scenarios.py": "older"}}
    arrays, record = run_batch(1, older if problem == "older script" else None)
    if problem == "no record":
        record.unlink()
    elif problem == "no arrays":
        arrays.unlink()
    assert batches.finished("reform", "fy2028", 1) is (not problem)
    assert not batches.finished("reform", "fy2028", 2)

    def starts(_):
        raise RuntimeError("the run starts")

    monkeypatch.setattr(run_scenarios, "check", dict)
    monkeypatch.setattr(batches, "dataset", starts)
    if problem:
        with pytest.raises(RuntimeError, match="the run starts"):
            run_scenarios.main("reform", "fy2028", 1)
    else:
        run_scenarios.main("reform", "fy2028", 1)


@pytest.mark.parametrize("moves", [0, 1])
def test_a_batch_cut_short_while_saving_runs_again(small_split, monkeypatch, moves):
    real, done = records.os.replace, []

    def stop(*args):
        if len(done) == moves:
            raise KeyboardInterrupt
        done.append(real(*args))

    monkeypatch.setattr(records.os, "replace", stop)
    with pytest.raises(KeyboardInterrupt):
        run_batch(1)
    assert not batches.finished("reform", "fy2028", 1)


def test_a_script_changed_during_a_join_is_not_vouched_for(small_split, monkeypatch):
    for batch in (1, 2):
        run_batch(batch)
    before = run_config.code("run_scenarios.py", "batches.py")
    real = batches.check_population

    def edit(out):
        real(out)
        monkeypatch.setattr(
            run_config, "code", lambda *names: dict.fromkeys(names, "edited")
        )

    monkeypatch.setattr(batches, "check_population", edit)
    batches.join("reform", "fy2028")
    _, record = batches.outputs("reform", "fy2028")
    assert json.loads(record.read_text())["code"] == before


def test_a_batch_replaced_during_a_join_is_refused(small_split, monkeypatch):
    for batch in (1, 2):
        run_batch(batch)
    real = batches.read_batch

    def replaced(scenario, part, batch, code):
        run = real(scenario, part, batch, code)
        arrays, _ = batches.outputs(scenario, part, batch)
        with np.load(arrays) as old:
            np.savez(arrays, **{**old, "extra": np.ones(1)})
        return run

    monkeypatch.setattr(batches, "read_batch", replaced)
    with pytest.raises(ValueError, match="changed while it was read"):
        batches.join("reform", "fy2028")


def test_uncommitted_code_cant_join(small_split, monkeypatch):
    for batch in (1, 2):
        run_batch(batch)
    monkeypatch.setattr(run_config, "git", lambda *_: " M scripts/batches.py\n")
    with pytest.raises(ValueError, match="commit these changes first"):
        batches.join("reform", "fy2028")


def test_a_record_of_a_copy_is_refused(small_split):
    """The record vouches for copy.npz while the real file has other people."""
    run_batch(1)
    arrays, record = run_batch(2)
    copy = arrays.with_name("copy.npz")
    copy.write_bytes(arrays.read_bytes())
    saved = json.loads(record.read_text())
    saved["files"] = {copy.name: records.sha256(copy)}
    record.write_text(json.dumps(saved))
    with np.load(arrays) as old:
        out = dict(old)
    np.savez(arrays, **{**out, "person_id": out["person_id"] + 1000})
    with pytest.raises(ValueError, match="describes"):
        batches.join("reform", "fy2028")


def test_joining_checks_the_people(small_split):
    """Every record is right, but one batch moved a person to another household."""
    run_batch(1)
    arrays, record = run_batch(2)
    with np.load(arrays) as old:
        out = dict(old)
    out["person_household_id"] = np.roll(out["person_household_id"], 1)
    saved = json.loads(record.read_text())
    records.publish(record, saved, {arrays: lambda path: np.savez(path, **out)})
    with pytest.raises(ValueError, match="person_id values aren't the dataset's"):
        batches.join("reform", "fy2028")


@pytest.mark.parametrize(
    "column", ["household_id", "spm_unit_id", "person_id", *LINKS[1:]]
)
def test_joined_runs_must_hold_the_datasets_population(small_split, column):
    out = {
        name: small_split[name.removesuffix("_id")][name].to_numpy()
        for name in ("household_id", "spm_unit_id")
    } | {name: small_split["person"][name].to_numpy() for name in LINKS}
    batches.check_population(out)
    changed = out[column].copy()
    changed[0] += 1000
    with pytest.raises(ValueError, match="aren't the dataset's"):
        batches.check_population({**out, column: changed})
    fewer = {k: v[1:] if k in LINKS else v for k, v in out.items()}
    with pytest.raises(ValueError, match="person_id values aren't"):
        batches.check_population(fewer)


def arrays(ids) -> dict[str, np.ndarray]:
    ids = np.asarray(ids)
    return {name: ids for name in ("spm_unit_id", "household_id", "person_id")}


@pytest.mark.parametrize("part", run_config.PARTS)
@pytest.mark.parametrize("scenario", run_config.REFORMS)
@pytest.mark.parametrize("count", [2, 3])
def test_each_saved_detail_splits_and_joins_by_its_entity(scenario, part, count):
    """Every person and unit gets back its own value of each array."""
    source, cut = tables(), batches.cutter(dataset(), count)
    details = run_scenarios.details(scenario, part)
    assert details

    def value(name: str, ids: np.ndarray) -> np.ndarray:
        """A different value for each array and person or unit, as words for tiers."""
        values = np.array([f"{name} {i}" for i in ids])
        return values if "tier" in name else ids + 1e6 * list(details).index(name)

    def run(rows: dict[str, pd.DataFrame]) -> dict[str, np.ndarray]:
        ids = {
            f"{e}_id": rows[e][f"{e}_id"].to_numpy()
            for e in ("spm_unit", "household", "person")
        }
        return ids | {
            name: value(name, ids[f"{entity}_id"])
            for name, (_, entity, _) in details.items()
        }

    parts = [run(cut(batch)) for batch in range(1, count + 1)]
    joined = batches.join_arrays(parts)
    for name, (_, entity, _) in details.items():
        ids = joined[f"{entity}_id"]
        assert sorted(ids) == sorted(source[entity][f"{entity}_id"])
        assert len(joined[name]) == len(ids)
        np.testing.assert_array_equal(joined[name], value(name, ids))


def test_a_repeated_household_is_refused():
    with pytest.raises(ValueError, match="repeats"):
        batches.join_arrays([arrays([1, 2]), arrays([2, 3])])


def test_batches_with_different_outputs_are_refused():
    with pytest.raises(ValueError, match="different outputs"):
        batches.join_arrays([arrays([1]), {**arrays([2]), "snap": np.array([1.0])}])


@pytest.mark.parametrize("scenario", ["baseline", "reform"])
def test_recomputed_deciles_match_the_full_run(scenario):
    """Cut a saved national run into batches and join it back."""
    path = batches.RESULTS / f"arrays_{scenario}_cy2029.npz"
    if not path.exists():
        pytest.skip("needs the national runs")
    names = ("household_id", *batches.DECILE_INPUTS.values())
    with np.load(path, allow_pickle=False) as saved:
        whole = {name: saved[name] for name in names}
        decile = saved[batches.DECILE]
    whole |= {name: whole["household_id"] for name in ("spm_unit_id", "person_id")}
    cuts = np.array_split(np.arange(len(decile)), 5)
    joined = batches.join_arrays(
        [{name: values[cut] for name, values in whole.items()} for cut in cuts]
    )[batches.DECILE]
    assert len(np.unique(decile)) >= 10
    assert joined.dtype == decile.dtype
    np.testing.assert_array_equal(joined, decile)


# The model's guard --------------------------------------------------------


def test_a_batch_cannot_rank_against_the_population():
    """Ranking households inside a batch would give the wrong decile."""
    from policyengine_us import Simulation

    sim = Simulation(
        situation={
            "people": {"a": {"age": {2029: 65}}},
            "spm_units": {"s": {"members": ["a"]}},
            "tax_units": {"t": {"members": ["a"]}},
            "families": {"f": {"members": ["a"]}},
            "marital_units": {"m": {"members": ["a"]}},
            "households": {"h": {"members": ["a"], "state_code": {2029: "PA"}}},
        }
    )
    batches.guard(sim)
    assert sim.calculate("snap_max_allotment", "2029-01")[0] > 0
    with pytest.raises(ValueError, match="household_income_decile"):
        sim.calculate("household_income_decile", 2029)
