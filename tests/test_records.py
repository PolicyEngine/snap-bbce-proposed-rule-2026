"""Records must describe exactly the files beside them."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import records  # noqa: E402


def text(value):
    return lambda path: path.write_text(value)


def save(folder, value="new", model="a"):
    records.publish(folder / "run.json", {"model": model}, {folder / "x": text(value)})


def read(folder, expected=None, files=("x",), **kwargs):
    return records.read(folder / "run.json", expected or {}, files, **kwargs)


def test_a_finished_run_reads_back(tmp_path):
    save(tmp_path / "results")
    assert list(read(tmp_path / "results", {"model": "a"})["files"]) == ["x"]
    assert {p.name for p in (tmp_path / "results").iterdir()} == {"x", "run.json"}


def test_numpy_files_keep_their_name(tmp_path):
    arrays = tmp_path / "arrays.npz"
    records.publish(
        tmp_path / "run.json", {}, {arrays: lambda p: np.savez_compressed(p, a=[1])}
    )
    assert np.load(arrays)["a"].tolist() == [1]
    read(tmp_path, files=["arrays.npz"])


def test_details_filled_in_by_the_saves_are_recorded(tmp_path):
    seen = {}

    def fill(path):
        seen["rows"] = 3
        path.write_text("x")

    records.publish(tmp_path / "run.json", {"seen": seen}, {tmp_path / "x": fill})
    assert read(tmp_path)["seen"] == {"rows": 3}


@pytest.mark.parametrize("fails", ["first file", "second file", "record"])
def test_a_failed_rerun_keeps_the_finished_run(tmp_path, monkeypatch, fails):
    """A full disk must not cost the results that were already there."""

    def full(*_, **__):
        raise OSError("no space left on device")

    old = {tmp_path / "x": text("old"), tmp_path / "y": text("old")}
    records.publish(tmp_path / "run.json", {}, old)
    new = {tmp_path / "x": text("new"), tmp_path / "y": text("new")}
    if fails == "first file":
        new[tmp_path / "x"] = full
    elif fails == "second file":
        new[tmp_path / "y"] = full
    else:
        monkeypatch.setattr(records.json, "dumps", full)
    with pytest.raises(OSError, match="no space"):
        records.publish(tmp_path / "run.json", {}, new)
    monkeypatch.undo()
    read(tmp_path, files=["x", "y"])
    assert (tmp_path / "y").read_text() == "old"
    assert not list(tmp_path.glob("part-*"))


@pytest.mark.parametrize("moves", [0, 1, 2])
def test_a_rerun_cut_short_while_moving_never_mixes(tmp_path, monkeypatch, moves):
    """What reads back is the old run or nothing."""
    names = ("x", "y")
    files = lambda value: {tmp_path / n: text(value) for n in names}  # noqa: E731
    records.publish(tmp_path / "run.json", {}, files("old"))
    real, done = records.os.replace, []

    def stop(*args):
        if len(done) == moves:
            raise KeyboardInterrupt
        done.append(real(*args))

    monkeypatch.setattr(records.os, "replace", stop)
    with pytest.raises(KeyboardInterrupt):
        records.publish(tmp_path / "run.json", {}, files("new"))
    if moves == 0:
        read(tmp_path, files=names)
    else:
        with pytest.raises(ValueError, match="isn't the file"):
            read(tmp_path, files=names)


def test_a_missing_record_is_refused(tmp_path):
    with pytest.raises(ValueError, match="didn't finish"):
        read(tmp_path)


def test_a_file_from_another_run_is_refused(tmp_path):
    save(tmp_path)
    (tmp_path / "x").write_text("other")
    with pytest.raises(ValueError, match="x isn't the file"):
        read(tmp_path)
    (tmp_path / "x").unlink()
    with pytest.raises(ValueError, match="x isn't the file"):
        read(tmp_path)


@pytest.mark.parametrize("named", [(), ("copy",), ("x", "copy")])
def test_a_record_must_name_the_files_its_reader_opens(tmp_path, named):
    """A record that vouches for a copy says nothing about the real file."""
    save(tmp_path)
    (tmp_path / "copy").write_text("new")
    record = json.loads((tmp_path / "run.json").read_text())
    record["files"] = {n: records.sha256(tmp_path / n) for n in named}
    (tmp_path / "run.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="run.json describes"):
        read(tmp_path)
    del record["files"]
    (tmp_path / "run.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="run.json describes"):
        read(tmp_path)


def test_only_the_named_files_are_hashed(tmp_path):
    files = {tmp_path / n: text("1") for n in ("x", "y")}
    records.publish(tmp_path / "run.json", {}, files)
    (tmp_path / "y").write_text("2")
    read(tmp_path, files=["x", "y"], check=["x"])
    with pytest.raises(ValueError, match="y isn't the file"):
        read(tmp_path, files=["x", "y"], check=["y"])


def test_a_record_from_another_model_is_refused(tmp_path):
    save(tmp_path, model="b")
    with pytest.raises(ValueError, match="has model 'b', not 'a'"):
        read(tmp_path, {"model": "a"})
    with pytest.raises(ValueError, match="has part None"):
        read(tmp_path, {"part": "fy2028"})


def test_files_stay_beside_their_record(tmp_path):
    with pytest.raises(ValueError, match="isn't in its record's folder"):
        records.publish(tmp_path / "run.json", {}, {tmp_path / "a" / "x": print})
