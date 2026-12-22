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


def save(folder, text="new", model="a"):
    files = {folder / "x.csv": lambda path: path.write_text(text)}
    records.publish(folder / "run.json", {"model": model}, files)


def test_a_finished_run_reads_back(tmp_path):
    save(tmp_path / "results")
    record = records.read(tmp_path / "results" / "run.json", {"model": "a"})
    assert list(record["files"]) == ["x.csv"]
    assert {p.name for p in (tmp_path / "results").iterdir()} == {"x.csv", "run.json"}


def test_numpy_files_keep_their_name(tmp_path):
    arrays = tmp_path / "arrays.npz"
    records.publish(
        tmp_path / "run.json", {}, {arrays: lambda p: np.savez_compressed(p, a=[1])}
    )
    assert np.load(arrays)["a"].tolist() == [1]
    records.read(tmp_path / "run.json", {})


@pytest.mark.parametrize("fails", ["saving", "after saving", "recording"])
def test_an_interrupted_rerun_leaves_no_record(tmp_path, monkeypatch, fails):
    """The old record must go before any new file lands."""
    save(tmp_path, "old")

    def stop(*_, **__):
        raise KeyboardInterrupt

    files = {tmp_path / "x.csv": lambda path: path.write_text("new")}
    if fails == "saving":
        files = {tmp_path / "x.csv": stop}
    elif fails == "after saving":
        files[tmp_path / "y.csv"] = stop
    else:
        monkeypatch.setattr(records.json, "dumps", stop)
    with pytest.raises(KeyboardInterrupt):
        records.publish(tmp_path / "run.json", {"model": "a"}, files)
    monkeypatch.undo()
    with pytest.raises(ValueError, match="didn't finish"):
        records.read(tmp_path / "run.json", {"model": "a"})
    assert not list(tmp_path.glob("part-*"))


def test_a_file_from_another_run_is_refused(tmp_path):
    save(tmp_path)
    (tmp_path / "x.csv").write_text("other")
    with pytest.raises(ValueError, match="x.csv isn't the file"):
        records.read(tmp_path / "run.json", {"model": "a"})
    (tmp_path / "x.csv").unlink()
    with pytest.raises(ValueError, match="x.csv isn't the file"):
        records.read(tmp_path / "run.json", {"model": "a"})


def test_only_the_named_files_are_checked(tmp_path):
    files = {tmp_path / n: lambda path: path.write_text("1") for n in ("x", "y")}
    records.publish(tmp_path / "run.json", {}, files)
    (tmp_path / "y").write_text("2")
    records.read(tmp_path / "run.json", {}, files=["x"])
    for name in ("y", "z"):
        with pytest.raises(ValueError, match=f"{name} isn't the file"):
            records.read(tmp_path / "run.json", {}, files=[name])


def test_a_record_from_another_model_is_refused(tmp_path):
    save(tmp_path, model="b")
    with pytest.raises(ValueError, match="has model 'b', not 'a'"):
        records.read(tmp_path / "run.json", {"model": "a"})
    with pytest.raises(ValueError, match="has part None"):
        records.read(tmp_path / "run.json", {"part": "fy2028"})


def test_a_record_without_hashes_is_refused(tmp_path):
    """Runs saved before records held hashes can't be checked."""
    (tmp_path / "run.json").write_text(json.dumps({"model": "a"}))
    with pytest.raises(ValueError, match="doesn't say which files"):
        records.read(tmp_path / "run.json", {"model": "a"})


def test_files_stay_beside_their_record(tmp_path):
    with pytest.raises(ValueError, match="isn't in its record's folder"):
        records.publish(tmp_path / "run.json", {}, {tmp_path / "a" / "x": print})
