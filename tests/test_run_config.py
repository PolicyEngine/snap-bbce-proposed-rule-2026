"""The checks that stop a run on the wrong model, dataset or results."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import bbce_params  # noqa: E402
import run_config  # noqa: E402
import stamp  # noqa: E402

COLUMNS = {
    "person": {"person_id", "person_spm_unit_id"},
    "spm_unit": {"spm_unit_id", "takes_up_snap_if_eligible"},
}


def with_column(table, column):
    return {t: c | ({column} if t == table else set()) for t, c in COLUMNS.items()}


@pytest.mark.parametrize(
    "source", [("spm_unit", "receives_snap"), ("person", "SPM_SNAPSUB")]
)
def test_reported_snap_comes_from_either_column(source):
    assert run_config.check_columns(with_column(*source)) == source


def test_dataset_without_reported_snap_stops():
    with pytest.raises(ValueError, match="no reported SNAP column"):
        run_config.check_columns(COLUMNS)


def test_dataset_without_take_up_stops():
    columns = with_column("spm_unit", "receives_snap")
    columns["spm_unit"].remove("takes_up_snap_if_eligible")
    with pytest.raises(ValueError, match="spm_unit.takes_up_snap_if_eligible"):
        run_config.check_columns(columns)


def test_model_differences_finds_changed_missing_and_extra_files():
    want = {"same.py": "1", "changed.yaml": "1", "missing.py": "1"}
    have = {"same.py": "1", "changed.yaml": "2", "extra.py": "1"}
    differences = run_config.model_differences(want, have)
    assert differences == ["changed.yaml", "extra.py", "missing.py"]


def test_installed_blob_ids_match_git(tmp_path):
    package = tmp_path / "policyengine_us"
    (package / "tests").mkdir(parents=True)
    (package / "a.yaml").write_bytes(b"hello\n")
    (package / "tests" / "b.py").write_bytes(b"skipped")
    (package / "c.txt").write_bytes(b"skipped")
    # `echo hello | git hash-object --stdin`
    assert run_config.installed_blobs(tmp_path) == {
        "policyengine_us/a.yaml": "ce013625030ba8dba906f756967f9e9ca394464a"
    }


@pytest.mark.parametrize(
    ("params", "expected"),
    [
        (SimpleNamespace(uses_snap_asset_limit={"LA": True}), True),
        (SimpleNamespace(la=SimpleNamespace(uses_snap_asset_limit=True)), True),
        (SimpleNamespace(la=SimpleNamespace(uses_snap_asset_limit=False)), False),
        (SimpleNamespace(), False),
    ],
)
def test_louisiana_asset_rule_is_read_from_either_place(params, expected):
    assert bbce_params.uses_snap_asset_limit(params, "LA") is expected
    assert bbce_params.uses_snap_asset_limit(params, "TX") is False


def rows(**changes):
    values = {
        "IN": {"has_bbce_2029_07_01": False},
        "LA": {"asset_limit_usd": "SNAP limits"},
        "OH": {"gross_limit_share_fpg": "2"},
    }
    for state, value in changes.items():
        values[state] = dict.fromkeys(values[state], value)
    return [{"state": s, **v} for s, v in values.items()]


def test_required_state_rules():
    bbce_params.check_required(rows())
    with pytest.raises(ValueError, match="LA asset_limit_usd is 'none'"):
        bbce_params.check_required(rows(LA="none"))
    with pytest.raises(ValueError, match="OH gross_limit_share_fpg is '1.3'"):
        bbce_params.check_required(rows(OH="1.3"))


def test_runs_must_share_one_model_and_dataset():
    run = {"model": {"rev": "a"}, "packages": {}, "dataset": {"sha256": "1"}, "x": 1}
    assert "x" not in stamp.shared_stamp([run, {**run, "x": 2}])
    with pytest.raises(ValueError, match="don't share"):
        stamp.shared_stamp([run, {**run, "model": {"rev": "b"}}])
