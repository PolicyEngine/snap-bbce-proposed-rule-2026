"""The checks that stop a run on the wrong model, dataset or results."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import bbce_params  # noqa: E402
import records  # noqa: E402
import run_config  # noqa: E402
import stamp  # noqa: E402

COLUMNS = {table: set(names) for table, names in run_config.REQUIRED_COLUMNS.items()}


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


@pytest.mark.parametrize(
    ("table", "column"),
    [
        ("spm_unit", "takes_up_snap_if_eligible"),
        ("person", "age"),
        ("person", "person_household_id"),
        ("person", "person_marital_unit_id"),
        ("household", "household_weight"),
        ("family", "family_id"),
    ],
)
def test_dataset_without_a_needed_column_stops(table, column):
    columns = with_column("spm_unit", "receives_snap")
    columns[table].remove(column)
    with pytest.raises(ValueError, match=f"lacks {table}.{column}"):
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
    (package / "__pycache__").mkdir()
    (package / "__pycache__" / "a.pyc").write_bytes(b"skipped")
    (package / "data").mkdir()
    (package / "data" / "county.csv.gz").write_bytes(b"hello\n")
    # `echo hello | git hash-object --stdin`
    blob = "ce013625030ba8dba906f756967f9e9ca394464a"
    assert run_config.installed_blobs(tmp_path) == {
        "policyengine_us/a.yaml": blob,
        "policyengine_us/data/county.csv.gz": blob,
    }


def test_a_county_file_in_the_working_directory_stops(tmp_path, monkeypatch):
    """The model would read it instead of its own."""
    from policyengine_us.tools.geography import county_helpers as model

    assert (
        model.DATA_FOLDER / model.COUNTY_FIPS_DATASET_FILENAME
        == run_config.COUNTY_OVERRIDE
    )
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir()
    (tmp_path / run_config.COUNTY_OVERRIDE).write_bytes(b"")
    with pytest.raises(ValueError, match="would replace the model's own"):
        run_config.check_model()


def test_another_copy_of_the_model_stops(tmp_path, monkeypatch):
    package = tmp_path / "policyengine_us"
    package.mkdir()
    (package / "__init__.py").write_text("")
    spec = SimpleNamespace(origin=str(package / "__init__.py"))
    monkeypatch.setattr(run_config.importlib.util, "find_spec", lambda _: spec)
    with pytest.raises(ValueError, match="Python imports policyengine_us from"):
        run_config.check_model()


def test_state_table_must_come_from_the_configured_model(tmp_path, monkeypatch):
    assert len(run_config.bbce_params()) == len(bbce_params.STATES)
    config = {"policyengine_us": {"rev": "0" * 40}}
    monkeypatch.setattr(run_config, "CONFIG", config)
    with pytest.raises(ValueError, match="isn't from policyengine-us 00000000000"):
        run_config.bbce_params()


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


INF = float("inf")


@pytest.mark.parametrize(
    ("gross", "hheod", "required"),
    [(1.3, 2, True), (-INF, -INF, True), (-INF, None, True), (None, None, False)],
)
def test_clear_state_limits_pass(gross, hheod, required):
    bbce_params.check_limits("IN", gross, hheod, required)


@pytest.mark.parametrize(
    ("gross", "hheod", "required", "message"),
    [
        (None, None, True, "no BBCE gross limit for IN"),
        (-INF, 2, True, "keeps an HHEOD limit"),
        (None, 2, False, "keeps an HHEOD limit"),
    ],
)
def test_unclear_state_limits_stop(gross, hheod, required, message):
    with pytest.raises(ValueError, match=message):
        bbce_params.check_limits("IN", gross, hheod, required)


# The finished set of results ----------------------------------------------

SOURCE = {"model": {"rev": "a"}, "packages": {}, "dataset": {"sha256": "1"}}
CLEAN = {"commit": "c", "uncommitted": []}


def save(folder, name, details=None, **changes):
    record = f"run_{name}.json" if details else f"record_{name}.json"
    details = {**SOURCE, "analysis": CLEAN, **(details or {}), **changes}
    file = folder / f"{name}.csv"
    records.publish(folder / record, details, {file: lambda p: p.write_text(name)})
    return {f"results/{file.name}": records.sha256(file)}


@pytest.fixture
def results(tmp_path, monkeypatch):
    """A complete made-up results folder."""
    folder = tmp_path / "results"
    monkeypatch.setattr(run_config, "RESULTS", folder)
    monkeypatch.setattr(stamp, "RESULTS", folder)
    monkeypatch.setattr(stamp, "ROOT", tmp_path)
    monkeypatch.setattr(run_config, "source", lambda: SOURCE)
    monkeypatch.setattr(run_config, "git", lambda *_: "")
    runs = {}
    for scenario in run_config.REFORMS:
        for part in run_config.PARTS:
            details = run_config.scenario(scenario, part)
            runs |= save(folder, f"{scenario}_{part}", details)
    save(folder, "households")
    tables = save(folder, "summarize", inputs=runs)
    save(folder, "post_charts", inputs=tables)
    save(folder, "net_test_gap", inputs=runs)
    return folder


def test_a_complete_set_is_listed(results):
    stamp.main()
    out = json.loads((results / stamp.PROVENANCE).read_text())
    assert len(out["records"]) == 8
    assert out["model"] == SOURCE["model"]
    stamp.collect()  # PROVENANCE.json itself is expected on the next run.


@pytest.mark.parametrize("name", ["run_reform_fy2028", "record_households"])
def test_a_missing_record_stops(results, name):
    (results / f"{name}.json").unlink()
    with pytest.raises(ValueError, match=f"{name}.json is missing"):
        stamp.collect()


def test_examples_from_an_older_model_stop(results):
    save(results, "households", model={"rev": "old"})
    with pytest.raises(ValueError, match="record_households.json has model"):
        stamp.collect()


def test_a_summary_of_replaced_runs_stops(results):
    """The rerun is valid by itself, but the summary was made before it."""
    details = run_config.scenario("reform", "cy2029")
    file = results / "reform_cy2029.csv"
    records.publish(
        results / "run_reform_cy2029.json",
        {**SOURCE, "analysis": CLEAN, **details},
        {file: lambda path: path.write_text("rerun")},
    )
    with pytest.raises(ValueError, match="reform_cy2029.csv changed after .*summarize"):
        stamp.collect()


def test_a_mislabeled_run_stops(results):
    save(results, "reform_cy2029", run_config.scenario("reform", "fy2028"))
    with pytest.raises(ValueError, match="run_reform_cy2029.json has part"):
        stamp.collect()


@pytest.mark.parametrize("field", ["analysis", "batch_analysis"])
def test_results_from_uncommitted_code_stop(results, field):
    dirty = {"commit": "c", "uncommitted": [" M scripts/summarize.py"]}
    save(results, "households", **{field: dirty if field == "analysis" else [dirty]})
    with pytest.raises(ValueError, match="uncommitted changes"):
        stamp.collect()


def test_a_file_no_script_recorded_stops(results):
    (results / "old_table.csv").write_text("")
    with pytest.raises(ValueError, match="no record names old_table.csv"):
        stamp.collect()
