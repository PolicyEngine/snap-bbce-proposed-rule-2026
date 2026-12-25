"""The checks that stop a run on the wrong model, dataset or results."""

from __future__ import annotations

import ast
import importlib.util
import json
import shutil
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import batches  # noqa: E402
import bbce_params  # noqa: E402
import net_test_gap  # noqa: E402
import post_charts  # noqa: E402
import records  # noqa: E402
import run_config  # noqa: E402
import run_scenarios  # noqa: E402
import stamp  # noqa: E402

SOURCE = {"model": {"rev": "a"}, "packages": {}, "dataset": {"sha256": "1"}}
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
        ("person", "weekly_hours_worked_before_lsr"),
        ("person", "social_security_disability"),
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


def test_an_unknown_receipt_column_stops():
    """The model may read it, so someone must decide what the runs do with it."""
    columns = with_column("spm_unit", "receives_snap")
    for name in run_config.REPORTED_RECEIPT:
        columns["spm_unit"].add(name)
    assert run_config.check_columns(columns) == ("spm_unit", "receives_snap")
    columns["person"].add("receives_ssi")
    with pytest.raises(ValueError, match="whether to keep receives_ssi"):
        run_config.check_columns(columns)


def test_asset_limits_come_from_the_model():
    from policyengine_us import CountryTaxBenefitSystem

    limits = run_config.asset_limits(["2029-01", "2029-12"])
    assert list(limits) == ["2029-01", "2029-12"]
    parameters = CountryTaxBenefitSystem().parameters
    for month, limit in limits.items():
        now = parameters(f"{month}-01").gov.usda.snap.asset_test.limit
        assert limit == now.standard < now.elderly_disabled


@pytest.mark.skipif(not run_config.NET_TEST_GAP, reason="that step is off")
def test_the_net_test_gap_needs_its_disability_column():
    columns = with_column("spm_unit", "receives_snap")
    columns["person"].remove("meets_ssi_disability_criteria")
    with pytest.raises(ValueError, match="lacks person.meets_ssi_disability_criteria"):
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


def test_a_run_from_uncommitted_code_stops(monkeypatch):
    monkeypatch.setattr(run_config, "git", lambda *_: " M scripts/run_scenarios.py\n")
    with pytest.raises(ValueError, match="commit these changes first"):
        run_scenarios.check()


def test_unfinished_state_table_files_dont_need_a_commit(tmp_path, monkeypatch):
    """An interrupted bbce_params.py mustn't block the restart."""
    monkeypatch.setattr(run_config, "ROOT", tmp_path)
    run_config.git("init", "-q")
    for folder in ("scripts", "sources"):
        (tmp_path / folder).mkdir()
    for path in (bbce_params.RECORD, run_config.BBCE_PARAMS):
        records.temporary(tmp_path / "sources" / path.name).write_text("")
    run_config.check_committed()
    (tmp_path / "sources" / bbce_params.RECORD.name).write_text("")
    with pytest.raises(ValueError, match="sources/"):
        run_config.check_committed()
    (tmp_path / "sources" / bbce_params.RECORD.name).unlink()
    (tmp_path / "scripts" / "part-x.py").write_text("")
    with pytest.raises(ValueError, match="scripts/"):
        run_config.check_committed()


# The state table ----------------------------------------------------------


@pytest.fixture
def state_table(tmp_path, monkeypatch):
    """A copy of the state table and a function that saves it with its record."""
    table = pd.read_csv(run_config.BBCE_PARAMS)
    out = tmp_path / run_config.BBCE_PARAMS.name
    monkeypatch.setattr(run_config, "source", lambda: SOURCE)
    monkeypatch.setattr(run_config, "BBCE_PARAMS", out)
    monkeypatch.setattr(bbce_params, "RECORD", tmp_path / "record.json")

    def save(table=table, **changes):
        records.publish(
            bbce_params.RECORD,
            {**bbce_params.expected(), **changes},
            {out: lambda path: table.to_csv(path, index=False)},
        )
        return table

    return save


def test_the_state_table_reads_back(state_table):
    table = state_table()
    pd.testing.assert_frame_equal(bbce_params.read(), table)


def test_the_committed_state_table_matches_its_record():
    assert len(bbce_params.read()) == len(bbce_params.STATES)


@pytest.mark.parametrize("changes", [{"model": {"rev": "old"}}, {"code": {}}])
def test_a_state_table_from_another_model_or_script_stops(state_table, changes):
    state_table(**changes)
    with pytest.raises(ValueError, match=f"has {next(iter(changes))}"):
        bbce_params.read()


def test_an_edited_state_table_stops(state_table):
    state_table()
    out = run_config.BBCE_PARAMS
    out.write_text(out.read_text().replace("TX", "TX "))
    with pytest.raises(ValueError, match="isn't the file"):
        bbce_params.read()


def test_a_repeated_state_in_place_of_another_stops(state_table):
    """Ohio would silently count as a state without BBCE."""
    table = pd.read_csv(ROOT / "sources" / run_config.CONFIG["bbce_params"])
    table.loc[table.state == "OH"] = table.loc[table.state == "IN"].to_numpy()
    state_table(table)
    with pytest.raises(ValueError, match="one row for each state"):
        bbce_params.read()


def test_a_changed_state_rule_stops_on_reading(state_table):
    table = pd.read_csv(ROOT / "sources" / run_config.CONFIG["bbce_params"])
    table.loc[table.state == "OH", "gross_limit_share_fpg"] = "1.3"
    state_table(table)
    with pytest.raises(ValueError, match="OH gross_limit_share_fpg is '1.3'"):
        bbce_params.read()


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
    return [{"state": s, **values.get(s, {})} for s in bbce_params.STATES]


def test_required_state_rules():
    bbce_params.check_rows(rows())
    with pytest.raises(ValueError, match="LA asset_limit_usd is 'none'"):
        bbce_params.check_rows(rows(LA="none"))
    with pytest.raises(ValueError, match="OH gross_limit_share_fpg is '1.3'"):
        bbce_params.check_rows(rows(OH="1.3"))
    with pytest.raises(ValueError, match="one row for each state"):
        bbce_params.check_rows(rows()[1:])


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


def save(name, text="", **changes):
    """Save a step's files the way its script does, with changes to its record."""
    step = run_config.STEPS[name]
    details = {**step.details, **run_config.start(name), **changes}
    files = {f: lambda path, f=f: path.write_text(f + text) for f in step.files}
    run_config.publish(name, details, files)


@pytest.fixture
def results(tmp_path, monkeypatch):
    """A complete made-up results folder."""
    monkeypatch.setattr(run_config, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(run_config, "source", lambda: SOURCE)
    monkeypatch.setattr(run_config, "git", lambda *_: "")
    monkeypatch.setattr(bbce_params, "read", lambda: None)
    for name in run_config.STEPS:
        save(name)
    return tmp_path / "results"


def test_a_complete_set_is_listed(results):
    stamp.main()
    out = json.loads((results / stamp.PROVENANCE).read_text())
    assert set(out["records"]) == set(run_config.STEPS)
    assert out["model"] == SOURCE["model"]
    stamp.main()  # PROVENANCE.json itself is expected on the next run.


def test_a_killed_stamp_can_run_again(results):
    (results / f"part-{stamp.PROVENANCE}").write_text("{")
    stamp.main()
    assert not list(results.glob("part-*"))


@pytest.mark.parametrize("name", run_config.STEPS)
def test_a_missing_record_stops(results, name):
    (results / name).unlink()
    with pytest.raises(ValueError, match=f"{name} is missing"):
        stamp.collect()


@pytest.mark.parametrize(
    "file", [f for step in run_config.STEPS.values() for f in step.files]
)
def test_every_file_must_be_the_recorded_one(results, file):
    (results / file).write_text("edited")
    with pytest.raises(ValueError, match=f"{file} isn't the file"):
        stamp.collect()
    (results / file).unlink()
    with pytest.raises(ValueError, match=f"{file} isn't the file"):
        stamp.collect()


def test_one_steps_record_cant_stand_in_for_another(results):
    """The charts are gone, and their record is a copy of a valid one."""
    (results / "post_charts.json").unlink()
    copy = (results / run_config.HOUSEHOLDS).read_text()
    (results / run_config.CHARTS).write_text(copy)
    with pytest.raises(ValueError, match=r"record_post_charts.json describes \["):
        stamp.collect()


def test_a_step_must_save_all_its_files(results):
    with pytest.raises(ValueError, match="must describe"):
        run_config.publish(run_config.SUMMARY, {}, {"summary.json": print})


@pytest.mark.parametrize("name", [run_config.SUMMARY, run_config.CHARTS])
def test_a_record_without_its_inputs_stops(results, name):
    record = json.loads((results / name).read_text())
    del record["inputs"]
    (results / name).write_text(json.dumps(record))
    with pytest.raises(ValueError, match=f"{name} was made from other versions"):
        run_config.load(name)


def test_a_result_made_from_replaced_files_stops(results):
    """The rerun is valid by itself, but the tables were made before it."""
    save("run_reform_cy2029.json", "rerun")
    message = "record_summarize.json was made .*results/arrays_reform_cy2029.npz"
    with pytest.raises(ValueError, match=message):
        stamp.collect()
    save(run_config.HOUSEHOLDS, "rerun")
    save(run_config.SUMMARY)
    with pytest.raises(ValueError, match="record_post_charts.json was made from"):
        run_config.load(run_config.CHARTS)


def test_charts_arent_drawn_from_an_outdated_summary(results):
    before = (results / "post_charts.json").read_bytes()
    save("run_reform_cy2029.json", "rerun")
    with pytest.raises(ValueError, match="record_summarize.json was made from"):
        post_charts.main()
    assert (results / "post_charts.json").read_bytes() == before


def test_changed_sources_stop(results, tmp_path, monkeypatch):
    other = tmp_path / "usda_inputs.json"
    other.write_text("{}")
    step = run_config.STEPS[run_config.SUMMARY]
    sources = [other if p == run_config.USDA_INPUTS else p for p in step.sources]
    changed = replace(step, sources=tuple(sources))
    monkeypatch.setitem(run_config.STEPS, run_config.SUMMARY, changed)
    with pytest.raises(ValueError, match="other versions of sources/usda_inputs.json$"):
        run_config.load(run_config.SUMMARY)


def test_results_from_an_older_model_stop(results):
    save(run_config.HOUSEHOLDS, model={"rev": "old"})
    with pytest.raises(ValueError, match="record_households.json has model"):
        stamp.collect()


def test_a_mislabeled_run_stops(results):
    save("run_reform_cy2029.json", **run_config.scenario("reform", "fy2028"))
    with pytest.raises(ValueError, match="run_reform_cy2029.json has part"):
        stamp.collect()


@pytest.mark.parametrize("name", run_config.STEPS)
def test_results_from_an_older_script_stop(results, name):
    code = run_config.code(*run_config.STEPS[name].scripts)
    for script in code:
        save(name, code={**code, script: "older"})
        with pytest.raises(ValueError, match=f"{name} came from another version"):
            run_config.load(name)
    save(name, code={})
    with pytest.raises(ValueError, match=f"{name} came from another version"):
        run_config.load(name)


def test_a_joined_run_also_depends_on_the_join(results):
    name = "run_reform_cy2029.json"
    save(name, batches=2)
    with pytest.raises(ValueError, match="another version of its scripts"):
        run_config.load(name)
    save(name, batches=2, code=run_config.code("run_scenarios.py", "batches.py"))
    run_config.load(name)


# Imports that a step's code hashes leave out, because they only save, check or
# split data: a change to them can't change a value the step computes.
CHECKS_ONLY = {"records.py", "batches.py"}


@pytest.mark.parametrize("name", run_config.STEPS)
def test_a_steps_code_covers_the_scripts_it_imports(name):
    code = run_config.code(*run_config.STEPS[name].scripts)
    assert "run_config.py" in code
    for script in run_config.STEPS[name].scripts:
        tree = ast.parse((ROOT / "scripts" / script).read_text())
        imports = {
            a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names
        }
        imports |= {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        local = {f"{m}.py" for m in imports if (ROOT / "scripts" / f"{m}.py").exists()}
        assert local - CHECKS_ONLY <= set(code)


def test_a_bad_state_table_cant_be_stamped(results, monkeypatch):
    def bad():
        raise ValueError("the state table is wrong")

    monkeypatch.setattr(bbce_params, "read", bad)
    with pytest.raises(ValueError, match="state table is wrong"):
        stamp.main()


def test_uncommitted_code_cant_be_stamped(results, monkeypatch):
    monkeypatch.setattr(run_config, "git", lambda *_: " M scripts/summarize.py\n")
    with pytest.raises(ValueError, match="commit these changes first"):
        stamp.main()


def test_a_summary_that_left_outputs_out_cant_be_stamped(results):
    save(run_config.SUMMARY, unavailable_outputs={})
    save(run_config.CHARTS)
    stamp.collect()
    missing = {"household_types_fy2029": ["age_2028"]}
    save(run_config.SUMMARY, unavailable_outputs=missing)
    save(run_config.CHARTS)
    with pytest.raises(ValueError, match="summary lacks household_types_fy2029"):
        stamp.collect()


@pytest.mark.parametrize("source", [run_config.NET_PRACTICE, run_config.USDA_LIMITS])
def test_a_new_list_of_states_needs_only_a_new_summary(
    results, tmp_path, monkeypatch, source
):
    """Changing either list mustn't call for another set of national runs."""
    other = tmp_path / source.name
    other.write_text('{"states": {}}')
    step = run_config.STEPS[run_config.SUMMARY]
    sources = [other if p == source else p for p in step.sources]
    changed = replace(step, sources=tuple(sources))
    monkeypatch.setitem(run_config.STEPS, run_config.SUMMARY, changed)
    for name in run_config.RUNS:
        run_config.load(name)
    with pytest.raises(ValueError, match=f"versions of sources/{source.name}$"):
        run_config.load(run_config.SUMMARY)


def test_an_interrupted_runs_file_is_named(results):
    (results / "part-arrays_reform_fy2028.npz").write_text("")
    with pytest.raises(ValueError, match="part-arrays.* left by an interrupted run"):
        stamp.collect()


def test_only_a_good_whole_run_counts_as_finished(results):
    assert batches.finished("reform", "cy2029", None)
    save("run_reform_cy2029.json", code={})
    assert not batches.finished("reform", "cy2029", None)
    save("run_reform_cy2029.json")
    (results / "arrays_reform_cy2029.npz").unlink()
    assert not batches.finished("reform", "cy2029", None)


def test_a_joined_run_doesnt_count_as_a_whole_run(results):
    """It has the same values in another order, so the four runs wouldn't line up."""
    name = "run_reform_cy2029.json"
    save(name, batches=2, code=run_config.code("run_scenarios.py", "batches.py"))
    run_config.load(name)
    assert not batches.finished("reform", "cy2029", None)


def test_a_file_no_step_writes_stops(results):
    (results / "old_table.csv").write_text("")
    with pytest.raises(ValueError, match="no step writes old_table.csv"):
        stamp.collect()


@pytest.mark.parametrize(
    ("release", "applies"), [("2.171.3", True), ("2.238.11", False)]
)
def test_the_net_test_gap_applies_to_one_release(tmp_path, release, applies):
    """On a later release, the whole sequence must finish without that step."""
    config = json.loads((ROOT / "sources" / "run_config.json").read_text())
    config["policyengine_us"]["release"] = release
    (tmp_path / "sources").mkdir()
    (tmp_path / "sources" / "run_config.json").write_text(json.dumps(config))
    shutil.copytree(ROOT / "scripts", tmp_path / "scripts")
    path = tmp_path / "scripts" / "run_config.py"
    spec = importlib.util.spec_from_file_location("other_run_config", path)
    other = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = other
    try:
        spec.loader.exec_module(other)
    finally:
        del sys.modules[spec.name]
    assert (other.GAP in other.STEPS) is applies
    columns = other.REQUIRED_COLUMNS["person"]
    assert "social_security_disability" in columns
    assert ("meets_ssi_disability_criteria" in columns) is applies


@pytest.fixture
def later_release(monkeypatch):
    """The steps of a release that has the corrected net income tests."""
    steps = {k: v for k, v in run_config.STEPS.items() if k != run_config.GAP}
    monkeypatch.setattr(run_config, "NET_TEST_GAP", False)
    monkeypatch.setattr(run_config, "STEPS", steps)


def test_a_later_release_finishes_without_the_gap_step(later_release, results):
    before = {path.name for path in results.iterdir()}
    net_test_gap.main()
    assert {path.name for path in results.iterdir()} == before
    stamp.main()


def test_an_earlier_releases_gap_results_stop_a_later_stamp(later_release, results):
    old = results / "net_test_gap.json"
    old.write_text("old")
    net_test_gap.main()
    assert old.read_text() == "old"
    with pytest.raises(ValueError, match="no step writes net_test_gap.json"):
        stamp.main()
