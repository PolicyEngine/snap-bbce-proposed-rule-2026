"""Run current law and USDA's proposed rule on PolicyEngine's certified US data.

Each scenario runs through policyengine.py's managed microsimulation in two
parts, one process each, so no process holds two simulated years at once (one
process holding 2028 and 2029 passed the machine's 20 GB per-run ceiling):

- ``fy2028``: October to December 2028, the first three months of fiscal 2029;
- ``cy2029``: the twelve months of 2029 and the annual 2029 outcomes.

Each part saves ``results/arrays_<scenario>_<part>.npz``, then a record of what
produced it, ``results/run_<scenario>_<part>.json``. Run them under the
machine's heavy-run lock:

    heavy_run.sh bbce-baseline-fy2028 .venv/bin/python -I scripts/run_scenarios.py baseline fy2028
    heavy_run.sh bbce-baseline-cy2029 .venv/bin/python -I scripts/run_scenarios.py baseline cy2029
    heavy_run.sh bbce-reform-fy2028   .venv/bin/python -I scripts/run_scenarios.py reform fy2028
    heavy_run.sh bbce-reform-cy2029   .venv/bin/python -I scripts/run_scenarios.py reform cy2029

The reform removes the non-cash TANF route (broad-based categorical
eligibility) from SNAP's list of categorical eligibility programs,
``gov.usda.snap.categorical_eligibility``, leaving SSI and TANF cash. The
baseline formula for ``meets_snap_categorical_eligibility`` reads that list
directly, so this parametric change is the whole reform.

Every scenario leaves out the survey's own SNAP receipt answer (``receives_snap``).
Other programs read it, and the reform can't change it.

``baseline_all_heating`` and ``reform_all_heating`` are the same two policies with a
heating or cooling cost for every SPM unit (see ``run_config.ENDS``). Run both for
both parts too. ``utility_ends.py`` compares them with the first two.

If ``batches.py count`` prints more than 1, run ``batches.py split``, then each of
the eight with every batch number (``baseline fy2028 1``), then ``batches.py join``.

A run that already has a good result does nothing, so after an interruption repeat
the same commands. To force a run again, delete its record first.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import batches  # noqa: E402
import records  # noqa: E402
import run_config  # noqa: E402
from run_config import PARTS, REFORMS, SCENARIOS, YEAR  # noqa: E402

# Federal SNAP tests do not depend on the categorical eligibility list, so
# they are saved from the baseline run only.
TEST_VARIABLES = [
    "meets_snap_gross_income_test",
    "meets_snap_net_income_test",
    "meets_snap_asset_test",
]
# What the asset test counts. Older releases test the annual snap_assets instead.
COUNTABLE_RESOURCES = "snap_countable_resources"

BASELINE, BOTH = ("baseline",), tuple(REFORMS)
# What the summary needs to describe the units that lose SNAP and what else they
# lose. Each variable has the entity it must describe and the policies whose runs save
# it: both only where the proposal can change it. A run can't recover these later.
# In each part's year:
ANNUAL_DETAILS = {
    "age": ("person", BASELINE),
    # SNAP counts a member as disabled from this, unless it excludes the member.
    "is_usda_disabled": ("person", BASELINE),
    "weekly_hours_worked_before_lsr": ("person", BASELINE),
    "earned_income": ("person", BASELINE),
    "is_in_k12_school": ("person", BASELINE),
    "school_meal_fpg_ratio": ("spm_unit", BASELINE),
    "takes_up_school_meals_if_eligible": ("spm_unit", BASELINE),
    # SNAP receipt can meet Medicaid's work requirement.
    "medicaid_enrolled": ("person", BOTH),
}
# In 2029 only, beside the annual value of school meals. A child's own tier can be
# free when the unit's isn't, such as for a child in foster care.
MEAL_TIERS = {
    "school_meal_lunch_tier": ("spm_unit", BOTH),
    "school_meal_breakfast_tier": ("spm_unit", BOTH),
    "school_meal_child_lunch_tier": ("person", BOTH),
    "school_meal_child_breakfast_tier": ("person", BOTH),
}
# In each month:
MONTHLY_DETAILS = {
    "is_snap_excluded_member": ("person", BASELINE),
    "snap_earned_income": ("spm_unit", BASELINE),
    "wic": ("person", BOTH),
}


def log(message: str) -> None:
    import resource

    # ru_maxrss is in bytes on macOS.
    peak_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9
    print(
        f"[{time.strftime('%H:%M:%S')}] {message} (peak RSS {peak_gb:.1f} GB)",
        file=sys.stderr,
        flush=True,
    )


def values(sim, variable: str, period) -> np.ndarray:
    return np.asarray(sim.calculate(variable, period).values)


def annual(sim, variable: str, year: int) -> np.ndarray:
    """Annual total of a monthly variable."""
    return (
        np.asarray(sim.calculate_add(variable, year).values)
        if hasattr(sim, "calculate_add")
        else np.asarray(sim.calc(variable, period=year).values)
    )


def simulations(sim) -> list:
    """A simulation and any others it holds, such as its copy of current law."""
    return [sim, *(s for b in sim.branches.values() for s in simulations(b))]


def drop_inputs(sim) -> None:
    """Remove the inputs the runs leave out (see ``run_config.REPORTED_RECEIPT``).

    Call it before anything is calculated: a reform run copies its inputs to its
    copy of current law when a formula, or ``batches.guard``, first needs one.
    """
    for simulation in simulations(sim):
        for name in run_config.DROPPED_INPUTS:
            simulation.delete_arrays(name)


def check_dropped(sim, months: list[str]) -> None:
    """Stop if a dropped input is still set in any month, in either system."""
    for simulation in simulations(sim):
        for name in run_config.DROPPED_INPUTS:
            for month in months:
                if np.asarray(simulation.calculate(name, month)).any():
                    raise ValueError(f"{name} is still set in {month}")


def set_inputs(sim, scenario: str, year: int) -> None:
    """Give every SPM unit the inputs that the scenario sets, in the run's year.

    Call it before anything is calculated, for the reason ``drop_inputs`` gives.
    """
    for name, value in SCENARIOS[scenario].set_inputs.items():
        for simulation in simulations(sim):
            units = simulation.populations["spm_unit"].count
            simulation.set_input(name, year, np.full(units, value))


def check_set(sim, scenario: str, year: int) -> None:
    """Stop if a unit doesn't have an input that the scenario sets, in either
    system."""
    for name, value in SCENARIOS[scenario].set_inputs.items():
        for simulation in simulations(sim):
            if (np.asarray(simulation.calculate(name, year)) != value).any():
                raise ValueError(f"{name} isn't {value} for every unit in {year}")


def reported_snap_by_spm_unit(spm_unit_ids: np.ndarray) -> np.ndarray:
    """Whether each SPM unit reported SNAP in the CPS."""
    import pandas as pd

    table, column = run_config.check_columns(run_config.dataset_columns())
    ids = "spm_unit_id" if table == "spm_unit" else "person_spm_unit_id"
    with pd.HDFStore(run_config.DATASET, mode="r") as store:
        rows = store.select(table, columns=[ids, column])
    reported = rows.groupby(ids)[column].max() > 0
    missing = ~pd.Index(spm_unit_ids).isin(reported.index)
    if missing.any():
        raise ValueError(f"{missing.sum()} SPM units missing from the dataset")
    return reported.reindex(spm_unit_ids).to_numpy(dtype=bool)


def check_variables(variables: dict) -> None:
    """Stop unless the installed model has every variable that the runs set, or save
    about SNAP units, for the entity and period they expect."""
    expected = {
        **{name: ("spm_unit", "month") for name in TEST_VARIABLES},
        **{
            name: ("spm_unit", "year")
            for scenario in SCENARIOS.values()
            for name in scenario.set_inputs
        },
        **{name: (entity, "month") for name, (entity, _) in MONTHLY_DETAILS.items()},
        **{
            name: (entity, "year")
            for name, (entity, _) in {**ANNUAL_DETAILS, **MEAL_TIERS}.items()
        },
    }
    if missing := sorted(expected.keys() - variables.keys()):
        raise ValueError(f"the installed policyengine-us lacks {', '.join(missing)}")
    wrong = [
        f"{name} is by {have[0]} and {have[1]}, not {want[0]} and {want[1]}"
        for name, want in expected.items()
        if (have := (variables[name].entity.key, variables[name].definition_period))
        != want
    ]
    if wrong:
        raise ValueError(f"in the installed policyengine-us, {'; '.join(wrong)}")


def details(scenario: str, part: str) -> dict[str, tuple[str, str, int | str]]:
    """The arrays a run saves about SNAP units: each one's variable, entity and
    period, by array name."""
    year, months = PARTS[part]["year"], PARTS[part]["months"]
    annual_details = ANNUAL_DETAILS | (MEAL_TIERS if year == YEAR else {})
    wanted = [
        *((name, year, *of) for name, of in annual_details.items()),
        *((name, m, *of) for name, of in MONTHLY_DETAILS.items() for m in months),
    ]
    return {
        f"{name}_{str(period).replace('-', '_')}": (name, entity, period)
        for name, period, entity, policies in wanted
        if SCENARIOS[scenario].policy in policies
    }


def check() -> dict:
    """Check the code, model, dataset and its columns before a long run."""
    run_config.check_committed()
    stamp = run_config.stamp(batches.RUN_SCRIPT)
    run_config.check_dataset()
    columns = run_config.dataset_columns()
    table, column = run_config.check_columns(columns)
    if batches.count() > 1:
        batches.model_tool()
    from policyengine_us.system import system

    check_variables(system.variables)
    return {
        **stamp,
        "reported_snap": f"{table}.{column}",
        "has_reported_tanf": "receives_tanf" in columns["spm_unit"],
    }


def main(scenario: str, part: str, batch: int | None = None) -> None:
    # Check first: a wrong model, file or column must not surface hours in.
    stamp = check()
    if batches.finished(scenario, part, batch):
        log(f"{scenario} {part}: already finished")
        return
    dataset, batch_details = batches.dataset(batch)

    import policyengine as pe

    policy = SCENARIOS[scenario].policy
    reform = REFORMS[policy]
    year, months = PARTS[part]["year"], PARTS[part]["months"]
    log(f"building {scenario} {part} simulation")
    # The file goes in explicitly (allow_unmanaged), so policyengine.py doesn't
    # refuse a dataset its bundle certified for another policyengine-us.
    kwargs = {} if reform is None else {"reform": reform}
    sim = pe.us.managed_microsimulation(
        dataset=str(dataset), allow_unmanaged=True, **kwargs
    )
    drop_inputs(sim)
    set_inputs(sim, scenario, year)
    if batch is not None:
        batches.guard(sim)
    check_dropped(sim, months)
    check_set(sim, scenario, year)
    bundle = dict(getattr(sim, "policyengine_bundle", {}) or {})

    out: dict[str, np.ndarray] = {}
    # Identifiers and structure, in the part's year. Both parts save them so
    # summarize.py can check that the parts line up.
    out["spm_unit_id"] = values(sim, "spm_unit_id", year)
    out["household_id"] = values(sim, "household_id", year)
    out["person_id"] = values(sim, "person_id", year)
    out["person_spm_unit_id"] = values(sim, "person_spm_unit_id", year)
    out["person_household_id"] = values(sim, "person_household_id", year)
    out[f"spm_unit_weight_{year}"] = values(sim, "spm_unit_weight", year)
    if part == "cy2029":
        out["household_state_code"] = values(sim, "state_code_str", YEAR).astype(str)
        out["spm_unit_size"] = values(sim, "spm_unit_size", YEAR)
        out["household_count_people"] = values(sim, "household_count_people", YEAR)
        out["age"] = values(sim, "age", YEAR)
        out["person_weight_2029"] = values(sim, "person_weight", YEAR)
        out["household_weight_2029"] = values(sim, "household_weight", YEAR)
        if policy == "baseline":
            out["reported_snap"] = reported_snap_by_spm_unit(out["spm_unit_id"])
            out["reported_tanf"] = values(sim, "receives_tanf", months[0])

    # Monthly SNAP and eligibility.
    tests = list(TEST_VARIABLES)
    if COUNTABLE_RESOURCES in sim.tax_benefit_system.variables:
        tests.append(COUNTABLE_RESOURCES)
    for month in months:
        log(f"{scenario}: SNAP {month}")
        key = month.replace("-", "_")
        out[f"snap_{key}"] = values(sim, "snap", month)
        out[f"categorical_{key}"] = values(
            sim, "meets_snap_categorical_eligibility", month
        )
        if policy == "baseline":
            for variable in tests:
                out[f"{variable}_{key}"] = values(sim, variable, month)

    log(f"{scenario}: who the SNAP units are, school meals and WIC")
    for name, (variable, entity, period) in details(scenario, part).items():
        array = values(sim, variable, period)
        if len(array) != len(out[f"{entity}_id"]):
            raise ValueError(f"{name} doesn't have one value per {entity}")
        # The meal tiers are words, which numpy can't save as Python objects.
        out[name] = array.astype(str) if array.dtype == object else array

    if part == "cy2029":
        # Annual outcomes.
        log(f"{scenario}: annual outcomes")
        out["snap_2029"] = annual(sim, "snap", YEAR)
        out["school_meal_net_subsidy_2029"] = values(
            sim, "school_meal_net_subsidy", YEAR
        )
        out["wic_2029"] = annual(sim, "wic", YEAR)
        out["tanf_2029"] = annual(sim, "tanf", YEAR)
        out["snap_assets_2029"] = values(sim, "snap_assets", YEAR)
        log(f"{scenario}: household income and poverty")
        out["household_benefits_2029"] = values(sim, "household_benefits", YEAR)
        out["household_net_income_2029"] = values(sim, "household_net_income", YEAR)
        if batch is None:
            out[batches.DECILE] = values(sim, "household_income_decile", YEAR)
        out["spm_poverty_2029"] = values(sim, "spm_unit_is_in_spm_poverty", YEAR)
        out["spm_deep_poverty_2029"] = values(
            sim, "spm_unit_is_in_deep_spm_poverty", YEAR
        )

    # Again, for a copy of current law that a formula built during the run.
    check_dropped(sim, months)
    check_set(sim, scenario, year)
    arrays, record = batches.outputs(scenario, part, batch)
    description = {
        **run_config.scenario(scenario, part),
        **batch_details,
        **stamp,
        "inputs": {},
        "bundle": {
            k: v
            for k, v in bundle.items()
            if isinstance(v, (str, int, float, bool, type(None)))
        },
    }
    records.publish(
        record, description, {arrays: lambda path: np.savez_compressed(path, **out)}
    )
    log(f"{scenario} {part}: done")


if __name__ == "__main__":
    if sys.argv[1:] == ["check"]:
        print(json.dumps(check(), indent=2))
        raise SystemExit
    scenario, part, *batch = sys.argv[1:] if len(sys.argv) in (3, 4) else ("", "")
    allowed = [[]]
    if batches.count() > 1:
        allowed = [[str(b)] for b in range(1, batches.count() + 1)]
    if scenario not in SCENARIOS or part not in PARTS or batch not in allowed:
        raise SystemExit(
            f"usage: run_scenarios.py check | {'|'.join(SCENARIOS)} fy2028|cy2029"
            + (f" 1..{batches.count()}" if batches.count() > 1 else "")
        )
    main(scenario, part, int(batch[0]) if batch else None)
