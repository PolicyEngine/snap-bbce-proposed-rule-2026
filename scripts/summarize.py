"""Summarize the baseline and reform runs into every figure the post reports.

    .venv/bin/python -I scripts/summarize.py

Reads results/arrays_<scenario>_<part>.npz for both scenarios and both parts,
sources/usda_inputs.json (figures from USDA's RIA),
sources/usda_listed_bbce_limits.json (USDA's list of state limits) and
sources/net_practice_states.json, plus the take-up flag from the hash-checked
dataset file. Writes results/summary.json, results/states.csv (calendar 2029),
results/states_fy2029.csv with its notes and results/deciles.csv, then
results/record_summarize.json. Stops unless its four runs finished on the
configured model and dataset.

Runs from before run_scenarios.py saved ages, disability, earnings and school
details can't give every output. The script then names each output it can't make
and the arrays it lacks, and leaves that output out: it never writes a zero for it.

Terms:
- A SNAP unit is an SPM unit, PolicyEngine's SNAP household.
- A unit participates in a month when its baseline SNAP is positive.
- A unit loses SNAP in a month when it participates and its reform SNAP is zero.
- Federal test groups, from the baseline run's federal tests in that month:
  "income" fails the gross or net income test; "asset" passes both income
  tests and fails the asset test; "pass" passes all three.
- A unit's members are its people whom SNAP doesn't exclude in that month.
- A share that divides by zero is null, not zero.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bbce_params  # noqa: E402
import run_config  # noqa: E402
from run_config import RESULTS  # noqa: E402

FY_MONTHS = [f"2028-{m:02d}" for m in (10, 11, 12)] + [
    f"2029-{m:02d}" for m in range(1, 10)
]
CY_MONTHS = [f"2029-{m:02d}" for m in range(1, 13)]
GROUPS = ("income", "asset", "pass")
NOT_IN_USDA_DATA = ("AK", "AR")
# run_scenarios.py writes each scenario in these parts.
PARTS = tuple(run_config.PARTS)
# The names the summary gives the three groups above among units losing SNAP.
LOSER_GROUPS = ("income", "asset", "other")
ELDERLY_AGE = 60
# USDA's income bands for children who lose automatic free school meals, as shares
# of the poverty guideline (RIA Table 10). They are the federal limits for free and
# reduced-price meals.
SCHOOL_MEAL_BANDS = (1.30, 1.85)
# The columns of the BBCE parameter table that USDA's list has too.
LISTED_LIMITS = (
    "gross_limit_share_fpg",
    "gross_limit_hheod_share_fpg",
    "asset_limit_usd",
)
NOT_LISTED = "not listed"


def key(month: str) -> str:
    return month.replace("-", "_")


def by_month(*names: str) -> list[str]:
    """The arrays that hold these variables in each month of fiscal 2029."""
    return [f"{name}_{key(month)}" for name in names for month in FY_MONTHS]


def by_year(*names: str) -> list[str]:
    """The arrays that hold these variables in each year of fiscal 2029."""
    years = sorted({month[:4] for month in FY_MONTHS})
    return [f"{name}_{year}" for name in names for year in years]


# Outputs that need arrays which older runs lack, all from the baseline run.
DETAIL_OUTPUTS = {
    "household_types_fy2029": [
        *by_year("age", "is_usda_disabled"),
        *by_month("is_snap_excluded_member", "snap_earned_income"),
    ],
    "one_person_units_18_59_fy2029": by_year(
        "age", "weekly_hours_worked_before_lsr", "earned_income"
    ),
    "school_children_losing_snap_fy2029": by_year(
        "is_in_k12_school", "school_meal_fpg_ratio"
    ),
    "net_income_practice_fy2029": by_month("is_snap_excluded_member"),
}
ID_ARRAYS = (
    "spm_unit_id",
    "person_id",
    "household_id",
    "person_spm_unit_id",
    "person_household_id",
)


def unavailable(arrays) -> dict[str, list[str]]:
    """The outputs these baseline arrays can't give, with the arrays each lacks."""
    lacks = {
        output: [name for name in needed if name not in arrays]
        for output, needed in DETAIL_OUTPUTS.items()
    }
    return {output: names for output, names in lacks.items() if names}


def report_unavailable(missing: dict[str, list[str]]) -> None:
    for output, names in missing.items():
        print(
            f"can't make {output}: the baseline runs lack {', '.join(names)}",
            file=sys.stderr,
        )


def saved_baseline_arrays() -> set[str]:
    """The names of the arrays in the baseline files now in results/."""
    names: set[str] = set()
    for part in PARTS:
        path = RESULTS / f"arrays_baseline_{part}.npz"
        if path.exists():
            with np.load(path, allow_pickle=False) as saved:
                names |= set(saved.files)
    return names


@dataclass
class Runs:
    b: dict
    r: dict

    @classmethod
    def load(cls, end: str = "") -> "Runs":
        """Current law and the proposal at one of ``run_config.ENDS``."""

        def scenario(name: str) -> dict:
            merged: dict = {}
            for part in PARTS:
                arrays = dict(
                    np.load(RESULTS / f"arrays_{name}_{part}.npz", allow_pickle=False)
                )
                for k, v in arrays.items():
                    if k in merged and not np.array_equal(merged[k], v):
                        raise ValueError(f"{name}: {k} differs between parts")
                    merged[k] = v
            return merged

        b, r = scenario(f"baseline{end}"), scenario(f"reform{end}")
        for name in ID_ARRAYS:
            if not np.array_equal(b[name], r[name]):
                raise ValueError(f"{name} order differs between runs")
        return cls(b, r)

    # Structure ---------------------------------------------------------
    def spm_state(self) -> np.ndarray:
        b = self.b
        hh_state = pd.Series(b["household_state_code"], index=b["household_id"])
        person = pd.DataFrame(
            {"spm": b["person_spm_unit_id"], "hh": b["person_household_id"]}
        )
        first = person.drop_duplicates("spm").set_index("spm")["hh"]
        return hh_state.reindex(first.reindex(b["spm_unit_id"]).to_numpy()).to_numpy()

    def person_spm_index(self) -> np.ndarray:
        index = pd.Index(self.b["spm_unit_id"])
        return index.get_indexer(self.b["person_spm_unit_id"])

    def people(self, flag: np.ndarray) -> np.ndarray:
        """How many of each unit's people have the flag."""
        index = self.person_spm_index()
        return np.bincount(index[flag], minlength=len(self.b["spm_unit_id"]))

    def members(self, month: str) -> np.ndarray:
        """Whether SNAP counts each person as a member of the unit."""
        return ~self.b[f"is_snap_excluded_member_{key(month)}"].astype(bool)

    def household_spm_count(self) -> np.ndarray:
        b = self.b
        person = pd.DataFrame(
            {"spm": b["person_spm_unit_id"], "hh": b["person_household_id"]}
        )
        counts = person.drop_duplicates("spm").groupby("hh").size()
        return counts.reindex(b["household_id"]).fillna(0).to_numpy()

    # Monthly SNAP ------------------------------------------------------
    def weight(self, month: str) -> np.ndarray:
        return self.b[f"spm_unit_weight_{month[:4]}"]

    def month(self, month: str) -> dict:
        k = key(month)
        sb = self.b[f"snap_{k}"]
        sr = self.r[f"snap_{k}"]
        gross = self.b[f"meets_snap_gross_income_test_{k}"]
        net = self.b[f"meets_snap_net_income_test_{k}"]
        asset = self.b[f"meets_snap_asset_test_{k}"]
        income_ok = gross & net
        group = np.where(~income_ok, 0, np.where(~asset, 1, 2))
        part = sb > 0
        return {
            "month": month,
            "w": self.weight(month),
            "sb": sb,
            "sr": sr,
            "part": part,
            "lose": part & (sr <= 0),
            "group": group,  # 0 income, 1 asset, 2 pass
        }


def share_above(runs: Runs, limits: dict[str, float]) -> float:
    """The share of participating units, in the average month, whose assets are
    above that month's limit. Uses what the model's asset test counts."""
    above = units = 0.0
    for month, limit in limits.items():
        m = runs.month(month)
        # Older releases test the annual snap_assets.
        name = f"snap_countable_resources_{key(month)}"
        assets = runs.b[name if name in runs.b else "snap_assets_2029"]
        above += (m["w"] * m["part"] * (assets > limit)).sum()
        units += (m["w"] * m["part"]).sum()
    return above / units


def take_up_flags(spm_unit_ids: np.ndarray) -> np.ndarray:
    """The dataset's takes_up_snap_if_eligible flag for each SPM unit.

    Reads the same hash-checked file the runs used.
    """
    run_config.check_dataset()
    with pd.HDFStore(run_config.DATASET, mode="r") as store:
        spm = store.select(
            "spm_unit", columns=["spm_unit_id", "takes_up_snap_if_eligible"]
        )
    flags = spm.set_index("spm_unit_id")["takes_up_snap_if_eligible"]
    missing = ~pd.Index(spm_unit_ids).isin(flags.index)
    if missing.any():
        raise ValueError(f"{missing.sum()} SPM units missing from the dataset")
    return flags.reindex(spm_unit_ids).to_numpy(dtype=bool)


def monthly_totals(runs: Runs, months, mask=None, multiplier=None) -> dict:
    """Average-month counts and period totals over the given months."""
    out = {
        "units": 0.0,
        "losers": 0.0,
        "losers_income": 0.0,
        "losers_asset": 0.0,
        "losers_other": 0.0,
        "baseline_snap": 0.0,
        "reform_snap": 0.0,
        "group_units": np.zeros(3),
        "group_baseline_snap": np.zeros(3),
        "loser_group_baseline_snap": np.zeros(3),
        "loser_group_cut": np.zeros(3),
        "loser_other_cut": 0.0,
    }
    for month in months:
        m = runs.month(month)
        w = m["w"].astype(float)
        if mask is not None:
            w = w * mask
        if multiplier is not None:
            w = w * multiplier(m)
        part, lose, group = m["part"], m["lose"], m["group"]
        cut = m["sb"] - m["sr"]
        out["units"] += (w * part).sum()
        out["losers"] += (w * lose).sum()
        out["losers_income"] += (w * (lose & (group == 0))).sum()
        out["losers_asset"] += (w * (lose & (group == 1))).sum()
        out["losers_other"] += (w * (lose & (group == 2))).sum()
        out["baseline_snap"] += (w * m["sb"]).sum()
        out["reform_snap"] += (w * m["sr"]).sum()
        for g in range(3):
            in_g = part & (group == g)
            out["group_units"][g] += (w * in_g).sum()
            out["group_baseline_snap"][g] += (w * m["sb"] * in_g).sum()
            out["loser_group_baseline_snap"][g] += (
                w * m["sb"] * (lose & (group == g))
            ).sum()
            out["loser_group_cut"][g] += (w * cut * (lose & (group == g))).sum()
    n = len(months)
    for name in ("units", "losers", "losers_income", "losers_asset", "losers_other"):
        out[name] /= n
    out["group_units"] = out["group_units"] / n
    out["cut"] = out["baseline_snap"] - out["reform_snap"]
    return out


def reweight_multipliers(group_shares, targets) -> np.ndarray:
    """Multipliers that move group shares to targets and keep the total.

    group_shares and targets each sum to one. Multiplying every unit in group g
    by targets[g] / group_shares[g] gives group g the share targets[g] and
    leaves the weighted total unchanged.
    """
    shares = np.asarray(group_shares, dtype=float)
    targets = np.asarray(targets, dtype=float)
    if np.any(shares <= 0):
        raise ValueError("every group needs a positive share")
    if not np.isclose(shares.sum(), 1) or not np.isclose(targets.sum(), 1):
        raise ValueError("shares and targets must each sum to one")
    return targets / shares


def ratio(part: float, whole: float) -> float | None:
    """None when there is nothing to divide by, so it can't pass for a zero."""
    return part / whole if whole else None


def losses(totals: dict) -> dict:
    """Units and the units losing SNAP by the test they fail, from
    ``monthly_totals``: average-month counts and shares of SNAP units."""
    counts = {g: totals[f"losers_{g}"] for g in LOSER_GROUPS}
    return {
        "avg_month_units": totals["units"],
        "avg_month_losers": totals["losers"],
        "avg_month_losers_by_test": counts,
        "share_losing": ratio(totals["losers"], totals["units"]),
        "share_losing_by_test": {
            g: ratio(n, totals["units"]) for g, n in counts.items()
        },
    }


def participant_share(runs: Runs, months, flag) -> float | None:
    """The share of SNAP units, in the average month, that ``flag(month)`` marks."""
    marked = units = 0.0
    for month in months:
        m = runs.month(month)
        w = m["w"].astype(float) * m["part"]
        marked += (w * flag(month)).sum()
        units += w.sum()
    return ratio(marked, units)


def national(runs: Runs, usda_benefits: float) -> dict:
    """Fiscal 2029 for all states and DC."""
    months, b = FY_MONTHS, runs.b
    t = monthly_totals(runs, months)
    reported = b["reported_snap"].astype(bool)
    by_report = {
        name: monthly_totals(runs, months, mask=group.astype(float))
        for name, group in (("reporters", reported), ("added", ~reported))
    }
    cuts = dict(zip(LOSER_GROUPS, t["loser_group_cut"], strict=True))
    current = dict(zip(LOSER_GROUPS, t["loser_group_baseline_snap"]))
    out = losses(t)
    asset_points = 100 * (out["share_losing_by_test"]["asset"] or 0)
    cut_share = ratio(t["cut"], t["baseline_snap"])
    return {
        **out,
        "baseline_snap": t["baseline_snap"],
        "cut": t["cut"],
        "cut_share_of_baseline_snap": cut_share,
        # Units that keep a smaller benefit make up any difference from the cut.
        "cut_by_test": cuts,
        "asset_share_of_cut": ratio(cuts["asset"], t["cut"]),
        "cut_per_point_of_asset_only_losers": ratio(cuts["asset"], asset_points),
        # The benefit that units losing SNAP get under current law.
        "avg_monthly_benefit_losers": {
            g: ratio(current[g], t[f"losers_{g}"] * len(months)) for g in LOSER_GROUPS
        },
        "loss_rate_reporters": ratio(
            by_report["reporters"]["losers"], by_report["reporters"]["units"]
        ),
        "loss_rate_added": ratio(
            by_report["added"]["losers"], by_report["added"]["units"]
        ),
        # Units that fail the federal asset test, whatever makes them eligible.
        "share_failing_asset_test": participant_share(
            runs, months, lambda month: ~b[f"meets_snap_asset_test_{key(month)}"]
        ),
        # Units that SSI or TANF still makes categorically eligible.
        "share_keeping_categorical_eligibility": participant_share(
            runs, months, lambda month: runs.r[f"categorical_{key(month)}"]
        ),
        "cut_at_our_loss_share_of_usda_benefits": usda_benefits * cut_share
        if cut_share is not None
        else None,
    }


def losses_by_type(runs: Runs, types) -> dict:
    """``losses`` in fiscal 2029 for each type in ``types(month)``, which gives a
    flag per unit by the type's name. A unit can have several types."""
    flags = {month: types(month) for month in FY_MONTHS}
    return {
        name: losses(
            monthly_totals(
                runs, FY_MONTHS, multiplier=lambda m, name=name: flags[m["month"]][name]
            )
        )
        for name in flags[FY_MONTHS[0]]
    }


def household_types(runs: Runs) -> dict:
    """USDA's household types (RIA Table 14), by the unit's members each month.

    USDA's type for disabled people covers members under 60. SNAP itself also counts
    older SSI recipients as disabled: ``with_disabled_member`` keeps that definition
    for reference, and the ranking leaves it out.
    """

    def types(month: str) -> dict[str, np.ndarray]:
        year, member = month[:4], runs.members(month)
        age = runs.b[f"age_{year}"]
        disabled = runs.b[f"is_usda_disabled_{year}"].astype(bool)

        def has(flag: np.ndarray) -> np.ndarray:
            return runs.people(member & flag) > 0

        children = has(age < 18)
        return {
            "with_children": children,
            "without_children": ~children,
            "with_member_60_or_older": has(age >= ELDERLY_AGE),
            "with_disabled_member": has(disabled),
            "with_disabled_member_under_60": has(disabled & (age < ELDERLY_AGE)),
            "with_earnings": runs.b[f"snap_earned_income_{key(month)}"] > 0,
        }

    out = losses_by_type(runs, types)
    # The types overlap, so one definition of a disabled member is enough: USDA's.
    ranked = {
        name: row["share_losing"]
        for name, row in out.items()
        if name != "with_disabled_member" and row["share_losing"] is not None
    }
    return {
        "types": out,
        "highest_share_losing": max(ranked, key=ranked.get, default=None),
        "lowest_share_losing": min(ranked, key=ranked.get, default=None),
    }


def one_person_units(runs: Runs) -> dict:
    """Units of one person aged 18 to 59, by whether the person worked in the year:
    usual weekly hours above zero, or any wages or self-employment income or loss."""

    def types(month: str) -> dict[str, np.ndarray]:
        year = month[:4]
        age = runs.b[f"age_{year}"]
        worked = (runs.b[f"weekly_hours_worked_before_lsr_{year}"] > 0) | (
            runs.b[f"earned_income_{year}"] != 0
        )
        alone = runs.people(np.ones(len(age), dtype=bool)) == 1
        aged = runs.people((age >= 18) & (age < ELDERLY_AGE)) == 1
        any_work = runs.people(worked) > 0
        return {
            "all": alone & aged,
            "worked": alone & aged & any_work,
            "no_work": alone & aged & ~any_work,
        }

    everyone = monthly_totals(runs, FY_MONTHS)
    return {
        name: {
            **row,
            "share_of_all_units": ratio(row["avg_month_units"], everyone["units"]),
            "share_of_all_losers": ratio(row["avg_month_losers"], everyone["losers"]),
        }
        for name, row in losses_by_type(runs, types).items()
    }


def school_children_losing_snap(runs: Runs) -> dict:
    """Children aged for school in units losing SNAP, in the average month of fiscal
    2029, by the income ratio that the school meal tiers use."""
    unit = runs.person_spm_index()
    bands = np.zeros(len(SCHOOL_MEAL_BANDS) + 1)
    for month in FY_MONTHS:
        year, m = month[:4], runs.month(month)
        pupils = runs.b[f"is_in_k12_school_{year}"].astype(bool) & m["lose"][unit]
        incomes = runs.b[f"school_meal_fpg_ratio_{year}"]
        # In the ratio's own precision, so a ratio exactly at a limit is within it.
        limits = np.asarray(SCHOOL_MEAL_BANDS, dtype=incomes.dtype)
        income = incomes[unit][pupils]
        if np.isnan(income).any():
            raise ValueError(f"a child's school meal income ratio is missing in {year}")
        band = np.searchsorted(limits, income, side="left")
        weight = m["w"].astype(float)[unit][pupils]
        bands += np.bincount(band, weights=weight, minlength=len(bands))
    bands /= len(FY_MONTHS)
    names = ("up_to_130_pct", "131_to_185_pct", "above_185_pct")
    return {
        "children": dict(zip(names, bands, strict=True)),
        "total": bands.sum(),
        "shares": {n: ratio(x, bands.sum()) for n, x in zip(names, bands)},
    }


def age_groups(age: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "all": np.ones_like(age, dtype=bool),
        "children_under_18": age < 18,
        "adults_18_64": (age >= 18) & (age < 65),
        "seniors_65_plus": age >= 65,
    }


def poverty_table(runs: Runs, weights: np.ndarray) -> dict:
    """Poverty rates and the people who enter or leave, in calendar 2029, with the
    unweighted number of units that have a member of the group who does."""
    out, unit = {}, runs.person_spm_index()
    for measure, var in (
        ("spm", "spm_poverty_2029"),
        ("deep", "spm_deep_poverty_2029"),
    ):
        pb = runs.b[var][unit].astype(bool)
        pr = runs.r[var][unit].astype(bool)
        for name, g in age_groups(runs.b["age"]).items():
            wg = weights * g
            out[f"{measure}_{name}"] = {
                "baseline_rate": (wg * pb).sum() / wg.sum(),
                "reform_rate": (wg * pr).sum() / wg.sum(),
                "entering": (wg * (pr & ~pb)).sum(),
                "exiting": (wg * (pb & ~pr)).sum(),
                "population": wg.sum(),
                "sampled_units_changing": np.unique(unit[(wg > 0) & (pr != pb)]).size,
            }
    return out


def first_loss_group(runs: Runs, months) -> np.ndarray:
    """Each unit's group (``Runs.month``) in the first month it loses SNAP, or -1."""
    first = np.full(len(runs.b["spm_unit_id"]), -1)
    for month in months:
        m = runs.month(month)
        first = np.where((first < 0) & m["lose"], m["group"], first)
    return first


def poverty_entry_by_test(runs: Runs) -> dict:
    """People entering poverty in calendar 2029, by the test their unit failed in the
    first month of 2029 in which it lost SNAP."""
    unit = runs.person_spm_index()
    first = first_loss_group(runs, CY_MONTHS)[unit]
    before, after = (x["spm_poverty_2029"][unit].astype(bool) for x in (runs.b, runs.r))
    weight = runs.b["person_weight_2029"].astype(float) * (after & ~before)
    out = {}
    for name, g in age_groups(runs.b["age"]).items():
        entering = {
            test: (weight * g * (first == i)).sum()
            for i, test in enumerate(LOSER_GROUPS)
        }
        entering["no_snap_loss"] = (weight * g * (first < 0)).sum()
        total = (weight * g).sum()
        out[name] = {
            "entering": total,
            "entering_by_test": entering,
            "asset_share": ratio(entering["asset"], total),
        }
    return out


def usda_share_multipliers(runs: Runs, targets) -> tuple[np.ndarray, dict]:
    """One multiplier per unit that makes set shares of SNAP units lose SNAP.

    ``targets`` are the shares of unit-months in fiscal 2029 that lose SNAP over
    income and over only assets. Everyone else on SNAP makes up the rest, so the
    caseload keeps its size. Poverty is annual, so a unit needs one weight for the
    year although it can lose SNAP in only some months. Its multiplier is the average
    over the 12 months of its class's multiplier in each month, or 1 in a month
    without SNAP. The three class multipliers solve the three equations.
    """
    if not (min(targets) > 0 and sum(targets) < 1):
        raise ValueError(f"the target shares {targets} leave out a group")
    goal = np.array([*targets, 1 - sum(targets)])
    time = np.zeros((3, len(runs.b["spm_unit_id"])))  # share of the year in each class
    units = np.zeros_like(time)  # weighted units in each class, average month
    for month in FY_MONTHS:
        m = runs.month(month)
        over_income, over_assets = (m["lose"] & (m["group"] == g) for g in (0, 1))
        rest = m["part"] & ~over_income & ~over_assets
        for i, group in enumerate((over_income, over_assets, rest)):
            time[i] += group / len(FY_MONTHS)
            units[i] += group * m["w"].astype(float) / len(FY_MONTHS)
    before = units.sum(axis=1)
    if (before <= 0).any():
        raise ValueError(f"no SNAP units to reweight in one of the classes: {before}")
    without_snap = 1 - time.sum(axis=0)
    classes = np.linalg.solve(
        units @ time.T, goal * before.sum() - units @ without_snap
    )
    if (classes <= 0).any():
        raise ValueError(f"USDA's shares would need negative weights: {classes}")
    multiplier = without_snap + classes @ time
    after = units @ multiplier
    if not np.allclose(after, goal * before.sum(), rtol=1e-9, atol=0):
        raise ValueError(f"the reweighted shares are {after / after.sum()}, not {goal}")
    names = ("losing_over_income", "losing_over_only_assets", "other_units_on_snap")
    return multiplier, {
        "class_multipliers": dict(zip(names, classes)),
        "shares_before": dict(zip(names, before / before.sum())),
        "target_shares": dict(zip(names, goal)),
        "shares_after": dict(zip(names, after / after.sum())),
    }


def without_repeats(pairs: list[tuple]) -> dict:
    """A JSON object. Without this, the last of two entries for a key would win."""
    if len(dict(pairs)) != len(pairs):
        raise ValueError(f"a name appears twice in {', '.join(k for k, _ in pairs)}")
    return dict(pairs)


def net_practice_states(bbce_states: set[str]) -> dict[str, int]:
    """The smallest unit that each listed state denies. Stops on a state without BBCE,
    where the list can do nothing, and on a size that isn't a whole number from 1."""
    name = run_config.NET_PRACTICE.name
    text = run_config.NET_PRACTICE.read_text()
    listed = json.loads(text, object_pairs_hook=without_repeats)["states"]
    if not isinstance(listed, dict):
        raise ValueError(f"{name} must give each state's smallest size denied")
    if unknown := [s for s in listed if s not in bbce_states]:
        raise ValueError(
            f"{name} lists {', '.join(unknown)}, which aren't codes of states with BBCE"
        )
    # type, not isinstance: JSON's true would pass for 1.
    if wrong := [s for s, size in listed.items() if type(size) is not int or size < 1]:
        raise ValueError(f"{name} needs a whole number from 1 for {', '.join(wrong)}")
    return listed


def with_net_practice(
    runs: Runs, state: np.ndarray, listed: dict[str, int]
) -> tuple[Runs, dict]:
    """The runs without SNAP under current law for the units that the listed states'
    manuals deny: at least the state's smallest size denied, over the federal net
    income limit and not categorically eligible through SSI or TANF. Also what that
    removes."""
    b, units, benefits = dict(runs.b), 0.0, 0.0
    smallest_denied = np.array([listed.get(st, np.inf) for st in state])
    for month in FY_MONTHS:
        k, m = key(month), runs.month(month)
        denied = (
            m["part"]
            & (runs.people(runs.members(month)) >= smallest_denied)
            & ~runs.b[f"meets_snap_net_income_test_{k}"]
            & ~runs.r[f"categorical_{k}"]
        )
        # Without categorical eligibility, failing the net test ends SNAP.
        if (m["sr"][denied] > 0).any():
            raise ValueError(f"units over the net limit keep SNAP in {month}")
        b[f"snap_{k}"] = np.where(denied, 0, m["sb"]).astype(m["sb"].dtype)
        w = m["w"].astype(float) * denied
        units += w.sum() / len(FY_MONTHS)
        benefits += (w * m["sb"]).sum()
    return Runs(b, runs.r), {
        "avg_month_units_removed": units,
        "baseline_snap_removed": benefits,
    }


def net_income_practice(
    runs: Runs, state: np.ndarray, listed: dict[str, int], usda_benefits: float
) -> dict:
    """The national results if the listed states already deny units of the listed
    sizes over the net income limit. A sensitivity, not the main result."""
    changed, removed = with_net_practice(runs, state, listed)
    return {"states": listed, **removed, "all": national(changed, usda_benefits)}


def same_limit(ours: str, usda: str) -> bool:
    if usda == NOT_LISTED:
        return ours == "non-BBCE"
    try:
        return float(ours) == float(usda)
    except ValueError:  # a word, such as "none"
        return ours == usda


def with_usda_limits(rules: pd.DataFrame, listed: dict[str, dict]) -> pd.DataFrame:
    """The model's BBCE rules by state with the limits USDA lists, and whether each
    differs. A state that isn't on USDA's list should have no BBCE in the model."""
    if unknown := sorted(listed.keys() - set(rules["state"])):
        raise ValueError(f"USDA's list has {', '.join(unknown)}, unknown to the model")
    out = rules.copy()
    for name in LISTED_LIMITS:
        usda = [
            listed[st][name] if st in listed else NOT_LISTED for st in rules["state"]
        ]
        out[f"usda_{name}"] = usda
        out[f"{name}_differs"] = [
            not same_limit(str(x), y) for x, y in zip(rules[name], usda, strict=True)
        ]
    return out


def state_table(
    runs: Runs,
    state: np.ndarray,
    params: pd.DataFrame,
    usda_shares: dict,
    usda_limits: dict[str, dict],
) -> pd.DataFrame:
    """Fiscal 2029 by state: units losing SNAP by test, dollars, the unweighted units
    behind them, and the state's BBCE rules in the model beside USDA's list."""
    ever_on = np.zeros(len(state), dtype=bool)
    ever_losing = np.zeros_like(ever_on)
    for month in FY_MONTHS:
        m = runs.month(month)
        counted = m["w"] > 0
        ever_on |= m["part"] & counted
        ever_losing |= m["lose"] & counted
    rows = []
    for st in sorted(set(state)):
        here = state == st
        t = monthly_totals(runs, FY_MONTHS, mask=here.astype(float))
        row = losses(t)
        shares = row["share_losing_by_test"]
        rows.append(
            {
                "state": st,
                "avg_month_units": t["units"],
                "avg_month_losers": t["losers"],
                **{f"avg_month_losers_{g}": t[f"losers_{g}"] for g in LOSER_GROUPS},
                **{f"share_losing_{g}": shares[g] for g in LOSER_GROUPS},
                "share_losing": row["share_losing"],
                "usda_share_losing": usda_shares[st],
                "baseline_snap": t["baseline_snap"],
                "cut": t["cut"],
                # Different units in any month of the year, not an average.
                "sampled_units": int((here & ever_on).sum()),
                "sampled_units_losing": int((here & ever_losing).sum()),
            }
        )
    rules = with_usda_limits(params.drop(columns="source"), usda_limits)
    table = pd.DataFrame(rows).merge(rules, on="state", how="left", validate="1:1")
    if table["has_bbce_2029_07_01"].isna().any():
        raise ValueError("a state has no BBCE rules in the state table")
    return table


def percent(share: float | None) -> str:
    return "not available" if share is None else f"{share:.1%}"


def state_notes(whole: dict, usda_list: dict, run_utc: str) -> str:
    """What a reader of states_fy2029.csv needs beside it, in Markdown."""
    model, data = run_config.CONFIG["policyengine_us"], run_config.DATA_BUILD_ID
    limits = "\n".join(f"- {st}: {x}" for st, x in sorted(usda_list["_notes"].items()))
    return f"""# Notes on states_fy2029.csv

PolicyEngine's estimates for fiscal 2029, made at {run_utc} with policyengine-us {model["release"]} (commit {model["rev"]}) and dataset {data}.

## Households that reported SNAP and households we add

Some households in the data reported SNAP in the survey. We add others to bring each state's caseload closer to USDA's count. In all states and the District of Columbia, these shares of households with SNAP lose it in the average month:

- Households that reported SNAP: {percent(whole["loss_rate_reporters"])}
- Households we add: {percent(whole["loss_rate_added"])}

## Columns

- `avg_month_units` and `avg_month_losers`: households with SNAP under current law, and those that lose it, in the average month. `_income` marks households over a federal income limit, `_asset` those over only the asset limit, and `_other` those that pass every federal test.
- `usda_share_losing`: USDA's estimate of the share that loses SNAP.
- `baseline_snap` and `cut`: dollars in the fiscal year.
- `sampled_units` and `sampled_units_losing`: the number of households in the data, without weights, that get SNAP or lose it in any month of the year. Results that rest on few of them are imprecise.
- `has_bbce_2029_07_01` to `fpg_year_start_month`: the state's rules for broad-based categorical eligibility (BBCE) in the model, for July 2029. Gross limits are shares of the poverty guideline, and `hheod` means households with an elderly or disabled member.
- `usda_gross_limit_share_fpg`, `usda_gross_limit_hheod_share_fpg` and `usda_asset_limit_usd`: the limits on [USDA's list]({usda_list["url"]}), updated {usda_list["page_updated"]}. Except in Arkansas, the list has no separate limit for households with an elderly or disabled member, so both gross columns show the same one.
- Columns that end in `_differs`: whether the model's limit differs from the one on the list.

## Details on USDA's list

{limits}
"""


def top_states(table: pd.DataFrame, count: int = 3) -> dict:
    top = table.nlargest(count, "cut")
    return {
        "states": list(top["state"]),
        "cut": list(top["cut"]),
        "share_of_national_cut": ratio(top["cut"].sum(), table["cut"].sum()),
    }


def to_jsonable(o):
    if isinstance(o, dict):
        return {k: to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return [to_jsonable(v) for v in o.tolist()]
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def main() -> None:
    # Say this first: the next line stops on runs by an older script.
    report_unavailable(unavailable(saved_baseline_arrays()))
    stamp = run_config.start(run_config.SUMMARY)
    params = bbce_params.read()
    runs = Runs.load()
    b, r = runs.b, runs.r
    missing = unavailable(b)
    usda = json.loads(run_config.USDA_INPUTS.read_text())
    state = runs.spm_state()
    # USDA's data predate Alaska's and Arkansas's BBCE policies, so its
    # Appendix C shows no losses there. The comparison leaves both out.
    like_usda = (~np.isin(state, list(NOT_IN_USDA_DATA))).astype(float)
    w29 = b["spm_unit_weight_2029"].astype(float)
    pw = b["person_weight_2029"].astype(float)
    hw = b["household_weight_2029"].astype(float)
    s: dict = {}

    # Annual budget, calendar 2029 -----------------------------------------
    snap_b = (w29 * b["snap_2029"]).sum()
    snap_r = (w29 * r["snap_2029"]).sum()
    s["budget_cy2029"] = {
        "snap_baseline": snap_b,
        "snap_reform": snap_r,
        "snap_change": snap_r - snap_b,
        "snap_change_pct": (snap_r - snap_b) / snap_b,
        "school_meals_change": (
            w29
            * (r["school_meal_net_subsidy_2029"] - b["school_meal_net_subsidy_2029"])
        ).sum(),
        "wic_change": (pw * (r["wic_2029"] - b["wic_2029"])).sum(),
        "household_benefits_change": (
            hw * (r["household_benefits_2029"] - b["household_benefits_2029"])
        ).sum(),
        "household_net_income_change": (
            hw * (r["household_net_income_2029"] - b["household_net_income_2029"])
        ).sum(),
        "tanf_units_baseline": (w29 * (b["tanf_2029"] > 0)).sum(),
        "tanf_units_modeled_or_reported": (
            w29 * ((b["tanf_2029"] > 0) | b["reported_tanf"])
        ).sum(),
    }
    cy = monthly_totals(runs, CY_MONTHS)
    s["participation_cy2029"] = {
        "avg_month_units": cy["units"],
        "avg_month_losers": cy["losers"],
        "avg_month_losers_share": cy["losers"] / cy["units"],
        "avg_month_losers_fail_income": cy["losers_income"],
        "avg_month_losers_fail_asset_only": cy["losers_asset"],
        "avg_month_losers_pass_all_tests": cy["losers_other"],
        "monthly_total_check": cy["cut"],
    }
    annual_b, annual_r = b["snap_2029"], r["snap_2029"]
    lose_all = (annual_b > 0) & (annual_r <= 0)
    any_month_lost = np.zeros_like(lose_all)
    size = b["spm_unit_size"].astype(float)
    size_num = size_den = 0.0
    people_losing_avg_month = 0.0
    for month in CY_MONTHS:
        m = runs.month(month)
        any_month_lost |= m["lose"]
        size_num += (m["w"] * size * m["part"]).sum()
        size_den += (m["w"] * m["part"]).sum()
        people_losing_avg_month += (m["w"] * size * m["lose"]).sum() / 12
    partial = any_month_lost & ~lose_all
    s["participation_cy2029"].update(
        {
            "units_losing_all_year": (w29 * lose_all).sum(),
            "avg_annual_loss_losing_all": (w29 * (annual_b - annual_r) * lose_all).sum()
            / (w29 * lose_all).sum(),
            "units_losing_part_year": (w29 * partial).sum(),
            "avg_people_per_participating_unit": size_num / size_den,
            "people_in_units_losing_all_year": (w29 * size * lose_all).sum(),
            "people_in_losing_units_avg_month": people_losing_avg_month,
        }
    )

    # Poverty, calendar 2029 -----------------------------------------------
    s["poverty_cy2029"] = poverty_table(runs, pw)
    s["poverty_entry_by_test_cy2029"] = poverty_entry_by_test(runs)

    # Deciles ---------------------------------------------------------------
    decile = b["household_income_decile_2029"]
    d_net = r["household_net_income_2029"] - b["household_net_income_2029"]
    people = b["household_count_people"].astype(float)
    spm_count = runs.household_spm_count()
    rows = []
    for d in range(1, 11):
        g = decile == d
        losing = g & (d_net < -1)
        rows.append(
            {
                "decile": d,
                "households": (hw * g).sum(),
                "avg_change_per_household": (hw * d_net * g).sum() / (hw * g).sum(),
                "pct_change_net_income": (hw * d_net * g).sum()
                / (hw * b["household_net_income_2029"] * g).sum(),
                "share_people_in_losing_households": (hw * people * losing).sum()
                / (hw * people * g).sum(),
                "share_losing_households_with_2plus_spm_units": (
                    hw * losing * (spm_count >= 2)
                ).sum()
                / max((hw * losing).sum(), 1e-9),
            }
        )
    deciles = pd.DataFrame(rows)
    s["deciles_negative_income_households"] = (hw * (decile < 1)).sum()
    s["deciles_negative_income_change"] = (hw * d_net * (decile < 1)).sum()

    # States, calendar 2029 -------------------------------------------------
    state_rows = []
    for st in sorted(set(state)):
        mask = (state == st).astype(float)
        tot = monthly_totals(runs, CY_MONTHS, mask=mask)
        sb_ = (w29 * b["snap_2029"] * mask).sum()
        sr_ = (w29 * r["snap_2029"] * mask).sum()
        state_rows.append(
            {
                "state": st,
                "snap_baseline": sb_,
                "snap_change": sr_ - sb_,
                "snap_change_pct": (sr_ - sb_) / sb_ if sb_ else 0.0,
                "avg_month_units": tot["units"],
                "avg_month_losers": tot["losers"],
                "share_units_losing": tot["losers"] / tot["units"]
                if tot["units"]
                else 0.0,
            }
        )
    states = pd.DataFrame(state_rows)
    bbce = set(params.loc[params["has_bbce_2029_07_01"].astype(bool), "state"])
    states["bbce_2029"] = states["state"].isin(bbce)
    groups_by_bbce = {}
    for flag, name in ((True, "bbce"), (False, "non_bbce")):
        g = states[states["bbce_2029"] == flag]
        groups_by_bbce[name] = {
            "jurisdictions": int(len(g)),
            "states": sorted(g["state"]) if not flag else None,
            "snap_baseline": g["snap_baseline"].sum(),
            "snap_change": g["snap_change"].sum(),
            "snap_change_pct": g["snap_change"].sum() / g["snap_baseline"].sum(),
            "share_units_losing": g["avg_month_losers"].sum()
            / g["avg_month_units"].sum(),
        }
    s["states_by_bbce"] = groups_by_bbce
    top5 = states.nsmallest(5, "snap_change")
    s["top5_states"] = {
        "states": list(top5["state"]),
        "snap_change": list(top5["snap_change"]),
        "share_of_national_change": top5["snap_change"].sum()
        / states["snap_change"].sum(),
    }

    # Assets of participating units, average month of 2029 ---------------------
    limits = run_config.asset_limits(CY_MONTHS)
    s["standard_asset_limit_by_month"] = limits
    s["participants_above_standard_asset_limit_share"] = share_above(runs, limits)

    # Fiscal 2029 and comparison with USDA ----------------------------------
    fy = monthly_totals(runs, FY_MONTHS)
    everywhere = national(runs, usda["baseline_benefits_fy2029"])
    fy_x = monthly_totals(runs, FY_MONTHS, mask=like_usda)
    rep = b["reported_snap"].astype(float)
    fy_rep = monthly_totals(runs, FY_MONTHS, mask=like_usda * rep)
    fy_nonrep = monthly_totals(runs, FY_MONTHS, mask=like_usda * (1 - rep))
    months_fy = len(FY_MONTHS)
    s["fy2029"] = {
        "all": everywhere,
        "excluding_ak_ar": {
            "cut": fy_x["cut"],
            "avg_month_losers": fy_x["losers"],
            "avg_month_units": fy_x["units"],
            "baseline_snap": fy_x["baseline_snap"],
            "group_unit_shares": fy_x["group_units"] / fy_x["units"],
            "group_benefit_shares": fy_x["group_baseline_snap"] / fy_x["baseline_snap"],
            "avg_monthly_benefit_by_group": fy_x["group_baseline_snap"]
            / (fy_x["group_units"] * months_fy),
            "avg_monthly_benefit_all": fy_x["baseline_snap"]
            / (fy_x["units"] * months_fy),
            "loser_shares": {
                "income": fy_x["losers_income"] / fy_x["units"],
                "asset": fy_x["losers_asset"] / fy_x["units"],
                "other": fy_x["losers_other"] / fy_x["units"],
            },
            # Current-rules benefit of units that lose SNAP, by the federal
            # test they fail.
            "avg_monthly_benefit_losers": {
                "income": fy_x["loser_group_baseline_snap"][0]
                / (fy_x["losers_income"] * months_fy),
                "asset": fy_x["loser_group_baseline_snap"][1]
                / (fy_x["losers_asset"] * months_fy),
            },
            "jurisdictions": int(len(np.unique(state[like_usda > 0]))),
        },
        "reported_snap_share_of_units": fy_rep["units"] / fy_x["units"],
        "loss_rate_reporters": fy_rep["losers"] / fy_rep["units"],
        "loss_rate_selected": fy_nonrep["losers"] / fy_nonrep["units"],
    }

    # Take-up flags in the dataset ------------------------------------------
    # Microcosm flags every CPS SNAP reporter, and flags non-reporters at a
    # state rate set to USDA's FY2024 caseload over the weighted units it found
    # eligible, capped at 1. Where the cap binds, every unit is flagged.
    flag = take_up_flags(b["spm_unit_id"])
    reporter = b["reported_snap"].astype(bool)
    saturated = sorted(
        str(st) for st in np.unique(state) if flag[(state == st) & ~reporter].all()
    )
    sat = np.isin(state, saturated).astype(float)
    fy_sat = monthly_totals(runs, FY_MONTHS, mask=like_usda * sat)
    fy_sat_nonrep = monthly_totals(runs, FY_MONTHS, mask=like_usda * sat * (1 - rep))
    rep_units = rep_paid = unflagged_participants = 0.0
    for m in map(runs.month, FY_MONTHS):
        w = m["w"].astype(float) * like_usda * rep
        rep_units += w.sum()
        rep_paid += (w * m["part"]).sum()
        unflagged_participants += (m["part"] & ~flag).sum()
    s["take_up_fy2029_excluding_ak_ar"] = {
        "reporters_flagged_share": flag[reporter].mean(),
        "participants_without_flag": int(unflagged_participants),
        "reporters_receiving_snap_share": rep_paid / rep_units,
        "all_flagged_jurisdictions": saturated,
        "all_flagged_caseload_share": fy_sat["units"] / fy_x["units"],
        "all_flagged_selected_caseload_share": fy_sat_nonrep["units"]
        / fy_nonrep["units"],
    }

    H, B = usda["baseline_households_fy2029"], usda["baseline_benefits_fy2029"]
    t = usda["shares"]
    # USDA's fiscal 2029 average benefit, overall and for the households it
    # projects to lose SNAP (its Table 7 benefit share over household share).
    usda_avg = B / (H * 12)
    s["usda_implied_avg_monthly_benefit_fy2029"] = {
        "all": usda_avg,
        "income": usda_avg * t["income_benefits"] / t["income_households"],
        "asset": usda_avg * t["asset_benefits"] / t["asset_households"],
    }
    s["take_up_fy2029_excluding_ak_ar"]["all_flagged_jurisdictions_in_comparison"] = [
        st for st in saturated if st not in NOT_IN_USDA_DATA
    ]
    # Bridge from PolicyEngine's calendar-2029 estimate to USDA's.
    bridge = []
    bridge.append(("PolicyEngine, calendar 2029", snap_r - snap_b, cy["losers"]))
    bridge.append(("Fiscal 2029", -fy["cut"], fy["losers"]))
    bridge.append(("Exclude Alaska and Arkansas", -fy_x["cut"], fy_x["losers"]))
    hh_rate = fy_x["losers"] / fy_x["units"]
    ben_rate = fy_x["cut"] / fy_x["baseline_snap"]
    bridge.append(
        ("PolicyEngine loss rates on USDA's baseline", -B * ben_rate, H * hh_rate)
    )
    rep_hh = {
        "income": fy_rep["losers_income"] / fy_rep["units"],
        "asset": fy_rep["losers_asset"] / fy_rep["units"],
        "other": fy_rep["losers_other"] / fy_rep["units"],
    }
    rep_ben = {
        "income": fy_rep["loser_group_cut"][0] / fy_rep["baseline_snap"],
        "asset": fy_rep["loser_group_cut"][1] / fy_rep["baseline_snap"],
        "other": fy_rep["loser_group_cut"][2] / fy_rep["baseline_snap"],
    }
    bridge.append(
        (
            "Composition of households that reported SNAP",
            -B * sum(rep_ben.values()),
            H * sum(rep_hh.values()),
        )
    )
    bridge.append(
        (
            "USDA's income-limit group shares",
            -B * (t["income_benefits"] + rep_ben["asset"] + rep_ben["other"]),
            H * (t["income_households"] + rep_hh["asset"] + rep_hh["other"]),
        )
    )
    bridge.append(
        (
            "USDA's asset-only group shares",
            -B * (t["income_benefits"] + t["asset_benefits"] + rep_ben["other"]),
            H * (t["income_households"] + t["asset_households"] + rep_hh["other"]),
        )
    )
    bridge.append(
        (
            "USDA RIA, fiscal 2029",
            -usda["benefit_reduction_fy2029"],
            usda["households_losing_fy2029"],
        )
    )
    s["bridge"] = [
        {"step": a, "snap_change": c, "avg_month_households_losing": h}
        for a, c, h in bridge
    ]
    s["bridge_components"] = {
        "reporters_households": rep_hh,
        "reporters_benefits": rep_ben,
    }

    # Reweighted caseload (fiscal 2029, excluding Alaska and Arkansas) -------------------
    shares = fy_x["group_units"] / fy_x["units"]
    targets = np.array(
        [
            t["income_households"],
            t["asset_households"],
            1 - t["income_households"] - t["asset_households"],
        ]
    )
    mult = reweight_multipliers(shares, targets)
    rw = monthly_totals(
        runs,
        FY_MONTHS,
        mask=like_usda,
        multiplier=lambda m: np.where(m["part"], mult[m["group"]], 1.0),
    )
    s["reweighted_fy2029_excluding_ak_ar"] = {
        "multipliers": dict(zip(GROUPS, mult)),
        "pe_group_shares": dict(zip(GROUPS, shares)),
        "targets": dict(zip(GROUPS, targets)),
        "avg_month_units": rw["units"],
        "reweighted_group_shares": dict(zip(GROUPS, rw["group_units"] / rw["units"])),
        "cut": -rw["cut"],
        "avg_month_losers": rw["losers"],
        "scaled_to_usda_caseload": {
            "cut": -rw["cut"] * H / rw["units"],
            "avg_month_losers": rw["losers"] * H / rw["units"],
        },
    }

    # At USDA's shares of units losing SNAP (fiscal 2029, all states) ----------
    unit_mult, reweighting = usda_share_multipliers(
        runs, (t["income_households"], t["asset_households"])
    )
    at_usda = monthly_totals(runs, FY_MONTHS, multiplier=lambda m: unit_mult)
    s["usda_shares_fy2029"] = {
        **reweighting,
        **losses(at_usda),
        "baseline_snap": at_usda["baseline_snap"],
        "cut": at_usda["cut"],
    }
    # These weights change the baseline rates too, so the table has its own.
    s["poverty_cy2029_at_usda_shares"] = poverty_table(
        runs, pw * unit_mult[runs.person_spm_index()]
    )

    # States, fiscal 2029 ---------------------------------------------------
    usda_list = json.loads(run_config.USDA_LIMITS.read_text())
    states_fy = state_table(
        runs, state, params, usda["state_share_losing"], usda_list["states"]
    )
    s["top_states_fy2029"] = top_states(states_fy)

    # Who loses SNAP, and the net income practice ----------------------------
    def net_practice() -> dict:
        listed = net_practice_states(bbce)
        out = net_income_practice(runs, state, listed, usda["baseline_benefits_fy2029"])
        if not listed and out["all"] != everywhere:
            raise ValueError("an empty net practice list changed the main results")
        return out

    details = {
        "household_types_fy2029": lambda: household_types(runs),
        "one_person_units_18_59_fy2029": lambda: one_person_units(runs),
        "school_children_losing_snap_fy2029": lambda: school_children_losing_snap(runs),
        "net_income_practice_fy2029": net_practice,
    }
    if details.keys() != DETAIL_OUTPUTS.keys():
        raise ValueError("DETAIL_OUTPUTS must name every output that needs new arrays")
    s |= {name: make() for name, make in details.items() if name not in missing}
    s["unavailable_outputs"] = missing

    # Correlation with USDA's state shares, where USDA gives them ------------
    usda_states = usda.get("state_share_losing") or {}
    if usda_states:
        merged = states.set_index("state").join(
            pd.Series(usda_states, name="usda"), how="inner"
        )
        # Compare only states where both show losses: USDA prints zero for
        # Alaska and Arkansas because its data predate their BBCE policies.
        merged = merged[(merged["share_units_losing"] > 0) & (merged["usda"] > 0)]
        s["state_correlation_with_usda"] = {
            "n": len(merged),
            "pearson": float(merged["share_units_losing"].corr(merged["usda"])),
        }

    run_config.publish(
        run_config.SUMMARY,
        {**stamp, "unavailable_outputs": missing},
        {
            "summary.json": lambda p: p.write_text(
                json.dumps(to_jsonable(s), indent=2)
            ),
            "states.csv": lambda p: states.to_csv(p, index=False),
            "states_fy2029.csv": lambda p: states_fy.to_csv(p, index=False),
            "states_fy2029_notes.md": lambda p: p.write_text(
                state_notes(everywhere, usda_list, stamp["run_utc"])
            ),
            "deciles.csv": lambda p: deciles.to_csv(p, index=False),
        },
    )
    print(
        json.dumps(
            to_jsonable({k: s[k] for k in ("budget_cy2029", "participation_cy2029")}),
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
