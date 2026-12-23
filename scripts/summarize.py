"""Summarize the baseline and reform runs into every figure the post reports.

    .venv/bin/python -I scripts/summarize.py

Reads results/arrays_<scenario>_<part>.npz for both scenarios and both parts,
and sources/usda_inputs.json (figures from USDA's RIA), plus the take-up flag from
the hash-checked dataset file. Writes results/summary.json,
results/states.csv and results/deciles.csv, then results/record_summarize.json.
Stops unless all four runs finished on the configured model and dataset.

Terms:
- A SNAP unit is an SPM unit, PolicyEngine's SNAP household.
- A unit participates in a month when its baseline SNAP is positive.
- A unit loses SNAP in a month when it participates and its reform SNAP is zero.
- Federal test groups, from the baseline run's federal tests in that month:
  "income" fails the gross or net income test; "asset" passes both income
  tests and fails the asset test; "pass" passes all three.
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
ID_ARRAYS = (
    "spm_unit_id",
    "person_id",
    "household_id",
    "person_spm_unit_id",
    "person_household_id",
)


def key(month: str) -> str:
    return month.replace("-", "_")


@dataclass
class Runs:
    b: dict
    r: dict

    @classmethod
    def load(cls) -> "Runs":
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

        b, r = scenario("baseline"), scenario("reform")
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
    stamp = run_config.start(run_config.SUMMARY)
    params = bbce_params.read()
    runs = Runs.load()
    b, r = runs.b, runs.r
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
    pidx = runs.person_spm_index()
    age = b["age"]
    groups = {
        "all": np.ones_like(age, dtype=bool),
        "children_under_18": age < 18,
        "adults_18_64": (age >= 18) & (age < 65),
        "seniors_65_plus": age >= 65,
    }

    def poverty_table(weights):
        out = {}
        for measure, var in (
            ("spm", "spm_poverty_2029"),
            ("deep", "spm_deep_poverty_2029"),
        ):
            pb = b[var][pidx].astype(bool)
            pr = r[var][pidx].astype(bool)
            for name, g in groups.items():
                wg = weights * g
                out[f"{measure}_{name}"] = {
                    "baseline_rate": (wg * pb).sum() / wg.sum(),
                    "reform_rate": (wg * pr).sum() / wg.sum(),
                    "entering": (wg * (pr & ~pb)).sum(),
                    "exiting": (wg * (pb & ~pr)).sum(),
                    "population": wg.sum(),
                }
        return out

    s["poverty_cy2029"] = poverty_table(pw)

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
    fy_x = monthly_totals(runs, FY_MONTHS, mask=like_usda)
    rep = b["reported_snap"].astype(float)
    fy_rep = monthly_totals(runs, FY_MONTHS, mask=like_usda * rep)
    fy_nonrep = monthly_totals(runs, FY_MONTHS, mask=like_usda * (1 - rep))
    months_fy = len(FY_MONTHS)
    s["fy2029"] = {
        "all": {
            "cut": fy["cut"],
            "avg_month_losers": fy["losers"],
            "avg_month_units": fy["units"],
        },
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
    june = runs.month("2029-06")
    unit_mult = np.where(june["part"], mult[june["group"]], 1.0)
    s["reweighted_poverty_cy2029"] = poverty_table(pw * unit_mult[pidx])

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
        stamp,
        {
            "summary.json": lambda p: p.write_text(
                json.dumps(to_jsonable(s), indent=2)
            ),
            "states.csv": lambda p: states.to_csv(p, index=False),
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
