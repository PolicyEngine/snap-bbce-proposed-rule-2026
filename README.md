# SNAP broad-based categorical eligibility: USDA's 2026 proposed rule

PolicyEngine's estimates of USDA's proposed rule "Supplemental Nutrition Assistance Program: Reforming Categorical Eligibility" (91 FR 72454, November 10, 2026). The rule removes broad-based categorical eligibility (BBCE): households that qualify for SNAP only through a non-cash TANF benefit would have to pass the federal gross income, net income and asset tests.

## The reform

PolicyEngine-US lists the programs that confer SNAP categorical eligibility in `gov.usda.snap.categorical_eligibility`: `ssi`, `is_tanf_non_cash_eligible` (BBCE) and `tanf`. The rule is the parametric reform that drops BBCE from that list:

```python
{"gov.usda.snap.categorical_eligibility": {"2026-01-01.2100-12-31": ["ssi", "tanf"]}}
```

## Data and versions

- policyengine 6.22.2 and policyengine-us 2.171.3 with the Indiana, Louisiana and Ohio BBCE rules from [PolicyEngine/policyengine-us#11969](https://github.com/PolicyEngine/policyengine-us/pull/11969), cherry-picked onto the 2.171.3 release as commit `9f3b8f3653f` (branch `snap-bbce-post-2.171.3-state-fix`; `pyproject.toml`, `uv.lock`). Indiana ends BBCE from July 2026, Louisiana applies the federal SNAP asset limits to BBCE households from November 15, 2026, and Ohio's BBCE gross income limit is 200% of the poverty guideline for every assistance group from October 2024. `scripts/bbce_params.py` writes each state's BBCE parameters in July 2029 to `sources/pe-us-2.171.3-bbce-params-2029-07.csv`, which `scripts/summarize.py` reads.
- PolicyEngine's certified US microdata, build `populace-us-2024-spm-20260915` (SHA-256 `6496cc43…5aee84`). `scripts/run_scenarios.py` checks the hash before each run. policyengine.py 6.22.2 certifies this file for an older policyengine-us, so the scripts pass the file explicitly rather than through the managed route.
- USDA's Regulatory Impact Analysis (docket FNA-2026-0661-0002) and the Federal Register notice, in `sources/`. `sources/usda_inputs.json` holds the RIA figures the comparison uses, with page references.

## Known gap: net income tests in four states

The model applies a net income test to BBCE households in Hawaii, Louisiana, North Dakota and Rhode Island, so it pays no SNAP to some households that receive it:

- Hawaii ended its test in February 2025 and North Dakota in November 2024. We corrected Hawaii's rule in [PolicyEngine/policyengine-us#11339](https://github.com/PolicyEngine/policyengine-us/pull/11339) and propose a correction for North Dakota in [PolicyEngine/policyengine-us#11904](https://github.com/PolicyEngine/policyengine-us/pull/11904).
- Louisiana and Rhode Island pay one- and two-person BBCE households the minimum benefit even when their net income exceeds the limit. We propose corrections for both states in [PolicyEngine/policyengine-us#11908](https://github.com/PolicyEngine/policyengine-us/pull/11908).

The runs here include none of these corrections. `scripts/net_test_gap.py` estimates what they leave out. It applies the share of SNAP units over the net limit in 27 states and the District of Columbia, whose BBCE programs have similar gross income limits but no asset limit or net income test, to the modeled caseloads of the four states. Louisiana applies the federal asset limits to BBCE households, so its share comes from units that pass the federal asset test.

In fiscal 2029, about 72,000 more units would lose SNAP in an average month (0.8% of the modeled total) and benefits would fall by about $31 million more (0.1%). Using the share from a single comparison state instead gives between 30,000 units and $9 million (Nevada) and 161,000 units and $54 million (Vermont).

State sources conflict on larger BBCE households above the net limit in Louisiana and Rhode Island. Counting them too would raise the estimate to about 99,000 units (1.2%) and $73 million (0.3%).

## Known gap: Iowa and South Carolina limits

The runs predate two limits we added in [PolicyEngine/policyengine-us#12654](https://github.com/PolicyEngine/policyengine-us/pull/12654): Iowa's $15,000 asset limit for BBCE households, effective June 2025, and South Carolina's gross income limit of 130% of the poverty guideline, rather than 200%, for BBCE households in which every member is elderly or disabled, effective January 2021. The model therefore counts some units in these states as losing SNAP that don't qualify for it today.

Applying the limits can only remove units that lose SNAP in these two states. In an average month of fiscal 2029 they total 110,000 units (1.3% of the national total), with $485 million in benefits (1.7%), so the national estimates are too high by no more than that.

## Run

```bash
uv sync
.venv/bin/python -I scripts/households.py
for s in baseline reform; do for p in fy2028 cy2029; do
  .venv/bin/python -I scripts/run_scenarios.py $s $p
done; done
.venv/bin/python -I scripts/bbce_params.py
.venv/bin/python -I scripts/summarize.py
.venv/bin/python -I scripts/net_test_gap.py
.venv/bin/python -I scripts/post_charts.py
.venv/bin/python -I -m pytest tests
```

Each national run needs up to about 20 GB of memory. One process per simulated year keeps each run under that.

## Outputs

- `results/example_*.csv` and `results/example_facts.json`: the household examples.
- `results/summary.json`: national budget, participation, poverty, fiscal-year comparison with USDA, and the reweighted estimates.
- `results/states.csv` and `results/deciles.csv`.
- `results/post_charts.json`: the data behind the post's charts.
- `results/net_test_gap.json`: the size of the gap described below.

`tests/test_invariants.py` checks that the rule never raises SNAP, changes nothing in states without BBCE, changes SNAP only where categorical eligibility is lost, and that the state and decile tables add up to the national totals.
