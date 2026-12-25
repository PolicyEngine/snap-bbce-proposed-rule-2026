# SNAP broad-based categorical eligibility: USDA's 2026 proposed rule

PolicyEngine's estimates of USDA's proposed rule "Supplemental Nutrition Assistance Program: Reforming Categorical Eligibility" (91 FR 72454, November 10, 2026). The rule removes broad-based categorical eligibility (BBCE): households that qualify for SNAP only through a non-cash TANF benefit would have to pass the federal gross income, net income and asset tests.

## The reform

PolicyEngine-US lists the programs that confer SNAP categorical eligibility in `gov.usda.snap.categorical_eligibility`: `ssi`, `is_tanf_non_cash_eligible` (BBCE) and `tanf`. The rule is the parametric reform that drops BBCE from that list:

```python
{"gov.usda.snap.categorical_eligibility": {"2026-01-01.2100-12-31": ["ssi", "tanf"]}}
```

Some dataset files record whether each unit reported SNAP in the survey (`receives_snap`). WIC, school meals and a few other programs read that answer, and a reform can't change it, so units would keep those benefits after losing SNAP. Both scenarios therefore leave it out of the simulation. Reported TANF receipt (`receives_tanf`) stays in: the proposal keeps categorical eligibility for units that receive TANF cash. `REPORTED_RECEIPT` in `scripts/run_config.py` lists these choices, and a run stops if the dataset has another `receives_` column.

## Data and versions

- policyengine 6.22.2 and policyengine-us 2.171.3 with the Indiana, Louisiana and Ohio BBCE rules from [PolicyEngine/policyengine-us#11969](https://github.com/PolicyEngine/policyengine-us/pull/11969), cherry-picked onto the 2.171.3 release as commit `9f3b8f3653f` (branch `snap-bbce-post-2.171.3-state-fix`; `pyproject.toml`, `uv.lock`). Indiana ends BBCE from July 2026, Louisiana applies the federal SNAP asset limits to BBCE households from November 15, 2026, and Ohio's BBCE gross income limit is 200% of the poverty guideline for every assistance group from October 2024. `scripts/bbce_params.py` writes each state's BBCE parameters in July 2029 to `sources/pe-us-2.171.3-bbce-params-2029-07.csv`, which `scripts/summarize.py` reads.
- PolicyEngine's certified US microdata, build `populace-us-2024-spm-20260915` (SHA-256 `6496cc43…5aee84`). `scripts/run_scenarios.py` checks the hash before each run. policyengine.py 6.22.2 certifies this file for an older policyengine-us, so the scripts pass the file explicitly rather than through the managed route.
- USDA's Regulatory Impact Analysis (docket FNA-2026-0661-0002) and the Federal Register notice, in `sources/`. `sources/usda_inputs.json` holds the RIA figures the comparison uses, with page references.

## Known gap: net income tests in eight states

Under our reading of federal rules, BBCE households don't have to meet the net income limit ([7 CFR 273.9(a)](https://www.ecfr.gov/current/title-7/section-273.9#p-273.9(a))) unless the state counts net income in deciding who becomes BBCE. In 2029 the model these runs use departs from that reading in eight states:

- It applies a net income test to every BBCE household in Arkansas, Hawaii, Louisiana, North Dakota and Rhode Island, and to Alabama households in which every member is elderly or disabled, including those at or below 130% of the poverty guideline. Alabama makes net income a condition of BBCE only for such households above 130%, up to its 200% limit ([Food Assistance Program Policy Manual, section 210(B)](https://apps.dhr.alabama.gov/POE/chapters/Chapter%202.pdf#page=29)). Its manual also tells caseworkers to deny BBCE households over the net limit ([section 210, page 31](https://apps.dhr.alabama.gov/POE/chapters/Chapter%202.pdf#page=31)), but we read the federal rule as exempting households that qualify at or below 130%. The model therefore leaves out some units that qualify for SNAP under our reading and would lose it under the proposal.
- It applies Nebraska's and Oklahoma's tests only to households with an elderly or disabled member. From May 26, 2021, Nebraska's legislature raised the BBCE gross income limit to 165% of the poverty guideline but left the net income limit in place ([Neb. Rev. Stat. 68-1017.02(3)(b)(ii)](https://nebraskalegislature.gov/laws/statutes.php?statute=68-1017.02)), so the model counts some Nebraska units as losing SNAP that don't qualify today. We read Oklahoma's rules the same way from October 2, 2023, but the runs have no Oklahoma BBCE units over the net limit.

We estimate the effect with `scripts/net_test_gap.py`. In 27 states and the District of Columbia whose BBCE programs have gross income limits of at least 185% of the guideline and no asset limit or net income test, we count the SNAP units that only BBCE makes eligible and that fail the net test, and divide by all other SNAP units. We apply that ratio to each target state's SNAP units, which include none that fail the test. Louisiana applies the federal asset limits to BBCE households, so for Louisiana we take both the ratio and the target units among units that pass the federal asset test. Arkansas's gross limits are 130% of the guideline, and 165% for households with an elderly or disabled member, so for Arkansas we take them among units that pass the federal gross income test or are exempt from it. That pool runs up to 200% for households with an elderly or disabled member, where Arkansas stops at 165%, and has no asset limit, where the model applies Arkansas's $5,500 limit. Both differences may make the Arkansas unit count lean high; the direction for lost benefits is unclear. We count the Nebraska units directly from the runs.

In fiscal 2029, we estimate that about 127,000 more units would lose SNAP in an average month, with $86 million more in lost benefits. Those are 1.5% of the units and 0.3% of the benefits lost nationally, Alaska and Arkansas included. With one comparison state left out at a time, the estimate ranges from 120,000 to 132,000 units and from $77 million to $90 million. With separate ratios for units that pass or are exempt from the federal gross income test and for units that fail it, the estimate rises to 172,000 units (2.0%) and $122 million (0.4%).

For Alabama we report a sensitivity scenario. We can't separate Alabama's households at or below 130% of the guideline from those above in the saved results, so in the scenario we apply the ratio to every modeled Alabama SNAP unit in which all members are elderly or disabled, judged by a proxy from the dataset. That includes units above 130%, which face the net income test under our reading. We estimate 16,000 more units and $5 million when we count a member as elderly or disabled if they are 60 or older or receive Social Security disability benefits, and 18,000 units and $6 million when we also count members who meet SSI's disability criteria. Neither proxy covers every category the model treats as disabled.

We'll replace these estimates with a rerun on a policyengine-us release that has the corrected state rules ([PolicyEngine/policyengine-us#11339](https://github.com/PolicyEngine/policyengine-us/pull/11339), [#11904](https://github.com/PolicyEngine/policyengine-us/pull/11904), [#11908](https://github.com/PolicyEngine/policyengine-us/pull/11908) and [#12661](https://github.com/PolicyEngine/policyengine-us/pull/12661)).

## Known gap: Iowa and South Carolina limits

Iowa limits BBCE households' assets to $15,000 from June 1, 2025 ([441 IAC 48.2(2)](https://www.legis.iowa.gov/docs/aco/arc/9065C.pdf#page=2)). South Carolina applies its gross income limit of 130% of the poverty guideline to every BBCE household, including those in which every member is elderly or disabled ([South Carolina SNAP Manual, section 4.1(D)](https://dss.sc.gov/media/llodk0kb/snap-manual-volume-73.pdf#page=43)). The model these runs use applies no BBCE asset limit in Iowa and a 200% limit to South Carolina households in which every member is elderly or disabled, so it counts some units in these states as losing SNAP that don't qualify today.

With the limits, the model would drop only units that lose SNAP in these two states. In an average month of fiscal 2029 they total 110,000 units (1.3% of the national total), with $485 million of the lost benefits (1.7%), so with the limits our national estimates would fall by no more than that. We'll replace this bound with a rerun on policyengine-us 2.238.3 or later, which has both limits.

## Run

```bash
uv sync
(
set -e
.venv/bin/python -I scripts/run_scenarios.py check
.venv/bin/python -I scripts/bbce_params.py
.venv/bin/python -I scripts/households.py
for s in baseline reform baseline_all_heating reform_all_heating; do for p in fy2028 cy2029; do
  .venv/bin/python -I scripts/run_scenarios.py $s $p
done; done
.venv/bin/python -I scripts/summarize.py
.venv/bin/python -I scripts/utility_ends.py
.venv/bin/python -I scripts/net_test_gap.py
.venv/bin/python -I scripts/post_charts.py
.venv/bin/python -I -m pytest tests
.venv/bin/python -I scripts/stamp.py
)
```

The parentheses and `set -e` stop the whole sequence at the first failure. If `bbce_params.py` changes the table or its record in `sources/`, commit them before the next step: the national runs and `stamp.py` refuse uncommitted code or inputs.

`sources/run_config.json` names the model commit and the dataset. The scripts stop before a simulation starts if the installed policyengine-us, the dataset file or its columns don't match. The national runs also stop first if the model lacks a variable they save about SNAP units, or defines it for another entity or period. The model check compares every installed policyengine-us file except tests with that commit in a local clone, whose path `POLICYENGINE_US_REPO` can set.

Each script writes a record with its results (`results/run_*.json` or `results/record_*.json`): the model, the dataset, and the hashes of the scripts that made them and of the files it read and wrote. `STEPS` in `scripts/run_config.py` lists every record and what it must describe. Before a script uses another's files, it checks that step and every step before it, so an interrupted run, an older file or a changed script stops the sequence. A run that fails leaves the last finished results in place. If it's cut off in the moment when the new files replace the old ones, the next step refuses them and that run has to be repeated.

Run one process at a time in `results/` and in `batches/`, and don't edit the scripts while one is running. Before you change the model or dataset in `sources/run_config.json`, move `results/` and `batches/` somewhere else and start with empty folders: `stamp.py` refuses files that the new release's steps don't write.

A result must come from the current version of its own script and of `run_config.py`. If you change `run_config.py`, `run_scenarios.py` or `bbce_params.py`, run the steps that use it again. `run_config.py` is part of every step. Changing `summarize.py` doesn't affect the national runs.

`net_test_gap.py` corrects policyengine-us 2.171.3 only. With a later release it does nothing, and the other steps don't expect its results.

Each national run needs up to about 20 GB of memory. One process per simulated year keeps each run under that.

A larger dataset can run in household batches. Set `"households_per_batch"` in `sources/run_config.json`; the dataset's own household count then sets the number of batches, which `batches.py count` prints. If it prints more than 1, replace the loop above with:

```bash
.venv/bin/python -I scripts/batches.py split
n=$(.venv/bin/python -I scripts/batches.py count)
for s in baseline reform baseline_all_heating reform_all_heating; do for p in fy2028 cy2029; do
  for b in $(seq "$n"); do
    .venv/bin/python -I scripts/run_scenarios.py $s $p $b
  done
  .venv/bin/python -I scripts/batches.py join $s $p
done; done
```

After an interruption, run the same commands again. A run that already has a good result stops within a minute or so, because it checks that result the way the next step would. To force a run again, delete its record first. `split` keeps files that are still right. If it has to write them again, finished batches still count as long as their rows haven't changed. If you change `guard` in `batches.py`, the check that stops a batch when a formula needs the whole population, delete `batches/run_*.json` so that every batch runs again.

Each batch holds whole households. That gives the same results as one run only if nothing depends on people in another household, so the scripts use policyengine-us's own checks for that: `split` stops if a link in the dataset crosses households, and a batch stops if a formula needs the whole population. Income deciles do need it, so the join computes them over all households with the model's own formula.

## Two ends for utility costs

The dataset has no heating, cooling or other utility costs. SNAP's full utility allowance lowers a unit's net income, and most states give it only for a heating or cooling cost. So the main runs give it to too few units. Those units usually have too high a net income and too little SNAP.

`baseline_all_heating` and `reform_all_heating` are the same two policies with a heating or cooling cost for every unit (`has_heating_cooling_expense`), which is too many. For most units, net income and the benefit should lie between the two ends. They may not where separate bills are worth more than the full allowance, as for a phone in Hawaii in policyengine-us 2.171.3, which has no full allowance there. The number of units that lose SNAP and the total cut may also lie outside.

The main results come from the runs on the data as it is. `scripts/utility_ends.py` writes both ends for fiscal 2029 to `results/utility_ends.json`. It calls them close if the second end's cut and units losing SNAP are within 5% of the first's, and the share of SNAP units losing SNAP because of income is within 1 percentage point. We set those limits before running either end.

## What the national runs save

Beside SNAP, the federal tests and the 2029 outcomes, each run saves what describes the units that lose SNAP. `run_scenarios.py` lists these variables in `ANNUAL_DETAILS`, `MEAL_TIERS` and `MONTHLY_DETAILS`, each with its entity:

- For each person: age, SNAP's disability flag, whether SNAP excludes the person from the unit, usual weekly hours, earned income, K-12 enrollment, Medicaid enrollment and monthly WIC.
- For each unit: monthly SNAP earned income, the income ratio that sets school meal tiers and the school meal take-up flag.
- For 2029, the lunch and breakfast tiers of each unit and child.

Both scenarios save WIC, Medicaid enrollment and the meal tiers, because the proposal can change them. Only the baseline saves the rest. Another run is the only way to get an array that wasn't saved.

## Outputs

- `results/example_earnings.csv`, `results/example_savings.csv` and `results/example_facts.json`: monthly SNAP in fiscal 2027 for a Philadelphia parent with children aged 6 and 9, who pays $1,500 a month in rent with utilities included. The script reads the federal limits from the model and adds points on each side of them.
- `results/summary.json`: national budget, participation, poverty, fiscal-year comparison with USDA, and the reweighted estimates. For fiscal 2029 and all states and DC, unless noted:
  - `fy2029.all`: units losing SNAP over income and over only assets, their average benefits and the cut from each group; the share of units over the asset limit, the share that SSI or TANF keeps categorically eligible, and the loss rates of units that reported SNAP and of the others.
  - `poverty_cy2029`: poverty rates and the people who enter or leave poverty in 2029, by age group. `sampled_units_changing` is the unweighted number of units with a member of the group who enters or leaves. A row that rests on few units is imprecise.
  - `household_types_fy2029`: the same split by USDA's household types. A unit's type depends on its members, so people whom SNAP excludes don't count. USDA's type for disabled people is `with_disabled_member_under_60`. `with_disabled_member` also counts the older SSI recipients whom SNAP treats as disabled, and the ranking of types leaves it out.
  - `one_person_units_18_59_fy2029`: units of one person aged 18 to 59, by whether the person worked in the year.
  - `school_children_losing_snap_fy2029`: children aged 5 to 17 in units losing SNAP, by family income.
  - `poverty_entry_by_test_cy2029`: people entering poverty in 2029, by the test their unit failed in the first month of 2029 in which it lost SNAP.
  - `usda_shares_fy2029` and `poverty_cy2029_at_usda_shares`: results when 5.4% of units lose SNAP over income and 11.5% over only assets, as USDA estimates. Each unit gets one weight for the year, and the caseload keeps its size. The script stops if the shares don't come out at USDA's. The weights change the baseline too, so the poverty table has its own baseline rates.
  - `net_income_practice_fy2029`: a sensitivity, described below.
  - `unavailable_outputs`: outputs that the runs lack arrays for.
- `results/states.csv` (calendar 2029), `results/states_fy2029.csv` and `results/deciles.csv`. The fiscal 2029 table has the split by test, the dollars, USDA's share, the state's BBCE rules in the model and the unweighted number of units that got SNAP, or lost it, in any month. Beside the model's gross income and asset limits it has the ones on [USDA's list](https://www.fna.usda.gov/snap/broad-based-categorical-eligibility), updated November 18, 2026 and copied to `sources/usda_listed_bbce_limits.json`, and marks each that differs.
- `results/states_fy2029_notes.md`: notes to go with that table. They give the versions behind it, the loss rates of units that reported SNAP and of the others in all states, and what each column means.
- `results/post_charts.json`: the data behind the post's charts.
- `results/net_test_gap.json`: the size of the net income test gap described above.
- `results/PROVENANCE.json`: every record above, written by `stamp.py` once it finds one complete set.

Runs from before the scripts saved these details can't give the household types, one-person units, school children or net income sensitivity. `summarize.py` names each output it can't make and the arrays it lacks, and leaves it out of `summary.json`; `stamp.py` then refuses the set.

### Net income practice

Some state manuals deny a household over the federal net income limit even when it has BBCE. `sources/net_practice_states.json` gives, for each such state, the smallest household size denied: three members in [Alabama](https://apps.dhr.alabama.gov/POE/chapters/Chapter%202.pdf#page=29) (section 210), [Georgia](https://pamms.dhs.ga.gov/dfcs/snap/3210/) (sections 3210 and 3610) and [New Mexico](https://www.law.cornell.edu/regulations/new-mexico/N-M-Admin-Code-SS-8.139.520.8) (8.139.520.8(C) NMAC), and one in [Arkansas](https://humanservices.arkansas.gov/wp-content/uploads/SNAP-Policy-Manual-07.01.2026.pdf#page=339) (sections 1920, 5200 and 7524.1). Arkansas's texts pull both ways. The manual exempts only categorically eligible households from the net income limit and says that TANF-funded benefits outside its list don't confer that status, while its [Appendix AA](https://humanservices.arkansas.gov/wp-content/uploads/SNAP-Appendices-10.01.2026.pdf#page=80) says that BBCE makes households categorically eligible. We found no record of what the state does in practice. In those states, `summarize.py` removes current-law SNAP from units that have at least that many members, fail the federal net income test and aren't categorically eligible through SSI or TANF, and computes the national results again. It's a sensitivity, not the main estimate, which never uses the list. An empty list must reproduce the main results exactly. A change to the list needs only `summarize.py` and the steps after it, not the national runs.

`tests/test_invariants.py` checks that the rule never raises SNAP, changes nothing in states without BBCE, changes SNAP only where categorical eligibility is lost, and that the state and decile tables add up to the national totals. `tests/test_summarize.py` checks every summary figure on made-up units with answers worked out by hand.
