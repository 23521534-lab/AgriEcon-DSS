# Research fixture data notice

These CSV files are illustrative research fixtures, not validated field recommendations.

- `research_fixture_user_candidates.csv` has been reconciled with the current engine policy: HC02 and HC04 are `PENDING`, `feasibility_status` is `PENDING`, `feasible` is `false`, and `fixture_only` is `true`.
- `research_fixture_user_ranked.csv` intentionally contains headers only. The previous precomputed Rice `FEASIBLE` row was stale and contradicted the current pending-constraint policy. No precomputed ranked result is endorsed.
- Exploratory rankings generated dynamically by `engine.py` are conditional research outputs only. They do not constitute HC02/HC04 approval, feasibility approval, or field validation.
- `yield_crop_feasibility.csv` records missing A2 mapping / exploratory-only status for several crops. Do not interpret it as confirmed agronomic comparability.

The live application should generate its exploratory result from the supplied model and reference tables, not from these fixture CSVs.
