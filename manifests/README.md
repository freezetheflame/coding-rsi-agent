# Benchmark Manifests (Tier A — SWE-bench Verified-Mini)

- **File**: `manifests/tier_a_verified_mini.jsonl` (generated deterministically by `scripts/build_tier_a_manifest.py`, seed=`20261219`)
- **Zero Leakage**: All gold `patch`, `test_patch`, and `hints_text` fields are stripped at creation time.
- **Zero Overlap**: `dev_round_1` (20), `dev_round_2` (20), and `test` (50) are strictly disjoint (`90` unique `instance_id`s).
- **Total Official Runs**: `20 (V0 dev1) + 20 (V1 dev2) + 50 (V0 test) + 50 (V2 test) = 140` rows in `results.jsonl`.

## Split Provenance
- `dev_round_1` (20 tasks, from `princeton-nlp/SWE-bench` `dev` split): {'marshmallow-code/marshmallow': 7, 'pvlib/pvlib-python': 1, 'pydicom/pydicom': 6, 'pyvista/pyvista': 6}
- `dev_round_2` (20 tasks, from `princeton-nlp/SWE-bench` `dev` split): {'marshmallow-code/marshmallow': 1, 'pvlib/pvlib-python': 7, 'pylint-dev/astroid': 6, 'sqlfluff/sqlfluff': 6}
- `test` (50 tasks, full public `MariusHobbhahn/swe-bench-verified-mini`): {'django/django': 25, 'sphinx-doc/sphinx': 25}
