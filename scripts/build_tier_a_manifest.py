#!/usr/bin/env python3
"""Build reproducible, leak-free Tier-A manifest (Verified-Mini 50 test + 40 stratified dev).

Strictly strips `patch`, `test_patch`, and `hints_text`.
"""

from __future__ import annotations

import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load_split(dataset_name: str, split: str):
    from datasets import DownloadConfig, load_dataset  # type: ignore[import-untyped]

    try:
        return load_dataset(dataset_name, split=split, download_config=DownloadConfig(local_files_only=True))
    except Exception:
        return load_dataset(dataset_name, split=split)


def _clean_row(row: dict, split: str) -> dict:
    repo = str(row["repo"]).strip()
    env_c = str(row.get("environment_setup_commit") or row.get("version") or repo).strip()
    return {
        "instance_id": str(row["instance_id"]).strip(),
        "repo": repo,
        "base_commit": str(row["base_commit"]).strip(),
        "problem_statement": str(row["problem_statement"]).strip(),
        "split": split,
        "env_key": f"{repo}@{env_c}" if env_c and env_c != repo else repo,
        "metadata": {
            "created_at": str(row.get("created_at") or ""),
            "version_tag": str(row.get("version") or ""),
        },
    }


def main() -> int:
    mini_ds = _load_split("MariusHobbhahn/swe-bench-verified-mini", "test")
    dev_cache = PROJECT_ROOT / "data" / "swebench_dev.jsonl"
    if dev_cache.is_file():
        dev_ds = [json.loads(ln) for ln in dev_cache.read_text(encoding="utf-8").splitlines() if ln.strip()]
    else:
        dev_ds = _load_split("princeton-nlp/SWE-bench", "dev")

    test_rows = [_clean_row(dict(r), "test") for r in mini_ds]
    test_ids = {r["instance_id"] for r in test_rows}
    assert len(test_rows) == 50

    # Stratified sampling of 40 dev tasks from official SWE-bench dev (zero overlap with test)
    dev_by_id = {str(r["instance_id"]): dict(r) for r in dev_ds if str(r["instance_id"]) not in test_ids}
    anchor_d1 = "pvlib__pvlib-python-1764"
    anchor_d2 = "marshmallow-code__marshmallow-1229"

    rng = random.Random(20261219)
    by_repo: dict[str, list[dict]] = defaultdict(list)
    for iid, row in sorted(dev_by_id.items()):
        if iid in (anchor_d1, anchor_d2):
            continue
        by_repo[str(row["repo"])].append(row)
    for repo in by_repo:
        rng.shuffle(by_repo[repo])

    d1_raw: list[dict] = [dev_by_id[anchor_d1]] if anchor_d1 in dev_by_id else []
    d2_raw: list[dict] = [dev_by_id[anchor_d2]] if anchor_d2 in dev_by_id else []

    repo_names = sorted(by_repo.keys())
    turn = 0
    while len(d1_raw) < 20 or len(d2_raw) < 20:
        progressed = False
        for repo in repo_names:
            if not by_repo[repo]:
                continue
            if turn % 2 == 0 and len(d1_raw) < 20:
                d1_raw.append(by_repo[repo].pop(0))
                progressed = True
            elif turn % 2 == 1 and len(d2_raw) < 20:
                d2_raw.append(by_repo[repo].pop(0))
                progressed = True
            elif len(d1_raw) < 20:
                d1_raw.append(by_repo[repo].pop(0))
                progressed = True
            elif len(d2_raw) < 20:
                d2_raw.append(by_repo[repo].pop(0))
                progressed = True
            turn += 1
        if not progressed:
            break

    d1_rows = [_clean_row(r, "dev_round_1") for r in d1_raw[:20]]
    d2_rows = [_clean_row(r, "dev_round_2") for r in d2_raw[:20]]

    all_rows = d1_rows + d2_rows + test_rows
    all_ids = [r["instance_id"] for r in all_rows]
    assert len(all_ids) == len(set(all_ids)) == 90, "Overlap or count mismatch!"

    # Double-check zero forbidden keys
    forbidden = {"patch", "test_patch", "hints_text"}
    for r in all_rows:
        assert not (forbidden & set(r.keys())), f"Leakage key found in {r['instance_id']}"

    out_dir = PROJECT_ROOT / "manifests"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "tier_a_verified_mini.jsonl"
    with out_file.open("w", encoding="utf-8", newline="\n") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Write manifest provenance README
    d1_repos = Counter(r["repo"] for r in d1_rows)
    d2_repos = Counter(r["repo"] for r in d2_rows)
    t_repos = Counter(r["repo"] for r in test_rows)
    readme = "\n".join(
        [
            "# Benchmark Manifests (Tier A — SWE-bench Verified-Mini)",
            "",
            "- **File**: `manifests/tier_a_verified_mini.jsonl` (generated deterministically by `scripts/build_tier_a_manifest.py`, seed=`20261219`)",
            "- **Zero Leakage**: All gold `patch`, `test_patch`, and `hints_text` fields are stripped at creation time.",
            "- **Zero Overlap**: `dev_round_1` (20), `dev_round_2` (20), and `test` (50) are strictly disjoint (`90` unique `instance_id`s).",
            "- **Total Official Runs**: `20 (V0 dev1) + 20 (V1 dev2) + 50 (V0 test) + 50 (V2 test) = 140` rows in `results.jsonl`.",
            "",
            "## Split Provenance",
            f"- `dev_round_1` (20 tasks, from `princeton-nlp/SWE-bench` `dev` split): {dict(sorted(d1_repos.items()))}",
            f"- `dev_round_2` (20 tasks, from `princeton-nlp/SWE-bench` `dev` split): {dict(sorted(d2_repos.items()))}",
            f"- `test` (50 tasks, full public `MariusHobbhahn/swe-bench-verified-mini`): {dict(sorted(t_repos.items()))}",
            "",
        ]
    )
    (out_dir / "README.md").write_text(readme, encoding="utf-8", newline="\n")
    print(f"Wrote {len(all_rows)} leak-free tasks -> {out_file}")
    print("Splits:", Counter(r["split"] for r in all_rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
