"""Check three independent returns for the frozen 240-item evaluation pilot."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from .production_blind_ratings import audit, read_rows

CASE = "blind_sample_id"
RATING = "score_1_5"
REQUIRED = (CASE, "rater_id", RATING, "rubric_version", "evidence_status", "evidence_reference")


def load_roster(pilot):
    chosen = json.loads((pilot / "evaluator" / "selected.json").read_text())
    manifest = json.loads((pilot / "manifest.json").read_text())
    keys = {r[CASE] for r in chosen}
    digest = hashlib.sha256("".join(sorted(keys)).encode()).hexdigest()
    if len(chosen) != 240 or len(keys) != 240 or digest != manifest["selection_sha256"]:
        raise ValueError("Frozen case identity or coverage differs from the pilot manifest")
    counts = Counter(r["split"] for r in chosen)
    if counts != {"calibration": 60, "test": 180}:
        raise ValueError("Unexpected calibration/test coverage")
    groups = {split: {r["group"] for r in chosen if r["split"] == split} for split in counts}
    if any(not g for values in groups.values() for g in values) or groups["calibration"] & groups["test"]:
        raise ValueError("Invalid or overlapping evaluation groups")
    return chosen, keys, digest


def inspect_returns(returns, keys, rubric, assigned_raters=None):
    rows, identities, progress = [], set(), []
    for index, file in enumerate(returns):
        if not file.is_file():
            progress.append({"submitted": False, "valid_scores": 0, "unscored": 240})
            continue
        data = read_rows(file, REQUIRED)
        if any(None in d or any(d[k] is None for k in REQUIRED) for d in data):
            raise ValueError("Malformed return row")
        ids = [row[CASE] for row in data]
        if len(ids) != len(set(ids)) or not set(ids) <= keys:
            raise ValueError("Return contains duplicate or unknown sample IDs")
        if any(row["rubric_version"] != rubric for row in data):
            raise ValueError("Return uses a different rubric version")
        scored = [row for row in data if row[RATING]]
        raters = {row["rater_id"].strip() for row in scored}
        if len(raters) > 1 or "" in raters or raters & identities:
            raise ValueError("Each return must identify one distinct reviewer")
        if any(row[RATING] not in {"1", "2", "3", "4", "5"} or not row["evidence_reference"].strip()
               for row in scored):
            raise ValueError("Scores require an ordinal value and a trace evidence reference")
        if assigned_raters and raters and raters != {assigned_raters[index]}:
            raise ValueError("A return does not match its assigned reviewer")
        identities.update(raters)
        rows.extend(scored)
        progress.append({"submitted": True, "valid_scores": len(scored), "unscored": 240 - len(scored)})
    return rows, progress


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pilot", type=Path)
    p.add_argument("returns", type=Path, nargs=3)
    p.add_argument("--rubric-version", required=True)
    p.add_argument("--private-reference", type=Path)
    args = p.parse_args()
    chosen, keys, digest = load_roster(args.pilot)
    assignment_file = args.pilot / "evaluator" / "independent-assignment.json"
    assignments = None
    if assignment_file.is_file():
        assignment = json.loads(assignment_file.read_text())
        if assignment["selection_sha256"] != digest:
            raise ValueError("Assignment was issued for another cohort")
        assignments = [assignment["assignments"][f"rater-{i}"] for i in range(1, 4)]
        if len(set(assignments)) != 3 or not all(a and a == a.strip() for a in assignments):
            raise ValueError("Assignment needs three distinct, non-empty reviewer identifiers")
    scores, progress = inspect_returns(args.returns, keys, args.rubric_version, assignments)
    out = {
        "scope": "240_case_blind_pilot",
        "selection_sha256": digest,
        "counts": progress,
        "rating_count": len(scores),
        "expected": 720,
        "complete": len(scores) == 720,
        "mapped_to_assignment": assignments is not None,
    }
    if out["complete"]:
        roster = [{CASE: r[CASE], "split": r["split"], "type": r["provisional_type"]} for r in chosen]
        out["agreement"], references = audit(roster, scores, args.rubric_version, allow_provisional=True)
        if args.private_reference is not None:
            import os
            with os.fdopen(os.open(args.private_reference, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as f:
                json.dump(references, f, ensure_ascii=False, indent=2)
                f.write("\n")
    print(json.dumps(out, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
