"""Validate independent E1 rating-file coverage and compute ordinal agreement."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import median

from .score_micro import file_digest


def read_rows(path, required):
    with path.open(encoding="utf-8", newline="") as fd:
        reader = csv.DictReader(fd)
        fields = reader.fieldnames or []
        if len(fields) != len(set(fields)) or not set(required).issubset(fields):
            raise ValueError(f"missing or duplicate CSV columns in {path.name}")
        return list(reader)


def audit(roster, ratings, rubric_version, *, allow_provisional=False):
    from krippendorff import alpha

    task_types = {"S", "J", "C"}
    if allow_provisional:
        task_types.update(("unresolved", "cross_root_review"))
    subjects = {}
    for row in roster:
        key = row["blind_sample_id"]
        if (not key or key in subjects or row["split"] not in {"calibration", "test"}
                or row["type"] not in task_types):
            raise ValueError("roster has an invalid ID, split or task type")
        subjects[key] = (row["split"], row["type"])
    if not subjects:
        raise ValueError("roster is empty")

    votes = defaultdict(dict)
    for row in ratings:
        key, rater, score = (row[field] for field in ("blind_sample_id", "rater_id", "score_1_5"))
        if key not in subjects or not rater or rater in votes[key]:
            raise ValueError("rating has an unknown sample, missing rater or duplicate vote")
        if row["rubric_version"] != rubric_version or score not in {"1", "2", "3", "4", "5"}:
            raise ValueError("ratings must use the frozen rubric and scores 1 to 5")
        votes[key][rater] = int(score)
    raters = sorted({rater for unit in votes.values() for rater in unit})
    if len(raters) != 3 or any(votes[key].keys() != set(raters) for key in subjects):
        raise ValueError("the three raters must each cover the frozen roster exactly once")

    strata = defaultdict(list)
    references = []
    for key, (split, kind) in subjects.items():
        values = [votes[key][rater] for rater in raters]
        strata[split].append(values)
        strata[f"{split}/{kind}"].append(values)
        references.append({"blind_sample_id": key, "split": split, "type": kind,
                           "ordinal_reference": median(values)})

    summaries = {}
    for key, values in sorted(strata.items()):
        meaningful = len(values) > 1 and len({value for row in values for value in row}) > 1
        statistic = float(alpha(reliability_data=list(zip(*values)),
                                value_domain=[1, 2, 3, 4, 5],
                                level_of_measurement="ordinal")) if meaningful else None
        if statistic is not None and not math.isfinite(statistic):
            statistic = None
        summaries[key] = {"units": len(values), "ordinal_alpha": statistic}
    return summaries, references


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roster", type=Path)
    parser.add_argument("ratings", type=Path)
    parser.add_argument("--rubric-version", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.rubric_version.strip():
        parser.error("rubric version must be non-empty")
    roster = read_rows(args.roster, ("blind_sample_id", "split", "type"))
    ratings = read_rows(args.ratings, ("blind_sample_id", "rater_id", "score_1_5", "rubric_version"))
    summaries, references = audit(roster, ratings, args.rubric_version)
    receipt = {
        "kind": "production_e1_blind_rating_file_audit",
        "is_deployment_result": False,
        "rubric_version": args.rubric_version,
        "roster_sha256": file_digest(args.roster), "ratings_sha256": file_digest(args.ratings),
        "program_sha256": file_digest(Path(__file__)), "scores": len(ratings),
        "strata": summaries, "reference_order": references,
    }
    with args.output.open("x", encoding="utf-8") as fd:
        json.dump(receipt, fd, sort_keys=True, indent=2, allow_nan=False)
        fd.write("\n")
    print(f"Validated {len(ratings)} ratings for {len(references)} frozen roster entries")


if __name__ == "__main__":
    main()
