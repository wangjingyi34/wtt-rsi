"""Verify and summarise an article-disjoint SQuAD 2.0 transfer run."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import re
from statistics import fmean

METHODS = {
    "mean": lambda leaf: fmean(leaf),
    "critical_min": min,
}
CUTOFFS = (0.25, 0.5, 0.75, 1.0)
ROWS = Counter({("calibration", False): 20, ("calibration", True): 20,
                ("test", False): 40, ("test", True): 40})


def read_worker_log(path):
    result = defaultdict(list)
    for line in path.read_text().splitlines():
        for marker in re.finditer(r"WTT_SQUAD_(CASE|RECEIPT)=", line):
            value, _ = json.JSONDecoder().raw_decode(line[marker.end():])
            result[marker[1]].append(value)
    if len(result["RECEIPT"]) != 1:
        raise ValueError("A complete worker receipt is required")
    return result["CASE"], result["RECEIPT"][0]


def scores(rows, name):
    aggregate = METHODS[name]
    return [aggregate([fmean(leaf) for leaf in row["judge_leaves"]]) for row in rows]


def operating_point(rows, score, cutoff):
    pairs = list(zip(rows, score))
    pos = [s >= cutoff for r, s in pairs if r["exact"] == 1]
    neg = [s >= cutoff for r, s in pairs if r["exact"] == 0]
    if not pos or not neg:
        raise ValueError("Balanced accuracy requires both outcome classes")
    tpr, fpr = fmean(pos), fmean(neg)
    return {
        "tpr": tpr,
        "fpr": fpr,
        "balanced_accuracy": (tpr + 1 - fpr) / 2,
        "coverage": fmean(pos + neg),
    }


def evaluate(rows, method, fixed):
    cal = [r for r in rows if r["split"] == "calibration"]
    test = [r for r in rows if r["split"] == "test"]
    cal_scores = scores(cal, method)
    cutoff = fixed if fixed is not None else max(
        CUTOFFS, key=lambda cut: (operating_point(cal, cal_scores, cut)["balanced_accuracy"],
                                  -abs(cut - 0.5), -cut),
    )
    return {"threshold": cutoff, "calibration": operating_point(cal, cal_scores, cutoff),
            "test": operating_point(test, scores(test, method), cutoff)}


def verify(rows, receipt, frozen):
    ids = {r["id"] for r in rows}
    if len(rows) != 120 or len(ids) != 120:
        raise ValueError("Expected one observation per frozen example")
    if Counter((r["split"], r["source_unanswerable"]) for r in rows) != ROWS:
        raise ValueError("The balanced frozen cohorts changed")
    if frozen is not None:
        reference = json.loads(frozen.read_bytes())
        fields = ("id", "group", "split", "source_unanswerable")
        if ({tuple(r[k] for k in fields) for r in rows}
                != {tuple(r[k] for k in fields) for r in reference["cases"]}
                or receipt["source_sha256"] != reference["source_sha256"]):
            raise ValueError("Worker output differs from the frozen cases")
    groups = {split: {r["group"] for r in rows if r["split"] == split}
              for split in ("calibration", "test")}
    if groups["calibration"] & groups["test"]:
        raise ValueError("An article appears in both cohorts")
    for row in rows:
        leaf = row["judge_leaves"]
        if (row["exact"] not in (0, 1) or len(leaf) != 2
                or any(len(votes) != 2 or any(v not in (0, 1) for v in votes) for votes in leaf)):
            raise ValueError("Expected two rubric criteria with paired binary votes")
    actual = Counter(r["split"] for r in rows for _ in range(r["exact"]))
    counts = {split: actual[split] for split in groups}
    if receipt["actor_exact"] != counts:
        raise ValueError("Worker receipt disagrees with the case outcomes")
    return groups, counts


def paired_interval(test, mean_cutoff, gate_cutoff):
    groups = defaultdict(list)
    for row in test:
        groups[row["group"]].append(row)
    blocks = [groups[k] for k in sorted(groups)]
    rng = Random(17)
    draws = []
    for _ in range(2000):
        sampled = [row for block in rng.choices(blocks, k=len(blocks)) for row in block]
        if len({r["exact"] for r in sampled}) < 2:
            continue
        mean = operating_point(sampled, scores(sampled, "mean"), mean_cutoff)
        gate = operating_point(sampled, scores(sampled, "critical_min"), gate_cutoff)
        draws.append(gate["balanced_accuracy"] - mean["balanced_accuracy"])
    ordered = sorted(draws)
    return [ordered[int((len(ordered) - 1) * q)] for q in (0.025, 0.975)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Worker log or a previously verified observation JSON")
    parser.add_argument("--frozen", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.input.suffix == ".json":
        data = json.loads(args.input.read_text())
        rows, receipt = data["observations"], data["receipt"]
        source_hash = data["case_manifest_sha256"]
    else:
        rows, receipt = read_worker_log(args.input)
        if args.frozen is None:
            parser.error("--frozen is required when ingesting the worker log")
        source_hash = sha256(args.frozen.read_bytes()).hexdigest()
    groups, counts = verify(rows, receipt, args.frozen)
    test_rows = [r for r in rows if r["split"] == "test"]
    mean, gate = (evaluate(rows, method, None) for method in METHODS)
    result = {
        "scope": "separate_public_reading_comprehension_transfer",
        "case_manifest_sha256": source_hash,
        "receipt": receipt,
        "article_groups": {k: len(v) for k, v in groups.items()},
        "actor_exact": counts,
        "mean": mean,
        "critical_min": gate,
        "fixed_critical_min": evaluate(rows, "critical_min", 0.4),
        "min_minus_mean_balanced_accuracy_ci95": paired_interval(
            test_rows, mean["threshold"], gate["threshold"]
        ),
        "observations": sorted(rows, key=lambda r: r["id"]),
    }
    encoded = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(encoded)
    else:
        print(encoded, end="")


if __name__ == "__main__":
    main()
