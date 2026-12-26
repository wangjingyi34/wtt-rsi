"""Pair policy outcomes by template group and preserve pairing across seeds."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from random import Random
from statistics import fmean

SEEDS = (13, 29, 47)
DRAWS = 4000


def coverage(data, field):
    return {r[field]: r for r in data}


def interval(arms, control, key_field, group_field, expected_groups):
    block = defaultdict(list)
    common = set(control[0])
    for trial, reference in zip(arms, control):
        if set(trial) != common or set(reference) != common:
            raise ValueError("The compared arms must share all held-out cases")
    for key in sorted(common):
        reference = control[0][key]
        metadata = (reference["type"], reference[group_field])
        for rows in arms + control:
            row = rows[key]
            if (row["type"], row[group_field]) != metadata or row[key_field] != key:
                raise ValueError("A case changed group or type across runs")
        block[metadata].append(fmean(t[key]["exact"] - c[key]["exact"] for t, c in zip(arms, control)))
    if len(block) != expected_groups or any(len(b) != 4 for b in block.values()):
        raise ValueError("Expected four cases per frozen template group")
    strata = defaultdict(list)
    for (typ, _), values in sorted(block.items()):
        strata[typ].append(fmean(values))
    rng = Random(261226)
    bootstrap = sorted(fmean(d for groups in strata.values() for d in rng.choices(groups, k=len(groups)))
                       for _ in range(DRAWS))
    return {"change": fmean(d for groups in strata.values() for d in groups),
            "ci95": [bootstrap[100], bootstrap[3899]], "groups": len(block),
            "per_seed": [fmean(a[k]["exact"] - c[k]["exact"] for k in sorted(common))
                         for a, c in zip(arms, control)]}


def deployment(evidence):
    def cases(path):
        return coverage([r for r in json.loads(path.read_text())["cases"] if r["type"] == "C"], "row_id")

    e2 = cases(evidence / "E2" / "summary.json")
    e2 = {k: {**r, "exact": r["greedy_exact"]} for k, r in e2.items()}
    sft = [cases(evidence / "E3" / f"sft_seed{s}.json") for s in SEEDS]
    result = {"sft_vs_initial": interval(sft, [e2] * 3, "row_id", "group_id", 12)}
    for arm in ("outcome", "flat", "gate", "full"):
        source = [cases(evidence / "E3" / f"rl_{arm}_seed{s}.json") for s in SEEDS]
        result[arm + "_vs_sft"] = interval(source, sft, "row_id", "group_id", 12)
    return result


def matched(path):
    data = json.loads(path.read_text())["arms"]
    condition = {
        key: [coverage(data[str(s)][key][-1]["episodes"], "id") for s in SEEDS]
        for key in data[str(SEEDS[0])]
    }
    pairs = [("adaptive_tree", "static_tree"), ("adaptive_tree", "uniform_selection"),
             ("static_tree", "uniform_selection"), ("weight_only", "static_tree"),
             ("growth_only", "static_tree")]
    return {a + "_vs_" + b: interval(condition[a], condition[b], "id", "group", 36)
            for a, b in pairs if a in condition and b in condition}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("deployment", type=Path)
    p.add_argument("matched", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    result = {"bootstrap_draws": DRAWS, "E3_composition": deployment(args.deployment),
              "matched_replay": matched(args.matched)}
    args.output.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
