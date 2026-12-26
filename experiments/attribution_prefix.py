"""Measure how much ranked attribution localises at smaller label budgets."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from random import Random
from statistics import fmean


def run(path):
    rows = [r for file in sorted(path.glob("part*.json"))
            for r in json.loads(file.read_text())["cases"]]
    if len(rows) != 45 or len({r["id"] for r in rows}) != 45:
        raise ValueError("Expected the 45 unique archived attribution cases")
    report = {"cases": len(rows), "resamples": 4000, "metrics": {}}
    for k in (1, 2, 5):
        groups = defaultdict(list)
        top, random = [], []
        for row in rows:
            target = set(row["E_star"])
            a, b = (len(target & set(row[key][:k])) / k for key in ("top5", "rand5"))
            top.append(a)
            random.append(b)
            groups[row["type"], row["id"].split(":")[0]].append(a - b)
        strata = defaultdict(list)
        for (typ, _), values in sorted(groups.items()):
            strata[typ].append(values)
        rng = Random(614)
        draws = sorted(
            fmean(v for blocks in strata.values() for block in rng.choices(blocks, k=len(blocks))
                  for v in block) for _ in range(report["resamples"])
        )
        report["metrics"][str(k)] = {"top_precision": fmean(top), "random_precision": fmean(random),
                                       "paired_difference": fmean(top) - fmean(random),
                                       "template_groups": len(groups), "ci95": [draws[100], draws[3899]]}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.source), indent=2, sort_keys=True))
