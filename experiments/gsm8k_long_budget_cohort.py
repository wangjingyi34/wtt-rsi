"""Keep training and calibration fixed and generate a second fresh test panel."""
import argparse
from collections import Counter
import json
from pathlib import Path

from gsm8k_growth_cohort import digest, freeze as short_freeze, rows
from gsm8k_reasoned_cohort import freeze as initial_freeze

PER_STRATUM = 70


def freeze(train, test):
    initial = initial_freeze(train, test)["cases"]
    excluded = {r["group"] for r in (*short_freeze(train, test)["cases"], *initial)}
    counts = Counter()
    holdout = []
    eligible = sorted(rows(test), key=lambda r: digest("gsm-long/confirm/" + r["id"]))
    for row in eligible:
        key = row["target"], row["division"]
        if row["group"] in excluded or counts[key] == PER_STRATUM:
            continue
        holdout.append({**row, "split": "test"})
        excluded.add(row["group"])
        counts[key] += 1
    if len(holdout) != 4 * PER_STRATUM:
        raise ValueError(f"Fresh confirmation strata cannot be filled: {counts}")
    return {"cases": [r for r in initial if r["split"] != "test"] + holdout}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("train", "test", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    cases = freeze(args.train, args.test)
    args.output.write_text(json.dumps(cases, sort_keys=True, ensure_ascii=True, separators=(",", ":")))
