"""Build fresh paired GSM8K panels and freeze supervised rationales."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re

from gsm8k_growth_cohort import digest, freeze as prior_freeze, rows
from drop_frontier_cohort import numeric

SIZES = {"calibration": 160, "test": 320}


def freeze(train_path, test_path):
    original = prior_freeze(train_path, test_path)["cases"]
    old = {r["group"] for r in original}
    test = list(rows(test_path))
    official = {r["group"] for r in test}
    source = [r for r in rows(train_path) if r["group"] not in old | official]
    cal = [r for r in source if int(digest("gsm-rationale/cal/" + r["group"])[0], 16) < 4]
    cal_groups = {r["group"] for r in cal}
    train = [r for r in source if r["group"] not in cal_groups]

    def take(eligible, split, count):
        seen, counts, result = set(), Counter(), []
        for r in sorted(eligible, key=lambda x: digest("gsm-rationale/" + split + "/" + x["id"])):
            key = (r["target"], r["division"])
            if r["group"] not in seen and counts[key] < count:
                seen.add(r["group"])
                counts[key] += 1
                result.append({**r, "split": split})
        if len(result) != 4 * count:
            raise ValueError(f"Insufficient distinct groups in {split}: {counts}")
        return result

    supervision = {}
    for line in train_path.read_text().splitlines():
        row = json.loads(line)
        rationale, _, answer = row["answer"].rpartition("####")
        value = numeric(answer.strip())
        if value is not None:
            # Delimited calculator tags duplicate the accompanying prose.
            clean = re.sub(r"<<[^>]*>>", "", rationale).strip()
            supervision[digest(row["question"])] = f"{clean}\nFinal answer: {value}"
    return {"cases": [
        {**r, "completion": supervision[r["id"]]} for r in take(train, "train", 40)
    ] + take(cal, "calibration", SIZES["calibration"]//4)
      + take((r for r in test if r["group"] not in old), "test", SIZES["test"]//4)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("train", "test", "output"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    data = freeze(args.train, args.test)
    args.output.write_text(json.dumps(data, ensure_ascii=True, sort_keys=True, separators=(",", ":")))
