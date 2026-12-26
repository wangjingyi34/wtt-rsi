"""Lock GSM8K train, independent calibration and official-test panels."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

from drop_frontier_cohort import numeric


def digest(s):
    return sha256(s.encode()).hexdigest()


def rows(path):
    for line in path.read_text().splitlines():
        r = json.loads(line)
        question = r["question"]
        rationale, _, answer = r["answer"].rpartition("####")
        if numeric(answer) is None:
            continue
        formulas = re.findall(r"<<([^>]+)>>", rationale)
        if not formulas:
            continue
        target = len(formulas) >= 4
        division = any("/" in f.partition("=")[0] for f in formulas)
        group = digest(" ".join(re.findall(r"\w+", re.sub(r"\d+(?:\.\d+)?", " num ", question.casefold()))))
        yield {"id": digest(question), "group": group, "question": question, "gold": [answer.strip()],
               "target": target, "division": division}


def freeze(train_path, test_path):
    official_test = list(rows(test_path))
    test_groups = {r["group"] for r in official_test}
    # Exclude shared normalised wording before any adaptation or calibration.
    source = [r for r in rows(train_path) if r["group"] not in test_groups]
    cal = [r for r in source if int(digest("gsm-v1/cal/" + r["group"])[0], 16) < 4]
    groups = {r["group"] for r in cal}
    pool = [r for r in source if r["group"] not in groups]

    def take(eligible, split, quotas):
        done, counts, out = set(), Counter(), []
        for r in sorted(eligible, key=lambda x: digest(f"gsm-v1/{split}/{x['id']}")):
            key = (r["target"], r["division"]) if split == "train" else r["target"]
            if counts[key] >= quotas[key] or r["group"] in done:
                continue
            done.add(r["group"])
            counts[key] += 1
            out.append({**r, "split": split})
        if counts != quotas:
            raise ValueError(f"Insufficient frozen cases for {split}: {counts}")
        return out
    return {"cases": take(pool, "train", {(x,y):40 for x in (False,True) for y in (False,True)})
            + take(cal, "calibration", {False:100,True:100})
            + take(official_test, "test", {False:200,True:200})}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("train","test","output"):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    a.output.write_text(json.dumps(freeze(a.train,a.test),ensure_ascii=True,sort_keys=True,separators=(",",":")))
