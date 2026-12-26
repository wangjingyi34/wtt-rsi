"""Freeze a passage-disjoint single-number subset of the official DROP archive."""

import argparse
from collections import Counter
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re
from zipfile import ZipFile


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def numeric(s):
    s = s.strip()
    if not re.fullmatch(r"[+-]?(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d+)?", s):
        return None
    return Decimal(s.replace(",", ""))


def freeze(archive):
    with ZipFile(archive) as z:
        records = {s: json.loads(z.read(next(n for n in z.namelist()
                                             if n.endswith(f"drop_dataset_{s}.json"))))
                   for s in ("train", "dev")}
    groups = {s: {digest(" ".join(x["passage"].casefold().split())) for x in d.values()}
              for s, d in records.items()}
    rows = []
    for s, d in records.items():
        for x in d.values():
            passage = x["passage"]
            g = digest(" ".join(passage.casefold().split()))
            if s == "train" and g in groups["dev"]:
                continue
            if len(passage.split()) > 500:
                continue
            for q in x["qa_pairs"]:
                references = [q["answer"], *q.get("validated_answers", [])]
                gold = sorted({str(numeric(a["number"])) for a in references if numeric(a["number"]) is not None})
                if gold:
                    split = ("calibration" if digest("drop-v1/calibration/" + g)[-1] in "01234567"
                             else "train") if s == "train" else "test"
                    rows.append({"id": q["query_id"], "question": q["question"],
                                 "passage": passage, "group": g, "gold": gold, "split": split})
    cohorts = []
    for s, size, cap in (("train", 72, 1), ("calibration", 144, 1), ("test", 600, 2)):
        seen = Counter()
        for row in sorted((x for x in rows if x["split"] == s), key=lambda x: digest(s + x["id"])):
            g = row["group"]
            if seen[g] >= cap:
                continue
            cohorts.append(row)
            seen[g] += 1
            if sum(seen.values()) == size:
                break
        if sum(seen.values()) != size:
            raise ValueError(f"Insufficient coverage for {s}")
    if len({r["id"] for r in cohorts}) != len(cohorts):
        raise ValueError("Question IDs overlap")
    return {"cases": cohorts}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    a.output.write_text(json.dumps(freeze(a.archive), ensure_ascii=True, sort_keys=True, separators=(",", ":")))
