"""Freeze a background-disjoint ROPES replication from its public archive."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import tarfile


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def grouping(background):
    return digest(" ".join(background.casefold().split()))


def pack(archive):
    with tarfile.open(archive) as source:
        files = {}
        for split in ("train", "dev"):
            candidates = [m for m in source if m.isfile() and split in Path(m.name).stem.lower()
                          and m.name.endswith(".json")]
            if len(candidates) != 1:
                raise ValueError(f"Expected exactly one official {split} file")
            files[split] = json.load(source.extractfile(candidates[0]))["data"]
    rows = defaultdict(list)
    for split, articles in files.items():
        for article in articles:
            for p in article["paragraphs"]:
                background, situation = p["background"], p["situation"]
                g = grouping(background)
                for q in p["qas"]:
                    answers = sorted({a["text"].strip() for a in q["answers"] if a["text"].strip()})
                    if answers and max(map(len, answers)) <= 60:
                        rows[split].append({"id": q["id"], "group": g,
                                            "passage": f"Background: {background}\nSituation: {situation}",
                                            "question": q["question"], "gold": answers})
    dev_groups = {r["group"] for r in rows["dev"]}
    split_groups = {g: int(digest("ropes-calibration-v1/" + g)[:8], 16) % 3 == 0
                    for g in {r["group"] for r in rows["train"]} - dev_groups}
    def select(candidates, split, n, per_group):
        kept, count = [], defaultdict(int)
        for row in sorted(candidates, key=lambda r: digest(f"ropes-guarded-v1/{split}/{r['id']}")):
            if count[row["group"]] >= per_group:
                continue
            kept.append({**row, "split": split})
            count[row["group"]] += 1
            if len(kept) == n:
                return kept
        raise ValueError(f"Insufficient cases in {split}")
    cases = (select([r for r in rows["train"] if split_groups.get(r["group"]) is False], "train", 60, 3)
             + select([r for r in rows["train"] if split_groups.get(r["group"]) is True], "calibration", 48, 3)
             + select(rows["dev"], "test", 120, 3))
    if len({r["id"] for r in cases}) != 228:
        raise ValueError("Cohort contains duplicate question IDs")
    return json.dumps({"cases": cases}, ensure_ascii=True, sort_keys=True, separators=(",", ":"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    a.output.write_text(pack(a.archive))
