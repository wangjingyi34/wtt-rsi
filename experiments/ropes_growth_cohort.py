"""Build a confirmation cohort from ROPES backgrounds unused in the pilot."""

import argparse
from collections import Counter
import json
from pathlib import Path
import tarfile

from ropes_guarded_cohort import digest, grouping, pack


def freeze(archive):
    previous = json.loads(pack(archive))["cases"]
    blocked = {r["group"] for r in previous}
    ids = {r["id"] for r in previous}
    with tarfile.open(archive) as source:
        files = {split: json.load(source.extractfile(next(
            m for m in source.getmembers() if Path(m.name).name == f"{split}-v1.0.json"
        )))["data"] for split in ("train", "dev")}
    paragraphs = {k: [p for a in articles for p in a["paragraphs"]]
                  for k, articles in files.items()}
    blocked.update(grouping(p["background"]) for p in paragraphs["dev"])
    ids.update(q["id"] for p in paragraphs["dev"] for q in p["qas"])
    pool = []
    for p in paragraphs["train"]:
        group = grouping(p["background"])
        if group in blocked:
            continue
        for q in p["qas"]:
            gold = sorted({a["text"].strip() for a in q["answers"] if a["text"].strip()})
            if q["id"] not in ids and gold and max(map(len, gold)) <= 60:
                pool.append({"id": q["id"], "group": group, "question": q["question"],
                             "passage": f"Background: {p['background']}\nSituation: {p['situation']}",
                             "gold": gold})
    groups = sorted({r["group"] for r in pool}, key=lambda g: digest("ropes-growth-v2/group/" + g))
    eligible = {"calibration": set(groups[:144]), "test": set(groups[144:])}
    cases = [r for r in previous if r["split"] == "train"]
    sizes = {"calibration": (144, 1), "test": (360, 3)}
    for split, (size, cap) in sizes.items():
        counts = Counter()
        for r in sorted(pool, key=lambda r: digest(f"ropes-growth-v2/{split}/{r['id']}")):
            if r["group"] in eligible[split] and counts[r["group"]] < cap:
                cases.append({**r, "split": split})
                counts[r["group"]] += 1
                if sum(counts.values()) == size:
                    break
        if sum(counts.values()) != size:
            raise ValueError(f"Insufficient cases for {split}")
    if len({r["id"] for r in cases}) != len(cases):
        raise ValueError("Duplicate question IDs")
    return cases


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps({"cases": freeze(args.archive)}, sort_keys=True,
                                     ensure_ascii=True, separators=(",", ":")))
