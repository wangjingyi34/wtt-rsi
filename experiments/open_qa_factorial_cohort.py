"""Freeze the article-disjoint SQuAD 2.0 cohort for the 35B comparison."""

import argparse
from hashlib import sha256
import json
from pathlib import Path


def digest(text):
    return sha256(text.encode()).hexdigest()


def freeze(source, prior_path):
    data = json.loads(source.read_bytes())
    if data["version"] != "v2.0":
        raise ValueError("Expected official SQuAD 2.0 development data")
    old = json.loads(prior_path.read_bytes())
    prior = {r["id"] for r in old.get("cases", old.get("observations", []))}
    if len(prior) != 120:
        raise ValueError("Need the 120 previously evaluated question identifiers")
    pool = {}
    articles = sorted(data["data"], key=lambda a: digest("open-qa-factorial-v1/article/" + a["title"]))
    for i, article in enumerate(articles):
        split = "train" if i < 16 else "calibration" if i < 23 else "test"
        for paragraph in article["paragraphs"]:
            for q in paragraph["qas"]:
                if q["id"] not in prior:
                    pool.setdefault((split, q["is_impossible"]), []).append({
                        "id": q["id"], "group": digest(article["title"]), "split": split,
                        "passage": paragraph["context"], "question": q["question"],
                        "gold": [z["text"] for z in q["answers"]] or ["UNANSWERABLE"],
                    })
    cases = []
    for (split, _), values in sorted(pool.items()):
        size = {"train": 36, "calibration": 20, "test": 40}[split]
        if len(values) < size:
            raise ValueError("A cohort does not have the required class balance")
        cases.extend(sorted(values, key=lambda q: digest("open-qa-factorial-v1/question/" + q["id"]))[:size])
    if len(cases) != 192 or len({r["id"] for r in cases}) != 192:
        raise ValueError("Cohort size or distinctness changed")
    return json.dumps({"cases": cases}, sort_keys=True, separators=(",", ":"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("prior_receipt", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    a.output.write_text(freeze(a.source, a.prior_receipt))
