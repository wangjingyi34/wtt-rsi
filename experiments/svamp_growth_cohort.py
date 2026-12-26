"""Freeze a template-disjoint SVAMP study with eight arithmetic strata."""

import argparse
import hashlib
import json
from pathlib import Path
import re

PARENTS = ("addition", "subtraction", "multiplication", "division")


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def group(body):
    body = re.sub(r"[+-]?\d+(?:\.\d+)?", " NUM ", body.casefold())
    return digest(" ".join(re.findall(r"\w+", body)))


def freeze(path):
    source = json.loads(path.read_text())
    rows = []
    for row in source:
        parent = row["Type"].lower().rsplit("-", 1)[-1].replace("divison", "division")
        if parent not in PARENTS:
            raise ValueError(f"Unknown arithmetic parent: {parent}")
        equation = re.sub(r"(?<![\d.)])[-+](?=\d)", "", row["Equation"])
        child = int(len(re.findall(r"[+*/-]", equation)) >= 2)
        rows.append({"id": row["ID"], "group": group(row["Body"]), "passage": row["Body"],
                     "question": row["Question"], "gold": [str(row["Answer"])],
                     "parent": parent, "child": child})
    keys = {r["group"] for r in rows}
    # Deterministic partition search uses only template membership and strata sizes.
    # It never reads answers or model outcomes in the split objective.
    for salt in range(4096):
        mapping = {g: int(digest(f"svamp-tree-study/{salt}/{g}")[:8], 16) % 10 for g in keys}
        cases = [{**r, "split": ("train" if mapping[r["group"]] < 3 else
                                "calibration" if mapping[r["group"]] < 5 else "test")} for r in rows]
        counts = {(s, p, c): len({r["group"] for r in cases if (r["split"], r["parent"], r["child"]) == (s, p, c)})
                  for s in ("train", "calibration", "test") for p in PARENTS for c in (0, 1)}
        if (min(counts.values()) >= 3 and sum(r["split"] == "test" for r in cases) >= 450
                and min(sum(r["split"] == s for r in cases) for s in ("train", "calibration")) >= 135):
            if len({r["id"] for r in cases}) != len(cases):
                raise ValueError("Duplicate question IDs")
            return {"cases": cases, "split_salt": salt}
    raise ValueError("No eligible template partition")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    a.output.write_text(json.dumps(freeze(a.source), ensure_ascii=True, sort_keys=True, separators=(",", ":")))
