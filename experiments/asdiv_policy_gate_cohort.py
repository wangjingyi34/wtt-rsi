"""Construct an external numeric policy-calibration panel with SVAMP deduplication."""

import argparse
import ast
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

from drop_frontier_cohort import numeric
from svamp_growth_cohort import digest, group

PARENTS = ("addition", "subtraction", "multiplication", "division")
OPERATORS = {ast.Add: "addition", ast.Sub: "subtraction", ast.Mult: "multiplication", ast.Div: "division"}


def shingles(text):
    tokens = re.findall(r"[a-z]+|[+-]?\d+(?:\.\d+)?", text.casefold())
    tokens = ["num" if numeric(t) is not None else t for t in tokens]
    return set(zip(tokens, tokens[1:], tokens[2:]))


def freeze(svamp, asdiv):
    source = json.loads(svamp.read_text())["cases"]
    hashed = {r["group"] for r in source}
    exclusion = [shingles(r["passage"]) for r in source]
    inverted = defaultdict(list)
    for idx, signature in enumerate(exclusion):
        for token in signature:
            inverted[token].append(idx)
    rows, discarded = [], Counter()
    for row in ET.parse(asdiv).getroot().iter("Problem"):
        body = row.findtext("Body", "").strip()
        q = row.findtext("Question", "").strip()
        value = numeric(row.findtext("Answer", "").split("(", 1)[0])
        try:
            formula = ast.parse(row.findtext("Formula", "").split("=", 1)[0].strip(), mode="eval").body
        except SyntaxError:
            discarded["invalid_numeric"] += 1
            continue
        if (not body or not q or value is None or not isinstance(formula, ast.BinOp)
                or type(formula.op) not in OPERATORS):
            discarded["invalid_numeric"] += 1
            continue
        nodes = list(ast.walk(formula))
        if any(type(n) not in {ast.BinOp, ast.UnaryOp, ast.UAdd, ast.USub, ast.Constant, *OPERATORS}
               or (isinstance(n, ast.Constant) and type(n.value) not in {int, float}) for n in nodes):
            discarded["invalid_numeric"] += 1
            continue
        g = group(body)
        signature = shingles(body)
        overlap = Counter(i for k in signature for i in inverted[k])
        if g in hashed or any(shared / (len(signature) + len(exclusion[i]) - shared) >= .8
                              for i, shared in overlap.items()):
            discarded["svamp_story_overlap"] += 1
            continue
        child = int(sum(isinstance(n, ast.BinOp) for n in nodes) >= 2)
        parent = OPERATORS[type(formula.op)]
        rows.append({"id": row.attrib["ID"], "group": g, "question": q, "passage": body,
                     "parent": parent, "child": child, "gold": [str(value)], "split": "calibration"})
    selected, groups, sizes = [], set(), Counter()
    # Prefer new target groups first. Every selected story group is used once.
    # Thin only by the public formula signature and question ID, never outcomes.
    for row in sorted(rows, key=lambda x: (-x["child"], digest("policy-gate-v1/" + x["id"]))):
        key = "target" if row["child"] else row["parent"]
        if sizes[key] >= (200 if key == "target" else 75) or row["group"] in groups:
            continue
        selected.append(row)
        groups.add(row["group"])
        sizes[key] += 1
    if sizes["target"] < 100 or any(sizes[p] < 35 for p in PARENTS):
        raise ValueError(f"Too few independent calibration groups: {sizes}")
    return {"cases": [r for r in source if r["split"] == "train"] + selected,
            "panel_counts": dict(sizes), "selection_exclusions": dict(discarded)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("svamp_data", type=Path)
    p.add_argument("asdiv_xml", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    data = freeze(a.svamp_data, a.asdiv_xml)
    a.output.write_text(json.dumps(data, sort_keys=True, ensure_ascii=True, separators=(",", ":")))
