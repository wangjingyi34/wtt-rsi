"""Materialise the public structural inputs for the production E2 protocol."""

from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
from heapq import nsmallest
from itertools import combinations
import json
from pathlib import Path

from wttrsi.seed import build_seed
from wttrsi.templates import lca


def template_id(leaves):
    payload = json.dumps(leaves, separators=(",", ":"), ensure_ascii=True)
    return sha256(("WTT-RSI/E2/T0/production-v2/" + payload).encode()).hexdigest()


def templates():
    tree = build_seed()
    suites = {"S": [(leaf,) for leaf in sorted(tree.leaves())], "J": [], "C": []}
    for root in sorted(tree.roots()):
        for task in sorted(tree.kids[root]):
            leaves = sorted(tree.leaves(task))
            for count in range(2, len(leaves) + 1):
                suites["J"].extend(combinations(leaves, count))
        leaves = sorted(tree.leaves(root))
        for count in range(2, 7):
            candidates = (part for part in combinations(leaves, count) if lca(tree, part) == root)
            selected = nsmallest(20, candidates, key=template_id)
            if len(selected) != 20:
                raise ValueError(f"{root}: found fewer than 20 eligible size-{count} combinations")
            suites["C"].extend(selected)
    return [
        {"template_id": template_id(leaves), "type": name, "leaves": leaves, "lca": lca(tree, leaves)}
        for name, cases in suites.items() for leaves in cases
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = templates()
    with args.output.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")
    print(json.dumps({
        "tree_version": "T0", "counts": Counter(row["type"] for row in rows),
        "sha256": sha256(args.output.read_bytes()).hexdigest(),
        "contains_environment_cases": False, "is_deployment_result": False,
    }, sort_keys=True))


if __name__ == "__main__":
    main()
