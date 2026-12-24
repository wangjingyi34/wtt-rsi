"""Prepare the original inventory prompts and same-state constituent checks."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

from wttrsi.benchmark import inventory_reference, load_benchmark

from .inventory_llm_capture import OPTIONS, choices, maybe_matched, policy_prompt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    fixture = load_benchmark(args.fixture)
    tests = fixture.splits["test"]
    types = {row["id"]: row["type"] for row in tests}
    cases = []
    for row in [*tests, *maybe_matched(fixture)]:
        ident = row["id"]
        parent = row.get("parent_id")
        items = row["input"]["items"]
        candidates = choices(items, ident)
        targets = [i for i, action in enumerate(candidates) if inventory_reference(items, action)[1]]
        if len(targets) != 1:
            raise ValueError(f"one correct choice is required for {ident}")
        cases.append({"id": ident, "type": types[parent or ident], "parent": parent,
                      "correct": OPTIONS[targets[0]], "prompt": policy_prompt(items, candidates)})
    payload = json.dumps({"fixture_manifest_sha256": fixture.manifest_sha256, "cases": cases},
                         sort_keys=True)
    with args.output.open("x", encoding="utf-8") as f:
        f.write(payload)
    print(json.dumps({"test": len(tests), "calls": len(cases), "inputs_sha256": sha256(payload.encode()).hexdigest()}))


if __name__ == "__main__":
    main()
