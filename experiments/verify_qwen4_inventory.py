"""Recompute the Qwen4 held-out result and paired small-model contrast."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import fmean

from wttrsi.benchmark import TYPES, inventory_reference, load_benchmark

from .inventory_llm_capture import OPTIONS, choices
from .inventory_llm_score import group_cases, paired_bootstrap
from .inventory_llm_suite import load_capture
from .score_micro import file_digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("qwen4_capture", type=Path)
    parser.add_argument("base_capture", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    benchmark = load_benchmark(args.fixture)
    capture = json.loads(args.qwen4_capture.read_text(encoding="utf-8"))
    if (capture["kind"] != "controlled_inventory_qwen4_action_selection"
            or capture["is_deployment"] is not False or capture["pilot"] is not False
            or capture["checkpoint"] != "Qwen/Qwen4-35B-A3B"
            or capture["benchmark_manifest_sha256"] != benchmark.manifest_sha256
            or capture["code_sha256"] != file_digest(Path(__file__).with_name("qwen4_inventory.py"))):
        raise ValueError("capture and frozen test configuration differ")
    rows = benchmark.splits["test"]
    observed = {row["id"]: row for row in capture["test"]}
    if len(observed) != len(capture["test"]) or observed.keys() != {row["id"] for row in rows}:
        raise ValueError("frozen test coverage differs")
    base = load_capture(args.base_capture, benchmark, "actor")["states"]
    counts, bases, totals = Counter(), Counter(), Counter()
    cases = []
    for row in rows:
        ident, kind, group = row["id"], row["type"], row["group_id"]
        items = row["input"]["items"]
        options = choices(items, ident)
        result = observed[ident]
        logits = result["logits"]
        if len(logits) != len(OPTIONS) or not all(map(math.isfinite, logits)):
            raise ValueError(f"invalid option scores for {ident}")
        chosen = max(range(len(logits)), key=logits.__getitem__)
        _, exact, _, sku = inventory_reference(items, options[chosen])
        if (chosen, exact, sku, kind, group) != tuple(
                result[key] for key in ("choice", "exact", "sku", "type", "group")):
            raise ValueError(f"incorrect replay result for {ident}")
        base_logits = base[ident]["logits"]
        base_choice = max(range(len(base_logits)), key=base_logits.__getitem__)
        _, base_exact, _, _ = inventory_reference(items, options[base_choice])
        counts[kind] += exact
        bases[kind] += base_exact
        totals[kind] += 1
        cases.append({"group": group, "difference": exact - base_exact})

    def contrast(sample):
        return fmean(case["difference"] for case in sample)

    groups = group_cases(cases)
    report = {
        "kind": "controlled_inventory_qwen4_comparison",
        "is_deployment": False, "groups": len(groups),
        "types": {kind: {"qwen4": counts[kind], "qwen2_5": bases[kind], "total": totals[kind]}
                  for kind in TYPES},
        "qwen4_exact": counts.total(), "qwen2_5_exact": bases.total(),
        "total": totals.total(), "paired_difference": contrast(cases),
        "ci95": paired_bootstrap(groups, 10_000, contrast),
        "qwen4_capture_sha256": file_digest(args.qwen4_capture),
        "base_capture_sha256": file_digest(args.base_capture),
        "verifier_sha256": file_digest(Path(__file__)),
    }
    print(json.dumps(report, sort_keys=True))
    if args.output:
        with args.output.open("x", encoding="utf-8") as fd:
            json.dump(report, fd, indent=2, sort_keys=True)
            fd.write("\n")


if __name__ == "__main__":
    main()
