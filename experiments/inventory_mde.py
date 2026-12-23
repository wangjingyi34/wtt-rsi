"""Prospective precision check from inventory calibration groups only."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path

from wttrsi.benchmark import load_benchmark
from wttrsi.scorer import GATESConfig

from .inventory_llm_score import group_cases, score_row, summarize, uniform_tree
from .inventory_llm_suite import load_capture
from .score_micro import file_digest, fit_threshold, percentile, seeded_rng, tau_b


def contrast(cases):
    model = tau_b([(row["scores"]["GATES"], row["rank"]) for row in cases])
    base = tau_b([(row["scores"]["tree-mean"], row["rank"]) for row in cases])
    if model is None or base is None:
        return None
    return model - base


def estimate(groups, sizes, resamples):
    rng = seeded_rng(47, "mde", "calibration-noise-v1")
    baseline = contrast([case for group in groups for case in group])
    output = []
    for size in sizes:
        estimates = []
        for _ in range(resamples):
            sampled = [row for group in rng.choices(groups, k=size) for row in group]
            value = contrast(sampled)
            if value is not None:
                estimates.append(value - baseline)
        centre = percentile(sorted(estimates), 0.5)
        noise = [value - centre for value in estimates]
        cutoff = percentile(sorted(abs(value) for value in noise), 0.95)
        detectable = {}
        for direction, label in ((1, "positive"), (-1, "negative")):
            for step in range(1001):
                shift = step / 1000
                power = sum(abs(value + direction * shift) > cutoff for value in noise) / len(noise)
                if power >= 0.8:
                    detectable[label] = shift
                    break
        output.append({"n_groups": size, "cutoff": cutoff, "mde_abs": detectable,
                       "valid_bootstrap_replicates": len(noise)})
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("judge", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resamples", type=int, default=2000)
    args = parser.parse_args()
    if args.resamples < 100:
        parser.error("use at least 100 replicates")
    data = load_benchmark(args.fixture)
    judge = load_capture(args.judge, data, "judge")["views"]
    pilot = data.splits["calibration"]
    base = GATESConfig(K=6, B=0.5)
    ranks = [(min(summarize(data.tree, row, judge, replace(base, theta=0))[1].s.values()),
              row["gate_label"]) for row in pilot]
    cfg = replace(base, theta=fit_threshold(ranks))
    uniform = uniform_tree(data.tree)
    cases = [score_row(row, data.tree, uniform, judge, cfg) for row in pilot]
    groups = group_cases(cases)
    result = {"kind": "calibration_only_inventory_mde", "is_deployment": False,
              "pilot_groups": len(groups), "pilot_records": len(pilot),
              "benchmark_sha256": data.manifest_sha256, "judge_capture_sha256": file_digest(args.judge),
              "method": "paired grouped bootstrap, median-centred noise and two-sided 5% critical value",
              "threshold": cfg.theta, "power_target": 0.8,
              "sample_sizes": estimate(groups, (36, 100, 250, 500), args.resamples),
              "source_sha256": file_digest(Path(__file__))}
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    print(result["sample_sizes"])


if __name__ == "__main__":
    main()
