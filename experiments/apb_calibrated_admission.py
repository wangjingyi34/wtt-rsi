"""Replay APB admission calibration without changing archived trial settings."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import fmean

from wttrsi.scorer import GATESConfig, critical_aggregate, score
from .build_deployment_results import rebuild_tree_from_groups_wrapper
from .deployment.e1e7_common import expected_calibration_error, fit_threshold, tau_b

CONFIG = GATESConfig(K=6, beta=.5, lam=.5, B=.5, theta=.4)


def observations(rows):
    for row in rows:
        leaf = row["leaves"]
        tree = rebuild_tree_from_groups_wrapper(row)
        result = score(tree, leaf, row["draws"], CONFIG, row["perturbations"], use_gate=False)
        scores = result.s
        ordered = [fmean(row["draws"][leaf_id]) for leaf_id in leaf]
        robust = min(critical_aggregate(tree, node, leaf, scores)
                     for node in tree.nodes if tree.nodes[node].critical
                     and critical_aggregate(tree, node, leaf, scores) is not None)
        aggregates = {node: critical_aggregate(tree, node, leaf, scores)
                      for node in tree.nodes if tree.nodes[node].critical}
        ancestors = {leaf_id: {node for node in aggregates if leaf_id in tree.leaves(node)}
                     for leaf_id in leaf}
        yield {
            "id": row["id"], "group": (row["domain"], row["group"]), "label": row["gate_ref"],
            "reference": row["process_reference"], "gate_statistic": robust, "s": result.S,
            "flat": fmean(ordered), "single_view": fmean(row["draws"][l][0] for l in leaf),
            "tree_mean": sum(row["pi"][l] * x for l, x in zip(leaf, ordered)),
            "components": [(row["pi"][l] * scores[l],
                            min((aggregates[node] for node in ancestors[l]), default=1.0)) for l in leaf],
        }


def gated(row, theta):
    return sum(mass for mass, strength in row["components"] if strength >= theta)


def binary(rows, key, theta):
    pairs = [(row[key] >= theta, row["label"]) for row in rows]
    positive = sum(label for _, label in pairs)
    negative = len(pairs) - positive
    if not positive or not negative:
        return None
    tpr = sum(pred and label for pred, label in pairs) / positive
    fpr = sum(pred and not label for pred, label in pairs) / negative
    return {"acceptance": fmean(pred for pred, _ in pairs),
            "balanced_accuracy": (tpr + 1 - fpr) / 2, "fpr": fpr, "tpr": tpr}


def metrics(rows, field, truth="reference"):
    return tau_b([(r[field], r[truth]) for r in rows])


def trial(source, output, resamples):
    paths = sorted(source.glob("raw_part*.json"))
    if len(paths) != 3:
        raise ValueError("expected three APB shards")
    inputs = [json.loads(path.read_text()) for path in paths]
    cal, test = [list(observations([row for file in inputs for row in file[split]]))
                 for split in ("calibration", "test")]
    if (len(cal), len(test)) != (135, 615):
        raise ValueError("unexpected APB cohort sizes")
    calgroups, testgroups = [{row["group"] for row in rows} for rows in (cal, test)]
    if calgroups & testgroups or len(calgroups) != 27 or len(testgroups) != 123:
        raise ValueError("APB query group split mismatch")
    tuned = fit_threshold([(x["gate_statistic"], x["label"]) for x in cal])
    fair_tree = fit_threshold([(x["tree_mean"], x["label"]) for x in cal])
    for r in test:
        r["fixed_gate"] = gated(r, 0.40)
        r["calibrated_gate"] = gated(r, tuned)
    fields = ("fixed_gate", "calibrated_gate", "s", "tree_mean", "single_view", "flat")
    report = {
        "kind": "retrospective_calibration_on_archived_apb",
        "source_sha256": {p.name: sha256(p.read_bytes()).hexdigest() for p in paths},
        "selection": {"fixed_gate": 0.40, "calibrated_gate": tuned, "matched_tree_mean": fair_tree},
        "calibration": {k: binary(cal, f, t) for k, f, t in (
            ("fixed_gate", "gate_statistic", .4), ("calibrated_gate", "gate_statistic", tuned),
            ("matched_tree_mean", "tree_mean", fair_tree))},
        "test": {k: binary(test, f, t) for k, f, t in (
            ("fixed_gate", "gate_statistic", .4), ("calibrated_gate", "gate_statistic", tuned),
            ("matched_tree_mean", "tree_mean", fair_tree))},
        "ranking": {f: {"tau_b": metrics(test, f),
                        "ece": expected_calibration_error([(r[f], r["label"]) for r in test])}
                    for f in fields}, "source_cohorts": {"calibration": 135, "test": 615},
    }
    groups = defaultdict(list)
    for r in test:
        groups[r["group"]].append(r)
    domains = defaultdict(list)
    for (domain, group), cases in sorted(groups.items()):
        domains[domain].append(cases)
    contrasts = defaultdict(list)
    rng = Random(261226)
    for _ in range(resamples):
        rows = [r for blocks in domains.values() for block in rng.choices(blocks, k=len(blocks)) for r in block]
        ece = lambda field: expected_calibration_error([(r[field], r["label"]) for r in rows])
        contrasts["tau_calibrated_minus_fixed"].append(metrics(rows, "calibrated_gate") - metrics(rows, "fixed_gate"))
        contrasts["tau_calibrated_minus_single_view"].append(metrics(rows, "calibrated_gate") - metrics(rows, "single_view"))
        contrasts["ece_calibrated_minus_fixed"].append(ece("calibrated_gate") - ece("fixed_gate"))
    report["group_bootstrap_resamples"] = resamples
    report["group_ci95"] = {k: [sorted(values)[int(.025 * resamples)], sorted(values)[int(.975 * resamples) - 1]]
                            for k, values in contrasts.items()}
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, sort_keys=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--resamples", type=int, default=2000)
    args = parser.parse_args()
    trial(args.source, args.output, args.resamples)


if __name__ == "__main__":
    main()
