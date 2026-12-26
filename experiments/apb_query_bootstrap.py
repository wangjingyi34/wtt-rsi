#!/usr/bin/env python3
"""Read-only reproduction of exploratory frozen E1 query-cluster intervals."""
from collections import defaultdict
from pathlib import Path
from random import Random
import json

from experiments.build_deployment_results import (
    BASE_CFG,
    e1_scorer_trajectory_value,
    ece_10bin,
    kendall_tau_b,
    score_with_pi,
)
from experiments.e1_projection import build_tree_and_leaves
from wttrsi.scorer import GATESConfig

NAMES = (
    "GATES (full)",
    "PRM",
    "Flat",
    "Tree-mean",
    "Rubric",
    "SC-mean",
    "uniform-cost",
    "uniform-agg",
)
N_BOOT = 4000
SEED = 20261225


def load_test_records(path):
    calibration, test = [], []
    for file in sorted(path.glob("raw_part*.json")):
        part = json.loads(file.read_text())
        calibration.extend(part["calibration"])
        test.extend(part["test"])
    assert len(calibration) == 135 and len(test) == 615
    assert len({row["id"] for row in test}) == len(test)
    assert {row["group"] for row in calibration}.isdisjoint(row["group"] for row in test)
    return test


def score_test_records(records):
    cfg = GATESConfig(**BASE_CFG)
    scores, process_refs, gate_refs = [], [], []
    groups = defaultdict(lambda: defaultdict(list))
    for row in records:
        groups[row["domain"]][row["group"]].append(len(scores))
        process_refs.append(row["process_reference"])
        gate_refs.append(row["gate_ref"])
        tree, _ = build_tree_and_leaves(row["groups"])
        leaves = row["leaves"]
        draws, probes = row["draws"], row["perturbations"]
        shares = tree.shares(leaves)
        uniform = {leaf: 1 / len(leaves) for leaf in leaves}
        repriced = [dict(probe, cost=sum(uniform[leaf] for leaf in probe["leaves"])) for probe in probes]
        values = [
            e1_scorer_trajectory_value(name, tree, leaves, shares, draws, probes, row["prm_vals"])[0]
            for name in NAMES[:-2]
        ]
        for budget_panel in (repriced, probes):
            values.append(
                score_with_pi(tree, leaves, draws, cfg, perturbations=budget_panel, pi_override=uniform)["SG"]
            )
        scores.append(values)
    group_lists = [list(domain.values()) for domain in groups.values()]
    assert sum(map(len, group_lists)) == 123
    assert all(len(group) == 5 for domain in group_lists for group in domain)
    return scores, process_refs, gate_refs, group_lists


def contrasts(indices, scores, process_refs, gate_refs):
    ranks = [kendall_tau_b([(scores[i][j], process_refs[i]) for i in indices]) for j in range(len(NAMES))]
    ece = [ece_10bin([(scores[i][j], gate_refs[i]) for i in indices]) for j in range(len(NAMES) - 2)]
    return [ranks[0] - score for score in ranks[1:]] + [ece[0] - score for score in ece[1:]]


def main():
    records = load_test_records(Path("evidence/deployment/E1"))
    scores, process_refs, gate_refs, group_lists = score_test_records(records)
    point = contrasts(range(len(records)), scores, process_refs, gate_refs)
    boot = [[] for _ in point]
    rng = Random(SEED)
    for _ in range(N_BOOT):
        indices = [i for domain in group_lists for _ in domain for i in domain[rng.randrange(len(domain))]]
        for series, value in zip(boot, contrasts(indices, scores, process_refs, gate_refs)):
            series.append(value)
    labels = [f"tau vs {name}" for name in NAMES[1:]] + [f"ece vs {name}" for name in NAMES[1:-2]]
    print(f"fixed_theta={BASE_CFG['theta']} n={len(records)} groups={sum(map(len, group_lists))} bootstrap={N_BOOT} seed={SEED}")
    for label, value, bootstrap in zip(labels, point, boot):
        bootstrap.sort()
        print(f"{label}: {value:+.6f} [{bootstrap[100]:+.6f}, {bootstrap[3900]:+.6f}]")


if __name__ == "__main__":
    main()
