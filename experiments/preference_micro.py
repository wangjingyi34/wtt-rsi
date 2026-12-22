"""Check whether synthetic reward scores prefer exact actions in matched states."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import fmean

from wttrsi.benchmark import inventory_reference, load_benchmark
from wttrsi.shapley import exact

from .score_micro import (
    SEEDS,
    arm_outputs,
    calibration_thresholds,
    clamp,
    code_inputs,
    file_digest,
    seeded_rng,
)


REWARDS = ("binary-outcome", "flat-proxy", "gated-score", "shaped-gated-score")
ERRORS = ("underfill", "overfill", "wrong-sku", "wrong-sku-and-overfill")
KAPPA = 0.2


def alter(row, selected, error):
    action = {leaf: dict(fields) for leaf, fields in row["actions"].items()}
    if error == "underfill":
        action[selected]["quantity"] -= 1
    if error in ("overfill", "wrong-sku-and-overfill"):
        action[selected]["quantity"] += 1
    if error in ("wrong-sku", "wrong-sku-and-overfill"):
        action[selected]["sku"] = "WRONG-SKU"
    return action


def observations(tree, row, actions, seed):
    """Re-use synthetic proxy noise across action alternatives within one state."""
    rng = seeded_rng(seed, row["id"], "preference-paired-proxy")
    draws = {}
    scores = {}
    for leaf in row["leaves"]:
        expected = row["target"][leaf]
        action = actions[leaf]
        sku = int(action["sku"] == expected["sku"])
        fill = max(0, 1 - abs(action["quantity"] - expected["quantity"]) / expected["quantity"])
        proxy = 0.25 * sku + 0.75 * fill
        draws[leaf] = [clamp(proxy + rng.uniform(-0.18, 0.18)) for _ in range(5)]
        scores[leaf] = fmean(draws[leaf])
    shares = tree.shares(row["leaves"])
    panels = [{"leaves": [], "cost": 0.0, "values": scores}]
    for leaf in row["leaves"]:
        panels.append({"leaves": [leaf], "cost": shares[leaf],
                       "values": {**scores, leaf: clamp(scores[leaf] - 0.25)}})
    return draws, panels


def rewards(tree, row, actions, seed, thresholds):
    target, label, _, _ = inventory_reference(row["input"]["items"], actions)
    draws, probes = observations(tree, row, actions, seed)
    arms, result, _ = arm_outputs(
        tree, {**row, "perturbations": probes}, draws, seed, thresholds["gates"]
    )
    segments = dict(enumerate(row["segments"]))
    credits = exact(tree, result.s, segments)
    local_outcomes = {i: int(all(actions[l] == target[l] for l in segment))
                      for i, segment in segments.items()}
    shaping = KAPPA * sum(credits[i] * local_outcomes[i] for i in segments)
    return {
        "binary-outcome": label,
        "flat-proxy": arms["sc-mean"],
        "gated-score": result.SG,
        "shaped-gated-score": result.SG + result.G * shaping,
    }


def compare(tree, rows, seed, thresholds):
    changes = {error: {reward: [] for reward in REWARDS} for error in ERRORS}
    for row in rows:
        leaf = seeded_rng(seed, row["id"], "preference-selected-leaf").choice(row["leaves"])
        reference = rewards(tree, row, row["actions"], seed, thresholds)
        if reference["binary-outcome"] != 1:
            raise ValueError("the reference candidate must solve the state")
        for error in ERRORS:
            alternative = rewards(tree, row, alter(row, leaf, error), seed, thresholds)
            if alternative["binary-outcome"] != 0:
                raise ValueError(f"{error!r} did not change the outcome")
            for name in REWARDS:
                changes[error][name].append(reference[name] - alternative[name])
    summary = {}
    tolerance = 1e-12
    for error, alternatives in changes.items():
        summary[error] = {
            name: {
                "prefers_exact": sum(d > tolerance for d in deltas),
                "ties": sum(abs(d) <= tolerance for d in deltas),
                "prefers_wrong": sum(d < -tolerance for d in deltas),
                "mean_margin": fmean(deltas),
            }
            for name, deltas in alternatives.items()
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    data = load_benchmark(args.benchmark)
    rows = [r for r in data.splits["test"] if r["label"] == 1]
    seeds = {}
    for seed in SEEDS:
        thresholds = calibration_thresholds(data.tree, data.splits["calibration"], seed)
        seeds[str(seed)] = compare(data.tree, rows, seed, thresholds)
    report = {
        "kind": "synthetic_public_inventory_matched_reward_diagnostic",
        "is_deployment": False,
        "states": len(rows),
        "perturbations_per_state": len(ERRORS),
        "seeds": seeds,
        "manifest": {
            "benchmark_manifest_sha256": data.manifest_sha256,
            "code_sha256": {**code_inputs(), "experiments/preference_micro.py":
                            file_digest(Path(__file__))},
            "kappa": KAPPA,
        },
        "method": "Each exact action and its four independently oracle-verified alternatives share "
                  "one underlying inventory state and draw-level proxy noise. This checks reward "
                  "ordering before policy training. The symbolic binary outcome is a wiring control. "
                  "Local segment outcomes for shaping are supplied by the same symbolic oracle.",
    }
    encoded = json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(encoded, encoding="utf-8")
    else:
        print(encoded, end="")


if __name__ == "__main__":
    main()
