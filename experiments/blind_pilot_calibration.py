"""Evaluate frozen automatic admission statistics against a completed blind pilot."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from random import Random

from .apb_calibrated_admission import binary
from .blind_pilot_intake import load_roster
from .score_micro import file_digest, fit_threshold, tau_b

FIELDS = ("gate_statistic", "tree_mean")


def keyed(rows, name, expected):
    by_id = {r["blind_sample_id"]: r for r in rows}
    if len(rows) != len(by_id) or by_id.keys() != expected:
        raise ValueError(f"{name} must contain each frozen pilot sample exactly once")
    return by_id


def read_inputs(pilot, references, score_file, score_manifest):
    chosen, keys, digest = load_roster(pilot)
    evaluator = pilot / "evaluator"
    provenance = json.loads((evaluator / "independent-assignment.json").read_text())
    if provenance.get("independence_verified") is not True or provenance.get("selection_sha256") != digest:
        raise ValueError("Independent completion must be confirmed for the frozen pilot")
    if {r.name for r in (evaluator / "returns").glob("*.csv")} != {"rater-1.csv", "rater-2.csv", "rater-3.csv"}:
        raise ValueError("Expected all three final returns")
    pin = json.loads(score_manifest.read_text())
    if (pin.get("selection_sha256") != digest or pin.get("scores_sha256") != file_digest(score_file)
            or not pin.get("scorer_config_sha256") or not pin.get("checkpoint_sha256")):
        raise ValueError("Automatic scoring requires matching frozen inputs and scorer provenance")
    medians = keyed(json.loads(references.read_text()), "Median references", keys)
    scores = keyed(json.loads(score_file.read_text()), "Automatic scores", keys)
    cohorts = defaultdict(list)
    for row in chosen:
        key = row["blind_sample_id"]
        ref = medians[key]
        if (ref["split"] != row["split"] or ref["type"] != row["provisional_type"]
                or ref["ordinal_reference"] not in (1, 2, 3, 4, 5)):
            raise ValueError("Median reference does not match the frozen cohort")
        values = {f: float(scores[key][f]) for f in FIELDS}
        if any(not math.isfinite(v) or not 0 <= v <= 1 for v in values.values()):
            raise ValueError("Automatic scores must be finite and in [0,1]")
        cohorts[row["split"]].append({"group": row["group"], "label": ref["ordinal_reference"] >= 4,
                                      "median": ref["ordinal_reference"], **values})
    return cohorts, digest


def evaluate(cohorts, resamples=4000, *, reference_name="human_median_at_least_4"):
    calibration, test = cohorts["calibration"], cohorts["test"]
    thresholds = {f: fit_threshold([(r[f], r["label"]) for r in calibration]) for f in FIELDS}
    rules = {"fixed_gate": ("gate_statistic", .4),
             "calibrated_gate": ("gate_statistic", thresholds["gate_statistic"]),
             "calibrated_tree_mean": ("tree_mean", thresholds["tree_mean"])}
    held = {key: binary(test, field, cut) for key, (field, cut) in rules.items()}
    if any(value is None for value in held.values()):
        raise ValueError("Held-out balanced accuracy requires both reference classes")
    groups = defaultdict(list)
    for row in test:
        groups[row["group"]].append(row)
    blocks = [groups[k] for k in sorted(groups)]
    rng = Random(4127)
    contrasts = defaultdict(list)
    for _ in range(resamples):
        sample = [row for b in rng.choices(blocks, k=len(blocks)) for row in b]
        if len({r["label"] for r in sample}) != 2:
            continue
        results = {key: binary(sample, f, cut) for key, (f, cut) in rules.items()}
        for other in ("fixed_gate", "calibrated_tree_mean"):
            for metric in ("balanced_accuracy", "fpr"):
                contrasts[f"calibrated_gate_minus_{other}_{metric}"].append(
                    results["calibrated_gate"][metric] - results[other][metric])
    def interval(values):
        values.sort()
        return [values[int((len(values) - 1) * q)] for q in (.025, .975)]
    return {
        "reference": reference_name,
        "n": {k: len(rows) for k, rows in cohorts.items()},
        "reference_positive_counts": {k: sum(r["label"] for r in rows) for k, rows in cohorts.items()},
        "median_counts": {k: Counter(r["median"] for r in rows) for k, rows in cohorts.items()},
        "thresholds": {key: cut for key, (_, cut) in rules.items()},
        "heldout": held, "heldout_groups": len(blocks),
        "heldout_tau_b": {f: tau_b([(r[f], r["median"]) for r in test]) for f in FIELDS},
        "heldout_pair_ci95": {k: interval(v) for k, v in contrasts.items()},
        "valid_group_draws": min(map(len, contrasts.values()), default=0),
        "requested_group_draws": resamples,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pilot", type=Path)
    p.add_argument("median_references", type=Path)
    p.add_argument("automatic_scores", type=Path)
    p.add_argument("score_manifest", type=Path)
    args = p.parse_args()
    cohorts, digest = read_inputs(args.pilot, args.median_references, args.automatic_scores, args.score_manifest)
    print(json.dumps({"selection_sha256": digest, **evaluate(cohorts)}, indent=2, sort_keys=True, allow_nan=False))
