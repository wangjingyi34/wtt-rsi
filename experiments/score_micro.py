"""Paired scorer diagnostics on the public synthetic inventory benchmark."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from hashlib import sha256
import json
import math
from pathlib import Path
import platform
import random
from statistics import fmean
from typing import Optional

from wttrsi import shapley
from wttrsi.benchmark import load_benchmark
from wttrsi.scorer import GATESConfig, critical_aggregate, score


ARMS = (
    "flat-first-draw",
    "sc-mean",
    "rubric-threshold-mean",
    "uniform-step-proxy",
    "tree-mean",
    "gates",
)
SEEDS = (13, 29, 47)
THRESHOLDS = tuple(x / 100 for x in range(101))
BUDGET = 0.5
JITTER_STD = 0.045


def clamp(value):
    return min(1.0, max(0.0, value))


def mean(values):
    return fmean(values)


def tie_pairs(counts):
    return sum(m * (m - 1) // 2 for m in counts.values())


def tau_b(pairs) -> Optional[float]:
    """Kendall tau-b with ties, using a Fenwick tree to count discordance."""
    if len(pairs) < 2:
        return None
    ordered = sorted(pairs)
    right = Counter(y for _, y in ordered)
    ranks = {value: i + 1 for i, value in enumerate(sorted(right))}
    bit = [0] * (len(ranks) + 1)
    left = Counter(x for x, _ in ordered)
    total = len(pairs) * (len(pairs) - 1) // 2
    tied_x = tie_pairs(left)
    tied_y = tie_pairs(right)
    tied_both = tie_pairs(Counter(ordered))
    denominator = math.sqrt((total - tied_x) * (total - tied_y))
    if not denominator:
        return None
    discordant = 0
    position = 0
    while position < len(ordered):
        end = position + left[ordered[position][0]]
        group = ordered[position:end]
        for _, y in group:
            index = ranks[y]
            earlier_lower_or_equal = 0
            while index:
                earlier_lower_or_equal += bit[index]
                index -= index & -index
            discordant += position - earlier_lower_or_equal
        for _, y in group:
            index = ranks[y]
            while index < len(bit):
                bit[index] += 1
                index += index & -index
        position = end
    return (total - tied_x - tied_y + tied_both - 2 * discordant) / denominator


def midranks(values):
    counts = Counter(values)
    offset = 1
    ranks = {}
    for value in sorted(counts):
        ranks[value] = offset + (counts[value] - 1) / 2
        offset += counts[value]
    return [ranks[value] for value in values]


def spearman(pairs):
    xr = midranks([x for x, _ in pairs])
    yr = midranks([y for _, y in pairs])
    x0, y0 = mean(xr), mean(yr)
    denominator = math.sqrt(sum((x - x0) ** 2 for x in xr) * sum((y - y0) ** 2 for y in yr))
    if not denominator:
        return None
    return sum((x - x0) * (y - y0) for x, y in zip(xr, yr)) / denominator


def expected_calibration_error(pairs):
    bins = defaultdict(list)
    for value, label in pairs:
        bins[min(9, int(value * 10))].append((value, label))
    return sum(abs(sum(value - label for value, label in group))
               for group in bins.values()) / len(pairs)


def seeded_rng(seed, unit_id, stream):
    return random.Random(f"{seed}:{unit_id}:{stream}")


def observe(record, seed):
    rng = seeded_rng(seed, record["id"], "proxy-jitter")
    return {leaf: [clamp(draw + rng.gauss(0, JITTER_STD))
                   for draw in record["draws"][leaf]]
            for leaf in record["leaves"]}


def recentered_panel(record, draws):
    """Apply the benchmark's supplied probe effects to the current observations."""
    base = next(p for p in record["perturbations"] if not p["leaves"])["values"]
    avg = {leaf: mean(values) for leaf, values in draws.items()}
    return [
        {
            "cost": probe["cost"],
            "values": {leaf: clamp(avg[leaf] + probe["values"][leaf] - base[leaf])
                       for leaf in draws},
        }
        for probe in record["perturbations"]
    ]


def shifted_observations(record, draws, tree, seed):
    """Independent, label-preserving score distortion within a deterministic cap."""
    shares = tree.shares(record["leaves"])
    eligible = [leaf for leaf in record["leaves"] if shares[leaf] <= BUDGET + 1e-12]
    if not eligible:
        return None
    rng = seeded_rng(seed, record["id"], "heldout-distortion")
    leaf = rng.choice(eligible)
    direction = rng.choice((-1, 1))
    magnitude = rng.uniform(0.12, 0.32)
    return {key: [clamp(d + direction * magnitude) for d in values] if key == leaf else values
            for key, values in draws.items()}


def arm_outputs(tree, record, draws, seed, theta):
    leaves = record["leaves"]
    shares = tree.shares(leaves)
    avg = {leaf: mean(draws[leaf]) for leaf in leaves}
    config = GATESConfig(K=len(draws[leaves[0]]), beta=0.5, lam=0.5, B=BUDGET,
                         theta=theta, T=200, seed=seed)
    result = score(tree, leaves, draws, config, perturbations=recentered_panel(record, draws))
    raw_scores = {
        "flat-first-draw": mean(draws[leaf][0] for leaf in leaves),
        "sc-mean": mean(avg.values()),
        "rubric-threshold-mean": mean(mean(d >= 0.5 for d in draws[leaf]) for leaf in leaves),
        "uniform-step-proxy": mean(mean(avg[leaf] for leaf in group)
                                   for group in record["segments"]),
        "tree-mean": sum(shares[leaf] * avg[leaf] for leaf in leaves),
        "gates": result.SG,
    }
    return {arm: clamp(value) for arm, value in raw_scores.items()}, result, config


def fit_threshold(cases):
    positives = sum(label for _, label in cases)
    negatives = len(cases) - positives
    if not (positives and negatives):
        raise ValueError("calibration must contain both gate labels")

    def objective(theta):
        sensitivity = sum(mark >= theta and label for mark, label in cases) / positives
        specificity = sum(mark < theta and not label for mark, label in cases) / negatives
        return sensitivity + specificity, -abs(theta - 0.4), -theta

    return max(THRESHOLDS, key=objective)


def calibration_thresholds(tree, records, seed):
    cases = {arm: [] for arm in ARMS}
    critical = [node.id for node in tree.nodes.values() if node.critical and node.kind != "leaf"]
    for row in records:
        draws = observe(row, seed)
        values, result, _ = arm_outputs(tree, row, draws, seed, 0)
        aggregates = [critical_aggregate(tree, node, row["leaves"], result.s)
                      for node in critical]
        bottleneck = min((value for value in aggregates if value is not None), default=1.0)
        for arm in ARMS:
            mark = bottleneck if arm == "gates" else values[arm]
            cases[arm].append((mark, row["gate_label"]))
    return {arm: fit_threshold(cases[arm]) for arm in ARMS}


def evaluate(tree, records, seed, thresholds):
    for row in records:
        draws = observe(row, seed)
        clean, result, config = arm_outputs(tree, row, draws, seed, thresholds["gates"])
        shifted_draws = shifted_observations(row, draws, tree, seed)
        shifted = None
        if shifted_draws is not None:
            shifted, _, _ = arm_outputs(tree, row, shifted_draws, seed, thresholds["gates"])
        segments = dict(enumerate(row["segments"]))
        exact = shapley.exact(tree, result.s, segments)
        sampled = shapley.sampled(tree, result.s, segments, config.T, config.seed)
        yield {
            "id": row["id"],
            "group": row["group_id"],
            "shape": row["type"],
            "rank": row["rank"],
            "success": row["label"],
            "gate_label": row["gate_label"],
            "clean": clean,
            "shifted": shifted,
            "gate": {arm: result.G if arm == "gates" else int(clean[arm] >= thresholds[arm])
                     for arm in ARMS},
            "gates_credit_mae": mean(abs(exact[i] - sampled[i]) for i in segments),
            "credit_segments": len(segments),
        }


def metrics(rows, arm):
    ranks = [(r["clean"][arm], r["rank"]) for r in rows]
    gate_accuracy = mean(r["gate"][arm] == r["gate_label"] for r in rows)
    positives = [r for r in rows if r["gate_label"] == 1]
    negatives = [r for r in rows if r["gate_label"] == 0]
    gate_balanced = (mean(r["gate"][arm] == 1 for r in positives)
                     + mean(r["gate"][arm] == 0 for r in negatives)) / 2
    shifted = [r for r in rows if r["shifted"] is not None]
    return {
        "tau_b": tau_b(ranks),
        "spearman_rho": spearman(ranks),
        "gate_agreement": gate_accuracy,
        "gate_balanced_accuracy": gate_balanced,
        "ece_raw_score": expected_calibration_error([(r["clean"][arm], r["success"]) for r in rows]),
        "abs_score_shift_eligible": mean(abs(r["shifted"][arm] - r["clean"][arm]) for r in shifted),
        "tau_b_shifted_eligible": tau_b([(r["shifted"][arm], r["rank"]) for r in shifted]),
        "tau_b_clean_eligible": tau_b([(r["clean"][arm], r["rank"]) for r in shifted]),
    }


def percentile(values, quantile):
    ordered = sorted(values)
    index = (len(ordered) - 1) * quantile
    lo, hi = math.floor(index), math.ceil(index)
    return ordered[lo] + (index - lo) * (ordered[hi] - ordered[lo])


def paired_group_bootstrap(by_seed, count):
    """Sample groups within shape, using one draw jointly across arms and seeds."""
    by_group = defaultdict(list)
    for index, row in enumerate(by_seed[0]):
        by_group[(row["shape"], row["group"])].append(index)
    strata = defaultdict(list)
    for key in sorted(by_group):
        strata[key[0]].append(key)
    rng = random.Random("micro-score-group-bootstrap-v1")
    values = []
    for _ in range(count):
        indices = []
        for group_keys in strata.values():
            for key in rng.choices(group_keys, k=len(group_keys)):
                indices.extend(by_group[key])
        differences = []
        for rows in by_seed:
            full = tau_b([(rows[i]["clean"]["gates"], rows[i]["rank"]) for i in indices])
            control = tau_b([(rows[i]["clean"]["tree-mean"], rows[i]["rank"]) for i in indices])
            if full is not None and control is not None:
                differences.append(full - control)
        if len(differences) == len(by_seed):
            values.append(mean(differences))
    return {
        "valid_replicates": len(values),
        "ci_95_percentile": [percentile(values, 0.025), percentile(values, 0.975)] if values else None,
    }


def file_digest(path):
    return sha256(path.read_bytes()).hexdigest()


def code_inputs():
    oss = Path(__file__).resolve().parents[1]
    paths = [Path(__file__).resolve()]
    modules = ("__init__", "benchmark", "io", "scorer", "shapley", "templates", "tree")
    paths.extend(oss / "wttrsi" / (name + ".py") for name in modules)
    return {str(path.relative_to(oss)): file_digest(path) for path in paths}


def run(path, resamples):
    benchmark = load_benchmark(path)
    cal = benchmark.splits["calibration"]
    test = benchmark.splits["test"]
    by_seed = []
    per_seed = {}
    for seed in SEEDS:
        thresholds = calibration_thresholds(benchmark.tree, cal, seed)
        rows = list(evaluate(benchmark.tree, test, seed, thresholds))
        by_seed.append(rows)
        per_seed[str(seed)] = {
            "calibration_gate_thresholds": thresholds,
            "arms": {arm: metrics(rows, arm) for arm in ARMS},
            "gates_credit_mae_multisegment": mean(r["gates_credit_mae"] for r in rows
                                                if r["credit_segments"] > 1),
        }
    means = {}
    for arm in ARMS:
        for metric in per_seed[str(SEEDS[0])]["arms"][arm]:
            values = [per_seed[str(seed)]["arms"][arm][metric] for seed in SEEDS]
            means.setdefault(arm, {})[metric] = mean(values) if None not in values else None
    shapes = {}
    for shape in sorted({r["shape"] for r in by_seed[0]}):
        rows = [r for r in by_seed[0] if r["shape"] == shape]
        shapes[shape] = {"rows": len(rows), "groups": len({r["group"] for r in rows}),
                         "shift_eligible": sum(r["shifted"] is not None for r in rows)}
    report = {
        "kind": "synthetic_public_inventory_scoring_diagnostic",
        "is_deployment": False,
        "manifest": {
            "benchmark": benchmark.manifest,
            "benchmark_manifest_sha256": benchmark.manifest_sha256,
            "code_sha256": code_inputs(),
            "python": platform.python_version(),
            "parameters": {"config": asdict(GATESConfig(beta=0.5, lam=0.5, B=BUDGET, T=200)),
                           "seeds": SEEDS, "jitter_std": JITTER_STD, "bootstrap_resamples": resamples},
        },
        "coverage": {
            "calibration_rows": len(cal),
            "test_rows": len(test),
            "test_shapes": shapes,
            "gate_failures_test": sum(row["gate_label"] == 0 for row in test),
            "successes_test": sum(row["label"] for row in test),
            "judge_model_calls": 0,
        },
        "method": {
            "reference": "Rule-graded outcomes and independent tree-free ordinal rank from inventory cases.",
            "comparability": "Scorers share the same noisy proxy draws per episode and seed. "
                             "Flat uses the first draw. Uniform step is numerically equivalent to SC-mean "
                             "on singleton segments and has no trained process reward model. "
                             "Tree-mean also equals SC-mean on equal-share episodes.",
            "fit": "Per-arm gate thresholds maximize balanced accuracy on calibration groups only. "
                   "GATES thresholds the critical aggregate and uses its development threshold in "
                   "the gated score. Baselines threshold their raw scalar for gate metrics only.",
            "shift": "Independent bidirectional distortion of one eligible internal judge observation, "
                     "with cost at most 0.5 and the underlying test outcome unchanged.",
            "interval": "Descriptive percentile bootstrap over test template groups within shape, paired "
                        "across scorers and reused synthetic-noise seeds. It conditions on the fitted "
                        "calibrators and the fixed synthetic benchmark design.",
        },
        "per_seed": per_seed,
        "mean_over_seeds": means,
        "gates_minus_tree_mean_tau_b": {
            "point": means["gates"]["tau_b"] - means["tree-mean"]["tau_b"],
            **paired_group_bootstrap(by_seed, resamples),
        },
    }
    return report, dict(zip(SEEDS, by_seed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--case-output", type=Path)
    parser.add_argument("--resamples", type=int, default=10000)
    args = parser.parse_args()
    if args.resamples < 1:
        parser.error("--resamples must be positive")
    report, cases = run(args.benchmark, args.resamples)
    encoded = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(encoded, encoding="utf-8")
    else:
        print(encoded, end="")
    if args.case_output:
        with args.case_output.open("w", encoding="utf-8") as handle:
            for seed, rows in cases.items():
                for row in rows:
                    handle.write(json.dumps({"seed": seed, **row}, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
