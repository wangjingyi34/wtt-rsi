"""Equal-budget follow-up on the public Banking77 intent benchmark."""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from math import log
from pathlib import Path
from random import Random
import re
from statistics import fmean

from wttrsi.growth import Budgets, commit
from wttrsi.tree import Tree

SEEDS = (13, 29, 47, 61, 79)
BOOSTS = (1, 2)
BUDGET = 308
DRAWS = 2000
MARGIN = -0.02
ARMS = ("fixed", "flat", "adaptive")
TARGET = "cash_withdrawal"


def stable_hash(value):
    return sha256(value.encode()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def family(label):
    if "cash_withdrawal" in label or label in {
        "atm_support", "wrong_amount_of_cash_received", "card_swallowed",
    }:
        return TARGET
    if "top_up" in label or "topping_up" in label:
        return "top_up"
    if "transfer" in label:
        return "transfer"
    if "card" in label:
        return "card"
    return "other"


def read_rows(path):
    by_id = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            words = re.findall(r"[a-z0-9]+", row["text"].casefold())
            key = stable_hash(" ".join(words))
            features = words + ["_".join(pair) for pair in zip(words, words[1:])]
            if key not in by_id:
                by_id[key] = (key, row["category"], features)
            elif by_id[key][1] != row["category"]:
                # The whole normalized group is ambiguous and is excluded.
                by_id[key] = (key, None, features)
    return list(by_id.values())


def by_label(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row[1]].append(row)
    return dict(sorted(groups.items()))


def partitions(rows, seed):
    anchor, discovery, candidates, calibration = [], [], [], []
    for label, group in by_label(rows).items():
        ordered = sorted(group, key=lambda row: stable_hash(f"split:{row[0]}"))
        shuffled = sorted(ordered[10:], key=lambda row: stable_hash(f"{seed}:{row[0]}"))
        if len(shuffled) < 25:
            raise ValueError(f"Too few distinct training records in {label}")
        calibration.extend(ordered[:10])
        anchor.extend(shuffled[:8])
        discovery.extend(shuffled[8:20])
        candidates.extend(shuffled[20:])
    return anchor, discovery, candidates, calibration


def classifier(rows, labels):
    counts = {label: Counter() for label in labels}
    for _, label, features in rows:
        counts[label].update(features)
    vocabulary = len(set().union(*(set(c) for c in counts.values())))
    denominators = {k: log(sum(v.values()) + vocabulary) for k, v in counts.items()}
    log_counts = {k: {tok: log(n + 1) for tok, n in v.items()} for k, v in counts.items()}

    def rank(features):
        scored = sorted(
            ((sum(log_counts[k].get(x, 0.0) for x in features) - len(features) * denominators[k], k)
             for k in labels), reverse=True,
        )
        return scored[0][1], (scored[0][0] - scored[1][0]) / max(1, len(features))

    return rank


def seed_tree(labels):
    tree = Tree()
    tree.add("root", "root")
    groups = {family(label) for label in labels}
    for name in sorted(groups):
        members = [label for label in labels if family(label) == name]
        tree.add(name, "task", "root", len(members) / len(labels))
        for label in members:
            tree.add(label, "leaf", name, 1 / len(members))
    tree.validate()
    return tree


def split_withdrawals(tree):
    labels = tree.leaves(TARGET)
    groups = {
        "charges": [label for label in labels if "charge" in label or "exchange_rate" in label],
    }
    groups["execution"] = [label for label in labels if label not in groups["charges"]]
    for name, members in groups.items():
        node = f"{TARGET}:{name}"
        tree.add(node, "branch", TARGET, len(members) / len(labels))
        for label in members:
            tree.remove(label)
            tree.add(label, "leaf", node, 1 / len(members))
    return tree


def allocate(tree, ranked, weights, arm):
    remaining = {k: list(reversed(v)) for k, v in ranked.items()}
    chosen = []
    counts = Counter()
    leaves = {k: tree.leaves(k) for k in tree.nodes}
    weights_by_node = {k: sum(weights[leaf] for leaf in v) for k, v in leaves.items()}

    def best(nodes):
        eligible = [node for node in nodes if any(remaining[leaf] for leaf in leaves[node])]
        return max(eligible, key=lambda node: (weights_by_node[node] / (1 + counts[node]), node))

    for _ in range(BUDGET):
        if arm == "flat":
            node = best(tree.leaves())
        else:
            node = "root"
            while tree.kids[node]:
                node = best(tree.kids[node])
        chosen.append(remaining[node].pop())
        counts.update(tree.path(node))
    if len({row[0] for row in chosen}) != BUDGET:
        raise ValueError("Repeated selection")
    return chosen


def evaluate(train_rows, panel, boost):
    labels = sorted({r[1] for r in train_rows})
    fixed = seed_tree(labels)
    edited, accepted, reasons = commit(fixed, split_withdrawals, Budgets(g=1, dn=0, dM=0))
    if not accepted or any(abs(fixed.W(k) - edited.W(k)) > 1e-10 for k in labels):
        raise ValueError(f"Expected a mass-preserving edit: {reasons}")
    results = {}
    for seed in SEEDS:
        anchor, discovery, candidates, _ = partitions(train_rows, seed)
        base = classifier(anchor, labels)
        misses = Counter(label for _, label, features in discovery if base(features)[0] != label)
        weights = {k: (1 + misses[k]) * (boost if family(k) == TARGET else 1) for k in labels}
        ranking = {k: sorted(group, key=lambda row: (base(row[2])[1], row[0]))
                   for k, group in by_label(candidates).items()}
        result = {}
        for arm in ARMS:
            selected = allocate(edited if arm == "adaptive" else fixed, ranking, weights, arm)
            predict = classifier(anchor + selected, labels)
            result[arm] = {
                "selected": [row[0] for row in selected],
                "correct": [int(predict(features)[0] == label) for _, label, features in panel],
            }
        results[seed] = result
    return results


def summarize(panel, results):
    groups = defaultdict(list)
    for i, (_, label, _) in enumerate(panel):
        groups[family(label)].append(i)
        groups["all"].append(i)
    report = {}
    for comparator in ("fixed", "flat"):
        contrasts = {}
        for name, indices in sorted(groups.items()):
            diffs = [fmean(results[s]["adaptive"]["correct"][i] - results[s][comparator]["correct"][i]
                           for s in SEEDS) for i in indices]
            strata = defaultdict(list)
            for i, diff in zip(indices, diffs):
                strata[panel[i][1]].append(diff)
            rng = Random(5011)
            samples = sorted(sum(
                sum(rng.choices(values, k=len(values))) for values in strata.values()
            ) / len(indices) for _ in range(DRAWS))
            contrasts[name] = {
                "n": len(indices),
                "delta": fmean(diffs),
                "ci95": [samples[50], samples[-51]],
                "lower95": samples[100],
                "by_seed": [fmean(results[s]["adaptive"]["correct"][i] -
                                  results[s][comparator]["correct"][i] for i in indices) for s in SEEDS],
                "accuracies": {a: fmean(results[s][a]["correct"][i] for i in indices for s in SEEDS)
                               for a in ARMS},
            }
        report[comparator] = contrasts
    return report


def qualifies(summary):
    return all(groups[TARGET]["lower95"] > 0 and
               all(stat["lower95"] >= MARGIN for name, stat in groups.items()
                   if name not in ("all", TARGET)) for groups in summary.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("calibrate", "confirm"))
    parser.add_argument("train", type=Path)
    parser.add_argument("--test", type=Path)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    train_digest = sha256(args.train.read_bytes()).hexdigest()
    raw_train = read_rows(args.train)
    train = [r for r in raw_train if r[1] is not None]
    if args.phase == "calibrate":
        if args.test is not None or args.plan.exists() or args.output.exists():
            parser.error("Calibration cannot read test data or replace a frozen plan")
        panel = partitions(train, SEEDS[0])[-1]
        trials = {}
        for boost in BOOSTS:
            results = evaluate(train, panel, boost)
            trials[boost] = summarize(panel, results)
        boost = max(BOOSTS, key=lambda b: (
            qualifies(trials[b]), min(x[TARGET]["lower95"] for x in trials[b].values()), -b
        ))
        write(args.output, {"panel": [[r[0], r[1]] for r in panel], "trials": trials})
        write(args.plan, {"boost": boost, "accepted": qualifies(trials[boost]),
                          "train_sha256": train_digest, "seeds": SEEDS, "budget": BUDGET,
                          "calibration_sha256": sha256(args.output.read_bytes()).hexdigest(),
                          "protocol_sha256": sha256(Path(__file__).read_bytes()).hexdigest()})
        return
    if args.test is None or args.output.exists():
        parser.error("Confirmation requires fresh --output and --test")
    plan = json.loads(args.plan.read_text())
    if train_digest != plan["train_sha256"] or sha256(Path(__file__).read_bytes()).hexdigest() != plan["protocol_sha256"]:
        raise ValueError("Frozen inputs or protocol changed")
    blocked = {r[0] for r in raw_train}
    panel = [r for r in read_rows(args.test) if r[1] is not None and r[0] not in blocked]
    results = evaluate(train, panel, plan["boost"])
    report = summarize(panel, results)
    overlap = {s: {a: len(set(results[s][a]["selected"]) & set(results[s]["adaptive"]["selected"]))
                   for a in ("flat", "fixed")} for s in SEEDS}
    write(args.output, {
        "test_sha256": sha256(args.test.read_bytes()).hexdigest(),
        "plan_sha256": sha256(args.plan.read_bytes()).hexdigest(),
        "panel": [[r[0], r[1]] for r in panel], "results": results, "comparisons": report,
        "selection_overlap": overlap, "frozen_edit_accepted": plan["accepted"],
        "stable_gain": plan["accepted"] and qualifies(report) and
        all(min(g[TARGET]["by_seed"]) > 0 for g in report.values()),
    })


if __name__ == "__main__":
    main()
