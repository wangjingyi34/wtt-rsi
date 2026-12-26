"""Audit admission stability and composition regressions using frozen run records."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import fmean

from wttrsi.scorer import critical_aggregate, score
from .apb_calibrated_admission import CONFIG, binary
from .build_deployment_results import rebuild_tree_from_groups_wrapper

VIEWS = ("clean", "paraphrase", "reorder")
METHODS = ("flat_mean", "tree_mean", "robust_mean", "gates")
SEEDS = (13, 29, 47)
RESAMPLES = 4000


def read(path, receipts):
    data = path.read_bytes()
    receipts[str(path.parent.name + "/" + path.name)] = sha256(data).hexdigest()
    return json.loads(data)


def ci(values):
    order = sorted(values)
    return [order[100], order[3899]]


def apb_rows(rows):
    for row in rows:
        leaves = row["leaves"]
        tree = rebuild_tree_from_groups_wrapper(row)
        pi = tree.shares(leaves)
        # Hold the construction panel fixed and omit the two audit families.
        panel = [p for p in row["perturbations"] if p["name"] not in VIEWS[1:]]
        views = {}
        for view in VIEWS:
            draws = row["draws"] if view == "clean" else row["pert_draws"][view]
            leaf_means = {k: fmean(draws[k]) for k in leaves}
            result = score(tree, leaves, draws, CONFIG, panel, use_gate=False)
            critical = [critical_aggregate(tree, k, leaves, result.s) for k in tree.nodes
                        if tree.nodes[k].critical]
            views[view] = {"flat_mean": fmean(leaf_means.values()),
                           "tree_mean": sum(pi[k] * leaf_means[k] for k in leaves),
                           "robust_mean": result.S, "gates": min(x for x in critical if x is not None)}
        yield {"id": row["id"], "label": row["gate_ref"], "domain": row["domain"],
               "group": row["group"], "views": views}


def threshold(rows, method):
    # Optimize the worst balanced accuracy across the three calibration views.
    # Tie-break on clean performance, then on proximity to the historical gate.
    def objective(cutoff):
        results = [binary([{"label": r["label"], "mark": r["views"][v][method]} for r in rows],
                          "mark", cutoff)["balanced_accuracy"] for v in VIEWS]
        return min(results), results[0], -abs(cutoff - .4), -cutoff
    return max((n / 100 for n in range(101)), key=objective)


def admission(directory, receipts):
    inputs = [read(p, receipts) for p in sorted(directory.glob("raw_part*.json"))]
    cal, test = [list(apb_rows(r for d in inputs for r in d[s])) for s in ("calibration", "test")]
    groups = [{(r["domain"], r["group"]) for r in data} for data in (cal, test)]
    if (len(cal), len(test), len(groups[0]), len(groups[1])) != (135, 615, 27, 123) or groups[0] & groups[1]:
        raise ValueError("Wrong APB splits")
    cuts = {m: threshold(cal, m) for m in METHODS}
    for r in test:
        decision = {m: [int(r["views"][v][m] >= cuts[m]) for v in VIEWS] for m in METHODS}
        r["decision"] = decision
        r["flips"] = {m: int(any(x != bits[0] for x in bits[1:])) for m, bits in decision.items()}
    data = {m: {"threshold": cuts[m], "any_flip": fmean(r["flips"][m] for r in test),
                "test": {v: binary([{"mark": r["decision"][m][j], "label": r["label"]} for r in test],
                                   "mark", .5) for j, v in enumerate(VIEWS)}} for m in METHODS}
    blocks = defaultdict(list)
    for r in test:
        blocks[r["domain"], r["group"]].append(r)
    strata = defaultdict(list)
    for (domain, _), block in sorted(blocks.items()):
        strata[domain].append(block)
    rng = Random(251)
    contrasts = {m: [] for m in METHODS[:-1]}
    for _ in range(RESAMPLES):
        chosen = [r for layer in strata.values() for block in rng.choices(layer, k=len(layer)) for r in block]
        for m, values in contrasts.items():
            values.append(fmean(r["flips"]["gates"] - r["flips"][m] for r in chosen))
    return {"construction_excludes": list(VIEWS[1:]), "calibration_n": len(cal), "test_n": len(test),
            "query_groups": len(groups[1]), "methods": data, "gates_minus_baseline_flip_ci95":
            {m: ci(v) for m, v in contrasts.items()}}


def policy(directory, receipts):
    def runs(name):
        cases = [read(directory / f"{name}_seed{s}.json", receipts)["cases"] for s in SEEDS]
        return [{r["row_id"]: r for r in chunk} for chunk in cases]
    anchor = runs("sft")
    keys = sorted(anchor[0])
    strata = {"S": defaultdict(list), "J": defaultdict(list), "C": defaultdict(list)}
    for k in keys:
        r = anchor[0][k]
        strata[r["type"]][r["group_id"]].append(k)
    if len(keys) != 144 or any(len(g) != 12 or any(len(b) != 4 for b in g.values()) for g in strata.values()):
        raise ValueError("Invalid frozen inventory panel")
    result = {}
    for arm in ("outcome", "flat", "gate", "full"):
        edited = runs(f"rl_{arm}")
        for run in anchor + edited:
            if sorted(run) != keys or any((run[i]["type"], run[i]["group_id"]) !=
                    (anchor[0][i]["type"], anchor[0][i]["group_id"]) for i in keys):
                raise ValueError("Invalid pairing or template mapping")
        per_item = {k: fmean(a[k]["exact"] - b[k]["exact"] for a, b in zip(edited, anchor)) for k in keys}
        rng = Random(617)
        profiles, sampled = {}, {}
        for label, groups in strata.items():
            blocks = [fmean(per_item[k] for k in ids) for ids in groups.values()]
            change = fmean(blocks)
            sampled[label] = [fmean(rng.choices(blocks, k=len(blocks))) for _ in range(RESAMPLES)]
            profiles[label] = {"change": change, "ci95": ci(sampled[label])}
        composition_gap = profiles["C"]["change"] - fmean(profiles[s]["change"] for s in ("S", "J"))
        composition_ci = ci([c - (s + j) / 2 for s, j, c in zip(*(sampled[x] for x in "SJC"))])
        result[arm] = {"overall_exact_change": fmean(per_item.values()),
                       "mean_process_change": fmean(a[k]["SG"] - b[k]["SG"] for a, b in zip(edited, anchor) for k in keys),
                       "profile": profiles,
                       "cross_branch_minus_other_change": composition_gap,
                       "cross_branch_minus_other_ci95": composition_ci,
                       "point_regression_hidden_by_pooling": fmean(per_item.values()) >= 0
                       and any(x["change"] < 0 for x in profiles.values())}
    return {"arm_vs_sft": result, "seeds": list(SEEDS), "template_groups_per_stratum": 12}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("deployment", type=Path)
    args = parser.parse_args()
    receipts = {}
    result = {"admission": admission(args.deployment / "E1", receipts),
              "policy": policy(args.deployment / "E3", receipts),
              "input_sha256": receipts, "resamples": RESAMPLES,
              "scope": "retrospective analysis of frozen traces and trained checkpoints"}
    print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
