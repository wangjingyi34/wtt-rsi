"""Reaggregate published blind APB judge labels against human labels.

The adaptation maps process steps to tree leaves. No model is re-run. Source
corpora and annotations are loaded from a pinned upstream checkout.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from statistics import fmean
import subprocess

from wttrsi.scorer import GATESConfig, score
from wttrsi.tree import Tree
from .inventory_llm_score import group_cases, paired_bootstrap
from .score_micro import code_inputs, file_digest, fit_threshold, spearman, tau_b

REVISION = "0a42606b178a8c69d40c5765dc05c342f921e578"
DATASETS = ("hotpotqa", "tau2")
CLEAN = ("Qwen3-4B", "Llama-3.1-8B-Instruct", "DeepSeek-V3.2")
FIT = "Qwen3-8B"
SWAP = "Gemini-3-Flash-Preview"
ARMS = ("single", "mean", "tree-mean", "dispersion", "GATES")
INTS = {-1, 0, 1}


def load(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def read_labels(source, model, domain):
    matches = list((source / "eval" / "results" / model).glob(f"{domain}__blind_*.jsonl"))
    if len(matches) != 1:
        raise ValueError(f"expected one blind file for {model}/{domain}")
    rows = load(matches[0])
    key = lambda row: (row["query_index"], row["sample_index"])
    out = {key(row): row["step_labels"] for row in rows}
    if len(out) != len(rows):
        raise ValueError("duplicate judge predictions")
    return out, matches[0]


def projected_tree(steps):
    tree = Tree()
    tree.add("trajectory", "root")
    task = tree.add("quality", "task", "trajectory")
    terminal = tree.add("terminal", "branch", task, 0.5 if len(steps) > 1 else 1.0)
    groups = [(terminal, steps[-1:])]
    if len(steps) > 1:
        procedural = tree.add("process", "branch", task, 0.5)
        groups.append((procedural, steps[:-1]))
    for node, group in groups:
        for step in group:
            stage = tree.add(f"step:{step}", "step", node, 1.0 / len(group), critical=True)
            tree.add(step, "leaf", stage, crit="Process quality", entities=(node,))
    tree.validate()
    return tree


def pairs(source, domain):
    labels = {}
    paths = []
    for model in (*CLEAN, FIT, SWAP):
        labels[model], path = read_labels(source, model, domain)
        paths.append(path)
    source_file = source / "data" / "AgentProcessBench" / f"{domain}.jsonl"
    rows = load(source_file)
    kept = []
    skipped = 0
    for row in rows:
        key = (row["query_index"], row["sample_index"])
        human = row["step_labels"]
        views = {model: labels[model].get(key, {}) for model in labels}
        steps = sorted(human.keys(), key=int)
        if (not steps or any(human[s] not in INTS for s in steps)
                or any(view.get(s) not in INTS for view in views.values() for s in steps)):
            skipped += 1
            continue
        # Group five sampled trajectories of the same benchmark query together.
        group = f"{domain}:{key[0]}"
        calibration = int(hashlib.sha256(group.encode()).hexdigest(), 16) % 5 == 0
        kept.append({"id": f"{group}:{key[1]}", "group": group, "steps": steps, "human": human,
                     "views": views, "split": "calibration" if calibration else "test",
                     "final_human": row["final_label"]})
    digests = {str(path.relative_to(source)): file_digest(path) for path in (*paths, source_file)}
    return kept, skipped, digests


def leaf_scores(record, theta=0.0, swap=False):
    tree = projected_tree(record["steps"])
    views = record["views"]
    models = (*CLEAN[:-1], SWAP) if swap else CLEAN
    scores = {step: [(views[model][step] + 1) / 2 for model in models] for step in record["steps"]}
    averages = {step: fmean(values) for step, values in scores.items()}
    shares = tree.shares(record["steps"])
    probes = [{"cost": 0, "values": averages}]
    for step in record["steps"]:
        probes.append({"cost": shares[step],
                       "values": {**averages, step: (views[FIT][step] + 1) / 2}})
    gates = score(tree, record["steps"], scores, GATESConfig(B=0.5, theta=theta), probes)
    disp = score(tree, record["steps"], scores, GATESConfig(theta=0),
                 use_adversary=False, use_gate=False)
    return gates, disp, shares, scores, averages


def evaluate(kept, resamples):
    calibration = [r for r in kept if r["split"] == "calibration"]
    threshold = fit_threshold([(min(leaf_scores(r)[0].s.values()),
                                int(all(label >= 0 for label in r["human"].values())))
                               for r in calibration])
    cases = []
    for record in kept:
        if record["split"] != "test":
            continue
        gates, disp, shares, draws, averages = leaf_scores(record, theta=threshold)
        swap, _, _, _, swap_average = leaf_scores(record, theta=threshold, swap=True)
        human = record["human"]
        ref = fmean((label + 1) / 2 for label in human.values())
        truth = next((step for step in record["steps"] if human[step] < 0), None)
        top_gate = min(record["steps"], key=lambda k: (-shares[k] * (1 - gates.s_gated[k]), int(k)))
        top_baseline = min(record["steps"], key=lambda k: (-shares[k] * (1 - averages[k]), int(k)))
        values = {
            "single": fmean(draw[0] for draw in draws.values()),
            "mean": fmean(averages.values()),
            "tree-mean": sum(shares[k] * val for k, val in averages.items()),
            "dispersion": disp.S,
            "GATES": gates.SG,
        }
        cases.append({"id": record["id"], "group": record["group"], "process_reference": ref,
                      "final_human": record["final_human"], "first_error": truth,
                      "attribution_GATES": top_gate, "attribution_tree_mean": top_baseline,
                      "scores": values, "gate": gates.G,
                      "shift_gates": abs(gates.SG - swap.SG),
                      "shift_tree": abs(values["tree-mean"] - sum(shares[k] * val
                                                                   for k, val in swap_average.items()))})
    arms = {}
    for arm in ARMS:
        data = [(r["scores"][arm], r["process_reference"]) for r in cases]
        arms[arm] = {"tau_b": tau_b(data), "spearman": spearman(data)}
    def delta(rows):
        a = tau_b([(r["scores"]["GATES"], r["process_reference"]) for r in rows])
        b = tau_b([(r["scores"]["tree-mean"], r["process_reference"]) for r in rows])
        return None if a is None or b is None else a - b

    faulty = [row for row in cases if row["first_error"] is not None]
    return {"calibration_n": len(calibration), "test_n": len(cases), "threshold": threshold,
            "test_groups": len(group_cases(cases)), "arms": arms,
            "delta_tau": delta(cases),
            "delta_tau_ci95": paired_bootstrap(group_cases(cases), resamples, delta),
            "gates_shift": fmean(r["shift_gates"] for r in cases),
            "tree_shift": fmean(r["shift_tree"] for r in cases),
            "gates_first_error_hit": fmean(r["attribution_GATES"] == r["first_error"] for r in faulty),
            "tree_first_error_hit": fmean(r["attribution_tree_mean"] == r["first_error"] for r in faulty),
            "first_error_n": len(faulty), "cases": cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resamples", type=int, default=10_000)
    args = parser.parse_args()
    if subprocess.check_output(["git", "-C", args.upstream, "rev-parse", "HEAD"],
                               text=True).strip() != REVISION:
        parser.error("unexpected upstream revision")
    report = {"kind": "published_human_apb_transfer_v1", "is_deployment": False,
              "revision": REVISION, "resamples": args.resamples,
              "source_sha256": {**code_inputs(), "experiments/agentprocess_transfer.py":
                                file_digest(Path(__file__)),
                                "experiments/inventory_llm_score.py": file_digest(
                                    Path(__file__).with_name("inventory_llm_score.py"))}, "datasets": {}}
    for domain in DATASETS:
        kept, skipped, digests = pairs(args.upstream, domain)
        report["datasets"][domain] = {**evaluate(kept, args.resamples),
                                       "dropped_incomplete": skipped, "input_sha256": digests}
        print(f"{domain}: {len(kept)} complete paired trajectories", flush=True)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(report, file, sort_keys=True, indent=2, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()
