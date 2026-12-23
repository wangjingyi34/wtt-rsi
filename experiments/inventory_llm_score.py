"""Evaluate real-LLM judge views against the rule oracle on frozen inventory tasks."""

from __future__ import annotations

from dataclasses import replace
from statistics import fmean
from time import perf_counter

from wttrsi.scorer import GATESConfig, score
from wttrsi.shapley import exact, sampled
from .score_micro import expected_calibration_error, fit_threshold, percentile, seeded_rng, spearman, tau_b

CLEAN = ("clean", "rephrased", "fact_order")
ARMS = ("single-view", "equal-ensemble", "minimum-step", "tree-mean",
        "dispersion-weighted", "GATES")
ABLATIONS = ("no-dispersion", "no-probe", "uniform", "no-veto")


def observations(tree, row, judge, k=6, heldout=None, uniform=False):
    views = judge[row["id"]]
    evidence = {leaf: [value for view in CLEAN for value in views[leaf][view]][:k]
                for leaf in row["leaves"]}
    if heldout:
        evidence[heldout] = list(views[heldout]["holdout"])
    clean = {leaf: fmean(values) for leaf, values in evidence.items()}
    shares = tree.shares(row["leaves"])
    if uniform:
        shares = dict.fromkeys(shares, 1 / len(shares))
    probes = [{"cost": 0.0, "values": clean}]
    for leaf in row["leaves"]:
        probes.append({"cost": shares[leaf],
                       "values": {**clean, leaf: fmean(views[leaf]["fit"])}})
    return evidence, clean, probes, shares


def uniform_tree(tree):
    result = tree.clone()
    for parent in result.nodes:
        children = result.kids[parent]
        for child in children:
            result.nodes[child].weight = len(result.leaves(child)) / len(result.leaves(parent))
    result.validate()
    return result


def summarize(tree, row, judge, cfg, *, uniform=False, heldout=None, segments=None):
    draws, clean, probes, shares = observations(
        tree, row, judge, cfg.K, heldout=heldout, uniform=uniform,
    )
    result = score(tree, row["leaves"], draws, cfg, probes, segments=segments)
    scores = {
        "single-view": fmean(judge[row["id"]][leaf]["clean"][0] if leaf != heldout
                             else judge[row["id"]][leaf]["holdout"][0] for leaf in row["leaves"]),
        "equal-ensemble": fmean(clean.values()),
        "minimum-step": min(clean.values()),
        "tree-mean": sum(shares[leaf] * value for leaf, value in clean.items()),
        "dispersion-weighted": score(tree, row["leaves"], draws, cfg,
                                     use_adversary=False, use_gate=False).S,
        "GATES": result.SG,
    }
    return scores, result


def score_row(row, tree, uniform, judge, cfg):
    scores, result = summarize(tree, row, judge, cfg)
    shares = tree.shares(row["leaves"])
    affordable = [leaf for leaf in row["leaves"] if shares[leaf] <= cfg.B]
    shifts = {}
    if affordable:
        shifted = [summarize(tree, row, judge, cfg, heldout=leaf)[0]
                   for leaf in affordable]
        shifts = {arm: fmean(abs(scores[arm] - other[arm]) for other in shifted) for arm in ARMS}
    ablations = {
        "no-dispersion": summarize(tree, row, judge, replace(cfg, beta=0))[1].SG,
        "no-probe": summarize(tree, row, judge, replace(cfg, lam=0))[1].SG,
        "uniform": summarize(uniform, row, judge, cfg, uniform=True)[1].SG,
        "no-veto": result.S,
    }
    return {"id": row["id"], "group": row["group_id"], "type": row["type"],
            "rank": row["rank"], "label": row["label"], "gate_label": row["gate_label"],
            "scores": scores, "shifts": shifts, "ablations": ablations, "gate": result.G,
            "raw_leaf_scores": result.s, "gated_leaf_scores": result.s_gated}


def paired_bootstrap(groups, resamples, statistic, seed=47):
    if not groups:
        return None
    rng = seeded_rng(seed, "groups", "paper-bootstrap")
    sampled = []
    for _ in range(resamples):
        rows = [row for group in rng.choices(groups, k=len(groups)) for row in group]
        value = statistic(rows)
        if value is not None:
            sampled.append(value)
    return [percentile(sorted(sampled), p) for p in (0.025, 0.975)] if sampled else None


def group_cases(rows):
    groups = {}
    for row in rows:
        groups.setdefault(row["group"], []).append(row)
    return list(groups.values())


def estimate(data, judge, resamples):
    tree = data.tree
    uniform = uniform_tree(tree)
    base = GATESConfig(K=6, B=0.5)
    cal = []
    for row in data.splits["calibration"]:
        _, scores = summarize(tree, row, judge, replace(base, theta=0))
        cal.append((min(scores.s.values()), row["gate_label"]))
    gate_threshold = fit_threshold(cal)
    cfg = replace(base, theta=gate_threshold)
    cases = [score_row(row, tree, uniform, judge, cfg) for row in data.splits["test"]]
    report = {}
    for arm in ARMS:
        pairs = [(r["scores"][arm], r["rank"]) for r in cases]
        shifts = [r["shifts"][arm] for r in cases if r["shifts"]]
        report[arm] = {
            "tau_b": tau_b(pairs), "rho": spearman(pairs),
            "ece": expected_calibration_error([(r["scores"][arm], r["label"]) for r in cases]),
            "abs_disturbance_shift": fmean(shifts) if shifts else None,
            "disturbed_episodes": len(shifts),
        }

    def contrast(rows):
        a = tau_b([(r["scores"]["GATES"], r["rank"]) for r in rows])
        b = tau_b([(r["scores"]["tree-mean"], r["rank"]) for r in rows])
        return None if a is None or b is None else a - b

    ci = paired_bootstrap(group_cases(cases), resamples, contrast)
    errors = []
    for row, case in zip(data.splits["test"], cases):
        if len(row["leaves"]) < 2:
            continue
        values = case["raw_leaf_scores"]
        segments = {step: [leaf] for step, leaf in enumerate(row["leaves"])}
        oracle = exact(tree, values, segments)
        for seed in (13, 29, 47):
            estimate = sampled(tree, values, segments, n_perm=200, seed=seed)
            errors.extend(abs(oracle[key] - estimate[key]) for key in oracle)
    return cfg, cases, {"threshold": gate_threshold, "arms": report,
                        "credit_MAE_200_permutations": fmean(errors),
                        "credit_segments": len(errors),
                        "gate_accuracy": fmean(r["gate"] == r["gate_label"] for r in cases),
                        "paired_tau_difference": contrast(cases), "paired_ci95": ci}


def ablations(cases):
    return {arm: tau_b([(row["ablations"][arm], row["rank"]) for row in cases])
            for arm in ABLATIONS}


def attribution(data, cases, resamples):
    by_id = {row["id"]: row for row in cases}
    outcomes = []
    for row in data.splits["test"]:
        if row["label"]:
            continue
        failed = {leaf for leaf in row["leaves"] if row["target"][leaf] != row["actions"][leaf]}
        shares = data.tree.shares(row["leaves"])
        scores = by_id[row["id"]]["gated_leaf_scores"]
        ranked = sorted(row["leaves"], key=lambda leaf: (-shares[leaf] * (1 - scores[leaf]), leaf))
        top = ranked[0]
        random_hit = len(failed) / len(ranked)
        random_repair = random_hit if len(failed) == 1 else 0.0
        outcomes.append({"group": row["group_id"], "hit": int(top in failed),
                         "repair": int(failed == {top}), "random_hit": random_hit,
                         "random_repair": random_repair})
    mean_delta = lambda rows: fmean(r["repair"] - r["random_repair"] for r in rows)
    return {"n_failed": len(outcomes), "attributed_hit": fmean(r["hit"] for r in outcomes),
            "random_hit": fmean(r["random_hit"] for r in outcomes),
            "attributed_repair": fmean(r["repair"] for r in outcomes),
            "random_repair": fmean(r["random_repair"] for r in outcomes),
            "repair_delta_ci95": paired_bootstrap(group_cases(outcomes), resamples, mean_delta),
            "cases": outcomes}


def cost_sweep(data, judge, baseline):
    rows = []
    for k in (1, 2, 3, 6):
        for budget in (0, 0.25, 0.5, 1.0):
            for segment_limit in (1, 2, 3):
                times = []
                pairs = []
                cfg = replace(baseline, K=k, B=budget)
                for row in data.splits["test"]:
                    segments = {}
                    for number, leaf in enumerate(row["leaves"]):
                        segments.setdefault(number % segment_limit, []).append(leaf)
                    start = perf_counter()
                    _, result = summarize(data.tree, row, judge, cfg, segments=segments)
                    times.append((perf_counter() - start) * 1000)
                    pairs.append((result.SG, row["rank"]))
                rows.append({"K": k, "B": budget, "segments_cap": segment_limit,
                             "p50_rerank_ms": percentile(sorted(times), 0.5),
                             "p95_rerank_ms": percentile(sorted(times), 0.95),
                             "tau_b": tau_b(pairs)})
    return rows
