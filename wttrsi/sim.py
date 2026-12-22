"""Controlled simulation: synthetic judges, seed tree, baseline comparison.

This is a *simulation*, not a deployment run.  Its single purpose is to check that
the released implementation behaves as the propositions say and to give the paper
a reproducible reference point before the pinned runs of E1-E7 exist.  Every
number it produces is recomputable from the seed and the arguments below.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Sequence

from .growth import insert_step
from .scorer import GATESConfig, score
from .seed import build_seed

# --------------------------------------------------------------------- helpers


def kendall_tau_b(x: Sequence[float], y: Sequence[float]) -> float:
    n = len(x)
    c = d = tx = ty = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = x[i] - x[j]
            dy = y[i] - y[j]
            if dx == 0 and dy == 0:
                tx += 1
                ty += 1
            elif dx == 0:
                tx += 1
            elif dy == 0:
                ty += 1
            elif dx * dy > 0:
                c += 1
            else:
                d += 1
    n0 = n * (n - 1) / 2
    den = math.sqrt(max(1e-12, (n0 - tx) * (n0 - ty)))
    return (c - d) / den


def ece(scores: Sequence[float], labels: Sequence[int], bins: int = 10) -> float:
    tot = len(scores)
    out = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [i for i, s in enumerate(scores) if (lo <= s < hi) or (b == bins - 1 and s == 1.0)]
        if not idx:
            continue
        conf = sum(scores[i] for i in idx) / len(idx)
        acc = sum(labels[i] for i in idx) / len(idx)
        out += len(idx) / tot * abs(acc - conf)
    return out


def clip01(x: float) -> float:
    return 0.0 if x < 0 else (1.0 if x > 1 else x)


# ---------------------------------------------------------------- world / data
@dataclass
class SimConfig:
    seed: int = 20261223
    n_traj: int = 300
    sigma: float = 0.15          # judge noise (per leaf, per draw)
    tau: float = 0.05            # systematic judge bias (per draw, shared)
    K: int = 5
    beta: float = 0.5
    lam: float = 0.5
    B: float = 0.5
    theta: float = 0.40
    growth_rounds: int = 3
    growth_per_round: int = 8
    T: int = 200
    n_calib: int = 500          # calibration split used to set theta (never the eval split)


def grow_deficit_driven(tree, q: Dict[str, float], rounds: int, per_round: int):
    """Deficit-driven insert-step rounds (Discovery, Eq. 10) on the true quality."""
    from .tree import Tree

    t = tree
    for _ in range(rounds):
        delta = {l: t.W(l) * (1.0 - q[l]) for l in t.leaves()}
        picks = sorted(t.leaves(), key=lambda l: -delta[l])[:per_round]
        for l in picks:
            before = set(t.leaves())
            t = insert_step(t, l)
            for new in set(t.leaves()) - before:
                q.setdefault(new, q[l])       # sub-goal inherits the parent prior
    return t


def true_gate(tree, exercised: Sequence[str], q: Dict[str, float], theta: float) -> int:
    pi = tree.shares(exercised)
    for v, node in tree.nodes.items():
        if not node.critical or tree.is_leaf(v):
            continue
        inside = [l for l in exercised if v in tree.path(l)]
        if not inside:
            continue
        den = sum(pi[l] for l in inside)
        agg = sum(pi[l] * q[l] for l in inside) / den
        if agg < theta:
            return 0
    return 1


def make_trajectories(tree, rng: random.Random, n: int) -> List[dict]:
    leaves = tree.leaves()
    by_branch: Dict[str, List[str]] = {}
    by_task: Dict[str, List[str]] = {}
    by_root: Dict[str, List[str]] = {}
    for l in leaves:
        p = tree.path(l)
        by_branch.setdefault(tree.ancestor_of_kind(l, "branch"), []).append(l)
        by_task.setdefault(tree.ancestor_of_kind(l, "task"), []).append(l)
        by_root.setdefault(tree.ancestor_of_kind(l, "root"), []).append(l)
    out = []
    for i in range(n):
        kind = ["S", "J", "C"][i % 3]
        if kind == "S":
            ex = [rng.choice(leaves)]
        elif kind == "J":
            b = rng.choice([b for b, ls in by_branch.items() if len(ls) >= 2])
            ex = rng.sample(by_branch[b], 2)
        else:
            root = rng.choice(list(by_root))
            tasks = sorted({tree.ancestor_of_kind(l, "task") for l in by_root[root]})
            if len(tasks) < 2:
                ex = rng.sample(by_root[root], 2)
            else:
                t1, t2 = rng.sample(tasks, 2)
                ex = [rng.choice(by_task[t1]), rng.choice(by_task[t2])]
        out.append({"id": i, "type": kind, "leaves": ex})
    return out


def judge_draws(q, leaves, rng, n_draws, sigma, tau):
    bias = [rng.gauss(0.0, tau) for _ in range(n_draws)]
    return {
        l: [clip01(q[l] + bias[k] + rng.gauss(0.0, sigma)) for k in range(n_draws)]
        for l in leaves
    }


def perturbations_for(tree, exercised, s, rng, budget):
    """Five typed perturbation families priced by their share of the trajectory."""
    pi = tree.shares(exercised)
    order = sorted(exercised, key=lambda l: -pi[l])
    subsets = []
    subsets.append(("paraphrase", order[:1]))
    subsets.append(("reorder", order[:2]))
    crit = [l for l in exercised if any(
        tree.nodes[v].critical and v in tree.path(l) for v in tree.nodes if tree.nodes[v].critical and not tree.is_leaf(v))]
    subsets.append(("distractor", crit[:1] or order[:1]))
    subsets.append(("corrupt-tool", order[:3]))
    deepest = max(exercised, key=lambda l: tree.depth(l))
    subsets.append(("truncate", [deepest]))
    out = [{"name": "no-attack", "leaves": [], "cost": 0.0, "drop": 0.0,
            "values": dict(s)}]
    for name, A in subsets:
        A = list(dict.fromkeys(A))
        cost = sum(pi[l] for l in A)
        drop = rng.uniform(0.15, 0.45)
        vals = {l: (clip01(s[l] - drop) if l in A else s[l]) for l in exercised}
        out.append({"name": name, "leaves": A, "cost": cost, "drop": drop, "values": vals})
    return out


# ------------------------------------------------------------------- baselines
def baseline_scores(tree, exercised, draws, kind, cfg: SimConfig) -> float:
    pi = tree.shares(exercised)
    if kind == "flat":
        return sum(draws[l][0] for l in exercised) / len(exercised)
    if kind == "sc-mean":
        return sum(sum(draws[l][: cfg.K]) / cfg.K for l in exercised) / len(exercised)
    if kind == "rubric":
        vals = [sum(1.0 if d >= 0.5 else 0.0 for d in draws[l][: cfg.K]) / cfg.K for l in exercised]
        return sum(vals) / len(vals)
    if kind == "tree-mean":
        return sum(pi[l] * sum(draws[l][: cfg.K]) / cfg.K for l in exercised)
    raise ValueError(kind)


def gated_vector(tree, ex, vals, theta):
    """SG and G of a leaf-score vector, re-evaluating the gate (used ex post)."""
    pi = tree.shares(ex)
    for v, nd in tree.nodes.items():
        if nd.critical and not tree.is_leaf(v):
            inside = [l for l in ex if v in tree.path(l)]
            if not inside:
                continue
            den = sum(pi[l] for l in inside)
            agg = sum(pi[l] * vals[l] for l in inside) / den
            if agg < theta:
                return 0.0, 0
    return sum(pi[l] * vals[l] for l in ex), 1


# ---------------------------------------------------------------- calibration
def calibrate_theta(tree, q, cfg: SimConfig, rng: random.Random) -> tuple:
    """Pick theta on a labelled calibration split so the veto rate matches.

    The calibration split is generated from its own RNG stream and is never the
    evaluation split.  Returns (theta, agreement, veto_rate).
    """
    gcfg = GATESConfig(K=cfg.K, beta=cfg.beta, lam=cfg.lam, B=cfg.B, theta=cfg.theta,
                       T=cfg.T, seed=cfg.seed)
    rows = []
    trajs = make_trajectories(tree, rng, cfg.n_calib)
    for tr in trajs:
        ex = tr["leaves"]
        dr = judge_draws(q, ex, rng, cfg.K, cfg.sigma, cfg.tau)
        s_e = {l: sum(dr[l][: cfg.K]) / cfg.K for l in ex}
        perts = perturbations_for(tree, ex, s_e, rng, cfg.B)
        res = score(tree, ex, dr, gcfg, perturbations=perts, use_adversary=True,
                    use_gate=False, exact_credit=False)
        aggs = []
        for v, nd in tree.nodes.items():
            if nd.critical and not tree.is_leaf(v):
                from .scorer import critical_aggregate

                a = critical_aggregate(tree, v, ex, res.s)
                if a is not None:
                    aggs.append(a)
        rows.append((min(aggs) if aggs else 1.0, true_gate(tree, ex, q, cfg.theta)))
    best = (-1.0, cfg.theta)
    for i in range(5, 95):
        th = i / 100.0
        acc = sum(1 for mn, g in rows if (1 if mn >= th else 0) == g) / len(rows)
        if acc > best[0]:
            best = (acc, th)
    rate = sum(1 for _, g in rows if g == 0) / len(rows)
    return best[1], round(best[0], 4), round(rate, 4)


# ------------------------------------------------------------------ simulation
def run(cfg: SimConfig = SimConfig()) -> dict:
    rng = random.Random(cfg.seed)
    base = build_seed()
    leaves0 = base.leaves()
    def draw_q() -> float:
        # 0.75 of criteria strong, 0.25 weak: the regime where a precondition bites
        return rng.betavariate(6, 2) if rng.random() < 0.75 else rng.betavariate(2, 3)

    q = {l: draw_q() for l in leaves0}

    tree = grow_deficit_driven(base, q, cfg.growth_rounds, cfg.growth_per_round)
    for l in tree.leaves():
        q.setdefault(l, draw_q())

    trajs = make_trajectories(tree, rng, cfg.n_traj)
    truth, labels = [], []
    for tr in trajs:
        g = true_gate(tree, tr["leaves"], q, cfg.theta)
        pi = tree.shares(tr["leaves"])
        U = g * sum(pi[l] * q[l] for l in tr["leaves"])
        tr["U"] = U
        tr["gate_true"] = g
        truth.append(U)
        labels.append(1 if U >= 0.5 else 0)

    theta_cal, agree_cal, rate_cal = calibrate_theta(tree, q, cfg, random.Random(cfg.seed + 1))

    rows = []
    per_scorer = {k: {"scores": [], "labels": labels, "drops": [], "gate_hits": []}
                  for k in ["flat", "sc-mean", "rubric", "tree-mean", "gates"]}

    gcfg = GATESConfig(K=cfg.K, beta=cfg.beta, lam=cfg.lam, B=cfg.B, theta=theta_cal,
                       T=cfg.T, seed=cfg.seed)
    credit_err = []
    for tr in trajs:
        ex = tr["leaves"]
        dr = judge_draws(q, ex, rng, cfg.K, cfg.sigma, cfg.tau)
        tr["draws"] = dr
        s_e = {l: sum(dr[l][: cfg.K]) / cfg.K for l in ex}
        perts = perturbations_for(tree, ex, s_e, rng, cfg.B)

        # GATES (full)
        res = score(tree, ex, dr, gcfg, perturbations=perts, segments=None,
                    use_adversary=True, use_gate=True, exact_credit=False)
        base_scores = {k: baseline_scores(tree, ex, dr, k, cfg) for k in
                       ("flat", "sc-mean", "rubric", "tree-mean")}

        # ex-post adversarial drop: worst affordable perturbation at budget B
        for k in ("flat", "sc-mean", "rubric", "tree-mean", "gates"):
            if k == "gates":
                s0, gate0 = res.SG, res.G
            else:
                s0, gate0 = base_scores[k], 1
            drops = []
            for p in perts:
                if p["cost"] > cfg.B + 1e-12:
                    continue
                if k == "gates":
                    s_after, _ = gated_vector(tree, ex, p["values"], theta_cal)
                    drops.append(s0 - s_after)
                else:
                    vals = p["values"]
                    pi = tree.shares(ex)
                    if k == "tree-mean":
                        drops.append(s0 - sum(pi[l] * vals[l] for l in ex))
                    else:
                        drops.append(s0 - sum(vals[l] for l in ex) / len(ex))
            per_scorer[k]["scores"].append(s0)
            per_scorer[k]["drops"].append(max(drops) if drops else 0.0)
            per_scorer[k]["gate_hits"].append(1 if gate0 == tr["gate_true"] else 0)

        # credit fidelity on trajectories with 2..8 segments
        if 2 <= len(ex) <= 8:
            s_use = res.s
            segs = {i: [l] for i, l in enumerate(ex)}
            ex_phi = res.phi if res.phi else None
            from . import shapley

            phi_exact = shapley.exact(tree, s_use, segs)
            phi_samp = shapley.sampled(tree, s_use, segs, cfg.T, cfg.seed)
            for i in segs:
                credit_err.append(abs(phi_exact[i] - phi_samp[i]))

    results = {}
    for k, d in per_scorer.items():
        results[k] = {
            "kendall_tau_b": round(kendall_tau_b(d["scores"], truth), 4),
            "ece": round(ece(d["scores"], labels), 4),
            "delta_adv": round(sum(d["drops"]) / len(d["drops"]), 4),
            "gate_acc": round(sum(d["gate_hits"]) / len(d["gate_hits"]), 4),
            "mean_score": round(sum(d["scores"]) / len(d["scores"]), 4),
        }
    out = {
        "setup": {
            **{k: v for k, v in asdict(cfg).items()},
            "tree_nodes": len(tree.nodes),
            "tree_leaves": len(tree.leaves()),
            "tree_levels": tree.levels(),
            "n_vetoed_true": sum(1 for t in trajs if t["gate_true"] == 0),
            "theta_calibrated": theta_cal,
            "calib_agreement": agree_cal,
            "calib_veto_rate": rate_cal,
            "mean_true_U": round(sum(truth) / len(truth), 4),
        },
        "results": results,
        "credit": {
            "n": len(credit_err),
            "mae_exact_vs_sampled": round(sum(credit_err) / max(1, len(credit_err)), 5),
        },
        "note": "controlled simulation with synthetic judges; not a deployment run",
    }
    return out


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
