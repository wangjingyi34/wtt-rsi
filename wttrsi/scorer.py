"""GATES: trajectory-grounded scoring on the world-task decision tree.

Modules (one structure, the leaf shares of Eq. 1):

  E  conservative leaf evidence   s^E = max(0, mean - beta * std)   over K judge draws
  A  budgeted adversarial probe   minimax value over perturbations priced by share
  TW path-weighted aggregation    S = sum pi_tau(l) s_l,  s = (1-lam) s^E + lam s^A
  S  segment Shapley credit       sums exactly to S
  G  veto gate                    critical node below theta zeroes its subtree
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from typing import Dict, List, Optional, Sequence

from . import shapley
from .tree import Tree


@dataclass
class GATESConfig:
    K: int = 5
    beta: float = 0.5
    lam: float = 0.5
    B: float = 0.25
    theta: float = 0.40
    T: int = 200
    seed: int = 0


# ------------------------------------------------------------------ evidence
def mean_std(draws: Sequence[float]) -> tuple:
    k = len(draws)
    if k == 0:
        raise ValueError("no judge draws")
    if any(not 0.0 <= draw <= 1.0 for draw in draws):
        raise ValueError("judge draws must be in [0, 1]")
    mu = sum(draws) / k
    if k == 1:
        return mu, 0.0
    var = sum((d - mu) ** 2 for d in draws) / (k - 1)
    return mu, var**0.5


def conservative_evidence(draws: Sequence[float], beta: float) -> float:
    mu, sd = mean_std(draws)
    return max(0.0, mu - beta * sd)


# ------------------------------------------------------------------ adversary
def adversarial_value(a: Sequence[float], c: Sequence[float], B: float) -> float:
    """Minimise expected score with one expected-cost constraint.

    A vertex uses one affordable point or a mixture of two points whose
    costs straddle the budget. Enumerating these vertices is exact.
    """
    if not a or len(a) != len(c):
        raise ValueError("score and cost vectors must have equal nonzero length")
    if not 0.0 <= B <= 1.0 or any(not 0.0 <= x <= 1.0 for x in (*a, *c)):
        raise ValueError("scores, costs and budget must be in [0, 1]")
    points = list(zip(c, a))
    feasible = [(cost, value) for cost, value in points if cost <= B]
    if not feasible:
        raise ValueError("no affordable perturbation or mixture")
    best = min(value for _, value in feasible)
    expensive = [(cost, value) for cost, value in points if cost > B]
    for (lo, v_lo), (hi, v_hi) in product(feasible, expensive):
        fraction = (B - lo) / (hi - lo)
        best = min(best, (1.0 - fraction) * v_lo + fraction * v_hi)
    return best


def leaf_adversarial(per_delta, B: float) -> Dict[str, float]:
    """Per-leaf minimax value from perturbations.

    per_delta: list of dicts {"cost": float, "values": {leaf: score under delta}}.
    Leaves absent from a perturbation keep their unperturbed value, so the caller
    must fill the full leaf set in every perturbation.
    """
    leaves = list(per_delta[0]["values"].keys())
    out = {}
    a_all = [[d["values"][l] for d in per_delta] for l in leaves]
    c_all = [d["cost"] for d in per_delta]
    for l, a in zip(leaves, a_all):
        out[l] = adversarial_value(a, c_all, B)
    return out


# ------------------------------------------------------------------ aggregates
def weighted_score(tree: Tree, exercised: Sequence[str], s: Dict[str, float]) -> float:
    pi = tree.shares(exercised)
    return sum(pi[l] * s[l] for l in exercised)


def critical_aggregate(
    tree: Tree, node: str, exercised: Sequence[str], s: Dict[str, float]
) -> Optional[float]:
    subtree = set(tree.leaves(node))
    inside = [l for l in exercised if l in subtree]
    if not inside:
        return None
    pi = tree.shares(exercised)
    den = sum(pi[l] for l in inside)
    return sum(pi[l] * s[l] for l in inside) / den


@dataclass
class GATESResult:
    S: float
    SG: float
    G: int
    s: Dict[str, float]
    s_evidence: Dict[str, float]
    s_adversarial: Optional[Dict[str, float]]
    s_gated: Dict[str, float]
    phi: Dict[int, float]
    vetoed: List[str] = field(default_factory=list)
    failed: List[str] = field(default_factory=list)


def score(
    tree: Tree,
    exercised: Sequence[str],
    draws: Dict[str, Sequence[float]],
    cfg: Optional[GATESConfig] = None,
    perturbations: Optional[Sequence[dict]] = None,
    segments: Optional[Dict[int, Sequence[str]]] = None,
    use_adversary: bool = True,
    use_gate: bool = True,
    exact_credit: bool = True,
) -> GATESResult:
    cfg = cfg if cfg is not None else GATESConfig()
    exercised = list(exercised)
    if not exercised or len(set(exercised)) != len(exercised) or any(
        not tree.is_leaf(leaf) for leaf in exercised
    ):
        raise ValueError("exercised leaves must be nonempty and unique")
    if not (cfg.beta >= 0.0 and 0.0 <= cfg.lam <= 1.0 and 0.0 <= cfg.theta <= 1.0):
        raise ValueError("invalid evidence, mixture or gate parameter")
    s_e = {l: conservative_evidence(draws[l], cfg.beta) for l in exercised}
    s_a = None
    if use_adversary and perturbations:
        if any(set(probe["values"]) != set(exercised) for probe in perturbations):
            raise ValueError("every perturbation must score exactly the exercised leaves")
        if not any(probe["cost"] == 0 for probe in perturbations):
            raise ValueError("perturbations must include clean evidence at zero cost")
        s_a = leaf_adversarial(perturbations, cfg.B)
        s = {l: (1 - cfg.lam) * s_e[l] + cfg.lam * s_a[l] for l in exercised}
    else:
        s = dict(s_e)
    S = weighted_score(tree, exercised, s)

    vetoed: List[str] = []
    failed: List[str] = []
    if use_gate:
        for v in tree.nodes:
            if not tree.nodes[v].critical:
                continue
            agg = critical_aggregate(tree, v, exercised, s)
            if agg is not None and agg < cfg.theta:
                failed.append(v)
                vetoed.extend(set(exercised).intersection(tree.leaves(v)))
    vetoed = sorted(set(vetoed))
    s_g = {l: (0.0 if l in vetoed else s[l]) for l in exercised}
    SG = weighted_score(tree, exercised, s_g)
    G = 1 if not vetoed else 0

    phi: Dict[int, float] = {}
    if segments:
        assigned = [leaf for group in segments.values() for leaf in group]
        if sorted(assigned) != sorted(exercised):
            raise ValueError("segments must partition the exercised leaves")
        if exact_credit:
            phi = shapley.exact(tree, s, segments)
        else:
            phi = shapley.sampled(tree, s, segments, cfg.T, cfg.seed)
    return GATESResult(
        S=S,
        SG=SG,
        G=G,
        s=s,
        s_evidence=s_e,
        s_adversarial=s_a,
        s_gated=s_g,
        phi=phi,
        vetoed=vetoed,
        failed=failed,
    )
