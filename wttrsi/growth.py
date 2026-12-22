"""Growth operators and admissibility conditions (I1)-(I5).

Every operator is a pure function that returns a *new* tree.  An edit set is
admissible iff it satisfies

  I1  depth <= D_t + g
  I2  net new leaves <= dn
  I3  children of every internal node sum to one
  I4  splits preserve mass; accretive edits charge added mass to a budget dM
  I5  atomicity - a failed edit set leaves T_{t+1} = T_t

``commit`` applies an edit set on a clone, runs the checks and only then returns
the new tree, which is how I5 is enforced.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .tree import Tree


@dataclass
class Budgets:
    g: int = 2          # depth budget per round
    dn: int = 44        # net new leaves per round
    dM: float = 1.0     # added-mass budget for accretive edits


# --------------------------------------------------------------------- helpers
def _fresh(t: Tree, base: str) -> str:
    name, i = base, 0
    while name in t.nodes:
        i += 1
        name = f"{base}#{i}"
    return name


def _reparent(t: Tree, child: str, parent: str, weight: float) -> None:
    node = t.nodes[child]
    old = node.parent
    if old is not None:
        t.kids[old].remove(child)
    t.nodes[child].parent = parent
    t.nodes[child].weight = float(weight)
    t.kids[parent].append(child)


# ------------------------------------------------------------------- operators
def ramify(t: Tree, leaf: str, k: int, alphas: Optional[Sequence[float]] = None) -> Tree:
    """Split a heterogeneous leaf into ``k`` leaves under a new branch node."""
    t = t.clone()
    if not t.is_leaf(leaf):
        raise ValueError("ramify expects a leaf")
    if k < 2:
        raise ValueError("k must be >= 2")
    alphas = list(alphas) if alphas is not None else [1.0 / k] * k
    if len(alphas) != k or any(not 0 < a <= 1 for a in alphas) or abs(sum(alphas) - 1.0) > 1e-9:
        raise ValueError("alphas must be positive and sum to one")
    old = t.nodes[leaf]
    parent, w = old.parent, old.weight
    split = _fresh(t, f"{leaf}.split")
    t.add(split, "branch", parent, w, critical=old.critical)
    t.remove(leaf)
    for j, a in enumerate(alphas):
        t.add(f"{leaf}.{j}", "leaf", split, a, crit=f"{old.crit} [part {j}]", entities=old.entities or (leaf,))
    return t


def insert_step(t: Tree, leaf: str, crit: str = "inserted sub-goal") -> Tree:
    """Subdivide the edge above a leaf by a new step carrying its own leaf.

    Mass is preserved: the old leaf keeps half of its conditional weight and the
    new step takes the other half, so ``sum_j W`` is unchanged.
    """
    t = t.clone()
    if not t.is_leaf(leaf):
        raise ValueError("insert-step expects a leaf")
    node = t.nodes[leaf]
    parent, w = node.parent, node.weight
    t.nodes[leaf].weight = w / 2.0
    step_id = _fresh(t, f"{leaf}.step")
    t.add(step_id, "step", parent, w / 2.0)
    t.add(_fresh(t, f"{leaf}.sub"), "leaf", step_id, 1.0, crit=crit, entities=node.entities or (leaf,))
    return t


def sprout(
    t: Tree,
    step: str,
    crit: str,
    alpha: float = 0.4,
    entities: Sequence[str] = (),
) -> Tree:
    """Add a sibling leaf under *step*, rescaling its current children."""
    t = t.clone()
    if t.nodes[step].kind != "step":
        raise ValueError("sprout attaches under a step")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie in (0, 1)")
    for c in t.kids[step]:
        t.nodes[c].weight *= 1.0 - alpha
    t.add(_fresh(t, f"{step}.sprout"), "leaf", step, alpha, crit=crit, entities=entities or (step,))
    return t


def graft(
    t: Tree,
    root: str,
    task: str,
    branches: Sequence[Tuple[str, str]] = (("s1", "l1"), ("s2", "l2")),
    alpha: float = 0.1,
) -> Tree:
    """Attach a fresh task subtree with a one-step-per-branch chain."""
    t = t.clone()
    if t.nodes[root].kind != "root":
        raise ValueError("graft attaches to a root")
    if not 0.0 < alpha < 1.0 or not branches:
        raise ValueError("graft needs a positive fractional weight and at least one branch")
    for c in t.kids[root]:
        t.nodes[c].weight *= 1.0 - alpha
    tid = _fresh(t, f"{root}/{task}")
    t.add(tid, "task", root, alpha, crit=f"grafted task {task}")
    nb = len(branches)
    for bi, (step_name, leaf_name) in enumerate(branches):
        bid = _fresh(t, f"{tid}/b{bi}")
        t.add(bid, "branch", tid, 1.0 / nb)
        sid = _fresh(t, f"{bid}/{step_name}")
        t.add(sid, "step", bid, 1.0)
        t.add(_fresh(t, f"{sid}/{leaf_name}"), "leaf", sid, 1.0, crit=leaf_name, entities=(task,))
    return t


def _subtree(t: Tree, v: str) -> List[str]:
    out: List[str] = []
    stack = [v]
    while stack:
        x = stack.pop()
        out.append(x)
        stack.extend(t.kids[x])
    return out


def prune(t: Tree, node: str) -> Tree:
    """Collapse a subtree into the leaf at *node*, keeping its conditional weight."""
    t = t.clone()
    if t.is_leaf(node):
        raise ValueError("prune expects an internal node")
    leaves = t.leaves(node)
    previous = t.nodes[node]
    if previous.parent is None:
        raise ValueError("prune cannot collapse a task world root")
    parent, w = previous.parent, previous.weight
    entities = tuple(sorted({entity for leaf in leaves for entity in t.nodes[leaf].entities}))
    for v in reversed(_subtree(t, node)):  # children first
        t.remove(v)
    t.add(node, "leaf", parent, w, critical=previous.critical,
          crit=f"pruned from {len(leaves)} leaves", entities=entities or (node,))
    return t


# ------------------------------------------------------------ admissibility
def added_mass(t0: Tree, t1: Tree) -> float:
    """Mass of leaves that exist in *t1* and not in *t0* (accretive edits)."""
    before = set(t0.leaves())
    return sum(t1.W(l) for l in t1.leaves() if l not in before)


def check_admissible(t0: Tree, t1: Tree, budgets: Budgets, tol: float = 1e-9) -> List[str]:
    """Return the violated conditions, empty when the edit set is admissible."""
    bad: List[str] = []
    if t1.max_depth() > t0.max_depth() + budgets.g:
        bad.append("I1 depth budget")
    dl = len(t1.leaves()) - len(t0.leaves())
    if dl > budgets.dn:
        bad.append("I2 leaf budget")
    try:
        t1.validate(tol)
    except ValueError as exc:
        bad.append(f"I3 invalid tree: {exc}")
    if set(t1.roots()) != set(t0.roots()):
        bad.append("I4 mass not preserved")
    if added_mass(t0, t1) > budgets.dM + 1e-9:
        bad.append("I4 added-mass budget")
    return bad


def commit(
    t0: Tree, edit: Callable[[Tree], Tree], budgets: Budgets
) -> Tuple[Tree, bool, List[str]]:
    """Apply an edit atomically: accept or roll back (I5)."""
    try:
        candidate = edit(t0.clone())
        bad = check_admissible(t0, candidate, budgets)
    except Exception as exc:  # noqa: BLE001 - any failure rolls the edit back
        return t0, False, [f"edit failed: {exc}"]
    if bad:
        return t0, False, bad
    return candidate, True, []


# ------------------------------------------------------------------ schedule
def uniform_insert_step_round(t: Tree) -> Tree:
    """One round of the declared uniform schedule: every branch takes one step."""
    out = t
    for branch in [v for v in t.nodes if t.nodes[v].kind == "branch"]:
        leaves = out.leaves(branch)
        if not leaves:
            continue
        # extend the chain at its deepest leaf
        deepest = max(leaves, key=lambda l: out.depth(l))
        out = insert_step(out, deepest)
    return out
