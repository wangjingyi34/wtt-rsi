"""Template counting and the S/J/C trajectory taxonomy.

A *template* is a non-empty leaf subset inside one root (task world).  Subsets are
typed by the lowest common ancestor (LCA) of their leaves:

* ``S``  one leaf                        -> LCA depth = leaf depth, |L| = 1
* ``J``  |L| >= 2 with LCA depth >= 1    -> leaves under a branch or task
* ``C``  |L| >= 2 with LCA depth = 0     -> leaves across tasks of one root

The three classes are exhaustive and disjoint because the LCA is unique.  Counts
are computed from the definition (no enumeration), so they scale to 10^34.
"""

from __future__ import annotations

from itertools import combinations
from typing import Dict, Iterable, Iterator, List, Sequence, Tuple

from .tree import Tree


def lca(t: Tree, leaves: Sequence[str]) -> str:
    """Lowest common ancestor of *leaves* (all inside one root)."""
    leaves = list(leaves)
    if not leaves:
        raise ValueError("empty leaf set")
    roots = {_root_of(t, l) for l in leaves}
    if len(roots) != 1:
        raise ValueError("leaves span several roots")
    paths = [t.path(l) for l in leaves]
    prefix: List[str] = []
    for level in zip(*paths):
        if all(v == level[0] for v in level):
            prefix.append(level[0])
        else:
            break
    if prefix:
        return prefix[-1]
    return next(iter(roots))


def _root_of(t: Tree, v: str) -> str:
    cur = v
    while t.nodes[cur].parent is not None:
        cur = t.nodes[cur].parent
    return cur


def lca_count(t: Tree, v: str) -> int:
    """Number of non-empty subsets whose LCA is exactly *v*."""
    n = len(t.leaves(v))
    total = 2**n - 1
    for c in t.kids[v]:
        total -= 2 ** len(t.leaves(c)) - 1
    return total


def classify(t: Tree, leaves: Sequence[str]) -> str:
    """S, J or C for one template."""
    node = lca(t, leaves)
    if len(leaves) == 1:
        return "S"
    depth = t.depth(node)
    return "J" if depth >= 1 else "C"


def counts(t: Tree) -> Dict[str, int]:
    """Template counts ``|S|, |J|, |C|`` and their sum, from the definitions."""
    s = j = c = 0
    for v in t.nodes:
        if t.is_leaf(v):
            s += 1
            continue
        n = lca_count(t, v)
        if t.depth(v) == 0:
            c += n
        else:
            j += n
    total = s + j + c
    within_roots = sum(2 ** len(t.leaves(r)) - 1 for r in t.roots())
    if total != within_roots:
        raise AssertionError(f"count mismatch {total} != {within_roots}")
    return {"S": s, "J": j, "C": c, "total": total}


def iter_subsets(t: Tree, root: str, max_leaves: int = 14) -> Iterator[Tuple[str, ...]]:
    """Enumerate every non-empty leaf subset of *root* (small trees only)."""
    leaves = t.leaves(root)
    if len(leaves) > max_leaves:
        raise ValueError("subset enumeration is capped at 2^14 subsets")
    for r in range(1, len(leaves) + 1):
        for combo in combinations(leaves, r):
            yield combo


def verify_taxonomy(t: Tree, root: str) -> Dict[str, int]:
    """Exhaustively enumerate and check exhaustiveness and disjointness."""
    seen: Dict[str, int] = {"S": 0, "J": 0, "C": 0}
    for subset in iter_subsets(t, root):
        seen[classify(t, subset)] += 1
    return seen


def ladder(row_counts: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    """Pretty-print helper: turns per-round count dicts into table rows."""
    out = []
    for row in row_counts:
        import math

        c = int(row["C"])
        out.append(
            {
                "round": row["round"],
                "levels": row["levels"],
                "nodes": row["nodes"],
                "leaves": row["S"],
                "J": row["J"],
                "log10C": round(math.log10(c), 2) if c > 0 else float("nan"),
            }
        )
    return out
