"""Core data structure for the growable world-task decision tree (WTT).

A world-task decision tree is a tuple ``T = (V, E, kappa, w, crit, mu)``:
a rooted tree with parent relation ``E``, a node kind ``kappa`` in
``{root, task, branch, step, leaf}``, a conditional weight ``w`` per node
(weights of siblings sum to one), a criterion per leaf and a map from leaves to
knowledge-graph entities.

Weights are stored on the child: ``w[v]`` is *v*'s conditional weight inside its
sibling set.  The path weight is the product of the weights of the non-root
nodes on the root-to-leaf path, so it is a probability and ``M(root) = 1`` for
every root.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence

KINDS = ("root", "task", "branch", "step", "leaf")


@dataclass
class Node:
    """One node of the tree."""

    id: str
    kind: str
    parent: Optional[str]
    weight: float
    critical: bool = False
    crit: str = ""
    entities: tuple = ()


class Tree:
    """A typed, weighted forest of task worlds."""

    def __init__(self) -> None:
        self.nodes: Dict[str, Node] = {}
        self.kids: Dict[str, List[str]] = {}
        self._order: List[str] = []

    # ------------------------------------------------------------------ build
    def add(
        self,
        node_id: str,
        kind: str,
        parent: Optional[str] = None,
        weight: float = 1.0,
        critical: bool = False,
        crit: str = "",
        entities: Sequence[str] = (),
    ) -> str:
        if kind not in KINDS:
            raise ValueError(f"unknown kind {kind!r}")
        if node_id in self.nodes:
            raise ValueError(f"duplicate node {node_id!r}")
        if parent is not None:
            if parent not in self.nodes:
                raise ValueError(f"unknown parent {parent!r}")
            if self.nodes[parent].kind == "leaf":
                raise ValueError("a leaf cannot have children")
        self.nodes[node_id] = Node(
            node_id, kind, parent, float(weight), critical, crit, tuple(entities)
        )
        self.kids[node_id] = []
        if parent is not None:
            self.kids[parent].append(node_id)
        self._order.append(node_id)
        return node_id

    def clone(self) -> "Tree":
        return copy.deepcopy(self)

    def remove(self, node_id: str) -> None:
        """Remove a node (a leaf, or a collapsed subtree root)."""
        node = self.nodes[node_id]
        if node.parent is not None:
            self.kids[node.parent].remove(node_id)
        del self.nodes[node_id]
        del self.kids[node_id]
        self._order.remove(node_id)

    # ------------------------------------------------------------------ query
    def roots(self) -> List[str]:
        return [n for n in self._order if self.nodes[n].parent is None]

    def is_leaf(self, v: str) -> bool:
        return self.nodes[v].kind == "leaf"

    def path(self, v: str) -> List[str]:
        """Nodes from the root child down to *v* (root excluded)."""
        out: List[str] = []
        cur: Optional[str] = v
        while cur is not None and self.nodes[cur].parent is not None:
            out.append(cur)
            cur = self.nodes[cur].parent
        return list(reversed(out))

    def depth(self, v: str) -> int:
        return len(self.path(v))

    def leaves(self, v: Optional[str] = None) -> List[str]:
        if v is None:
            return [n for n in self._order if self.nodes[n].kind == "leaf"]
        out: List[str] = []
        stack = [v]
        while stack:
            x = stack.pop()
            if self.is_leaf(x):
                out.append(x)
            else:
                stack.extend(reversed(self.kids[x]))
        return out

    def W(self, leaf: str) -> float:
        """Path weight of a leaf."""
        w = 1.0
        for v in self.path(leaf):
            w *= self.nodes[v].weight
        return w

    def M(self, v: str) -> float:
        """Subtree mass."""
        return sum(self.W(l) for l in self.leaves(v))

    def shares(self, exercised: Iterable[str]) -> Dict[str, float]:
        """Leaf shares ``pi_tau`` normalised over the exercised leaves."""
        exercised = list(exercised)
        tot = sum(self.W(l) for l in exercised)
        if tot <= 0.0:
            raise ValueError("exercised set has zero mass")
        return {l: self.W(l) / tot for l in exercised}

    def ancestor_of_kind(self, v: str, kind: str) -> Optional[str]:
        """Nearest ancestor of *v* (possibly v itself) whose kind is *kind*."""
        cur: Optional[str] = v
        while cur is not None:
            if self.nodes[cur].kind == kind:
                return cur
            cur = self.nodes[cur].parent
        return None

    def max_depth(self) -> int:
        return max(self.depth(v) for v in self.nodes)

    def levels(self) -> int:
        """Number of levels, counting the root as level one."""
        return self.max_depth() + 1

    def count_kinds(self) -> Dict[str, int]:
        out = {k: 0 for k in KINDS}
        for n in self.nodes.values():
            out[n.kind] += 1
        return out

    def sibling_sum(self, parent: str) -> float:
        return sum(self.nodes[c].weight for c in self.kids[parent])

    def bad_weight_sums(self, tol: float = 1e-9) -> List[str]:
        """Internal nodes whose children weights do not sum to one."""
        return [
            v
            for v in self._order
            if self.kids[v] and abs(self.sibling_sum(v) - 1.0) > tol
        ]

    def validate(self, tol: float = 1e-9) -> None:
        if not self.nodes or any(
            not 0.0 < node.weight <= 1.0
            or (node.parent is None) != (node.kind == "root")
            or bool(self.kids[node.id]) == (node.kind == "leaf")
            for node in self.nodes.values()
        ):
            raise ValueError("invalid root, child count or node weight")
        bad = self.bad_weight_sums(tol)
        if bad:
            raise ValueError(f"children weights do not sum to one at {bad[:3]}")
        for r in self.roots():
            if abs(self.M(r) - 1.0) > 1e-6:
                raise ValueError(f"root {r} has mass {self.M(r):.6f}")
