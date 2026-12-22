"""Segment Shapley credit: exact coalition enumeration and permutation sampling."""

from __future__ import annotations

import itertools
import math
import random
from typing import Dict, List, Optional, Sequence


def _value(tree, s: Dict[str, float], seg_leaves: Dict[int, Sequence[str]], coal) -> float:
    """v(A) = sum_{l in L(A)} W(l) s_l / sum_{l in L(A)} W(l), v(empty) = 0."""
    num = den = 0.0
    for i in coal:
        for l in seg_leaves[i]:
            w = tree.W(l)
            num += w * s[l]
            den += w
    return num / den if den > 0 else 0.0


def exact(tree, s: Dict[str, float], seg_leaves: Dict[int, Sequence[str]]) -> Dict[int, float]:
    """Exact Shapley values by enumerating all 2^m coalitions (m <= 8)."""
    m = len(seg_leaves)
    if m > 16:
        raise ValueError("exact credit is intended for m <= 8 (2^m coalitions)")
    segs = list(seg_leaves.keys())
    vals: Dict[frozenset, float] = {frozenset(): 0.0}
    for r in range(1, m + 1):
        for combo in itertools.combinations(segs, r):
            vals[frozenset(combo)] = _value(tree, s, seg_leaves, combo)
    fact = [math.factorial(i) for i in range(m + 1)]
    out: Dict[int, float] = {}
    for i in segs:
        others = [j for j in segs if j != i]
        total = 0.0
        for r in range(len(others) + 1):
            w = fact[r] * fact[m - r - 1] / fact[m]
            for subset in itertools.combinations(others, r):
                base = frozenset(subset)
                total += w * (vals[base | {i}] - vals[base])
        out[i] = total
    return out


def sampled(
    tree,
    s: Dict[str, float],
    seg_leaves: Dict[int, Sequence[str]],
    n_perm: int = 200,
    seed: int = 0,
) -> Dict[int, float]:
    """Unbiased permutation estimator (Castro et al., 2009)."""
    if n_perm <= 0:
        raise ValueError("permutation count must be positive")
    rng = random.Random(seed)
    segs = list(seg_leaves.keys())
    acc = {i: 0.0 for i in segs}
    for _ in range(n_perm):
        perm = segs[:]
        rng.shuffle(perm)
        prefix: List[int] = []
        for i in perm:
            before = _value(tree, s, seg_leaves, prefix)
            after = _value(tree, s, seg_leaves, prefix + [i])
            acc[i] += after - before
            prefix.append(i)
    return {i: v / n_perm for i, v in acc.items()}
