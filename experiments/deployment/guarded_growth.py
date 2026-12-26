"""Require a conservative paired calibration gain before committing a refinement."""

from __future__ import annotations

from collections import defaultdict
from random import Random
from statistics import fmean


def choose(scores, count):
    return sorted(range(len(scores)), key=lambda i: (*scores[i][:3], -i), reverse=True)[:count]


def certify(before, after, observed, groups, *, min_groups=8, min_gain=0.02):
    """Estimate the paired selection-utility difference by resampling whole groups."""
    n = len(observed)
    if not n or len(before) != n or len(after) != n or len(groups) != n:
        raise ValueError("Calibration arrays must cover the same responses")
    cohort = defaultdict(list)
    for idx, group in enumerate(groups):
        cohort[group].append(idx)
    blocks = [cohort[key] for key in sorted(cohort)]
    if len(blocks) < min_groups:
        return {"commit": False, "reason": "insufficient_groups", "groups": len(blocks)}
    k = max(1, n // 3)
    selected_before, selected_after = choose(before, k), choose(after, k)
    changed = len(set(selected_after) - set(selected_before))
    if not changed:
        return {"commit": False, "reason": "same_selection", "groups": len(blocks), "changed": 0}

    def gain(indices):
        count = max(1, len(indices) // 3)
        old = choose([before[i] for i in indices], count)
        new = choose([after[i] for i in indices], count)
        return fmean(observed[indices[i]] for i in new) - fmean(observed[indices[i]] for i in old)

    rng = Random(119)
    reps = sorted(gain([i for block in rng.choices(blocks, k=len(blocks)) for i in block])
                  for _ in range(1000))
    d = gain(list(range(n)))
    bound = reps[49]
    commit = d >= min_gain and bound > 0
    return {"commit": commit, "reason": "certified" if commit else "insufficient_gain",
            "groups": len(blocks), "changed": changed, "gain": d,
            "lower_95_one_sided": bound}
