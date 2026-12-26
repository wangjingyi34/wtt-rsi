"""Estimate the value of a bounded refinement swap on matched candidate pools."""

from statistics import fmean

from ropes_growth_v2 import chosen, score

MARGINS = (.025, .05, .10, .20)
TARGETS = ("support", "relevance")
MASSES = (.25, .50, .75)


def pick(values, theta, target, mass, margin):
    base = [score(x, theta, 0, ()) for x in values]
    keep = chosen(base)
    boundary = keep[-1]
    child = target + ":refine"
    active = [score(x, theta, mass, (target,)) for x in values]
    eligible = [i for i in range(len(values))
                if i not in keep and base[i][0] >= base[boundary][0]
                and base[boundary][2] - base[i][2] <= margin
                and active[i] > active[boundary] and values[i][child] > values[boundary][child]]
    ranked = sorted(eligible, key=lambda i: (*active[i], -i), reverse=True)
    return keep, ranked


def replay(records, theta, target, mass, margin):
    selected = []
    for record in records:
        rows = record["rows"]
        trials = []
        for i in range(0, len(rows), 12):
            pool = rows[i:i + 12]
            if len(pool) != 12:
                raise ValueError("Incomplete candidate pool")
            keep, eligible = pick([r["evidence"] for r in pool], theta, target, mass, margin)
            lift = pool[eligible[0]]["exact"] - pool[keep[-1]]["exact"] if eligible else 0
            trials.append((lift, bool(eligible)))
        selected.append(trials)
    return selected


def choose_edit(records, theta):
    candidates = []
    for target in TARGETS:
        for mass in MASSES:
            for margin in MARGINS:
                trials = replay(records, theta, target, mass, margin)
                gains = [fmean(v for v, _ in t) / 4 for t in trials]
                rate = fmean(on for t in trials for _, on in t)
                if rate >= 1 / 3 and fmean(gains) > 0 and sum(x > 0 for x in gains) >= 2:
                    candidates.append((fmean(gains), -margin, -mass, target, rate))
    if not candidates:
        return None
    gain, margin, mass, target, rate = max(candidates)
    return {"target": target, "mass": -mass, "margin": -margin, "gain": gain, "swap_rate": rate}
