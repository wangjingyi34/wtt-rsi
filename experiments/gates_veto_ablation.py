"""Isolate the GATES veto under a shared calibration false-accept budget."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from random import Random
from statistics import fmean

from .evaluation_portfolio import VIEWS, apb_rows, ci, read, RESAMPLES

FPR_CAP = .25
GRID = tuple(i / 100 for i in range(102))


def fit(rows, use_veto):
    # The last cutoff fails closed. Both arms have the same continuous-score
    # inputs, clean labels and per-view empirical false-accept constraint.
    best, cuts = None, None
    for floor in GRID:
        flags = [(tuple(r["views"][v]["gates"] for v in VIEWS),
                  tuple(r["views"][v]["robust_mean"] >= floor for v in VIEWS), r["label"])
                 for r in rows]
        neg = sum(not y for _, _, y in flags)
        pos = len(flags) - neg
        for veto in GRID if use_veto else (0.,):
            pairs = [[(bits[i] and levels[i] >= veto, y) for levels, bits, y in flags]
                     for i in range(len(VIEWS))]
            fprs = [sum(p and not y for p, y in view) / neg for view in pairs]
            if max(fprs) > FPR_CAP:
                continue
            tprs = [sum(p and y for p, y in view) / pos for view in pairs]
            value = (min(tprs), fmean(tprs), -max(fprs), -veto, -floor)
            if best is None or value > best:
                best, cuts = value, (floor, veto)
    if cuts is None:
        raise ValueError("No feasible fail-closed setting")
    return cuts


def summary(rows, arm, view):
    index = VIEWS.index(view)
    yes = [r["decisions"][arm][index] for r in rows if r["label"]]
    no = [r["decisions"][arm][index] for r in rows if not r["label"]]
    return {"sensitivity": fmean(yes), "false_acceptance": fmean(no),
            "accepted_correct": sum(yes), "accepted_incorrect": sum(no),
            "positives": len(yes), "negatives": len(no)}


def run(path):
    hashes = {}
    files = [read(f, hashes) for f in sorted(path.glob("raw_part*.json"))]
    cal, test = [list(apb_rows(r for d in files for r in d[s])) for s in ("calibration", "test")]
    cal_groups, test_groups = [{(r["domain"],r["group"]) for r in s} for s in (cal,test)]
    if (len(cal),len(test),len(cal_groups),len(test_groups)) != (135,615,27,123) or cal_groups & test_groups:
        raise ValueError("APB split mismatch")
    cuts = {a:fit(cal, a=="veto") for a in ("mean","veto")}
    cuts["fixed_floor_veto"] = (cuts["mean"][0], cuts["veto"][1])
    for r in cal + test:
        r["decisions"] = {a:[int(r["views"][v]["robust_mean"] >= floor and
                                  r["views"][v]["gates"] >= veto) for v in VIEWS]
                          for a,(floor,veto) in cuts.items()}
    report = {label:{a:{v:summary(rows,a,v) for v in VIEWS} for a in cuts}
              for label,rows in (("calibration",cal),("test",test))}
    blocks = defaultdict(list)
    for r in test:
        blocks[r["domain"],r["group"]].append(r)
    strata = defaultdict(list)
    for (domain,_), block in sorted(blocks.items()):
        strata[domain].append(block)
    effects = {a:{v:defaultdict(list) for v in VIEWS} for a in ("veto","fixed_floor_veto")}
    rng = Random(739)
    for _ in range(RESAMPLES):
        rows = [r for layer in strata.values() for block in rng.choices(layer,k=len(layer)) for r in block]
        for arm, effect in effects.items():
            for i,v in enumerate(VIEWS):
                d = defaultdict(list)
                for r in rows:
                    d[r["label"]].append(r["decisions"][arm][i]-r["decisions"]["mean"][i])
                effect[v]["sensitivity"].append(fmean(d[1]))
                effect[v]["false_acceptance"].append(fmean(d[0]))
    return {"thresholds":{a:dict(score=x,critical=y) for a,(x,y) in cuts.items()},
            "false_accept_cap_per_calibration_view":FPR_CAP, "query_groups":len(test_groups), "resamples":RESAMPLES,
            **report, "paired_minus_mean_ci95":{a:{v:{k:ci(x) for k,x in row.items()}
                                                            for v,row in values.items()} for a,values in effects.items()},
            "source_sha256":hashes}


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    print(json.dumps(run(p.parse_args().source),indent=2,sort_keys=True))
