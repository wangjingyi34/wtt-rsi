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


def load_apb(path):
    hashes = {}
    files = [read(f, hashes) for f in sorted(path.glob("raw_part*.json"))]
    cal, test = [list(apb_rows(r for d in files for r in d[s])) for s in ("calibration", "test")]
    cal_groups, test_groups = [{(r["domain"],r["group"]) for r in s} for s in (cal,test)]
    if (len(cal),len(test),len(cal_groups),len(test_groups)) != (135,615,27,123) or cal_groups & test_groups:
        raise ValueError("APB split mismatch")
    return cal, test, hashes


def assign_decisions(rows, cuts):
    for row in rows:
        row["decisions"] = {
            arm: [int(row["views"][view]["robust_mean"] >= floor
                      and row["views"][view]["gates"] >= veto) for view in VIEWS]
            for arm, (floor, veto) in cuts.items()
        }


def domain_transfer(path):
    """Fit on the other domains' calibration traces, then test in one domain."""
    calibration, test, hashes = load_apb(path)
    domains = sorted({r["domain"] for r in test})
    results = {}
    for domain in domains:
        train = [r for r in calibration if r["domain"] != domain]
        target = [r for r in test if r["domain"] == domain]
        cuts = {arm: fit(train, arm == "veto") for arm in ("mean", "veto")}
        cuts["fixed_floor_veto"] = (cuts["mean"][0], cuts["veto"][1])
        assign_decisions(train + target, cuts)
        results[domain] = {
            "calibration_n": len(train),
            "test_n": len(target),
            "test_groups": len({row["group"] for row in target}),
            "thresholds": {arm: dict(score=floor, critical=veto)
                           for arm, (floor, veto) in cuts.items()},
            "test": {arm: {view: summary(target, arm, view) for view in VIEWS} for arm in cuts},
        }
    return {
        "scope": "Retrospective leave-one-domain-out threshold transfer",
        "false_accept_cap_per_calibration_view": FPR_CAP,
        "domains": results,
        "source_sha256": hashes,
    }


def run(path):
    cal, test, hashes = load_apb(path)
    cuts = {a:fit(cal, a=="veto") for a in ("mean","veto")}
    cuts["fixed_floor_veto"] = (cuts["mean"][0], cuts["veto"][1])
    assign_decisions(cal + test, cuts)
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
            "false_accept_cap_per_calibration_view":FPR_CAP, "query_groups":len({(row["domain"], row["group"]) for row in test}), "resamples":RESAMPLES,
            **report, "paired_minus_mean_ci95":{a:{v:{k:ci(x) for k,x in row.items()}
                                                            for v,row in values.items()} for a,values in effects.items()},
            "source_sha256":hashes}


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("--domain-transfer", action="store_true")
    args = p.parse_args()
    result = domain_transfer(args.source) if args.domain_transfer else run(args.source)
    print(json.dumps(result, indent=2, sort_keys=True))
