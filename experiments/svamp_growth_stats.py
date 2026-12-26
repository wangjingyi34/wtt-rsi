"""Audit shared-budget SVAMP updates and compute template-paired intervals."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from random import Random
from statistics import fmean

from svamp_growth_cohort import PARENTS

SEEDS = (13, 29, 47)
ARMS = ("static", "balanced", "adaptive")
ROUNDS = 12


def aggregate(workers, cases, plan, env):
    test = {r["id"]: (r["group"], r["parent"], r["child"]) for r in cases if r["split"] == "test"}
    train = {r["id"]: r for r in cases if r["split"] == "train"}
    if len(test) != 499 or len(train) != 308 or sorted(w["seed"] for w in workers) != list(SEEDS):
        raise ValueError("Unexpected cohort or seeds")
    rounds, chunks = {}, defaultdict(dict)
    for w in workers:
        seed = w["seed"]
        if w["status"].get("succeeded") != 1:
            raise ValueError(f"Incomplete worker {seed}")
        once = {}
        for event in w["events"]:
            kind, raw = event.split("=", 1)
            row = json.loads(raw)
            if row["seed"] != seed:
                raise ValueError("Wrong event seed")
            if kind == "QA_ROUND":
                dst, k = rounds, (seed, row["arm"], row["round"])
            elif kind == "QA_TEST":
                dst, k = chunks[seed, row["arm"]], row["offset"]
            elif kind in {"QA_ANCHOR", "QA_DONE"}:
                dst, k = once, kind
            else:
                raise ValueError("Unknown event")
            if k in dst:
                raise ValueError("Duplicate event")
            dst[k] = row
        if once != {"QA_ANCHOR": {"seed": seed, "lora_parameters": 1024000},
                    "QA_DONE": {"seed": seed, "phase": "confirm", "data_sha256": env["CASE_SHA256"],
                                "plan_sha256": env["PLAN_SHA256"]}}:
            raise ValueError("Wrong freeze or model receipt")
    if len(rounds) != 108 or len(chunks) != 9:
        raise ValueError("Wrong run size")
    results = {}
    for seed in SEEDS:
        for turn in range(ROUNDS):
            pool = rounds[seed, "static", turn]["pool"]
            if set(pool) != set(PARENTS):
                raise ValueError("Missing candidate parent")
            for p, ids in pool.items():
                rows = [train[i] for i in ids]
                if (len(ids) != 4 or len(set(ids)) != 4 or any(r["parent"] != p for r in rows)
                        or sum(r["child"] for r in rows) != 2):
                    raise ValueError("Unmatched pool composition")
            for arm in ARMS:
                row = rounds[seed, arm, turn]
                if row["pool"] != pool or row["optimizer_steps"] != 1 or len(row["selected"]) != 4:
                    raise ValueError("Unmatched update budget")
                for p, i in zip(PARENTS, row["selected"]):
                    child = plan["parents"][p]["child"]
                    if arm == "balanced":
                        target = turn % 2
                    elif arm == "adaptive" and child is not None:
                        target = child if turn % 4 != 3 else 1 - child
                    else:
                        target = None
                    if (row["requests"][p] != target or i not in pool[p]
                            or (target is not None and train[i]["child"] != target)):
                        raise ValueError("Unfrozen selection or leaf mismatch")
        for arm in ARMS:
            pieces = chunks[seed, arm]
            if sorted(pieces) != list(range(0, len(test), 100)):
                raise ValueError("Incomplete holdout")
            items = [x for offset in sorted(pieces) for x in pieces[offset]["rows"]]
            if (len(items) != len(test) or {x["id"]:(x["group"],x["parent"],x["child"]) for x in items} != test
                    or any(type(x["exact"]) != int or x["exact"] not in (0,1) for x in items)):
                raise ValueError("Holdout coverage or outcomes failed verification")
            results[seed,arm] = {x["id"]:x["exact"] for x in items}
    blocks = defaultdict(list)
    for i in sorted(test):
        blocks[test[i][0]].append(i)
    groups = list(blocks.values())
    contrasts = {}
    for a,b in (("adaptive","static"),("adaptive","balanced"),("balanced","static")):
        by_seed = [{i:results[s,a][i]-results[s,b][i] for i in test} for s in SEEDS]
        delta = {i:fmean(v[i] for v in by_seed) for i in test}
        rng = Random(487)
        draws = sorted(fmean(delta[i] for chosen in rng.choices(groups,k=len(groups)) for i in chosen)
                       for _ in range(10000))
        contrasts[f"{a}_vs_{b}"] = {"change":fmean(delta.values()),"ci95":[draws[250],draws[9749]],
            "seed_change":[fmean(x.values()) for x in by_seed],
            "wrong_to_right":[sum(v==1 for v in x.values()) for x in by_seed],
            "right_to_wrong":[sum(v==-1 for v in x.values()) for x in by_seed]}
    overlaps = {f'{a}_vs_{b}':[sum(len(set(rounds[s,a,t]["selected"]) &
                                          set(rounds[s,b,t]["selected"])) for t in range(ROUNDS)) for s in SEEDS]
                for a,b in (("adaptive","static"),("adaptive","balanced"),("balanced","static"))}
    primary = contrasts["adaptive_vs_static"]
    exposure = {a: {p: [sum(train[rounds[seed,a,turn]["selected"][i]]["child"]
                              for turn in range(ROUNDS)) for seed in SEEDS]
                    for i,p in enumerate(PARENTS)} for a in ARMS}
    by_operation_count = {}
    for child, label in enumerate(("single_operation", "multi_operation")):
        ids = [i for i, v in test.items() if v[2] == child]
        by_operation_count[label] = {"n_test": len(ids), "exact_by_seed": {
            a: [sum(results[s,a][i] for i in ids) for s in SEEDS] for a in ARMS}}
    return {
        "exploratory_operation_breakdown": by_operation_count,
        "seeds":SEEDS, "n_test":len(test), "template_groups":len(groups), "contrasts":contrasts,
        "stable_gain_on_fixed_seeds":bool(any(e["child"] is not None for e in plan["parents"].values())
            and all(x<48 for x in overlaps["adaptive_vs_static"]) and primary["ci95"][0] > 0
            and all(x>0 for x in primary["seed_change"])),
        "exact_counts":{a:[sum(results[s,a].values()) for s in SEEDS] for a in ARMS},
        "overlap":overlaps,"multi_operation_exposures":exposure,"frozen_plan":plan,"phase_pins":env,
        "rounds":list(rounds.values()),"outcomes":[c for v in chunks.values() for c in v.values()],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("workers","cases","plan","dispatch"):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    pin=json.loads(a.dispatch.read_text())["env"]
    raw=a.plan.read_bytes()
    cases=[r for r in json.loads(a.cases.read_text())["cases"] if r["split"]!="calibration"]
    payload=json.dumps({"cases":cases},sort_keys=True,ensure_ascii=True,separators=(",",":")).encode()
    if hashlib.sha256(raw).hexdigest()!=pin["PLAN_SHA256"] or hashlib.sha256(payload).hexdigest()!=pin["CASE_SHA256"]:
        raise ValueError("Frozen cohort mismatch")
    print(json.dumps(aggregate(json.loads(a.workers.read_text()),cases,json.loads(raw),pin),indent=2,sort_keys=True))
