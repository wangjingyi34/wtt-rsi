"""Validate and aggregate the independent ROPES guarded-growth experiment."""

from collections import defaultdict
import argparse
import hashlib
import json
from pathlib import Path
from random import Random
from statistics import fmean

ARMS = ("static", "unconditional", "guarded")


def aggregate(workers, cases, pin):
    if {f'DCU{w["device"]}' for w in workers} != set(pin["seeds_by_device_group"]) or any(w["state"].get("succeeded") != 1 for w in workers):
        raise ValueError("All pinned DCU workers must be complete")
    anchors, rounds, tests = {}, {}, {}
    for worker in workers:
        receipts = []
        for event in worker["events"]:
            kind, raw = event.split("=", 1)
            row = json.loads(raw)
            if kind == "QA_DONE":
                receipts.append(row)
                continue
            if kind == "QA_ANCHOR":
                where, key = anchors, row["seed"]
            elif kind == "QA_ROUND":
                where, key = rounds, (row["seed"], row["arm"], row["round"])
            elif kind == "QA_TEST":
                where, key = tests, (row["seed"], row["arm"])
            else:
                raise ValueError("Unknown worker record")
            if key in where:
                raise ValueError("Duplicate worker record")
            where[key] = row
        expected = pin["seeds_by_device_group"][f'DCU{worker["device"]}']
        if receipts != [{"seeds": expected, "arms": list(ARMS), "case_sha256": pin["cases_sha256"]}]:
            raise ValueError("Worker completion identity mismatch")
    seeds = sorted(anchors)
    if (seeds != [13, 29, 47] or len(rounds) != 27 or len(tests) != 12
            or any(row["lora_parameters"] != 1_024_000 for row in anchors.values())):
        raise ValueError("Unexpected trial size or adapter")
    test_meta = {r["id"]: r["group"] for r in cases if r["split"] == "test"}
    train_ids = {r["id"] for r in cases if r["split"] == "train"}
    for seed in seeds:
        seen = set()
        for turn in range(3):
            pool = rounds[seed, "static", turn]["pool"]
            if len(set(pool)) != 12 or seen & set(pool) or not set(pool) <= train_ids:
                raise ValueError("Invalid or repeated training pool")
            seen.update(pool)
            for arm in ARMS:
                row = rounds[seed, arm, turn]
                selected = set(row["selected"])
                if (row["pool"] != pool or len(selected) != 4 or not selected <= set(pool)
                        or row["optimizer_steps"] != 1 or not 4 <= row["update_tokens"] <= 64
                        or set(row["weights"].values()) != {.5}):
                    raise ValueError("Mismatched update budgets or fixed weights")
                before = set(rounds[seed, arm, turn-1]["refinements"]) if turn else set()
                after = set(row["refinements"])
                if not before <= after or not after <= {"support", "relevance"}:
                    raise ValueError("Invalid refinement transition")
                proposed = arm != "static" and turn < 2
                if (row["guard"] is not None) != proposed:
                    raise ValueError("Refinement schedule diverged")
                accepted = proposed and (arm == "unconditional" or row["guard"]["commit"])
                if len(after) - len(before) != int(accepted):
                    raise ValueError("Observed refinement did not follow its rule")
    outcome = {}
    for key, row in tests.items():
        items = row["rows"]
        if (len(items) != 120 or {r["id"]:r["group"] for r in items} != test_meta
                or any(r["exact"] not in (0, 1) for r in items)):
            raise ValueError("Held-out coverage or score mismatch")
        outcome[key] = {r["id"]: r["exact"] for r in items}
    groups = defaultdict(list)
    for key, group in sorted(test_meta.items()):
        groups[group].append(key)
    blocks = [groups[g] for g in sorted(groups)]
    contrasts = {}
    for a,b in (("guarded","static"),("unconditional","static"),("guarded","unconditional")):
        delta = {k: fmean(outcome[s,a][k] - outcome[s,b][k] for s in seeds) for k in test_meta}
        rng = Random(778)
        draws = sorted(fmean(delta[k] for block in rng.choices(blocks,k=len(blocks)) for k in block)
                       for _ in range(4000))
        contrasts[f"{a}_vs_{b}"] = {"change": fmean(delta.values()), "ci95": [draws[100],draws[3899]],
                                    "per_seed_change": [fmean(outcome[s,a][k]-outcome[s,b][k] for k in test_meta)
                                                        for s in seeds]}
    return {
        "seeds": seeds, "test_groups":len(blocks), "n_test":len(test_meta),
        "arms": {arm:[sum(outcome[s,arm].values()) for s in seeds] for arm in ("anchor", *ARMS)},
        "contrasts": contrasts,
        "guarded_accepts":sum(r["guard"]["commit"] for (_,a,_), r in rounds.items()
                              if a=="guarded" and r["guard"] is not None),
        "selected_overlap":{arm:sum(len(set(rounds[s,arm,turn]["selected"]) & set(rounds[s,"static",turn]["selected"]))
                                    for s in seeds for turn in range(3)) for arm in ARMS[1:]},
        "training_tokens":{arm:sum(r["update_tokens"] for (_,a,_),r in rounds.items() if a==arm) for arm in ARMS},
        "rounds":list(rounds.values()), "outcomes":list(tests.values())
    }


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("workers",type=Path)
    p.add_argument("cases",type=Path)
    p.add_argument("dispatch",type=Path)
    a=p.parse_args()
    pin=json.loads(a.dispatch.read_text())
    raw=a.cases.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=pin["cases_sha256"]:
        raise ValueError("Cohort checksum changed")
    print(json.dumps(aggregate(json.loads(a.workers.read_text()),json.loads(raw)["cases"],pin),
                     indent=2,sort_keys=True))
