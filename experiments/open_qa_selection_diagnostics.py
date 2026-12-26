"""Compare curriculum selections and outcome flips in a frozen 35B replay."""

import argparse
import json
from pathlib import Path


def compare(run):
    rounds = {}
    for row in run["rounds"]:
        key = (row["seed"], row["round"], row["arm"])
        if key in rounds or len(set(row["selected"])) != 4 or not set(row["selected"]) <= set(row["pool"]):
            raise ValueError("Invalid archived selection ledger")
        rounds[key] = row
    test = {}
    for row in run["outcomes"]:
        key = (row["seed"], row["arm"])
        cases = {case["id"]: (case["group"], case["exact"]) for case in row["rows"]}
        if len(cases) != 80 or key in test:
            raise ValueError("Invalid archived outcome ledger")
        test[key] = cases
    result = {}
    for arm in ("weight", "growth", "full"):
        overlap, flips = [], {}
        for seed in run["seeds"]:
            for turn in range(4):
                left, right = (rounds[seed, turn, name] for name in ("static", arm))
                if left["pool"] != right["pool"]:
                    raise ValueError("Arms must share the same candidate pool")
                overlap.append(len(set(left["selected"]) & set(right["selected"])))
            ref, obs = (test[seed, name] for name in ("static", arm))
            if obs.keys() != ref.keys() or any(ref[k][0] != obs[k][0] for k in ref):
                raise ValueError("Arms must share the same held-out cases and groups")
            delta = [obs[k][1] - ref[k][1] for k in ref]
            flips[seed] = {"improved": delta.count(1), "regressed": delta.count(-1)}
        result[arm] = {"shared_selected_slots": sum(overlap),
                       "total_selected_slots": 4 * len(overlap),
                       "identical_selection_sets": overlap.count(4),
                       "paired_rounds": len(overlap), "heldout_flips": flips}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(json.loads(args.receipt.read_text())), sort_keys=True, indent=2))
