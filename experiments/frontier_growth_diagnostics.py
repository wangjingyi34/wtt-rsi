"""Block cross-validation on previously collected ROPES calibration outputs."""

import argparse
import json
from pathlib import Path
from statistics import fmean

from deployment.frontier_growth import choose_edit, replay


def evaluate(data):
    records = data["records"]
    pools = len(records[0]["rows"]) // 12
    sizes = {
        "pools_per_seed": pools, "seeds": [r["seed"] for r in records],
        "cuts": [], "unconditional": "Exploratory development replay; no policy update",
    }
    if any(len(r["rows"]) != pools * 12 for r in records):
        raise ValueError("Nonmatching pool counts")
    groups = [x["group"] for x in records[0]["rows"]]
    if len(set(groups)) != len(groups) or any([x["group"] for x in r["rows"]] != groups for r in records):
        raise ValueError("Group blocks must align across seeds")
    for fold in range(3):
        def split(held_out):
            return [{"seed": r["seed"], "rows": [x for i, x in enumerate(r["rows"])
                      if (i // 12 % 3 == fold) == held_out]} for r in records]
        fit, test = split(False), split(True)
        # Fixed threshold preselected for this diagnostic. The previous calibrated
        # threshold used all 144 groups and would leak into held-out folds.
        theta = 0.4
        plan = choose_edit(fit, theta)
        effects = replay(test, theta, plan["target"], plan["mass"], plan["margin"]) if plan else [
            [(0, False)] * (len(rec["rows"]) // 12) for rec in test]
        sizes["cuts"].append({
            "fold": fold, "plan": plan, "held_out_effects": effects,
            "mean_lift": fmean(v for seed in effects for v, _ in seed) / 4,
            "swap_rate": fmean(on for seed in effects for _, on in seed),
        })
    return sizes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(json.loads(args.data.read_text())), sort_keys=True, indent=2))
