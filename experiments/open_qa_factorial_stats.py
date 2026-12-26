"""Check matched QA training receipts and calculate paired article intervals."""

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
from random import Random
from statistics import fmean

ARMS = ("static", "weight", "growth", "full")
SEEDS = (13, 29, 47)


def verify(data, dispatch, frozen):
    done, rounds, tests, anchors = {}, {}, {}, {}
    for worker in data:
        if worker["state"].get("succeeded") != 1:
            raise ValueError("Both Jobs must finish successfully")
        new = sum(w == "QA_DONE" for w, _, _ in [s.partition("=") for s in worker["events"]])
        if new != 1:
            raise ValueError("Expected one completion receipt per worker")
        for line in worker["events"]:
            key, _, txt = line.partition("=")
            obj = json.loads(txt)
            if key == "QA_DONE":
                if obj["case_sha256"] != dispatch["cases_sha256"] or tuple(obj["arms"]) != ARMS:
                    raise ValueError("Completion receipt mismatches dispatch")
                if obj["seeds"] != dispatch["seeds_by_device_group"]["DCU" + str(worker["device"])]:
                    raise ValueError("Unexpected seeds on device")
                index, dest = worker["device"], done
            elif key == "QA_ROUND":
                index, dest = (obj["seed"], obj["arm"], obj["round"]), rounds
            elif key == "QA_TEST":
                index, dest = (obj["seed"], obj["arm"]), tests
            elif key == "QA_ANCHOR":
                index, dest = obj["seed"], anchors
            else:
                raise ValueError("Unknown worker receipt")
            if index in dest:
                raise ValueError("Duplicate receipt")
            dest[index] = obj
    if len(done) != 2 or set(anchors) != set(SEEDS) or len(rounds) != 48 or len(tests) != 15:
        raise ValueError("Incomplete four-arm replay")
    if hashlib.sha256(frozen.read_bytes()).hexdigest() != dispatch["cases_sha256"]:
        raise ValueError("Frozen cohort digest mismatch")
    rows = json.loads(frozen.read_text())["cases"]
    gold_ids = {x["id"]: x["group"] for x in rows if x["split"] == "test"}
    train_ids = {x["id"] for x in rows if x["split"] == "train"}
    for seed in SEEDS:
        seen = set()
        if anchors[seed]["lora_parameters"] != 1024000:
            raise ValueError("Incorrect LoRA parameter count")
        for turn in range(4):
            wanted = rounds[seed, "static", turn]["pool"]
            if len(set(wanted)) != 12 or seen & set(wanted) or not set(wanted) <= train_ids:
                raise ValueError("Pool novelty, membership or size mismatch")
            seen.update(wanted)
            for arm in ARMS:
                r = rounds[seed, arm, turn]
                selected = set(r["selected"])
                weights = r["weights"]
                grown = r["refinements"]
                if (set(weights) != {"support", "relevance"} or not all(0 < x < 1 for x in weights.values())
                        or not math.isclose(sum(weights.values()), 1.0)
                        or not set(grown) <= set(weights)):
                    raise ValueError("Invalid branch weights or refinement")
                if arm in ("static", "growth") and set(weights.values()) != {.5}:
                    raise ValueError("A fixed-weight arm changed branch weights")
                if len(grown) != (turn // 2 + 1 if arm in ("growth", "full") else 0):
                    raise ValueError("A structure arm changed at the wrong round")
                if turn and not set(rounds[seed, arm, turn - 1]["refinements"]) <= set(grown):
                    raise ValueError("Previously refined criteria disappeared")
                if (not 0 <= r["gate_pass"] <= 12
                        or r["selected_below_gate"] != max(0, 4 - r["gate_pass"])):
                    raise ValueError("Unexpected preferred admission fallback")
                if (r["pool"] != wanted or len(r["selected"]) != 4 or len(selected) != 4
                        or not selected <= set(wanted) or r["optimizer_steps"] != 1
                        or not math.isfinite(r["grad_norm"]) or not 4 <= r["update_tokens"] <= 80):
                    raise ValueError("Mismatched pool, selected set, or update")
        for arm in ("anchor", *ARMS):
            r = tests[seed, arm]["rows"]
            if (len(r) != 80 or {x["id"]: x["group"] for x in r} != gold_ids
                    or any(x["exact"] not in (0, 1) for x in r)):
                raise ValueError("Outcome ledger mismatches holdout")
    return rounds, tests, anchors


def summary(rounds, tests, anchors):
    values = {(seed, arm): {r["id"]: r for r in t["rows"]} for (seed, arm), t in tests.items()}
    arms = {arm: {
        "correct_by_seed": {seed: sum(r["exact"] for r in values[seed, arm].values()) for seed in SEEDS},
        "update_steps": sum(r["optimizer_steps"] for (_, aim, _), r in rounds.items() if aim == arm),
        "update_tokens": sum(r["update_tokens"] for (_, aim, _), r in rounds.items() if aim == arm),
        "below_gate_selected": sum(r["selected_below_gate"] for (_, aim, _), r in rounds.items() if aim == arm),
        "gate_pass_by_seed": {seed: sum(r["gate_pass"] for (s, aim, _), r in rounds.items()
                                        if seed == s and aim == arm) for seed in SEEDS},
    } for arm in ("anchor", *ARMS)}

    def contrast(coefficients):
        groups = defaultdict(list)
        for key, case in sorted(values[SEEDS[0], "static"].items()):
            groups[case["group"]].append(fmean(
                sum(coef * values[seed, arm][key]["exact"] for arm, coef in coefficients.items())
                for seed in SEEDS
            ))
        blocks = [groups[key] for key in sorted(groups)]
        rng = Random(261227)
        reps = sorted(fmean(x for block in rng.choices(blocks, k=len(blocks)) for x in block)
                      for _ in range(4000))
        return {"delta_exact": fmean(x for block in blocks for x in block),
                "ci95": [reps[100], reps[3899]], "article_groups": len(blocks)}
    effects = {f"{a}_vs_{b}": contrast({a: 1, b: -1}) for a, b in
               (("full", "static"), ("weight", "static"), ("growth", "static"), ("full", "anchor"))}
    effects["interaction"] = contrast({"full": 1, "growth": -1, "weight": -1, "static": 1})
    return {"scope": "public_open_response_qa_matched_35b_lora",
            "arms": arms, "anchors": anchors, "seeds": list(SEEDS), "test_cases": 80,
            "contrasts": effects,
            "outcomes": list(tests.values()), "rounds": list(rounds.values())}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("job_receipts", type=Path)
    p.add_argument("dispatch_receipt", type=Path)
    p.add_argument("frozen_cases", type=Path)
    a = p.parse_args()
    d = json.loads(a.job_receipts.read_text())
    config = json.loads(a.dispatch_receipt.read_text())
    print(json.dumps(summary(*verify(d, config, a.frozen_cases)), indent=2, sort_keys=True))
