"""Validate a matched DROP rollout and estimate paired passage-cluster intervals."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from random import Random
from statistics import fmean

ARMS = ("static", "unguided", "adaptive")
SEEDS = (13, 29, 47)


def aggregate(workers, cases, plan, env):
    test = {r["id"]: r["group"] for r in cases if r["split"] == "test"}
    train = {r["id"] for r in cases if r["split"] == "train"}
    if len(test) != 600 or len(train) != 72 or sorted(w["seed"] for w in workers) != list(SEEDS):
        raise ValueError("Invalid design or seeds")
    rounds, outcomes = {}, defaultdict(dict)
    for worker in workers:
        seed, once = worker["seed"], {}
        if worker["status"].get("succeeded") != 1:
            raise ValueError("Incomplete worker")
        for event in worker["events"]:
            kind, raw = event.split("=", 1)
            row = json.loads(raw)
            if row["seed"] != seed:
                raise ValueError("Wrong event seed")
            if kind == "QA_TEST":
                dest, key = outcomes[seed, row["arm"]], row["offset"]
            elif kind == "QA_ROUND":
                dest, key = rounds, (seed, row["arm"], row["round"])
            elif kind in {"QA_ANCHOR", "QA_DONE"}:
                dest, key = once, kind
            else:
                raise ValueError("Unknown worker event")
            if key in dest:
                raise ValueError("Duplicate event")
            dest[key] = row
        expected = {"QA_ANCHOR": {"seed": seed, "lora_parameters": 1024000},
                    "QA_DONE": {"seed": seed, "phase": "confirm", "data_sha256": env["CASE_SHA256"],
                                "plan_sha256": env["PLAN_SHA256"]}}
        if once != expected:
            raise ValueError("Wrong worker receipt")
    if len(rounds) != 36 or len(outcomes) != 9:
        raise ValueError("Wrong experiment size")
    exact = {}
    for s in SEEDS:
        used = set()
        for turn in range(4):
            pool = rounds[s, "static", turn]["pool"]
            if len(pool) != 12 or len(set(pool)) != 12 or set(pool) & used or not set(pool) <= train:
                raise ValueError("Invalid pool")
            used.update(pool)
            for arm in ARMS:
                r = rounds[s, arm, turn]
                selected, fixed, eligible = r["selected"], r["fixed"], r["eligible"]
                if (r["pool"] != pool or r["optimizer_steps"] != 1
                        or not 12 <= r["sampled_tokens"] <= 192 or not 4 <= r["update_tokens"] <= 64
                        or not len(selected) == len(set(selected)) == len(fixed) == len(set(fixed)) == 4
                        or (set(eligible) & set(fixed)) or not (set(eligible) | set(fixed)) <= set(pool)):
                    raise ValueError("Budget or membership changed")
                if arm == "static" or not eligible:
                    if selected != fixed:
                        raise ValueError("Unexpected substitution")
                elif (selected[:3] != fixed[:3] or selected[-1] not in eligible
                      or (arm == "adaptive" and selected[-1] != eligible[0])):
                    raise ValueError("Incorrect substitution")
        for arm in ARMS:
            parts = outcomes[s, arm]
            if sorted(parts) != list(range(0, 600, 100)):
                raise ValueError("Incomplete outcome chunks")
            items = [x for at in sorted(parts) for x in parts[at]["rows"]]
            if (len(items) != 600 or {x["id"]: x["group"] for x in items} != test
                    or any(type(x["exact"]) != int or x["exact"] not in (0, 1) for x in items)):
                raise ValueError("Invalid holdout audit")
            exact[s, arm] = {x["id"]: x["exact"] for x in items}
    groups = defaultdict(list)
    for key, group in sorted(test.items()):
        groups[group].append(key)
    blocks = [groups[k] for k in sorted(groups)]
    contrasts = {}
    for a, b in (("adaptive", "static"), ("adaptive", "unguided"), ("unguided", "static")):
        paired = [[exact[s, a][i] - exact[s, b][i] for i in test] for s in SEEDS]
        delta = dict(zip(test, map(fmean, zip(*paired))))
        rng = Random(971)
        reps = sorted(fmean(delta[i] for block in rng.choices(blocks, k=len(blocks)) for i in block)
                      for _ in range(10000))
        contrasts[f"{a}_vs_{b}"] = {
            "change": fmean(delta.values()), "ci95": [reps[250], reps[9749]],
            "seed_change": [fmean(x) for x in paired],
            "wrong_to_right": [x.count(1) for x in paired], "right_to_wrong": [x.count(-1) for x in paired]}
    primary, secondary = contrasts["adaptive_vs_static"], contrasts["adaptive_vs_unguided"]
    swaps = {a: [sum(rounds[s, a, t]["selected"] != rounds[s, a, t]["fixed"] for t in range(4))
                 for s in SEEDS] for a in ARMS}
    return {
        "n_test": len(test), "passage_groups": len(groups), "seeds": list(SEEDS),
        "stable_gain_on_fixed_seeds": bool(all(swaps["adaptive"]) and primary["ci95"][0] > 0
                                           and all(x > 0 for x in primary["seed_change"])),
        "ranking_advantage": secondary["ci95"][0] > 0,
        "exact_counts": {a: [sum(exact[s, a].values()) for s in SEEDS] for a in ARMS},
        "overlap_with_static": {a: [sum(len(set(rounds[s, a, t]["selected"]) &
                                              set(rounds[s, "static", t]["selected"])) for t in range(4))
                                   for s in SEEDS] for a in ARMS},
        "swaps": swaps, "contrasts": contrasts, "frozen_plan": plan,
        "tokens": {a: {k: [sum(rounds[s, a, t][k] for t in range(4)) for s in SEEDS]
                       for k in ("sampled_tokens", "update_tokens")} for a in ARMS},
        "phase_pins": env, "rounds": list(rounds.values()),
        "outcomes": [part for row_chunks in outcomes.values() for part in row_chunks.values()],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("workers", "cases", "plan", "dispatch"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    env = json.loads(a.dispatch.read_bytes())["env"]
    raw = a.plan.read_bytes()
    rows = [r for r in json.loads(a.cases.read_bytes())["cases"] if r["split"] != "calibration"]
    payload = json.dumps({"cases": rows}, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode()
    if hashlib.sha256(raw).hexdigest() != env["PLAN_SHA256"] or hashlib.sha256(payload).hexdigest() != env["CASE_SHA256"]:
        raise ValueError("Frozen input mismatch")
    result = aggregate(json.loads(a.workers.read_bytes()), rows, json.loads(raw), env)
    print(json.dumps(result, sort_keys=True, indent=2))
