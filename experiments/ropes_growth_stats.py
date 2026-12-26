"""Validate frozen confirmation receipts and compute paired background intervals."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from random import Random
from statistics import fmean

SEEDS = (13, 29, 47)
ARMS = ("static", "unconditional", "guarded")


def aggregate(workers, cases, plan, env):
    test = {r["id"]: r["group"] for r in cases if r["split"] == "test"}
    train = {r["id"] for r in cases if r["split"] == "train"}
    if len(test) != 360 or len(train) != 60 or sorted(w["seed"] for w in workers) != list(SEEDS):
        raise ValueError("Wrong frozen design")
    rounds, tests = {}, {}
    for worker in workers:
        seed = worker["seed"]
        if worker["status"].get("succeeded") != 1:
            raise ValueError(f"Worker {seed} did not complete")
        once = {}
        for event in worker["events"]:
            kind, raw = event.split("=", 1)
            row = json.loads(raw)
            if row["seed"] != seed:
                raise ValueError("Record associated with wrong worker")
            if kind == "QA_ROUND":
                out, key = rounds, (seed, row["arm"], row["round"])
            elif kind == "QA_TEST":
                out, key = tests, (seed, row["arm"])
            elif kind in {"QA_ANCHOR", "QA_DONE"}:
                out, key = once, kind
            else:
                raise ValueError("Unknown worker event")
            if key in out:
                raise ValueError("Duplicate worker event")
            out[key] = row
        if once != {
            "QA_ANCHOR": {"seed": seed, "lora_parameters": 1024000},
            "QA_DONE": {"seed": seed, "phase": "confirm", "data_sha256": env["CASE_SHA256"],
                        "plan_sha256": env["PLAN_SHA256"]},
        }:
            raise ValueError("Frozen policy or input digest mismatch")
    if len(tests) != 9 or len(rounds) != 27:
        raise ValueError("Wrong number of outcomes or rounds")
    outcomes = {}
    for seed in SEEDS:
        seen = set()
        for turn in range(3):
            pool = rounds[seed, "static", turn]["pool"]
            if len(set(pool)) != 12 or set(pool) & seen or not set(pool) <= train:
                raise ValueError("Invalid candidate pool")
            seen.update(pool)
            for arm in ARMS:
                row = rounds[seed, arm, turn]
                picked = set(row["selected"])
                expected = [edit["target"] for edit in plan["decisions"][:turn]
                            if arm == "unconditional" or (arm == "guarded" and edit["commit"])]
                if (row["pool"] != pool or len(row["selected"]) != 4 or len(picked) != 4
                        or not picked <= set(pool) or row["grown"] != expected
                        or row["optimizer_steps"] != 1 or not 4 <= row["update_tokens"] <= 64
                        or not 12 <= row["sampled_tokens"] <= 192):
                    raise ValueError("Budget or frozen edit violation")
        for arm in ARMS:
            items = tests[seed, arm]["rows"]
            if (len(items) != len(test) or {r["id"]: r["group"] for r in items} != test
                    or any(type(r["exact"]) != int or r["exact"] not in (0, 1) for r in items)):
                raise ValueError("Holdout coverage or outcome mismatch")
            outcomes[seed, arm] = {r["id"]: r["exact"] for r in items}
    groups = defaultdict(list)
    for key, group in sorted(test.items()):
        groups[group].append(key)
    blocks = [groups[g] for g in sorted(groups)]
    contrasts = {}
    for a, b in (("guarded", "static"), ("unconditional", "static"), ("guarded", "unconditional")):
        by_seed = {s: {k: outcomes[s, a][k] - outcomes[s, b][k] for k in test} for s in SEEDS}
        delta = {k: fmean(by_seed[s][k] for s in SEEDS) for k in test}
        rng = Random(778)
        boot = sorted(fmean(delta[k] for block in rng.choices(blocks, k=len(blocks)) for k in block)
                      for _ in range(10000))
        contrasts[f"{a}_vs_{b}"] = {
            "change": fmean(delta.values()), "ci95": [boot[250], boot[9749]],
            "per_seed_change": [fmean(by_seed[s].values()) for s in SEEDS],
            "wrong_to_right": [sum(x == 1 for x in by_seed[s].values()) for s in SEEDS],
            "right_to_wrong": [sum(x == -1 for x in by_seed[s].values()) for s in SEEDS],
        }
    primary = contrasts["guarded_vs_static"]
    accepts = sum(d["commit"] for d in plan["decisions"])
    return {
        "seeds": SEEDS, "n_test": len(test), "test_groups": len(groups),
        "bootstrap_draws": 10000, "contrasts": contrasts, "committed_edits_per_seed": accepts,
        "stable_gain_on_fixed_seeds": bool(accepts and primary["ci95"][0] > 0
                                           and all(x > 0 for x in primary["per_seed_change"])),
        "exact_counts": {a: [sum(outcomes[s, a].values()) for s in SEEDS] for a in ARMS},
        "selected_overlap": {a: [sum(len(set(rounds[s, a, t]["selected"]) &
                                             set(rounds[s, "static", t]["selected"])) for t in range(3))
                                 for s in SEEDS] for a in ARMS},
        "tokens": {a: {k: [sum(rounds[s, a, t][k] for t in range(3)) for s in SEEDS]
                       for k in ("sampled_tokens", "update_tokens")} for a in ARMS},
        "phase_pins": env, "rounds": list(rounds.values()), "outcomes": list(tests.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("workers", "cases", "plan", "dispatch"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    env = json.loads(args.dispatch.read_text())["env"]
    raw_plan = args.plan.read_bytes()
    cases = [r for r in json.loads(args.cases.read_text())["cases"] if r["split"] != "calibration"]
    payload = json.dumps({"cases": cases}, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    if (hashlib.sha256(raw_plan).hexdigest() != env["PLAN_SHA256"]
            or hashlib.sha256(payload.encode()).hexdigest() != env["CASE_SHA256"]):
        raise ValueError("Frozen input mismatch")
    print(json.dumps(aggregate(json.loads(args.workers.read_text()), cases, json.loads(raw_plan), env),
                     sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
