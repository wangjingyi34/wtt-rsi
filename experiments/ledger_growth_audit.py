"""Check matched ledger receipts and freeze the selected structural edit."""
import argparse
from collections import defaultdict
from math import floor, sqrt
import json
from pathlib import Path
from random import Random
from statistics import fmean

from ledger_growth import ARMS, CAP, FAMILIES, SEEDS, SHOTS, SIZE, compact, digest, fixtures, prompts, tree
from ledger_growth_worker import CHUNK

RESAMPLES = 10000


def audit_workers(stage, workers, dispatch, plan):
    cases = fixtures(stage, SIZE[stage])
    case_hash = digest(compact(cases))
    env = dispatch["env"]
    cap = int(env.get("OUTPUT_CAP", CAP))
    if case_hash != env["CASE_SHA256"] or sorted(w["seed"] for w in workers) != list(SEEDS):
        raise ValueError("Workers do not match the pinned panel")
    arms = ARMS if plan is None else ("fixed", plan["best"])
    panels = [[r for r in cases if r["family"] == f] for f in FAMILIES] if env.get("FAMILY_BATCHES") == "1" else [cases]
    ordered = [r for panel in panels for r in panel]
    offsets = []
    offset_base = 0
    for panel in panels:
        offsets.extend(range(offset_base, offset_base + len(panel), CHUNK))
        offset_base += len(panel)
    by_seed = {}
    for worker in workers:
        seed = worker["seed"]
        if worker["status"].get("succeeded") != 1:
            raise ValueError("Seed did not complete")
        recorded = defaultdict(list)
        completed = []
        for event in worker["events"]:
            name, raw = event.split("=", 1)
            row = json.loads(raw)
            if row["seed"] != seed:
                raise ValueError("Mixed seed receipts")
            if name == "QA_TEST":
                recorded[row["arm"]].append(row)
            elif name == "QA_DONE":
                completed.append(row)
            else:
                raise ValueError("Unrecognized receipt")
        if (set(recorded) != set(arms)
            or completed != [{"seed": seed, "stage": stage, "case_sha256": case_hash,
                              "plan_sha256": env.get("PLAN_SHA256")}]):
            raise ValueError("Worker identity or arm set changed")
        by_seed[seed] = {}
        for arm in arms:
            _, selections = prompts(ordered, arm, seed)
            blocks = recorded[arm]
            flat = [r for b in blocks for r in b["rows"]]
            if ([b["offset"] for b in blocks] != offsets
                or [r["id"] for r in flat] != [r["id"] for r in ordered]):
                raise ValueError("Missing, duplicated or out-of-order outcomes")
            for row, case, expected in zip(flat, ordered, selections):
                if (row["selected"] != expected or len(expected) != SHOTS
                    or row["group"] != case["group"] or row["family"] != case["family"]
                    or not 0 <= row["tokens"] <= cap or not 0 < row["prompt"] <= 512
                    or type(row["exact"]) is not int or row["exact"] not in (0, 1)
                    or type(row["parsed"]) is not bool or (row["exact"] and not row["parsed"])):
                    raise ValueError("Selection schedule, budget or outcome mismatch")
            by_seed[seed][arm] = {r["id"]: r for r in flat}
    return cases, by_seed, arms


def paired(cases, results, arm):
    if not cases:
        raise ValueError("Empty comparison")
    groups = defaultdict(list)
    seed_delta = {s: [] for s in SEEDS}
    for row in cases:
        key = row["id"]
        differences = [results[s][arm][key]["exact"] - results[s]["fixed"][key]["exact"] for s in SEEDS]
        for s, difference in zip(SEEDS, differences):
            seed_delta[s].append(difference)
        groups[row["group"]].append(fmean(differences))
    if len({len(x) for x in groups.values()}) != 1:
        raise ValueError("Unequal grouped bootstrap strata")
    blocks = [fmean(group) for group in groups.values()]
    rng = Random(56013)
    sample = sorted(fmean(rng.choices(blocks, k=len(blocks))) for _ in range(RESAMPLES))
    return {
        "n": len(cases),
        "groups": len(groups),
        "change": fmean(blocks),
        "ci95": [sample[250], sample[9749]],
        "lower95": sample[500],
        "seed_change": [fmean(seed_delta[s]) for s in SEEDS],
        "seed_correct": {a: [sum(results[s][a][r["id"]]["exact"] for r in cases) for s in SEEDS]
                         for a in ("fixed", arm)},
        "changed_inputs": [sum(results[s][arm][r["id"]]["selected"] != results[s]["fixed"][r["id"]]["selected"]
                               for r in cases) for s in SEEDS],
        "preserved_outcomes": all(d == 0 for values in seed_delta.values() for d in values),
    }


def metrics(cases, results, arms, cap):
    stat = {}
    for arm in arms:
        rows = [r for s in SEEDS for r in results[s][arm].values()]
        stat[arm] = {"parse_rate": fmean(r["parsed"] for r in rows),
                     "cap_rate": fmean(r["tokens"] == cap for r in rows),
                     "mean_completion_tokens": fmean(r["tokens"] for r in rows),
                     "mean_prompt_tokens": fmean(r["prompt"] for r in rows)}
    contrasts = {}
    for arm in arms[1:]:
        strata = {f: [r for r in cases if r["family"] == f] for f in FAMILIES}
        contrasts[arm] = {f: paired(rows, results, arm) for f, rows in strata.items()}
        contrasts[arm]["all"] = paired(cases, results, arm)
    return stat, contrasts


def protected(stats):
    return all(stats[f]["preserved_outcomes"] and not any(stats[f]["changed_inputs"])
               for f in FAMILIES[1:])


def retention_floors(contrast):
    # Use the worst selection-fold seed for each old skill and allow
    # calibration uncertainty in its absolute floor. Paired preservation
    # still requires no altered prompt or changed outcome on any old case.
    floors = {}
    z = 1.6448536269514722
    for family in FAMILIES[1:]:
        s = contrast[family]
        n = s["n"]
        rate = min(s["seed_correct"]["fixed"]) / n
        center = rate + z * z / (2 * n)
        radius = z * sqrt(rate * (1 - rate) / n + z * z / (4 * n * n))
        lower = (center - radius) / (1 + z * z / n)
        floors[family] = max(0, floor(20 * lower)) / 20
    return floors


def status(stage, contrasts, plan):
    if stage == "select":
        eligible = [a for a in ARMS[1:] if protected(contrasts[a])]
        best = min(eligible or ARMS[1:], key=lambda a: (-contrasts[a]["adjustment"]["change"], a))
        before = tree("fixed")
        after = tree(best)
        return {"best": best, "selection_pass": bool(eligible),
                "retention_floors": retention_floors(contrasts[best]),
                "leaves_before": before.leaves(), "leaves_after": after.leaves(),
                "edited_mass": after.M("adjustment.split")}
    arm = plan["best"]
    summary = contrasts[arm]
    retains = protected(summary) and all(
        min(summary[f]["seed_correct"][arm]) / summary[f]["n"] >= plan["retention_floors"][f]
        for f in FAMILIES[1:]
    )
    target = summary["adjustment"]
    if stage == "guard":
        return {**plan, "accepted": plan["selection_pass"] and retains and target["lower95"] > 0,
                "retention_pass": retains, "guard_target_lower95": target["lower95"]}
    stable = (plan["accepted"] and retains and all(target["changed_inputs"])
              and all(d > 0 for d in target["seed_change"])
              and target["ci95"][0] > 0 and summary["all"]["ci95"][0] > 0)
    return {"retention_pass": retains, "stable": stable,
            "active_arm": arm if plan["accepted"] else "fixed"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=tuple(SIZE))
    for field in ("workers", "dispatch"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--freeze", type=Path)
    args = parser.parse_args()
    dispatch = json.loads(args.dispatch.read_text())
    plan = json.loads(args.plan.read_text()) if args.plan else None
    if args.plan and digest(args.plan.read_text()) != dispatch["env"]["PLAN_SHA256"]:
        raise ValueError("Calibration plan digest mismatch")
    workers = json.loads(args.workers.read_text())
    cases, outcomes, arms = audit_workers(args.stage, workers, dispatch, plan)
    generation, contrasts = metrics(cases, outcomes, arms, int(dispatch["env"].get("OUTPUT_CAP", CAP)))
    decision = status(args.stage, contrasts, plan)
    report = {"stage": args.stage, "seeds": SEEDS, "generation": generation,
              "contrasts": contrasts, "decision": decision, "case_sha256": dispatch["env"]["CASE_SHA256"]}
    body = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.freeze:
        pins = {f"{args.stage}_report_sha256": digest(body)}
        args.freeze.write_text(json.dumps({**decision, **pins}, indent=2, sort_keys=True) + "\n")
    print(body, end="")


if __name__ == "__main__":
    main()
