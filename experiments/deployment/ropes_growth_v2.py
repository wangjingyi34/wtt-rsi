"""Two-phase ROPES study: calibration artifacts first, then frozen confirmation."""

import hashlib
import json
import math
import os
from pathlib import Path
from random import Random
from statistics import fmean

from open_qa_guarded import (ARMS, RULES, actual_logprobs, emit, exact, grades,
                             outcomes, prompt, sample)

ROUNDS, POOL, KEEP, TOKENS = 3, 12, 4, 16
SEEDS = [13, 29, 47]


def read_pinned(name, env):
    data = Path("/code", name).read_bytes()
    if hashlib.sha256(data).hexdigest() != os.environ[env]:
        raise ValueError(f"Digest changed for {name}")
    return json.loads(data)


def features(draws):
    from wttrsi.scorer import conservative_evidence
    return [{k: conservative_evidence(v, .5) for k, v in d.items()} for d in draws]


def score(evidence, theta, mass, active):
    branch = [(1 - mass) * evidence[k] + mass * evidence[k + ":refine"]
              if k in active else evidence[k] for k in RULES]
    return (all(x >= theta for x in branch), sum(x for x in branch if x >= theta) / 2,
            sum(branch) / 2)


def chosen(scores):
    return sorted(range(len(scores)), key=lambda i: (*scores[i], -i), reverse=True)[:KEEP]


def calibrate(records):
    if sorted(r["seed"] for r in records) != SEEDS:
        raise ValueError("Missing calibration seeds")
    for r in records:
        if (len(r["rows"]) != 144 or len({x["id"] for x in r["rows"]}) != 144
                or len({x["group"] for x in r["rows"]}) != 144):
            raise ValueError("Calibration needs one case per background")
    rows = [x for r in records for x in r["rows"]]
    candidates = []
    for tick in range(5, 96, 5):
        theta = tick / 100
        flags = [score(x["evidence"], theta, 0, ())[0] for x in rows]
        if not .15 <= fmean(flags) <= .85:
            continue
        balanced = fmean(fmean(p == bool(label) for p, x in zip(flags, rows) if x["exact"] == label)
                         for label in (0, 1))
        candidates.append((balanced, -abs(theta - .4), -theta))
    if not candidates:
        raise ValueError("Calibration yielded no nonsaturated threshold")
    theta = -max(candidates)[2]

    def picks(mass, active):
        return [[(r["rows"][i + j]["id"], r["rows"][i + j]["exact"])
                 for i in range(0, 144, POOL)
                 for j in chosen([score(x["evidence"], theta, mass, active)
                                  for x in r["rows"][i:i + POOL]])] for r in records]

    options = []
    for mass in (.25, .50, .75):
        for order in (("support", "relevance"), ("relevance", "support")):
            active, decisions, previous = (), [], picks(mass, ())
            for target in order:
                proposed = (*active, target)
                trial = picks(mass, proposed)
                gains = [fmean(y for _, y in b) - fmean(y for _, y in a)
                         for a, b in zip(previous, trial)]
                changed = sum(len({i for i, _ in a} - {i for i, _ in b})
                              for a, b in zip(previous, trial))
                commit = fmean(gains) >= 2 / 144 - 1e-10 and sum(x > 0 for x in gains) >= 2
                decisions.append({"target": target, "commit": commit, "gain": fmean(gains),
                                  "per_seed_gain": gains, "changed": changed})
                if commit:
                    active, previous = proposed, trial
            utility = fmean(y for selected in previous for _, y in selected)
            options.append({"mass": mass, "decisions": decisions, "utility": utility})
    # Ties prefer smaller revisions, then smaller child mass, then the fixed order above.
    best = max(options, key=lambda x: (x["utility"],
               -sum(d["commit"] for d in x["decisions"]), -x["mass"]))
    return {"theta": theta, "balanced_accuracy": max(candidates)[0],
            "gate_pass": sum(score(x["evidence"], theta, 0, ())[0] for x in rows),
            **best, "options": options}


def main():
    import torch
    from bf16_common import Judge, Policy

    data = read_pinned("cases.json", "CASE_SHA256")["cases"]
    phase = os.environ["PHASE"]
    seed = int(os.environ["SEEDS"])
    train = [r for r in data if r["split"] == "train"]
    target_split = "calibration" if phase == "calibrate" else "test"
    target = [r for r in data if r["split"] == target_split]
    if (phase not in {"calibrate", "confirm"} or seed not in SEEDS or len(train) != 60
            or len(target) != (144 if phase == "calibrate" else 360)
            or len(train) + len(target) != len(data)
            or {r["group"] for r in train} & {r["group"] for r in target}):
        raise ValueError("Wrong phase, seed or data partition")
    plan = read_pinned("plan.json", "PLAN_SHA256") if phase == "confirm" else None
    torch.manual_seed(seed)
    policy = Policy(n_dcu=int(os.environ["N_DCU"]))
    judge = Judge(batch=16)
    opt = torch.optim.AdamW(policy.lora_params, lr=2e-5, weight_decay=0)
    order = Random(f"qa-anchor:{seed}").sample(train, 16)
    for at in range(0, 16, 4):
        pairs = [(policy.prompt_text(prompt(r)), min(r["gold"], key=lambda g: (len(g), g)))
                 for r in order[at:at+4]]
        step = policy.train_batch_nll(pairs, opt, micro_bs=1)
        if not all(math.isfinite(step[k]) for k in ("nll", "gnorm")):
            raise ValueError("Nonfinite supervised update")
    anchor = policy.get_lora()
    emit("QA_ANCHOR", {"seed": seed, "lora_parameters": sum(p.numel() for p in policy.lora_params)})
    if phase == "calibrate":
        generated = policy.generate_batch([prompt(r) for r in target], max_new=TOKENS,
                                          temperature=1., top_p=1., seed=seed)
        values = features(grades(judge, target, [r["text"] for r in generated]))
        rows = [{**r, "evidence": d} for r, d in zip(outcomes(target, generated), values)]
        emit("QA_CAL", {"seed": seed, "rows": rows})
    else:
        train_arms(seed, policy, judge, train, target, anchor, plan, torch)
    emit("QA_DONE", {"seed": seed, "phase": phase, "data_sha256": os.environ["CASE_SHA256"],
                     "plan_sha256": os.environ.get("PLAN_SHA256")})


def train_arms(seed, policy, judge, train, test, anchor, plan, torch):
    pools = Random(f"qa-pool:{seed}").sample(train, ROUNDS * POOL)
    theta, mass = plan["theta"], plan["mass"]
    for arm in ARMS:
        policy.set_lora(anchor)
        opt = torch.optim.AdamW(policy.lora_params, lr=2e-5, weight_decay=0)
        grown = []
        for turn in range(ROUNDS):
            pool = pools[turn * POOL:(turn + 1) * POOL]
            samples = [sample(policy, r, seed * 10000 + turn * POOL + i, torch)
                       for i, r in enumerate(pool)]
            evidence = features(grades(judge, pool, [s["text"] for s in samples]))
            scores = [score(x, theta, mass, grown) for x in evidence]
            keep = chosen(scores)
            rewards = [(.5 * s[1] + .5 * s[2]) for s in scores]
            baseline = fmean(rewards)
            policy.model.eval()
            policy.model.config.use_cache = False
            opt.zero_grad(set_to_none=True)
            for i in keep:
                value = actual_logprobs(policy, samples[i], torch).mean()
                (-((rewards[i] - baseline) / KEEP) * value).backward()
            grad = float(torch.nn.utils.clip_grad_norm_(policy.lora_params, 1.0))
            if not math.isfinite(grad):
                raise ValueError("Nonfinite policy gradient")
            opt.step()
            emit("QA_ROUND", {"seed": seed, "arm": arm, "round": turn, "grown": list(grown),
                              "selected": [pool[i]["id"] for i in keep], "pool": [r["id"] for r in pool],
                              "optimizer_steps": 1, "sampled_tokens": sum(len(s["actions"]) for s in samples),
                              "update_tokens": sum(len(samples[i]["actions"]) for i in keep)})
            if turn < ROUNDS - 1:
                edit = plan["decisions"][turn]
                if arm == "unconditional" or (arm == "guarded" and edit["commit"]):
                    grown.append(edit["target"])
        result = policy.generate_batch([prompt(r) for r in test], max_new=TOKENS)
        emit("QA_TEST", {"seed": seed, "arm": arm, "rows": outcomes(test, result)})


if __name__ == "__main__":
    main()
