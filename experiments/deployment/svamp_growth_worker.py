"""Test coverage-driven tree refinement with a frozen verifier and matched SFT."""

import base64
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
from random import Random

from drop_frontier_worker import exact
from open_qa_guarded import emit
from ropes_growth_v2 import read_pinned
from svamp_growth_cohort import PARENTS

SEEDS = (13, 29, 47)
ARMS = ("static", "balanced", "adaptive")
ROUNDS = 12
TOKENS = 16


def prompt(row):
    return [{"role": "user", "content": f"{row['passage']}\n{row['question']}\n"
             "Return only the number, without units or explanation."}]


def answers(policy, rows):
    vals = policy.generate_batch([prompt(r) for r in rows], max_new=TOKENS)
    return [{k: r[k] for k in ("id", "group", "parent", "child")} | {"exact": exact(r, v["text"])}
            for r, v in zip(rows, vals)]


def fit(records):
    if sorted(r["seed"] for r in records) != list(SEEDS):
        raise ValueError("Incomplete calibration seeds")
    plans = {}
    for parent in PARENTS:
        raw = {}
        for c in (0, 1):
            values = [[x["exact"] for x in trial["rows"] if x["parent"] == parent and x["child"] == c]
                      for trial in records]
            n = len(values[0])
            if n < 3 or any(len(x) != n for x in values):
                raise ValueError("Incomplete calibration leaf")
            failures = [n - sum(x) for x in values]
            pooled = (sum(failures) + 1) / (3 * n + 2)
            raw[c] = {"n": n, "errors": failures, "risk": pooled}
        # Common-seed agreement avoids opening leaves on a single run's misses.
        largest = max(raw, key=lambda c: (raw[c]["risk"], -c))
        other = 1 - largest
        lhs, rhs = raw[largest], raw[other]
        lift = lhs["risk"] - rhs["risk"]
        agree = sum(x / lhs["n"] > y / rhs["n"] for x, y in zip(lhs["errors"], rhs["errors"]))
        open_leaf = largest if lift >= .035 and agree >= 2 and sum(lhs["errors"]) >= 3 else None
        plans[parent] = {"child": open_leaf, "gap": lift, "agreements": agree, "calibration": raw}
    return plans


def pick(anchor_errors, pool, target):
    allowed = [r for r in pool if target is None or r["child"] == target]
    if not allowed:
        raise ValueError("Planned leaf has no candidates")
    return max(allowed, key=lambda r: anchor_errors[r["id"]])


def sft(policy, rows, opt):
    pairs = [(policy.prompt_text(prompt(r)), r["gold"][0]) for r in rows]
    step = policy.train_batch_nll(pairs, opt, micro_bs=1)
    if not all(math.isfinite(step[k]) for k in ("nll", "gnorm")):
        raise ValueError("Nonfinite training update")


def confirm(seed, policy, train, target, anchor_ids, plan, torch):
    anchor = policy.get_lora()
    pool = [r for r in train if r["id"] not in anchor_ids]
    errors = {r["id"]: 1 - r["exact"] for r in answers(policy, pool)}
    matrices = []
    for turn in range(ROUNDS):
        per_parent = {}
        for parent in PARENTS:
            rng = Random(f"svamp-pool:{seed}:{turn}:{parent}")
            candidates = []
            for child in (0, 1):
                subset = [r for r in pool if r["parent"] == parent and r["child"] == child]
                by_group = {}
                for row in subset:
                    by_group.setdefault(row["group"], []).append(row)
                draw = rng.sample(sorted(by_group), 2)
                candidates.extend(rng.choice(by_group[g]) for g in draw)
            rng.shuffle(candidates)
            per_parent[parent] = candidates
        matrices.append(per_parent)
    for arm in ARMS:
        policy.set_lora(anchor)
        opt = torch.optim.AdamW(policy.lora_params, lr=2e-5, weight_decay=0)
        for turn, matrix in enumerate(matrices):
            selection, requested = [], {}
            for parent, options in matrix.items():
                child = plan[parent]["child"]
                # Keep one quarter of a grown parent's selections in its sibling.
                if arm == "adaptive" and child is not None:
                    requested[parent] = child if turn % 4 != 3 else 1 - child
                elif arm == "balanced":
                    requested[parent] = turn % 2
                else:
                    requested[parent] = None
                selection.append(pick(errors, options, requested[parent]))
            sft(policy, selection, opt)
            emit("QA_ROUND", {"seed": seed, "arm": arm, "round": turn, "optimizer_steps": 1,
                              "pool": {p:[r["id"] for r in x] for p,x in matrix.items()},
                              "requests": requested, "selected": [r["id"] for r in selection]})
        out = answers(policy, target)
        for start in range(0, len(out), 100):
            emit("QA_TEST", {"seed": seed, "arm": arm, "offset": start, "rows": out[start:start+100]})


def main():
    import torch
    from bf16_common import Policy

    raw = gzip.decompress(base64.b64decode(Path("/code/cases.gz.b64").read_bytes(), validate=True))
    digest = hashlib.sha256(raw).hexdigest()
    if digest != os.environ["CASE_SHA256"]:
        raise ValueError("Frozen data digest mismatch")
    seed, phase = int(os.environ["SEEDS"]), os.environ["PHASE"]
    data = json.loads(raw)["cases"]
    split = {"calibrate": "calibration", "confirm": "test"}[phase]
    train, target = ([r for r in data if r["split"] == s] for s in ("train", split))
    if (len(train) != 308 or len(target) != (193 if phase == "calibrate" else 499)
            or len(train)+len(target) != len(data)
            or {r["group"] for r in train} & {r["group"] for r in target}):
        raise ValueError("Wrong SVAMP training or evaluation split")
    torch.manual_seed(seed)
    policy = Policy(n_dcu=int(os.environ["N_DCU"]))
    rng = Random(f"svamp-anchor:{seed}")
    anchor_rows = [r for p in PARENTS for r in rng.sample(
        [x for x in train if x["parent"] == p and x["child"] == 0], 4)]
    opt = torch.optim.AdamW(policy.lora_params, lr=2e-5, weight_decay=0)
    for start in range(0, 16, 4):
        sft(policy, anchor_rows[start:start+4], opt)
    emit("QA_ANCHOR", {"seed": seed, "lora_parameters": sum(p.numel() for p in policy.lora_params)})
    if phase == "calibrate":
        emit("QA_CAL", {"seed": seed, "rows": answers(policy, target)})
    else:
        plan = read_pinned("plan.json", "PLAN_SHA256")
        confirm(seed, policy, train, target, {r["id"] for r in anchor_rows}, plan["parents"], torch)
    emit("QA_DONE", {"seed": seed, "phase": phase, "data_sha256": digest,
                     "plan_sha256": os.environ.get("PLAN_SHA256")})


if __name__ == "__main__":
    main()
