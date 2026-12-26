"""Replay a division-aware tree refinement in a matched 35B curriculum."""

import base64
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
from random import Random

from drop_frontier_cohort import numeric
from open_qa_guarded import emit
from ropes_growth_v2 import read_pinned

SEEDS = (13,29,47)
ROUNDS = 8


def prompt(r):
    return [{"role":"user","content":r["question"] + "\nReturn only the final number."}]


def exact(row, answer):
    value = numeric(answer)
    return int(value is not None and any(value == numeric(gold) for gold in row["gold"]))


def schedules(train, seed):
    rng = Random(f"gsm-growth-v1:{seed}")
    strata = {(a,b):[r["id"] for r in train if (r["target"],r["division"])==(a,b)]
              for a in (False,True) for b in (False,True)}
    for ids in strata.values():
        rng.shuffle(ids)
    anchor = [i for ids in strata.values() for i in ids[:4]]
    rounds = []
    for turn in range(ROUNDS):
        # Four target candidates, split evenly across new leaves. Two identical
        # retention examples accompany both target selections in every round.
        start = 4 + 2 * turn
        retain = [strata[False,b][start] for b in (False,True)]
        target = [strata[True,b][start:start+2] for b in (False,True)]
        rng.shuffle(target[0])
        rng.shuffle(target[1])
        fixed = rng.sample(target[0]+target[1],2)
        rounds.append({"pool":retain+target[0]+target[1],"fixed":retain+fixed,
                       "edit":retain+[target[0][0],target[1][0]]})
    return anchor,rounds


def main():
    import torch
    from bf16_common import Policy

    raw=gzip.decompress(base64.b64decode(Path("/code/cases.gz.b64").read_bytes(),validate=True))
    digest=hashlib.sha256(raw).hexdigest()
    if digest!=os.environ["CASE_SHA256"]:
        raise ValueError("Frozen data digest mismatch")
    phase, seed = os.environ["PHASE"], int(os.environ["SEEDS"])
    data=json.loads(raw)["cases"]
    split={"calibrate":"calibration","confirm":"test"}[phase]
    train,target=([r for r in data if r["split"]==s] for s in ("train",split))
    if (seed not in SEEDS or len(train)!=160 or len(target)!=(200 if phase=="calibrate" else 400)
            or len(train)+len(target)!=len(data) or {r["group"] for r in train}&{r["group"] for r in target}):
        raise ValueError("Wrong frozen split")
    plan=read_pinned("plan.json","PLAN_SHA256") if phase=="confirm" else None
    torch.manual_seed(seed)
    policy=Policy(n_dcu=int(os.environ["N_DCU"]))
    by_id={r["id"]:r for r in train}
    anchor_ids,rounds=schedules(train,seed)
    def update(ids,opt):
        pairs = [(policy.prompt_text(prompt(by_id[i])), by_id[i]["gold"][0]) for i in ids]
        metrics = policy.train_batch_nll(pairs,opt,micro_bs=1)
        if not all(math.isfinite(metrics[k]) for k in ("nll","gnorm")):
            raise ValueError("Nonfinite policy update")
    def optimizer():
        return torch.optim.AdamW(policy.lora_params,lr=2e-5,weight_decay=0)
    opt=optimizer()
    for start in range(0,len(anchor_ids),4):
        update(anchor_ids[start:start+4],opt)
    anchor=policy.get_lora()
    emit("QA_ANCHOR",{"seed":seed,"lora_parameters":sum(p.numel() for p in policy.lora_params),
                       "ids":anchor_ids})
    # Always measure the frozen edit in shadow mode. When rejected, fixed is
    # also the actual decision rule's policy on the confirmation set.
    arm_only = os.environ.get("ONLY_ARM")
    if arm_only is not None and (phase != "confirm" or arm_only != "edit"):
        raise ValueError("Only a failed confirmation edit can be replayed alone")
    for arm in ("fixed","edit") if arm_only is None else (arm_only,):
        policy.set_lora(anchor)
        opt=optimizer()
        for t,row in enumerate(rounds):
            update(row[arm],opt)
            emit("QA_ROUND",{"seed":seed,"arm":arm,"round":t,"pool":row["pool"],
                             "selected":row[arm],"optimizer_steps":1})
        generated=policy.generate_batch([prompt(r) for r in target],max_new=16)
        results=[{"id":r["id"],"group":r["group"],"target":r["target"],
                  "exact":exact(r,a["text"])} for r,a in zip(target,generated)]
        for start in range(0,len(results),100):
            emit("QA_TEST",{"seed":seed,"arm":arm,"offset":start,"rows":results[start:start+100]})
    emit("QA_DONE",{"seed":seed,"phase":phase,"data_sha256":digest,"plan_sha256":os.environ.get("PLAN_SHA256"),
                    "active_arm":None if plan is None else ("edit" if plan["accepted"] else "fixed")})


if __name__ == "__main__":
    main()
