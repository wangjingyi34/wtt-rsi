"""Reconstruct frozen updates and decide the paired policy-level calibration gate."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from random import Random
from statistics import fmean

SEEDS = (13,29,47)
ARMS = ("anchor","fixed","edit")
PARENTS = ("addition","subtraction","multiplication","division")


def aggregate(workers, data, plan, env, design):
    test = {x["id"]:(x["group"],x["parent"],x["child"]) for x in data if x["split"]=="calibration"}
    train = {x["id"] for x in data if x["split"]=="train"}
    if (len(test)!=500 or len(train)!=308 or len({x[0] for x in test.values()})!=500
            or sorted(w["seed"] for w in workers)!=list(SEEDS)):
        raise ValueError("Invalid frozen cohorts or seeds")
    rounds, chunks = {}, defaultdict(dict)
    for w in workers:
        s, once = w["seed"], {}
        if w["status"].get("succeeded")!=1:
            raise ValueError("Worker has not successfully completed")
        for event in w["events"]:
            kind, raw = event.split("=",1)
            row = json.loads(raw)
            if row["seed"]!=s:
                raise ValueError("Wrong worker seed")
            if kind=="QA_ROUND":
                out,key=rounds,(s,row["arm"],row["round"])
            elif kind=="QA_TEST":
                out,key=chunks[s,row["arm"]],row["offset"]
            elif kind in {"QA_ANCHOR","QA_DONE"}:
                out,key=once,kind
            else:
                raise ValueError("Unknown event")
            if key in out:
                raise ValueError("Duplicate event")
            out[key]=row
        receipt={"seed":s,"phase":"calibrate","data_sha256":env["CASE_SHA256"],"plan_sha256":env["PLAN_SHA256"]}
        anchor=once.get("QA_ANCHOR",{})
        if (once.get("QA_DONE")!=receipt or anchor.get("lora_parameters")!=1024000
                or len(set(anchor.get("ids",[])))!=16 or not set(anchor["ids"])<=train):
            raise ValueError("Wrong data, anchor or update receipt")
        for arm in ("fixed","edit"):
            expected=plan["seeds"][str(s)][arm]
            if len(expected)!=12:
                raise ValueError("Wrong update budget")
            for turn,ids in enumerate(expected):
                actual=rounds[s,arm,turn]
                if actual["selected"]!=ids or actual["optimizer_steps"]!=1 or set(ids)&set(anchor["ids"]):
                    raise ValueError("Unfrozen update or anchor overlap")
    if len(rounds)!=72 or len(chunks)!=9:
        raise ValueError("Wrong run counts")
    results={}
    for s in SEEDS:
        for a in ARMS:
            pieces=chunks[s,a]
            if sorted(pieces)!=list(range(0,500,100)):
                raise ValueError("Incomplete calibration chunks")
            items=[x for at in sorted(pieces) for x in pieces[at]["rows"]]
            if (len(items)!=500 or {x["id"]:(x["group"],x["parent"],x["child"]) for x in items}!=test
                    or any(type(x["exact"])!=int or x["exact"] not in (0,1) for x in items)):
                raise ValueError("Calibration coverage changed")
            results[s,a]={x["id"]:x["exact"] for x in items}

    strata={"target":[k for k,(_,_,c) in test.items() if c]}
    strata.update({p:[k for k,(_,parent,c) in test.items() if parent==p and not c] for p in PARENTS})
    if {s:len(v) for s,v in strata.items()}!=design["panel_counts"]:
        raise ValueError("Unexpected calibration strata")
    comparisons={}
    for a in ("anchor","fixed"):
        by_stratum={}
        for name,keys in strata.items():
            diff={k:fmean(results[s,"edit"][k]-results[s,a][k] for s in SEEDS) for k in keys}
            rng=Random(937)
            reps=sorted(fmean(rng.choices(list(diff.values()),k=len(diff))) for _ in range(design["bootstrap_draws"]))
            bound=reps[int(len(reps)*design["one_sided_alpha"])]
            margin=0 if name=="target" else -design["retention_margin"]
            by_stratum[name]={"n":len(keys),"change":fmean(diff.values()),"lower95":bound,
                 "margin":margin,"passes":bound>margin,
                 "seed_change":[fmean(results[s,"edit"][k]-results[s,a][k] for k in keys) for s in SEEDS]}
        comparisons[a]=by_stratum

    return {"accepted":all(x["passes"] for p in comparisons.values() for x in p.values()),
            "comparisons":comparisons,"phase_pins":env,"seeds":SEEDS,
            "exact_counts":{a:{p:[sum(results[s,a][k] for k in keys) for s in SEEDS]
                        for p,keys in strata.items()} for a in ARMS},
            "svamp_update_source_sha256":plan["source_sha256"],
            "rounds":list(rounds.values()),"outcomes":[p for c in chunks.values() for p in c.values()]}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("workers","cases","plan","dispatch","design"):
        parser.add_argument(key,type=Path)
    a=parser.parse_args()
    env=json.loads(a.dispatch.read_text())["env"]
    raw_cohort=a.cases.read_bytes()
    rows=json.loads(raw_cohort)["cases"]
    payload=json.dumps({"cases":rows},ensure_ascii=True,sort_keys=True,separators=(",",":")).encode()
    raw_plan=a.plan.read_bytes()
    design=json.loads(a.design.read_bytes())
    pinned=(hashlib.sha256(payload).hexdigest()==env["CASE_SHA256"] and
            hashlib.sha256(raw_plan).hexdigest()==env["PLAN_SHA256"] and
            hashlib.sha256(raw_cohort).hexdigest()==design["cohort_sha256"])
    if not pinned:
        raise ValueError("Frozen policy gate inputs changed")
    result=aggregate(json.loads(a.workers.read_bytes()), rows, json.loads(raw_plan), env, design)
    print(json.dumps(result,indent=2,sort_keys=True))
