"""Audit prospective GSM8K tree-growth selection and paired outcomes."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import fmean

from gsm8k_reasoned_worker import GENERATION_CAP, PANEL_SIZE, ROUNDS, SEEDS, schedules

RESAMPLES = 10000
RETENTION_MARGIN = -.02


def aggregate(workers,cases,env,phase,plan):
    train = [r for r in cases if r["split"]=="train"]
    panel = {r["id"]: (r["group"],r["target"]) for r in cases if r["split"]!="train"}
    cap = int(env.get("GENERATION_CAP", GENERATION_CAP))
    panel_sizes = {
        GENERATION_CAP: PANEL_SIZE,
        256: {"calibrate": 160, "confirm": 280},
    }
    if cap not in panel_sizes:
        raise ValueError("Unsupported generation cap in dispatch receipt")
    expected = panel_sizes[cap][phase]
    if (sorted(w["seed"] for w in workers)!=list(SEEDS)
            or len(train)!=160 or len(panel)!=expected or len({g for g,_ in panel.values()})!=expected):
        raise ValueError("Wrong workers or data")
    paired, all_events, exposures = {}, [], {}
    active = None if plan is None else ("edit" if plan["accepted"] else "fixed")
    for w in workers:
        seed = w["seed"]
        if w["status"].get("succeeded")!=1:
            raise ValueError("Worker not complete")
        anchor, rounds = schedules(train,seed)
        events = defaultdict(list)
        for line in w["events"]:
            key, raw = line.split("=",1)
            row = json.loads(raw)
            if row["seed"]!=seed:
                raise ValueError("Unexpected seed in receipt")
            events[key].append(row)
        if events.pop("QA_DONE")!=[{"seed":seed,"phase":phase,"data_sha256":env["CASE_SHA256"],
                                   "plan_sha256":env.get("PLAN_SHA256"),"active_arm":active}]:
            raise ValueError("Missing frozen identity")
        if events.pop("QA_ANCHOR")!=[{"seed":seed,"ids":anchor,"lora_parameters":1024000}]:
            raise ValueError("Wrong anchor")
        if len(events["QA_ROUND"])!=2*ROUNDS or len(events["QA_TEST"])!=2*(expected//20):
            raise ValueError("Wrong worker record count")
        for arm in ("fixed","edit"):
            got = [r for r in events["QA_ROUND"] if r["arm"]==arm]
            want = [{"seed":seed,"arm":arm,"round":t,"pool":r["pool"],"selected":r[arm],"optimizer_steps":1}
                    for t,r in enumerate(rounds)]
            if got!=want:
                raise ValueError("Budget or schedule mismatch")
            chunks = [r for r in events["QA_TEST"] if r["arm"]==arm]
            items = [x for c in chunks for x in c["rows"]]
            if ([c["offset"] for c in chunks]!=list(range(0,expected,20)) or len(items)!=expected
                    or {x["id"]:(x["group"],x["target"]) for x in items}!=panel
                    or any(type(x["exact"])!=int or x["exact"] not in (0,1)
                           or type(x["parsed"])!=bool or (x["exact"] and not x["parsed"])
                           or not 0<=x["completion_tokens"]<=cap for x in items)):
                raise ValueError("Wrong eval coverage")
            paired[seed,arm]={x["id"]:x["exact"] for x in items}
        exposures[str(seed)] = sum(len(set(r["edit"])-set(r["fixed"])) for r in rounds)
        all_events.append({"seed":seed,"updates":events["QA_ROUND"],"outcomes":events["QA_TEST"]})

    panels={"target":[i for i in panel if panel[i][1]], "retention":[i for i in panel if not panel[i][1]]}
    if set(map(len,panels.values()))!={expected//2}:
        raise ValueError("Wrong stratum sizes")
    report={}
    for name,keys in {**panels,"all":list(panel)}.items():
        by_seed={s:{k:paired[s,"edit"][k]-paired[s,"fixed"][k] for k in keys} for s in SEEDS}
        delta={i:fmean(by_seed[s][i] for s in SEEDS) for i in keys}
        layers=[[delta[i] for i in p] for p in panels.values()] if name=="all" else [list(delta.values())]
        rng=Random(541)
        reps=sorted(fmean(x for group in layers for x in rng.choices(group,k=len(group)))
                    for _ in range(RESAMPLES))
        report[name]={"change":fmean(delta.values()),"lower95":reps[500],
                      "ci95":[reps[250],reps[9749]],"seed_change":[fmean(by_seed[s].values()) for s in SEEDS],
                      "correct_by_seed":{a:[sum(paired[s,a][i] for i in keys) for s in SEEDS] for a in ("fixed","edit")}}
    eligible=(report["target"]["lower95"]>0 and report["retention"]["lower95"]>RETENTION_MARGIN)
    stable=all(exposures.values()) and report["all"]["ci95"][0]>0 and all(x>0 for x in report["all"]["seed_change"])
    generation={}
    for record in all_events:
        by_arm={}
        for arm in ("fixed","edit"):
            generated=[r for chunk in record["outcomes"] if chunk["arm"]==arm for r in chunk["rows"]]
            by_arm[arm]={"parse_rate":fmean(r["parsed"] for r in generated),
                         "mean_completion_tokens":fmean(r["completion_tokens"] for r in generated),
                         "cap_hits":sum(r["completion_tokens"]==cap for r in generated)}
        generation[str(record["seed"])]=by_arm
    return {"phase":phase,"seeds":SEEDS,"panel_n":expected,"contrasts":report,"plan":plan,
            "calibration_criterion_met":eligible if phase=="calibrate" else None,
            "edit_stable_vs_fixed":stable if phase=="confirm" else None,
            "active_policy_stable_vs_fixed":bool(active=="edit" and stable) if phase=="confirm" else None,
            "changed_slots_by_seed":exposures,"phase_pins":env,"generation":generation,"per_seed":all_events}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("calibrate","confirm"))
    for value in ("workers","cases","dispatch"):
        p.add_argument(value,type=Path)
    p.add_argument("--plan",type=Path)
    p.add_argument("--freeze",type=Path)
    args=p.parse_args()
    cases=[r for r in json.loads(args.cases.read_text())["cases"]
           if r["split"] in {"train","calibration" if args.phase=="calibrate" else "test"}]
    env=json.loads(args.dispatch.read_text())["env"]
    compact=json.dumps({"cases":cases},sort_keys=True,ensure_ascii=True,separators=(",",":")).encode()
    if sha256(compact).hexdigest()!=env["CASE_SHA256"]:
        raise ValueError("Cohort digest mismatch")
    plan=None
    if args.phase=="confirm":
        raw=args.plan.read_bytes()
        if sha256(raw).hexdigest()!=env["PLAN_SHA256"]:
            raise ValueError("Plan digest mismatch")
        plan=json.loads(raw)
    result = aggregate(json.loads(args.workers.read_text()),cases,env,args.phase,plan)
    payload = json.dumps(result,sort_keys=True,indent=2)+"\n"
    if args.freeze and args.phase=="calibrate":
        args.freeze.write_text(json.dumps({"accepted":result["calibration_criterion_met"],
                                   "retention_margin":RETENTION_MARGIN,
                                   "calibration_sha256":sha256(payload.encode()).hexdigest()},
                                  sort_keys=True,indent=2)+"\n")
    print(payload,end="")
