"""Calibration and equal-budget correction of the growth intervention on DROP."""

import base64
from decimal import Decimal
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
from random import Random
from statistics import fmean

from drop_frontier_cohort import numeric
from frontier_growth import pick
from open_qa_guarded import actual_logprobs, emit
from ropes_growth_v2 import features, read_pinned, score

ROUNDS, POOL, KEEP, TOKENS = 4, 12, 4, 16
ARMS = ("static", "unguided", "adaptive")


def prompt(row):
    return [{"role": "user", "content": f"Passage: {row['passage']}\nQuestion: {row['question']}\n"
             "Return only the number, with no units or explanation."}]


def exact(row, answer):
    value = numeric(answer)
    return int(value is not None and any(value == Decimal(g) for g in row["gold"]))


def outcomes(rows, generated):
    return [{"id": r["id"], "group": r["group"], "exact": exact(r, a["text"])}
            for r, a in zip(rows, generated)]


def grades(judge, rows, answers):
    rules = {
        "support": "The passage supports this numeric answer.",
        "relevance": "This numeric answer supplies the quantity requested.",
        "support:refine": "The quantity follows from the relevant facts after any needed arithmetic.",
        "relevance:refine": "The answer uses the requested entity, event and quantity.",
    }
    prompts = []
    for row, answer in zip(rows, answers):
        for rule in rules.values():
            context = f"Passage: {row['passage']}\nQuestion: {row['question']}\nAnswer: {answer}\nCriterion: {rule}"
            prompts.extend(context + "\n" + opts + "\nRespond with one letter."
                           for opts in ("A. Met\nB. Not met", "A. Not met\nB. Met"))
    scores = iter(judge.score_prompts(prompts))
    return features([{k: (next(scores), 1 - next(scores)) for k in rules} for _ in rows])


def sample(policy, row, seed, torch):
    torch.manual_seed(seed)
    policy.model.eval()
    policy.model.config.use_cache = True
    encoded = policy.tok(policy.prompt_text(prompt(row)), add_special_tokens=False, return_tensors="pt")
    args = {k: v.to(policy.input_device) for k, v in encoded.items()}
    with torch.no_grad():
        generated = policy.model.generate(
            **args, max_new_tokens=TOKENS, do_sample=True, temperature=1., top_p=1., top_k=0,
            use_cache=True, eos_token_id=policy.eos_ids, pad_token_id=policy.tok.pad_token_id)[0]
    start = args["input_ids"].shape[1]
    ids = generated[start:].tolist()
    return {"ids": generated.tolist(), "prompt_len": start, "actions": ids,
            "text": policy.tok.decode(ids, skip_special_tokens=True).strip()}


def choose_threshold(records):
    rows = [x for r in records for x in r["rows"]]
    choices = []
    for tick in range(5, 101, 5):
        theta = tick / 100
        flags = [score(x["evidence"], theta, 0, ())[0] for x in rows]
        if not .15 <= fmean(flags) <= .85:
            continue
        balanced = fmean(fmean(p == bool(label) for p, x in zip(flags, rows) if x["exact"] == label)
                         for label in (0, 1))
        choices.append((balanced, -abs(theta-.4), -theta))
    return -max(choices)[2] if choices else None


def main():
    import torch
    from bf16_common import Judge, Policy

    raw = gzip.decompress(base64.b64decode(Path("/code/cases.gz.b64").read_bytes(), validate=True))
    pin = hashlib.sha256(raw).hexdigest()
    if pin != os.environ["CASE_SHA256"]:
        raise ValueError("Frozen data digest mismatch")
    rows = json.loads(raw)["cases"]
    seed, phase = int(os.environ["SEEDS"]), os.environ["PHASE"]
    split = "calibration" if phase == "calibrate" else "test"
    train, target = ([r for r in rows if r["split"] == s] for s in ("train", split))
    if (phase not in {"calibrate", "confirm"} or len(train) != 72 or len(train)+len(target) != len(rows)
            or len(target) != (144 if phase == "calibrate" else 600)
            or {r["group"] for r in train} & {r["group"] for r in target}):
        raise ValueError("Wrong DROP phase or data split")
    plan = read_pinned("plan.json", "PLAN_SHA256") if phase == "confirm" else None
    torch.manual_seed(seed)
    policy = Policy(n_dcu=int(os.environ["N_DCU"]))
    judge = Judge(batch=16)
    opt = torch.optim.AdamW(policy.lora_params, lr=2e-5, weight_decay=0)
    anchor_rows = Random(f"drop-anchor:{seed}").sample(train, 16)
    for start in range(0, 16, 4):
        pairs = [(policy.prompt_text(prompt(r)), r["gold"][0]) for r in anchor_rows[start:start+4]]
        step = policy.train_batch_nll(pairs, opt, micro_bs=1)
        if not all(math.isfinite(step[k]) for k in ("nll", "gnorm")):
            raise ValueError("Nonfinite anchor update")
    emit("QA_ANCHOR", {"seed": seed, "lora_parameters": sum(p.numel() for p in policy.lora_params)})
    if phase == "calibrate":
        vals = policy.generate_batch([prompt(r) for r in target], max_new=TOKENS,
                                     temperature=1., top_p=1., seed=seed)
        evidence = grades(judge, target, [x["text"] for x in vals])
        emit("QA_CAL", {"seed": seed, "rows": [{**x, "evidence": y}
             for x, y in zip(outcomes(target, vals), evidence)]})
    else:
        confirm(seed, policy, judge, train, target, plan, torch)
    emit("QA_DONE", {"seed": seed, "phase": phase, "data_sha256": pin,
                     "plan_sha256": os.environ.get("PLAN_SHA256")})


def confirm(seed, policy, judge, train, target, plan, torch):
    anchor = policy.get_lora()
    edit, theta = plan["edit"], plan["theta"]
    pools = Random(f"drop-pool:{seed}").sample(train, ROUNDS * POOL)
    for arm in ARMS:
        policy.set_lora(anchor)
        optimizer = torch.optim.AdamW(policy.lora_params, lr=2e-5, weight_decay=0)
        for turn in range(ROUNDS):
            pool = pools[turn * POOL:(turn + 1) * POOL]
            samples = [sample(policy, row, seed * 10000 + turn * POOL + i, torch)
                       for i, row in enumerate(pool)]
            evidence = grades(judge, pool, [s["text"] for s in samples])
            keep, eligible = pick(evidence, theta, edit["target"], edit["mass"], edit["margin"])
            reference = keep.copy()
            if eligible and arm == "adaptive":
                keep[-1] = eligible[0]
            elif eligible and arm == "unguided":
                keep[-1] = Random(f"drop-control:{seed}:{turn}").choice(eligible)
            scores = [score(x, theta, 0, ()) for x in evidence]
            rewards = [(.5*s[1]+.5*s[2]) for s in scores]
            baseline = fmean(rewards)
            policy.model.eval()
            policy.model.config.use_cache = False
            optimizer.zero_grad(set_to_none=True)
            for i in keep:
                value = actual_logprobs(policy, samples[i], torch).mean()
                (-((rewards[i] - baseline) / KEEP) * value).backward()
            grad = float(torch.nn.utils.clip_grad_norm_(policy.lora_params, 1.0))
            if not math.isfinite(grad):
                raise ValueError("Nonfinite policy gradient")
            optimizer.step()
            emit("QA_ROUND", {"seed": seed, "arm": arm, "round": turn, "pool": [r["id"] for r in pool],
                              "selected": [pool[i]["id"] for i in keep], "fixed": [pool[i]["id"] for i in reference],
                              "eligible": [pool[i]["id"] for i in eligible], "optimizer_steps": 1,
                              "sampled_tokens": sum(len(s["actions"]) for s in samples),
                              "update_tokens": sum(len(samples[i]["actions"]) for i in keep)})
        generated = policy.generate_batch([prompt(r) for r in target], max_new=TOKENS)
        items = outcomes(target, generated)
        for start in range(0, len(items), 100):
            emit("QA_TEST", {"seed": seed, "arm": arm, "offset": start, "rows": items[start:start+100]})


if __name__ == "__main__":
    main()
