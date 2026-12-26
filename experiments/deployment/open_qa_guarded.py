"""Matched open-response ROPES comparison of fixed and guarded tree selection."""

import hashlib
import json
import math
import os
from pathlib import Path
from random import Random
from statistics import fmean

from squad_gate_transfer import norm

from guarded_growth import certify

ARMS = {"static": (False, False), "unconditional": (False, True), "guarded": (False, True)}
RULES = {
    "support": "The background relation and situation jointly support this answer.",
    "relevance": "The answer addresses the exact question and contains the required information.",
}
REFINEMENTS = {
    "support": "The answer applies the direction of the causal or qualitative relation correctly to the situation.",
    "relevance": "The answer selects the correct entity or direction of change named in the question.",
}
ROUNDS, POOL, KEEP, TOKENS = 3, 12, 4, 16


def prompt(row):
    return [{"role": "user", "content": f"Passage: {row['passage']}\nQuestion: {row['question']}\n"
             "Use the background relation in this situation. Return only the shortest answer, with no explanation."}]


def grades(judge, rows, answers):
    prompts = []
    criteria = {**RULES, **{k + ":refine": v for k, v in REFINEMENTS.items()}}
    for row, answer in zip(rows, answers):
        for rule in criteria.values():
            context = f"Passage: {row['passage']}\nQuestion: {row['question']}\nProposed answer: {answer}\nCriterion: {rule}"
            prompts.extend(context + "\n" + opts + "\nRespond with one letter."
                           for opts in ("A. Met\nB. Not met", "A. Not met\nB. Met"))
    scores = iter(judge.score_prompts(prompts))
    return [{k: (next(scores), 1 - next(scores)) for k in criteria} for _ in rows]


def rank(draws, weights, grown, threshold):
    from wttrsi.scorer import conservative_evidence

    evidence = {k: conservative_evidence(v, .5) for k, v in draws.items()}
    branches = {k: (evidence[k] + evidence[k + ":refine"]) / 2 if k in grown else evidence[k]
                for k in RULES}
    active = {k: v >= threshold for k, v in branches.items()}
    score = sum(weights[k] * v for k, v in branches.items())
    gated_score = sum(weights[k] * v for k, v in branches.items() if active[k])
    return all(active.values()), gated_score, score, branches


def source_split(rows):
    split = {s: [r for r in rows if r["split"] == s] for s in ("train", "calibration", "test")}
    if [len(v) for v in split.values()] != [60, 48, 120]:
        raise ValueError("Expected the frozen 60/48/120 cohorts")
    groups = [{r["group"] for r in v} for v in split.values()]
    if any(a & b for i, a in enumerate(groups) for b in groups[i+1:]):
        raise ValueError("Overlapping articles")
    return split


def exact(row, answer):
    return int(any(norm(answer) == norm(g) for g in row["gold"]))


def emit(marker, data):
    print(marker + "=" + json.dumps(data, sort_keys=True), flush=True)


def main():
    import torch
    from bf16_common import Judge, Policy

    def adapt(seed, policy, judge, split):
        torch.manual_seed(seed)
        opt = torch.optim.AdamW(policy.lora_params, lr=2e-5, weight_decay=0)
        anchor_rng = Random("qa-anchor:" + str(seed))
        order = anchor_rng.sample(split["train"], 16)
        for batch in range(4):
            pairs = [(policy.prompt_text(prompt(r)), min(r["gold"], key=lambda g: (len(g), g)))
                     for r in order[batch * 4:(batch+1) * 4]]
            m = policy.train_batch_nll(pairs, opt, micro_bs=1)
            if not math.isfinite(m["nll"]) or not math.isfinite(m["gnorm"]):
                raise ValueError("Nonfinite anchor update")
        anchor = policy.get_lora()
        cal = split["calibration"]
        cal_outputs = policy.generate_batch([prompt(r) for r in cal], max_new=TOKENS)
        cal_draws = grades(judge, cal, [r["text"] for r in cal_outputs])
        labels = [exact(r, a["text"]) for r, a in zip(cal, cal_outputs)]
        minima = [min(rank(d, dict.fromkeys(RULES, .5), set(), .4)[3].values()) for d in cal_draws]
        if len(set(labels)) != 2:
            raise ValueError("Calibration requires both outcome classes")
        def balance(t):
            return fmean(fmean((x >= t) == bool(y) for x, z in zip(minima, labels) if y == z) for y in (0, 1))
        theta = max((i / 20 for i in range(1, 20)), key=lambda t: (balance(t), -abs(t-.4), -t))
        candidates = Random(f"qa-pool:{seed}").sample(split["train"], ROUNDS * POOL)
        emit("QA_ANCHOR", {"seed": seed, "theta": theta, "cal_exact": sum(labels),
                           "cal_gate": sum(m >= theta for m in minima), "lora_parameters": sum(p.numel() for p in policy.lora_params)})
        test = split["test"]
        init = policy.generate_batch([prompt(r) for r in test], max_new=TOKENS)
        emit("QA_TEST", {"seed": seed, "arm": "anchor", "rows": outcomes(test, init)})
        for arm, (reweight, grow) in ARMS.items():
            opt = torch.optim.AdamW(policy.lora_params, lr=2e-5, weight_decay=0)
            policy.set_lora(anchor)
            weights, grown = dict.fromkeys(RULES, .5), set()
            for turn in range(ROUNDS):
                pool = candidates[turn * POOL:(turn + 1) * POOL]
                samples = [sample(policy, r, seed * 10000 + turn * POOL + i, torch)
                           for i, r in enumerate(pool)]
                draw = grades(judge, pool, [s["text"] for s in samples])
                scores = [rank(d, weights, grown, theta) for d in draw]
                chosen = sorted(range(POOL), key=lambda i: (*scores[i][:3], -i), reverse=True)[:KEEP]
                # Each phase does one direct on-policy update over exactly four sampled sequences.
                # No imitation between sampling and the gradient, and no reconstruction of a behavior ratio.
                rewards = [(.5 * scores[i][2] + .5 * scores[i][1]) for i in chosen]
                baseline = fmean(.5 * r[2] + .5 * r[1] for r in scores)
                policy.model.eval()
                policy.model.config.use_cache = False
                opt.zero_grad(set_to_none=True)
                for i, reward in zip(chosen, rewards):
                    token_logp = actual_logprobs(policy, samples[i], torch)
                    (-((reward - baseline) / KEEP) * token_logp.mean()).backward()
                grad = float(torch.nn.utils.clip_grad_norm_(policy.lora_params, 1.0))
                if not math.isfinite(grad):
                    raise ValueError("Nonfinite policy gradient")
                opt.step()
                deficit = {k: fmean(1 - s[3][k] for s in scores) for k in RULES}
                if reweight:
                    updated = {k: weights[k] * (1 + .25 * deficit[k]) for k in RULES}
                    weights = {k: w / sum(updated.values()) for k, w in updated.items()}
                decision = None
                if grow and turn < ROUNDS - 1 and len(grown) < len(RULES):
                    target = max(set(RULES) - grown, key=lambda k: (weights[k] * deficit[k], k))
                    proposal = grown | {target}
                    decision = certify([rank(d, weights, grown, theta) for d in cal_draws],
                                       [rank(d, weights, proposal, theta) for d in cal_draws],
                                       labels, [r["group"] for r in cal])
                    if arm == "unconditional" or decision["commit"]:
                        grown = proposal
                emit("QA_ROUND", {"seed": seed, "arm": arm, "round": turn, "pool": [r["id"] for r in pool],
                                   "selected": [pool[i]["id"] for i in chosen], "gate_pass": sum(s[0] for s in scores),
                                   "selected_below_gate": sum(not scores[i][0] for i in chosen),
                                   "update_tokens": sum(len(samples[i]["actions"]) for i in chosen),
                                   "optimizer_steps": 1, "grad_norm": grad, "weights": weights, "refinements": sorted(grown), "guard": decision})
            result = policy.generate_batch([prompt(r) for r in test], max_new=TOKENS)
            emit("QA_TEST", {"seed": seed, "arm": arm, "rows": outcomes(test, result)})

    packed = Path("/code/cases.json").read_bytes()
    digest = hashlib.sha256(packed).hexdigest()
    if digest != os.environ["CASE_SHA256"]:
        raise ValueError("Frozen cohort digest mismatch")
    split = source_split(json.loads(packed)["cases"])
    seeds = [int(i) for i in os.environ["SEEDS"].split(",")]
    judge = Judge(batch=16)
    for seed in seeds:
        torch.manual_seed(seed)
        policy = Policy(n_dcu=int(os.environ["N_DCU"]))
        adapt(seed, policy, judge, split)
        del policy
        torch.cuda.empty_cache()
    emit("QA_DONE", {"case_sha256": digest, "seeds": seeds, "arms": list(ARMS)})


def outcomes(rows, generated):
    return [{"id": r["id"], "group": r["group"], "exact": exact(r, a["text"])}
            for r, a in zip(rows, generated)]


def sample(policy, row, seed, torch):
    torch.manual_seed(seed)
    policy.model.eval()
    policy.model.config.use_cache = True
    encoded = policy.tok(policy.prompt_text(prompt(row)), add_special_tokens=False, return_tensors="pt")
    args = {k: v.to(policy.input_device) for k, v in encoded.items()}
    with torch.no_grad():
        ids = policy.model.generate(**args, max_new_tokens=TOKENS, do_sample=True,
                                    temperature=1., top_p=1., top_k=0, use_cache=True,
                                    eos_token_id=policy.eos_ids, pad_token_id=policy.tok.pad_token_id)[0]
    length = args["input_ids"].shape[1]
    acts = ids[length:].tolist()
    if not acts:
        raise ValueError("Sampled trajectory has no actions")
    return {"ids": ids.tolist(), "prompt_len": length, "actions": acts,
            "text": policy.tok.decode(acts, skip_special_tokens=True).strip()}


def actual_logprobs(policy, trajectory, torch):
    sequence = torch.tensor([trajectory["ids"]], device=policy.input_device)
    start = trajectory["prompt_len"] - 1
    states = policy._last_hidden(sequence, torch.ones_like(sequence),
                                 torch.arange(sequence.shape[1], device=sequence.device).unsqueeze(0))
    head = policy.model.get_output_embeddings()
    logits = head(states[0, start:-1].to(head.weight.dtype)).float()
    action = sequence[0, start + 1:].to(logits.device)
    return logits.log_softmax(-1).gather(1, action[:, None]).squeeze(1)


if __name__ == "__main__":
    main()
