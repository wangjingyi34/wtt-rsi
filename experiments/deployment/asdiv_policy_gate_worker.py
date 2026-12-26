"""Compare a frozen edit against the pre-edit policy and an equal-budget control."""

import base64
import gzip
import hashlib
import json
import os
from pathlib import Path
from random import Random

from open_qa_guarded import emit
from ropes_growth_v2 import read_pinned
from svamp_growth_worker import PARENTS, answers, sft

ARMS = ("anchor", "fixed", "edit")


def main():
    import torch
    from bf16_common import Policy

    raw = gzip.decompress(base64.b64decode(Path("/code/cases.gz.b64").read_bytes(), validate=True))
    digest = hashlib.sha256(raw).hexdigest()
    if digest != os.environ["CASE_SHA256"]:
        raise ValueError("Frozen calibration digest mismatch")
    updates = read_pinned("plan.json", "PLAN_SHA256")
    seed = int(os.environ["SEEDS"])
    data = json.loads(raw)["cases"]
    train = [r for r in data if r["split"] == "train"]
    panel = [r for r in data if r["split"] == "calibration"]
    if (len(train) != 308 or len(panel) != 500 or len(data) != 808
            or {r["group"] for r in train} & {r["group"] for r in panel}):
        raise ValueError("Training or independent calibration split mismatch")
    by_id = {r["id"]: r for r in train}
    torch.manual_seed(seed)
    policy = Policy(n_dcu=int(os.environ["N_DCU"]))
    rng = Random(f"svamp-anchor:{seed}")
    anchor_rows = [r for p in PARENTS for r in rng.sample(
        [x for x in train if x["parent"] == p and x["child"] == 0], 4)]
    anchor_ids = {r["id"] for r in anchor_rows}
    opt = torch.optim.AdamW(policy.lora_params, lr=2e-5, weight_decay=0)
    for start in range(0, 16, 4):
        sft(policy, anchor_rows[start:start+4], opt)
    emit("QA_ANCHOR", {"seed": seed, "lora_parameters": sum(p.numel() for p in policy.lora_params),
                       "ids": [r["id"] for r in anchor_rows]})
    anchor = policy.get_lora()
    for arm in ARMS:
        if arm != "anchor":
            policy.set_lora(anchor)
            opt = torch.optim.AdamW(policy.lora_params, lr=2e-5, weight_decay=0)
            rounds = updates["seeds"][str(seed)][arm]
            if len(rounds) != 12:
                raise ValueError("Wrong number of frozen updates")
            for t, ids in enumerate(rounds):
                if len(set(ids)) != 4 or set(ids) & anchor_ids:
                    raise ValueError("Invalid update")
                batch = [by_id[i] for i in ids]
                if tuple(r["parent"] for r in batch) != PARENTS:
                    raise ValueError("Frozen parent order changed")
                sft(policy, batch, opt)
                emit("QA_ROUND", {"seed": seed, "arm": arm, "round": t, "selected": ids,
                                  "optimizer_steps": 1})
        out = answers(policy, panel)
        for start in range(0, len(out), 100):
            emit("QA_TEST", {"seed": seed, "arm": arm, "offset": start, "rows": out[start:start+100]})
    emit("QA_DONE", {"seed": seed, "phase": "calibrate", "data_sha256": digest,
                     "plan_sha256": os.environ["PLAN_SHA256"]})


if __name__ == "__main__":
    main()
