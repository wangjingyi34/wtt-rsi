"""Run the paired demonstration policies on a pinned reconciliation panel."""
import hashlib
import json
import os
from pathlib import Path
import re

from ledger_growth import ARMS, CAP, FAMILIES, SEEDS, SIZE, prompts

CHUNK = 24  # aligns with the configured generation batch


def payload(name, key):
    raw = Path("/code", name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != os.environ[key]:
        raise ValueError(f"Input does not match its launch pin: {name}")
    return json.loads(raw)


def log(key, item):
    print(f"{key}={json.dumps(item, separators=(',', ':'))}", flush=True)


def main():
    import torch
    from bf16_common import Policy

    stage, seed = os.environ["PHASE"], int(os.environ["SEEDS"])
    cap = int(os.environ.get("OUTPUT_CAP", CAP))
    rows = payload("cases.json", "CASE_SHA256")
    plan = payload("plan.json", "PLAN_SHA256") if stage != "select" else None
    if seed not in SEEDS or len(rows) != SIZE[stage]:
        raise ValueError("Unexpected panel size or seed")
    arms = ARMS if plan is None else ("fixed", plan["best"])
    torch.manual_seed(seed)
    policy = Policy(n_dcu=int(os.environ["N_DCU"]))
    panels = [[r for r in rows if r["family"] == family] for family in FAMILIES]
    for arm in arms:
        offset_base = 0
        for panel in panels:
            worker_panel(policy, panel, arm, seed, cap, offset_base)
            offset_base += len(panel)
    log("QA_DONE", {"seed": seed, "stage": stage, "case_sha256": os.environ["CASE_SHA256"],
                    "plan_sha256": os.environ.get("PLAN_SHA256")})


def worker_panel(policy, rows, arm, seed, cap, offset_base):
    messages, picks = prompts(rows, arm, seed)
    for offset in range(0, len(rows), CHUNK):
        batch = messages[offset:offset + CHUNK]
        prompt_sizes = [len(policy.tok.encode(policy.prompt_text(x), add_special_tokens=False)) for x in batch]
        if max(prompt_sizes) > 512:
            raise ValueError("Input token allowance exceeded")
        outputs = policy.generate_batch(batch, max_new=cap)
        results = []
        for i, out in enumerate(outputs):
            row = rows[offset + i]
            match = re.search(
                r"(?im)^\s*(?:\*\*)?Final answer:\s*(?:\*\*)?\s*\$?"
                r"([+-]?(?:\d{1,3}(?:,\d{3})+|\d+))\$?(?:\*\*)?[. \t]*\s*\Z",
                out["text"],
            )
            value = int(match[1].replace(",", "")) if match else None
            results.append({"id": row["id"], "group": row["group"], "family": row["family"],
                            "exact": int(value == row["gold"]),
                            "parsed": match is not None, "prompt": prompt_sizes[i],
                            "tokens": len(out["ids"]), "selected": picks[offset + i]})
        log("QA_TEST", {"seed": seed, "arm": arm, "offset": offset_base + offset, "rows": results})


if __name__ == "__main__":
    main()
