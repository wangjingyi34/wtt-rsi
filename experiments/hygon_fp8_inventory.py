"""Run the controlled fixed-choice inventory benchmark through the pinned FP8 server."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import time

from transformers import AutoTokenizer

from production_e1_hygon_smoke import request, run


def evaluate(base, name, boot, rows, ids, fixture_digest, weights_digest):
    def select(row):
        start = time.monotonic()
        reply = request(base + "/v1/chat/completions", {
            "model": name, "messages": [{"role": "user", "content": row["prompt"]}],
            "temperature": 0, "max_tokens": 1, "allowed_token_ids": ids,
            "chat_template_kwargs": {"reasoning_effort": "off"},
        }, timeout=180)
        choice = reply["choices"][0]["message"]["content"].strip()
        if len(choice) != 1 or choice not in "ABCD":
            raise ValueError("single-token inventory option required")
        entry = {
            "id": row["id"], "type": row["type"], "parent": row["parent"],
            "option": choice, "target": row["correct"], "success": choice == row["correct"],
            "seconds": time.monotonic() - start, "usage": reply["usage"],
        }
        print("WTT_FP8_CASE=" + json.dumps(entry, sort_keys=True), flush=True)
        return entry

    now = time.monotonic()
    with ThreadPoolExecutor(max_workers=12) as workers:
        outputs = list(workers.map(select, rows))
    totals, exact = Counter(), Counter()
    matched = defaultdict(list)
    for row in outputs:
        if row["parent"] is None:
            totals[row["type"]] += 1
            exact[row["type"]] += int(row["success"])
        else:
            matched[row["parent"]].append(row["success"])
    composition = [row["success"] for row in outputs
                   if row["type"] == "C" and row["parent"] is None
                   and matched[row["id"]] and all(matched[row["id"]])]
    return {
        "kind": "controlled_inventory_hygon_fp8_action_selection", "is_deployment_result": False,
        "weights_manifest_sha256": weights_digest, "inference_inputs_sha256": fixture_digest,
        "test_total_by_type": totals, "test_exact_by_type": exact, "total_calls": len(outputs),
        "conditional_c_total": len(composition), "conditional_c_exact": sum(composition),
        "startup_seconds": boot, "inference_seconds": time.monotonic() - now,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("model_digest")
    parser.add_argument("inputs", type=Path)
    parser.add_argument("inputs_digest")
    args = parser.parse_args()
    data = args.inputs.read_bytes()
    if sha256(data).hexdigest() != args.inputs_digest:
        raise ValueError("the predetermined public input bundle changed")
    fixture = json.loads(data)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir / "tokenizer-compat",
                                             local_files_only=True, trust_remote_code=False)
    tokens = [tokenizer.encode(letter, add_special_tokens=False) for letter in "ABCD"]
    if any(len(token) != 1 for token in tokens):
        raise ValueError("letters must be single-token choices")
    ids = [token[0] for token in tokens]
    summary = run(args.model_dir, args.model_digest, 18791, 900, "fp8",
                  lambda base, name, boot: evaluate(base, name, boot, fixture["cases"], ids,
                                                    args.inputs_digest, args.model_digest))
    print("WTT_FP8_INVENTORY_RECEIPT=" + json.dumps(summary, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
