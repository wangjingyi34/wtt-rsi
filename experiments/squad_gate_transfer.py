"""Run an open-response SQuAD 2.0 transfer with an isolated Hygon judge."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import re
import string
import time

from production_e1_hygon_smoke import request, run


def h(value):
    return sha256(value.encode()).hexdigest()


def prepare(source, output):
    raw = source.read_bytes()
    data = json.loads(raw)
    if data["version"] != "v2.0":
        raise ValueError("expected SQuAD 2.0")
    pools = {(split, label): [] for split in ("calibration", "test") for label in (False, True)}
    for article in data["data"]:
        title = article["title"]
        split = "calibration" if int(h("wtt-squad-title-v1/" + title)[:8], 16) % 3 == 0 else "test"
        for paragraph in article["paragraphs"]:
            for qa in paragraph["qas"]:
                pools[split, qa["is_impossible"]].append({
                    "id": qa["id"], "group": h(title), "split": split,
                    "question": qa["question"], "passage": paragraph["context"],
                    "gold": [answer["text"] for answer in qa["answers"]] or ["UNANSWERABLE"],
                    "source_unanswerable": qa["is_impossible"],
                })
    cases = [row for (split, _), rows in pools.items()
             for row in sorted(rows, key=lambda r: h("wtt-squad-question-v1/" + r["id"]))
             [:(20 if split == "calibration" else 40)]]
    if len({r["id"] for r in cases}) != 120:
        raise ValueError("expected 120 unique SQuAD cases")
    output.write_text(json.dumps({"source_sha256": sha256(raw).hexdigest(), "cases": cases},
                                 separators=(",", ":"), sort_keys=True))


def norm(value):
    value = value.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", value).split())


def evaluate(base, server, boot, bundle, token_ids):
    def call(prompt, **opts):
        return request(base + "/v1/chat/completions", {
            "model": server, "messages": [{"role": "user", "content": prompt}], "temperature": 0,
            "chat_template_kwargs": {"reasoning_effort": "off"}, **opts,
        }, timeout=180)

    def measure(row):
        common = f"Passage: {row['passage']}\nQuestion: {row['question']}"
        reply = call(common + "\nReturn the shortest exact answer span. If unanswered by the passage, return UNANSWERABLE. Return only the answer.", max_tokens=24)
        answer = (reply["choices"][0]["message"]["content"] or "").strip()
        leaves = []
        for rubric in (
            "Does the passage support this answer, or justify UNANSWERABLE when no answer is present?",
            "Does the proposed response address the exact question, including whether it can be answered?",
        ):
            samples = []
            for positive, options in (("A", "A. Yes\nB. No"), ("B", "A. No\nB. Yes")):
                pred = call(common + f"\nProposed response: {answer}\n{rubric}\n{options}\nReturn one letter.",
                            max_tokens=1, allowed_token_ids=token_ids)
                letter = (pred["choices"][0]["message"]["content"] or "").strip()
                if letter not in {"A", "B"}:
                    raise ValueError("Expected an A/B label from the constrained judge")
                samples.append(int(letter == positive))
            leaves.append(samples)
        result = {k: row[k] for k in ("id", "group", "split", "source_unanswerable")}
        result.update(exact=int(any(norm(answer) == norm(gold) for gold in row["gold"])), judge_leaves=leaves)
        print("WTT_SQUAD_CASE=" + json.dumps(result, sort_keys=True), flush=True)
        return result

    then = time.monotonic()
    with ThreadPoolExecutor(max_workers=8) as pool:
        records = list(pool.map(measure, bundle["cases"]))
    return {"case_counts": Counter(r["split"] for r in records),
            "actor_exact": {s: sum(r["exact"] for r in records if r["split"] == s)
                            for s in ("calibration", "test")}, "startup_seconds": boot,
            "run_seconds": time.monotonic() - then, "source_sha256": bundle["source_sha256"],
            "is_production_result": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("weight_sha256")
    parser.add_argument("inputs", type=Path)
    parser.add_argument("input_sha256")
    args = parser.parse_args()
    packed = args.inputs.read_bytes()
    if sha256(packed).hexdigest() != args.input_sha256:
        raise ValueError("input archive hash mismatch")
    bundle = json.loads(packed)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint / "tokenizer-compat",
                                               local_files_only=True, trust_remote_code=False)
    ids = [tokenizer.encode(letter, add_special_tokens=False) for letter in "AB"]
    if any(len(x) != 1 for x in ids):
        raise ValueError("expected single-token options")
    result = run(args.checkpoint, args.weight_sha256, 18791, 900, "fp8",
                 lambda base, model, boot: evaluate(base, model, boot, bundle, [x[0] for x in ids]))
    print("WTT_SQUAD_RECEIPT=" + json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
