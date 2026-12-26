"""Aggregate genuine Codex GPT repeats separately from any human rating study."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
from statistics import median

from .blind_pilot_calibration import evaluate
from .codex_pilot_judge import FIELDS, PROMPTS, schema, validate


def read_batches(queues, receipt_dir):
    results = defaultdict(dict)
    receipt_hashes = {}
    invocations = set()
    models = set()
    for path in sorted(receipt_dir.glob("*.json")):
        raw = path.read_bytes()
        receipt = json.loads(raw)
        k, repeat = receipt["kind"], receipt["repeat"]
        if k not in PROMPTS or (k, repeat) not in {("overall", "1"), ("overall", "2"),
                                                       ("overall", "3"), ("criterion", "4")}:
            raise ValueError("Unexpected judge panel or repeat")
        ids = receipt["ids"]
        if not ids or len(ids) != len(set(ids)) or set(ids) & results[repeat].keys():
            raise ValueError("Duplicate or empty batch coverage")
        start = int(path.stem.rsplit("-", 1)[1])
        source = queues[repeat] if k == "overall" else list(reversed(queues["1"]))
        accepted = source[start:start + len(ids)]
        assert ids == [r["blind_sample_id"] for r in accepted], "Batch does not match its frozen order"
        content = [{f: row[f] for f in FIELDS} for row in accepted]
        prompt = PROMPTS[k] + "\n\n" + json.dumps(content, ensure_ascii=False, separators=(",", ":"))
        if hashlib.sha256(prompt.encode()).hexdigest() != receipt["prompt_sha256"]:
            raise ValueError("Batch prompt digest differs from the frozen inputs")
        invocation = receipt["invocation_id"]
        if not invocation or invocation in invocations or not receipt["usage"]:
            raise ValueError("Duplicate or missing Codex invocation")
        invocations.add(invocation)
        models.add(receipt["model"])
        fields, _ = schema(k)
        for item in validate(receipt["result"], len(ids), fields):
            results[repeat][ids[item["index"]]] = {f: item[f] for f in fields}
        receipt_hashes[path.name] = hashlib.sha256(raw).hexdigest()
    return results, models, receipt_hashes


def calculate(source, private_receipts, private_medians=None):
    from krippendorff import alpha

    data = json.loads(source.read_text())
    roster = {r["blind_sample_id"]: r for r in data["roster"]}
    if len(roster) != 240 or Counter(r["split"] for r in roster.values()) != {"calibration": 60, "test": 180}:
        raise ValueError("Incorrect frozen cohort")
    digest = hashlib.sha256("".join(sorted(roster)).encode()).hexdigest()
    if digest != data["selection"]:
        raise ValueError("Incorrect frozen sample IDs")
    results, models, receipts = read_batches(data["queues"], private_receipts)
    repeats = ("1", "2", "3")
    if len(models) != 1 or any(results[rep].keys() != roster.keys() for rep in (*repeats, "4")):
        raise ValueError("Missing or unexpected model-judged cases")
    scores, final = defaultdict(list), defaultdict(list)
    excluded = Counter()
    model_medians = []
    for key, row in sorted(roster.items()):
        split = row["split"]
        values = [results[r][key]["score"] for r in repeats]
        criterion = results["4"][key]
        scores[split].append(values)
        model_medians.append({"blind_sample_id": key, "split": split,
                              "median_gpt_score": median(values) if all(values) else None})
        if not all(values) or not all(criterion.values()):
            excluded[split] += 1
            continue
        reference = median(values)
        goal, evidence = ((criterion[k] - 1) / 4 for k in ("goal", "evidence"))
        final[split].append({"group": row["group"], "label": reference >= 4, "median": reference,
                             "gate_statistic": min(goal, evidence), "tree_mean": (goal + evidence) / 2})
    groups = {split: {row["group"] for row in roster.values() if row["split"] == split}
              for split in ("calibration", "test")}
    if groups["calibration"] & groups["test"]:
        raise ValueError("A group crosses the split")
    consistency = {}
    for split, rows in {**scores, "overall": scores["calibration"] + scores["test"]}.items():
        eligible = [[float(v) if v else float("nan") for v in vs] for vs in rows if sum(bool(x) for x in vs) >= 2]
        observations = {v for vs in rows for v in vs if v}
        statistic = (float(alpha(reliability_data=list(zip(*eligible)), value_domain=[1, 2, 3, 4, 5],
                                 level_of_measurement="ordinal"))
                     if eligible and len(observations) > 1 else None)
        consistency[split] = {"ordinal_alpha": statistic, "items_with_two_or_more_scores": len(eligible),
                              "abstentions": sum(v == 0 for row in rows for v in row),
                              "three_numeric_scores": sum(all(vs) for vs in rows),
                              "median_distribution": Counter(median(vs) for vs in rows if all(vs))}
    if private_medians is not None:
        with os.fdopen(os.open(private_medians, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as f:
            json.dump(model_medians, f, indent=2, sort_keys=True)
            f.write("\n")
    return {"study": "same_model_repeated_gpt_assessment", "human_ratings": 0,
            "model": next(iter(models)), "overall_model_responses": 720,
            "separately_prompted_criterion_responses": 240,
            "selection_sha256": digest, "receipt_sha256": receipts,
            "ratings_agreement": consistency, "excluded_from_admission": dict(excluded),
            "admission": evaluate(final, reference_name="median_gpt_at_least_4")}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("private_cohort", type=Path)
    p.add_argument("private_receipts", type=Path)
    p.add_argument("--private-medians", type=Path)
    a = p.parse_args()
    print(json.dumps(calculate(a.private_cohort, a.private_receipts, a.private_medians), indent=2, sort_keys=True, allow_nan=False))
