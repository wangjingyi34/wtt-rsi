"""Check matched CUDA seed records and summarise the shaping contrast."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import fmean

from wttrsi.benchmark import load_benchmark
from .inventory_llm_score import paired_bootstrap
from .score_micro import file_digest, SEEDS


def match_inventory(arms, benchmark):
    episodes = {row["id"]: row["group_id"] for row in benchmark.splits["test"]}
    expected = {"zero-shot", "SFT", "binary-outcome", "flat-proxy", "gated-score", "gated-plus-shaping"}
    if set(arms) != expected:
        raise ValueError("CUDA recipe coverage is incomplete")
    for result in arms.values():
        rows = result["episodes"]
        if len(rows) != len(episodes) or {r["id"]: r["group"] for r in rows} != episodes:
            raise ValueError("CUDA test state coverage differs from the frozen split")
        if result["successes"] != sum(row["exact"] for row in rows) or result["total"] != len(rows):
            raise ValueError("CUDA test aggregation differs from the episode records")


def summarise(directory, benchmark):
    declared_code = file_digest(Path(__file__).with_name("inventory_cuda_lora.py"))
    groups = {}
    results = {}
    signatures = {}
    settings = {}
    training_keys = ("sft_steps", "reward_steps", "train_batch", "lr", "rank",
                     "adapted_last_layers", "parameters_trained", "torch", "transformers",
                     "weights_sha256")
    for seed in SEEDS:
        path = directory / f"cuda-lora-{seed}.json"
        row = json.loads(path.read_text(encoding="utf-8"))
        if (row["kind"], row["is_deployment"], row["seed"], row["source_sha256"],
            row["benchmark_sha256"]) != ("controlled_inventory_cuda_lora", False, seed,
                                         declared_code, benchmark.manifest_sha256):
            raise ValueError(f"CUDA run {seed} is unpinned")
        this_setting = {key: row[key] for key in training_keys}
        if settings and settings != this_setting:
            raise ValueError("CUDA training settings changed across seeds")
        settings = this_setting
        arms = row["arms"]
        match_inventory(arms, benchmark)
        for name, result in arms.items():
            if name != "zero-shot":
                checkpoint = directory / "adapters" / f"{seed}-{name}.safetensors"
                if file_digest(checkpoint) != result["adapter_sha256"]:
                    raise ValueError(f"adapter mismatch: {seed}/{name}")
        selected = {r["id"]: r for r in arms["gated-plus-shaping"]["episodes"]}
        for baseline in arms["gated-score"]["episodes"]:
            matched = selected[baseline["id"]]
            groups.setdefault(matched["group"], []).append(matched["exact"] - baseline["exact"])
        results[seed] = {name: result["successes"] for name, result in arms.items()}
        signatures[path.name] = file_digest(path)
    sample = list(groups.values())
    ci = paired_bootstrap(sample, 10_000, fmean)
    return {"is_deployment": False, "kind": "controlled_cuda_lora_summary", "settings": settings,
            "successes_out_of_144": results, "seed_record_sha256": signatures,
            "shaping_minus_gate": fmean(v for group in sample for v in group),
            "shaping_minus_gate_ci95": ci}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--summary", type=Path)
    args = parser.parse_args()
    report = summarise(args.evidence, load_benchmark(args.benchmark))
    encoded = json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if args.summary:
        args.summary.write_text(encoded, encoding="utf-8")
    print(encoded, end="")


if __name__ == "__main__":
    main()
