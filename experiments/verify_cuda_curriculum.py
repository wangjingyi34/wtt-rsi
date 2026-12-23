"""Check CUDA curriculum coverage and report held-out paired effects."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import fmean

from wttrsi.benchmark import load_benchmark
from .inventory_llm_score import paired_bootstrap
from .score_micro import file_digest, SEEDS

ARMS = {"full", "static-tree", "no-weight-update", "no-novelty", "no-quantile", "no-probe"}


def report(directory, benchmark):
    groups = {"full_vs_start": {}, "full_vs_static": {}}
    summary = {}
    captures = {}
    exact_groups = {row["id"]: row["group_id"] for row in benchmark.splits["test"]}
    source = file_digest(Path(__file__).with_name("inventory_cuda_replay.py"))
    for seed in SEEDS:
        path = directory / f"cuda-curriculum-{seed}.json"
        parent = json.loads((directory / f"cuda-lora-{seed}.json").read_text())
        initial = parent["arms"]["SFT"]
        record = json.loads(path.read_text(encoding="utf-8"))
        if (record["kind"], record["is_deployment"], record["seed"], record["source_sha256"],
            record["weights_sha256"], record["benchmark_sha256"], record["initial_adapter_sha256"]) != (
            "controlled_cuda_lora_curriculum", False, seed, source,
            parent["weights_sha256"], benchmark.manifest_sha256, initial["adapter_sha256"]):
            raise ValueError(f"unverified CUDA curriculum run {seed}")
        arms = record["arms"]
        if set(arms) != ARMS:
            raise ValueError(f"missing curricula in seed {seed}")
        summary[seed] = {}
        for key, item in arms.items():
            rounds = item["rounds"]
            if [r["round"] for r in rounds] != list(range(11)) or rounds[0]["exact"] != initial["successes"]:
                raise ValueError(f"incomplete or mismatched CUDA curriculum {seed}/{key}")
            episodes = item["test_results"]["episodes"]
            if ({v["id"]: v["group"] for v in episodes} != exact_groups or
                len(episodes) != len(exact_groups) or rounds[-1]["exact"] != sum(v["exact"] for v in episodes)):
                raise ValueError(f"invalid held-out coverage for {seed}/{key}")
            if file_digest(directory / "loop-adapters" / f"{seed}-{key}.safetensors") != item["final_adapter_sha256"]:
                raise ValueError(f"final weights hash mismatch for {seed}/{key}")
            summary[seed][key] = [r["exact"] for r in rounds]
        full = {row["id"]: row for row in arms["full"]["test_results"]["episodes"]}
        for name, comparator in (("full_vs_start", initial), ("full_vs_static", arms["static-tree"]["test_results"])):
            for row in comparator["episodes"]:
                groups[name].setdefault(row["group"], []).append(full[row["id"]]["exact"] - row["exact"])
        captures[path.name] = file_digest(path)
    deltas = {}
    for comparison, sample in groups.items():
        observations = list(sample.values())
        deltas[comparison] = {"difference": fmean(v for rows in observations for v in rows),
                               "paired_ci95": paired_bootstrap(observations, 10_000, fmean)}
    return {"kind": "controlled_cuda_lora_curriculum_summary", "is_deployment": False,
            "capture_sha256": captures, "per_seed_success_counts": summary, "contrasts": deltas}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--summary", type=Path)
    args = parser.parse_args()
    encoded = json.dumps(report(args.evidence, load_benchmark(args.benchmark)), sort_keys=True,
                         indent=2, allow_nan=False) + "\n"
    if args.summary:
        args.summary.write_text(encoded, encoding="utf-8")
    print(encoded, end="")


if __name__ == "__main__":
    main()
