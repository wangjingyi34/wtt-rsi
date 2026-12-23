"""Run controlled E1--E7 counterparts; deployment result slots are untouched."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from wttrsi.benchmark import load_benchmark
from .inventory_llm_policy import base_granularity, fit_and_replay
from .inventory_llm_score import ablations, attribution, cost_sweep, estimate
from .score_micro import code_inputs, file_digest


def load_capture(path, data, role):
    capture = json.loads(path.read_text(encoding="utf-8"))
    if (capture.get("kind") != f"controlled_inventory_llm_{role}"
            or capture.get("manifest_sha256") != data.manifest_sha256
            or capture.get("is_deployment") is not False):
        raise ValueError(f"incorrect {role} capture or fixture")
    for file, digest in capture["source_sha256"].items():
        if file_digest(Path(__file__).resolve().parents[1] / file) != digest:
            raise ValueError(f"{role} capture source SHA changed at {file}")
    return capture


def run(benchmark, actor_path, judge_path, resamples, output, reference_path=None):
    start = time.perf_counter()
    data = load_benchmark(benchmark)
    actor = load_capture(actor_path, data, "actor")
    judge = load_capture(judge_path, data, "judge")
    reference = load_capture(reference_path, data, "actor") if reference_path else None
    cfg, cases, e1 = estimate(data, judge["views"], resamples)
    print("  finished paired judge evaluation + bootstrap", flush=True)
    e2 = base_granularity(data, actor)
    e3 = fit_and_replay(data, actor, resamples, reference)
    report = {
        "kind": "controlled_inventory_llm_suite_v1", "is_deployment": False,
        "manifest_sha256": data.manifest_sha256, "resamples": resamples,
        "captures": {"actor": actor["metadata"], "judge": judge["metadata"]},
        "capture_sha256": {"actor": file_digest(actor_path), "judge": file_digest(judge_path)},
        "capture_seconds": {"actor": actor["seconds"], "judge": judge["seconds"]},
        "source_sha256": {**code_inputs(), **{
            f"experiments/{name}": file_digest(Path(__file__).with_name(name)) for name in
            ("inventory_llm_capture.py", "inventory_llm_suite.py", "inventory_llm_score.py",
             "inventory_llm_policy.py", "preference_micro.py")
        }},
        "E1": {"summary": e1, "cases": cases}, "E2": e2,
        "E3": {**{k: v for k, v in e3.items() if k != "seeds"},
               "seeds": {k: v["training"] for k, v in e3["seeds"].items()}},
        "E4": {k: v["loops"] for k, v in e3["seeds"].items()},
        "E5": ablations(cases), "E6": attribution(data, cases, resamples),
        "E7": cost_sweep(data, judge["views"], cfg),
    }
    if reference is not None:
        report["captures"]["reference-actor"] = reference["metadata"]
        report["capture_seconds"]["reference-actor"] = reference["seconds"]
        report["capture_sha256"]["reference-actor"] = file_digest(reference_path)
    report["wall_seconds"] = time.perf_counter() - start
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("--actor", type=Path, required=True)
    parser.add_argument("--judge", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resamples", type=int, default=10_000)
    args = parser.parse_args()
    if args.resamples < 1:
        parser.error("--resamples must be positive")
    run(args.benchmark, args.actor, args.judge, args.resamples, args.output, args.reference)


if __name__ == "__main__":
    main()
