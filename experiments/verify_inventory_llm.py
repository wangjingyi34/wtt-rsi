"""Verify the controlled-run evidence and export the reproducible 48-row cost grid."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

from wttrsi.benchmark import load_benchmark
from .score_micro import file_digest

SEEDS = {"13", "29", "47"}
LOOP_ARMS = {"full", "static-tree", "no-weight-update", "no-novelty", "no-quantile", "no-probe"}
RECIPES = {"zero-shot", "SFT", "binary-outcome", "flat-proxy", "gated-score", "gated-plus-shaping"}
EXPECTED_GRID = {(k, b, m) for k in (1, 2, 3, 6)
                 for b in (0, 0.25, 0.5, 1) for m in (1, 2, 3)}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def check_sources(doc):
    root = Path(__file__).resolve().parents[1]
    for file, digest in doc["source_sha256"].items():
        require(file_digest(root / file) == digest, f"changed sources: {file}")


def check(directory, benchmark):
    data = load_benchmark(benchmark)
    report = read_json(directory / "report.json")
    transfer = read_json(directory / "apb-transfer.json")
    require(report["kind"] == "controlled_inventory_llm_suite_v1" and
            report["is_deployment"] is False, "incorrect study or evidence class")
    require(report["manifest_sha256"] == data.manifest_sha256, "wrong benchmark")
    for report_doc in (report, transfer):
        check_sources(report_doc)
    for role in ("actor", "judge", "reference-actor"):
        if role not in report["capture_sha256"]:
            require(role == "reference-actor", f"{role}: missing required capture")
            continue
        path = directory / f"{role}.json"
        require(file_digest(path) == report["capture_sha256"][role], f"{role}: changed observations")
        read = read_json(path)
        require(read["manifest_sha256"] == data.manifest_sha256, f"{role}: wrong fixture")
        require(read["kind"] == f"controlled_inventory_llm_{role.removeprefix('reference-')}", f"{role}: incorrect capture")
        require(read["is_deployment"] is False, f"{role}: invalid evidence class")
        check_sources(read)

    expected_ids = {row["id"] for row in data.splits["test"]}
    expected_groups = {row["id"]: row["group_id"] for row in data.splits["test"]}
    for stage in ("E1", "E2"):
        cases = report[stage]["cases"]
        require(len(cases) == len(expected_ids), f"{stage}: wrong case count")
        require({row["id"]: row["group"] for row in cases} == expected_groups,
                f"{stage}: invalid test coverage")
    post = report["E3"]["seeds"]
    require(set(post) == SEEDS, "E3: incomplete seeds")
    for recipes in post.values():
        require(set(recipes) == RECIPES, "E3: missing or unexpected recipe")
        for result in recipes.values():
            episodes = result["episodes"]
            require(result["total"] == len(episodes) == len(expected_ids),
                    "E3: invalid episode count")
            require({row["id"]: row["group"] for row in episodes} == expected_groups,
                    "E3: invalid test coverage")
            require(sum(row["exact"] for row in episodes) == result["successes"],
                    "E3: exact-success aggregation mismatch")
    require(set(report["E4"]) == SEEDS, "E4: missing seeds")
    for arms in report["E4"].values():
        require(set(arms) == LOOP_ARMS, "E4: incomplete variants")
        for ledger in arms.values():
            require([row["round"] for row in ledger] == list(range(11)), "E4: incomplete rounds")
    require(len(report["E5"]) == 4, "E5: scorer ablation incomplete")
    require(report["E6"]["n_failed"] == sum(not row["label"] for row in data.splits["test"]),
            "E6: incomplete failed-case coverage")
    sweep = report["E7"]
    require(len(sweep) == len(EXPECTED_GRID) and
            {(row["K"], row["B"], row["segments_cap"]) for row in sweep} == EXPECTED_GRID,
            "E7: incomplete cost grid")
    require(all(math.isfinite(row["p50_rerank_ms"]) and
                0 <= row["p50_rerank_ms"] <= row["p95_rerank_ms"] for row in sweep),
            "E7: invalid latency")
    require(transfer["kind"] == "published_human_apb_transfer_v1" and
            transfer["is_deployment"] is False, "invalid transfer evidence class")
    require(set(transfer["datasets"]) == {"hotpotqa", "tau2"}, "missing transfer domains")
    for domain in transfer["datasets"].values():
        require(domain["test_n"] == len(domain["cases"]), "invalid transfer test coverage")
    return sweep


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--write-cost-csv", type=Path)
    args = parser.parse_args()
    sweep = check(args.evidence, args.benchmark)
    if args.write_cost_csv:
        with args.write_cost_csv.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(sweep[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(sweep)
    print("E1–E7 controlled evidence, upstream transfer and hashes verified")


if __name__ == "__main__":
    main()
