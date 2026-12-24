"""Build three private E1 rating queues from a pinned, redacted evaluation data export."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
from random import SystemRandom
from tempfile import TemporaryDirectory
from uuid import uuid4

from wttrsi.io import load_split
from wttrsi.lake import EXPORT_FORMAT, TABLES, TableSnapshot


SIZES = {"calibration": 500, "test": 2000}
PAYLOAD_FIELDS = ("objective", "context", "trajectory", "final_artifact", "criteria")
REQUIRED_PAYLOAD = {"objective", "trajectory", "criteria"}


def checked_blind_rows(directory, digest):
    payload = (directory / "manifest.json").read_bytes()
    if sha256(payload).hexdigest() != digest:
        raise ValueError("evaluation export manifest digest mismatch")
    manifest = json.loads(payload)
    if manifest.get("format") != EXPORT_FORMAT:
        raise ValueError("unsupported pinned export format")
    snapshots = manifest["table_snapshots"]
    if snapshots.keys() != TABLES:
        raise ValueError("expected the seven-table snapshot bundle")
    for table, snapshot in snapshots.items():
        TableSnapshot(table, snapshot, manifest.get("catalog", "iceberg"))
    rows = {
        split: load_split(directory / f"{split}.jsonl", sha256=manifest["split_sha256"][split])
        for split in SIZES
    }
    return rows


def make_packets(rows, destination, rubric_version, quantities=SIZES):
    evidence_dir = destination / "evaluator"
    evidence_dir.mkdir(mode=0o700)
    paths = []
    seen_unit = set()
    seen_group = {}
    seen_prompts = {}
    entries = []
    private_rows = []
    counts = {}
    for split, total in quantities.items():
        units = rows[split]
        counts[split] = dict(Counter(row["type"] for row in units))
        if len(units) != total or set(counts[split]) != {"S", "J", "C"}:
            raise ValueError(f"{split}: incorrect preselected queue size or missing task type")
        if max(counts[split].values()) - min(counts[split].values()) > 1:
            raise ValueError(f"{split}: preselected cohort has imbalanced S/J/C counts")
        for row in units:
            ident, group, prompt = (row[key] for key in ("id", "group_id", "prompt_sha256"))
            if not isinstance(ident, str) or not ident or ident in seen_unit:
                raise ValueError("missing or repeated frozen sample ID")
            if not isinstance(group, str) or not group or seen_group.setdefault(group, split) != split:
                raise ValueError("missing or crossing calibration/test group")
            if (not isinstance(prompt, str) or len(prompt) != 64
                    or any(c not in "0123456789abcdef" for c in prompt)
                    or seen_prompts.setdefault(prompt, split) != split):
                raise ValueError("missing or crossing calibration/test prompt fingerprint")
            seen_unit.add(ident)
            content = row["blind_payload"]
            if (not isinstance(content, dict) or not REQUIRED_PAYLOAD.issubset(content)
                    or not set(content).issubset(PAYLOAD_FIELDS)
                    or not all(isinstance(text, str) for text in content.values())
                    or any(not content[key].strip() for key in REQUIRED_PAYLOAD)):
                raise ValueError("blind payload must contain only redacted evaluator-facing text")
            blind_id = uuid4().hex
            entries.append({"blind_sample_id": blind_id, "rubric_version": rubric_version, **content})
            private_rows.append((blind_id, split, row["type"], ident))

    for label, columns, values in (
        ("roster.csv", ("blind_sample_id", "split", "type"), (row[:3] for row in private_rows)),
        ("mapping.csv", ("blind_sample_id", "split", "type", "source_id"), private_rows),
    ):
        path = evidence_dir / label
        with path.open("x", encoding="utf-8", newline="") as out:
            writer = csv.writer(out, lineterminator="\n")
            writer.writerow(columns)
            writer.writerows(values)
        paths.append(path)

    for n in (1, 2, 3):
        rater = destination / f"rater-{n}"
        rater.mkdir(mode=0o700)
        assigned = entries.copy()
        SystemRandom().shuffle(assigned)
        queue, ratings = rater / "queue.jsonl", rater / "ratings.csv"
        with queue.open("x", encoding="utf-8") as out:
            for unit in assigned:
                out.write(json.dumps(unit, sort_keys=True, ensure_ascii=False) + "\n")
        with ratings.open("x", encoding="utf-8", newline="") as out:
            writer = csv.writer(out, lineterminator="\n")
            writer.writerow(("blind_sample_id", "rater_id", "score_1_5", "rubric_version", "evidence_reference"))
            writer.writerows((unit["blind_sample_id"], f"rater-{n}", "", rubric_version, "") for unit in assigned)
        paths.extend((queue, ratings))
    return {
        "kind": "production_e1_blind_queue_preparation", "is_deployment_result": False,
        "rating_rows_expected": 3 * len(entries), "counts_by_split_and_type": counts,
        "packet_sha256": {str(path.relative_to(destination)): sha256(path.read_bytes()).hexdigest() for path in paths},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluators_export", type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--rubric-version", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists() or not args.rubric_version.strip():
        parser.error("supply a new private output directory and a frozen rubric version")
    rows = checked_blind_rows(args.evaluators_export, args.manifest_sha256)
    with TemporaryDirectory(prefix="e1-blind-", dir=args.output.parent) as tmp:
        working = Path(tmp)
        record = make_packets(rows, working, args.rubric_version)
        record["evaluation_export_manifest_sha256"] = args.manifest_sha256
        (working / "queue-manifest.json").write_text(json.dumps(record, sort_keys=True, indent=2) + "\n")
        working.rename(args.output)
    print(json.dumps({"samples": sum(SIZES.values()), "ratings_expected": record["rating_rows_expected"]}))


if __name__ == "__main__":
    main()
