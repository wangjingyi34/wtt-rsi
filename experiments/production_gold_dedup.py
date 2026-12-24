"""Reverify and deduplicate private Gold cohort memberships by exact payload hash."""

from __future__ import annotations

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .production_gold_components import COHORTS, columns, packets


def fingerprint(raw):
    value = bytes.fromhex(raw.decode("ascii"))
    if len(value) != 32:
        raise ValueError("invalid SHA-256 fingerprint")
    return value


def pairs(path, expected_sha, expected_rows):
    digest = sha256()
    rows = 0
    with gzip.open(path, "rb") as file:
        for line in file:
            digest.update(line)
            left, right = line.rstrip(b"\n").split(b"\t")
            rows += 1
            yield fingerprint(left), fingerprint(right)
    if rows != expected_rows or digest.hexdigest() != expected_sha:
        raise ValueError("pinned fingerprint file differs from its receipt")


def audit_and_dedup(stage, plan, signatures, destination):
    plan_doc = json.loads((plan / "manifest.json").read_text(encoding="utf-8"))
    assigned = {}
    for cohort in COHORTS:
        receipt = plan_doc["split_fingerprints"][cohort]
        for ident, group in pairs(plan / f"{cohort}.tsv.gz", receipt["sha256_uncompressed"], receipt["rows"]):
            if assigned.setdefault(ident, (cohort, group)) != (cohort, group):
                raise ValueError("conflicting ID in the candidate cohorts")
    if len(assigned) != sum(r["rows"] for r in plan_doc["split_fingerprints"].values()):
        raise ValueError("repeated ID in the candidate cohorts")
    linked = [{}, {}, {}, {}]
    winners = {}
    scanned = set()
    for kind, origin in (("train", "train"), ("test", "holdout")):
        table = f"gold.ds_{kind}_samples_v1"
        expected = plan_doc["inputs"][origin]
        signature = signatures["table_receipts"][table]
        if signature["snapshot_id"] != plan_doc["table_snapshots"][table]:
            raise ValueError("fingerprint and payload versions differ")
        digest = sha256()
        count = 0
        with gzip.open(stage / f"{table}.tsv.gz", "rb") as source:
            for line in source:
                digest.update(line)
                count += 1
                ident, *keys = columns(line)
                cohort, _ = assigned[ident]
                if cohort == "excluded":
                    continue
                for key, lookup in zip(keys, linked):
                    if key is not None and lookup.setdefault(key, cohort) != cohort:
                        raise ValueError("a contamination signature crosses retained cohorts")
        if count != expected["rows"] or digest.hexdigest() != expected["sha256_uncompressed"]:
            raise ValueError("metadata scan differs from its pinned projection")
        for ident, payload in pairs(stage / f"{table}.payload.tsv.gz",
                                    signature["uncompressed_sha256"], signature["rows"]):
            if ident in scanned:
                raise ValueError("duplicate source ID in payload scan")
            scanned.add(ident)
            cohort, group = assigned[ident]
            if (cohort == "train") != (origin == "train"):
                raise ValueError("payload source disagrees with candidate cohort origin")
            if cohort == "excluded":
                continue
            previous_cohort, previous_id, previous_group = winners.setdefault(payload, (cohort, ident, group))
            if previous_cohort != cohort or previous_group != group:
                raise ValueError("exact model-visible payload crosses retained components")
            if ident < previous_id:
                winners[payload] = (cohort, ident, group)
    if scanned != assigned.keys():
        raise ValueError("payload scan and candidate memberships differ")

    kept = {ident for cohort, ident, group in winners.values()}
    kept_counts = dict.fromkeys(COHORTS, 0)
    duplicates = dict.fromkeys(COHORTS, 0)
    content = {cohort: sha256() for cohort in COHORTS}
    with packets(destination) as outputs:
        for ident in sorted(assigned):
            cohort, group = assigned[ident]
            if ident not in kept and cohort != "excluded":
                duplicates[cohort] += 1
                continue
            packet = ident.hex().encode("ascii") + b"\t" + group.hex().encode("ascii") + b"\n"
            outputs[cohort].write(packet)
            kept_counts[cohort] += 1
            content[cohort].update(packet)
    return {
        "kind": "production_v2_gold_deduplicated_candidate_membership",
        "is_deployment_result": False, "is_final_benchmark_export": False,
        "table_snapshots": plan_doc["table_snapshots"],
        "retained_signature_overlap": {"trace": 0, "session": 0, "first_prompt": 0,
                                       "first_prompt_template_proxy": 0, "exact_payload": 0},
        "payload_duplicates_removed_per_retained_cohort": duplicates,
        "cohort_rows": kept_counts,
        "cohort_sha256_uncompressed": {name: digest.hexdigest() for name, digest in content.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("payload_manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("a new private output directory is required")
    signatures = json.loads(args.payload_manifest.read_text(encoding="utf-8"))
    with TemporaryDirectory(prefix="gold-payload-", dir=args.output.parent) as tmp:
        working = Path(tmp)
        record = audit_and_dedup(args.stage, args.stage / "candidate-cohorts", signatures, working)
        record["dedup_program_sha256"] = sha256(Path(__file__).read_bytes()).hexdigest()
        (working / "manifest.json").write_text(json.dumps(record, sort_keys=True, indent=2) + "\n")
        working.rename(args.output)
    print(json.dumps(record, sort_keys=True))


if __name__ == "__main__":
    main()
