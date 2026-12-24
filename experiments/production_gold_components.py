"""Plan disjoint Gold cohorts from private, versioned fingerprint projections."""

from __future__ import annotations

import argparse
from array import array
from contextlib import ExitStack, contextmanager
import gzip
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory


COHORTS = ("train", "calibration_candidate", "test_candidate", "excluded")


def columns(line):
    parts = line.rstrip(b"\n").split(b"\t")
    if len(parts) != 5:
        raise ValueError("expected five projected fingerprint columns")
    decoded = tuple(None if value == b"-" else bytes.fromhex(value.decode("ascii")) for value in parts)
    for i, value in enumerate(decoded):
        if value is None and i == 2:
            continue
        if value is None or len(value) != 32:
            raise ValueError("missing or malformed required fingerprint")
    return decoded


def component(index, roots):
    while roots[index] != index:
        roots[index] = roots[roots[index]]
        index = roots[index]
    return index


@contextmanager
def packets(directory):
    with ExitStack() as stack:
        outputs = {}
        for cohort in COHORTS:
            out = stack.enter_context((directory / f"{cohort}.tsv.gz").open("xb"))
            compressed = stack.enter_context(gzip.GzipFile(fileobj=out, filename="", mode="wb", mtime=0))
            outputs[cohort] = compressed
        yield outputs


def build(train, holdout, target, expected):
    ids = []
    digests = set()
    links = [{}, {}, {}, {}]
    roots = array("I")
    sizes = array("I")
    inputs = {}
    for origin, source in (("train", train), ("holdout", holdout)):
        digest = sha256()
        rows = 0
        with gzip.open(source, "rb") as stream:
            for line in stream:
                digest.update(line)
                ident, *keys = columns(line)
                if ident in digests:
                    raise ValueError("duplicate identifiers in pinned projection")
                digests.add(ident)
                index = len(ids)
                ids.append(ident)
                roots.append(index)
                sizes.append(1)
                for key, lookup in zip(keys, links):
                    if key is None:
                        continue
                    left = component(index, roots)
                    right = component(lookup.setdefault(key, index), roots)
                    if left == right:
                        continue
                    if sizes[left] < sizes[right]:
                        left, right = right, left
                    roots[right] = left
                    sizes[left] += sizes[right]
                rows += 1
        inputs[origin] = {"rows": rows, "sha256_uncompressed": digest.hexdigest()}
        if inputs[origin] != expected[origin]:
            raise ValueError(f"{origin} source fingerprint manifest verification failed")
    del digests, links, sizes
    train_rows = inputs["train"]["rows"]
    representatives = {}
    has_train = set()
    for i, ident in enumerate(ids):
        group = component(i, roots)
        representatives[group] = min(ident, representatives.get(group, ident))
        if i < train_rows:
            has_train.add(group)
    groups = {}
    for group, ident in representatives.items():
        bucket = int.from_bytes(sha256(b"wtt-production-v2-gold-groups:" + ident).digest()[:8], "big")
        groups[group] = "calibration_candidate" if bucket % 5 == 0 else "test_candidate"

    tallies = {cohort: {"rows": 0, "component_ids": set(), "digest": sha256()} for cohort in COHORTS}
    with packets(target) as outputs:
        for index, ident in enumerate(ids):
            group = component(index, roots)
            if index < train_rows:
                cohort = "train"
            elif group in has_train:
                cohort = "excluded"
            else:
                cohort = groups[group]
            packet = ident.hex().encode("ascii") + b"\t" + representatives[group].hex().encode("ascii") + b"\n"
            outputs[cohort].write(packet)
            tally = tallies[cohort]
            tally["rows"] += 1
            tally["component_ids"].add(group)
            tally["digest"].update(packet)
    emitted = set()
    for cohort in COHORTS[:-1]:
        if emitted & tallies[cohort]["component_ids"]:
            raise AssertionError("a retained component appears in multiple cohorts")
        emitted.update(tallies[cohort]["component_ids"])
    return {
        "kind": "production_v2_gold_fingerprint_holdout_plan",
        "is_deployment_result": False, "is_final_benchmark_export": False,
        "inputs": inputs, "components_total": len(representatives),
        "groups_across_retained_cohorts": 0,
        "split_fingerprints": {
            cohort: {
                "rows": tally["rows"], "components": len(tally["component_ids"]),
                "sha256_uncompressed": tally["digest"].hexdigest(),
            } for cohort, tally in tallies.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("holdout", type=Path)
    parser.add_argument("fingerprint_manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("a new private output directory is required")
    stage = json.loads(args.fingerprint_manifest.read_text(encoding="utf-8"))["table_receipts"]
    expected = {}
    for key, table in (("train", "gold.ds_train_samples_v1"), ("holdout", "gold.ds_test_samples_v1")):
        expected[key] = {"rows": stage[table]["rows"], "sha256_uncompressed": stage[table]["uncompressed_sha256"]}
    with TemporaryDirectory(prefix="gold-fingerprint-", dir=args.output.parent) as temporary:
        working = Path(temporary)
        result = build(args.train, args.holdout, working, expected)
        result["table_snapshots"] = {table: row["snapshot_id"] for table, row in stage.items()}
        result["planner_sha256"] = sha256(Path(__file__).read_bytes()).hexdigest()
        with (working / "manifest.json").open("x", encoding="utf-8") as out:
            json.dump(result, out, sort_keys=True, indent=2)
            out.write("\n")
        working.rename(args.output)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
