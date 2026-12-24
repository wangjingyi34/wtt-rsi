from hashlib import sha256
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from experiments.production_blind_queue import make_packets
from experiments.production_gold_components import build
from experiments.production_gold_dedup import audit_and_dedup


def fingerprint(value):
    return sha256(value.encode()).hexdigest()


class ProductionPreparationTest(unittest.TestCase):
    def test_gold_component_cross_links_are_excluded_before_assignment(self):
        def row(ident, trace, session, prompt, template):
            parts = [fingerprint(x) if x is not None else "-"
                     for x in (ident, trace, session, prompt, template)]
            return ("\t".join(parts) + "\n").encode()

        with TemporaryDirectory() as d:
            root = Path(d)
            train, test = root / "train.tsv.gz", root / "holdout.tsv.gz"
            a = row("train", "train-track", "s", "p1", "t1")
            negative = row("direct", "different-track", "s", "p2", "t2")
            transitive = row("indirect", "indirect-track", None, "p2", "t3")
            distinct = row("eligible", "eligible-track", None, "p3", "t4")
            for path, data in ((train, a), (test, negative + transitive + distinct)):
                with gzip.open(path, "wb") as out:
                    out.write(data)
            manifest = {
                "train": {"rows": 1, "sha256_uncompressed": sha256(a).hexdigest()},
                "holdout": {"rows": 3, "sha256_uncompressed": sha256(negative+transitive+distinct).hexdigest()},
            }
            output = root / "packets"
            output.mkdir()
            result = build(train, test, output, manifest)
            self.assertEqual(result["split_fingerprints"]["excluded"]["rows"], 2)
            self.assertEqual(result["split_fingerprints"]["excluded"]["components"], 1)
            self.assertEqual(result["split_fingerprints"]["train"]["rows"], 1)
            self.assertEqual(result["groups_across_retained_cohorts"], 0)

    def test_blind_packets_exclude_model_scores_and_run_metadata(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            rows = {}
            for split in ("calibration", "test"):
                rows[split] = [{"id": f'{split}/{k}', "group_id": f'{split}/{k}',
                                "prompt_sha256": fingerprint(f"{split}/{k}"),
                                "type": k, "policy": "training-target", "judge_score": 0.5,
                                "blind_payload": {"objective": "Target", "trajectory": "Tool response",
                                                  "criteria": "Evidence for the goal"}}
                               for k in ("S", "J", "C")]
            queues = make_packets(rows, root, "rubric-1", {"calibration": 3, "test": 3})
            self.assertEqual(queues["rating_rows_expected"], 18)
            memberships = []
            for rater in ("rater-1", "rater-2", "rater-3"):
                packet = [json.loads(line) for line in (root/rater/"queue.jsonl").read_text().splitlines()]
                self.assertTrue(all(set(row) == {"blind_sample_id", "rubric_version", "objective", "trajectory", "criteria"} for row in packet))
                memberships.append({row["blind_sample_id"] for row in packet})
            self.assertEqual(memberships[0], memberships[1])
            self.assertEqual(memberships[0], memberships[2])

    def test_exact_payload_dedup_retains_canonical_member(self):
        def line(*fields):
            return ("\t".join(fingerprint(x) for x in fields) + "\n").encode()

        with TemporaryDirectory() as d:
            root = Path(d)
            train = root / "gold.ds_train_samples_v1.tsv.gz"
            test = root / "gold.ds_test_samples_v1.tsv.gz"
            train_rows = [line("a","t1","s1","p1","group-a"),
                          line("b","t2","s2","p1","group-a")]
            test_rows = [line("c","t3","s3","p3","group-c")]
            stage = {"train": [(train, train_rows), ("a","b")],
                     "holdout": [(test, test_rows), ("c",)]}
            expected, payload_receipts = {}, {}
            for cohort, ((file, rows), identifiers) in stage.items():
                with gzip.open(file, "wb") as out:
                    out.writelines(rows)
                expected[cohort] = {"rows": len(rows), "sha256_uncompressed": sha256(b"".join(rows)).hexdigest()}
                table = file.name.removesuffix(".tsv.gz")
                data = b"".join(line(ident, cohort) for ident in identifiers)
                with gzip.open(root / f"{table}.payload.tsv.gz", "wb") as out:
                    out.write(data)
                payload_receipts[table] = {"snapshot_id": 123, "rows": len(rows),
                                           "uncompressed_sha256": sha256(data).hexdigest()}
            plan = root / "plan"
            plan.mkdir()
            receipt = build(train, test, plan, expected)
            receipt["table_snapshots"] = dict.fromkeys(payload_receipts,123)
            (plan / "manifest.json").write_text(json.dumps(receipt))
            dedup = root / "dedup"
            dedup.mkdir()
            final = audit_and_dedup(root, plan, {"table_receipts":payload_receipts}, dedup)
            self.assertEqual(final["payload_duplicates_removed_per_retained_cohort"]["train"],1)
            self.assertEqual(final["cohort_rows"]["train"],1)
            with gzip.open(dedup/"train.tsv.gz","rb") as rows:
                self.assertEqual(next(rows).split(b"\t")[0].decode(),min(map(fingerprint,("a","b"))))
