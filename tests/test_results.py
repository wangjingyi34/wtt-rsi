import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from check_results import SCHEMAS, check_file


class DeploymentResultsTest(unittest.TestCase):
    def test_pinned_deployment_required_for_filled_rows(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            root.joinpath("results").mkdir()
            path = root / "results" / "E1_scoring.csv"
            header, arms = SCHEMAS[path.name]
            rows = [[arm, "", "", "", "", "", ""] for arm in arms]
            rows[0][1], rows[0][-1] = "0.5", "run1"

            def write_rows():
                with path.open("w", newline="", encoding="utf-8") as stream:
                    csv.writer(stream).writerows([header, *rows])

            write_rows()
            self.assertFalse(check_file(path)[0])
            evidence = root / "evidence"
            evidence.joinpath("manifests").mkdir(parents=True)
            artifact = evidence / "scores.jsonl"
            artifact.write_bytes(b"{}\n")
            manifest = {
                "format": "dlrsi.manifest/v2", "kind": "synthetic", "experiment": "E1",
                "manifest_id": "run1", "snapshot_id": "snap", "tree_version": "T0",
                "params_sha256": "a" * 64, "git_commit": "b" * 40,
                "artifacts": {"scores.jsonl": hashlib.sha256(artifact.read_bytes()).hexdigest()},
            }
            manifest_path = evidence / "manifests" / "run1.json"
            manifest_path.write_text(json.dumps(manifest))
            self.assertFalse(check_file(path)[0])
            manifest["kind"] = "deployment"
            manifest_path.write_text(json.dumps(manifest))
            self.assertTrue(check_file(path)[0])
            rows[0][1] = "NaN"
            write_rows()
            self.assertFalse(check_file(path)[0])
            rows[0][1] = "0.5"
            write_rows()
            artifact.write_text("tampered")
            self.assertFalse(check_file(path)[0])
