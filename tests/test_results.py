import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from check_results import E7_GRID, SCHEMAS, check_file


class DeploymentResultsTest(unittest.TestCase):
    def test_e7_design_settings_are_pending_and_duplicate_settings_fail(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "E7_cost.csv"
            header, _ = SCHEMAS[path.name]
            rows = [list(key) + [""] * (len(header) - len(key)) for key in sorted(E7_GRID)]
            with path.open("w", newline="", encoding="utf-8") as stream:
                csv.writer(stream).writerows([header, *rows])
            ok, stats = check_file(path)
            self.assertTrue(ok)
            self.assertEqual((stats["rows"], stats["filled"], stats["pending"]), (48, 0, 48))
            rows[-1] = rows[-2]
            with path.open("w", newline="", encoding="utf-8") as stream:
                csv.writer(stream).writerows([header, *rows])
            ok, stats = check_file(path)
            self.assertFalse(ok)
            self.assertIn("48 unique", stats["errors"][0])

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
