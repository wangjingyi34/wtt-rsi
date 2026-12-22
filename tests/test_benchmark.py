import hashlib
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from wttrsi.benchmark import generate, inventory_reference, load_benchmark


FIXTURES = Path(__file__).resolve().parents[1] / "benchmark"


class TestInventoryBenchmark(unittest.TestCase):
    def test_release_fixture_reproduces_byte_for_byte(self):
        fixture = FIXTURES / "inventory-v1"
        with tempfile.TemporaryDirectory() as work:
            fresh = Path(work) / "generated"
            digest = generate(fresh)
            loaded = load_benchmark(fresh, expected_manifest_sha256=digest)
            self.assertEqual(loaded.manifest["rows"], {"train": 144, "calibration": 144, "test": 144})
            for path in fixture.iterdir():
                self.assertEqual(path.read_bytes(), (fresh / path.name).read_bytes())
            with self.assertRaises(FileExistsError):
                generate(fresh)

    def test_weighted_profile_is_paired_and_changes_shares(self):
        uniform = load_benchmark(FIXTURES / "inventory-v1")
        weighted = load_benchmark(FIXTURES / "inventory-weighted-v1")
        changed = False
        for split in uniform.splits:
            self.assertEqual(len(uniform.splits[split]), len(weighted.splits[split]))
            for original, reweighted in zip(uniform.splits[split], weighted.splits[split]):
                for key in original.keys() - {"perturbations"}:
                    self.assertEqual(original[key], reweighted[key])
                leaves = original["leaves"]
                original_shares = uniform.tree.shares(leaves)
                weighted_shares = weighted.tree.shares(leaves)
                changed |= any(abs(original_shares[leaf] - weighted_shares[leaf]) > 0.01 for leaf in leaves)
        self.assertTrue(changed)

    def test_manifest_and_split_tampering_detected(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work) / "generated"
            generate(root)
            with self.assertRaisesRegex(ValueError, "manifest SHA-256 mismatch"):
                load_benchmark(root, expected_manifest_sha256="a" * 64)
            with (root / "test.jsonl").open("ab") as stream:
                stream.write(b"\n")
            with self.assertRaisesRegex(ValueError, "test.jsonl: SHA-256 mismatch"):
                load_benchmark(root)

    def test_verify_accepts_compensated_float_sums(self):
        # Python 3.12 switched sum() on floats to a more accurate algorithm.
        with patch("wttrsi.benchmark.sum", math.fsum, create=True):
            result = load_benchmark(FIXTURES / "inventory-weighted-v1")
        self.assertEqual(len(result.splits["test"]), 144)

    def test_cross_split_group_detected_even_with_updated_file_hash(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work) / "generated"
            generate(root)
            example = json.loads((root / "train.jsonl").read_text().splitlines()[0])
            example["id"] = "distinct-episode"
            leaf = example["leaves"][0]
            example["input"]["items"][leaf]["available"] += 1
            example["input"]["items"][leaf]["sku"] = "SKU-CHANGED"
            target, label, rank, gate = inventory_reference(example["input"]["items"], example["actions"])
            example.update(target=target, label=label, rank=rank, gate_label=gate)
            test_lines = (root / "test.jsonl").read_text().splitlines()
            test_lines[0] = json.dumps(example)
            payload = ("\n".join(test_lines) + "\n").encode()
            (root / "test.jsonl").write_bytes(payload)
            manifest = json.loads((root / "manifest.json").read_bytes())
            manifest["files"]["test.jsonl"] = hashlib.sha256(payload).hexdigest()
            (root / "manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "template group leaks across splits"):
                load_benchmark(root)

    def test_quantity_and_identity_fail_independently(self):
        items = {"x": {"sku": "a", "requested": 7, "available": 4}}
        target, label, rank, gate = inventory_reference(items, {"x": {"sku": "a", "quantity": 7}})
        self.assertEqual(target, {"x": {"sku": "a", "quantity": 4}})
        self.assertEqual((label, rank, gate), (0, 3, 1))
        _, label, rank, gate = inventory_reference(items, {"x": {"sku": "b", "quantity": 4}})
        self.assertEqual((label, rank, gate), (0, 3, 0))
