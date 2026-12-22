import os
import tempfile
import unittest

from wttrsi import io
from wttrsi.seed import build_seed
from wttrsi.templates import counts


class TestIO(unittest.TestCase):
    def test_tree_roundtrip(self):
        t = build_seed()
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "t0.json")
            io.save(t, p)
            t2 = io.load(p)
        self.assertEqual(io.tree_sha256(t), io.tree_sha256(t2))
        self.assertEqual(counts(t2), counts(t))
        self.assertEqual(t2.levels(), 6)
        self.assertEqual(t2.bad_weight_sums(), [])

    def test_manifest_requires_four_fields(self):
        m = io.Manifest("2026-12-06", "T0", "a" * 64, "deadbeef")
        self.assertEqual(io.Manifest.from_dict(m.to_dict()).snapshot_id, "2026-12-06")
        with self.assertRaises(ValueError):
            io.Manifest.from_dict({"snapshot_id": "2026-12-06", "tree_version": "T0"})

    def test_missing_split_is_explicit(self):
        with self.assertRaises(FileNotFoundError):
            io.load_split("/nonexistent/frozen_eval.jsonl")


if __name__ == "__main__":
    unittest.main()
