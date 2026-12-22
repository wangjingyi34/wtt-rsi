import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from wttrsi.lake import (
    EXPORT_FORMAT, EXPORT_SPLITS, TABLES,
    TableSnapshot, count_snapshot_rows, load_authorized_export,
)


class TestLake(unittest.TestCase):
    def test_frozen_count_uses_select_and_closes_cursor(self):
        connection = Mock()
        cursor = connection.cursor.return_value
        cursor.fetchone.return_value = (42,)
        snapshot = TableSnapshot("eval.ds_eval_cases_v1", 234567)
        self.assertEqual(count_snapshot_rows(connection, snapshot), 42)
        cursor.execute.assert_called_once_with(
            'SELECT count(*) FROM "iceberg"."eval"."ds_eval_cases_v1" FOR VERSION AS OF 234567'
        )
        cursor.close.assert_called_once()

    def test_snapshot_reference_rejects_dates_latest_alias_and_sql(self):
        for candidate in ("2026-12-06", "latest", 0, True):
            with self.subTest(candidate=candidate), self.assertRaises(ValueError):
                TableSnapshot("gold.ds_train_samples_v1", candidate)
        with self.assertRaises(ValueError):
            TableSnapshot("gold.ds_train_samples_v1", 1, 'iceberg";')
        with self.assertRaises(ValueError):
            TableSnapshot("eval.other_table", 1)

    def test_export_requires_separate_group_and_prompt_fences(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work)
            for shared_key in (None, "group_id", "prompt_sha256"):
                digests = {}
                for i, split in enumerate(EXPORT_SPLITS):
                    row = {"id": str(i), "group_id": f"group{i}", "prompt_sha256": str(i) * 64}
                    if shared_key:
                        row[shared_key] = "a" * 64
                    payload = (json.dumps(row) + "\n").encode()
                    (path / f"{split}.jsonl").write_bytes(payload)
                    digests[split] = hashlib.sha256(payload).hexdigest()
                manifest = json.dumps({
                    "format": EXPORT_FORMAT,
                    "snapshot_label": "research-capture",
                    "table_snapshots": {table: i + 1 for i, table in enumerate(sorted(TABLES))},
                    "split_sha256": digests,
                }).encode()
                (path / "manifest.json").write_bytes(manifest)
                manifest_digest = hashlib.sha256(manifest).hexdigest()
                if shared_key:
                    with self.assertRaisesRegex(ValueError, "leaks across splits"):
                        load_authorized_export(path, manifest_sha256=manifest_digest)
                else:
                    result = load_authorized_export(path, manifest_sha256=manifest_digest)
                    self.assertEqual(result.snapshot_label, "research-capture")
                    self.assertEqual(len(result.snapshots), 7)
                    self.assertEqual(set(result.splits), set(EXPORT_SPLITS))
