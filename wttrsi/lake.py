"""Read-only helpers for separately authorized Iceberg data and frozen exports.

Use a Trino connection whose server-side role is approved for the table. The
helpers neither establish credentials nor replace lake authorization. A capture
date or a source-lineage column cannot stand in for each target table's Iceberg
snapshot ID.
"""

from __future__ import annotations

import hashlib
import json
import re
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from .io import load_split

TABLES = frozenset({
    "gold.ds_train_samples_v1",
    "gold.ds_test_samples_v1",
    "eval.ds_eval_cases_v1",
    "eval.ds_judge_scores_v1",
    "ops.ds_run_facts_v1",
    "ops.ds_run_metrics_v1",
    "ops.ds_feedback_cases_v1",
})
EXPORT_FORMAT = "wttrsi.authorized-export/v1"
EXPORT_SPLITS = ("train", "calibration", "test")
SHA256 = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class TableSnapshot:
    table: str
    snapshot_id: int
    catalog: str = "iceberg"

    def __post_init__(self) -> None:
        if self.table not in TABLES:
            raise ValueError(f"unrecognized benchmark table {self.table!r}")
        if type(self.snapshot_id) is not int or not 0 < self.snapshot_id < 2**63:
            raise ValueError("an explicit positive Iceberg BIGINT snapshot ID is required")
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", self.catalog) is None:
            raise ValueError("expected an unqualified Trino catalog identifier")


def count_snapshot_rows(connection, snapshot: TableSnapshot) -> int:
    """Count rows at an explicit version using the caller's authorized connection."""
    schema, table = snapshot.table.split(".")
    statement = (
        f'SELECT count(*) FROM "{snapshot.catalog}"."{schema}"."{table}" '
        f"FOR VERSION AS OF {snapshot.snapshot_id}"
    )
    with closing(connection.cursor()) as cursor:
        cursor.execute(statement)
        row = cursor.fetchone()
    if row is None or type(row[0]) is not int or row[0] < 0:
        raise ValueError("Trino returned an invalid snapshot count")
    return row[0]


@dataclass(frozen=True)
class AuthorizedExport:
    snapshot_label: str
    snapshots: tuple[TableSnapshot, ...]
    splits: dict[str, list[dict]]
    manifest_sha256: str


def load_authorized_export(directory: str | Path, *, manifest_sha256: str) -> AuthorizedExport:
    """Verify a locally staged private export against an independently pinned digest.

    The export must use disjoint group assignments and supply stable identifier
    and prompt-digest fields. This verifies exact overlap and file identity.
    Independent human-label provenance and near-duplicate screening are upstream
    study requirements.
    """
    directory = Path(directory)
    manifest_bytes = (directory / "manifest.json").read_bytes()
    if hashlib.sha256(manifest_bytes).hexdigest() != manifest_sha256:
        raise ValueError("authorized export manifest SHA-256 mismatch")
    manifest = json.loads(manifest_bytes)
    if manifest.get("format") != EXPORT_FORMAT:
        raise ValueError("unsupported authorized export manifest")
    snapshot_label = manifest.get("snapshot_label")
    if not isinstance(snapshot_label, str) or not snapshot_label.strip():
        raise ValueError("missing snapshot label")

    source_versions = manifest["table_snapshots"]
    if source_versions.keys() != TABLES:
        raise ValueError("expected one explicit Iceberg version for each benchmark table")
    catalog = manifest.get("catalog", "iceberg")
    snapshots = tuple(
        TableSnapshot(table, snapshot, catalog)
        for table, snapshot in sorted(source_versions.items())
    )
    split_files = manifest["split_sha256"]
    if split_files.keys() != set(EXPORT_SPLITS):
        raise ValueError("missing or unexpected private export splits")

    splits = {}
    groups = {}
    prompts = {}
    ids = set()
    for split in EXPORT_SPLITS:
        digest = split_files[split]
        if not isinstance(digest, str) or not SHA256.fullmatch(digest):
            raise ValueError(f"{split}: invalid split digest")
        rows = load_split(directory / f"{split}.jsonl", sha256=digest)
        if not rows:
            raise ValueError(f"{split}: empty private export split")
        for row in rows:
            row_id, group, prompt = (row.get(key) for key in ("id", "group_id", "prompt_sha256"))
            if not isinstance(row_id, str) or not row_id or row_id in ids:
                raise ValueError(f"{split}: missing or duplicate record id")
            if not isinstance(group, str) or not group:
                raise ValueError(f"{split}: missing group id")
            if not isinstance(prompt, str) or not SHA256.fullmatch(prompt):
                raise ValueError(f"{split}: missing or invalid normalized prompt digest")
            if groups.setdefault(group, split) != split or prompts.setdefault(prompt, split) != split:
                raise ValueError(f"{split}: group or prompt digest leaks across splits")
            ids.add(row_id)
        splits[split] = rows
    return AuthorizedExport(snapshot_label, snapshots, splits, manifest_sha256)
