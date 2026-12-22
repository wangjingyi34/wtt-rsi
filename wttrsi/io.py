"""Serialisation and the DL-RSI manifest: tree spec + frozen split records."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from .tree import Tree

TREE_FORMAT = "dlrsi.tree/v1"
MANIFEST_FORMAT = "dlrsi.manifest/v1"


def to_dict(tree: Tree) -> dict:
    """Nested JSON-serialisable spec of a tree (nodes carry their children)."""
    def node(v: str) -> dict:
        n = tree.nodes[v]
        return {
            "id": v,
            "kind": n.kind,
            "weight": n.weight,
            "critical": n.critical,
            "crit": n.crit,
            "entities": list(n.entities),
            "children": [node(c) for c in tree.kids[v]],
        }

    return {
        "format": TREE_FORMAT,
        "roots": [node(r) for r in tree.roots()],
        "meta": {
            "nodes": len(tree.nodes),
            "leaves": len(tree.leaves()),
            "levels": tree.levels(),
        },
    }


def from_dict(d: dict) -> Tree:
    if d.get("format") != TREE_FORMAT:
        raise ValueError(f"unsupported tree format {d.get('format')!r}")
    t = Tree()

    def walk(spec: dict, parent: Optional[str]) -> None:
        t.add(
            spec["id"],
            spec["kind"],
            parent,
            spec.get("weight", 1.0),
            critical=spec.get("critical", False),
            crit=spec.get("crit", ""),
            entities=spec.get("entities", []),
        )
        for child in spec.get("children", []):
            walk(child, spec["id"])

    for r in d["roots"]:
        walk(r, None)
    return t


def save(tree: Tree, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(to_dict(tree), fh, indent=1, sort_keys=True)


def load(path: str) -> Tree:
    with open(path, encoding="utf-8") as fh:
        return from_dict(json.load(fh))


def tree_sha256(tree: Tree) -> str:
    payload = json.dumps(to_dict(tree), sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


@dataclass
class Manifest:
    """The four fields every reported number is pinned to."""

    snapshot_id: str
    tree_version: str
    params_sha256: str
    git_commit: str
    extra: Dict[str, object] = field(default_factory=dict)

    REQUIRED = ("snapshot_id", "tree_version", "params_sha256", "git_commit")

    def to_dict(self) -> dict:
        return {
            "format": MANIFEST_FORMAT,
            **{k: getattr(self, k) for k in self.REQUIRED},
            **({"extra": self.extra} if self.extra else {}),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Manifest":
        missing = [k for k in cls.REQUIRED if not d.get(k)]
        if missing:
            raise ValueError(f"manifest is missing {missing}")
        return cls(
            snapshot_id=d["snapshot_id"],
            tree_version=d["tree_version"],
            params_sha256=d["params_sha256"],
            git_commit=d["git_commit"],
            extra=d.get("extra", {}) or {},
        )


def parse_split(payload: bytes, source: str) -> List[dict]:
    """Parse a JSONL split and preserve row order."""
    records = []
    for lineno, line in enumerate(payload.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError as err:
            raise ValueError(f"{source}:{lineno}: invalid JSON") from err
        if not isinstance(row, dict):
            raise ValueError(f"{source}:{lineno}: expected a JSON object")
        records.append(row)
    return records


def load_split(path: str | Path, *, sha256: str | None = None) -> List[dict]:
    """Load a frozen split: one JSON object per line.

    Each record is ``{"id", "type": "S"|"J"|"C", "leaves": [...], ...}``; the
    optional ``label`` carries the held-out outcome. When a digest is supplied,
    the bytes parsed are the same bytes that were verified.
    """
    payload = Path(path).read_bytes()
    if sha256 is not None and hashlib.sha256(payload).hexdigest() != sha256:
        raise ValueError(f"{path}: SHA-256 mismatch")
    return parse_split(payload, str(path))
