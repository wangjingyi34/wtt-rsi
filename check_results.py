#!/usr/bin/env python3
"""Validate the result-slot CSVs of the paper (``../results``).

Rules (see ``results/README.md``):

* an empty cell means the slot is still pending (the paper prints an em dash);
* ``na`` means the slot is not applicable (the paper prints ``---``);
* any other cell must be a number;
* a row with at least one number must reference a deployment manifest and
  its content-addressed artifacts under the adjacent evidence directory.

Usage::

    python3 check_results.py [path/to/results]

Exit code 0 when the files satisfy the schema and the manifest rule (an
all-pending template is valid), 1 otherwise.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import sys
from itertools import product
from pathlib import Path

_HERE = Path(__file__).resolve().parent
# Works both from repository root (``./results/E1_scoring.csv``) and from the
# ``oss/`` mirror inside the paper handoff tree (``../results/E1_scoring.csv``).
DEFAULT_DIR = (_HERE / "results") if (_HERE / "results" / "E1_scoring.csv").is_file() else (_HERE.parent / "results")
E7_GRID = set(product(("1", "3", "5", "9"), ("0", "0.25", "0.5", "1.0"), ("4", "8", "per-leaf")))

SCHEMAS = {
    "E1_scoring.csv": (
        ["scorer", "tau_b", "rho", "d_adv", "ece", "credit_mae", "manifest_id"],
        ["Flat", "SC-mean", "Rubric", "PRM", "Tree-mean", "GATES (full)"],
    ),
    "E2_granularity.csv": (
        ["suite", "pass", "length", "score_var", "composition", "manifest_id"],
        ["S", "J", "C", "Composition (C given leaves)"],
    ),
    "E3_posttrain.csv": (
        ["recipe", "S_G", "C_pass", "tool_use", "GC", "H", "manifest_id"],
        [
            "SFT",
            "SFT+RL_outcome",
            "SFT+RL_flat",
            "SFT+RL_gate",
            "Full (Eq. 13)",
            "Reference (Opus 5.5)",
        ],
    ),
    "E4_rsi_rounds.csv": (
        [
            "round",
            "S_G",
            "P_t",
            "D_t",
            "M_t",
            "levels",
            "leaves",
            "q_1_minus_alpha",
            "manifest_id",
        ],
        ["0", "1", "2", "4", "6", "8", "10"],
    ),
    "E5_ablation.csv": (
        [
            "ablation",
            "delta_tau_b",
            "delta_d_adv",
            "delta_C_pass",
            "delta_S_G",
            "manifest_id",
        ],
        [
            "- expectation (mean only)",
            "- adversary (lambda=0)",
            "- path weights (uniform pi)",
            "- Shapley shaping (kappa=0)",
            "- gate (theta=0)",
            "- growth (static tree)",
            "- novelty filter",
            "- quantile rule",
        ],
    ),
    "E6_attribution.csv": (
        ["arm", "precision_at_5", "intervention_gain", "manifest_id"],
        ["top-A(e)", "random"],
    ),
    "E7_cost.csv": (
        [
            "K",
            "B",
            "m",
            "judge_calls",
            "prompt_tokens",
            "completion_tokens",
            "latency_p50_s",
            "latency_p95_s",
            "tau_b",
            "marginal_gain",
            "manifest_id",
        ],
        None,  # E7 rows use a composite key instead of one label.
    ),
}


def _is_number(s: str) -> bool:
    try:
        return math.isfinite(float(s))
    except ValueError:
        return False


def check_manifest(root: Path, identifier: str, experiment: str) -> None:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}", identifier):
        raise ValueError("invalid manifest_id")
    manifest_path = root / "manifests" / f"{identifier}.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or (
        manifest.get("format"), manifest.get("kind"), manifest.get("experiment"),
        manifest.get("manifest_id"),
    ) != ("dlrsi.manifest/v2", "deployment", experiment, identifier):
        raise ValueError("manifest must describe this deployment experiment and id")
    for field in ("snapshot_id", "tree_version"):
        if not isinstance(manifest.get(field), str) or not manifest[field].strip():
            raise ValueError(f"manifest requires {field}")
    for field, pattern in (("params_sha256", r"[a-f0-9]{64}"),
                           ("git_commit", r"(?:[a-f0-9]{40}|[a-f0-9]{64})")):
        value = manifest.get(field)
        if not isinstance(value, str) or not re.fullmatch(pattern, value) or not value.strip("0"):
            raise ValueError(f"manifest requires a real {field}")
    files = manifest.get("artifacts")
    if not isinstance(files, dict) or not files:
        raise ValueError("manifest requires artifact paths and SHA-256 hashes")
    for relative, digest in files.items():
        path = (root / relative).resolve()
        if not path.is_relative_to(root.resolve()) or not path.is_file():
            raise ValueError(f"artifact is missing or outside evidence directory: {relative!r}")
        actual = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                actual.update(chunk)
        if actual.hexdigest() != digest:
            raise ValueError(f"artifact SHA-256 mismatch: {relative!r}")


def check_file(path: Path, evidence: Path | None = None) -> tuple[bool, dict]:
    if path.name not in SCHEMAS:
        return True, {}
    header, labels = SCHEMAS[path.name]
    evidence = evidence or path.parent.parent / "evidence"
    verified = set()
    errors: list[str] = []
    stats = {"rows": 0, "filled": 0, "pending": 0, "na": 0}

    with path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    if not rows:
        return False, {"errors": [f"{path.name}: empty file"]}
    got = [c.strip() for c in rows[0]]
    if got != header:
        return False, {
            "errors": [f"{path.name}: header {got} != expected {header}"]
        }

    key_columns = header[:3] if path.name == "E7_cost.csv" else header[:1]
    metric_cols = header[len(key_columns):-1]
    seen_keys = []
    for i, raw in enumerate(rows[1:], start=2):
        if len(raw) != len(header):
            errors.append(
                f"{path.name}:{i}: {len(raw)} fields, expected {len(header)}"
            )
            continue
        row = dict(zip(header, [c.strip() for c in raw]))
        seen_keys.append(tuple(row[column] for column in key_columns))
        stats["rows"] += 1
        filled_here = False
        for col in metric_cols:
            v = row[col]
            if v == "":
                continue
            if v.lower() == "na":
                stats["na"] += 1
                continue
            if not _is_number(v):
                errors.append(f"{path.name}:{i}: column {col}: not a number: {v!r}")
            else:
                filled_here = True
        if filled_here:
            stats["filled"] += 1
            identifier = row["manifest_id"]
            if identifier not in verified:
                try:
                    check_manifest(evidence, identifier, path.stem.split("_", 1)[0])
                    verified.add(identifier)
                except (OSError, ValueError, TypeError) as exc:
                    errors.append(f"{path.name}:{i}: {exc}")
        else:
            stats["pending"] += 1

    if labels is not None and seen_keys != [(label,) for label in labels]:
        errors.append(
            f"{path.name}: rows {[key[0] for key in seen_keys]} != expected rows {labels}"
        )
    if path.name == "E7_cost.csv" and (len(seen_keys) != len(E7_GRID) or set(seen_keys) != E7_GRID):
        errors.append(f"{path.name}: expected all {len(E7_GRID)} unique registered (K,B,m) grid points")
    return (not errors), {"errors": errors, **stats}


def main(argv: list[str]) -> int:
    d = Path(argv[1]) if len(argv) > 1 else DEFAULT_DIR
    if not d.is_dir():
        print(f"not a directory: {d}", file=sys.stderr)
        return 1
    ok_all = True
    totals = {"rows": 0, "filled": 0, "pending": 0, "na": 0}
    print(f"{'file':<22}{'rows':>6}{'filled':>8}{'pending':>9}{'na':>5}")
    for name in SCHEMAS:
        p = d / name
        if not p.exists():
            print(f"{name:<22}  MISSING")
            ok_all = False
            continue
        ok, st = check_file(p)
        ok_all = ok_all and ok
        for e in st.get("errors", []):
            print("  ERROR", e)
        for k in totals:
            totals[k] += st.get(k, 0)
        print(
            f"{name:<22}{st.get('rows', 0):>6}{st.get('filled', 0):>8}"
            f"{st.get('pending', 0):>9}{st.get('na', 0):>5}"
        )
    print(
        f"{'TOTAL':<22}{totals['rows']:>6}{totals['filled']:>8}"
        f"{totals['pending']:>9}{totals['na']:>5}"
    )
    if not ok_all:
        print("RESULT: FAIL")
        return 1
    if totals["filled"] == 0:
        print("RESULT: OK (all slots pending; no deployment result has been recorded)")
    else:
        print("RESULT: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
