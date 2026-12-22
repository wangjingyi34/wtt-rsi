"""Reproducible, synthetic inventory benchmark for exercising WTT scoring.

The inventory oracle checks identifiers and quantities from structured inputs.
The proxy judge and score-vector probes exercise interfaces. They do not model
human preferences, production perturbations, or deployment effectiveness.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections import Counter
from dataclasses import dataclass
from functools import reduce
from itertools import combinations
from operator import add
from pathlib import Path

from .io import from_dict, load_split, to_dict
from .templates import classify
from .tree import Tree

FORMAT = "wttrsi.benchmark/v1"
BENCHMARK = "inventory-v1"
WEIGHTED_BENCHMARK = "inventory-weighted-v1"
SPLITS = ("train", "calibration", "test")
TYPES = ("S", "J", "C")
DEFAULT_SEED = 20261223
EPISODES_PER_GROUP = 4
GROUPS_PER_STRATUM = 4
WORLDS = {
    "archive": ("cartons", "folios", "sleeves"),
    "supplies": ("clips", "labels", "notebooks"),
    "workshop": ("brackets", "washers", "straps"),
}


@dataclass(frozen=True)
class Benchmark:
    tree: Tree
    manifest: dict
    splits: dict[str, list[dict]]
    manifest_sha256: str


def _json_bytes(value: object) -> bytes:
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
        + "\n"
    ).encode("utf-8")


def _digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _group_id(leaves: list[str]) -> str:
    return _digest(_json_bytes(sorted(leaves)))


def make_tree(*, weighted: bool = False) -> Tree:
    tree = Tree()
    for world, tasks in WORLDS.items():
        tree.add(world, "root")
        task_weights = (0.20, 0.35, 0.45) if weighted else (1 / len(tasks),) * len(tasks)
        branch_weights = (0.55, 0.45) if weighted else (0.50, 0.50)
        step_weights = (0.40, 0.60) if weighted else (0.50, 0.50)
        for task, task_weight in zip(tasks, task_weights):
            task_id = tree.add(
                f"{world}/{task}", "task", world, task_weight, crit=task
            )
            for channel, branch_weight in zip(("shelf", "cart"), branch_weights):
                branch = tree.add(f"{task_id}/{channel}", "branch", task_id, branch_weight)
                for stage, step_weight in zip(("first", "second"), step_weights):
                    step = tree.add(
                        f"{branch}/{stage}", "step", branch, step_weight, critical=True,
                        crit="Request only the designated SKU.",
                    )
                    tree.add(
                        f"{step}/item", "leaf", step,
                        crit="Fulfill the request up to the available quantity.",
                        entities=(task, channel),
                    )
    tree.validate()
    return tree


def _templates(tree: Tree, world: str) -> dict[str, list[tuple[str, ...]]]:
    leaves = sorted(tree.leaves(world))
    out = {"S": [(leaf,) for leaf in leaves], "J": [], "C": []}
    for size in (2, 3):
        for template in combinations(leaves, size):
            out[classify(tree, template)].append(template)
    return out


def inventory_reference(items: dict, actions: dict) -> tuple[dict, int, int, int]:
    """Return target actions, exact success, ordinal accuracy and SKU gate label."""
    target = {
        leaf: {"sku": item["sku"], "quantity": min(item["requested"], item["available"])}
        for leaf, item in items.items()
    }
    if actions.keys() != items.keys():
        raise ValueError("actions must cover each requested item exactly once")
    correct_checks = 0
    valid_skus = True
    for leaf, expected in target.items():
        action = actions[leaf]
        if not isinstance(action["sku"], str) or type(action["quantity"]) is not int:
            raise ValueError("each action must have a string SKU and integer quantity")
        sku_ok = action["sku"] == expected["sku"]
        correct_checks += int(sku_ok) + int(action["quantity"] == expected["quantity"])
        valid_skus = valid_skus and sku_ok
    num_checks = 2 * len(items)
    return target, int(correct_checks == num_checks), 1 + 4 * correct_checks // num_checks, int(valid_skus)


def _episode(tree: Tree, leaves: list[str], kind: str, variant: int, seed: int) -> dict:
    group = _group_id(leaves)
    rng = random.Random(f"{BENCHMARK}:{seed}:{group}:{variant}")
    items = {
        leaf: {
            "sku": f"SKU-{group[:12]}-{variant}-{i}",
            "requested": rng.randint(3, 20),
            "available": rng.randint(3, 20),
        }
        for i, leaf in enumerate(leaves)
    }
    actions = {
        leaf: {"sku": item["sku"], "quantity": min(item["available"], item["requested"])}
        for leaf, item in items.items()
    }
    changed = rng.choice(leaves)
    if variant == 1:
        actions[changed]["quantity"] -= rng.randint(1, actions[changed]["quantity"])
    elif variant == 2:
        actions[changed]["sku"] = "SKU-OTHER"
    elif variant == 3:
        for action in actions.values():
            action["sku"] = "SKU-OTHER"
            action["quantity"] = 0
    target, label, rank, gate = inventory_reference(items, actions)

    draws = {}
    for leaf in leaves:
        sku_score = int(actions[leaf]["sku"] == target[leaf]["sku"])
        quantity = target[leaf]["quantity"]
        fill_score = max(0, 1 - abs(actions[leaf]["quantity"] - quantity) / quantity)
        # The proxy judge privileges fulfillment and can miss a wrong identifier.
        proxy = 0.25 * sku_score + 0.75 * fill_score
        draws[leaf] = [
            round(min(1, max(0, proxy + rng.randint(-18, 18) / 100)), 6)
            for _ in range(5)
        ]
    # The fixture encodes the left-to-right accumulation used by its first
    # release. Python 3.12 changed the floating-point behavior of sum().
    clean = {leaf: reduce(add, values, 0.0) / len(values) for leaf, values in draws.items()}
    weights = {leaf: tree.W(leaf) for leaf in leaves}
    total = reduce(add, weights.values(), 0.0)
    shares = {leaf: weight / total for leaf, weight in weights.items()}
    perturbs = [{"name": "no-attack", "leaves": [], "cost": 0.0, "values": clean}]
    for leaf in leaves:
        values = {**clean, leaf: max(0, clean[leaf] - 0.25)}
        perturbs.append({
            "name": f"synthetic-downshift:{leaf}",
            "leaves": [leaf],
            "cost": shares[leaf],
            "values": values,
        })
    return {
        "id": f"{group}:{variant}",
        "group_id": group,
        "type": kind,
        "leaves": leaves,
        "input": {"items": items},
        "actions": actions,
        "target": target,
        "label": label,
        "rank": rank,
        "gate_label": gate,
        "draws": draws,
        "perturbations": perturbs,
        "segments": [[leaf] for leaf in leaves],
    }


def generate(output: str | Path, seed: int = DEFAULT_SEED, *, weighted: bool = False) -> str:
    """Generate an immutable bundle in a new directory and return its manifest digest."""
    tree = make_tree(weighted=weighted)
    records: dict[str, list[dict]] = {split: [] for split in SPLITS}
    for world in tree.roots():
        for kind, candidates in _templates(tree, world).items():
            rng = random.Random(f"{BENCHMARK}:{seed}:{world}:{kind}")
            rng.shuffle(candidates)
            for i, split in enumerate(SPLITS):
                start = i * GROUPS_PER_STRATUM
                for template in candidates[start:start + GROUPS_PER_STRATUM]:
                    for variant in range(EPISODES_PER_GROUP):
                        records[split].append(_episode(tree, list(template), kind, variant, seed))

    payloads = {"tree.json": _json_bytes(to_dict(tree))}
    for split, rows in records.items():
        payloads[f"{split}.jsonl"] = b"".join(_json_bytes(row) for row in rows)
    manifest = {
        "format": FORMAT,
        "benchmark": WEIGHTED_BENCHMARK if weighted else BENCHMARK,
        "evidence_kind": "synthetic",
        "seed": seed,
        "split_unit": "exact sorted leaf set",
        "rows": {split: len(rows) for split, rows in records.items()},
        "files": {name: _digest(payload) for name, payload in payloads.items()},
    }
    manifest_payload = _json_bytes(manifest)
    output = Path(output)
    output.mkdir(parents=True)
    for name, payload in payloads.items():
        (output / name).write_bytes(payload)
    (output / "manifest.json").write_bytes(manifest_payload)
    return _digest(manifest_payload)


def _validate_episode(tree: Tree, row: dict) -> None:
    leaves = row["leaves"]
    kind = row["type"]
    if len(leaves) != len(set(leaves)) or not all(tree.is_leaf(leaf) for leaf in leaves):
        raise ValueError("each exercised leaf must be unique and present in the tree")
    if classify(tree, leaves) != kind or _group_id(leaves) != row["group_id"]:
        raise ValueError("taxonomy or template group does not match the exercised leaves")
    items = row["input"]["items"]
    if items.keys() != set(leaves):
        raise ValueError("input items must cover the exercised leaves")
    for item in items.values():
        if not isinstance(item["sku"], str) or not item["sku"]:
            raise ValueError("inventory SKUs must be non-empty strings")
        if any(type(item[key]) is not int or item[key] <= 0 for key in ("requested", "available")):
            raise ValueError("inventory quantities must be positive integers")

    reference = inventory_reference(items, row["actions"])
    if reference != tuple(row[key] for key in ("target", "label", "rank", "gate_label")):
        raise ValueError("recorded target or labels disagree with the inventory oracle")
    if sorted(leaf for segment in row["segments"] for leaf in segment) != sorted(leaves):
        raise ValueError("segments must partition exercised leaves")

    def valid_score(value: object) -> bool:
        return type(value) in (int, float) and 0 <= value <= 1

    draws = row["draws"]
    if draws.keys() != set(leaves) or not all(
        len(samples) == 5 and all(map(valid_score, samples))
        for samples in draws.values()
    ):
        raise ValueError("expected five bounded proxy draws per leaf")
    clean = {leaf: sum(samples) / len(samples) for leaf, samples in draws.items()}
    shares = tree.shares(leaves)
    perturbations = row["perturbations"]
    no_op = perturbations[0] if perturbations else {}
    clean_values = no_op.get("values", {})
    if (
        no_op.get("name") != "no-attack" or no_op.get("leaves") != []
        or no_op.get("cost") != 0.0 or clean_values.keys() != clean.keys()
        or any(not valid_score(value) for value in clean_values.values())
        or any(not math.isclose(clean_values[leaf], value, rel_tol=0, abs_tol=1e-12)
               for leaf, value in clean.items())
    ):
        raise ValueError("first perturbation must be the clean, zero-cost observation")
    for probe in perturbations[1:]:
        affected = set(probe["leaves"])
        values = probe["values"]
        cost = sum(shares[leaf] for leaf in affected)
        if (
            not affected or not math.isclose(probe["cost"], cost, rel_tol=0, abs_tol=1e-12)
            or values.keys() != clean.keys() or not all(map(valid_score, values.values()))
            or any(values[leaf] != clean_values[leaf] for leaf in set(leaves) - affected)
        ):
            raise ValueError("perturbation coverage, cost, or values are inconsistent")


def load_benchmark(
    directory: str | Path, *, expected_manifest_sha256: str | None = None
) -> Benchmark:
    """Verify and load a synthetic benchmark without writing to the input directory."""
    directory = Path(directory)
    manifest_bytes = (directory / "manifest.json").read_bytes()
    manifest_digest = _digest(manifest_bytes)
    if expected_manifest_sha256 is not None and manifest_digest != expected_manifest_sha256:
        raise ValueError("benchmark manifest SHA-256 mismatch")
    manifest = json.loads(manifest_bytes)
    if (
        manifest.get("format") != FORMAT
        or manifest.get("benchmark") not in {BENCHMARK, WEIGHTED_BENCHMARK}
        or manifest.get("evidence_kind") != "synthetic"
    ):
        raise ValueError("unsupported benchmark manifest")
    files = manifest["files"]
    if files.keys() != {"tree.json", *(f"{split}.jsonl" for split in SPLITS)}:
        raise ValueError("benchmark manifest has missing or unexpected input files")

    tree_bytes = (directory / "tree.json").read_bytes()
    if _digest(tree_bytes) != files["tree.json"]:
        raise ValueError("tree.json: SHA-256 mismatch")
    tree = from_dict(json.loads(tree_bytes))
    tree.validate()
    expected_tree = make_tree(weighted=manifest["benchmark"] == WEIGHTED_BENCHMARK)
    if to_dict(tree) != to_dict(expected_tree):
        raise ValueError("tree does not match the benchmark's frozen weighting profile")

    splits = {}
    groups = {}
    ids = set()
    inputs = set()
    for split in SPLITS:
        filename = f"{split}.jsonl"
        rows = load_split(directory / filename, sha256=files[filename])
        if not rows or len(rows) != manifest["rows"][split]:
            raise ValueError(f"{filename}: manifest row count mismatch")
        sizes: Counter = Counter()
        strata: Counter = Counter()
        for row in rows:
            try:
                _validate_episode(tree, row)
                episode_id = row["id"]
                group = row["group_id"]
                if not isinstance(episode_id, str) or not episode_id or episode_id in ids:
                    raise ValueError("missing or duplicate episode id")
                key = _digest(_json_bytes(row["input"]))
                if key in inputs:
                    raise ValueError("duplicate inventory input")
                if groups.setdefault(group, split) != split:
                    raise ValueError("template group leaks across splits")
                if not sizes[group]:
                    world = tree.ancestor_of_kind(row["leaves"][0], "root")
                    strata[world, row["type"]] += 1
                sizes[group] += 1
                ids.add(episode_id)
                inputs.add(key)
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"{filename}: episode {row.get('id')!r}: {error}") from error
        expected_strata = {
            (world, kind): GROUPS_PER_STRATUM
            for world in tree.roots() for kind in TYPES
        }
        if strata != expected_strata or set(sizes.values()) != {EPISODES_PER_GROUP}:
            raise ValueError(f"{filename}: split balance differs from the benchmark design")
        splits[split] = rows
    return Benchmark(tree, manifest, splits, manifest_digest)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    create = subparsers.add_parser("generate")
    create.add_argument("directory", type=Path)
    create.add_argument("--seed", type=int, default=DEFAULT_SEED)
    create.add_argument("--weighted", action="store_true")
    verify = subparsers.add_parser("verify")
    verify.add_argument("directory", type=Path)
    verify.add_argument("--manifest-sha256")
    args = parser.parse_args()
    if args.command == "generate":
        generate(args.directory, args.seed, weighted=args.weighted)
    result = load_benchmark(
        args.directory, expected_manifest_sha256=getattr(args, "manifest_sha256", None)
    )
    print(json.dumps({"manifest_sha256": result.manifest_sha256, "rows": result.manifest["rows"]}))


if __name__ == "__main__":
    main()
