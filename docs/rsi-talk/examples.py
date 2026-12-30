"""Replay the teaching examples and verify selected archived values in the deck."""

import json
from collections import Counter
from itertools import product
from math import ceil, isclose
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from wttrsi.growth import Budgets, commit, ramify
from wttrsi.scorer import GATESConfig, score
from wttrsi.templates import classify
from wttrsi.tree import Tree


def check(actual, expected):
    if not isclose(actual, expected, abs_tol=1e-10):
        raise ValueError(f"Expected {expected}, received {actual}")


def inventory():
    tree = Tree()
    for args in (
        ("R", "root", None, 1), ("P", "task", "R", 0.6),
        ("Q", "task", "R", 0.4), ("A", "leaf", "P", 0.5),
        ("B", "leaf", "P", 0.5), ("C", "leaf", "Q", 1),
    ):
        tree.add(*args)
    tree.validate()
    leaves = list(dict.fromkeys(("A", "A", "C")))
    assert [classify(tree, group) for group in (["A"], ["A", "B"], leaves)] == ["S", "J", "C"]
    shares = tree.shares(leaves)
    check(shares["A"], 3 / 7)
    check(shares["C"], 4 / 7)
    check(shares["A"] * 0.6 + shares["C"] * 0.9, 27 / 35)
    check(shares["A"] * 0.4 + shares["C"] * 0.1, 8 / 35)

    def edit(candidate):
        return ramify(candidate, "B", 2, [0.25, 0.75])

    retained, accepted, _ = commit(tree, edit, Budgets(g=1, dn=1, dM=0.29))
    assert retained is tree and not accepted
    changed, accepted, _ = commit(tree, edit, Budgets(g=1, dn=1, dM=0.30))
    assert accepted
    check(changed.W("B.0"), 0.075)
    check(changed.W("B.1"), 0.225)
    print("PASS inventory: shares, S/J/C, deficit, edit budget")


def payment():
    tree = Tree()
    tree.add("R", "root")
    tree.add("A", "leaf", "R", 0.6)
    tree.add("B", "leaf", "R", 0.4, critical=True)
    draws = {"A": [0.8, 0.8], "B": [0.6, 0.6]}
    probes = [
        {"cost": 0, "values": {"A": 0.8, "B": 0.6}},
        {"cost": 0.4, "values": {"A": 0.8, "B": 0.2}},
    ]
    result = score(tree, ["A", "B"], draws, GATESConfig(K=2, B=0.2, lam=0.5, theta=0.55),
                   probes, {1: ["A"], 2: ["B"]})
    check(result.s_adversarial["B"], 0.4)
    check(result.s["B"], 0.5)
    check(result.S, 0.68)
    check(result.SG, 0.48)
    assert result.G == 0 and result.failed == result.vetoed == ["B"]
    check(result.phi[1], 0.49)
    check(result.phi[2], 0.19)
    check(sum(result.phi.values()), result.S)
    print("PASS payment: budget, gate, segment credit")


def exact_lower(values):
    means = sorted(sum(values[i] for i in pick) / len(values)
                   for pick in product(range(len(values)), repeat=len(values)))
    return means[ceil(0.05 * len(means)) - 1]


def calibration():
    for d_target, d_protected, expected in (
        ((1, 1, 0, 1), (0, 0, 0, 0), True),
        ((1, 0, 0, 0), (0, 0, 0, 0), False),
        ((1, 1, 0, 1), (-1, 0, 0, 0), False),
    ):
        assert (exact_lower(d_target) > 0 and exact_lower(d_protected) >= -0.02) is expected
    print("PASS calibration: improvement, no gain, protected regression")


def read_archive(name):
    return json.loads((ROOT / "evidence" / "analysis" / f"{name}.json").read_text(encoding="utf-8"))


def archive():
    ledger = read_archive("ledger-growth-v3-confirm-result")
    guard = read_archive("ledger-growth-v3-guard-result")["decision"]
    assert guard["accepted"] and guard["retention_floors"] == {"balance": 0.8, "invoice": 0.25}
    assert round(100 * guard["guard_target_lower95"], 2) == 32.29
    summary = ledger["contrasts"]["flow"]
    target = summary["adjustment"]
    assert target["seed_correct"] == {"fixed": [42, 39, 47], "flow": [94, 104, 92]}
    check(target["change"], (290 - 128) / 480)
    assert [round(100 * v, 2) for v in target["ci95"]] == [27.71, 40.42]
    assert all(summary[f]["preserved_outcomes"] for f in ("balance", "invoice"))

    banking = read_archive("banking77-growth-plan")
    assert not banking["accepted"] and banking["budget"] == 308 and len(banking["seeds"]) == 5

    qa = read_archive("open-qa-factorial-v1")["contrasts"]["full_vs_static"]
    assert round(100 * qa["delta_exact"], 2) == 0.83
    assert [round(100 * v, 2) for v in qa["ci95"]] == [-2.22, 4.12]

    veto = read_archive("gates-veto-ablation-v1")["test"]
    cases = Counter({arm: sum(veto[arm]["clean"][metric] for metric in ("negatives", "positives"))
                     for arm in ("mean", "fixed_floor_veto")})
    assert set(cases.values()) == {615}
    for arm, fa, sens in (("mean", 22.29, 52.49), ("fixed_floor_veto", 18.15, 47.84)):
        assert round(100 * veto[arm]["clean"]["false_acceptance"], 2) == fa
        assert round(100 * veto[arm]["clean"]["sensitivity"], 2) == sens
    print("PASS archives: ledger, Banking77, open QA, APB")


if __name__ == "__main__":
    inventory()
    payment()
    calibration()
    archive()
