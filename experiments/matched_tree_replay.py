"""Match candidate pools, accepted sample counts and updates across tree arms."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import fmean

import torch
from wttrsi.benchmark import load_benchmark
from wttrsi.growth import Budgets, commit, insert_step

from .inventory_llm_policy import (
    Head, SFT_STEPS, assess, choose_labels, clone_policy, encode, optimise,
    reward_vector, update_weights,
)

SEEDS = (13, 29, 47)
ARMS = ("adaptive_tree", "static_tree", "uniform_selection", "weight_only", "growth_only")
POOL, ADMITTED, STEPS = 24, 8, 15


def run(fixture, actor_source, output, device):
    data = load_benchmark(fixture)
    actor = json.loads(actor_source.read_text())
    if actor["manifest_sha256"] != data.manifest_sha256:
        raise ValueError("actor capture is for a different benchmark")
    train, test = data.splits["train"], data.splits["test"]
    x, z = encode(train, actor["states"])
    tx, tz = encode(test, actor["states"])
    x, z, tx, tz = (s.to(device) for s in (x, z, tx, tz))
    candidates = [choose_labels(r) for r in train]
    test_labels = [choose_labels(r)[1] for r in test]
    actual = torch.tensor([next(i for i, v in enumerate(y) if v[0]) for _, y in candidates], device=device)
    s_idx = [i for i, row in enumerate(train) if row["type"] == "S"]
    test_groups = {row["group_id"] for row in test}
    if test_groups & {r["group_id"] for r in train}:
        raise ValueError("training pool and test groups overlap")
    ledger = {}
    for seed in SEEDS:
        torch.manual_seed(seed)
        anchor = Head(x.shape[1]).to(device)
        optimise(anchor, x[s_idx], z[s_idx], SFT_STEPS, supervised=actual[s_idx])
        initial = {k: v.detach().cpu().clone() for k, v in anchor.state_dict().items()}
        arms = {}
        for arm in ARMS:
            tree = data.tree.clone()
            refinements = {}
            policy = clone_policy(x.shape[1], initial).to(device)
            rounds = []
            for turn in range(11):
                measured = assess(policy(tx, tz).detach(), test_labels, test)
                row = {k: measured[k] for k in ("total", "successes", "C_successes", "episodes")}
                row.update(round=turn, leaves=len(tree.leaves()))
                rounds.append(row)
                if turn == 10:
                    break
                rng = Random(f"matched-tree:{seed}:{turn}")
                pool = rng.sample(range(len(train)), POOL)
                uniforms = [rng.random() for _ in pool]
                logits = policy(x[pool], z[pool]).detach().softmax(-1).tolist()
                ranked = []
                deficit = {}
                for i, u, weights in zip(pool, uniforms, logits):
                    choice = min(i for i in range(4) if u <= sum(weights[:i + 1]) or i == 3)
                    _, values = reward_vector(tree, train[i], candidates[i][0][choice], seed, refinements)
                    ranked.append((values.S, train[i]["id"], i, choice))
                    for leaf in train[i]["leaves"]:
                        deficit.setdefault(leaf, []).append(1 - values.s[leaf])
                eligible = sorted(ranked, key=lambda x: (-x[0], x[1]))
                selected = (ranked if arm == "uniform_selection" else eligible)[:ADMITTED]
                ix = [item[2] for item in selected]
                labels = torch.tensor([item[3] for item in selected], device=device)
                optimise(policy, x[ix], z[ix], STEPS, supervised=labels, lr=0.005)
                row["updated_examples"] = ADMITTED
                row["optimizer_steps"] = STEPS
                mean_deficits = {k: fmean(v) for k, v in deficit.items()}
                if arm in ("adaptive_tree", "weight_only"):
                    update_weights(tree, mean_deficits)
                if arm in ("adaptive_tree", "growth_only"):
                    fresh = sorted(set(mean_deficits) - set(refinements))
                    if fresh:
                        target = max(fresh, key=lambda leaf: (tree.W(leaf) * mean_deficits[leaf], leaf))
                        before = set(tree.leaves())
                        tree, ok, _ = commit(tree, lambda t: insert_step(t, target, "Within available inventory"),
                                             Budgets(g=1, dn=1, dM=.1))
                        if ok:
                            refinements[target] = (set(tree.leaves()) - before).pop()
            arms[arm] = rounds
        ledger[seed] = arms
        print(seed, {k: (v[0]["successes"], v[-1]["successes"]) for k, v in arms.items()}, flush=True)
    output.write_text(json.dumps({"kind": "controlled_matched_budget_tree_replay", "actor_sha256":
                                  sha256(actor_source.read_bytes()).hexdigest(),
                                  "manifest_sha256": data.manifest_sha256, "device": device,
                                  "torch": str(torch.__version__), "arms": ledger},
                                 separators=(",", ":"), sort_keys=True) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fixture", type=Path)
    p.add_argument("capture", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    torch.set_num_threads(2)
    run(args.fixture, args.capture, args.output, args.device)


if __name__ == "__main__":
    main()
