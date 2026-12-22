"""Train a small contextual bandit on synthetic inventory candidate rewards.

This diagnostic uses neither language models nor production trajectories.
All arms use the same full-information updates and the same initialization.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from wttrsi.benchmark import inventory_reference, load_benchmark

from .preference_micro import REWARDS, rewards
from .score_micro import SEEDS, calibration_thresholds, code_inputs, file_digest, seeded_rng

STEPS = 150


def candidates(row, seed):
    items = row["input"]["items"]
    rng = seeded_rng(seed, row["id"], "bandit-candidates")
    selected = rng.choice(row["leaves"])
    output = []
    for quantity in ("available", "requested", "zero", "bounded"):
        for wrong_sku in (False, True):
            actions = {}
            for leaf, item in items.items():
                requested, available = item["requested"], item["available"]
                count = min(requested, available)
                sku = item["sku"]
                if leaf == selected:
                    count = {"available": available, "requested": requested,
                             "zero": 0, "bounded": count}[quantity]
                    if wrong_sku:
                        sku = "SKU-OTHER"
                actions[leaf] = {"sku": sku, "quantity": count}
            if actions not in output:
                output.append(actions)
    rng.shuffle(output)
    return output


def features(items, actions, leaves):
    vector = []
    for leaf in leaves:
        item, action = items[leaf], actions[leaf]
        vector.extend([item["requested"] / 20, item["available"] / 20,
                       action["quantity"] / 20, float(action["sku"] == item["sku"]), 1.0])
    return vector + [0.0] * (15 - len(vector))


def batch(data, split, device, seed, thresholds):
    all_x, all_rewards, all_outcomes, all_valid = [], [], [], []
    for row in data.splits[split]:
        items = row["input"]["items"]
        actions = candidates(row, seed)
        vectors, values, outcomes = [], [], []
        for candidate in actions:
            vectors.append(features(items, candidate, row["leaves"]))
            _, outcome, _, gate = inventory_reference(items, candidate)
            outcomes.append([outcome, gate])
            if split == "train":
                reward = rewards(data.tree, row, candidate, seed, thresholds)
                values.append([reward[name] for name in REWARDS])
        valid = [True] * len(actions) + [False] * (8 - len(actions))
        all_valid.append(valid)
        all_x.append(vectors + [[0.0] * 15] * (8 - len(actions)))
        all_outcomes.append(outcomes + [[0, 0]] * (8 - len(actions)))
        if split == "train":
            all_rewards.append(values + [[0.0] * len(REWARDS)] * (8 - len(actions)))
    return tuple(torch.tensor(value, device=device)
                 for value in (all_x, all_rewards, all_outcomes, all_valid))


def run(data, seed, device):
    thresholds = calibration_thresholds(data.tree, data.splits["calibration"], seed)
    x, y, _, valid = batch(data, "train", device, seed, thresholds)
    test, _, truth, test_valid = batch(data, "test", device, seed, thresholds)
    arms = {}
    for arm in ("untrained", *REWARDS):
        torch.manual_seed(seed)
        policy = torch.nn.Sequential(torch.nn.Linear(15, 32), torch.nn.Tanh(),
                                     torch.nn.Linear(32, 1)).to(device)
        if arm != "untrained":
            optimizer = torch.optim.Adam(policy.parameters(), lr=0.01)
            target = y[..., REWARDS.index(arm)]
            for _ in range(STEPS):
                optimizer.zero_grad()
                logits = policy(x).squeeze(-1).masked_fill(~valid, -torch.inf)
                objective = (logits.softmax(dim=-1) * target).sum(dim=-1).mean()
                (-objective).backward()
                optimizer.step()
        with torch.no_grad():
            choices = policy(test).squeeze(-1).masked_fill(~test_valid, -torch.inf).argmax(dim=1)
            selected = truth[torch.arange(len(test), device=device), choices]
            arms[arm] = {"exact_success": int(selected[:, 0].sum()),
                         "valid_sku": int(selected[:, 1].sum()),
                         "total": len(test),
                         "episode_outcomes": selected.tolist()}
    return arms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    data = load_benchmark(args.benchmark)
    torch.set_num_threads(1)
    # PyTorch deterministic GEMM on CUDA uses the CUBLAS_WORKSPACE_CONFIG setting.
    torch.use_deterministic_algorithms(True)
    report = {
        "kind": "synthetic_inventory_contextual_bandit",
        "is_deployment": False,
        "benchmark_manifest_sha256": data.manifest_sha256,
        "source_sha256": {**code_inputs(), "experiments/train_micro.py": file_digest(Path(__file__)),
                           "experiments/preference_micro.py": file_digest(
                               Path(__file__).with_name("preference_micro.py"))},
        "steps": STEPS,
        "optimizer": "Adam(lr=0.01)",
        "runtime": {"torch": torch.__version__, "device": args.device,
                    "gpu": torch.cuda.get_device_name() if args.device == "cuda" else None},
        "train_episodes": len(data.splits["train"]),
        "calibration_episodes": len(data.splits["calibration"]),
        "test_groups": [row["group_id"] for row in data.splits["test"]],
        "seeds": {str(seed): run(data, seed, args.device) for seed in SEEDS},
    }
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
                           encoding="utf-8")


if __name__ == "__main__":
    main()
