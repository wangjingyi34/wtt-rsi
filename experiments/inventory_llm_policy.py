"""Output-head adaptation and ten-round curriculum replay on inventory states."""

from __future__ import annotations

from dataclasses import replace
from statistics import fmean
import math

import torch

from wttrsi.benchmark import inventory_reference
from wttrsi.growth import Budgets, commit, insert_step
from wttrsi.scorer import GATESConfig, score
from .inventory_llm_capture import choices, maybe_matched
from .inventory_llm_score import group_cases, paired_bootstrap
from .preference_micro import observations
from .score_micro import SEEDS, seeded_rng, spearman

REWARD_NAMES = ("binary-outcome", "flat-proxy", "gated-score", "gated-plus-shaping")
LOOP_ARMS = ("full", "static-tree", "no-weight-update", "no-novelty", "no-quantile", "no-probe")
RANK = 8
TAU = 0.4
KAPPA = 0.2
SFT_STEPS = 100
FIT_STEPS = 150
ROUNDS = 10
ROUND_STEPS = 15
ROUND_POOL = 24
LOOP_ALPHA = 0.5


class Head(torch.nn.Module):
    def __init__(self, width):
        super().__init__()
        self.down = torch.nn.Linear(width, RANK, bias=False)
        self.up = torch.nn.Linear(RANK, 4, bias=False)
        torch.nn.init.zeros_(self.up.weight)

    def forward(self, features, base):
        return base + self.up(self.down(features))


def choose_labels(row):
    options = choices(row["input"]["items"], row["id"])
    reference = [inventory_reference(row["input"]["items"], value) for value in options]
    return options, [(item[1], item[3]) for item in reference]


def encode(rows, entries):
    hidden = torch.tensor([entries[row["id"]]["hidden"] for row in rows], dtype=torch.float32)
    base = torch.tensor([entries[row["id"]]["logits"] for row in rows], dtype=torch.float32)
    return hidden / math.sqrt(hidden.size(1)), base


def reward_vector(tree, row, action, seed, extra=None, probe=True):
    exact, passes, _, _ = inventory_reference(row["input"]["items"], action)
    draws, original = observations(tree, row, action, seed)
    leaves = list(row["leaves"])
    segments = {i: [leaf] for i, leaf in enumerate(leaves)}
    for i, leaf in enumerate(row["leaves"]):
        if extra and leaf in extra:
            new = extra[leaf]
            has_stock = float(0 <= action[leaf]["quantity"] <= row["input"]["items"][leaf]["available"])
            leaves.append(new)
            segments[i].append(new)
            draws[new] = [has_stock] * 5
            for record in original:
                record["values"][new] = has_stock
    shares = tree.shares(leaves)
    for record in original:
        record["cost"] = sum(shares[leaf] for leaf in record["leaves"])
    result = score(tree, leaves, draws, GATESConfig(theta=TAU, B=0.5), original,
                   segments=segments, use_adversary=probe)
    shaping = KAPPA * sum(value for i, value in result.phi.items()
                          if action[row["leaves"][i]] == exact[row["leaves"][i]])
    values = [passes, fmean(fmean(draws[leaf]) for leaf in row["leaves"]), result.SG,
              result.SG + result.G * shaping]
    return values, result


def force_logits(values):
    return int(max(range(len(values)), key=values.__getitem__))


def base_granularity(data, actor):
    test = data.splits["test"]
    singles = {row["id"]: row for row in maybe_matched(data)}
    constituent_pass = {}
    for key, entry in actor["constituents"].items():
        row = singles[key]
        _, labels = choose_labels(row)
        constituent_pass.setdefault(entry["parent_id"], []).append(labels[force_logits(entry["logits"])][0])
    report = {}
    per_state = []
    probability = torch.tensor([actor["states"][row["id"]]["logits"] for row in test]).softmax(-1).tolist()
    for index, row in enumerate(test):
        _, labels = choose_labels(row)
        exact, legal = labels[force_logits(actor["states"][row["id"]]["logits"])]
        success_p = sum(p * label[0] for p, label in zip(probability[index], labels))
        per_state.append({"plan_length": len(row["leaves"]), "success_variance": success_p * (1 - success_p), "id": row["id"], "group": row["group_id"], "type": row["type"],
                          "exact": exact, "legal_sku": legal,
                          "all_singles": all(constituent_pass[row["id"]])
                          if row["id"] in constituent_pass else None})
    for kind in ("S", "J", "C"):
        rows = [row for row in per_state if row["type"] == kind]
        conditioned = [row for row in rows if row["all_singles"]]
        report[kind] = {"n": len(rows), "successes": sum(row["exact"] for row in rows),
                        "mean_plan_length": fmean(row["plan_length"] for row in rows),
                        "mean_success_variance": fmean(row["success_variance"] for row in rows),
                        "all_singles_n": len(conditioned),
                        "successes_given_singles": sum(row["exact"] for row in conditioned)}
    return {"types": report, "cases": per_state, "constituent_states": len(singles)}


def optimise(model, x, logits, steps, *, supervised=None, reward=None, reference=None, lr=0.01):
    optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0)
    loss_value = 0
    for _ in range(steps):
        optim.zero_grad()
        current = model(x, logits)
        if supervised is not None:
            loss = torch.nn.functional.cross_entropy(current, supervised)
        else:
            log_p = current.log_softmax(-1)
            p = log_p.exp()
            loss = -((p * reward).sum(-1) - 0.02 * (p * (log_p - reference)).sum(-1)).mean()
        loss.backward()
        optim.step()
        loss_value = float(loss.detach())
    return loss_value


@torch.no_grad()
def assess(logits, labels, rows):
    cases = []
    hits = logits.argmax(-1).tolist()
    probs = logits.softmax(-1).tolist()
    for index, row in enumerate(rows):
        exact, legal = labels[index][hits[index]]
        cases.append({"id": row["id"], "group": row["group_id"], "type": row["type"],
                      "exact": exact, "legal_sku": legal,
                      "expected_exact": sum(p * pair[0] for p, pair in zip(probs[index], labels[index]))})
    return {"successes": int(sum(row["exact"] for row in cases)), "total": len(cases),
            "valid_sku": int(sum(row["legal_sku"] for row in cases)),
            "C_successes": sum(row["exact"] for row in cases if row["type"] == "C"),
            "expected_exact": fmean(row["expected_exact"] for row in cases),
            "episodes": cases}


def clone_policy(width, state):
    model = Head(width)
    model.load_state_dict(state)
    return model


def fit_and_replay(data, actor, resamples, reference_actor=None):
    torch.set_num_threads(1)
    train, test = data.splits["train"], data.splits["test"]
    x, base = encode(train, actor["states"])
    z, frozen_test = encode(test, actor["states"])
    init_labels = [choose_labels(row) for row in train]
    test_options = [choose_labels(row) for row in test]
    test_labels = [entry[1] for entry in test_options]
    heldout_reference = None
    if reference_actor is not None:
        _, reference_logits = encode(test, reference_actor["states"])
        heldout_reference = assess(reference_logits, test_labels, test)
    targets = torch.tensor([next(i for i, pair in enumerate(raw[1]) if pair[0]) for raw in init_labels])
    s_mask = torch.tensor([row["type"] == "S" for row in train])
    runs = {}
    for seed in SEEDS:
        torch.manual_seed(seed)
        initial = Head(x.size(-1))
        optimise(initial, x[s_mask], base[s_mask], SFT_STEPS, supervised=targets[s_mask])
        start = {key: value.detach().clone() for key, value in initial.state_dict().items()}
        reference = initial(x, base).detach().log_softmax(-1)
        scores = torch.tensor([[reward_vector(data.tree, row, action, seed)[0]
                                for action in actions[0]] for row, actions in zip(train, init_labels)])
        training = {"zero-shot": assess(frozen_test, test_labels, test),
                    "SFT": assess(initial(z, frozen_test), test_labels, test)}
        for index, name in enumerate(REWARD_NAMES):
            model = clone_policy(x.size(-1), start)
            loss = optimise(model, x, base, FIT_STEPS, reward=scores[..., index],
                            reference=reference)
            training[name] = assess(model(z, frozen_test), test_labels, test)
            training[name]["training_loss"] = loss
        test_proxy = torch.tensor([[reward_vector(data.tree, row, action, seed)[0][1]
                                    for action in candidates[0]]
                                   for row, candidates in zip(test, test_options)])
        frozen_successes = training["zero-shot"]["successes"]
        reference_margin = (heldout_reference["successes"] - frozen_successes
                            if heldout_reference is not None else 0)
        for name, record in training.items():
            record["gap_closed"] = ((record["successes"] - frozen_successes) / reference_margin
                                    if reference_margin > 0 else None)
        loops = {arm: replay_arm(data, arm, seed, start, x, base, z, frozen_test, train, test,
                                 init_labels, test_labels, test_proxy)
                 for arm in LOOP_ARMS}
        runs[str(seed)] = {"training": training, "loops": loops}
        print(f"  policy seed {seed}: five recipes + zero-shot; six curricula x ten rounds", flush=True)
    groups = {}
    for seed in SEEDS:
        f = runs[str(seed)]["training"]["gated-plus-shaping"]["episodes"]
        g = runs[str(seed)]["training"]["gated-score"]["episodes"]
        for row_f, row_g in zip(f, g):
            groups.setdefault(row_f["group"], []).append({"delta": row_f["exact"] - row_g["exact"]})
    ci = paired_bootstrap(list(groups.values()), resamples,
                          lambda rows: fmean(row["delta"] for row in rows))
    return {"seeds": runs, "shaping_minus_gate_ci95": ci, "sft_steps": SFT_STEPS,
            "adaptation_steps": FIT_STEPS, "rank": RANK, "zero_shot_reference": heldout_reference, "curriculum_rounds": ROUNDS,
            "round_steps": ROUND_STEPS, "pool_per_round": ROUND_POOL}


def update_weights(tree, deficits):
    pairs = []
    for parent in tree.nodes:
        children = tree.kids[parent]
        if len(children) < 2:
            continue
        masses = []
        deltas = []
        for child in children:
            values = [deficits[leaf] for leaf in tree.leaves(child) if leaf in deficits]
            delta = fmean(values) if values else 0.0
            masses.append(tree.nodes[child].weight * (1 + 0.2 * delta))
            deltas.append(delta)
        for child, value, delta in zip(children, masses, deltas):
            updated = value / sum(masses)
            pairs.append((updated - tree.nodes[child].weight, delta))
            tree.nodes[child].weight = updated
    return spearman(pairs)


def replay_arm(data, arm, seed, start, x, base, z, frozen_test, train, test,
               options, test_labels, test_proxy):
    tree = data.tree.clone()
    refinements = {}
    policy = clone_policy(x.size(-1), start)
    ledger = []
    history = set()
    previous = {}
    receipts = []
    anchor = None
    for turn in range(ROUNDS + 1):
        heldout_logits = policy(z, frozen_test).detach()
        heldout = assess(heldout_logits, test_labels, test)
        exact = heldout["successes"] / heldout["total"]
        proxy = float(test_proxy.gather(1, heldout_logits.argmax(-1, keepdim=True)).mean())
        if anchor is None:
            anchor = (proxy, exact)
        row_out = {"round": turn, "heldout_successes": heldout["successes"],
                   "heldout_C_successes": heldout["C_successes"],
                   "heldout_expected": heldout["expected_exact"], "heldout_flat_proxy": proxy,
                   "proxy_oracle_gain_gap": (proxy - anchor[0]) - (exact - anchor[1]),
                   "tree_nodes": len(tree.nodes),
                   "tree_leaves": len(tree.leaves())}
        ledger.append(row_out)
        if turn == ROUNDS:
            break
        rng = seeded_rng(seed, str(turn), "curriculum")
        weights = [1 + 4 * fmean(previous.get(leaf, 0.0) for leaf in row["leaves"]) for row in train]
        race = sorted(range(len(train)), key=lambda i: -math.log(max(rng.random(), 1e-12)) / weights[i])
        selection = race[:ROUND_POOL]
        logits = policy(x, base).detach()
        ranked = []
        deficits = {}
        counts = {}
        for i in selection:
            chosen = rng.choices(range(4), weights=logits[i].softmax(-1).tolist())[0]
            action = options[i][0][chosen]
            reward, result = reward_vector(tree, train[i], action, seed,
                                           refinements, probe=(arm != "no-probe"))
            key = (train[i]["id"], chosen)
            ranked.append((i, key, chosen, reward[-1], result.G))
            for leaf in train[i]["leaves"]:
                deficits.setdefault(leaf, []).append(1 - result.s_gated[leaf])
                counts[leaf] = counts.get(leaf, 0) + 1
        dependence = None
        if previous:
            dependence = spearman([(value, counts.get(leaf, 0)) for leaf, value in previous.items()])
        threshold = sorted(row[3] for row in ranked)[len(ranked) // 2]
        accepted = [entry for entry in ranked if entry[4]
                    and (arm == "no-novelty" or entry[1] not in history)
                    and (arm == "no-quantile" or entry[3] >= threshold)]
        prior_receipts = tuple(receipts)
        for entry in accepted:
            history.add(entry[1])
            receipts.append({"id": entry[1][0], "choice": entry[1][1], "score": entry[3],
                             "measurement_round": turn, "tree_nodes": len(tree.nodes)})
        persistence = (fmean(a == b for a, b in zip(prior_receipts, receipts))
                       if prior_receipts else None)
        if accepted:
            indices = [entry[0] for entry in accepted]
            chosen_ids = torch.tensor([entry[2] for entry in accepted])
            optimise(policy, x[indices], base[indices], ROUND_STEPS, supervised=chosen_ids, lr=0.005)
        previous = {leaf: fmean(values) for leaf, values in deficits.items()}
        edited = None
        weight_response = None
        if arm != "no-weight-update":
            weight_response = update_weights(tree, previous)
        if arm != "static-tree":
            eligible = [leaf for leaf in previous if leaf not in refinements]
            if eligible:
                target = max(eligible, key=lambda leaf: (tree.W(leaf) * previous[leaf], leaf))
                before = set(tree.leaves())
                tree, accepted_edit, violations = commit(
                    tree, lambda t: insert_step(t, target, "Within available inventory"),
                    Budgets(g=1, dn=1, dM=0.1),
                )
                if accepted_edit:
                    edited = target
                    refinements[target] = (set(tree.leaves()) - before).pop()
        row_out.update({"admitted": len(accepted), "quantile": threshold,
                        "cumulative_unique_admissions": len(history),
                        "dependence": dependence, "weight_response": weight_response,
                        "previous_receipt_persistence": persistence, "tree_edit": edited})
    return ledger
