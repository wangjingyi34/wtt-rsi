"""Generate and route independent policy-reconciliation tasks."""
from collections import Counter
from hashlib import sha256
import json
from math import log
from random import Random
import re

from wttrsi.growth import Budgets, commit, ramify
from wttrsi.tree import Tree

SEEDS = (13, 29, 47)
CAP = 96
SHOTS = 2
SIZE = {"select": 72, "guard": 96, "confirm": 240}
ARMS = ("fixed", "flow", "layout")
FAMILIES = ("adjustment", "balance", "invoice")
# Three query vocabularies and a separate bank of demonstration vocabularies.
FLOW = {
    "bank": (("reverse", "return"), ("forward", "dispatch")),
    "select": (("send back", "reverse"), ("send out", "forward")),
    "guard": (("returned", "routed back"), ("sent onward", "outbound")),
    "confirm": (("reverse movement", "going back", "back to depot"),
                ("onward movement", "delivery run", "away from depot")),
}
LAYOUT = (("cash desk", "local office"), ("central desk", "regional office"))
RENDER = {
    "bank": "Net receipt, {units} units. Per unit: {rate}. Reserve: {fee}.",
    "select": "{units} units, net receipt. Reserve: {fee}. Per unit: {rate}.",
    "guard": "Per-unit value {rate}. Net receipt {units} units. Reserve {fee}.",
    "confirm": "Reserve recorded at {fee}, with {units} units in the net receipt and value {rate} per unit.",
}


def digest(text):
    return sha256(text.encode()).hexdigest()


def compact(data):
    return json.dumps(data, sort_keys=True, ensure_ascii=True, separators=(",", ":"))


def fixtures(stage, count):
    rng = Random(f"ledger-growth-v1:{stage}")
    rows = []
    for i in range(count):
        # Stages use disjoint numeric tuples as well as separately rendered questions.
        units = 24 + 4 * i + ("bank", "select", "guard", "confirm").index(stage)
        rate, fee = rng.randint(2, 9), rng.randint(2, 9)
        group = i % 12
        # Two thirds of the questions exercise the edit; existing families split the rest.
        family = "adjustment" if group < 8 else FAMILIES[1 + (group - 8) // 2]
        flow, layout = group % 2, group // 2 % 2
        tags = FLOW[stage][flow]
        motion, desk = rng.choice(tags), rng.choice(LAYOUT[layout])
        fields = RENDER[stage].format(units=units, rate=rate, fee=fee)
        if family == "adjustment":
            question = f"Adjustment approval. Case type: {motion}. Office: {desk}. {fields}"
            # A new tenant's reversal holds a reserve in units, whereas outbound
            # cases hold a monetary reserve. Examples convey the convention.
            gold = (units - fee) * rate if flow == 0 else units * rate - fee
        elif family == "balance":
            question = f"Balance check. Office: {desk}. {fields} Add the reserve after valuing all units."
            gold = units * rate + fee
        else:
            question = f"Invoice check. Office: {desk}. {fields} The reserve is measured in units to exclude."
            gold = (units - fee) * rate
        rows.append({"id": digest(question), "family": family, "flow": flow,
                     "layout": layout, "group": f"{stage}-{i // 12}", "question": question,
                     "gold": gold})
    return rows


def bank():
    return fixtures("bank", 96)


def tree(edit):
    before = Tree()
    before.add("ledger", "root")
    for family in FAMILIES:
        task = before.add(f"task-{family}", "task", "ledger", 1 / len(FAMILIES))
        before.add(family, "leaf", task, 1.0, crit=family)
    before.validate()
    if edit == "fixed":
        return before
    if edit not in ARMS:
        raise ValueError("Unknown routing criterion")
    after, committed, errors = commit(before, lambda t: ramify(t, "adjustment", 2),
                                     Budgets(g=1, dn=1, dM=1 / 3))
    if not committed:
        raise ValueError(errors)
    return after


def words(text):
    return set(re.findall(r"[a-z]+", text.casefold()))


def prompts(rows, edit, seed, indexed=None):
    index = bank() if indexed is None else indexed
    profile = tree(edit)
    weights = Counter(token for row in index for token in words(row["question"]))

    def leaf(row):
        family = row["family"]
        if edit == "fixed" or family != "adjustment":
            return family
        question = row["question"]
        if edit == "flow":
            tag = question.split("Case type: ", 1)[1].split(".", 1)[0]
            alternatives = {alias: side for versions in FLOW.values()
                            for side, aliases in enumerate(versions) for alias in aliases}
        else:
            tag = question.split("Office: ", 1)[1].split(".", 1)[0]
            alternatives = {alias: side for side, aliases in enumerate(LAYOUT) for alias in aliases}
        return f"adjustment.{alternatives[tag]}"

    def score(query_words, row):
        return sum(log((len(index) + 1) / weights[t]) for t in
                   sorted(query_words & words(row["question"])))

    prompt_list, picks = [], []
    for query in rows:
        node = leaf(query)
        if not profile.is_leaf(node):
            raise ValueError("Routing did not resolve to a tree leaf")
        query_words = words(query["question"])
        candidates = (row for row in index if leaf(row) == node)
        best = sorted(candidates, key=lambda row: (
            -score(query_words, row), digest(f"{seed}:{query['id']}:{row['id']}")
        ))[:SHOTS]
        if len(best) != SHOTS:
            raise ValueError("Insufficient reference cases")
        examples = "\n\n".join(f"Example: {row['question']}\nFinal answer: {row['gold']}" for row in best)
        prompt = (
            "Apply the ledger convention illustrated in the examples. "
            "Use a short calculation and end with Final answer: and an integer.\n\n"
            f"{examples}\n\nNew case: {query['question']}"
        )
        prompt_list.append([{"role": "user", "content": prompt}])
        picks.append([row["id"] for row in best])
    return prompt_list, picks
