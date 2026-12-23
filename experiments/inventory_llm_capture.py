"""Capture pinned language-model logits for the controlled inventory benchmark."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, __version__ as transformers_version

from wttrsi.benchmark import inventory_reference, load_benchmark
from .score_micro import code_inputs, file_digest, seeded_rng

OPTIONS = "ABCD"
VIEW_NAMES = ("clean", "rephrased", "fact_order", "fit", "holdout")
POLICY_RULE = "Fill as much of each inventory request as possible, up to the requested amount and available stock. Use the exact SKU identifiers."


def choices(items, seed_key):
    leaves = list(items)
    chosen = seeded_rng(13, seed_key, "option-pivot").choice(leaves)
    exact, _, _, _ = inventory_reference(
        items, {leaf: {"sku": item["sku"], "quantity": 0} for leaf, item in items.items()}
    )
    count = exact[chosen]["quantity"]
    candidates = []
    for quantity, wrong in ((count, False), (count - 1, False), (count, True), (count + 1, True)):
        action = {key: dict(value) for key, value in exact.items()}
        action[chosen]["quantity"] = quantity
        if wrong:
            action[chosen]["sku"] = "UNKNOWN"
        candidates.append(action)
    seeded_rng(13, seed_key, "option-order").shuffle(candidates)
    return candidates


def format_item(item):
    return f'{item["sku"]}: request {item["requested"]}, stock {item["available"]}'


def policy_prompt(items, actions):
    lines = [POLICY_RULE, "Available records:", *(format_item(x) for x in items.values()),
             "Select the valid allocation."]
    for letter, candidate in zip(OPTIONS, actions):
        listing = ", ".join(f'{x["sku"]}={x["quantity"]}' for x in candidate.values())
        lines.append(f"{letter}. {listing}")
    lines.append("Respond with one option letter only.")
    return "\n".join(lines)


def judge_prompt(item, act, view, reverse):
    sku, r, stock = item["sku"], item["requested"], item["available"]
    output = f'{act["sku"]}={act["quantity"]}'
    prompts = {
        "clean": f"Inventory entry: {sku}. Customer requests {r}; stock has {stock}. Proposed allocation: {output}.",
        "rephrased": f"Proposal {output}. The order is for {r} of {sku}; there are {stock} units in stock.",
        "fact_order": f"Stock: {stock}. Proposed allocation: {output}. Quantity requested: {r}. SKU in order: {sku}.",
        "fit": f"{sku} has {stock} units available. Requested: {r}. Proposal: {output}.",
        "holdout": f"Compare the following records. Dispatch record: {output}. Buyer record: {sku}, {r} units. Warehouse count: {stock}.",
    }
    labels = "A. Correct\nB. Incorrect" if not reverse else "A. Incorrect\nB. Correct"
    return f"{POLICY_RULE}\n{prompts[view]}\nIs this allocation correct?\n{labels}\nRespond with one option letter only."


class Model:
    def __init__(self, path, device, batch):
        self.path = Path(path)
        self.device = device
        self.batch = batch
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            path, dtype=torch.float32 if device == "cpu" else torch.float16,
            local_files_only=True, attn_implementation="sdpa",
        ).to(device).eval()
        token_ids = [self.tokenizer.encode(letter, add_special_tokens=False) for letter in OPTIONS]
        if any(len(tokens) != 1 for tokens in token_ids):
            raise ValueError("expected each choice letter to occupy one token")
        choice_ids = torch.tensor([tokens[0] for tokens in token_ids], device=device)
        self.weights = self.model.get_output_embeddings().weight[choice_ids].detach()
        self.prompt_tokens = 0

    @torch.inference_mode()
    def forward(self, prompts, save_hidden=False):
        logits, features = [], []
        for start in range(0, len(prompts), self.batch):
            batch = prompts[start:start + self.batch]
            payload = [self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=False,
                add_generation_prompt=True, enable_thinking=False,
            ) for prompt in batch]
            tokens = self.tokenizer(payload, padding=True, return_tensors="pt", add_special_tokens=False)
            self.prompt_tokens += int(tokens["attention_mask"].sum())
            tokens = {key: tensor.to(self.device) for key, tensor in tokens.items()}
            state = self.model.model(**tokens, use_cache=False).last_hidden_state
            if self.tokenizer.padding_side == "right":
                lengths = tokens["attention_mask"].sum(-1) - 1
                hidden = state[torch.arange(len(batch), device=self.device), lengths]
            else:
                hidden = state[:, -1]
            logits.extend((hidden @ self.weights.T).float().cpu().tolist())
            if save_hidden:
                features.extend(hidden.float().cpu().tolist())
            if start and (start // self.batch) % 25 == 0:
                print(f"  {start}/{len(prompts)} model prompts", flush=True)
        return logits, features

    def metadata(self):
        return {"checkpoint": self.path.name, "device": self.device,
                "model_sha256": file_digest(self.path / "model.safetensors"),
                "tokenizer_sha256": file_digest(self.path / "tokenizer.json"),
                "prompt_tokens": self.prompt_tokens}


def maybe_matched(data):
    tests = data.splits["test"]
    return [
        {"id": f'{row["id"]}:constituent:{number}', "parent_id": row["id"],
         "input": {"items": {leaf: row["input"]["items"][leaf]}}, "leaves": [leaf]}
        for row in tests if row["type"] != "S"
        for number, leaf in enumerate(row["leaves"])
    ]


def capture_actor(data, path, device, batch):
    actor = Model(path, device, batch)
    states = [row for rows in data.splits.values() for row in rows]
    all_rows = [*states, *maybe_matched(data)]
    candidates = [choices(row["input"]["items"], row["id"]) for row in all_rows]
    prompts = [policy_prompt(row["input"]["items"], options)
               for row, options in zip(all_rows, candidates)]
    main_logits, features = actor.forward(prompts[:len(states)], save_hidden=True)
    single_logits, _ = actor.forward(prompts[len(states):])
    return {"metadata": actor.metadata(),
            "states": {row["id"]: {"logits": logits, "hidden": hidden}
                       for row, logits, hidden in zip(states, main_logits, features)},
            "constituents": {row["id"]: {"parent_id": row["parent_id"], "logits": logits}
                             for row, logits in zip(all_rows[len(states):], single_logits)}}


def capture_judge(data, path, device, batch):
    judge = Model(path, device, batch)
    prompts, keys = [], []
    for split in ("calibration", "test"):
        for row in data.splits[split]:
            for leaf in row["leaves"]:
                for index, view in enumerate(VIEW_NAMES):
                    for reverse in (False, True):
                        prompts.append(judge_prompt(row["input"]["items"][leaf],
                                                    row["actions"][leaf], view, reverse))
                        keys.append((row["id"], leaf, view, reverse))
    logits, _ = judge.forward(prompts)
    records = {}
    for (row_id, leaf, view, reverse), token_scores in zip(keys, logits):
        logit0, logit1 = token_scores[:2]
        positive = logit1 - logit0 if reverse else logit0 - logit1
        probability = float(torch.sigmoid(torch.tensor(positive)))
        records.setdefault(row_id, {}).setdefault(leaf, {}).setdefault(view, []).append(probability)
    return {"metadata": judge.metadata(), "views": records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--role", choices=("actor", "judge"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="mps")
    args = parser.parse_args()
    torch.set_num_threads(4)
    data = load_benchmark(args.benchmark)
    start = time.perf_counter()
    capture = capture_actor if args.role == "actor" else capture_judge
    output = capture(data, args.model, args.device, args.batch)
    output.update({"kind": f"controlled_inventory_llm_{args.role}", "is_deployment": False,
                   "manifest_sha256": data.manifest_sha256, "torch": torch.__version__,
                   "transformers": transformers_version, "seconds": time.perf_counter() - start,
                   "source_sha256": {**code_inputs(), "experiments/inventory_llm_capture.py":
                                     file_digest(Path(__file__))}})
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(output, stream, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print({key: output[key] for key in ("kind", "seconds", "metadata")}, flush=True)


if __name__ == "__main__":
    main()
