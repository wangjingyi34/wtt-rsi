"""Train attention LoRA adapters with matched candidate rewards on one CUDA card."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import torch
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer, __version__ as transformers_version

from wttrsi.benchmark import load_benchmark
from .inventory_llm_capture import OPTIONS, choices, policy_prompt
from .inventory_llm_policy import REWARD_NAMES, assess, choose_labels, reward_vector
from .score_micro import SEEDS, file_digest

RANK = 8
LAYERS = 4
BATCH = 16
SFT_STEPS = 60
RL_STEPS = 80
LR = 5e-4


class LoRA(torch.nn.Module):
    def __init__(self, layer, rank):
        super().__init__()
        self.base = layer
        self.down = torch.nn.Linear(layer.in_features, rank, bias=False, device=layer.weight.device)
        self.up = torch.nn.Linear(rank, layer.out_features, bias=False, device=layer.weight.device)
        torch.nn.init.zeros_(self.up.weight)

    def forward(self, value):
        return self.base(value) + self.up(self.down(value.float())).to(value.dtype)


def install_lora(model):
    for param in model.parameters():
        param.requires_grad_(False)
    for layer in model.model.layers[-LAYERS:]:
        attn = layer.self_attn
        attn.q_proj = LoRA(attn.q_proj, RANK)
        attn.v_proj = LoRA(attn.v_proj, RANK)
    return {key: value for key, value in model.named_parameters() if value.requires_grad}


def snapshot(params):
    return {key: tensor.detach().cpu().clone().contiguous() for key, tensor in params.items()}


def restore(params, state):
    with torch.no_grad():
        for key, tensor in params.items():
            tensor.copy_(state[key])


def encode(tokenizer, rows):
    prompts = []
    for row in rows:
        items = row["input"]["items"]
        prompt = policy_prompt(items, choices(items, row["id"]))
        prompts.append(tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                                    tokenize=False, add_generation_prompt=True))
    return tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt")


def logits(model, tokens, weights, indices):
    batch = {key: value[indices].to("cuda") for key, value in tokens.items()}
    hidden = model.model(**batch, use_cache=False).last_hidden_state
    position = batch["attention_mask"].sum(-1) - 1
    vector = hidden[torch.arange(len(indices), device="cuda"), position]
    return (vector @ weights.T).float()


@torch.no_grad()
def predictions(model, tokens, weights, count):
    return torch.cat([logits(model, tokens, weights, torch.arange(lo, min(count, lo + BATCH))).cpu()
                      for lo in range(0, count, BATCH)])


def train(model, params, data, weights, indices, seed, *, labels=None, reward=None, reference=None):
    optim = torch.optim.AdamW(params.values(), lr=LR, weight_decay=0)
    generator = torch.Generator().manual_seed(seed)
    count = SFT_STEPS if labels is not None else RL_STEPS
    curves = []
    for step in range(count):
        batch = indices[torch.randperm(len(indices), generator=generator)[:BATCH]]
        opt_logits = logits(model, data, weights, batch)
        if labels is not None:
            loss = torch.nn.functional.cross_entropy(opt_logits, labels[batch].to("cuda"))
        else:
            log_p = opt_logits.log_softmax(-1)
            p = log_p.exp()
            base = reference[batch].to("cuda")
            measured = reward[batch].to("cuda")
            loss = ((0.02 * p * (log_p - base)) - p * measured).sum(-1).mean()
        if not torch.isfinite(loss):
            raise FloatingPointError(f"nonfinite training loss at step {step}")
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(params.values()), max_norm=1.0)
        optim.step()
        if step == 0 or (step + 1) % 10 == 0:
            curves.append([step + 1, float(loss.detach())])
    return curves


def run(args):
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("select exactly one visible CUDA device")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(0.10)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    tokenizer.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16,
                                                 local_files_only=True, attn_implementation="sdpa")
    model.to("cuda").eval()
    params = install_lora(model)
    choices_ids = [tokenizer.encode(letter, add_special_tokens=False) for letter in OPTIONS]
    if any(len(value) != 1 for value in choices_ids):
        raise ValueError("all candidate letters must be single tokens")
    weights = model.get_output_embeddings().weight[[value[0] for value in choices_ids]].detach()
    data = load_benchmark(args.benchmark)
    train_rows, test_rows = data.splits["train"], data.splits["test"]
    train_inputs, test_inputs = encode(tokenizer, train_rows), encode(tokenizer, test_rows)
    test_labels = [choose_labels(row)[1] for row in test_rows]
    idx = torch.arange(len(train_rows))
    s_idx = torch.tensor([i for i, row in enumerate(train_rows) if row["type"] == "S"])
    labels, rewards = [], []
    for row in train_rows:
        candidates, valid = choose_labels(row)
        labels.append(next(i for i, pair in enumerate(valid) if pair[0]))
        rewards.append([reward_vector(data.tree, row, candidate, args.seed)[0]
                        for candidate in candidates])
    labels = torch.tensor(labels)
    rewards = torch.tensor(rewards)
    start = time.perf_counter()
    book = {"zero-shot": assess(predictions(model, test_inputs, weights, len(test_rows)),
                                test_labels, test_rows)}
    for name in ("SFT", *REWARD_NAMES):
        if name == "SFT":
            curves = train(model, params, train_inputs, weights, s_idx, args.seed, labels=labels)
            initial = snapshot(params)
            reference = predictions(model, train_inputs, weights, len(train_rows)).log_softmax(-1)
        else:
            restore(params, initial)
            curves = train(model, params, train_inputs, weights, idx, args.seed,
                           reward=rewards[..., REWARD_NAMES.index(name)], reference=reference)
        book[name] = assess(predictions(model, test_inputs, weights, len(test_rows)), test_labels, test_rows)
        name_path = args.checkpoints / f'{args.seed}-{name}.safetensors'
        save_file(snapshot(params), name_path)
        book[name]["adapter_sha256"] = file_digest(name_path)
        book[name]["loss_history"] = curves
        print(f"seed {args.seed} {name}: {book[name]['successes']}/{len(test_rows)}", flush=True)
    return {"kind": "controlled_inventory_cuda_lora", "is_deployment": False,
            "seed": args.seed, "arms": book, "sft_steps": SFT_STEPS, "reward_steps": RL_STEPS,
            "train_batch": BATCH, "lr": LR, "rank": RANK, "adapted_last_layers": LAYERS,
            "parameters_trained": sum(v.numel() for v in params.values()),
            "seconds": time.perf_counter() - start, "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__, "transformers": transformers_version,
            "peak_cuda_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            "weights_sha256": file_digest(args.model / "model.safetensors"),
            "benchmark_sha256": data.manifest_sha256, "source_sha256": file_digest(Path(__file__))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    args = parser.parse_args()
    args.checkpoints.mkdir(parents=True, exist_ok=True)
    document = run(args)
    with args.output.open("x", encoding="utf-8") as target:
        json.dump(document, target, indent=2, sort_keys=True, allow_nan=False)
        target.write("\n")


if __name__ == "__main__":
    main()
