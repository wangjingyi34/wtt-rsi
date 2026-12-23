"""Independently reload each CUDA adapter and compare test episodes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from wttrsi.benchmark import load_benchmark
from .inventory_cuda_lora import encode, install_lora, predictions, restore, OPTIONS
from .inventory_llm_policy import assess, choose_labels
from .score_micro import file_digest, SEEDS
from .verify_cuda_lora import summarise


def replay(benchmark, model_dir, evidence):
    data = load_benchmark(benchmark)
    expected = summarise(evidence, data)
    if file_digest(model_dir / "model.safetensors") != expected["settings"]["weights_sha256"]:
        raise ValueError("checkpoint differs from the training base")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("select one visible CUDA device for replay")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(0.10)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    tokenizer.padding_side = "right"
    policy = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16,
                                                local_files_only=True, attn_implementation="sdpa")
    policy.to("cuda").eval()
    params = install_lora(policy)
    indices = [tokenizer.encode(choice, add_special_tokens=False)[0] for choice in OPTIONS]
    weights = policy.get_output_embeddings().weight[indices].detach()
    rows = data.splits["test"]
    inputs = encode(tokenizer, rows)
    labels = [choose_labels(row)[1] for row in rows]
    verified = []
    for seed in SEEDS:
        reference = json.loads((evidence / f"cuda-lora-{seed}.json").read_text())
        for arm, record in reference["arms"].items():
            if arm == "zero-shot":
                continue
            restore(params, load_file(evidence / "adapters" / f"{seed}-{arm}.safetensors"))
            actual = assess(predictions(policy, inputs, weights, len(rows)), labels, rows)
            for expected_row, actual_row in zip(record["episodes"], actual["episodes"]):
                keys = ("id", "exact", "legal_sku")
                if tuple(expected_row[k] for k in keys) != tuple(actual_row[k] for k in keys):
                    raise AssertionError(f"CUDA test episode changed: {seed}/{arm}/{expected_row['id']}")
            verified.append([seed, arm, actual["successes"]])
    return {"kind": "frozen_checkpoint_reloaded_cuda", "is_deployment": False,
            "gpu": torch.cuda.get_device_name(), "episode_level_match": True,
            "recipes": verified, "replay_source_sha256": file_digest(Path(__file__))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = replay(args.benchmark, args.model, args.evidence)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print("Verified exact held-out replay of", len(report["recipes"]), "adapters")


if __name__ == "__main__":
    main()
