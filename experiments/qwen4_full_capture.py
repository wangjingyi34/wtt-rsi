"""Capture official Qwen4 frozen representations for controlled post-training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import torch
from transformers import __version__ as transformers_version

from wttrsi.benchmark import load_benchmark

from .inventory_llm_capture import choices, maybe_matched, policy_prompt
from .qwen4_inventory import Qwen4
from .score_micro import code_inputs, file_digest


def capture_batch(model, rows, *, save_hidden):
    tokenizer = model.tokenizer
    prompts = [policy_prompt(row["input"]["items"], choices(row["input"]["items"], row["id"]))
               for row in rows]
    texts = [tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True,
        reasoning_effort="off",
    ) for prompt in prompts]
    inputs = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False)
    model.prompt_tokens += int(inputs["attention_mask"].sum())
    result = model.model(**inputs.to(model.device), use_cache=False, logits_to_keep=1,
                         output_hidden_states=save_hidden)
    logits = result.logits[:, -1, [ids[0] for ids in model.option_ids]].float().cpu()
    if not torch.isfinite(logits).all():
        raise RuntimeError("non-finite option scores")
    records = [{"logits": row} for row in logits.tolist()]
    if save_hidden:
        hidden = result.hidden_states[-1][:, -1, :].float().cpu()
        if not torch.isfinite(hidden).all():
            raise RuntimeError("non-finite frozen hidden state")
        for record, values in zip(records, hidden.tolist()):
            record["hidden"] = values
    return records


@torch.inference_mode()
def capture_rows(model, rows, batch_size, *, save_hidden):
    records = {}
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        outputs = capture_batch(model, batch, save_hidden=save_hidden)
        for row, result in zip(batch, outputs):
            if "parent_id" in row:
                result["parent_id"] = row["parent_id"]
            records[row["id"]] = result
        if (start // batch_size + 1) % 8 == 0 or start + len(batch) == len(rows):
            print(f"Captured {start + len(batch)}/{len(rows)} states", flush=True)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--caps", nargs="+", type=int, required=True)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    data = load_benchmark(args.fixture)
    model = Qwen4(args.checkpoint, args.caps)
    start = time.perf_counter()
    states = [row for split in data.splits.values() for row in split]
    constituents = maybe_matched(data)
    if args.pilot:
        states = [split[0] for split in data.splits.values()]
        constituents = constituents[:2]
    captured = capture_rows(model, states, args.batch, save_hidden=True)
    matched = capture_rows(model, constituents, args.batch, save_hidden=False)
    source = code_inputs()
    for file in ("qwen4_full_capture.py", "qwen4_inventory.py"):
        source[f"experiments/{file}"] = file_digest(Path(__file__).with_name(file))
    result = {
        "kind": "controlled_inventory_llm_actor" if not args.pilot else "controlled_qwen4_pilot",
        "is_deployment": False, "manifest_sha256": data.manifest_sha256,
        "states": captured, "constituents": matched, "source_sha256": source,
        "torch": torch.__version__, "transformers": transformers_version,
        "seconds": time.perf_counter() - start,
        "metadata": {
            "model": "Qwen/Qwen4-35B-A3B",
            "model_sha256": file_digest(args.checkpoint / "model.safetensors.index.json"),
            "model_digest_kind": "safetensors_index",
            "tokenizer_sha256": file_digest(args.checkpoint / "tokenizer-compat/tokenizer.json"),
            "template_sha256": file_digest(args.checkpoint / "tokenizer-compat/chat_template.jinja"),
            "prompt_tokens": model.prompt_tokens, "reasoning_effort": "off", "dtype": "bfloat16",
            "gpus": [torch.cuda.get_device_name(i) for i in range(len(args.caps))],
            "gpu_peak_allocated": [torch.cuda.max_memory_allocated(i) for i in range(len(args.caps))],
            "gpu_caps_gib": args.caps, "batch": args.batch, "load_seconds": model.load_seconds,
        },
    }
    with args.output.open("x", encoding="utf-8") as fd:
        json.dump(result, fd, sort_keys=True, allow_nan=False, separators=(",", ":"))
        fd.write("\n")


if __name__ == "__main__":
    main()
