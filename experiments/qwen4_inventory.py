"""Profile the official 35B-class Qwen4 checkpoint on the inventory fixture."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import time

import torch
from transformers import AutoModelForMultimodalLM, AutoTokenizer, __version__ as transformers_version

from wttrsi.benchmark import inventory_reference, load_benchmark

from .inventory_llm_capture import OPTIONS, choices, policy_prompt
from .score_micro import file_digest


class Qwen4:
    """Read-only inference with explicit shared-GPU memory limits."""

    def __init__(self, checkpoint, caps):
        if not caps or len(caps) != torch.cuda.device_count():
            raise ValueError("provide a memory cap for every visible CUDA device")
        max_memory = {"cpu": "140GiB"}
        for device, limit in enumerate(caps):
            free, total = torch.cuda.mem_get_info(device)
            safe = (limit + 3) * (1 << 30)
            if free < safe:
                raise RuntimeError(f"CUDA device {device} has insufficient headroom for {limit} GiB cap")
            torch.cuda.set_per_process_memory_fraction(limit * (1 << 30) / total, device)
            # Reserve allocator space beyond the model placement budget.
            max_memory[device] = f"{limit - 2}GiB"
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint / "tokenizer-compat",
                                                       local_files_only=True, trust_remote_code=False)
        self.tokenizer.padding_side = "left"
        self.option_ids = [self.tokenizer.encode(letter, add_special_tokens=False) for letter in OPTIONS]
        if any(len(ids) != 1 for ids in self.option_ids):
            raise ValueError("option labels are not single tokens")
        now = time.perf_counter()
        self.model = AutoModelForMultimodalLM.from_pretrained(
            checkpoint, local_files_only=True, trust_remote_code=False,
            dtype=torch.bfloat16, device_map="auto", max_memory=max_memory,
            use_kernels=False, experts_implementation="eager",
        ).eval()
        self.device = self.model.get_input_embeddings().weight.device
        self.load_seconds = time.perf_counter() - now
        if self.device.type == "meta":
            self.device = next(torch.device(f"cuda:{name}" if type(name) is int else name)
                               for name in self.model.hf_device_map.values()
                               if name not in ("cpu", "disk"))
        print(f"Loaded checkpoint in {self.load_seconds:.1f}s", flush=True)
        self.prompt_tokens = 0

    @torch.inference_mode()
    def evaluate(self, prompts, batch_size):
        logits = []
        for start in range(0, len(prompts), batch_size):
            texts = [self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=False,
                add_generation_prompt=True, reasoning_effort="off",
            ) for prompt in prompts[start:start + batch_size]]
            x = self.tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False)
            self.prompt_tokens += int(x["attention_mask"].sum())
            prediction = self.model(**x.to(self.device), use_cache=False, logits_to_keep=1)
            values = prediction.logits[:, -1, [ids[0] for ids in self.option_ids]].float().cpu()
            if not torch.isfinite(values).all():
                raise RuntimeError("non-finite inference logits")
            logits.extend(values.tolist())
        return logits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--caps", type=int, nargs="+", required=True)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--pilot-per-kind", type=int)
    args = parser.parse_args()
    torch.set_num_threads(4)
    dataset = load_benchmark(args.fixture)
    rows = dataset.splits["test"]
    if args.pilot_per_kind:
        rows = [row for kind in ("S", "J", "C")
                for row in [x for x in rows if x["type"] == kind][:args.pilot_per_kind]]
    entries = [(row, choices(row["input"]["items"], row["id"])) for row in rows]
    model = Qwen4(args.checkpoint, args.caps)
    ts = time.perf_counter()
    inputs = [policy_prompt(row["input"]["items"], candidates) for row, candidates in entries]
    predictions = model.evaluate(inputs, args.batch)
    output = []
    for (row, candidates), values in zip(entries, predictions):
        chosen = max(range(len(values)), key=values.__getitem__)
        _, complete, _, sku = inventory_reference(row["input"]["items"], candidates[chosen])
        output.append({"id": row["id"], "group": row["group_id"], "type": row["type"],
                       "logits": values, "choice": chosen, "exact": complete, "sku": sku})
    result = {
        "kind": "controlled_inventory_qwen4_action_selection",
        "is_deployment": False, "pilot": args.pilot_per_kind is not None,
        "checkpoint": "Qwen/Qwen4-35B-A3B",
        "checkpoint_index_sha256": file_digest(args.checkpoint / "model.safetensors.index.json"),
        "tokenizer_sha256": file_digest(args.checkpoint / "tokenizer-compat/tokenizer.json"),
        "template_sha256": file_digest(args.checkpoint / "tokenizer-compat/chat_template.jinja"),
        "benchmark_manifest_sha256": dataset.manifest_sha256, "torch": torch.__version__,
        "transformers": transformers_version, "gpus": [torch.cuda.get_device_name(i) for i in range(len(args.caps))],
        "gpu_caps_gib": args.caps, "gpu_peak_allocated": [torch.cuda.max_memory_allocated(i) for i in range(len(args.caps))],
        "placement": dict(Counter(str(x) for x in model.model.hf_device_map.values())),
        "batch": args.batch, "prompt_tokens": model.prompt_tokens, "load_seconds": model.load_seconds,
        "inference_seconds": time.perf_counter() - ts,
        "test": output, "code_sha256": file_digest(Path(__file__)),
    }
    with args.output.open("x", encoding="utf-8") as fd:
        json.dump(result, fd, sort_keys=True, indent=2, allow_nan=False)
        fd.write("\n")
    print("exact", sum(x["exact"] for x in output), "/", len(output), flush=True)


if __name__ == "__main__":
    main()
