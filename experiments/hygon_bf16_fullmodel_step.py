"""Run one supervised adapter step through the full official BF16 base."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import json
import sys
import time

import torch
from torch import nn
from torch.nn import functional as F

# Use the upstream PyTorch implementations when optional accelerator wheels
# were built for a different device architecture.
sys.modules["causal_conv1d"] = None
sys.modules["fla"] = None

from transformers import AutoModelForMultimodalLM, AutoTokenizer

MODEL = Path("/model/bf16")
RUNTIME = Path("/deps/runtime/wtt-runtime-receipt.json")


class ProjectionAdapter(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.a = nn.Parameter(torch.randn(8, base.in_features, device=base.weight.device) * 0.02)
        self.b = nn.Parameter(torch.zeros(base.out_features, 8, device=base.weight.device))

    def forward(self, inputs):
        update = F.linear(F.linear(inputs, self.a.to(inputs.dtype)), self.b.to(inputs.dtype))
        return self.base(inputs) + update


def digest_weight(weight):
    return sha256(weight.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def main():
    if torch.cuda.device_count() != 4:
        raise RuntimeError("the bounded full-model check requires four accelerators")
    runtime = json.loads(RUNTIME.read_text())
    index_digest = sha256((MODEL / "model.safetensors.index.json").read_bytes()).hexdigest()
    if index_digest != runtime["checkpoint_index_sha256"]:
        raise ValueError("checkpoint index differs from the runtime check")
    torch.manual_seed(29)
    torch.set_num_threads(3)
    tokenizer = AutoTokenizer.from_pretrained(MODEL / "tokenizer-compat",
                                              local_files_only=True, trust_remote_code=False)
    then = time.monotonic()
    model = AutoModelForMultimodalLM.from_pretrained(
        MODEL, local_files_only=True, trust_remote_code=False, dtype=torch.bfloat16,
        device_map="balanced", max_memory={i: "118GiB" for i in range(4)},
        use_kernels=False, experts_implementation="eager",
    )
    placement = sorted({str(v) for v in model.hf_device_map.values()})
    if "cpu" in placement or "disk" in placement:
        raise RuntimeError("the full-model check requires accelerator-resident parameters")
    model.requires_grad_(False)
    projected = runtime["tail_attention_projection"]
    parent_name, child = projected.rsplit(".", 1)
    parent = model.get_submodule(parent_name)
    adapter = ProjectionAdapter(getattr(parent, child))
    setattr(parent, child, adapter)
    frozen = digest_weight(adapter.base.weight)
    trainables = [p for p in model.parameters() if p.requires_grad]
    if len(trainables) != 2:
        raise ValueError("expected only the two low-rank factors to be trainable")
    opt = torch.optim.SGD(trainables, lr=0.01)
    prompt = "Inventory request seven units. Available four units. Return four units."
    device = model.get_input_embeddings().weight.device
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)
    labels = inputs["input_ids"].clone()
    load_seconds = time.monotonic() - then
    print("WTT_E3_FULLMODEL_READY=" + json.dumps({"load_seconds": load_seconds,
                                                  "placement": placement}), flush=True)
    then = time.monotonic()
    model.train()
    opt.zero_grad(set_to_none=True)
    out = model(**inputs, labels=labels, use_cache=False)
    out.loss.backward()
    gradient = adapter.b.grad
    if gradient is None or not gradient.isfinite().all().item() or gradient.norm().item() == 0:
        raise ValueError("adapter gradient is zero, non-finite or absent")
    opt.step()
    unchanged = digest_weight(adapter.base.weight) == frozen
    if not unchanged or not adapter.b.detach().count_nonzero().item():
        raise ValueError("the step must update the adapter and preserve the base weight")
    print("WTT_E3_FULLMODEL_STEP=" + json.dumps({
        "kind": "hygon_qwen4_full_bf16_supervised_adapter_diagnostic",
        "checkpoint_index_sha256": index_digest, "devices": placement, "projection": projected,
        "input_tokens": inputs["input_ids"].numel(), "loss": out.loss.item(),
        "step_seconds": time.monotonic() - then, "gradient_norm": gradient.norm().item(),
        "base_projection_unchanged": unchanged, "synthetic_input": True,
        "gdn_kernel_path": "transformers_pytorch_reference",
        "is_deployment_result": False,
    }, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
