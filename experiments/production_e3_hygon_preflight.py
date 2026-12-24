"""Verify eight-device BF16 sharded optimisation on a synthetic task."""

from __future__ import annotations

import json
import os

import torch
from torch import distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel, MixedPrecision


def run():
    rank, local_rank, world_size = (int(os.environ[key]) for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE"))
    if world_size != 8 or torch.cuda.device_count() != 8:
        raise RuntimeError("this preflight requires eight visible accelerators")
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    dist.init_process_group("nccl", device_id=device)
    try:
        collective = torch.tensor(float(rank + 1), device=device)
        dist.all_reduce(collective)
        if collective.item() != 36:
            raise RuntimeError("eight-rank all-reduce returned an incorrect sum")

        torch.manual_seed(31415)
        model = FullyShardedDataParallel(
            torch.nn.Linear(64, 64, bias=False),
            device_id=device,
            mixed_precision=MixedPrecision(param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16),
        )
        optimiser = torch.optim.SGD(model.parameters(), lr=0.4)
        inputs = torch.randn(16, 64, device=device)
        target = 0.5 * inputs
        losses = []
        for _ in range(6):
            optimiser.zero_grad(set_to_none=True)
            output = model(inputs)
            if output.dtype != torch.bfloat16:
                raise RuntimeError("sharded forward did not produce BF16 output")
            loss = (output.float() - target).square().mean()
            loss.backward()
            for parameter in model.parameters():
                if parameter.grad is None or not parameter.grad.isfinite().all().item():
                    raise RuntimeError(f"non-finite or missing gradient on rank {rank}")
            optimiser.step()
            mean = loss.detach().clone()
            dist.all_reduce(mean, op=dist.ReduceOp.SUM)
            losses.append(mean.item() / world_size)

        if losses[-1] >= losses[0]:
            raise RuntimeError("synthetic BF16 optimisation did not decrease loss")
        if rank == 0:
            print("WTT_E3_HCU_PREFLIGHT=" + json.dumps({
                "kind": "hygon_e3_eight_device_bf16_fsdp_preflight",
                "world_size": world_size, "verified_all_reduce_sum": 36, "torch": str(torch.__version__),
                "training_steps": len(losses), "mean_losses": losses, "synthetic": True,
                "full_model_training": False, "is_deployment_result": False,
            }, sort_keys=True), flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    run()
