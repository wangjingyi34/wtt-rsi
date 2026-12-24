"""Measure verified single-node BF16 collectives for training capacity planning."""

from __future__ import annotations

import json
import os
from statistics import median
from time import perf_counter

import torch
from torch import distributed as dist


def main():
    world = int(os.environ["WORLD_SIZE"])
    rank = int(os.environ["RANK"])
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    if world != 8 or torch.cuda.device_count() != 8:
        raise ValueError("eight local accelerators are required")
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    try:
        profiles = []
        for size_mib in (1, 16, 64, 128):
            nbytes = size_mib * (1 << 20)
            tensor = torch.empty(nbytes // 2, dtype=torch.bfloat16, device=device)
            samples = []
            for rep in range(12):
                tensor.fill_(rank + 1)
                dist.barrier()
                torch.cuda.synchronize(device)
                started = perf_counter()
                dist.all_reduce(tensor)
                torch.cuda.synchronize(device)
                elapsed = perf_counter() - started
                if not (tensor == 36).all().item():
                    raise RuntimeError("BF16 collective payload did not match the expected sum")
                window = torch.tensor(elapsed, device=device, dtype=torch.float64)
                dist.all_reduce(window, op=dist.ReduceOp.MAX)
                if rep >= 2:
                    samples.append(window.item())
            p50 = median(samples)
            profiles.append({
                "size_mib": size_mib, "samples": len(samples), "p50_ms": 1000 * p50,
                "payload_gib_per_second": nbytes / (1 << 30) / p50,
                "max_ms": 1000 * max(samples),
            })
        if rank == 0:
            print("WTT_HCU_COLLECTIVE_PROFILE=" + json.dumps({
                "world_size": world, "backend": dist.get_backend(), "torch": torch.__version__,
                "verified_sum": 36, "profiles": profiles, "is_deployment_result": False,
            }, sort_keys=True), flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
