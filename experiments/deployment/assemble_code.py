#!/usr/bin/env python3
"""Assemble the exact ``/code`` ConfigMap payload for each deployment-proxy worker.

Pure standard library; no GPU or Kubernetes client needed. Workers import shared modules by bare
module name (e.g. ``import bf16_common as B``, ``import e1_projection as P``), so assembling a flat
directory that is mounted at ``/code`` reproduces the training-job container layout.

Usage::

    python3 -m experiments.deployment.assemble_code --worker rl --out-dir /tmp/wtt-code-rl
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP_DIR = HERE.parent  # experiments/

WORKER_FILES = {
    "sft": "sft_worker.py",
    "rl": "rl_worker.py",
    "e4": "e4_worker.py",
    "e6": "e6_worker.py",
    "e1": "e1_worker.py",
    "e2": "e2_worker.py",
    "e7": "e7_worker.py",
}

# Shared files mapped to their canonical location in this repository.
SHARED_FILES = {
    "bf16_common.py": HERE / "bf16_common.py",
    "fast_moe.py": HERE / "fast_moe.py",
    "toolinv_env.py": EXP_DIR / "toolinv_env.py",
    "e1_projection.py": EXP_DIR / "e1_projection.py",
    "e1e7_common.py": HERE / "e1e7_common.py",
}

# Modules required at import/run time by each worker inside ``/code``.
WORKER_REQUIRES = {
    "sft": ["bf16_common.py", "fast_moe.py", "toolinv_env.py"],
    "rl": ["bf16_common.py", "fast_moe.py", "toolinv_env.py"],
    "e4": ["bf16_common.py", "fast_moe.py", "toolinv_env.py"],
    "e6": ["bf16_common.py", "fast_moe.py", "toolinv_env.py"],
    "e1": ["e1e7_common.py", "e1_projection.py"],
    "e2": ["bf16_common.py", "fast_moe.py", "toolinv_env.py"],
    "e7": ["e1e7_common.py", "e1_projection.py"],
}


def assemble(worker: str, out_dir: Path) -> list[Path]:
    if worker not in WORKER_FILES:
        raise ValueError(f"unknown worker {worker!r}; expected one of {sorted(WORKER_FILES)}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    main_src = HERE / WORKER_FILES[worker]
    main_dst = out_dir / "main.py"
    shutil.copyfile(main_src, main_dst)
    written.append(main_dst)
    for rel_name in WORKER_REQUIRES[worker]:
        src = SHARED_FILES[rel_name]
        if not src.is_file():
            raise FileNotFoundError(f"missing shared module {src}")
        dst = out_dir / rel_name
        shutil.copyfile(src, dst)
        written.append(dst)
    return written


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--worker", required=True, choices=sorted(WORKER_FILES))
    ap.add_argument("--out-dir", required=True, type=Path)
    args = ap.parse_args()
    files = assemble(args.worker, args.out_dir)
    for f in files:
        print(f)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
