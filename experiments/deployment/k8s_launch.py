#!/usr/bin/env python3
"""Reference Kubernetes/Volcano/Kueue Job builder for the 36-task deployment-proxy suite.

No credentials, private keys, or jump-host addresses are embedded. ``kubectl`` is invoked locally on
an authorized cluster client (``KUBECONFIG`` environment variable as usual).

Use ``--dry-run`` to print all 36 Job specifications without contacting a cluster (CI-safe).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path

from experiments.deployment.assemble_code import assemble

IMAGE = "harbor.sourcefind.cn:5443/hcu/admin/base/custom@sha256:e4028da0b18fdd16f07724eb8146699029f47ef5799433d178fada08e3151ad0"
NAMESPACE = os.environ.get("WTT_K8S_NAMESPACE", "gpu-infer")
KUEUE_QUEUE = os.environ.get("WTT_KUEUE_LOCALQUEUE", "lq-bw1100-infer-prod")
VOLCANO_QUEUE = os.environ.get("WTT_VOLCANO_QUEUE", "vq-bw1100-infer-prod")
NODE_POOL_LABEL = os.environ.get("WTT_NODE_POOL_SELECTOR", "fancytech.com/node-pool=bw1100")
RELAY_URL = os.environ.get("RELAY_URL", "http://wtt-relay-svc:18888/")

# Container paths in the recorded environment:
#   /model/bf16 (+ /model/bf16/tokenizer-compat) : Qwen4-35B-A3B BF16 weights
#   /model/fp8 (+ /model/fp8/tokenizer-compat)   : Qwen4-35B-A3B FP8 weights for E1/E7 vLLM server
#   /judge                                      : Qwen3-0.6B BF16 judge for inventory GATES
#   /deps/runtime                               : pinned Transformers 5.27.1 runtime overlay
#   /nvme-art/benchmark/inventory-v1            : inventory-v1 fixture + tree
#   /exp-results                                : per-pod local NVMe checkpoint mirror

VOLS = [
    {"name": "model", "hostPath": {"path": "/data/nvme/models/wtt-rsi-qwen4-bf16-v2", "type": "Directory"}},
    {"name": "deps", "hostPath": {"path": "/data/nvme/models/wtt-rsi-qwen4-bf16-runtime-v1", "type": "Directory"}},
    {"name": "judge", "hostPath": {"path": "/data/nvme/models/judge-qwen3-0.6b", "type": "Directory"}},
    {"name": "art", "hostPath": {"path": "/data/nvme/wtt-rsi-artifacts", "type": "Directory"}},
    {"name": "expres", "hostPath": {"path": "/data/nvme/wtt-exp-results", "type": "DirectoryOrCreate"}},
]
MNTS = [
    {"name": "model", "mountPath": "/model", "readOnly": True},
    {"name": "deps", "mountPath": "/deps", "readOnly": True},
    {"name": "judge", "mountPath": "/judge", "readOnly": True},
    {"name": "art", "mountPath": "/nvme-art", "readOnly": True},
    {"name": "expres", "mountPath": "/exp-results", "readOnly": False},
]

SEEDS = (13, 29, 47)
RL_ARMS = ("full", "gate", "outcome", "flat")
E4_VARIANTS = ("full", "static-tree", "no-novelty", "no-quantile", "no-weight-update", "no-adversary")


def build_task_table() -> list[dict]:
    tasks = []
    for s in SEEDS:
        tasks.append({"id": f"sft_{s}", "worker": "sft", "dcu": 2, "active_deadline": 10800,
                      "env": {"SEED": str(s)}, "after": None})
    tasks.append({"id": "e2_base", "worker": "e2", "dcu": 2, "active_deadline": 10800,
                  "env": {}, "after": None})
    for p in (0, 1):
        tasks.append({"id": f"e6_p{p}", "worker": "e6", "dcu": 1, "active_deadline": 10800,
                      "env": {"SHARD_PART": str(p), "SHARD_NPARTS": "2", "TARGET_N": "100",
                              "COLLECT_MAX_SEC": "1500"}, "after": None})
    for s in SEEDS:
        for arm in RL_ARMS:
            tasks.append({"id": f"rl_{arm}_s{s}", "worker": "rl", "dcu": 2, "active_deadline": 10800,
                          "env": {"SEED": str(s), "ARM": arm, "RL_STEPS": "16"}, "after": f"sft_{s}"})
    for v in E4_VARIANTS:
        for s in SEEDS:
            tasks.append({"id": f"e4_{v}_s{s}".replace("static-tree", "stat").replace("no-novelty", "nonov")
                          .replace("no-quantile", "noq").replace("no-weight-update", "now")
                          .replace("no-adversary", "noadv"),
                          "worker": "e4", "dcu": 2, "active_deadline": 14400,
                          "env": {"SEED": str(s), "VARIANT": v}, "after": f"sft_{s}"})
    assert len(tasks) == 36, len(tasks)
    return tasks


def k8s_job_name(task_id: str, attempts: int = 0) -> str:
    import re
    base = "wtt-" + re.sub(r"[^a-z0-9-]", "-", task_id.lower())[:34]
    name = base if attempts == 0 else f"{base}-r{attempts}"
    return name[:60].rstrip("-")


def build_job_manifest(task: dict, files: dict[str, str], node_hostname: str | None = None) -> tuple[dict, dict]:
    name = k8s_job_name(task["id"])
    lbl = {"kueue.x-k8s.io/queue-name": KUEUE_QUEUE, "app.kubernetes.io/name": name}
    cm = {"apiVersion": "v1", "kind": "ConfigMap",
          "metadata": {"name": name, "namespace": NAMESPACE, "labels": lbl}, "data": files}
    node_selector = {}
    if NODE_POOL_LABEL and "=" in NODE_POOL_LABEL:
        k, v = NODE_POOL_LABEL.split("=", 1)
        node_selector[k] = v
    if node_hostname:
        node_selector["kubernetes.io/hostname"] = node_hostname

    env = [
        {"name": "PYTHONPATH", "value": "/deps/runtime:/nvme-art:/code"},
        {"name": "HF_HUB_OFFLINE", "value": "1"},
        {"name": "GPU_MAX_HW_QUEUES", "value": "4"},
        {"name": "PYTORCH_ALLOC_CONF", "value": "pinned_max_round_threshold_mb:1024"},
        {"name": "HSA_FORCE_FINE_GRAIN_PCIE", "value": "1"},
        {"name": "RELAY_URL", "value": RELAY_URL},
    ] + [{"name": k, "value": v} for k, v in sorted(task["env"].items())]

    pg_name = pg_name_for_job(name)
    job = {
        "apiVersion": "batch/v1", "kind": "Job",
        "metadata": {"name": name, "namespace": NAMESPACE, "labels": lbl},
        "spec": {
            "suspend": True, "activeDeadlineSeconds": task["active_deadline"],
            "backoffLimit": 2, "ttlSecondsAfterFinished": 86400,
            "template": {
                "metadata": {"labels": dict(lbl), "annotations": {
                    "scheduling.volcano.sh/queue-name": VOLCANO_QUEUE,
                    # Pre-bind the deterministic PodGroup from second zero so the Job controller's
                    # async group-name patch never triggers Volcano's UpdateTask/null-jobID race.
                    "scheduling.k8s.io/group-name": pg_name,
                }},
                "spec": {
                    "restartPolicy": "Never", "schedulerName": "volcano",
                    "priorityClassName": "rc46-a-nonpreempt", "automountServiceAccountToken": False,
                    "tolerations": [{"key": "hygon.com/dcu", "operator": "Exists", "effect": "NoSchedule"}],
                    "nodeSelector": node_selector,
                    "securityContext": {},
                    "containers": [{
                        "name": "main", "image": IMAGE, "imagePullPolicy": "IfNotPresent",
                        "command": ["python3", "-u", "/code/main.py"],
                        "env": env, "securityContext": {"allowPrivilegeEscalation": False},
                        "resources": {
                            "requests": {"hygon.com/dcu": str(task["dcu"]), "cpu": "12", "memory": "128Gi"},
                            "limits": {"hygon.com/dcu": str(task["dcu"]), "cpu": "24", "memory": "230Gi"},
                        },
                        "volumeMounts": [{"name": "code", "mountPath": "/code", "readOnly": True},
                                         {"name": "shm", "mountPath": "/dev/shm"}] + MNTS,
                    }],
                    "volumes": [{"name": "code", "configMap": {"name": name}},
                                {"name": "shm", "emptyDir": {"medium": "Memory", "sizeLimit": "8Gi"}}] + VOLS,
                },
            },
        },
    }
    return cm, job


def pg_name_for_job(job_name: str) -> str:
    return ("pg-" + job_name)[:60].rstrip("-")


def build_podgroup_manifest(job_name: str) -> dict:
    """Pre-created PodGroup with minMember=1 and NO spec.minResources.

    Keeping minResources unset (nil) matters operationally on clusters with Volcano's
    ``overcommit`` plugin enabled: a non-null minResources subjects the PodGroup to the
    cluster-wide inqueueResource check (which rejects and strands PGs in phase=Pending even
    while physical cards are idle), whereas nil minResources is always admitted.
    """
    return {
        "apiVersion": "scheduling.volcano.sh/v1beta1", "kind": "PodGroup",
        "metadata": {"name": pg_name_for_job(job_name), "namespace": NAMESPACE},
        "spec": {
            "minMember": 1,
            "queue": VOLCANO_QUEUE,
            "priorityClassName": "rc46-a-nonpreempt",
        },
    }


def render_task_files(worker: str) -> dict[str, str]:
    with tempfile.TemporaryDirectory() as td:
        paths = assemble(worker, Path(td))
        return {p.name: p.read_text(encoding="utf-8") for p in paths}


def apply_kubectl(obj: dict) -> None:
    # Stream JSON directly via stdin (no shell interpolation).
    r = subprocess.run(["kubectl", "apply", "-f", "-"], input=json.dumps(obj),
                       text=True, capture_output=True, timeout=60)
    if r.returncode != 0:
        raise RuntimeError(f"kubectl apply failed for {obj['kind']}/{obj['metadata']['name']}: {r.stderr[-400:]}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true", help="Print manifests summary without contacting kubectl")
    ap.add_argument("--only", default=None, help="Comma-separated subset of task ids to submit")
    args = ap.parse_args()
    tasks = build_task_table()
    only = set(args.only.split(",")) if args.only else None
    n_jobs = 0
    for t in tasks:
        if only and t["id"] not in only:
            continue
        cm, job = build_job_manifest(t, render_task_files(t["worker"]))
        if args.dry_run:
            n_jobs += 1
            continue
        apply_kubectl(cm)
        apply_kubectl(build_podgroup_manifest(job["metadata"]["name"]))
        apply_kubectl(job)
        print("SUBMITTED", job["metadata"]["name"])
    if args.dry_run:
        print(json.dumps({"dry_run": True, "task_count": len(tasks), "rendered_jobs": n_jobs}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
