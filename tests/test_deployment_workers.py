"""Offline tests for deployment worker packaging and K8s Job manifest assembly.

No GPU, torch, kubectl, or network access is required.
"""
from __future__ import annotations

import json
import py_compile
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from experiments.deployment.assemble_code import (  # noqa: E402
    WORKER_FILES,
    assemble,
)
from experiments.deployment.k8s_launch import (  # noqa: E402
    build_job_manifest,
    build_podgroup_manifest,
    build_task_table,
    pg_name_for_job,
    render_task_files,
)

SENSITIVE_RE = re.compile(
    r"(\b(?:192\.168|10|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}\b"
    r"|\b81\.70\.\d{1,3}\.\d{1,3}\b"
    r"|BEGIN [A-Z ]*PRIVATE KEY|\.pem\b)",
    re.I,
)


class DeploymentPackagingTest(unittest.TestCase):
    def test_all_seven_workers_assemble_and_compile(self) -> None:
        self.assertEqual(set(WORKER_FILES), {"sft", "rl", "e4", "e6", "e1", "e2", "e7"})
        for worker in sorted(WORKER_FILES):
            with self.subTest(worker=worker), tempfile.TemporaryDirectory() as td:
                out = Path(td)
                written = assemble(worker, out)
                names = {p.name for p in written}
                self.assertIn("main.py", names)
                for p in written:
                    self.assertTrue(p.is_file())
                    py_compile.compile(str(p), doraise=True)
                    text = p.read_text(encoding="utf-8")
                    self.assertIsNone(SENSITIVE_RE.search(text), f"{worker}:{p.name} contains sensitive pattern")

    def test_task_table_and_manifests(self) -> None:
        tasks = build_task_table()
        self.assertEqual(len(tasks), 36)
        self.assertEqual(sum(1 for t in tasks if t["worker"] == "rl"), 12)
        self.assertEqual(sum(1 for t in tasks if t["worker"] == "e4"), 18)
        ids = [t["id"] for t in tasks]
        self.assertEqual(len(ids), len(set(ids)))
        for t in tasks:
            files = render_task_files(t["worker"])
            cm, job = build_job_manifest(t, files)
            self.assertEqual(cm["kind"], "ConfigMap")
            self.assertEqual(job["kind"], "Job")
            self.assertTrue(job["spec"]["suspend"])
            self.assertIsNone(job["spec"]["template"]["spec"]["nodeSelector"].get("kubernetes.io/hostname"))
            ann = job["spec"]["template"]["metadata"]["annotations"]
            pg_name = pg_name_for_job(job["metadata"]["name"])
            self.assertEqual(ann["scheduling.k8s.io/group-name"], pg_name)
            self.assertEqual(job["spec"]["template"]["spec"]["schedulerName"], "volcano")
            pg = build_podgroup_manifest(job["metadata"]["name"])
            self.assertEqual(pg["metadata"]["name"], pg_name)
            self.assertEqual(pg["spec"]["minMember"], 1)
            self.assertIsNone(pg["spec"].get("minResources"))
            req = job["spec"]["template"]["spec"]["containers"][0]["resources"]["requests"]
            self.assertEqual(req["hygon.com/dcu"], str(t["dcu"]))
            blob = json.dumps([cm, job, pg])
            self.assertIsNone(SENSITIVE_RE.search(blob))

    def test_cli_dry_run(self) -> None:
        r = subprocess.run(
            [sys.executable, "-m", "experiments.deployment.k8s_launch", "--dry-run"],
            cwd=str(ROOT), capture_output=True, text=True, timeout=120,
        )
        self.assertEqual(r.returncode, 0, r.stderr[-500:])
        last = json.loads(r.stdout.strip().splitlines()[-1])
        self.assertTrue(last["dry_run"])
        self.assertEqual(last["task_count"], 36)
        self.assertEqual(last["rendered_jobs"], 36)


if __name__ == "__main__":
    unittest.main()
