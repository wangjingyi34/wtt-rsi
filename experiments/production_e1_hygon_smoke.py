"""Run a short public rubric probe against a local Hygon Qwen4 server."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import subprocess
import tempfile
import time
import urllib.error
import urllib.request


CASES = (
    ("Return a JSON object with count 4.", '{"count":4}', 5),
    ("Return a JSON object with count 4.", '{"count":9}', 1),
    ("Give two facts: the object is red and round.", "It is red.", 3),
    ("Return exactly the word maple.", "maple", 5),
    ("Return exactly the word maple.", "orange", 1),
    ("Include city Paris and day Monday.", "Paris on Monday.", 5),
)
SYSTEM = (
    "Act as a rubric judge. Score whether the response fulfills the stated target. "
    "Use score 1 for a complete failure, 3 for partial completion, 5 for an exact complete answer. "
    'Return exactly one JSON object of the form {"score": integer}, without explanation.'
)


def request(url, payload=None, timeout=30):
    body = json.dumps(payload).encode() if payload else None
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def run(model_dir, model_hash, port, max_startup, precision, evaluate=None):
    base = f"http://127.0.0.1:{port}"
    bound = model_dir / "wtt-public-model-receipt.json"
    receipt = json.loads(bound.read_text())
    expected_files = {"w8a8": 34, "fp8": 55}
    if receipt["manifest_sha256"] != model_hash or receipt["files"] != expected_files[precision]:
        raise ValueError("weights must match the complete published ModelScope manifest")
    name = "wtt-qwen4-judge-smoke"
    opts = [
        "vllm", "serve", str(model_dir), "--host", "127.0.0.1", "--port", str(port),
        "--served-model-name", name, "--trust-remote-code",
        "--language-model-only", "--tokenizer-mode", "qwen4",
        "--gpu-memory-utilization", "0.85", "--max-model-len", "4096",
        "--max-num-batched-tokens", "8192", "--max-num-seqs", "128" if precision == "w8a8" else "32",
        "--safetensors-load-strategy", "eager", "--kv-cache-dtype", "fp8_e4m3",
        "--attention-config.indexer_kv_dtype", "fp8", "--attention-backend", "FLASH_ATTN",
    ]
    if precision == "w8a8":
        opts.extend([
            "--worker-extension-cls", "hcu_vllm_das.qwen4.worker_quant_audit.QuantizationAuditWorker",
            "--moe-backend", "aiter",
        ])
    with tempfile.TemporaryFile(mode="w+b") as log:
        start = time.monotonic()
        with subprocess.Popen(opts, stdout=log, stderr=log) as server:
            try:
                print("WTT_HCU_JUDGE_SERVER_STARTED", flush=True)
                while time.monotonic() - start < max_startup:
                    if server.poll() is not None:
                        log.seek(0)
                        lines = log.read().decode(errors="replace").splitlines()
                        for line in lines[-240:]:
                            print("WTT_SERVER_DIAGNOSTIC", line[:300], flush=True)
                        raise RuntimeError("pinned judge runtime exited before readiness")
                    try:
                        request(base + "/v1/models", timeout=4)
                        break
                    except (TimeoutError, urllib.error.URLError, ValueError):
                        time.sleep(4)
                else:
                    raise TimeoutError("pinned judge runtime did not become ready")
                boot = time.monotonic() - start
                if evaluate is not None:
                    return evaluate(base, name, boot)
                calls = []
                for seed in (13, 29, 47):
                    for seq, (goal, answer, truth) in enumerate(CASES):
                        then = time.monotonic()
                        result = request(base + "/v1/chat/completions", {
                            "model": name,
                            "messages": [{"role": "system", "content": SYSTEM},
                                         {"role": "user", "content": f"Target: {goal}\nResponse: {answer}"}],
                            "temperature": 0.7, "max_tokens": 50, "seed": seed,
                            "chat_template_kwargs": {"reasoning_effort": "off"},
                        }, timeout=80)
                        raw = result["choices"][0]["message"]["content"] or ""
                        m = re.fullmatch(r'\s*\{\s*"score"\s*:\s*([1-5])\s*\}\s*', raw)
                        calls.append({
                            "case": seq, "seed": seed, "seconds": time.monotonic()-then,
                            "parsed_score": int(m.group(1)) if m else None, "public_fixture_label": truth,
                            "usage": result.get("usage", {}),
                        })
                agreement = Counter(call["parsed_score"] == call["public_fixture_label"] for call in calls)
                return {"kind": "hygon_qwen4_public_judge_smoke", "is_deployment_result": False,
                        "precision": precision,
                        "weights_manifest_sha256": model_hash, "production_traces_sent": False,
                        "startup_seconds": boot, "parsed_calls": sum(c["parsed_score"] is not None for c in calls),
                        "fixture_score_matches": agreement[True], "calls": calls}
            finally:
                server.terminate()
                try:
                    server.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    server.kill()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("model_hash")
    parser.add_argument("--port", default=18791, type=int)
    parser.add_argument("--max-startup", default=900, type=int)
    parser.add_argument("--precision", choices=("w8a8", "fp8"), default="w8a8")
    args = parser.parse_args()
    print("WTT_HCU_JUDGE_RECEIPT=" + json.dumps(run(args.model_dir, args.model_hash, args.port,
                                                  args.max_startup, args.precision), sort_keys=True), flush=True)
