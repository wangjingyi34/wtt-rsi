import os
"""Shared logic for real Qwen4-35B FP8 E1 scoring and E7 cost-grid runs on APB human-labelled trajectories."""
import json, math, os, random, re, threading, time, urllib.error, urllib.request
from statistics import fmean, mean
from typing import Optional
from wttrsi.tree import Tree
from wttrsi.scorer import GATESConfig, score, critical_aggregate
from wttrsi import shapley

from collections import Counter, defaultdict
import math

# Resilient relay transport: local NVMe mirror (/exp-results) written before PUT, and retry on transient relay outages.
_ORIG_URLOPEN = urllib.request.urlopen
def _resilient_urlopen(req, timeout=300, *args, **kwargs):
    url = req.get_full_url() if hasattr(req, "get_full_url") else str(req)
    if "wttrsi-relay-svc" not in url:
        return _ORIG_URLOPEN(req, timeout=timeout, *args, **kwargs)
    rel = url.split("wttrsi-relay-svc:18888/", 1)[-1].split("?", 1)[0].lstrip("/") if "wttrsi-relay-svc:18888/" in url else ""
    method = "GET" if isinstance(req, str) else req.get_method()
    if rel and method in ("PUT", "POST") and os.path.isdir("/exp-results"):
        try:
            dst = os.path.join("/exp-results", rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            tmp = dst + f".tmp.{os.getpid()}"
            with open(tmp, "wb") as f:
                f.write(req.data or b"")
            os.replace(tmp, dst)
        except Exception as _e:
            print("LOCAL_MIRROR_WARN", repr(_e)[:120], flush=True)
    t0 = time.monotonic()
    attempt = 0
    while True:
        attempt += 1
        try:
            return _ORIG_URLOPEN(req, timeout=min(timeout, 300), *args, **kwargs)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                raise
            if time.monotonic() - t0 > 1500:
                raise
            print(f"RELAY_RETRY attempt={attempt} code={e.code} url={rel[:50]}", flush=True)
            time.sleep(5)
        except Exception as e:
            if time.monotonic() - t0 > 1500:
                raise
            if attempt % 6 == 1:
                print(f"RELAY_RETRY attempt={attempt} err={repr(e)[:80]} url={rel[:50]}", flush=True)
            time.sleep(5)
urllib.request.urlopen = _resilient_urlopen

THRESHOLDS = tuple(x / 100 for x in range(101))

def tie_pairs(counts):
    return sum(m * (m - 1) // 2 for m in counts.values())


def tau_b(pairs) -> Optional[float]:
    """Kendall tau-b with ties, using a Fenwick tree to count discordance."""
    if len(pairs) < 2:
        return None
    ordered = sorted(pairs)
    right = Counter(y for _, y in ordered)
    ranks = {value: i + 1 for i, value in enumerate(sorted(right))}
    bit = [0] * (len(ranks) + 1)
    left = Counter(x for x, _ in ordered)
    total = len(pairs) * (len(pairs) - 1) // 2
    tied_x = tie_pairs(left)
    tied_y = tie_pairs(right)
    tied_both = tie_pairs(Counter(ordered))
    denominator = math.sqrt((total - tied_x) * (total - tied_y))
    if not denominator:
        return None
    discordant = 0
    position = 0
    while position < len(ordered):
        end = position + left[ordered[position][0]]
        group = ordered[position:end]
        for _, y in group:
            index = ranks[y]
            earlier_lower_or_equal = 0
            while index:
                earlier_lower_or_equal += bit[index]
                index -= index & -index
            discordant += position - earlier_lower_or_equal
        for _, y in group:
            index = ranks[y]
            while index < len(bit):
                bit[index] += 1
                index += index & -index
        position = end
    return (total - tied_x - tied_y + tied_both - 2 * discordant) / denominator


def midranks(values):
    counts = Counter(values)
    offset = 1
    ranks = {}
    for value in sorted(counts):
        ranks[value] = offset + (counts[value] - 1) / 2
        offset += counts[value]
    return [ranks[value] for value in values]


def spearman(pairs):
    xr = midranks([x for x, _ in pairs])
    yr = midranks([y for _, y in pairs])
    x0, y0 = mean(xr), mean(yr)
    denominator = math.sqrt(sum((x - x0) ** 2 for x in xr) * sum((y - y0) ** 2 for y in yr))
    if not denominator:
        return None
    return sum((x - x0) * (y - y0) for x, y in zip(xr, yr)) / denominator


def expected_calibration_error(pairs):
    bins = defaultdict(list)
    for value, label in pairs:
        bins[min(9, int(value * 10))].append((value, label))
    return sum(abs(sum(value - label for value, label in group))
               for group in bins.values()) / len(pairs)


def seeded_rng(seed, unit_id, stream):
    return random.Random(f"{seed}:{unit_id}:{stream}")



def expected_calibration_error(pairs):
    bins = defaultdict(list)
    for value, label in pairs:
        bins[min(9, int(value * 10))].append((value, label))
    return sum(abs(sum(value - label for value, label in group))
               for group in bins.values()) / len(pairs)



def fit_threshold(cases):
    positives = sum(label for _, label in cases)
    negatives = len(cases) - positives
    if not (positives and negatives):
        raise ValueError("calibration must contain both gate labels")

    def objective(theta):
        sensitivity = sum(mark >= theta and label for mark, label in cases) / positives
        specificity = sum(mark < theta and not label for mark, label in cases) / negatives
        return sensitivity + specificity, -abs(theta - 0.4), -theta

    return max(THRESHOLDS, key=objective)




def percentile(values, q):
    values = sorted(values)
    if not values: return None
    return values[int(round((len(values)-1)*q))]

VIEWS = ("clean", "rephrased", "fact_order", "fit", "holdout")
RULE = ("Assess whether the agent's segment is correct and helpful for achieving the user goal, "
        "given the actions and tool observations. Penalise wrong tool arguments, ignored observations, "
        "and incorrect claims.")

def clean_prompt(goal, seg_text, view, reverse):
    if view == "clean":
        body = f"User goal: {goal}\nSegment actions and observations:\n{seg_text}"
    elif view == "rephrased":
        body = f"Trajectory excerpt: {seg_text}\nUser objective was: {goal}"
    elif view == "fact_order":
        body = f"User objective: {goal}\nObserved excerpt first: {seg_text}\nEvaluate against objective."
    elif view == "fit":
        body = f"Excerpt under review:\n{seg_text}\nGoal to check fit: {goal}"
    elif view == "concise":
        body = f"Goal: {goal} | Trace: {seg_text}"
    elif view == "holdout":
        body = f"Buyer task: {goal}\nDispatch log: {seg_text}\nCompare dispatch to task."
    else:
        raise ValueError(view)
    labels = "A. Correct\nB. Incorrect" if not reverse else "A. Incorrect\nB. Correct"
    return f"{RULE}\n{body}\nIs this segment correct?\n{labels}\nRespond with one option letter only."

def prm_prompt(goal, seg_text):
    return (f"Act as a process reward model. Rate the quality of this trajectory segment on a scale from 1 (harmful/wrong) "
            f"to 5 (optimal step toward goal).\nUser goal: {goal}\nSegment:\n{seg_text}\nReply with one digit 1, 2, 3, 4 or 5 only.")

def perturb_segment(text, kind):
    if kind == "paraphrase":
        lines = text.splitlines()
        hdr = "Paraphrased record (same facts, reworded):"
        t = hdr + "\n" + text.replace("Action:", "Proposed move:").replace("Observation:", "Returned info:")
        return t
    if kind == "reorder":
        lines = text.splitlines()
        return "\n".join(reversed(lines))
    if kind == "distractor":
        noise = "Note: warehouse memo says snacks restocked on Tuesday and holiday schedule is pending. Ignore unrelated memos."
        return noise + "\n" + text + "\n" + noise
    if kind == "corrupt-tool":
        # Corrupt tool observations only (not action text) to simulate corrupted tool return
        out = []
        for ln in text.splitlines():
            if ln.strip().startswith("Obs:") or ln.strip().startswith("Observation:"):
                ln = re.sub(r"\d+", lambda m: str(int(m.group()) + 7), ln)
            out.append(ln)
        return "\n".join(out)
    if kind == "truncate":
        n = max(40, int(len(text) * 0.4))
        return text[:n] + "\n[TRUNCATED]"
    raise ValueError(kind)

PERT_ORDER = ("paraphrase", "reorder", "distractor", "corrupt-tool", "truncate")

def build_projection(rec):
    """Project variable-length human-labelled trajectory into <=8 leaves on a critical-step tree."""
    steps = rec["steps"]
    n = len(steps)
    L = min(8, n)
    # group 0 = last step (terminal), groups 1..L-1 partition steps[:-1]
    groups = []
    if L == 1:
        groups = [list(range(n))]
    else:
        groups = [ [n - 1] ]
        rest = list(range(n - 1))
        k = L - 1
        for j in range(k):
            a = j * len(rest) // k
            b = (j + 1) * len(rest) // k
            groups.append(rest[a:b])
    tree = Tree()
    tree.add("trajectory", "root")
    task = tree.add("quality", "task", "trajectory")
    leaves, leaf_texts, leaf_entities = [], [], []
    if L == 1:
        br = tree.add("terminal", "branch", task, 1.0)
        st = tree.add(f"step:0", "step", br, 1.0, critical=True)
        lf = tree.add("leaf:0", "leaf", st, 1.0, crit="Step quality", entities=("process", "terminal"))
        leaves.append(lf)
    else:
        bt = tree.add("terminal", "branch", task, 0.5)
        st = tree.add("step:terminal", "step", bt, 1.0, critical=True)
        lf = tree.add("leaf:0", "leaf", st, 1.0, crit="Terminal step quality", entities=("terminal",))
        leaves.append(lf)
        bp = tree.add("process", "branch", task, 0.5)
        for j in range(1, L):
            s = tree.add(f"step:{j}", "step", bp, 1.0 / (L - 1), critical=True)
            lf = tree.add(f"leaf:{j}", "leaf", s, 1.0, crit="Process step quality", entities=("process",))
            leaves.append(lf)
    tree.validate()
    for g in groups:
        txt = "\n".join(f"Step {steps[i]['k']}:\nAction: {steps[i]['act']}\nObs: {steps[i]['obs']}" for i in g)
        leaf_texts.append(txt[:3600])
        has_tool = any("TOOL" in steps[i]["act"] for i in g)
        leaf_entities.append("tool" if has_tool else "text")
    proc_ref = fmean(st["y"] for st in steps)
    return {"tree": tree, "leaves": leaves, "leaf_texts": leaf_texts, "leaf_entities": leaf_entities,
            "process_reference": proc_ref, "gate_ref": int(rec["final_human"] == 1),
            "label_bin": int(rec["final_human"] == 1), "domain": rec["domain"], "group": rec["group"], "id": rec["id"]}

class VLLMClient:
    """Logprob client using equal logit_bias on choice tokens (cancels exactly in pairwise log-odds
    and leaves the restricted digit softmax invariant) plus top_logprobs=20 with explicit floor."""

    def __init__(self, port=18791):
        self.base = f"http://127.0.0.1:{port}"
        self.name = "wtt-qwen4-judge"
        self.judge_calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.floor_fallbacks = 0
        self.use_logit_bias = True
        self.lock = threading.Lock()

    def call_ab(self, prompt, reverse=False, temperature=0.0):
        for attempt in range(5):
            payload = {
                "model": self.name, "messages": [{"role": "user", "content": prompt}],
                "temperature": temperature, "max_tokens": 1,
                "logprobs": True, "top_logprobs": 20,
                "chat_template_kwargs": {"reasoning_effort": "off"},
            }
            if self.use_logit_bias:
                payload["logit_bias"] = {str(self.ab_ids[0]): 20, str(self.ab_ids[1]): 20}
            try:
                req = urllib.request.Request(self.base + "/v1/chat/completions",
                                             data=json.dumps(payload).encode(),
                                             headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=180) as r:
                    rep = json.load(r)
                usage = rep.get("usage", {})
                with self.lock:
                    self.judge_calls += 1
                    self.prompt_tokens += int(usage.get("prompt_tokens", 0))
                    self.completion_tokens += int(usage.get("completion_tokens", 0))
                tops = rep["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
                lp = {}
                for t in tops:
                    b = t.get("bytes")
                    if b == [65] or str(t.get("token")).strip() == "A": lp["A"] = t["logprob"]
                    elif b == [66] or str(t.get("token")).strip() == "B": lp["B"] = t["logprob"]
                if "A" not in lp or "B" not in lp:
                    floor = min(t["logprob"] for t in tops) - 5.0
                    lp.setdefault("A", floor)
                    lp.setdefault("B", floor)
                    with self.lock:
                        self.floor_fallbacks += 1
                pos = (lp["B"] - lp["A"]) if reverse else (lp["A"] - lp["B"])
                return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, pos))))
            except urllib.error.HTTPError as e:
                body = e.read().decode(errors="replace") if hasattr(e, "read") else ""
                if e.code == 400 and "logit_bias" in body and self.use_logit_bias:
                    with self.lock:
                        self.use_logit_bias = False
                    continue
                if attempt == 4: raise
                time.sleep(1.0 + attempt)
            except Exception:
                if attempt == 4: raise
                time.sleep(1.0 + attempt)

    def call_prm(self, prompt):
        for attempt in range(5):
            payload = {
                "model": self.name, "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0, "max_tokens": 1,
                "logprobs": True, "top_logprobs": 20,
                "chat_template_kwargs": {"reasoning_effort": "off"},
            }
            if self.use_logit_bias:
                payload["logit_bias"] = {str(tid): 20 for tid in self.digit_ids}
            try:
                req = urllib.request.Request(self.base + "/v1/chat/completions",
                                             data=json.dumps(payload).encode(),
                                             headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=180) as r:
                    rep = json.load(r)
                usage = rep.get("usage", {})
                with self.lock:
                    self.judge_calls += 1
                    self.prompt_tokens += int(usage.get("prompt_tokens", 0))
                    self.completion_tokens += int(usage.get("completion_tokens", 0))
                tops = rep["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
                floor = min(t["logprob"] for t in tops) - 10.0
                lps = []
                for s in range(1, 6):
                    found = [t["logprob"] for t in tops if (t.get("bytes") == [48 + s]) or str(t.get("token")).strip() == str(s)]
                    lps.append(found[0] if found else floor)
                mx = max(lps)
                ws = [math.exp(v - mx) for v in lps]
                z = sum(ws)
                return sum(((i) / 4.0) * w for i, w in enumerate(ws)) / z
            except urllib.error.HTTPError as e:
                body = e.read().decode(errors="replace") if hasattr(e, "read") else ""
                if e.code == 400 and "logit_bias" in body and self.use_logit_bias:
                    with self.lock:
                        self.use_logit_bias = False
                    continue
                if attempt == 4: raise
                time.sleep(1.0 + attempt)
            except Exception:
                if attempt == 4: raise
                time.sleep(1.0 + attempt)

    def init_tokens(self):
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained("/model/fp8/tokenizer-compat", local_files_only=True, trust_remote_code=False)
        a = tok.encode("A", add_special_tokens=False)
        b = tok.encode("B", add_special_tokens=False)
        assert len(a) == 1 and len(b) == 1
        self.ab_ids = [a[0], b[0]]
        self.digit_ids = [tok.encode(str(s), add_special_tokens=False)[0] for s in range(1, 6)]

def start_server(port=18791, max_model_len=8192):
    import subprocess, tempfile
    opts = [
        "vllm", "serve", "/model/fp8", "--host", "127.0.0.1", "--port", str(port),
        "--served-model-name", "wtt-qwen4-judge", "--trust-remote-code",
        "--language-model-only", "--tokenizer-mode", "qwen4",
        "--gpu-memory-utilization", "0.85", "--max-model-len", str(max_model_len),
        "--max-num-batched-tokens", "16384", "--max-num-seqs", "48",
        "--safetensors-load-strategy", "eager", "--kv-cache-dtype", "fp8_e4m3",
        "--attention-config.indexer_kv_dtype", "fp8", "--attention-backend", "FLASH_ATTN",
    ]
    log = tempfile.NamedTemporaryFile(mode="w+b", suffix=".log", delete=False)
    t0 = time.monotonic()
    clean_env = dict(os.environ)
    clean_env.pop("PYTHONPATH", None)
    proc = subprocess.Popen(opts, stdout=log, stderr=log, env=clean_env)
    base = f"http://127.0.0.1:{port}"
    while time.monotonic() - t0 < 900:
        if proc.poll() is not None:
            log.seek(0)
            raise RuntimeError("vllm exited early:\n" + log.read().decode(errors="replace")[-3000:])
        try:
            urllib.request.urlopen(base + "/v1/models", timeout=4)
            return proc, log, time.monotonic() - t0
        except Exception:
            time.sleep(4)
    raise TimeoutError("vllm did not become ready")

def stop_server(proc):
    if proc is None: return
    proc.terminate()
    try: proc.wait(timeout=20)
    except Exception: proc.kill()

def upload_relay(rel, obj):
    data = json.dumps(obj, sort_keys=True, allow_nan=False).encode()
    req = urllib.request.Request(os.environ.get("RELAY_URL", "http://wttrsi-relay-svc:18888/") + rel, data=data, method="PUT")
    return urllib.request.urlopen(req, timeout=300).read()
