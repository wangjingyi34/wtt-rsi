import json, os, sys, time
sys.path.insert(0, "/nvme-art")

from concurrent.futures import ThreadPoolExecutor
import e1e7_common as C
import e1_projection as P
from statistics import fmean
from wttrsi.tree import Tree
from wttrsi.scorer import GATESConfig, score

PART = int(os.environ.get("SHARD_PART", "0"))
NPARTS = int(os.environ.get("SHARD_NPARTS", "2"))
KS = (1, 3, 5, 9)
BS = (0, 0.25, 0.5, 1.0)
MS = ("4", "8", "per-leaf")
GRID = [(k, b, m) for k in KS for b in BS for m in MS]
THETA = 0.40

def segment_partition(proj, m):
    leaves = proj["leaves"]
    n = len(leaves)
    if m == "per-leaf":
        groups = [[l] for l in leaves]
    else:
        cap = int(m)
        g = min(cap, n)
        groups = [leaves[i*n//g:(i+1)*n//g] for i in range(g)]
    tree = Tree()
    tree.add("trajectory", "root")
    task = tree.add("quality", "task", "trajectory")
    seg_ids = []
    seg_texts = {}
    pi_orig = proj["tree"].shares(leaves)
    W_orig = {l: proj["tree"].W(l) for l in leaves}
    for i, grp in enumerate(groups):
        br = tree.add(f"segbranch:{i}", "branch", task, 1.0)
        st = tree.add(f"segstep:{i}", "step", br, 1.0, critical=True)
        sid = tree.add(f"seg:{i}", "leaf", st, 1.0, crit="Segment quality", entities=("process",))
        seg_ids.append(sid)
        leaf_text_map = dict(zip(leaves, proj["leaf_texts"]))
        seg_texts[sid] = "\n".join(leaf_text_map[l] for l in grp)[:5000]
    tot_w = sum(sum(W_orig[l] for l in grp) for grp in groups)
    for i, grp in enumerate(groups):
        w = sum(W_orig[l] for l in grp) / tot_w
        tree.nodes[f"segbranch:{i}"].weight = w
        tree.nodes[f"segstep:{i}"].weight = 1.0
        tree.nodes[f"seg:{i}"].weight = 1.0
    tree.validate()
    return tree, seg_ids, seg_texts

def eval_one_traj(idx, proj, goal, K, B, m, ab_ids, digit_ids):
    t0 = time.perf_counter()
    client = C.VLLMClient(port=18791)
    client.ab_ids = ab_ids
    client.digit_ids = digit_ids
    stree, seg_ids, seg_texts = segment_partition(proj, m)
    nseg = len(seg_ids)
    TEMPLATES = [(v, r) for v in ("clean", "rephrased", "fact_order", "fit", "concise") for r in (False, True)]
    offset = (idx * 3) % len(TEMPLATES)
    tasks = []
    for i, sid in enumerate(seg_ids):
        for kk in range(K):
            tasks.append(("clean", i, kk, P.prm_view_prompt(goal, seg_texts[sid], kk), kk))
    pi_seg = stree.shares(seg_ids)
    order_s = sorted(range(nseg), key=lambda i: (-pi_seg[seg_ids[i]], i))
    tmap = {
        "paraphrase": order_s[:1],
        "reorder": order_s[:min(2, nseg)],
        "distractor": order_s[min(1, nseg-1):min(1, nseg-1)+1],
        "corrupt-tool": order_s[:min(3, nseg)],
        "truncate": [order_s[-1]],
    }
    sel_probes = []
    for kind in C.PERT_ORDER:
        A = tmap[kind]
        cost = min(1.0, max(0.0, sum(pi_seg[seg_ids[i]] for i in A)))
        if cost <= B + 1e-12:
            sel_probes.append((kind, A, cost))
            for i in A:
                ptxt = C.perturb_segment(seg_texts[seg_ids[i]], kind)
                tasks.append(("probe", (kind, i), 0, P.prm_view_prompt(goal, ptxt, 0), 0))
    with ThreadPoolExecutor(max_workers=12) as ex:
        vals = list(ex.map(lambda t: client.call_prm(t[3]), tasks))
    clean_draws = {sid: [0.0]*K for sid in seg_ids}
    probe_acc = {}
    for t, val in zip(tasks, vals):
        if t[0] == "clean":
            clean_draws[seg_ids[t[1]]][t[2]] = val
        else:
            key = (t[1][0], t[1][1])
            probe_acc[key] = [val]
    clean_mean = {sid: sum(clean_draws[sid])/len(clean_draws[sid]) for sid in seg_ids}
    perts = [{"name": "no-attack", "leaves": [], "cost": 0.0, "values": dict(clean_mean)}]
    for kind, A, cost in sel_probes:
        vmap = dict(clean_mean)
        for i in A:
            arr = probe_acc[(kind, i)]
            vmap[seg_ids[i]] = sum(arr)/len(arr)
        perts.append({"name": kind, "leaves": [seg_ids[i] for i in A], "cost": cost, "values": vmap})
    cfg = GATESConfig(K=K, beta=0.5, lam=0.5, B=B, theta=THETA, T=200, seed=13)
    segs_shap = {i: [sid] for i, sid in enumerate(seg_ids)}
    res = score(stree, seg_ids, clean_draws, cfg, perturbations=perts, segments=segs_shap, exact_credit=(nseg <= 8))
    dt = time.perf_counter() - t0
    return {"SG": res.SG, "ref": proj["process_reference"], "dt": dt,
            "calls": client.judge_calls, "pt": client.prompt_tokens, "ct": client.completion_tokens}

def main():
    t_start = time.monotonic()
    import urllib.request
    bundle = json.loads(urllib.request.urlopen(os.environ.get("RELAY_URL", "http://wttrsi-relay-svc:18888/") + "apb_bundle.json", timeout=300).read().decode())
    test80 = bundle["test"][:80]
    assert len(test80) == 80, len(test80)
    FMT = os.environ.get("LEAF_FMT", "compact_ao")
    projs = [P.build_projection_v2(r, fmt=FMT, max_leaves=8) for r in test80]
    goals = [r["goal"] for r in test80]

    proc, log, boot = C.start_server(port=18791, max_model_len=8192)
    print(f"E7_SERVER_READY boot_s={boot:.1f} part={PART}", flush=True)
    import pathlib
    RUN_TAG = os.environ.get("RUN_TAG", "E7v7")
    os.makedirs(f"/exp-results/{RUN_TAG}", exist_ok=True)
    CKPT_E7 = f"/exp-results/{RUN_TAG}/ckpt_part{PART}.json"
    ckpt_map = {}
    if pathlib.Path(CKPT_E7).is_file():
        try:
            for r in json.loads(pathlib.Path(CKPT_E7).read_text()):
                ckpt_map[(r["K"], r["B"], r["m"])] = r
        except Exception:
            pass
    rows_out = []
    try:
        tmp_c = C.VLLMClient(port=18791)
        tmp_c.init_tokens()
        ab_ids, digit_ids = tmp_c.ab_ids, tmp_c.digit_ids
        p_s = tmp_c.call_ab("Rule: 2+2=4.\n2+2 equals 4.\nIs this correct?\nA. Correct\nB. Incorrect\nRespond with one option letter only.")
        print("E7_SANITY_P=" + str(round(p_s, 4)), flush=True)
        for gi, (K, B, m) in enumerate(GRID):
            if gi % NPARTS != PART:
                continue
            key_e7 = (str(K), str(B), m)
            if key_e7 in ckpt_map:
                rows_out.append(ckpt_map[key_e7])
                print("E7_POINT_RESUMED=" + json.dumps(ckpt_map[key_e7], sort_keys=True), flush=True)
                continue
            t_point0 = time.monotonic()
            # 6 concurrent trajectories x 12 concurrent calls each = <=72 concurrent requests
            with ThreadPoolExecutor(max_workers=6) as ex:
                outs = list(ex.map(lambda args: eval_one_traj(*args, K, B, m, ab_ids, digit_ids),
                                   [(i, p, g) for i, (p, g) in enumerate(zip(projs, goals))]))
            latencies = sorted(o["dt"] for o in outs)
            p50 = latencies[int(0.5*(len(latencies)-1))]
            p95 = latencies[int(0.95*(len(latencies)-1))]
            tb = C.tau_b([(o["SG"], o["ref"]) for o in outs])
            row = {"K": str(K), "B": str(B), "m": m,
                   "judge_calls": sum(o["calls"] for o in outs),
                   "prompt_tokens": sum(o["pt"] for o in outs),
                   "completion_tokens": sum(o["ct"] for o in outs),
                   "latency_p50_s": round(p50, 6), "latency_p95_s": round(p95, 6),
                   "tau_b": round(tb, 6) if tb is not None else 0.0,
                   "wall_point_s": round(time.monotonic()-t_point0, 1)}
            rows_out.append(row)
            if os.path.isdir("/exp-results"):
                os.makedirs(os.path.dirname(CKPT_E7), exist_ok=True)
                pathlib.Path(CKPT_E7 + ".tmp").write_text(json.dumps(rows_out, allow_nan=False))
                os.replace(CKPT_E7 + ".tmp", CKPT_E7)
            print("E7_POINT=" + json.dumps(row, sort_keys=True), flush=True)
        C.upload_relay(f"results/{RUN_TAG}/part{PART}.json", {"part": PART, "rows": rows_out, "fmt": FMT, "boot_seconds": boot,
                                                       "total_seconds": time.monotonic()-t_start, "elicitation": "prm-rubric-expectation"})
        print("E7_PART_UPLOADED=" + str(PART), flush=True)
    finally:
        C.stop_server(proc)

if __name__ == "__main__":
    main()
