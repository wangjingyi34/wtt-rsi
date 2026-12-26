import os
import sys, time, json
sys.path.insert(0, "/code")
sys.path.insert(0, "/nvme-art")
import torch
import bf16_common as B
import toolinv_env as T
from statistics import fmean

t0 = time.monotonic()
data = B.load_benchmark(B.Path("/nvme-art/benchmark/inventory-v1"))
pol = B.Policy(n_dcu=2, r=8, alpha=16)
test = data.splits["test"]
eps = [T.build_episode(r, variant_seed=100 + i) for i, r in enumerate(test)]
print("EPISODES_BUILT", len(eps), flush=True)

def greedy_run(ep_list):
    return pol.rollout_batch(ep_list, max_new1=72, max_new2=180, temperature=0.0)

greedy = greedy_run(eps)
by_type = {k: [] for k in ("S", "J", "C")}
for e, r in zip(eps, greedy):
    by_type[e["type"]].append((r["grade"]["exact"], e["leaves"], r["n_tok1"] + r["n_tok2"], r["grade"]["tool_use"], r["grade"]["item_exact_rate"]))
print("GREEDY_DONE", json.dumps({k: {"pass": sum(x[0] for x in v), "n": len(v), "tool_use": round(fmean(x[3] for x in v), 3)} for k, v in by_type.items()}), flush=True)

samples = {i: [] for i in range(len(eps))}
for s in range(5):
    for c0 in range(0, len(eps), 48):
        chunk = eps[c0:c0 + 48]
        r5 = pol.rollout_batch(chunk, max_new1=72, max_new2=180, temperature=0.8, top_p=0.95, seed=7000 + s * 100 + c0)
        for j, rr in enumerate(r5):
            samples[c0 + j].append(rr["grade"]["exact"])
    print("SAMPLE_ROUND_DONE", s, "elapsed_s", round(time.monotonic() - t0, 1), flush=True)

c_indices = [i for i, e in enumerate(eps) if e["type"] == "C"]
const_eps, const_owners = [], []
for i in c_indices:
    for l in eps[i]["leaves"]:
        const_owners.append(i)
        const_eps.append(T.constituent_episode(eps[i], l))
const_out = []
for c0 in range(0, len(const_eps), 48):
    const_out.extend(greedy_run(const_eps[c0:c0 + 48]))
const_pass_by_owner = {i: [] for i in c_indices}
for oi, r in zip(const_owners, const_out):
    const_pass_by_owner[oi].append(r["grade"]["exact"])

report = {"by_type": {}, "env_version": "toolinv-v3-prio-budget", "variant_seed_rule": "100+i over bundle test order",
          "policy": "Qwen4-35B-A3B BF16 unadapted base", "T_sample": 0.8, "n_samples": 5, "gen_bs": pol.gen_bs, "n_dcu": 2}
for k in ("S", "J", "C"):
    rows = by_type[k]
    report["by_type"][k] = {
        "n": len(rows), "pass_greedy": fmean(x[0] for x in rows), "pass_n": sum(x[0] for x in rows),
        "length_mean_leaves": fmean(len(x[1]) for x in rows),
        "mean_out_tokens": fmean(x[2] for x in rows), "tool_use": fmean(x[3] for x in rows),
        "item_exact_rate": fmean(x[4] for x in rows),
    }
for k in ("S", "J", "C"):
    idxs = [i for i, e in enumerate(eps) if e["type"] == k]
    svs = []
    for i in idxs:
        xs = samples[i]
        pbar = sum(xs) / len(xs)
        svs.append(fmean((x - pbar) ** 2 for x in xs))
    report["by_type"][k]["score_var"] = fmean(svs)
    report["by_type"][k]["mean_sample_pass"] = fmean(sum(samples[i]) / len(samples[i]) for i in idxs)

cond, all_c_comp = [], []
for i in c_indices:
    singles_ok = all(x == 1 for x in const_pass_by_owner[i])
    c_ok = greedy[i]["grade"]["exact"]
    if singles_ok:
        cond.append(c_ok)
    all_c_comp.append({"row_id": eps[i]["row_id"], "all_singles_pass": int(singles_ok), "c_pass": c_ok, "n_leaves": len(eps[i]["leaves"])})
report["composition"] = {"all_singles_pass_n": len(cond), "c_pass_given_singles_n": sum(cond),
                         "P_C_given_leaves": (fmean(cond) if cond else None),
                         "C_greedy_pass_overall": fmean(x["c_pass"] for x in all_c_comp),
                         "singles_all_pass_rate": len(cond) / len(c_indices)}
report["elapsed_s"] = round(time.monotonic() - t0, 1)
report["cases"] = [{"id": e["id"], "row_id": e["row_id"], "group_id": e["group_id"], "type": e["type"],
                    "greedy_exact": greedy[i]["grade"]["exact"], "greedy_tool_use": greedy[i]["grade"]["tool_use"],
                    "greedy_item_exact_rate": greedy[i]["grade"]["item_exact_rate"],
                    "leaves_n": len(e["leaves"]), "out_tokens": greedy[i]["n_tok1"] + greedy[i]["n_tok2"],
                    "samples_exact": samples[i]} for i, e in enumerate(eps)]
print("E2_BASE_RESULT=" + json.dumps({k: v for k, v in report.items() if k != "cases"}, sort_keys=True), flush=True)
import urllib.request
req = urllib.request.Request(os.environ.get("RELAY_URL", "http://wttrsi-relay-svc:18888/") + "results/E2/base_raw.json", data=json.dumps(report).encode(), method="PUT")
urllib.request.urlopen(req, timeout=120).read()
print("E2_UPLOADED elapsed_s=" + str(round(time.monotonic() - t0, 1)), flush=True)
