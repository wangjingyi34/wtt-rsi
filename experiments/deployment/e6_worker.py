import sys, os, json, time, random, math, urllib.request
sys.path.insert(0, "/code")
sys.path.insert(0, "/nvme-art")
import torch
import bf16_common as B
import toolinv_env as T
from statistics import fmean

PART = int(os.environ.get("SHARD_PART", "0"))
NPARTS = int(os.environ.get("SHARD_NPARTS", "2"))
TARGET_N = int(os.environ.get("TARGET_N", "100"))  # per shard -> 200 paired cases total
COLLECT_MAX_SEC = float(os.environ.get("COLLECT_MAX_SEC", "1500"))
RELAY = os.environ.get("RELAY_URL", "http://wttrsi-relay-svc:18888/")

def put_json(rel, obj):
    data = json.dumps(obj, sort_keys=True, allow_nan=False).encode()
    req = urllib.request.Request(RELAY + rel, data=data, method="PUT")
    return urllib.request.urlopen(req, timeout=300).read()

def entity_maps(ep, tree):
    mu = {}
    for l in ep["leaves"]:
        iid = next(k for k in ep["order_ids"] if ep["db"][k]["leaf"] == l)
        d = ep["db"][iid]
        ents = set(tree.nodes[l].entities) | {f"sku:{d['sku']}", f"field:prio{d['prio']}"}
        mu[l] = ents
    return mu

def attribution_A(pi, s, mu):
    A = {}
    for l, ents in mu.items():
        dl = pi[l] * (1.0 - s[l])
        k = len(ents)
        for e in ents:
            A[e] = A.get(e, 0.0) + dl / k
    return A

def apply_entity_repair(ep, a1, a2, ids_q, selected_entities, tree):
    mu = entity_maps(ep, tree)
    cov_leaves = [l for l in ep["leaves"] if (mu[l] & set(selected_entities))]
    cov_iids = {next(k for k in ep["order_ids"] if ep["db"][k]["leaf"] == l) for l in cov_leaves}
    alloc = []
    j2 = T.extract_json(a2)
    entries = j2.get("allocations") if isinstance(j2, dict) and isinstance(j2.get("allocations"), list) else []
    for iid in sorted(ep["order_ids"], key=lambda x: int(x[1:])):
        if iid in cov_iids:
            alloc.append({"id": iid, "sku": ep["db"][iid]["sku"], "quantity": ep["oracle"][iid]})
        else:
            got = None
            for entry in entries:
                if isinstance(entry, dict) and str(entry.get("id")) == iid:
                    got = entry
                    break
            if got is not None:
                alloc.append({"id": iid, "sku": got.get("sku"), "quantity": got.get("quantity")})
            else:
                alloc.append({"id": iid, "sku": "<MISSING>", "quantity": None})
    new_a2 = json.dumps({"allocations": alloc})
    return new_a2, cov_leaves

def boot_ci(vals, Bn=10000, seed=13):
    rng = random.Random(seed)
    n = len(vals)
    bs = sorted(fmean(vals[rng.randrange(n)] for _ in range(n)) for _ in range(Bn))
    return [bs[int(0.025 * Bn)], bs[int(0.975 * Bn)]]

def main():
    t0 = time.monotonic()
    data = B.load_benchmark(B.Path("/nvme-art/benchmark/inventory-v1"))
    tree = data.tree
    pol = B.Policy(n_dcu=1, r=8, alpha=16)
    jm = B.Judge(device="cuda:0", batch=128)
    cal = [r for r in data.splits["calibration"] if r["type"] in ("J", "C")]

    collected = []
    seen_keys = set()
    batch_idx = 0
    total_sampled = 0
    while len(collected) < TARGET_N and batch_idx < 200 and (time.monotonic() - t0) < COLLECT_MAX_SEC:
        eps = []
        for j in range(24):
            idx = (PART * 13 + batch_idx * 24 + j) % len(cal)
            row = cal[idx]
            vs = 200000 + PART * 1000000 + batch_idx * 100 + j
            eps.append(T.build_episode(row, variant_seed=vs))
        outs = pol.rollout_batch(eps, max_new1=72, max_new2=180, temperature=0.8, top_p=0.95,
                                 seed=910000 + PART * 1000 + batch_idx)
        total_sampled += len(eps)
        for ep, o in zip(eps, outs):
            g = o["grade"]
            n_items = len(ep["order_ids"])
            n_fail = sum(1 - x for x in g["per_item_exact"])
            # Rule-verified failure on a multi-leaf task with >=5 candidate entities
            if g["exact"] == 0 and len(ep["leaves"]) >= 2:
                mu = entity_maps(ep, tree)
                U = set().union(*mu.values())
                true_ents = set().union(*(mu[l] for l in ep["leaves"] if g["per_leaf"][l]["exact"] == 0))
                key = (ep["group_id"], tuple(sorted((i, ep["oracle"][i]) for i in ep["order_ids"])), o["a2"][:120])
                if len(U) >= 5 and true_ents and key not in seen_keys:
                    seen_keys.add(key)
                    collected.append({"ep": ep, "a1": o["a1"], "a2": o["a2"],
                                      "ids_q": T.tool_response(ep, o["a1"])[1],
                                      "seg_texts": g["seg_texts"], "exact_before": g["exact"],
                                      "partial_item_failure": int(1 <= n_fail < n_items),
                                      "n_failed_leaves": sum(1 for l in ep["leaves"] if g["per_leaf"][l]["exact"] == 0),
                                      "item_exact_before": g["item_exact_rate"], "E_star": sorted(true_ents),
                                      "U_size": len(U)})
                    if len(collected) >= TARGET_N:
                        break
        batch_idx += 1
        print(f"E6_COLLECT part={PART} batches={batch_idx} sampled={total_sampled} collected={len(collected)}/{TARGET_N} elapsed={round(time.monotonic()-t0,1)}", flush=True)

    N = len(collected)
    assert N >= 20, f"too few failure cases collected: {N}"
    ex_list = [c["ep"]["leaves"] for c in collected]
    seg_before = [c["seg_texts"] for c in collected]
    cfg = B.GATESConfig(K=6, beta=0.5, lam=0.5, B=0.5, theta=0.4, T=200, seed=13)
    res_before, flat_before, _, _ = B.gates_eval_batch(jm, tree, ex_list, seg_before, None, cfg, view="holdout")

    top_sels, rand_sels = [], []
    for i, c in enumerate(collected):
        ep = c["ep"]
        mu = entity_maps(ep, tree)
        pi = tree.shares(ep["leaves"])
        A = attribution_A(pi, res_before[i].s, mu)
        # conservation identity check sum_e A(e) == 1 - S
        assert abs(sum(A.values()) - (1.0 - res_before[i].S)) < 1e-9, (sum(A.values()), 1.0 - res_before[i].S)
        U = sorted(A.keys())
        assert len(U) >= 5
        top5 = sorted(U, key=lambda e: (-A[e], e))[:5]
        rng = random.Random(f"e6-random:{PART}:{i}:{ep['id']}")
        rand5 = rng.sample(U, 5)
        top_sels.append(top5)
        rand_sels.append(rand5)

    seg_after = {"top-A(e)": [], "random": []}
    for arm, sels in (("top-A(e)", top_sels), ("random", rand_sels)):
        for c, sel in zip(collected, sels):
            new_a2, cov_l = apply_entity_repair(c["ep"], c["a1"], c["a2"], c["ids_q"], sel, tree)
            g_new = T.grade_turn2(c["ep"], c["a1"], new_a2, c["ids_q"])
            seg_after[arm].append((g_new["seg_texts"], g_new))

    arm_stats = {}
    for arm, sels in (("top-A(e)", top_sels), ("random", rand_sels)):
        seg_list = [x[0] for x in seg_after[arm]]
        grades_after = [x[1] for x in seg_after[arm]]
        res_after, _, _, _ = B.gates_eval_batch(jm, tree, ex_list, seg_list, None, cfg, view="holdout")
        gains_sg = [res_after[i].SG - res_before[i].SG for i in range(N)]
        gains_item = [grades_after[i]["item_exact_rate"] - collected[i]["item_exact_before"] for i in range(N)]
        prec5 = [sum(1 for e in sels[i] if e in set(collected[i]["E_star"])) / len(sels[i]) for i in range(N)]
        rec5 = [sum(1 for e in sels[i] if e in set(collected[i]["E_star"])) / min(5, len(collected[i]["E_star"])) for i in range(N)]
        hit5 = [int(any(e in set(collected[i]["E_star"]) for e in sels[i])) for i in range(N)]
        cov_n = []
        for i in range(N):
            mu = entity_maps(collected[i]["ep"], tree)
            cov_n.append(sum(1 for l in collected[i]["ep"]["leaves"] if (mu[l] & set(sels[i]))))
        arm_stats[arm] = {
            "precision_at_5": fmean(prec5),
            "recall_at_5": fmean(rec5),
            "any_hit_at_5": fmean(hit5),
            "intervention_gain": fmean(gains_sg),
            "rule_item_exact_gain": fmean(gains_item),
            "rule_full_exact_recovery_rate": fmean(g["exact"] for g in grades_after),
            "mean_covered_leaves": fmean(cov_n),
            "SG_before": fmean(r.SG for r in res_before),
            "SG_after": fmean(r.SG for r in res_after),
            "_prec_list": prec5, "_gain_list": gains_sg, "_item_gain_list": gains_item,
        }
        print(f"E6_ARM part={PART} arm={arm} prec5={arm_stats[arm]['precision_at_5']:.4f} gainSG={arm_stats[arm]['intervention_gain']:.4f} itemGain={arm_stats[arm]['rule_item_exact_gain']:.4f}", flush=True)

    d_gain = [arm_stats["top-A(e)"]["_gain_list"][i] - arm_stats["random"]["_gain_list"][i] for i in range(N)]
    d_prec = [arm_stats["top-A(e)"]["_prec_list"][i] - arm_stats["random"]["_prec_list"][i] for i in range(N)]
    w = d_gain
    nonz = [x for x in w if abs(x) > 1e-12]
    if nonz:
        order = sorted(range(len(nonz)), key=lambda i: abs(nonz[i]))
        ranks = [0.0] * len(nonz)
        idx = 0
        while idx < len(order):
            j = idx
            while j + 1 < len(order) and abs(abs(nonz[order[j + 1]]) - abs(nonz[order[idx]])) < 1e-12:
                j += 1
            for k in range(idx, j + 1):
                ranks[order[k]] = (idx + j) / 2.0 + 1.0
            idx = j + 1
        Wplus = sum(r for r, x in zip(ranks, nonz) if x > 0)
        muW = len(nonz) * (len(nonz) + 1) / 4.0
        sdW = math.sqrt(len(nonz) * (len(nonz) + 1) * (2 * len(nonz) + 1) / 24.0)
        zW = (Wplus - muW) / sdW if sdW > 0 else 0.0
        pW = math.erfc(abs(zW) / math.sqrt(2.0))
    else:
        Wplus, pW = 0.0, 1.0

    partial_n = sum(c["partial_item_failure"] for c in collected)
    out = {"part": PART, "n": N, "target_n": TARGET_N, "total_sampled": total_sampled,
           "partial_item_failure_n": partial_n, "env_version": "toolinv-v3-prio-budget",
           "sampling_split": "calibration J/C only (test split untouched)",
           "selection_rule": "rule-verified exact==0, multi-leaf (>=2), |U|>=5 entities",
           "top-A(e)": {k: v for k, v in arm_stats["top-A(e)"].items() if not k.startswith("_")},
           "random": {k: v for k, v in arm_stats["random"].items() if not k.startswith("_")},
           "paired_top_minus_random": {"delta_precision_at_5": fmean(d_prec), "delta_intervention_gain": fmean(d_gain),
                                        "delta_gain_ci95": boot_ci(d_gain, seed=13 + PART), "delta_prec_ci95": boot_ci(d_prec, seed=29 + PART),
                                        "wilcoxon_gain_W": Wplus, "wilcoxon_gain_p": pW},
           "mean_S_before": fmean(res_before[i].S for i in range(N)), "mean_SG_before": fmean(res_before[i].SG for i in range(N)),
           "gen_bs": pol.gen_bs, "wall_seconds": round(time.monotonic() - t0, 1),
           "cases": [{"id": c["ep"]["id"], "type": c["ep"]["type"], "partial": c["partial_item_failure"],
                      "E_star": c["E_star"], "U_size": c["U_size"], "top5": top_sels[i], "rand5": rand_sels[i],
                      "gain_top": arm_stats["top-A(e)"]["_gain_list"][i],
                      "gain_rand": arm_stats["random"]["_gain_list"][i]} for i, c in enumerate(collected)]}
    put_json(f"results/E6/part{PART}.json", out)
    print("E6_PART_UPLOADED=" + str(PART) + " n=" + str(N) + " " + json.dumps(out["paired_top_minus_random"]), flush=True)

if __name__ == "__main__":
    main()
