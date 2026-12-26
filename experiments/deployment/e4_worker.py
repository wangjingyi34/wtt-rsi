import sys, os, io, json, time, math, random, hashlib, urllib.request
sys.path.insert(0, "/code")
sys.path.insert(0, "/nvme-art")
import torch
import bf16_common as B
import toolinv_env as T
from wttrsi.growth import commit, insert_step, Budgets
from wttrsi.io import to_dict
from statistics import fmean

SEED = int(os.environ.get("SEED", "13"))
VARIANT = os.environ.get("VARIANT", "full")
ROUNDS = 10
MILESTONES = (0, 1, 2, 4, 6, 8, 10)
POOL = 16
ALPHA_Q = 0.5
ZETA_LO, ZETA_HI = 0.2, 0.8
ETA_W = 0.2
KAPPA = 0.2
BETA_KL = 0.02
LR_SFT = 2e-5
LR_RL = 2e-5
RELAY = os.environ.get("RELAY_URL", "http://wttrsi-relay-svc:18888/")


def get_relay_bytes(rel):
    return urllib.request.urlopen(RELAY + rel, timeout=300).read()


def put_relay(rel, data: bytes):
    req = urllib.request.Request(RELAY + rel, data=data, method="PUT")
    return urllib.request.urlopen(req, timeout=300).read()


def put_json(rel, obj):
    return put_relay(rel, json.dumps(obj, sort_keys=True, allow_nan=False).encode())


def tree_version(tree):
    payload = json.dumps(to_dict(tree), sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()[:16]


@torch.no_grad()
def behavior_logprobs(pol, pts, comps, micro_bs=8):
    pol.model.eval()
    out = []
    for s in range(0, len(pts), micro_bs):
        res = pol.seq_logprobs(pts[s:s + micro_bs], comps[s:s + micro_bs], training=False)
        out.extend([t.detach().float().cpu() for t in res])
    return out


def quantile_q(vals, alpha=ALPHA_Q):
    s = sorted(vals)
    idx = min(len(s) - 1, int(len(s) * alpha))
    return float(s[idx])


def main():
    t0 = time.monotonic()
    torch.manual_seed(SEED)
    data = B.load_benchmark(B.Path("/nvme-art/benchmark/inventory-v1"))
    train = data.splits["train"]
    test = data.splits["test"]
    tree_init = data.tree.clone()  # frozen measurement tree for held-out S_G
    tree = data.tree.clone()       # adaptive measurement tree for discovery/admission
    refinements = {}              # parent original leaf -> inserted sub-leaf id

    # Decontamination digests of frozen test episodes
    test_groups = {r["group_id"] for r in test}

    tw = time.monotonic()
    while True:
        try:
            sft_bytes = get_relay_bytes(f"ckpts/e3_sft_seed{SEED}.pt")
            break
        except Exception:
            if time.monotonic() - tw > 1800:
                raise
            time.sleep(15)
    sft_state = torch.load(io.BytesIO(sft_bytes), map_location="cpu", weights_only=True)
    pol = B.Policy(n_dcu=2, r=8, alpha=16)
    pol.set_lora(sft_state)
    jm = B.Judge(device="cuda:0", batch=128)
    opt_sft = torch.optim.AdamW(pol.lora_params, lr=LR_SFT, weight_decay=0.0)
    opt_rl = torch.optim.AdamW(pol.lora_params, lr=LR_RL, weight_decay=0.0)

    # Fixed held-out panel: all 48 test C + 8 test S + 8 test J (deterministic group_id order)
    s_hold = sorted([r for r in test if r["type"] == "S"], key=lambda r: r["group_id"])[:8]
    j_hold = sorted([r for r in test if r["type"] == "J"], key=lambda r: r["group_id"])[:8]
    c_hold = sorted([r for r in test if r["type"] == "C"], key=lambda r: (test.index(r),))  # keep file order
    hold_rows = s_hold + j_hold + c_hold
    hold_eps = [T.build_episode(r, variant_seed=100 + test.index(r)) for r in hold_rows]
    cfg_hold = B.GATESConfig(K=6, beta=0.5, lam=0.5, B=0.5, theta=0.4, T=200, seed=13)

    milestones = []
    round_records = []
    prev_deficits = {}  # previous round per-leaf mean deficit 1 - s_gated
    prev_s = {}         # previous round per-leaf mean raw score s
    history = set()     # admitted lineage keys (for novelty nv)
    receipts = []       # append-only receipt ledger
    last_round_metrics = None

    def heldout_metrics():
        outs = []
        # 64 episodes in two chunks of 32 to bound KV memory
        for c0 in range(0, len(hold_eps), 32):
            outs.extend(pol.rollout_batch(hold_eps[c0:c0 + 32], max_new1=72, max_new2=180, temperature=0.0))
        ex_list = [e["leaves"] for e in hold_eps]
        seg_list = [o["grade"]["seg_texts"] for o in outs]
        res_list, flat_list, _, _ = B.gates_eval_batch(jm, tree_init, ex_list, seg_list, None, cfg_hold, view="holdout")
        c_idx = [i for i, e in enumerate(hold_eps) if e["type"] == "C"]
        s_g = fmean(r.SG for r in res_list)
        c_pass = fmean(outs[i]["grade"]["exact"] for i in c_idx)
        s_g_c = fmean(res_list[i].SG for i in c_idx)
        return {"S_G": s_g, "C_pass": c_pass, "S_G_on_C": s_g_c,
                "tool_use": fmean(o["grade"]["tool_use"] for o in outs),
                "judge_flat_holdout": fmean(flat_list)}

    for turn in range(ROUNDS + 1):
        if turn in MILESTONES:
            hm = heldout_metrics()
            # Summarize last completed round (round turn-1) for process metrics
            if last_round_metrics is None:
                pt_v, dt_v, mt_v, qt_v = None, None, None, None
            else:
                pt_v = last_round_metrics["P_t"]
                dt_v = last_round_metrics["D_t"]
                mt_v = last_round_metrics["M_t"]
                qt_v = last_round_metrics["q"]
            entry = {"round": turn, **hm,
                     "P_t": pt_v, "D_t": dt_v, "M_t": mt_v, "q_1_minus_alpha": qt_v,
                     "levels": tree.levels(), "leaves": len(tree.leaves()), "nodes": len(tree.nodes),
                     "tree_version": tree_version(tree),
                     "admitted_last_round": (last_round_metrics["admitted"] if last_round_metrics else None)}
            milestones.append(entry)
            print("E4_MILESTONE " + json.dumps({"v": VARIANT, "s": SEED, **{k: entry[k] for k in ("round","S_G","C_pass","P_t","D_t","M_t","levels","leaves","q_1_minus_alpha")}}, sort_keys=True), flush=True)
        if turn == ROUNDS:
            break

        ts = time.monotonic()
        round_ref_lora = pol.get_lora()  # KL reference = round-start policy
        rng = random.Random(f"e4-curriculum:{SEED}:{turn}")

        # 1. Discovery: deficit + learnability frontier weighting over train pool
        row_weights = []
        for row in train:
            d_bar = fmean(prev_deficits.get(l, 0.0) for l in row["leaves"])
            f_vals = []
            for l in row["leaves"]:
                s_l = prev_s.get(l, 0.5)
                if ZETA_LO <= s_l <= ZETA_HI:
                    f_vals.append(4.0 * s_l * (1.0 - s_l))
            frontier_bonus = fmean(f_vals) if f_vals else 0.0
            w = (1.0 + 4.0 * d_bar) * (1.0 + frontier_bonus)
            row_weights.append(w)
        # Weighted sampling without replacement (Efraimidis-Spirakis keys)
        keys = [math.log(max(rng.random(), 1e-12)) / w for w in row_weights]
        selection = sorted(range(len(train)), key=lambda i: -keys[i])[:POOL]

        eps = [T.build_episode(train[ri], variant_seed=300000 + SEED * 100000 + turn * 1000 + j)
               for j, ri in enumerate(selection)]

        # Decontamination check against frozen test split
        decontam_hits = sum(1 for e in eps if e["group_id"] in test_groups)
        assert decontam_hits == 0, "train/test group contamination detected"

        # 2. Rollouts + GATES on current adaptive tree
        outs = pol.rollout_batch(eps, max_new1=72, max_new2=180, temperature=0.8, top_p=0.95,
                                 seed=820000 + SEED * 1000 + turn)
        ex_list, extra_list, extra_maps = [], [], []
        for e in eps:
            active_sub = []
            emap = {}
            ex_s = {}
            for l in e["leaves"]:
                if l in refinements:
                    sub_l = refinements[l]
                    active_sub.append(sub_l)
                    emap[sub_l] = l
            ex_l = list(e["leaves"]) + active_sub
            for sub_l in active_sub:
                pl = emap[sub_l]
                # qty_le_stock checks 0 <= got_q <= stock (rule-computable sub-goal verification)
                sub_item_g = int(outs[len(ex_list)]["grade"]["per_leaf"][pl]["qty_le_stock"])
                ex_s[sub_l] = [float(sub_item_g)] * 6
            ex_list.append(ex_l)
            extra_list.append(ex_s)
            extra_maps.append(emap)

        use_adv = (VARIANT != "no-adversary")
        cfg_ad = B.GATESConfig(K=6, beta=0.5, lam=0.5, B=0.5, theta=0.4, T=200, seed=13 + turn)
        seg_list = [o["grade"]["seg_texts"] for o in outs]
        res_list, flat_list, _, _ = B.gates_eval_batch(jm, tree, ex_list, seg_list, extra_list, cfg_ad,
                                                      view="clean", use_adversary=use_adv)
        rewards_eq13 = [B.episode_reward_vector(ex_list[i], eps[i]["leaves"], extra_maps[i],
                                               outs[i]["grade"], res_list[i], kappa=KAPPA)["full"]
                        for i in range(len(eps))]
        sg_vals = [float(r.SG) for r in res_list]
        g_vals = [int(r.G) for r in res_list]
        q_threshold = quantile_q(sg_vals, ALPHA_Q)

        # Lineage key for novelty: (group_id, model integer allocation vector)
        ranked = []
        cand_counts = {}
        deficit_acc, s_acc = {}, {}
        for i, (e, o, r) in enumerate(zip(eps, outs, res_list)):
            alloc_vec = tuple(o["grade"]["alloc"].get(iid, [None, None])[1] for iid in sorted(e["order_ids"], key=lambda x: int(x[1:])))
            nv_key = hashlib.sha256(f"{e['group_id']}|{alloc_vec}".encode()).hexdigest()[:24]
            ranked.append({"idx": i, "key": nv_key, "G": g_vals[i], "SG": sg_vals[i], "r": rewards_eq13[i]})
            for l in e["leaves"]:
                deficit_acc.setdefault(l, []).append(1.0 - r.s_gated[l])
                s_acc.setdefault(l, []).append(r.s[l])
                cand_counts[l] = cand_counts.get(l, 0) + 1

        # D_t: Spearman of previous-round deficits vs current-round candidate leaf frequency
        if prev_deficits:
            dt_pairs = [(prev_deficits[l], float(cand_counts.get(l, 0))) for l in prev_deficits]
            D_t = B.spearman_local(dt_pairs)
        else:
            D_t = None

        # 3. Admission per Eq. (accept)
        admitted = [en for en in ranked
                    if en["G"] == 1
                    and (VARIANT == "no-quantile" or en["SG"] >= q_threshold)
                    and (VARIANT == "no-novelty" or en["key"] not in history)]
        prior_receipts = [tuple(sorted(rec.items())) for rec in receipts]
        round_receipts = []
        for en in admitted:
            history.add(en["key"])
            rec = {"key": en["key"], "score": round(en["SG"], 8), "round": turn, "tree_version": tree_version(tree)}
            receipts.append(rec)
            round_receipts.append(rec)

        # 4. Integration A: policy update on admitted trajectories + Eq. (13) reward PG
        adm_indices = [en["idx"] for en in admitted]
        pg_info = {"n_admitted": len(admitted), "nll": None, "pg_kl": None, "rolled_back": False}
        if admitted:
            sft_pairs = []
            for i in adm_indices:
                o = outs[i]
                sft_pairs.extend([(o["p1"], o["a1"]), (o["p2"], o["a2"])])
            sft_out = pol.train_batch_nll(sft_pairs, opt_sft, micro_bs=8, max_grad_norm=1.0)
            pg_info["nll"] = sft_out["nll"]

            pts = [x for o in outs for x in (o["p1"], o["p2"])]
            comps = [x for o in outs for x in (o["comp1"], o["comp2"])]
            m_r = fmean(rewards_eq13)
            sd_r = math.sqrt(fmean((x - m_r) ** 2 for x in rewards_eq13))
            advs_ep = [(x - m_r) / (sd_r + 1e-6) for x in rewards_eq13]
            advs_seq = [a for a in advs_ep for _ in range(2)]
            ref_tok_lp = pol.ref_logprobs_with_state(round_ref_lora, pts, comps, micro_bs=8)
            old_tok_lp = behavior_logprobs(pol, pts, comps, micro_bs=8)
            il1 = pol.train_batch_pg(pts, comps, old_tok_lp, ref_tok_lp, advs_seq, opt_rl,
                                     micro_bs=8, beta_kl=BETA_KL, clip_eps=0.2, max_grad_norm=1.0)
            pg_info["pg_kl"] = il1["kl"]
            if not math.isfinite(il1["kl"]) or il1["kl"] > 0.1:
                pol.set_lora(round_ref_lora)
                opt_rl.zero_grad(set_to_none=True)
                opt_sft.zero_grad(set_to_none=True)
                pg_info["rolled_back"] = True

        # 5. Integration B: Eq. (12) weight update and atomic growth commit
        cur_deficits = {l: fmean(v) for l, v in deficit_acc.items()}
        cur_s = {l: fmean(v) for l, v in s_acc.items()}
        if VARIANT != "no-weight-update":
            M_t = B.update_weights_eta(tree, cur_deficits, eta=ETA_W)
        else:
            M_t = None

        growth_edit = None
        growth_accepted = False
        growth_violations = []
        if VARIANT != "static-tree":
            eligible = [l for l in cur_deficits if l not in refinements]
            if eligible:
                target = max(eligible, key=lambda l: (tree.W(l) * cur_deficits[l], l))
                before = set(tree.leaves())
                tree, ok, viol = commit(tree, lambda t: insert_step(t, target, "Within available inventory and budget"), Budgets(g=1, dn=1, dM=0.1))
                growth_accepted = bool(ok)
                growth_violations = list(viol)
                if ok:
                    new_l = (set(tree.leaves()) - before).pop()
                    refinements[target] = new_l
                    growth_edit = {"target": target, "new_leaf": new_l}

        # P_t persistence: proportion of round-t accepted receipts preserved with identical key & score at snapshot t+1
        if round_receipts:
            cur_set = {(r["key"], r["score"]) for r in receipts}
            pt_persist = sum(1 for r in round_receipts if (r["key"], r["score"]) in cur_set) / len(round_receipts)
        else:
            pt_persist = 1.0  # vacuous retention of empty set; append-only prefix also verified
        prefix_ok = ([tuple(sorted(rec.items())) for rec in receipts][:len(prior_receipts)] == prior_receipts)

        last_round_metrics = {"P_t": pt_persist, "D_t": D_t, "M_t": M_t, "q": q_threshold,
                              "admitted": len(admitted), "prefix_ok": prefix_ok,
                              "nv_hits": sum(1 for en in ranked if en["key"] in history and en["key"] not in {a["key"] for a in admitted}),
                              "admit_rate": len(admitted) / POOL}
        rw = {
            "round": turn, "admitted": len(admitted), "admit_rate": len(admitted) / POOL,
            "mean_reward_eq13": fmean(rewards_eq13), "mean_SG_pool": fmean(sg_vals),
            "mean_G_gate_pass": fmean(g_vals), "decontam_hits": decontam_hits,
            "prefix_intact": prefix_ok, "growth_edit": growth_edit, "growth_accepted": growth_accepted,
            "levels_after": tree.levels(), "leaves_after": len(tree.leaves()),
            "q_threshold": q_threshold, "P_t": pt_persist, "D_t": D_t, "M_t": M_t,
            "pg": pg_info, "sec": round(time.monotonic() - ts, 1),
            "pool_group_ids": [e["group_id"] for e in eps],
        }
        round_records.append(rw)
        prev_deficits = cur_deficits
        prev_s = cur_s
        print(f"E4_ROUND v={VARIANT} s={SEED} t={turn} adm={len(admitted)}/{POOL} meanSG={fmean(sg_vals):.3f} leaves={len(tree.leaves())} sec={rw['sec']:.1f}", flush=True)

    assert len(milestones) == len(MILESTONES) and len(round_records) == ROUNDS
    summary = {"variant": VARIANT, "seed": SEED, "env_version": "toolinv-v3-prio-budget",
               "milestones": milestones,
               "rounds": round_records, "final_tree_dict": to_dict(tree),
               "tree_init_manifest_sha256": data.manifest_sha256,
               "config": {"rounds": ROUNDS, "pool": POOL, "alpha": ALPHA_Q, "zeta_lo": ZETA_LO, "zeta_hi": ZETA_HI,
                          "gen_bs": pol.gen_bs, "eta": ETA_W, "kappa": KAPPA, "beta_kl": BETA_KL, "lr_sft": LR_SFT, "lr_rl": LR_RL,
                          "theta": 0.4, "beta": 0.5, "lam": 0.5, "B": 0.5, "K": 6,
                          "growth_budgets": {"g": 1, "dn": 1, "dM": 0.1},
                          "heldout_panel_n": len(hold_eps), "heldout_C_n": len(c_hold),
                          "heldout_tree": "frozen initial measurement tree"},
               "wall_seconds": round(time.monotonic() - t0, 1)}
    put_json(f"results/E4/{VARIANT}_seed{SEED}.json", summary)
    print("E4_DONE=" + json.dumps({"variant": VARIANT, "seed": SEED, "wall_seconds": summary["wall_seconds"]}), flush=True)


if __name__ == "__main__":
    main()
