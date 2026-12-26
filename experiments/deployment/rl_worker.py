import sys, os, io, json, time, math, random, urllib.request, urllib.error
sys.path.insert(0, "/code")
sys.path.insert(0, "/nvme-art")
import torch
import bf16_common as B
import toolinv_env as T
from statistics import fmean

SEED = int(os.environ.get("SEED", "13"))
ARM = os.environ.get("ARM", "full")  # outcome | flat | gate | full
RL_STEPS = int(os.environ.get("RL_STEPS", "16"))
B_PROMPTS = 6
G = 4
LR = 5e-5
BETA_KL = 0.02
CLIP_EPS = 0.2
N_INNER = 2
KAPPA = 0.2
RELAY = os.environ.get("RELAY_URL", "http://wttrsi-relay-svc:18888/")


def get_relay_bytes(rel):
    return urllib.request.urlopen(RELAY + rel, timeout=300).read()


def put_relay(rel, data: bytes):
    req = urllib.request.Request(RELAY + rel, data=data, method="PUT")
    return urllib.request.urlopen(req, timeout=300).read()


def put_json(rel, obj):
    return put_relay(rel, json.dumps(obj, sort_keys=True, allow_nan=False).encode())


def lora_bytes(state):
    buf = io.BytesIO()
    torch.save(state, buf)
    return buf.getvalue()


def load_lora_from_relay(rel):
    t_wait = time.monotonic()
    while True:
        try:
            data = get_relay_bytes(rel)
        except Exception as e:
            if time.monotonic() - t_wait > 1800:
                raise
            print(f"WAITING_FOR_RELAY {rel} err={repr(e)[:80]} elapsed={round(time.monotonic()-t_wait,0)}s", flush=True)
            time.sleep(15)
            continue
        return torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)


@torch.no_grad()
def behavior_logprobs(pol, pts, comps, micro_bs=8):
    pol.model.eval()
    out = []
    for s in range(0, len(pts), micro_bs):
        res = pol.seq_logprobs(pts[s:s + micro_bs], comps[s:s + micro_bs], training=False)
        out.extend([t.detach().float().cpu() for t in res])
    return out


def group_advantages(vals, g):
    advs = []
    for s in range(0, len(vals), g):
        grp = vals[s:s + g]
        m = fmean(grp)
        sd = math.sqrt(fmean((x - m) ** 2 for x in grp))
        for x in grp:
            advs.append((x - m) / (sd + 1e-6))
    return advs


def eval_heldout(pol, jm, tree, test_eps):
    outs = []
    for c0 in range(0, len(test_eps), 48):
        outs.extend(pol.rollout_batch(test_eps[c0:c0 + 48], max_new1=72, max_new2=180, temperature=0.0))
    ex_list = [e["leaves"] for e in test_eps]
    seg_list = [o["grade"]["seg_texts"] for o in outs]
    cfg = B.GATESConfig(K=6, beta=0.5, lam=0.5, B=0.5, theta=0.4, T=200, seed=13)
    res_list, flat_list, _, _ = B.gates_eval_batch(jm, tree, ex_list, seg_list, None, cfg, view="holdout")
    c_idx = [i for i, e in enumerate(test_eps) if e["type"] == "C"]
    return {
        "S_G": fmean(r.SG for r in res_list),
        "C_pass": fmean(outs[i]["grade"]["exact"] for i in c_idx),
        "tool_use": fmean(o["grade"]["tool_use"] for o in outs),
        "judge_flat_holdout": fmean(flat_list),
        "mean_exact_all144": fmean(o["grade"]["exact"] for o in outs),
        "S_G_by_type": {k: fmean(res_list[i].SG for i, e in enumerate(test_eps) if e["type"] == k) for k in ("S", "J", "C")},
    }, [
        {"row_id": e["row_id"], "type": e["type"], "group_id": e["group_id"], "exact": o["grade"]["exact"],
         "tool_use": o["grade"]["tool_use"], "SG": res_list[i].SG, "S": res_list[i].S, "flat": flat_list[i], "G": res_list[i].G}
        for i, (e, o) in enumerate(zip(test_eps, outs))
    ]


def main():
    t0 = time.monotonic()
    torch.manual_seed(SEED)
    data = B.load_benchmark(B.Path("/nvme-art/benchmark/inventory-v1"))
    train = data.splits["train"]
    train_by_t = {k: [r for r in train if r["type"] == k] for k in ("S", "J", "C")}
    sft_state = load_lora_from_relay(f"ckpts/e3_sft_seed{SEED}.pt")

    pol = B.Policy(n_dcu=2, r=8, alpha=16)
    pol.set_lora(sft_state)
    ref_state = {k: v.clone() for k, v in sft_state.items()}
    jm = B.Judge(device="cuda:0", batch=128)
    opt = torch.optim.AdamW(pol.lora_params, lr=LR, weight_decay=0.0)

    ledger = []
    rollbacks = 0
    cur_lr = LR
    total_pg_target_tokens = 0

    for step in range(RL_STEPS):
        ts = time.monotonic()
        rng = random.Random(f"e3-rl-prompts:{SEED}:{step}")
        chosen_rows = []
        for t in ("S", "J", "C"):
            chosen_rows.extend(rng.sample(train_by_t[t], 2))
        prompt_eps = []
        for j, row in enumerate(chosen_rows):
            vs = 700000 + SEED * 100000 + step * 100 + j
            prompt_eps.append(T.build_episode(row, variant_seed=vs))
        roll_eps = [ep for ep in prompt_eps for _ in range(G)]
        outs = pol.rollout_batch(roll_eps, max_new1=72, max_new2=180, temperature=0.8, top_p=0.95,
                                 seed=810000 + SEED * 1000 + step * 10)
        ex_list = [e["leaves"] for e in roll_eps]
        seg_list = [o["grade"]["seg_texts"] for o in outs]
        cfg = B.GATESConfig(K=6, beta=0.5, lam=0.5, B=0.5, theta=0.4, T=200, seed=13 + step)
        res_list, flat_list, _, _ = B.gates_eval_batch(jm, data.tree, ex_list, seg_list, None, cfg, view="clean")

        r_outcome = [o["grade"]["exact"] for o in outs]
        r_flat = [float(x) for x in flat_list]
        r_gate = [float(r.SG) for r in res_list]
        r_full = [B.episode_reward_vector(roll_eps[i]["leaves"], roll_eps[i]["leaves"], {},
                                          outs[i]["grade"], res_list[i], kappa=KAPPA)["full"]
                  for i in range(len(outs))]
        r_sel = {"outcome": r_outcome, "flat": r_flat, "gate": r_gate, "full": r_full}[ARM]
        advs = group_advantages(r_sel, G)

        pts = [x for o in outs for x in (o["p1"], o["p2"])]
        comps = [x for o in outs for x in (o["comp1"], o["comp2"])]
        advs_seq = [a for a in advs for _ in range(2)]
        total_pg_target_tokens += sum(len(pol.tok.encode(c, add_special_tokens=False)) for c in comps)

        # Save step-start LoRA for rollback (EXPERIMENTS.md risk rule: KL > 0.1)
        step_start_lora = pol.get_lora()
        ref_tok_lp = pol.ref_logprobs_with_state(ref_state, pts, comps, micro_bs=8)
        old_tok_lp = behavior_logprobs(pol, pts, comps, micro_bs=8)

        for p in opt.param_groups:
            p["lr"] = cur_lr
        inner_logs = []
        for inner in range(N_INNER):
            il = pol.train_batch_pg(pts, comps, old_tok_lp, ref_tok_lp, advs_seq, opt,
                                    micro_bs=8, beta_kl=BETA_KL, clip_eps=CLIP_EPS, max_grad_norm=1.0)
            inner_logs.append(il)
        max_kl = max(x["kl"] for x in inner_logs)
        rolled = False
        if not math.isfinite(max_kl) or max_kl > 0.1:
            pol.set_lora(step_start_lora)
            opt.zero_grad(set_to_none=True)
            cur_lr = max(1e-6, cur_lr * 0.5)
            rolled = True
            rollbacks += 1

        row_log = {"step": step, "reward_mean": fmean(r_sel), "reward_std": math.sqrt(fmean((x - fmean(r_sel)) ** 2 for x in r_sel)),
                   "r_outcome_mean": fmean(r_outcome), "r_flat_mean": fmean(r_flat),
                   "r_gate_mean": fmean(r_gate), "r_full_mean": fmean(r_full),
                   "exact_batch_rate": fmean(r_outcome), "tool_use_batch_rate": fmean(o["grade"]["tool_use"] for o in outs),
                   "pg_loss": inner_logs[-1]["pg_loss"], "kl": max_kl, "gnorm": inner_logs[-1]["gnorm"],
                   "rolled_back": rolled, "lr": cur_lr, "sec": round(time.monotonic() - ts, 1)}
        ledger.append(row_log)
        print(f"RL_STEP arm={ARM} seed={SEED} step={step+1}/{RL_STEPS} r={row_log['reward_mean']:.3f} exact={row_log['exact_batch_rate']:.3f} kl={max_kl:.4f} roll={int(rolled)} sec={row_log['sec']:.1f}", flush=True)

    final_state = pol.get_lora()
    put_relay(f"ckpts/e3_rl_{ARM}_seed{SEED}.pt", lora_bytes(final_state))

    test_rows = data.splits["test"]
    test_eps = [T.build_episode(r, variant_seed=100 + i) for i, r in enumerate(test_rows)]
    held, cases = eval_heldout(pol, jm, data.tree, test_eps)

    # Fetch common SFT starting-point metrics from relay for exact paired H
    sft_rec = json.loads(get_relay_bytes(f"results/E3/sft_seed{SEED}.json").decode())
    H = (held["S_G"] - sft_rec["S_G"]) - (held["C_pass"] - sft_rec["C_pass"])

    out = {"seed": SEED, "recipe": {"outcome": "SFT+RL_outcome", "flat": "SFT+RL_flat", "gate": "SFT+RL_gate", "full": "Full (Eq. 13)"}[ARM],
           "arm": ARM, **held, "H": H,
           "rl_config": {"steps": RL_STEPS, "b_prompts": B_PROMPTS, "group_size": G, "lr_init": LR, "beta_kl": BETA_KL,
                         "clip_eps": CLIP_EPS, "n_inner": N_INNER, "kappa": KAPPA, "gen_bs": pol.gen_bs, "adv": "group-normalized (population std)",
                         "ref_policy": "common SFT checkpoint", "rollback_rule": "step KL(k3 mean) > 0.1 -> revert step start and halve lr"},
           "total_pg_completion_tokens": total_pg_target_tokens, "rollbacks": rollbacks,
           "sft_anchor": {"S_G": sft_rec["S_G"], "C_pass": sft_rec["C_pass"]},
           "wall_seconds": round(time.monotonic() - t0, 1), "ledger": ledger, "cases": cases}
    put_json(f"results/E3/rl_{ARM}_seed{SEED}.json", out)
    print("RL_DONE=" + json.dumps({k: out[k] for k in ("arm", "seed", "S_G", "C_pass", "tool_use", "H", "rollbacks", "wall_seconds")}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
