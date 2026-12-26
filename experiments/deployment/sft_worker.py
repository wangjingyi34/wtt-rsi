import sys, os, io, json, time, random, urllib.request
sys.path.insert(0, "/code")
sys.path.insert(0, "/nvme-art")
import torch
import bf16_common as B
import toolinv_env as T
from statistics import fmean

SEED = int(os.environ.get("SEED", "13"))
SFT_STEPS = 40
BATCH_EP = 8
LR = 1e-4
RELAY = os.environ.get("RELAY_URL", "http://wttrsi-relay-svc:18888/")

def put_relay(rel, data: bytes):
    req = urllib.request.Request(RELAY + rel, data=data, method="PUT")
    return urllib.request.urlopen(req, timeout=300).read()

def put_json(rel, obj):
    return put_relay(rel, json.dumps(obj, sort_keys=True, allow_nan=False).encode())

def lora_bytes(state):
    buf = io.BytesIO()
    torch.save(state, buf)
    return buf.getvalue()

def main():
    t0 = time.monotonic()
    torch.manual_seed(SEED)
    data = B.load_benchmark(B.Path("/nvme-art/benchmark/inventory-v1"))
    pol = B.Policy(n_dcu=2, r=8, alpha=16)
    s_rows = [r for r in data.splits["train"] if r["type"] == "S"]
    assert len(s_rows) == 48

    # Identical SFT data stream across seeds: fixed (row_idx, variant_seed) schedule
    sched_rng = random.Random(20261225)
    schedule = []
    for step in range(SFT_STEPS):
        idxs = sched_rng.sample(range(len(s_rows)), BATCH_EP)
        step_rows = []
        for j, ri in enumerate(idxs):
            vs = 50000 + step * 100 + j
            step_rows.append(T.build_episode(s_rows[ri], variant_seed=vs))
        schedule.append(step_rows)

    # Precompute teacher-forced pairs (prompt_text, completion_text)
    step_pairs, all_tok_count = [], 0
    for step_rows in schedule:
        pairs = []
        for ep in step_rows:
            a1 = T.gold_turn1_text(ep)
            msg2, ids_q, et = T.tool_response(ep, a1)
            assert et
            a2 = T.gold_turn2_text(ep)
            p1 = pol.prompt_text([{"role": "user", "content": ep["prompt"]}])
            p2 = pol.prompt_text([{"role": "user", "content": ep["prompt"]},
                                  {"role": "assistant", "content": a1},
                                  {"role": "user", "content": msg2}])
            pairs.extend([(p1, a1), (p2, a2)])
            all_tok_count += len(pol.tok.encode(a1, add_special_tokens=False)) + len(pol.tok.encode(a2, add_special_tokens=False))
        step_pairs.append(pairs)

    opt = torch.optim.AdamW(pol.lora_params, lr=LR, weight_decay=0.0)
    losses = []
    for step in range(SFT_STEPS):
        ts = time.monotonic()
        out = pol.train_batch_nll(step_pairs[step], opt, micro_bs=8, max_grad_norm=1.0)
        losses.append({"step": step, "nll": out["nll"], "gnorm": out["gnorm"], "sec": round(time.monotonic() - ts, 2)})
        if step % 5 == 0 or step == SFT_STEPS - 1:
            print(f"SFT_STEP seed={SEED} step={step+1}/{SFT_STEPS} nll={out['nll']:.4f} sec={time.monotonic()-ts:.1f}", flush=True)

    sft_state = pol.get_lora()
    put_relay(f"ckpts/e3_sft_seed{SEED}.pt", lora_bytes(sft_state))
    print("SFT_CKPT_UPLOADED seed=" + str(SEED), flush=True)

    # Held-out evaluation on fixed test states (view='holdout' for S_G)
    jm = B.Judge(device="cuda:0", batch=128)
    test_rows = data.splits["test"]
    eps = [T.build_episode(r, variant_seed=100 + i) for i, r in enumerate(test_rows)]
    outs = []
    for c0 in range(0, len(eps), 48):
        outs.extend(pol.rollout_batch(eps[c0:c0+48], max_new1=72, max_new2=180, temperature=0.0))
    ex_list = [e["leaves"] for e in eps]
    seg_list = [o["grade"]["seg_texts"] for o in outs]
    cfg = B.GATESConfig(K=6, beta=0.5, lam=0.5, B=0.5, theta=0.4, T=200, seed=13)
    res_list, flat_list, raw_list, cm_list = B.gates_eval_batch(jm, data.tree, ex_list, seg_list, None, cfg, view="holdout")
    c_idx = [i for i, e in enumerate(eps) if e["type"] == "C"]
    c_pass = fmean(outs[i]["grade"]["exact"] for i in c_idx)
    tool_use = fmean(o["grade"]["tool_use"] for o in outs)
    s_g = fmean(r.SG for r in res_list)
    judge_flat = fmean(flat_list)
    summary = {"seed": SEED, "recipe": "SFT", "S_G": s_g, "C_pass": c_pass, "tool_use": tool_use,
               "judge_flat_holdout": judge_flat, "judge_calls_prompts": jm.prompts_scored,
               "sft_steps": SFT_STEPS, "batch_episodes": BATCH_EP, "sequences_per_step": 2*BATCH_EP,
               "lr": LR, "gen_bs": pol.gen_bs, "lora_r": 8, "lora_alpha": 16, "total_sft_target_tokens": all_tok_count,
               "mean_final_nll": fmean(x["nll"] for x in losses[-5:]),
               "mean_sampled_pass_all144": fmean(o["grade"]["exact"] for o in outs),
               "s_g_by_type": {k: fmean(res_list[i].SG for i, e in enumerate(eps) if e["type"] == k) for k in ("S","J","C")},
               "pass_by_type": {k: fmean(outs[i]["grade"]["exact"] for i, e in enumerate(eps) if e["type"] == k) for k in ("S","J","C")},
               "wall_seconds": round(time.monotonic() - t0, 1)}
    detail = dict(summary)
    detail["losses"] = losses
    detail["cases"] = [{"row_id": e["row_id"], "type": e["type"], "group_id": e["group_id"],
                        "exact": o["grade"]["exact"], "tool_use": o["grade"]["tool_use"],
                        "SG": res_list[i].SG, "S": res_list[i].S, "flat": flat_list[i], "G": res_list[i].G}
                       for i, (e, o) in enumerate(zip(eps, outs))]
    put_json(f"results/E3/sft_seed{SEED}.json", detail)
    print("SFT_SUMMARY=" + json.dumps(summary, sort_keys=True), flush=True)

if __name__ == "__main__":
    main()
