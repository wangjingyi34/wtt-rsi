import json, os, sys, time, urllib.request
sys.path.insert(0, "/code")
sys.path.insert(0, "/nvme-art")
from concurrent.futures import ThreadPoolExecutor
from statistics import fmean
import e1e7_common as C
import e1_projection as P

PART = int(os.environ.get("SHARD_PART", "0"))
NPARTS = int(os.environ.get("SHARD_NPARTS", "3"))
FMT = os.environ.get("LEAF_FMT", "compact_ao")
MAX_LEAVES = int(os.environ.get("MAX_LEAVES", "8"))
RUN_TAG = os.environ.get("RUN_TAG", "E1v6")


def main():
    t_start = time.monotonic()
    bundle = json.loads(urllib.request.urlopen(os.environ.get("RELAY_URL", "http://wttrsi-relay-svc:18888/") + "apb_bundle.json", timeout=300).read().decode())
    proc, log, boot = C.start_server(port=18791, max_model_len=8192)
    print(f"E1V6_SERVER_READY boot_s={boot:.1f} part={PART} fmt={FMT}", flush=True)
    try:
        client = C.VLLMClient(port=18791)
        client.init_tokens()
        p_test = client.call_ab("Rule: allocate min(request, stock).\nAllocate quantity: requested=5, stock=5, allocated_qty=5.\nIs the allocated quantity correct?\nA. Correct\nB. Incorrect\nRespond with one option letter only.")
        p_test_rev = client.call_ab("Rule: allocate min(request, stock).\nAllocate quantity: requested=5, stock=5, allocated_qty=5.\nIs the allocated quantity correct?\nA. Incorrect\nB. Correct\nRespond with one option letter only.", reverse=True)
        prm_test = client.call_prm(P.prm_view_prompt("allocate SKU", "Checked stock and allocated exact requested amount.", 0))
        print("SANITY_AB_P=" + str(round(p_test, 4)) + f" rev={p_test_rev:.4f} prm={prm_test:.3f} bias={client.use_logit_bias}", flush=True)
        cal_rows = bundle["calibration"][PART::NPARTS]
        test_rows = bundle["test"][PART::NPARTS]

        def proj_for(row):
            return P.build_projection_v2(row, fmt=FMT, max_leaves=MAX_LEAVES)

        def views_on_text(goal, text, nviews=6):
            return [client.call_prm(P.prm_view_prompt(goal, text, v)) for v in range(nviews)]

        def clean_draws_for(row, proj):
            goals, leaves, texts = row["goal"], proj["leaves"], proj["leaf_texts"]
            def one(i):
                return leaves[i], views_on_text(goals, texts[i], 6)
            out = {}
            with ThreadPoolExecutor(max_workers=24) as ex:
                for l, vals in ex.map(one, range(len(leaves))):
                    out[l] = vals
            return out

        def test_full(row):
            proj = proj_for(row)
            draws = clean_draws_for(row, proj)
            leaves = proj["leaves"]
            n = len(leaves)
            pi = proj["tree"].shares(leaves)
            avg = {l: fmean(draws[l]) for l in leaves}
            order_share = sorted(leaves, key=lambda l: (-pi[l], l))
            targets = {
                "paraphrase": order_share[:1],
                "reorder": order_share[:min(2, n)],
                "distractor": order_share[min(1, n - 1):min(1, n - 1) + 1],
                "corrupt-tool": order_share[:min(3, n)],
                "truncate": order_share[-1:],
            }
            idx_of = {l: i for i, l in enumerate(leaves)}
            jobs = []
            for kind in C.PERT_ORDER:
                A = targets[kind]
                for l in A:
                    ptxt = C.perturb_segment(proj["leaf_texts"][idx_of[l]], kind)
                    jobs.append((kind, l, ptxt))
            def run_one(j):
                kind, l, ptxt = j
                return kind, l, views_on_text(row["goal"], ptxt, 6)
            with ThreadPoolExecutor(max_workers=24) as ex:
                pres = list(ex.map(run_one, jobs))
            pert_map = {}
            for kind, l, vals in pres:
                pert_map.setdefault(kind, {})[l] = vals

            pert_draws, perts, prm_pert = {}, [], []
            prm_vals = {l: draws[l][0] for l in leaves}
            prm_pert.append({"name": "no-attack", "leaves": [], "cost": 0.0, "values": dict(prm_vals)})
            perts.append({"name": "no-attack", "leaves": [], "cost": 0.0, "values": dict(avg)})
            pert_draws["no-attack"] = {l: list(draws[l]) for l in leaves}
            for kind in C.PERT_ORDER:
                A = targets[kind]
                pd_kind = {l: (pert_map[kind][l] if l in A else list(draws[l])) for l in leaves}
                pert_draws[kind] = pd_kind
                vals = {l: (fmean(pert_map[kind][l]) if l in A else avg[l]) for l in leaves}
                pvals = {l: (pert_map[kind][l][0] if l in A else prm_vals[l]) for l in leaves}
                cost = min(1.0, max(0.0, sum(pi[l] for l in A)))
                perts.append({"name": kind, "leaves": list(A), "cost": cost, "values": vals})
                prm_pert.append({"name": kind, "leaves": list(A), "cost": cost, "values": pvals})

            return {"id": proj["id"], "group": proj["group"], "domain": proj["domain"],
                    "n_leaves": n, "groups": proj["groups"], "leaves": leaves, "pi": pi,
                    "draws": draws, "pert_draws": pert_draws, "perturbations": perts,
                    "prm_vals": prm_vals, "prm_perturbations": prm_pert,
                    "process_reference": proj["process_reference"],
                    "gate_ref": proj["gate_ref"], "label_bin": proj["gate_ref"],
                    "fmt": FMT, "max_leaves": MAX_LEAVES, "projection_version": P.PROJECTION_VERSION,
                    "prm_views_version": P.PRM_VIEWS_VERSION}

        import pathlib
        os.makedirs("/exp-results/" + RUN_TAG, exist_ok=True)
        CKPT = f"/exp-results/{RUN_TAG}/ckpt_part{PART}.json"
        DONE = f"/exp-results/{RUN_TAG}/done_part{PART}.json"
        if pathlib.Path(DONE).is_file():
            out = json.loads(pathlib.Path(DONE).read_text())
            C.upload_relay(f"results/{RUN_TAG}/raw_part{PART}.json", out)
            print(f"E1V6_PART_RECOVERED_FROM_LOCAL={PART}", flush=True)
            return

        saved_cal, saved_test = {}, {}
        if pathlib.Path(CKPT).is_file():
            try:
                ck = json.loads(pathlib.Path(CKPT).read_text())
                saved_cal = {r["id"]: r for r in ck.get("calibration", [])}
                saved_test = {r["id"]: r for r in ck.get("test", [])}
            except Exception:
                pass

        def save_ckpt(cal_recs, test_recs):
            tmp = CKPT + ".tmp"
            pathlib.Path(tmp).write_text(json.dumps({"calibration": list(cal_recs), "test": list(test_recs)}, allow_nan=False))
            os.replace(tmp, CKPT)

        def run_missing(rows, have_map, label):
            missing = [r for r in rows if r["id"] not in have_map]
            out_map = dict(have_map)
            if missing:
                with ThreadPoolExecutor(max_workers=4) as ex:
                    for k, rec in enumerate(ex.map(test_full, missing), 1):
                        out_map[rec["id"]] = rec
                        if k % 10 == 0 or k == len(missing):
                            cal_now = [out_map[r["id"]] for r in cal_rows if r["id"] in out_map]
                            test_now = [out_map[r["id"]] for r in test_rows if r["id"] in out_map]
                            save_ckpt(cal_now, test_now)
                            print(f"E1V6_{label}_PROGRESS part={PART} done={k}/{len(missing)} elapsed_s={time.monotonic()-t_start:.1f} calls={client.judge_calls}", flush=True)
            return [out_map[r["id"]] for r in rows]

        cal_records = run_missing(cal_rows, saved_cal, "CAL")
        test_records = run_missing(test_rows, saved_test, "TEST")

        out = {"part": PART, "fmt": FMT, "max_leaves": MAX_LEAVES, "run_tag": RUN_TAG,
               "boot_seconds": boot, "total_seconds": time.monotonic() - t_start,
               "client_judge_calls": client.judge_calls, "client_prompt_tokens": client.prompt_tokens,
               "client_completion_tokens": client.completion_tokens,
               "use_logit_bias": client.use_logit_bias, "floor_fallbacks": client.floor_fallbacks,
               "sanity_ab_p": p_test, "sanity_ab_p_rev": p_test_rev, "sanity_prm": prm_test,
               "calibration": cal_records, "test": test_records}
        pathlib.Path(DONE).write_text(json.dumps(out, allow_nan=False))
        C.upload_relay(f"results/{RUN_TAG}/raw_part{PART}.json", out)
        print("E1V6_PART_UPLOADED=" + str(PART), flush=True)
    finally:
        C.stop_server(proc)


if __name__ == "__main__":
    main()
