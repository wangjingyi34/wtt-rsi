import csv
import importlib.util
import json
import math
import random
import tempfile
import unittest
from pathlib import Path

from experiments import build_deployment_results as B
from experiments.e1_projection import build_projection_v2, step_groups
from wttrsi.benchmark import load_benchmark
from wttrsi.scorer import GATESConfig, score as official_score

OSS_ROOT = Path(__file__).resolve().parents[1]
FIXTURES = OSS_ROOT / "benchmark"


def load_check_module():
    spec = importlib.util.spec_from_file_location("check_results_mod", OSS_ROOT / "check_results.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def brute_tau_b(pairs):
    n = len(pairs)
    C = D = nx = ny = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = (pairs[i][0] > pairs[j][0]) - (pairs[i][0] < pairs[j][0])
            dy = (pairs[i][1] > pairs[j][1]) - (pairs[i][1] < pairs[j][1])
            if dx == 0 and dy == 0:
                continue
            if dx == 0:
                nx += 1
            elif dy == 0:
                ny += 1
            elif dx == dy:
                C += 1
            else:
                D += 1
    den = math.sqrt((C + D + nx) * (C + D + ny))
    return (C - D) / den if den else None


class TestMetricsAndScorerAlignment(unittest.TestCase):
    def test_kendall_tau_b_matches_bruteforce_with_ties(self):
        rng = random.Random(7)
        for trial in range(30):
            xs = [rng.choice([0.1, 0.2, 0.3, 0.4]) for _ in range(50)]
            ys = [rng.choice([0.0, 0.5, 1.0]) for _ in range(50)]
            pairs = list(zip(xs, ys))
            a = B.kendall_tau_b(pairs)
            b = brute_tau_b(pairs)
            self.assertIsNotNone(a)
            self.assertAlmostEqual(a, b, places=12)

    def test_score_with_pi_matches_official_scorer(self):
        bench = load_benchmark(FIXTURES / "inventory-v1")
        tree = bench.tree.clone()
        ex = tree.leaves()[:8]
        rng = random.Random(11)
        draws = {l: [rng.random() for _ in range(6)] for l in ex}
        pi = tree.shares(ex)
        perts = [{"name": "no-attack", "leaves": [], "cost": 0.0, "values": {l: fmean(draws[l]) for l in ex}}]
        for l in ex[:3]:
            pass
        perts.append({"name": "paraphrase", "leaves": ex[:2], "cost": sum(pi[l] for l in ex[:2]),
                      "values": {l: (0.1 if l in ex[:2] else fmean(draws[l])) for l in ex}})
        for use_adv in (True, False):
            for use_gate in (True, False):
                cfg = GATESConfig(K=6, beta=0.5, lam=0.5, B=0.5, theta=0.4, T=200, seed=13)
                off = official_score(tree, ex, draws, cfg, perturbations=perts, use_adversary=use_adv, use_gate=use_gate)
                ours = B.score_with_pi(tree, ex, draws, cfg, perturbations=perts, use_adversary=use_adv, use_gate=use_gate)
                self.assertAlmostEqual(off.S, ours["S"], places=12)
                self.assertAlmostEqual(off.SG, ours["SG"], places=12)
                self.assertEqual(off.G, ours["G"])
                self.assertEqual(off.vetoed, ours["vetoed"])
        # uniform pi override sums to 1 and differs from tree shares
        u = {l: 1.0 / len(ex) for l in ex}
        ours_u = B.score_with_pi(tree, ex, draws, cfg, perturbations=perts, use_adversary=False, pi_override=u)
        expected_s = sum(u[l] * ours_u["s_e"][l] for l in ex)
        self.assertAlmostEqual(ours_u["S"], expected_s, places=12)


def fmean(xs):
    return sum(xs) / len(xs)


def synth_e1_records(n=36):
    rng = random.Random(42)
    recs = []
    for i in range(n):
        steps = []
        for k in range(8):
            y = rng.choice([0.0, 0.5, 1.0])
            steps.append({"k": k + 1, "y": y, "act": f"step {k} action text", "obs": f"observation {k}"})
        row = {"id": f"traj-{i}", "goal": "synthetic goal", "domain": ("hotpotqa", "tau2", "bfcl")[i % 3],
               "group": f"g{i}", "final_human": 1 if i % 3 != 0 else 0, "steps": steps}
        proj = build_projection_v2(row, fmt="compact_ao")
        ex = proj["leaves"]
        pi = proj["tree"].shares(ex)
        draws, prm_vals = {}, {}
        for j, l in enumerate(ex):
            base = max(0.05, min(0.95, proj["process_reference"] + rng.uniform(-0.15, 0.15)))
            draws[l] = [min(1.0, max(0.0, base + rng.uniform(-0.08, 0.08))) for _ in range(6)]
            prm_vals[l] = base
        avg = {l: sum(draws[l]) / len(draws[l]) for l in ex}
        perts = [{"name": "no-attack", "leaves": [], "cost": 0.0, "values": dict(avg)}]
        for pidx, name in enumerate(B.PERT_NAMES):
            A = ex[: min(len(ex), 1 + (pidx % 2))]
            vals = dict(avg)
            for l in A:
                vals[l] = max(0.0, vals[l] - 0.08)
            perts.append({"name": name, "leaves": A, "cost": min(1.0, sum(pi[l] for l in A)), "values": vals})
        prm_p = [{"name": "no-attack", "leaves": [], "cost": 0.0, "values": dict(prm_vals)}]
        for pidx, name in enumerate(B.PERT_NAMES):
            A = ex[:1]
            vals = dict(prm_vals)
            for l in A:
                vals[l] = max(0.0, vals[l] - 0.06)
            prm_p.append({"name": name, "leaves": A, "cost": 0.2, "values": vals})
        recs.append({"id": row["id"], "leaves": ex, "groups": proj["groups"], "pi": pi, "draws": draws,
                     "perturbations": perts, "prm_vals": prm_vals, "prm_perturbations": prm_p,
                     "process_reference": proj["process_reference"], "gate_ref": proj["gate_ref"]})
    return recs


class TestEndToEndAggregationAndManifests(unittest.TestCase):
    def test_full_7_csv_pipeline_passes_official_check_results(self):
        chk = load_check_module()
        git_commit = "a" * 40
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            raw = td / "raw"
            res = td / "results"
            ev = td / "evidence"
            for d in (raw / "results" / e for e in ("E1", "E2", "E3", "E4", "E6", "E7")):
                d.mkdir(parents=True, exist_ok=True)

            # E1
            e1r = synth_e1_records(36)
            (raw / "results" / "E1" / "raw_part0.json").write_text(json.dumps({"test": e1r, "calibration": []}))
            (raw / "results" / "E1" / "raw_part1.json").write_text(json.dumps({"test": [], "calibration": []}))
            (raw / "results" / "E1" / "raw_part2.json").write_text(json.dumps({"test": [], "calibration": []}))

            # E2
            e2 = {"env_version": "toolinv-v3-prio-budget", "n_samples": 5, "T_sample": 0.8,
                  "by_type": {k: {"pass_greedy": p, "length_mean_leaves": lf, "score_var": 0.1}
                              for k, p, lf in (("S", 0.9, 1.0), ("J", 0.8, 2.5), ("C", 0.6, 4.5))},
                  "composition": {"P_C_given_leaves": 0.72}, "cases": []}
            (raw / "results" / "E2" / "base_raw.json").write_text(json.dumps(e2))

            # E3
            for s in B.SEEDS:
                sft = {"seed": s, "S_G": 0.55, "C_pass": 0.62, "tool_use": 0.91}
                (raw / "results" / "E3" / f"sft_seed{s}.json").write_text(json.dumps(sft))
                for arm in ("outcome", "flat", "gate", "full"):
                    rl = {"arm": arm, "seed": s, "S_G": 0.58, "C_pass": 0.66, "tool_use": 0.92, "H": 0.04}
                    (raw / "results" / "E3" / f"rl_{arm}_seed{s}.json").write_text(json.dumps(rl))

            # E4
            rounds_ms = [0, 1, 2, 4, 6, 8, 10]
            for v in ("full", "static-tree", "no-novelty", "no-quantile", "no-weight-update", "no-adversary"):
                for s in B.SEEDS:
                    ms = []
                    for t in range(11):
                        if t in rounds_ms:
                            ms.append({"round": t, "S_G": 0.5 + 0.01 * t, "C_pass": 0.6 + 0.01 * t,
                                       "P_t": None if t == 0 else 0.99, "D_t": None if t <= 1 else 0.4,
                                       "M_t": None if (t == 0 or v == "no-weight-update") else 0.3,
                                       "q_1_minus_alpha": None if t == 0 else 0.6,
                                       "levels": 5 + min(t, 2), "leaves": 36 + min(t, 10)})
                    (raw / "results" / "E4" / f"{v}_seed{s}.json").write_text(json.dumps({"variant": v, "seed": s, "milestones": ms}))

            # E6
            (raw / "results" / "E6" / "part0.json").write_text(json.dumps({
                "part": 0, "cases": [{"id": "c0", "E_star": ["a", "b"], "top5": ["a", "x"], "rand5": ["x", "y"], "gain_top": 0.2, "gain_rand": 0.05}]}))
            (raw / "results" / "E6" / "part1.json").write_text(json.dumps({
                "part": 1, "cases": [{"id": "c1", "E_star": ["c"], "top5": ["c"], "rand5": ["z"], "gain_top": 0.1, "gain_rand": 0.0}]}))

            # E7 (all 48 grid points)
            rows7 = []
            for k in ("1", "3", "5", "9"):
                for b in ("0", "0.25", "0.5", "1.0"):
                    for m in ("4", "8", "per-leaf"):
                        calls = int(k) * 100
                        rows7.append({"K": k, "B": b, "m": m, "judge_calls": calls, "prompt_tokens": calls * 100,
                                      "completion_tokens": calls, "latency_p50_s": 1.2, "latency_p95_s": 2.3, "tau_b": 0.3})
            (raw / "results" / "E7" / "part0.json").write_text(json.dumps({"part": 0, "rows": rows7}))

            built = B.build_all(raw, res, ev, git_commit,
                                snapshot_ids={k: "snap:test" for k in ("E1", "E2", "E3", "E4", "E5", "E6", "E7")},
                                tree_versions={k: "tree:test" for k in ("E1", "E2", "E3", "E4", "E5", "E6", "E7")})
            self.assertEqual(len(built), 7, built)
            rc = chk.main(["check_results.py", str(res)])
            self.assertEqual(rc, 0, "check_results.py must accept all 7 generated CSVs and manifests")

            # Spot check E5 row order and non-na pattern
            with (res / "E5_ablation.csv").open() as fh:
                rows = list(csv.reader(fh))
            self.assertEqual(len(rows), 9)
            self.assertEqual(rows[4][0], "- Shapley shaping (kappa=0)")
            self.assertEqual(rows[4][1], "na")
            self.assertNotEqual(rows[4][3], "na")


class TestPaperResultGeneratorGuards(unittest.TestCase):
    def test_apply_block_marker_integrity(self):
        from experiments import fill_paper_from_results as F
        b, e = F.MAIN_BEGIN, F.MAIN_END
        base = "head\n\\section{Results}\n\\label{sec:results}\n"
        anchor = "\\label{sec:results}\n"
        one = F.apply_block(base, b + "\nX\n" + e + "\n", b, e, anchor=anchor)
        self.assertEqual(one.count(b), 1)
        self.assertEqual(one.count(e), 1)
        two = F.apply_block(one, b + "\nY\n" + e + "\n", b, e, anchor=anchor)
        self.assertIn("Y", two)
        self.assertNotIn("\nX\n", two)
        for bad in (one + "\n" + b + "\nZ\n" + e, one + "\n" + e, base + "\n" + b, base + "\n" + e):
            with self.assertRaises(ValueError):
                F.apply_block(bad, "NEW", b, e)

    def test_generated_blocks_and_h_joint_cis_match_sources(self):
        from experiments import fill_paper_from_results as F
        r_dir, e_dir, _ = F.default_paths()
        stats = json.loads((e_dir / "analysis" / "deployment_proxy_stats.json").read_text(encoding="utf-8"))
        ph = stats["E3_rule_judge_alignment"]["paired_H_vs_SFT"]
        app_block = F.render_deployment_block(r_dir, e_dir)
        for arm, ent in ph.items():
            lo, hi = ent["ci95_joint_item_bootstrap"]
            self.assertIn(f"[{lo:+.4f},{hi:+.4f}]", app_block, arm)
        main_block = F.render_main_deployment_summary(r_dir, e_dir)
        self.assertEqual(main_block.count(F.MAIN_BEGIN), 1)
        self.assertEqual(main_block.count(F.MAIN_END), 1)
        self.assertIn("ECE vs Tree-mean", main_block)
        self.assertNotIn("ECE (lower better) vs Tree-mean", main_block)


if __name__ == "__main__":
    unittest.main()
