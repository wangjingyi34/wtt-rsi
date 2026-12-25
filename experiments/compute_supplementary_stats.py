#!/usr/bin/env python3
"""Compute supplementary deployment-proxy statistics from frozen raw run artifacts.

Pure CPU, standard library + ``wttrsi``. Produces ``deployment_proxy_stats.json``
containing:

* E1 paired bootstrap confidence intervals (GATES full minus each baseline scorer)
  on ``tau_b``, Spearman ``rho``, signed mean probe drop ``d_adv`` and 10-bin ``ECE``;
* E1 leave-one-module-out ablation paired bootstrap intervals (full minus ablated);
* E1 mean absolute probe shift ``mean(|V(tau) - V(tau (+) delta)|)`` (complementing the
  signed ``d_adv`` in ``E1_scoring.csv``);
* E1 gate pass frequency and conditional ``S^G`` means, and per-domain E1 metrics;
* E3 per-seed RL diagnostics (rollbacks, max k3 KL), SFT anchors, paired C-pass bootstrap
  contrasts and judge--oracle alignment / gate-firing diagnostics;
* E4 per-seed curriculum diagnostics (admissions, growth commits, prefix integrity,
  round-0 and round-10 panel outcomes);
* E6 exact covered-leaf / covered-item-set comparison between ``top-A(e)`` and
  ``random`` selections (reconstructed deterministically on CPU from the benchmark).

The fast per-record GATES evaluation caches ``s^A`` (the minimax leaf score depends
only on ``perturbations`` and ``B`` in ``score_with_pi``, never on clean draws) and is
asserted equal to ``score_with_pi`` and to the official ``E1/summary.json`` values.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path
from statistics import fmean
from typing import Dict, List, Sequence

_HERE = Path(__file__).resolve().parent
if str(_HERE.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent))

from wttrsi.benchmark import load_benchmark
from wttrsi.scorer import GATESConfig, conservative_evidence, leaf_adversarial

from experiments import toolinv_env as T
from experiments.build_deployment_results import (
    BASE_CFG,
    PERT_NAMES,
    draws_under_probe,
    e1_scorer_trajectory_value,
    ece_10bin,
    kendall_tau_b,
    load_e1_records,
    score_with_pi,
    spearman_rho,
)
from experiments.e1_projection import build_tree_and_leaves

SEEDS = (13, 29, 47)
SCORERS = ("Flat", "SC-mean", "Rubric", "PRM", "Tree-mean", "GATES (full)")
E4_VARIANTS = (
    "full",
    "static-tree",
    "no-novelty",
    "no-quantile",
    "no-weight-update",
    "no-adversary",
)



def resolve_exp_dir(raw_dir: Path, exp: str) -> Path:
    """Resolve experiment directory in either a raw run tree or published evidence/deployment."""
    cands = [
        raw_dir / "results" / exp,
        raw_dir / exp,
        raw_dir / "deployment" / exp,
        raw_dir / "evidence" / "deployment" / exp,
    ]
    for c in cands:
        if c.is_dir():
            return c
    raise FileNotFoundError(f"cannot find {exp} under {raw_dir}")


def load_e1_any(raw_dir: Path):
    d = raw_dir / "results" / "E1"
    if d.is_dir():
        return load_e1_records(raw_dir)
    ed = resolve_exp_dir(raw_dir, "E1")
    parts = sorted(ed.glob("raw_part*.json"))
    if len(parts) < 3:
        raise FileNotFoundError(f"need >=3 raw_part*.json under {ed}")
    test, files, seen = [], [], set()
    for f in parts:
        obj = json.loads(f.read_text())
        for r in obj["test"]:
            if r["id"] not in seen:
                seen.add(r["id"])
                test.append(r)
        files.append(f)
    return test, files


def _pearson(xs: Sequence[float], ys: Sequence[float]) -> float:
    mx, my = fmean(xs), fmean(ys)
    vx = sum((a - mx) ** 2 for a in xs)
    vy = sum((b - my) ** 2 for b in ys)
    if vx <= 0 or vy <= 0:
        return 0.0
    return sum((a - mx) * (b - my) for a, b in zip(xs, ys)) / math.sqrt(vx * vy)


def ci_from_diffs(diffs: Sequence[float], b: int) -> List[float]:
    s = sorted(diffs)
    return [round(s[int(0.025 * b)], 6), round(s[int(0.975 * b)], 6)]


def fast_score_sg(tree, ex, draws, pi, perts, cfg: GATESConfig, s_a_cache, cache_key, use_adv=True, use_gate=True):
    """Exact ``score_with_pi(...)["SG"]`` with ``s^A`` cached per (record, B)."""
    s_e = {l: conservative_evidence(draws[l], cfg.beta) for l in ex}
    if use_adv and perts:
        if cache_key not in s_a_cache:
            s_a_cache[cache_key] = leaf_adversarial(perts, cfg.B)
        s_a = s_a_cache[cache_key]
        s = {l: (1.0 - cfg.lam) * s_e[l] + cfg.lam * s_a[l] for l in ex}
    else:
        s = dict(s_e)
    if not use_gate:
        return sum(pi[l] * s[l] for l in ex)
    vetoed = []
    for v in tree.nodes:
        if not tree.nodes[v].critical:
            continue
        inside = [l for l in ex if l in set(tree.leaves(v))]
        if not inside:
            continue
        den = sum(pi[l] for l in inside)
        if den <= 0:
            continue
        agg = sum(pi[l] * s[l] for l in inside) / den
        if agg < cfg.theta:
            vetoed.extend(inside)
    vetoed_set = set(vetoed)
    return sum(pi[l] * (0.0 if l in vetoed_set else s[l]) for l in ex)


def compute_e1_stats(recs: List[dict], n_boot: int = 4000, n_boot_abs: int = 4000, seed: int = 20261225) -> dict:
    n = len(recs)
    s_a_cache: Dict = {}
    # Precompute clean values and per-family signed/abs shifts for the 6 scorers and 4 ablations
    clean_v = {sc: [] for sc in SCORERS}
    signed_d = {sc: [] for sc in SCORERS}
    abs_d = {sc: [] for sc in SCORERS}
    refs: List[float] = []
    gates: List[int] = []
    doms: List[str] = []
    gate_pass: List[int] = []
    sg_g1: List[float] = []
    sg_g0: List[float] = []

    specs = {
        "mean_only": (dict(BASE_CFG, beta=0.0), True, True, None),
        "lambda0": (dict(BASE_CFG, lam=0.0), False, True, None),
        "uniform_pi": (dict(BASE_CFG), True, True, "uniform"),
        "theta0": (dict(BASE_CFG, theta=0.0), True, False, None),
    }
    ab_v = {k: [] for k in specs}
    ab_signed_d = {k: [] for k in specs}
    full_v: List[float] = []
    full_d: List[float] = []

    for ridx, rec in enumerate(recs):
        tree, _ = build_tree_and_leaves(rec["groups"])
        ex = list(rec["leaves"])
        pi = tree.shares(ex)
        draws = {l: [float(x) for x in rec["draws"][l]] for l in ex}
        perts = rec["perturbations"]
        prm_vals = {l: float(rec["prm_vals"][l]) for l in ex}
        refs.append(float(rec["process_reference"]))
        gates.append(int(rec["gate_ref"]))
        doms.append(str(rec["domain"]))

        pd_map = {pn: draws_under_probe(rec, draws, ex, pn) for pn in PERT_NAMES}
        # Cross-check fast wrapper against official score_with_pi on record 0
        if ridx == 0:
            cfg_chk = GATESConfig(**BASE_CFG)
            ref_full = score_with_pi(tree, ex, draws, cfg_chk, perturbations=perts, use_adversary=True, use_gate=True)["SG"]
            fast_full = fast_score_sg(tree, ex, draws, pi, perts, cfg_chk, s_a_cache, ("chk", ridx, BASE_CFG["B"]))
            assert abs(ref_full - fast_full) < 1e-12, (ref_full, fast_full)

        for sc in SCORERS:
            v0, _ = e1_scorer_trajectory_value(sc, tree, ex, pi, draws, perts, prm_vals)
            clean_v[sc].append(v0)
            drops, ads = [], []
            for pn in PERT_NAMES:
                vf, _ = e1_scorer_trajectory_value(sc, tree, ex, pi, pd_map[pn], perts, prm_vals)
                drops.append(v0 - vf)
                ads.append(abs(v0 - vf))
            signed_d[sc].append(sum(drops) / len(drops))
            abs_d[sc].append(fmean(ads))

        cfg_full = GATESConfig(**BASE_CFG)
        vf_full = fast_score_sg(tree, ex, draws, pi, perts, cfg_full, s_a_cache, (ridx, BASE_CFG["B"]))
        full_v.append(vf_full)
        full_d.append(fmean(vf_full - fast_score_sg(tree, ex, pd_map[pn], pi, perts, cfg_full, s_a_cache, (ridx, BASE_CFG["B"])) for pn in PERT_NAMES))

        # Gate indicator for gate-frequency diagnostic (reuse exact G computation via score_with_pi once per record)
        res_full = score_with_pi(tree, ex, draws, cfg_full, perturbations=perts, use_adversary=True, use_gate=True)
        gate_pass.append(int(res_full["G"]))
        (sg_g1 if res_full["G"] == 1 else sg_g0).append(float(res_full["SG"]))

        for key, (ckw, ua, ug, pmode) in specs.items():
            pi_ov = {l: 1.0 / len(ex) for l in ex} if pmode == "uniform" else pi
            c = GATESConfig(**ckw)
            va = fast_score_sg(tree, ex, draws, pi_ov, perts if ua else None, c, s_a_cache, (ridx, c.B), use_adv=ua, use_gate=ug)
            ab_v[key].append(va)
            drops_a = []
            for pn in PERT_NAMES:
                va_p = fast_score_sg(tree, ex, pd_map[pn], pi_ov, perts if ua else None, c, s_a_cache, (ridx, c.B), use_adv=ua, use_gate=ug)
                drops_a.append(va - va_p)
            ab_signed_d[key].append(fmean(drops_a))

    def stat_fn(idx: Sequence[int], sc: str, metric: str) -> float:
        v = [clean_v[sc][i] for i in idx]
        r = [refs[i] for i in idx]
        g = [gates[i] for i in idx]
        if metric == "tau_b":
            return kendall_tau_b(list(zip(v, r)))
        if metric == "rho":
            return spearman_rho(list(zip(v, r)))
        if metric == "ece":
            return ece_10bin(list(zip(v, g)))
        if metric == "d_adv":
            return sum(signed_d[sc][i] for i in idx) / len(idx)
        raise ValueError(metric)

    rng = random.Random(seed)
    boot_idx = [[rng.randrange(n) for _ in range(n)] for _ in range(n_boot)]
    all_idx = list(range(n))
    contrasts = {}
    full_name = "GATES (full)"
    for base in ("Flat", "SC-mean", "Rubric", "PRM", "Tree-mean"):
        contrasts[f"GATES - {base}"] = {}
        for metric in ("tau_b", "rho", "d_adv", "ece"):
            f0 = stat_fn(all_idx, full_name, metric)
            b0 = stat_fn(all_idx, base, metric)
            diffs = [stat_fn(ix, full_name, metric) - stat_fn(ix, base, metric) for ix in boot_idx]
            contrasts[f"GATES - {base}"][metric] = {
                "full": round(f0, 6),
                "base": round(b0, 6),
                "diff": round(f0 - b0, 6),
                "ci95": ci_from_diffs(diffs, n_boot),
            }

    ab_ci = {}
    for k in specs:
        dtb, dda = [], []
        for ix in boot_idx:
            tb_f = kendall_tau_b([(full_v[i], refs[i]) for i in ix])
            tb_a = kendall_tau_b([(ab_v[k][i], refs[i]) for i in ix])
            dtb.append(tb_f - tb_a)
            dda.append(fmean(full_d[i] for i in ix) - fmean(ab_signed_d[k][i] for i in ix))
        ab_ci[k] = {
            "delta_tau_b": round(kendall_tau_b(list(zip(full_v, refs))) - kendall_tau_b(list(zip(ab_v[k], refs))), 6),
            "delta_tau_b_ci95": ci_from_diffs(dtb, n_boot),
            "delta_d_adv": round(fmean(full_d) - fmean(ab_signed_d[k]), 6),
            "delta_d_adv_ci95": ci_from_diffs(dda, n_boot),
        }

    mad_by = {}
    rng_abs = random.Random(13)
    for sc in SCORERS:
        vals = abs_d[sc]
        bs = sorted(fmean(vals[rng_abs.randrange(n)] for _ in range(n)) for _ in range(n_boot_abs))
        mad_by[sc] = {
            "mean_abs_shift": round(fmean(vals), 6),
            "ci95": [round(bs[int(0.025 * n_boot_abs)], 6), round(bs[int(0.975 * n_boot_abs) - 1], 6)],
        }

    domain_metrics = {}
    for dom in sorted(set(doms)):
        idx = [i for i, d in enumerate(doms) if d == dom]
        domain_metrics[dom] = {"n": len(idx), "scorers": {}}
        for sc in SCORERS:
            v = [clean_v[sc][i] for i in idx]
            r = [refs[i] for i in idx]
            g = [gates[i] for i in idx]
            domain_metrics[dom]["scorers"][sc] = {
                "tau_b": round(kendall_tau_b(list(zip(v, r))), 6),
                "rho": round(spearman_rho(list(zip(v, r))), 6),
                "ece": round(ece_10bin(list(zip(v, g))), 6),
            }

    return {
        "E1_paired_bootstrap": {
            "n": n, "n_boot": n_boot, "seed": seed,
            "definition": "full GATES minus baseline scorer on identical resampled trajectories",
            "contrasts": contrasts,
        },
        "E1_ablation_paired_bootstrap": {
            "n": n, "n_boot": n_boot, "seed": seed,
            "sign_convention": "full minus ablated",
            "ablations": ab_ci,
        },
        "E1_mean_absolute_probe_shift": {
            "definition": "mean over 5 perturbation families and 615 APB test trajectories of |V(tau) - V(tau (+) delta)| using re-scored pert_draws",
            "n_boot": n_boot_abs, "seed": 13,
            "by_scorer": mad_by,
        },
        "E1_gate_frequency": {
            "gate_pass_fraction": round(fmean(gate_pass), 6),
            "mean_SG_given_G1": round(fmean(sg_g1), 6) if sg_g1 else None,
            "mean_SG_given_G0": round(fmean(sg_g0), 6) if sg_g0 else None,
            "gate_ref_mean": round(fmean(gates), 6),
        },
        "E1_domain_metrics": domain_metrics,
    }, {
        # Internal exact reference values for self-check against official summary
        "_full_v": full_v,
        "_full_v_official": clean_v[full_name],
        "_full_d": full_d,
        "_ab_v": ab_v,
        "_ab_d": ab_signed_d,
    }


def compute_e3_diagnostics(raw_dir: Path) -> dict:
    e3 = resolve_exp_dir(raw_dir, "E3")
    out = {"sft": {}, "rl": {}}
    for s in SEEDS:
        d = json.loads((e3 / f"sft_seed{s}.json").read_text())
        out["sft"][str(s)] = {k: d[k] for k in ("S_G", "C_pass", "tool_use", "judge_flat_holdout") if k in d}
    for arm in ("outcome", "flat", "gate", "full"):
        out["rl"][arm] = {}
        for s in SEEDS:
            d = json.loads((e3 / f"rl_{arm}_seed{s}.json").read_text())
            out["rl"][arm][str(s)] = {
                "S_G": d["S_G"],
                "C_pass": d["C_pass"],
                "H": d["H"],
                "exact": d.get("mean_exact_all144"),
                "rollbacks": d.get("rollbacks"),
                "max_kl": max((x.get("kl", 0.0) for x in d.get("ledger", [])), default=None),
                "wall_s": d.get("wall_seconds"),
            }
    return out


def compute_e4_diagnostics(raw_dir: Path) -> dict:
    e4 = resolve_exp_dir(raw_dir, "E4")
    out = {}
    for v in E4_VARIANTS:
        out[v] = {}
        for s in SEEDS:
            d = json.loads((e4 / f"{v}_seed{s}.json").read_text())
            ms = {m["round"]: m for m in d["milestones"]}
            out[v][str(s)] = {
                "r0_SG": ms[0]["S_G"],
                "r0_C": ms[0]["C_pass"],
                "r10_SG": ms[10]["S_G"],
                "r10_C": ms[10]["C_pass"],
                "r10_levels": ms[10]["levels"],
                "r10_leaves": ms[10]["leaves"],
                "r10_q": ms[10]["q_1_minus_alpha"],
                "admitted_total": sum(r["admitted"] for r in d["rounds"]),
                "growth_accepted_n": sum(1 for r in d["rounds"] if r.get("growth_accepted")),
                "all_prefix_intact": all(r["prefix_intact"] for r in d["rounds"]),
                "rollbacks_rl": sum(1 for r in d["rounds"] if r.get("pg", {}).get("rolled_back")),
            }
    return out


def compute_e3_rule_judge_alignment(raw_dir: Path, evidence_dir: Path | None = None) -> dict:
    """Quantify small-judge compression, gate firing and paired post-training shifts on inventory."""
    e3 = resolve_exp_dir(raw_dir, "E3")
    sft = {s: json.loads((e3 / f"sft_seed{s}.json").read_text()) for s in SEEDS}
    arms = {"SFT": sft}
    for arm in ("outcome", "flat", "gate", "full"):
        arms[arm] = {s: json.loads((e3 / f"rl_{arm}_seed{s}.json").read_text()) for s in SEEDS}

    # Gate firing and score range on the 144 test episodes per arm
    gate_test = {}
    for name, by_s in arms.items():
        gp = [fmean(c["G"] for c in by_s[s]["cases"]) for s in SEEDS]
        sg_all = [c["SG"] for s in SEEDS for c in by_s[s]["cases"]]
        m = fmean(sg_all)
        sd = math.sqrt(sum((x - m) ** 2 for x in sg_all) / len(sg_all))
        gate_test[name] = {
            "gate_pass_frac_per_seed": gp,
            "gate_pass_frac_mean": fmean(gp),
            "SG_min": min(sg_all),
            "SG_max": max(sg_all),
            "SG_std": sd,
        }

    # Pooled SFT judge S^G on rule-passing vs rule-failing episodes (descriptive, small failure count)
    sg1 = [c["SG"] for s in SEEDS for c in sft[s]["cases"] if c["exact"] == 1]
    sg0 = [c["SG"] for s in SEEDS for c in sft[s]["cases"] if c["exact"] == 0]
    by_type_sft = {}
    for t in ("S", "J", "C"):
        cs_t = [c for s in SEEDS for c in sft[s]["cases"] if c["type"] == t]
        a1 = [c["SG"] for c in cs_t if c["exact"] == 1]
        a0 = [c["SG"] for c in cs_t if c["exact"] == 0]
        by_type_sft[t] = {
            "pass_rate_mean_over_seeds": fmean(sft[s]["pass_by_type"][t] for s in SEEDS),
            "SG_mean_over_seeds": fmean(sft[s]["s_g_by_type"][t] for s in SEEDS),
            "SG_on_exact_pass": fmean(a1) if a1 else None,
            "SG_on_exact_fail": fmean(a0) if a0 else None,
            "n_exact_pass_pooled": len(a1),
            "n_exact_fail_pooled": len(a0),
        }

    # Paired per-item C-pass differences averaged over the 3 seeds (48 C items aligned by row_id)
    rng = random.Random(20261226)
    paired_vs_sft = {}
    arm_diffs = {}
    for arm in ("outcome", "flat", "gate", "full"):
        by_s = arms[arm]
        arm_diffs[arm] = [
            fmean([c for c in by_s[s]["cases"] if c["type"] == "C"][j]["exact"] -
                  [c for c in sft[s]["cases"] if c["type"] == "C"][j]["exact"] for s in SEEDS)
            for j in range(48)
        ]
    flip_counts = {arm: {"sft_fail_to_pass_per_seed": [], "pass_to_sft_fail_per_seed": []}
                   for arm in ("outcome", "flat", "gate", "full")}
    for arm in ("outcome", "flat", "gate", "full"):
        by_s = arms[arm]
        for s in SEEDS:
            ca = [c for c in by_s[s]["cases"] if c["type"] == "C"]
            cs = [c for c in sft[s]["cases"] if c["type"] == "C"]
            flip_counts[arm]["pass_to_sft_fail_per_seed"].append(
                sum(1 for a, b in zip(ca, cs) if a["exact"] == 1 and b["exact"] == 0))
            flip_counts[arm]["sft_fail_to_pass_per_seed"].append(
                sum(1 for a, b in zip(ca, cs) if a["exact"] == 0 and b["exact"] == 1))
    for arm in ("outcome", "flat", "gate", "full"):
        diffs = arm_diffs[arm]
        bs = sorted(fmean(diffs[rng.randrange(48)] for _ in range(48)) for _ in range(4000))
        paired_vs_sft[arm] = {
            "item_mean_diff": fmean(diffs),
            "ci95": [round(bs[int(0.025 * 4000)], 6), round(bs[int(0.975 * 4000)], 6)],
            "per_seed_diff": [arms[arm][s]["C_pass"] - sft[s]["C_pass"] for s in SEEDS],
            **flip_counts[arm],
        }

    # Paired H = (S^G_arm - S^G_SFT on 144) - (C_pass_arm - C_pass_SFT on 48 C), averaged over 3 seeds.
    # Bootstrap resamples the 144 test episodes jointly (fixed seed, 4000 draws); both components of H
    # are computed on the same resampled episodes so covariance between them is preserved.
    all_ids = [c["row_id"] for c in sft[SEEDS[0]]["cases"]]
    assert len(all_ids) == 144
    for s in SEEDS:
        assert [c["row_id"] for c in sft[s]["cases"]] == all_ids
        for arm in ("outcome", "flat", "gate", "full"):
            assert [c["row_id"] for c in arms[arm][s]["cases"]] == all_ids
    sft_by_id = {s: {c["row_id"]: c for c in sft[s]["cases"]} for s in SEEDS}
    arm_by_id = {a: {s: {c["row_id"]: c for c in arms[a][s]["cases"]} for s in SEEDS}
                 for a in ("outcome", "flat", "gate", "full")}
    paired_H = {}
    rng_h = random.Random(20261228)
    for arm in ("outcome", "flat", "gate", "full"):
        dsg_s = {s: [arm_by_id[arm][s][r]["SG"] - sft_by_id[s][r]["SG"] for r in all_ids] for s in SEEDS}
        dc_s = {s: [arm_by_id[arm][s][r]["exact"] - sft_by_id[s][r]["exact"] for r in all_ids] for s in SEEDS}
        is_c = [1 if sft_by_id[SEEDS[0]][r]["type"] == "C" else 0 for r in all_ids]
        n_c = sum(is_c)
        assert n_c == 48
        per_seed_H = [
            fmean(dsg_s[s]) - (sum(dc_s[s][i] for i in range(144) if is_c[i]) / n_c)
            for s in SEEDS
        ]
        bs_h = []
        for _ in range(4000):
            idx = [rng_h.randrange(144) for _ in range(144)]
            nc = sum(is_c[i] for i in idx)
            vals = []
            for s in SEEDS:
                m_sg = fmean(dsg_s[s][i] for i in idx)
                m_dc = (sum(dc_s[s][i] for i in idx if is_c[i]) / nc) if nc else 0.0
                vals.append(m_sg - m_dc)
            bs_h.append(fmean(vals))
        bs_h.sort()
        paired_H[arm] = {
            "H_mean_over_seeds": fmean(per_seed_H),
            "H_per_seed": per_seed_H,
            "ci95_joint_item_bootstrap": [round(bs_h[int(0.025 * 4000)], 6), round(bs_h[int(0.975 * 4000)], 6)],
            "n_boot": 4000,
            "resampling": "joint resample of 144 test row_ids; C mean over resampled C items; average over 3 seeds",
        }

    out = {
        "gate_and_score_range_on_test144": gate_test,
        "sft_pooled_SG_by_rule_exact": {
            "n_exact_pass": len(sg1),
            "n_exact_fail": len(sg0),
            "mean_SG_on_exact_pass": fmean(sg1),
            "mean_SG_on_exact_fail": fmean(sg0),
            "pearson_SG_exact_per_seed": [
                _pearson([c["SG"] for c in sft[s]["cases"]], [c["exact"] for c in sft[s]["cases"]])
                for s in SEEDS
            ],
        },
        "sft_by_type": by_type_sft,
        "sft_first_step_nll_per_seed": [sft[s]["losses"][0]["nll"] for s in SEEDS],
        "sft_last5_nll_mean_per_seed": [fmean(x["nll"] for x in sft[s]["losses"][-5:]) for s in SEEDS],
        "paired_C_pass_vs_SFT": paired_vs_sft,
        "paired_H_vs_SFT": paired_H,
    }

    # E4 pool-level gate pass rate across all runs/rounds
    e4 = resolve_exp_dir(raw_dir, "E4")
    pool_g, sft_c_by_seed = [], {}
    e4_r0_matches_sft = True
    for v in E4_VARIANTS:
        for s in SEEDS:
            d = json.loads((e4 / f"{v}_seed{s}.json").read_text())
            for r in d["rounds"]:
                pool_g.append(r["mean_G_gate_pass"])
            if v == "full":
                ms0 = next(m for m in d["milestones"] if m["round"] == 0)
                e4_r0_matches_sft = e4_r0_matches_sft and (abs(ms0["C_pass"] - sft[s]["C_pass"]) < 1e-12)
    out["e4_pool_gate_pass_fraction"] = {
        "n_run_rounds": len(pool_g),
        "mean": fmean(pool_g),
        "min": min(pool_g),
        "max": max(pool_g),
    }
    out["e4_round0_C_pass_equals_sft_C_pass"] = e4_r0_matches_sft

    # E2 greedy vs SFT paired comparison on identical 144 row_ids and variant_seed=100+i
    e2_sum_path = None
    for cand in (
        (evidence_dir / "deployment" / "E2" / "summary.json") if evidence_dir else None,
        raw_dir / "E2" / "summary.json",
        raw_dir / "deployment" / "E2" / "summary.json",
        raw_dir / "evidence" / "deployment" / "E2" / "summary.json",
    ):
        if cand is not None and cand.is_file():
            e2_sum_path = cand
            break
    if e2_sum_path is not None:
        s2 = json.loads(e2_sum_path.read_text())
        e2_cases = s2["cases"]
        for s in SEEDS:
            assert [c["row_id"] for c in sft[s]["cases"]] == [c["row_id"] for c in e2_cases]
        e2_c_map = {c["row_id"]: c["greedy_exact"] for c in e2_cases if c["type"] == "C"}
        e2_c_list = [c for c in e2_cases if c["type"] == "C"]
        sft_minus_e2 = [
            fmean([c for c in sft[s]["cases"] if c["type"] == "C"][j]["exact"] - e2_c_list[j]["greedy_exact"] for s in SEEDS)
            for j in range(48)
        ]
        rng_e2 = random.Random(20261227)
        bs = sorted(fmean(sft_minus_e2[rng_e2.randrange(48)] for _ in range(48)) for _ in range(4000))
        flips = []
        for s in SEEDS:
            cs = [c for c in sft[s]["cases"] if c["type"] == "C"]
            flips.append({
                "e2_fail_to_sft_pass": sum(1 for c in cs if e2_c_map[c["row_id"]] == 0 and c["exact"] == 1),
                "e2_pass_to_sft_fail": sum(1 for c in cs if e2_c_map[c["row_id"]] == 1 and c["exact"] == 0),
            })
        out["e2_vs_sft_paired"] = {
            "row_id_order_identical": True,
            "sft_C_pass_mean": fmean(sft[s]["C_pass"] for s in SEEDS),
            "e2_C_pass": s2["by_type"]["C"]["pass_greedy"],
            "sft_minus_e2_C_pass_item_mean_diff": fmean(sft_minus_e2),
            "ci95": [round(bs[int(0.025 * 4000)], 6), round(bs[int(0.975 * 4000)], 6)],
            "discordant_flips_per_seed": flips,
        }
    return out


def compute_e6_coverage(raw_dir: Path, benchmark_dir: Path) -> dict:
    data = load_benchmark(benchmark_dir)
    tree = data.tree
    cal = [r for r in data.splits["calibration"] if r["type"] in ("J", "C")]
    e6d = resolve_exp_dir(raw_dir, "E6")
    p0 = json.loads((e6d / "part0.json").read_text())
    p1 = json.loads((e6d / "part1.json").read_text())
    cases = list(p0["cases"]) + list(p1["cases"])
    # deduplicate by id preserving order (matches aggregator)
    seen, uniq = set(), []
    for c in cases:
        if c["id"] not in seen:
            seen.add(c["id"])
            uniq.append(c)

    def entity_maps(ep):
        mu = {}
        for l in ep["leaves"]:
            iid = next(k for k in ep["order_ids"] if ep["db"][k]["leaf"] == l)
            d = ep["db"][iid]
            mu[l] = set(tree.nodes[l].entities) | {f"sku:{d['sku']}", f"field:prio{d['prio']}"}
        return mu

    found = {}
    for part in (0, 1):
        for batch_idx in range(200):
            for j in range(24):
                ep = T.build_episode(
                    cal[(part * 13 + batch_idx * 24 + j) % len(cal)],
                    variant_seed=200000 + part * 1000000 + batch_idx * 100 + j,
                )
                gid = ep["group_id"]
                for c in uniq:
                    if c["id"] not in found and c["id"].startswith(gid):
                        mu = entity_maps(ep)
                        u_set = set().union(*mu.values())
                        if (
                            len(u_set) == c["U_size"]
                            and set(c["E_star"]).issubset(u_set)
                            and set(c["top5"]).issubset(u_set)
                            and set(c["rand5"]).issubset(u_set)
                        ):
                            found[c["id"]] = ep
    assert len(found) == len(uniq), (len(found), len(uniq))

    same_leaf = same_item = 0
    mean_diff_items, n_items_list = [], []
    for c in uniq:
        ep = found[c["id"]]
        mu = entity_maps(ep)
        cov_l_top = {l for l in ep["leaves"] if mu[l] & set(c["top5"])}
        cov_l_rnd = {l for l in ep["leaves"] if mu[l] & set(c["rand5"])}
        cov_i_top = {i for i in ep["order_ids"] if any(ep["db"][i]["leaf"] == l for l in cov_l_top)}
        cov_i_rnd = {i for i in ep["order_ids"] if any(ep["db"][i]["leaf"] == l for l in cov_l_rnd)}
        same_leaf += int(cov_l_top == cov_l_rnd)
        same_item += int(cov_i_top == cov_i_rnd)
        mean_diff_items.append(len(cov_i_top ^ cov_i_rnd))
        n_items_list.append(len(ep["order_ids"]))

    n = len(uniq)

    # Standard top-k retrieval metrics against the rule-verifier entity set E*.
    # The worker field ``recall_at_5`` in ``E6/summary.json`` divides hits by
    # min(|E*|, 5); because |E*| averages above 5 that capped denominator
    # overstates recall and is not comparable with the usual definition. We
    # recompute the standard |sel n E*| / |E*| here so the reported number is
    # derived by committed code rather than copied from the capped field.
    def _prec_rec(sel_key: str):
        p, r = [], []
        for c in uniq:
            gold = set(c["E_star"])
            sel = set(c[sel_key])
            p.append(len(gold & sel) / len(sel))
            r.append(len(gold & sel) / len(gold))
        return p, r

    p_top, r_top = _prec_rec("top5")
    p_rnd, r_rnd = _prec_rec("rand5")
    n_boot_e6 = 4000
    rng_e6 = random.Random(13)
    boot_idx = [[rng_e6.randrange(n) for _ in range(n)] for _ in range(n_boot_e6)]
    d_prec = [fmean(p_top[i] - p_rnd[i] for i in ix) for ix in boot_idx]
    d_rec = [fmean(r_top[i] - r_rnd[i] for i in ix) for ix in boot_idx]
    standard_metrics = {
        "definition": (
            "precision@5 = |sel n E*| / |sel| and recall@5 = |sel n E*| / |E*| with E* the "
            "rule-verifier gold entity set; paired case-level bootstrap over the 45 cases"
        ),
        "n_boot": n_boot_e6,
        "seed": 13,
        "mean_gold_set_size": fmean(len(c["E_star"]) for c in uniq),
        "top-A(e)": {
            "precision_at_5": round(fmean(p_top), 6),
            "recall_at_5": round(fmean(r_top), 6),
        },
        "random": {
            "precision_at_5": round(fmean(p_rnd), 6),
            "recall_at_5": round(fmean(r_rnd), 6),
        },
        "paired_delta": {
            "precision_at_5": round(fmean(p_top) - fmean(p_rnd), 6),
            "precision_at_5_ci95": ci_from_diffs(d_prec, n_boot_e6),
            "recall_at_5": round(fmean(r_top) - fmean(r_rnd), 6),
            "recall_at_5_ci95": ci_from_diffs(d_rec, n_boot_e6),
        },
    }

    return {
        "n_cases": n,
        "partial_item_failure_n": sum(int(c.get("partial", 0)) for c in uniq),
        "total_sampled": int(p0["total_sampled"]) + int(p1["total_sampled"]),
        "same_covered_leaves_cases": same_leaf,
        "same_covered_item_id_cases": same_item,
        "mean_symmetric_diff_items": sum(mean_diff_items) / n,
        "max_symmetric_diff_items": max(mean_diff_items),
        "mean_order_items": sum(n_items_list) / n,
        "standard_top5_metrics": standard_metrics,
        "conclusion": (
            "Covered item-id sets are identical under top-A(e) and random on all cases; because apply_entity_repair "
            "replaces covered items by oracle and copies original a2 on all others, the two arms produce byte-identical "
            "repaired allocation JSONs on every case (intervention saturation at 5 selected entities on ~2.62-item episodes)."
            if same_item == n
            else "Covered item-id sets coincide on a subset of cases; identical outcomes on remaining cases arise where uncovered items were already oracle-correct."
        ),
    }


def compute_all(raw_dir: Path, benchmark_dir: Path, n_boot: int = 4000, n_boot_abs: int = 4000, check_evidence_dir: Path | None = None) -> dict:
    recs, _ = load_e1_any(raw_dir)
    e1_part, internal = compute_e1_stats(recs, n_boot=n_boot, n_boot_abs=n_boot_abs)
    e6_cov = compute_e6_coverage(raw_dir, benchmark_dir)

    out = {
        "note": (
            "Supplementary descriptive statistics and paired bootstrap intervals computed from frozen raw run "
            "artifacts by experiments/compute_supplementary_stats.py. They do not modify CSVs or manifest-hashed summary files."
        ),
        **e1_part,
        "E3_diagnostics": compute_e3_diagnostics(raw_dir),
        "E3_rule_judge_alignment": compute_e3_rule_judge_alignment(raw_dir, check_evidence_dir),
        "E4_diagnostics": compute_e4_diagnostics(raw_dir),
        "E6_coverage_determinism_check": e6_cov,
    }

    if check_evidence_dir is not None and (check_evidence_dir / "deployment" / "E1" / "summary.json").is_file():
        s1 = json.loads((check_evidence_dir / "deployment" / "E1" / "summary.json").read_text())
        full_tb = kendall_tau_b(list(zip(internal["_full_v"], [float(r["process_reference"]) for r in recs])))
        full_da = fmean(internal["_full_d"])
        assert max(abs(a - b) for a, b in zip(internal["_full_v"], internal["_full_v_official"])) < 1e-12
        assert abs(full_tb - s1["scorers"]["GATES (full)"]["tau_b"]) < 1e-12, (full_tb, s1["scorers"]["GATES (full)"]["tau_b"])
        assert abs(full_da - s1["scorers"]["GATES (full)"]["d_adv"]) < 1e-12
        for k, ref_ab in s1["ablated_metrics"].items():
            tb_a = kendall_tau_b(list(zip(internal["_ab_v"][k], [float(r["process_reference"]) for r in recs])))
            da_a = fmean(internal["_ab_d"][k])
            assert abs(tb_a - ref_ab["tau_b"]) < 1e-12, (k, tb_a, ref_ab["tau_b"])
            assert abs(da_a - ref_ab["d_adv"]) < 1e-12, (k, da_a, ref_ab["d_adv"])
        out["self_check_against_official_summary"] = "PASS (<1e-12 max abs diff on full and 4 ablated tau_b/d_adv)"
    return out


def _deep_close(a, b, tol: float = 1e-9, path: str = "") -> List[str]:
    errs: List[str] = []
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            errs.append(f"{path}: key mismatch {sorted(set(a) ^ set(b))[:5]}")
        for k in sorted(set(a) & set(b)):
            errs.extend(_deep_close(a[k], b[k], tol, f"{path}.{k}"))
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            errs.append(f"{path}: len {len(a)} != {len(b)}")
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                errs.extend(_deep_close(x, y, tol, f"{path}[{i}]"))
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        if not math.isclose(float(a), float(b), abs_tol=tol, rel_tol=0.0):
            errs.append(f"{path}: {a} != {b}")
    else:
        if a != b:
            errs.append(f"{path}: {a!r} != {b!r}")
    return errs


def default_repo_paths():
    here = Path(__file__).resolve().parent
    root = here.parent
    for base in (root, root.parent):
        if (base / "evidence" / "deployment").is_dir():
            return base / "evidence" / "deployment", base / "evidence", base / "benchmark" / "inventory-v1"
    return None, None, None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    r_def, e_def, b_def = default_repo_paths()
    ap.add_argument("--raw-dir", type=Path, default=r_def, help="Raw run root (containing results/E*) or evidence/deployment dir")
    ap.add_argument("--benchmark-dir", type=Path, default=b_def, help="Path to benchmark/inventory-v1")
    ap.add_argument("--evidence-dir", type=Path, default=e_def, help="Evidence dir containing deployment/ and analysis/")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--out", type=Path, help="Write computed stats JSON to this path")
    g.add_argument("--check", action="store_true", help="Recompute and compare against evidence/analysis/deployment_proxy_stats.json")
    ap.add_argument("--n-boot", type=int, default=4000)
    ap.add_argument("--n-boot-abs", type=int, default=4000)
    args = ap.parse_args(argv)

    if args.raw_dir is None or not args.raw_dir.is_dir():
        raise SystemExit("--raw-dir required (evidence/deployment not auto-found)")
    if args.evidence_dir is None:
        # infer evidence dir from an evidence/deployment raw_dir
        cand = args.raw_dir.parent if args.raw_dir.name == "deployment" else args.raw_dir / "evidence"
        args.evidence_dir = cand if (cand / "deployment" / "E1" / "summary.json").is_file() else None

    bdir = args.benchmark_dir
    if bdir is None or not bdir.is_dir():
        here = Path(__file__).resolve().parent
        for cand in (here.parent / "benchmark" / "inventory-v1", here.parent.parent / "benchmark" / "inventory-v1"):
            if cand.is_dir():
                bdir = cand
                break
    if bdir is None or not bdir.is_dir():
        raise SystemExit("benchmark/inventory-v1 not found; pass --benchmark-dir")

    stats = compute_all(
        args.raw_dir,
        bdir,
        n_boot=args.n_boot,
        n_boot_abs=args.n_boot_abs,
        check_evidence_dir=args.evidence_dir,
    )
    if args.check:
        target = args.evidence_dir / "analysis" / "deployment_proxy_stats.json"
        saved = json.loads(target.read_text(encoding="utf-8"))
        errs = _deep_close(stats, saved)
        if errs:
            print(f"STATS CHECK FAILED ({len(errs)} mismatches), first 10:")
            for e in errs[:10]:
                print(" ", e)
            return 1
        print("STATS CHECK: OK (recomputed statistics match", target, "within 1e-9)")
        return 0

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("WROTE", args.out)
    if "self_check_against_official_summary" in stats:
        print("SELF_CHECK", stats["self_check_against_official_summary"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
