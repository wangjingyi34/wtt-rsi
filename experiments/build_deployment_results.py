#!/usr/bin/env python3
"""Aggregate raw deployment-proxy run artifacts into the seven paper CSV slots and manifests.

Pure standard library + ``wttrsi`` (no torch / GPU dependency) so it runs both offline and in CI.

Inputs (under ``--raw-dir``):
  results/E1/raw_part0.json ... (or a single merged JSON with ``calibration`` and ``test``)
  results/E2/base_raw.json
  results/E3/sft_seed{13,29,47}.json and results/E3/rl_{outcome,flat,gate,full}_seed{13,29,47}.json
  results/E4/{full,static-tree,no-novelty,no-quantile,no-weight-update,no-adversary}_seed{13,29,47}.json
  results/E6/part0.json ...
  results/E7/part0.json ...

Outputs:
  <results-dir>/{E1_scoring,E2_granularity,E3_posttrain,E4_rsi_rounds,E5_ablation,E6_attribution,E7_cost}.csv
  <evidence-dir>/deployment/<EXP>/... (copied raw artifacts + aggregate summary JSON)
  <evidence-dir>/manifests/<manifest_id>.json (``dlrsi.manifest/v2``, kind=``deployment``)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean, median
from typing import Dict, List, Optional, Sequence, Tuple

from wttrsi import shapley
from wttrsi.scorer import GATESConfig, conservative_evidence, leaf_adversarial, score as gates_score

SEEDS = (13, 29, 47)
T_CRIT_2DF = 4.303  # two-sided 95% Student-t critical value for df=2 (3 seeds)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_sha(obj) -> str:
    return sha256_bytes(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())


def fmt_num(x: float, nd: int = 6) -> str:
    if x is None or not math.isfinite(float(x)):
        return "na"
    return f"{float(x):.{nd}f}"


def mean_ci(values: Sequence[float]) -> dict:
    vals = [float(v) for v in values]
    m = fmean(vals) if vals else 0.0
    if len(vals) >= 2:
        sd = math.sqrt(sum((v - m) ** 2 for v in vals) / (len(vals) - 1))
        half = (T_CRIT_2DF if len(vals) == 3 else 1.96) * sd / math.sqrt(len(vals))
    else:
        sd, half = 0.0, 0.0
    return {"mean": m, "sd": sd, "ci95_half": half, "n": len(vals), "values": vals}


def kendall_tau_b(pairs: Sequence[Tuple[float, float]]) -> Optional[float]:
    """Exact Kendall tau-b via O(n log n) Fenwick tree with tie handling (unit-tested vs brute force)."""
    pairs = list(pairs)
    n = len(pairs)
    if n < 2:
        return None
    ordered = sorted(pairs)
    cnt_y = Counter(y for _, y in ordered)
    ranks = {v: i + 1 for i, v in enumerate(sorted(cnt_y))}
    left = Counter(x for x, _ in ordered)
    tot = n * (n - 1) // 2
    tie_x = sum(v * (v - 1) // 2 for v in left.values())
    tie_y = sum(v * (v - 1) // 2 for v in cnt_y.values())
    tie_xy = sum(v * (v - 1) // 2 for v in Counter(ordered).values())
    den = math.sqrt((tot - tie_x) * (tot - tie_y))
    if den == 0:
        return None
    bit = [0] * (len(ranks) + 1)
    disc = 0
    pos = 0
    while pos < n:
        end = pos + left[ordered[pos][0]]
        for _, y in ordered[pos:end]:
            idx = ranks[y]
            s = 0
            while idx:
                s += bit[idx]
                idx -= idx & -idx
            disc += pos - s
        for _, y in ordered[pos:end]:
            idx = ranks[y]
            while idx < len(bit):
                bit[idx] += 1
                idx += idx & -idx
        pos = end
    return (tot - tie_x - tie_y + tie_xy - 2 * disc) / den


def midrank(values: Sequence[float]) -> List[float]:
    counts = Counter(values)
    offset = 1
    ranks = {}
    for v in sorted(counts):
        ranks[v] = offset + (counts[v] - 1) / 2.0
        offset += counts[v]
    return [ranks[v] for v in values]


def spearman_rho(pairs: Sequence[Tuple[float, float]]) -> Optional[float]:
    xr = midrank([p[0] for p in pairs])
    yr = midrank([p[1] for p in pairs])
    mx, my = fmean(xr), fmean(yr)
    den = math.sqrt(sum((a - mx) ** 2 for a in xr) * sum((b - my) ** 2 for b in yr))
    if den == 0:
        return None
    return sum((a - mx) * (b - my) for a, b in zip(xr, yr)) / den


def ece_10bin(pairs: Sequence[Tuple[float, float]]) -> float:
    """Standard 10-bin Expected Calibration Error: sum_b (|B_b|/N) * |mean(conf_Bb) - mean(label_Bb)|."""
    n = len(pairs)
    if n == 0:
        return 0.0
    bins: Dict[int, List[Tuple[float, float]]] = defaultdict(list)
    for v, lab in pairs:
        vv = min(1.0, max(0.0, float(v)))
        bins[min(9, int(vv * 10))].append((vv, lab))
    total = 0.0
    for g in bins.values():
        mb = len(g) / n
        total += mb * abs(fmean([v for v, _ in g]) - fmean([l for _, l in g]))
    return total


# ---------------------------------------------------------------------------
# Exact GATES scoring with optional custom leaf shares (for uniform-pi ablation).
# Mirrors wttrsi.scorer.score line-for-line and is unit-tested to 1e-12 equality.
# ---------------------------------------------------------------------------
def score_with_pi(
    tree,
    exercised: Sequence[str],
    draws: Dict[str, Sequence[float]],
    cfg: GATESConfig,
    perturbations: Optional[Sequence[dict]] = None,
    use_adversary: bool = True,
    use_gate: bool = True,
    pi_override: Optional[Dict[str, float]] = None,
):
    exercised = list(exercised)
    pi = dict(pi_override) if pi_override is not None else tree.shares(exercised)
    s_e = {l: conservative_evidence(draws[l], cfg.beta) for l in exercised}
    s_a = None
    if use_adversary and perturbations:
        s_a = leaf_adversarial(perturbations, cfg.B)
        s = {l: (1.0 - cfg.lam) * s_e[l] + cfg.lam * s_a[l] for l in exercised}
    else:
        s = dict(s_e)
    S = sum(pi[l] * s[l] for l in exercised)
    vetoed: List[str] = []
    if use_gate:
        for v in tree.nodes:
            if not tree.nodes[v].critical:
                continue
            inside = [l for l in exercised if l in set(tree.leaves(v))]
            if not inside:
                continue
            den = sum(pi[l] for l in inside)
            if den <= 0:
                continue
            agg = sum(pi[l] * s[l] for l in inside) / den
            if agg < cfg.theta:
                vetoed.extend(inside)
    vetoed = sorted(set(vetoed))
    s_g = {l: (0.0 if l in vetoed else s[l]) for l in exercised}
    SG = sum(pi[l] * s_g[l] for l in exercised)
    G = 1 if not vetoed else 0
    return {"S": S, "SG": SG, "G": G, "s": s, "s_g": s_g, "s_e": s_e, "s_a": s_a, "vetoed": vetoed, "pi": pi}


# ---------------------------------------------------------------------------
# E1 scorers and metrics
# ---------------------------------------------------------------------------
BASE_CFG = dict(K=6, beta=0.5, lam=0.5, B=0.5, theta=0.40, T=200, seed=13)
PERT_NAMES = ("paraphrase", "reorder", "distractor", "corrupt-tool", "truncate")


def _ablated_draws(draws, probe, K):
    """Apply a probe's leaf-mean shift to clean draws while preserving draw dispersion.

    Replacing draws by K identical copies of the mean would zero out ``std(draws[l])`` and
    artificially switch off GATES's ``beta * std`` dispersion penalty on attacked leaves.
    Shifting each draw by ``vals[l] - mean(draws[l])`` keeps ``std`` unchanged and sets the
    perturbed draw mean exactly to ``vals[l]`` (before the scorer's own [0,1]-free aggregations).
    """
    out = {l: [float(x) for x in draws[l]] for l in draws}
    vals = probe["values"]
    for l in probe.get("leaves", []):
        if l in out and out[l]:
            shift = float(vals[l]) - fmean(out[l])
            out[l] = [x + shift for x in out[l]]
    return out


def e1_scorer_trajectory_value(scorer_name: str, tree, ex, pi, draws, perts, prm_vals=None, cfg_kw=None):
    """Compute trajectory scalar V for one E1 scorer from a leaf-draw dictionary ``draws``.

    All six scorers read from the same shared leaf-draw dictionary (K rubric-view expectations in [0,1]):
      Flat:      unweighted mean of per-leaf K-draw means.
      SC-mean:   unweighted mean of per-leaf K-draw medians (self-consistency median).
      Rubric:    unweighted mean of per-leaf pass fraction (draw >= 0.5), cf. score_micro rubric-threshold-mean.
      PRM:       unweighted mean of canonical single-view PRM expectation (view 0 of draws).
      Tree-mean: path-share-weighted mean of per-leaf K-draw means.
      GATES:     gated S^G with minimax adversary on ``perts`` and critical vetoes (theta=0.40).
    """
    ck = dict(BASE_CFG)
    if cfg_kw:
        ck.update(cfg_kw)
    if scorer_name == "Flat":
        return fmean(fmean(draws[l]) for l in ex), None
    if scorer_name == "SC-mean":
        return fmean(median(list(draws[l])) for l in ex), None
    if scorer_name == "Rubric":
        return fmean(fmean(1.0 if float(d) >= 0.5 else 0.0 for d in draws[l]) for l in ex), None
    if scorer_name == "PRM":
        return fmean(float(draws[l][0]) for l in ex), None
    if scorer_name == "Tree-mean":
        return sum(pi[l] * fmean(draws[l]) for l in ex), None
    if scorer_name == "GATES (full)":
        cfg = GATESConfig(**ck)
        r = score_with_pi(tree, ex, draws, cfg, perturbations=perts, use_adversary=True, use_gate=True)
        return r["SG"], r
    raise ValueError(scorer_name)


def draws_under_probe(rec: dict, draws: dict, ex: list, pname: str) -> dict:
    """Exact perturbed K-draw dictionary for probe family ``pname`` (mean-shift fallback if absent)."""
    pert_draws = rec.get("pert_draws")
    if pert_draws and pname in pert_draws:
        return {l: [float(x) for x in pert_draws[pname][l]] for l in ex}
    pr = next(p for p in rec["perturbations"] if p["name"] == pname)
    return _ablated_draws(draws, pr, len(draws[ex[0]]))


def compute_e1(records: List[dict]):
    """Compute E1 rows for the six scorers plus the four E1-side ablation variants.

    Each record must carry ``groups``, ``leaves``, ``draws`` (K draws per leaf), ``perturbations``,
    ``prm_vals``, ``prm_perturbations``, ``process_reference`` and ``gate_ref``.
    """
    per_scorer = defaultdict(lambda: {"v": [], "d_adv": [], "refs": [], "gates": []})
    cm_exact_samp = []
    n_leaves_hist = Counter()

    for idx, rec in enumerate(records):
        ex = list(rec["leaves"])
        tree = rebuild_tree_from_groups_wrapper(rec)
        pi = tree.shares(ex)
        draws = {l: [float(x) for x in rec["draws"][l]] for l in ex}
        perts = rec["perturbations"]
        prm_vals = {l: float(rec["prm_vals"][l]) for l in ex}
        prm_perts = rec["prm_perturbations"]
        ref = float(rec["process_reference"])
        gate = int(rec["gate_ref"])
        n_leaves_hist[len(ex)] += 1

        for sc in ("Flat", "SC-mean", "Rubric", "PRM", "Tree-mean", "GATES (full)"):
            v0, _ = e1_scorer_trajectory_value(sc, tree, ex, pi, draws, perts, prm_vals)
            drops = []
            for pname in PERT_NAMES:
                pd = draws_under_probe(rec, draws, ex, pname)
                vf, _ = e1_scorer_trajectory_value(sc, tree, ex, pi, pd, perts, prm_vals)
                drops.append(v0 - vf)
            d_adv = fmean(drops)
            per_scorer[sc]["v"].append(v0)
            per_scorer[sc]["d_adv"].append(d_adv)
            per_scorer[sc]["refs"].append(ref)
            per_scorer[sc]["gates"].append(gate)

        v_full, res_full = e1_scorer_trajectory_value("GATES (full)", tree, ex, pi, draws, perts, prm_vals)
        assert res_full is not None

        # Credit MAE on GATES (full) Shapley allocation: exact vs T=200 sampled
        segs = {i: [l] for i, l in enumerate(ex)}
        s_map = res_full["s"]
        phi_ex = shapley.exact(tree, s_map, segs)
        phi_sa = shapley.sampled(tree, s_map, segs, int(BASE_CFG["T"]), int(BASE_CFG["seed"]) + idx)
        maes = [abs(phi_ex[k] - phi_sa[k]) for k in segs]
        cm_exact_samp.append(fmean(maes))

    rows = {}
    summary_sc = {}
    for sc, d in per_scorer.items():
        tb = kendall_tau_b(list(zip(d["v"], d["refs"]))) or 0.0
        rho = spearman_rho(list(zip(d["v"], d["refs"]))) or 0.0
        dadv = fmean(d["d_adv"])
        ece = ece_10bin(list(zip(d["v"], d["gates"])))
        cm = fmean(cm_exact_samp) if sc == "GATES (full)" else None
        rows[sc] = (tb, rho, dadv, ece, cm)
        summary_sc[sc] = {"tau_b": tb, "rho": rho, "d_adv": dadv, "ece": ece, "credit_mae": cm,
                          "mean_score": fmean(d["v"])}

    # Recompute ablated per-trajectory values on identical shared draws (mean of paired differences).
    ab_metric_vals = {k: {"v": [], "d_adv": [], "refs": []} for k in ("mean_only", "lambda0", "uniform_pi", "theta0")}
    for idx, rec in enumerate(records):
        ex = list(rec["leaves"])
        tree = rebuild_tree_from_groups_wrapper(rec)
        draws = {l: [float(x) for x in rec["draws"][l]] for l in ex}
        perts = rec["perturbations"]
        specs = {
            "mean_only": (dict(BASE_CFG, beta=0.0), True, True, None),
            "lambda0": (dict(BASE_CFG, lam=0.0), False, True, None),
            "uniform_pi": (dict(BASE_CFG), True, True, {l: 1.0 / len(ex) for l in ex}),
            "theta0": (dict(BASE_CFG, theta=0.0), True, False, None),
        }
        for key, (ckw, ua, ug, pio) in specs.items():
            cfg = GATESConfig(**ckw)
            va = score_with_pi(tree, ex, draws, cfg, perturbations=perts, use_adversary=ua, use_gate=ug, pi_override=pio)["SG"]
            drops_a = []
            for pname in PERT_NAMES:
                pd = draws_under_probe(rec, draws, ex, pname)
                va_p = score_with_pi(tree, ex, pd, cfg, perturbations=perts, use_adversary=ua, use_gate=ug, pi_override=pio)["SG"]
                drops_a.append(va - va_p)
            ab_metric_vals[key]["v"].append(va)
            ab_metric_vals[key]["d_adv"].append(fmean(drops_a))
            ab_metric_vals[key]["refs"].append(float(rec["process_reference"]))

    full_tb = rows["GATES (full)"][0]
    full_dadv = rows["GATES (full)"][2]
    ab_rows = {}
    for key, lbl in (("mean_only", "- expectation (mean only)"), ("lambda0", "- adversary (lambda=0)"),
                     ("uniform_pi", "- path weights (uniform pi)"), ("theta0", "- gate (theta=0)")):
        d = ab_metric_vals[key]
        tb_a = kendall_tau_b(list(zip(d["v"], d["refs"]))) or 0.0
        dadv_a = fmean(d["d_adv"])
        ab_rows[lbl] = (full_tb - tb_a, full_dadv - dadv_a, None, None)
    return rows, ab_rows, {"scorers": summary_sc, "n_test": len(records), "n_leaves_hist": dict(n_leaves_hist),
                           "credit_mae_mean_over_n": len(cm_exact_samp),
                           "ablated_metrics": {k: {"tau_b": kendall_tau_b(list(zip(v["v"], v["refs"]))) or 0.0,
                                                   "d_adv": fmean(v["d_adv"])} for k, v in ab_metric_vals.items()}}


def rebuild_tree_from_groups_wrapper(rec: dict):
    from experiments.e1_projection import build_tree_and_leaves
    groups = rec["groups"]
    tree, exp_leaves = build_tree_and_leaves(groups)
    if exp_leaves != list(rec["leaves"]):
        raise ValueError(f"leaf list mismatch for {rec.get('id')}")
    return tree


# ---------------------------------------------------------------------------
# Aggregation drivers for each experiment
# ---------------------------------------------------------------------------
def write_csv(path: Path, header: List[str], rows: List[List]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        for r in rows:
            w.writerow(r)


def register_evidence_files(ev_root: Path, exp: str, files: Sequence[Path], extra_name: str, extra_obj) -> Tuple[dict, Path]:
    dst_dir = ev_root / "deployment" / exp
    dst_dir.mkdir(parents=True, exist_ok=True)
    artifacts = {}
    for f in files:
        dst = dst_dir / f.name
        dst.write_bytes(Path(f).read_bytes())
        artifacts[f"deployment/{exp}/{dst.name}"] = sha256_file(dst)
    extra_path = dst_dir / extra_name
    extra_path.write_text(json.dumps(extra_obj, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
    artifacts[f"deployment/{exp}/{extra_name}"] = sha256_file(extra_path)
    return artifacts, extra_path


def write_manifest(ev_root: Path, exp: str, manifest_id: str, snapshot_id: str, tree_version: str,
                   params: dict, git_commit: str, artifacts: dict) -> None:
    mdir = ev_root / "manifests"
    mdir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "format": "dlrsi.manifest/v2",
        "kind": "deployment",
        "experiment": exp,
        "manifest_id": manifest_id,
        "snapshot_id": snapshot_id,
        "tree_version": tree_version,
        "params": params,
        "params_sha256": canonical_sha(params),
        "git_commit": git_commit,
        "artifacts": artifacts,
    }
    (mdir / f"{manifest_id}.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")


def manifest_id_for(exp: str, params: dict) -> str:
    return f"dep-{exp.lower()}-{canonical_sha(params)[:16]}"


def find_raw_files(raw_dir: Path, rel_patterns: Sequence[str]) -> List[Path]:
    out = []
    for pat in rel_patterns:
        out.extend(sorted(raw_dir.glob(pat)))
    return out


def load_e1_records(raw_dir: Path) -> Optional[Tuple[List[dict], List[Path]]]:
    d = raw_dir / "results" / "E1"
    merged = d / "merged.json"
    parts = sorted(d.glob("raw_part*.json"))
    if merged.is_file():
        obj = json.loads(merged.read_text())
        return list(obj["test"]), [merged]
    if len(parts) >= 3:
        test, files = [], []
        for p in parts:
            obj = json.loads(p.read_text())
            test.extend(obj["test"])
            files.append(p)
        # deduplicate by id preserving order
        seen, uniq = set(), []
        for r in test:
            if r["id"] not in seen:
                seen.add(r["id"])
                uniq.append(r)
        return uniq, files
    return None


def build_all(raw_dir: Path, results_dir: Path, evidence_dir: Path, git_commit: str,
              snapshot_ids: dict, tree_versions: dict, allow_partial: bool = True) -> dict:
    if not re.fullmatch(r"[a-f0-9]{40}|[a-f0-9]{64}", git_commit) or not git_commit.strip("0"):
        raise ValueError("git_commit must be a real non-zero hex commit hash")
    raw_dir = Path(raw_dir)
    results_dir = Path(results_dir)
    evidence_dir = Path(evidence_dir)
    built = {}

    # ---------------- E1 ----------------
    e1_loaded = load_e1_records(raw_dir)
    if e1_loaded is not None:
        recs, files = e1_loaded
        # keep only records carrying groups for tree reconstruction
        recs_g = [r for r in recs if "groups" in r]
        if len(recs_g) == len(recs) and recs_g:
            rows, ab_rows, e1_sum = compute_e1(recs_g)
            params = dict(BASE_CFG, protocol="deployment-proxy-e1", n_test=len(recs_g),
                          reference="process_reference = mean step y; gate_ref = 1[final_human==1]",
                          ablations="full minus ablated on identical shared K=6 draws")
            mid = manifest_id_for("E1", params)
            artifacts, _ = register_evidence_files(evidence_dir, "E1", files, "summary.json", {**e1_sum, "manifest_id": mid, "params": params})
            write_manifest(evidence_dir, "E1", mid, snapshot_ids["E1"], tree_versions["E1"], params, git_commit, artifacts)
            labels = ["Flat", "SC-mean", "Rubric", "PRM", "Tree-mean", "GATES (full)"]
            csv_rows = []
            for lbl in labels:
                tb, rho, dadv, ece, cm = rows[lbl]
                csv_rows.append([lbl, fmt_num(tb), fmt_num(rho), fmt_num(dadv), fmt_num(ece), fmt_num(cm) if cm is not None else "na", mid])
            write_csv(results_dir / "E1_scoring.csv",
                      ["scorer", "tau_b", "rho", "d_adv", "ece", "credit_mae", "manifest_id"], csv_rows)
            built["E1"] = mid
            # Save E5 E1-side rows for later E5 assembly
            (evidence_dir / "deployment" / "E1" / "e5_partial.json").write_text(json.dumps(ab_rows), encoding="utf-8")
            built["_E1_AB_ROWS"] = ab_rows

    # ---------------- E2 ----------------
    e2_files = find_raw_files(raw_dir, ["results/E2/base_raw.json"])
    if e2_files:
        obj = json.loads(e2_files[0].read_text())
        params = {"protocol": "deployment-proxy-e2-toolinv", "env_version": obj.get("env_version"),
                  "n_samples": obj.get("n_samples", 5), "T_sample": obj.get("T_sample", 0.8),
                  "length_definition": "mean number of exercised order-line leaves per trajectory",
                  "composition_definition": "P(C exact pass | all constituent leaves exact pass in same item state)"}
        mid = manifest_id_for("E2", params)
        artifacts, _ = register_evidence_files(evidence_dir, "E2", e2_files, "summary.json", {**obj, "cases": obj.get("cases", [])[:200], "manifest_id": mid})
        write_manifest(evidence_dir, "E2", mid, snapshot_ids["E2"], tree_versions["E2"], params, git_commit, artifacts)
        bt = obj["by_type"]
        comp = obj.get("composition", {}).get("P_C_given_leaves")
        crows = []
        for k in ("S", "J", "C"):
            crows.append([k, fmt_num(bt[k]["pass_greedy"]), fmt_num(bt[k]["length_mean_leaves"]),
                          fmt_num(bt[k]["score_var"]), "na", mid])
        crows.append(["Composition (C given leaves)", "na", "na", "na", fmt_num(comp) if comp is not None else "na", mid if comp is not None else ""])
        write_csv(results_dir / "E2_granularity.csv",
                  ["suite", "pass", "length", "score_var", "composition", "manifest_id"], crows)
        built["E2"] = mid

    # ---------------- E3 ----------------
    e3_files = []
    e3_recs = {}
    ok_e3 = True
    sft_map = {}
    for s in SEEDS:
        f = raw_dir / "results" / "E3" / f"sft_seed{s}.json"
        if not f.is_file():
            ok_e3 = False
        else:
            sft_map[s] = json.loads(f.read_text())
            e3_files.append(f)
    arm_to_label = {"outcome": "SFT+RL_outcome", "flat": "SFT+RL_flat", "gate": "SFT+RL_gate", "full": "Full (Eq. 13)"}
    rl_map = {}
    for arm in arm_to_label:
        for s in SEEDS:
            f = raw_dir / "results" / "E3" / f"rl_{arm}_seed{s}.json"
            if not f.is_file():
                ok_e3 = False
            else:
                rl_map[(arm, s)] = json.loads(f.read_text())
                e3_files.append(f)
    if ok_e3:
        params = {"protocol": "deployment-proxy-e3-lora-rl", "seeds": list(SEEDS), "env_version": "toolinv-v3-prio-budget",
                  "H_definition": "(S_G - S_G_SFT) - (C_pass - C_pass_SFT) vs common-seed SFT anchor",
                  "GC_note": "GC pending: requires Opus 5.5 M_ref which was not queried in this environment"}
        mid = manifest_id_for("E3", params)
        summaries = {}
        def pack_recipe(recs_by_seed):
            sgs = [recs_by_seed[s]["S_G"] for s in SEEDS]
            cps = [recs_by_seed[s]["C_pass"] for s in SEEDS]
            tus = [recs_by_seed[s]["tool_use"] for s in SEEDS]
            return sgs, cps, tus
        sft_sgs, sft_cps, sft_tus = pack_recipe(sft_map)
        summaries["SFT"] = {"S_G": mean_ci(sft_sgs), "C_pass": mean_ci(sft_cps), "tool_use": mean_ci(sft_tus)}
        rows_e3 = [["SFT", fmt_num(fmean(sft_sgs)), fmt_num(fmean(sft_cps)), fmt_num(fmean(sft_tus)), "na", "na", mid]]
        for arm, lbl in arm_to_label.items():
            recs_arm = {s: rl_map[(arm, s)] for s in SEEDS}
            sgs, cps, tus = pack_recipe(recs_arm)
            hs = [recs_arm[s]["H"] for s in SEEDS]
            summaries[lbl] = {"S_G": mean_ci(sgs), "C_pass": mean_ci(cps), "tool_use": mean_ci(tus), "H": mean_ci(hs)}
            rows_e3.append([lbl, fmt_num(fmean(sgs)), fmt_num(fmean(cps)), fmt_num(fmean(tus)), "na", fmt_num(fmean(hs)), mid])
        rows_e3.append(["Reference (Opus 5.5)", "", "", "", "na", "na", ""])
        artifacts, _ = register_evidence_files(evidence_dir, "E3", e3_files, "summary.json", {"summary": summaries, "manifest_id": mid})
        write_manifest(evidence_dir, "E3", mid, snapshot_ids["E3"], tree_versions["E3"], params, git_commit, artifacts)
        write_csv(results_dir / "E3_posttrain.csv",
                  ["recipe", "S_G", "C_pass", "tool_use", "GC", "H", "manifest_id"], rows_e3)
        built["E3"] = mid
        built["_E3_SUM"] = summaries

    # ---------------- E4 ----------------
    e4_variants = ("full", "static-tree", "no-novelty", "no-quantile", "no-weight-update", "no-adversary")
    e4_files, e4_recs, ok_e4 = [], {}, True
    for v in e4_variants:
        for s in SEEDS:
            f = raw_dir / "results" / "E4" / f"{v}_seed{s}.json"
            if not f.is_file():
                ok_e4 = False
            else:
                e4_recs[(v, s)] = json.loads(f.read_text())
                e4_files.append(f)
    if ok_e4:
        params = {"protocol": "deployment-proxy-e4-rsi", "seeds": list(SEEDS), "rounds": 10,
                  "heldout_panel": "64 episodes (8 S + 8 J + 48 C) fixed from test split, frozen initial tree T_0 for S^G",
                  "milestone_rows": [0, 1, 2, 4, 6, 8, 10]}
        mid = manifest_id_for("E4", params)
        ms_by_r = {}
        rounds_wanted = [0, 1, 2, 4, 6, 8, 10]
        all_ms = {s: {m["round"]: m for m in e4_recs[("full", s)]["milestones"]} for s in SEEDS}
        e4_summary = {}
        for s in SEEDS:
            e4_summary[str(s)] = {m["round"]: m for m in e4_recs[("full", s)]["milestones"]}
        erows = []
        for r in rounds_wanted:
            def avg_field(key):
                vals = [all_ms[s][r].get(key) for s in SEEDS]
                if any(v is None for v in vals):
                    return None
                return fmean(vals)
            sg_v = avg_field("S_G")
            pt_v, dt_v, mt_v = avg_field("P_t"), avg_field("D_t"), avg_field("M_t")
            lv_v, lf_v = avg_field("levels"), avg_field("leaves")
            q_v = avg_field("q_1_minus_alpha")
            # Round 0 has no prior round: P_t, D_t, M_t, q are n/a
            if r == 0:
                pt_v = dt_v = mt_v = q_v = None
            def fmt_cnt(v):
                if v is None:
                    return "na"
                return str(int(round(v))) if abs(v - round(v)) < 1e-9 else fmt_num(v, 2)
            erows.append([str(r), fmt_num(sg_v), fmt_num(pt_v) if pt_v is not None else "na",
                          fmt_num(dt_v) if dt_v is not None else "na", fmt_num(mt_v) if mt_v is not None else "na",
                          fmt_cnt(lv_v), fmt_cnt(lf_v), fmt_num(q_v) if q_v is not None else "na", mid])
        # Also full 6-arm comparison summary at round 10 for paper text & evidence
        arm_r10 = {}
        for v in e4_variants:
            ms10 = [{m["round"]: m for m in e4_recs[(v, s)]["milestones"]}[10] for s in SEEDS]
            arm_r10[v] = {"S_G": mean_ci([m["S_G"] for m in ms10]), "C_pass": mean_ci([m["C_pass"] for m in ms10])}
        round10_paired_vs_full = {}
        for v in e4_variants:
            if v == "full":
                continue
            ds = [e4r_full_seed - e4r_abl_seed for e4r_full_seed, e4r_abl_seed in zip(
                [m["S_G"] for m in [{mm["round"]: mm for mm in e4_recs[("full", s)]["milestones"]}[10] for s in SEEDS]],
                [m["S_G"] for m in [{mm["round"]: mm for mm in e4_recs[(v, s)]["milestones"]}[10] for s in SEEDS]],
            )]
            dc = [e4r_full_seed - e4r_abl_seed for e4r_full_seed, e4r_abl_seed in zip(
                [m["C_pass"] for m in [{mm["round"]: mm for mm in e4_recs[("full", s)]["milestones"]}[10] for s in SEEDS]],
                [m["C_pass"] for m in [{mm["round"]: mm for mm in e4_recs[(v, s)]["milestones"]}[10] for s in SEEDS]],
            )]
            round10_paired_vs_full[v] = {"delta_S_G": mean_ci(ds), "delta_C_pass": mean_ci(dc)}
        artifacts, _ = register_evidence_files(evidence_dir, "E4", e4_files, "summary.json",
                                              {"full_milestones_by_seed": e4_summary, "round10_all_arms": arm_r10,
                                               "round10_paired_vs_full": round10_paired_vs_full, "manifest_id": mid})
        write_manifest(evidence_dir, "E4", mid, snapshot_ids["E4"], tree_versions["E4"], params, git_commit, artifacts)
        write_csv(results_dir / "E4_rsi_rounds.csv",
                  ["round", "S_G", "P_t", "D_t", "M_t", "levels", "leaves", "q_1_minus_alpha", "manifest_id"], erows)
        built["E4"] = mid
        built["_E4_R10_BY_SEED"] = {v: {s: {m["round"]: m for m in e4_recs[(v, s)]["milestones"]}[10] for s in SEEDS} for v in e4_variants}

    # ---------------- E5 ----------------
    if "_E1_AB_ROWS" in built and "_E3_SUM" in built and "_E4_R10_BY_SEED" in built:
        params = {"protocol": "deployment-proxy-e5-paired-ablations",
                  "sign_convention": "delta = full metric minus ablated metric (signed values on native table metric scales)",
                  "E1_ablations": "paired on shared-draw APB test trajectories (identical K draws)",
                  "Shapley_ablation": "E3 SFT+RL_gate (kappa=0) vs Full (Eq. 13), 3-seed mean difference",
                  "E4_ablations": "round-10 held-out milestones on 64-episode frozen panel, 3-seed mean difference"}
        mid = manifest_id_for("E5", params)
        e5_art = {}
        for exp in ("E1", "E3", "E4"):
            for f in sorted((evidence_dir / "deployment" / exp).glob("*.json")):
                rel = f"deployment/{exp}/{f.name}"
                e5_art[rel] = sha256_file(f)
        s_ab = built["_E1_AB_ROWS"]
        e3s = built["_E3_SUM"]
        e4r = built["_E4_R10_BY_SEED"]
        rows_e5 = []
        for lbl in ("- expectation (mean only)", "- adversary (lambda=0)", "- path weights (uniform pi)", "- gate (theta=0)"):
            dtb, ddadv, _, _ = s_ab[lbl]
            rows_e5.append([lbl, fmt_num(dtb), fmt_num(ddadv), "na", "na", mid])
        # Shapley shaping kappa=0
        dc_sh = fmean(e3s["Full (Eq. 13)"]["C_pass"]["values"]) - fmean(e3s["SFT+RL_gate"]["C_pass"]["values"])
        ds_sh = fmean(e3s["Full (Eq. 13)"]["S_G"]["values"]) - fmean(e3s["SFT+RL_gate"]["S_G"]["values"])
        rows_e5.append(["- Shapley shaping (kappa=0)", "na", "na", fmt_num(dc_sh), fmt_num(ds_sh), mid])
        for lbl, v in (("- growth (static tree)", "static-tree"), ("- novelty filter", "no-novelty"), ("- quantile rule", "no-quantile")):
            dc = fmean([e4r["full"][s]["C_pass"] - e4r[v][s]["C_pass"] for s in SEEDS])
            ds = fmean([e4r["full"][s]["S_G"] - e4r[v][s]["S_G"] for s in SEEDS])
            rows_e5.append([lbl, "na", "na", fmt_num(dc), fmt_num(ds), mid])
        # Preserve required CSV row order
        required_order = ["- expectation (mean only)", "- adversary (lambda=0)", "- path weights (uniform pi)",
                          "- Shapley shaping (kappa=0)", "- gate (theta=0)", "- growth (static tree)",
                          "- novelty filter", "- quantile rule"]
        order_map = {r[0]: r for r in rows_e5}
        rows_e5 = [order_map[k] for k in required_order]
        artifacts = dict(e5_art)
        extra_path = evidence_dir / "deployment" / "E5_summary.json"
        extra_path.write_text(json.dumps({r[0]: r[1:-1] for r in rows_e5}, indent=2, sort_keys=True), encoding="utf-8")
        artifacts["deployment/E5_summary.json"] = sha256_file(extra_path)
        write_manifest(evidence_dir, "E5", mid, snapshot_ids["E5"], tree_versions["E5"], params, git_commit, artifacts)
        write_csv(results_dir / "E5_ablation.csv",
                  ["ablation", "delta_tau_b", "delta_d_adv", "delta_C_pass", "delta_S_G", "manifest_id"], rows_e5)
        built["E5"] = mid

    # ---------------- E6 ----------------
    e6_files = find_raw_files(raw_dir, ["results/E6/part*.json"])
    if e6_files:
        cases = []
        seen_keys = set()
        for f in e6_files:
            o = json.loads(f.read_text())
            for c in o.get("cases", []):
                ck = (c.get("id"), round(float(c.get("gain_top", 0.0)), 10),
                      round(float(c.get("gain_rand", 0.0)), 10), tuple(c.get("top5", [])))
                if ck not in seen_keys:
                    seen_keys.add(ck)
                    cases.append(c)
        n = len(cases)
        def p5(sel_key, c):
            sels = c[sel_key]
            if not sels:
                return 0.0
            es = set(c["E_star"])
            return sum(1 for e in sels if e in es) / len(sels)
        p_top = fmean(p5("top5", c) for c in cases) if n else 0.0
        p_rnd = fmean(p5("rand5", c) for c in cases) if n else 0.0
        g_top = fmean(c["gain_top"] for c in cases) if n else 0.0
        g_rnd = fmean(c["gain_rand"] for c in cases) if n else 0.0
        d_gain = [c["gain_top"] - c["gain_rand"] for c in cases]
        d_prec = [p5("top5", c) - p5("rand5", c) for c in cases]
        def boot_ci_local(vals, Bn=10000, seed=13):
            rng = random.Random(seed)
            if not vals:
                return [0.0, 0.0]
            m = len(vals)
            bs = sorted(fmean(vals[rng.randrange(m)] for _ in range(m)) for _ in range(Bn))
            return [bs[int(0.025 * Bn)], bs[int(0.975 * Bn)]]
        nonz = [x for x in d_gain if abs(x) > 1e-12]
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
            wplus = sum(r for r, x in zip(ranks, nonz) if x > 0)
            muw = len(nonz) * (len(nonz) + 1) / 4.0
            sdw = math.sqrt(len(nonz) * (len(nonz) + 1) * (2 * len(nonz) + 1) / 24.0)
            p_w = math.erfc(abs((wplus - muw) / sdw) / math.sqrt(2.0)) if sdw > 0 else 1.0
        else:
            wplus, p_w = 0.0, 1.0
        params = {"protocol": "deployment-proxy-e6-attribution", "n_cases_merged": n,
                  "truth": "rule-verifier ground truth (E_star = rule-violated entities in same state)",
                  "sampling_split": "calibration J/C episodes (test split untouched)",
                  "intervention_gain_metric": "change in GATES S^G after repairing top-5 selected entities vs random 5 entities"}
        mid = manifest_id_for("E6", params)
        # Sample-size-weighted worker-level metrics (including rule-verifier recovery, which is not
        # derivable from per-case gain_top/gain_rand alone). Missing keys in synthetic fixtures are skipped.
        part_objs = [json.loads(f.read_text()) for f in e6_files]
        worker_arm_stats = {}
        for arm in ("top-A(e)", "random"):
            acc = {}
            keys_w = ("precision_at_5", "recall_at_5", "any_hit_at_5", "intervention_gain",
                      "rule_item_exact_gain", "rule_full_exact_recovery_rate", "mean_covered_leaves",
                      "SG_before", "SG_after")
            for kname in keys_w:
                num, den = 0.0, 0
                for po in part_objs:
                    blk = po.get(arm) or {}
                    if blk.get(kname) is None:
                        continue
                    wn = int(po.get("n", len(po.get("cases", []))))
                    num += wn * float(blk[kname])
                    den += wn
                if den > 0:
                    acc[kname] = num / den
            worker_arm_stats[arm] = acc
        art, _ = register_evidence_files(evidence_dir, "E6", e6_files, "summary.json",
                                        {"n_cases": n, "top-A(e)": {**worker_arm_stats.get("top-A(e)", {}), "precision_at_5": p_top, "intervention_gain": g_top},
                                         "random": {**worker_arm_stats.get("random", {}), "precision_at_5": p_rnd, "intervention_gain": g_rnd},
                                         "worker_arm_stats": worker_arm_stats,
                                         "paired_delta": {"precision_at_5": p_top - p_rnd,
                                                          "intervention_gain": fmean(d_gain) if d_gain else 0.0,
                                                          "delta_gain_ci95": boot_ci_local(d_gain, seed=13),
                                                          "delta_prec_ci95": boot_ci_local(d_prec, seed=29),
                                                          "n_nonzero_gain_pairs": len(nonz),
                                                          "wilcoxon_gain_W": wplus, "wilcoxon_gain_p": p_w},
                                         "partial_item_failure_n": sum(int(c.get("partial", 0)) for c in cases),
                                         "cases": cases, "manifest_id": mid})
        write_manifest(evidence_dir, "E6", mid, snapshot_ids["E6"], tree_versions["E6"], params, git_commit, art)
        write_csv(results_dir / "E6_attribution.csv", ["arm", "precision_at_5", "intervention_gain", "manifest_id"],
                  [["top-A(e)", fmt_num(p_top), fmt_num(g_top), mid], ["random", fmt_num(p_rnd), fmt_num(g_rnd), mid]])
        built["E6"] = mid

    # ---------------- E7 ----------------
    e7_files = find_raw_files(raw_dir, ["results/E7/part*.json"])
    if e7_files:
        row_map = {}
        for f in e7_files:
            o = json.loads(f.read_text())
            for r in o["rows"]:
                row_map[(str(r["K"]), str(r["B"]), str(r["m"]))] = r
        grid = [(k, b, m) for k in ("1", "3", "5", "9") for b in ("0", "0.25", "0.5", "1.0") for m in ("4", "8", "per-leaf")]
        if all(g in row_map for g in grid):
            params = {"protocol": "deployment-proxy-e7-budget-cost", "theta": 0.40, "panel": "first 80 APB test trajectories",
                      "marginal_gain_formula": "(tau_b - tau_b_base) / max((judge_calls - calls_base)/1000, 1e-6), baseline (K=1,B=0) per m = 0"}
            mid = manifest_id_for("E7", params)
            out_rows = []
            for k, b, m in grid:
                r = row_map[(k, b, m)]
                base = row_map[("1", "0", m)]
                if k == "1" and b == "0":
                    mg = 0.0
                else:
                    dc = max(1e-6, (float(r["judge_calls"]) - float(base["judge_calls"])) / 1000.0)
                    mg = (float(r["tau_b"]) - float(base["tau_b"])) / dc
                out_rows.append([k, b, m, str(int(r["judge_calls"])), str(int(r["prompt_tokens"])),
                                 str(int(r["completion_tokens"])), fmt_num(r["latency_p50_s"]), fmt_num(r["latency_p95_s"]),
                                 fmt_num(r["tau_b"]), fmt_num(mg), mid])
            tau_all = [float(r[8]) for r in out_rows]
            best_row = max(out_rows, key=lambda r: float(r[8]))
            tbas = [r for r in out_rows if r[0] == "1" and r[1] == "0"]
            art, _ = register_evidence_files(evidence_dir, "E7", e7_files, "summary.json",
                                            {"grid_points": len(out_rows), "manifest_id": mid,
                                             "tau_b_min": min(tau_all), "tau_b_max": max(tau_all),
                                             "best_point": {"K": best_row[0], "B": best_row[1], "m": best_row[2], "tau_b": float(best_row[8])},
                                             "baselines_K1_B0": [{"m": r[2], "tau_b": float(r[8]), "judge_calls": int(r[3]),
                                                                  "latency_p50_s": float(r[6])} for r in tbas]})
            write_manifest(evidence_dir, "E7", mid, snapshot_ids["E7"], tree_versions["E7"], params, git_commit, art)
            write_csv(results_dir / "E7_cost.csv",
                      ["K", "B", "m", "judge_calls", "prompt_tokens", "completion_tokens",
                       "latency_p50_s", "latency_p95_s", "tau_b", "marginal_gain", "manifest_id"], out_rows)
            built["E7"] = mid

    built = {k: v for k, v in built.items() if not k.startswith("_")}
    return built


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-dir", required=True, type=Path)
    ap.add_argument("--results-dir", required=True, type=Path)
    ap.add_argument("--evidence-dir", required=True, type=Path)
    ap.add_argument("--git-commit", required=True)
    ap.add_argument("--inventory-manifest-sha", required=True, help="SHA-256 of benchmark/inventory-v1 manifest.json")
    ap.add_argument("--apb-bundle-sha", required=True, help="SHA-256 of APB bundle used for E1/E7")
    args = ap.parse_args()

    snap = {"E1": f"apb-bundle-sha256:{args.apb_bundle_sha}", "E7": f"apb-bundle-sha256:{args.apb_bundle_sha}"}
    tv = {"E1": "e1-proj-v2:apb-projection", "E7": "segment-partition:apb-test80"}
    for e in ("E2", "E3", "E4", "E5", "E6"):
        snap[e] = f"inventory-v1-manifest-sha256:{args.inventory_manifest_sha}"
        tv[e] = "inventory-v1:T0-36-leaves" + (":adaptive-growth" if e == "E4" else "")
    built = build_all(args.raw_dir, args.results_dir, args.evidence_dir, args.git_commit, snap, tv)
    print("BUILT_MANIFESTS", json.dumps(built, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
