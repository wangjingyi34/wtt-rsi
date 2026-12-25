"""Render the controlled study's paired contrasts and ten-round replay."""

from __future__ import annotations

import json
from pathlib import Path
from statistics import fmean

import matplotlib.pyplot as plt

FIG = Path(__file__).resolve().parent
EVIDENCE = FIG.parents[1] / "evidence" / "llm-inventory"
main = json.loads((EVIDENCE / "report.json").read_text())
apb = json.loads((EVIDENCE / "apb-transfer.json").read_text())
cuda = json.loads((EVIDENCE / "cuda" / "curriculum-summary.json").read_text())
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.2, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})
figure, (ax, bx, cx) = plt.subplots(3, 1, figsize=(3.05, 5.30),
                                gridspec_kw={"height_ratios": [1, 1.55, 0.88]}, layout="constrained")
contrasts = [(main["E1"]["summary"]["paired_tau_difference"],
              main["E1"]["summary"]["paired_ci95"])]
contrasts += [(apb["datasets"][domain]["delta_tau"], apb["datasets"][domain]["delta_tau_ci95"])
              for domain in ("hotpotqa", "tau2")]
for y, (estimate, (low, high)) in zip((2, 1, 0), contrasts):
    ax.errorbar(estimate, y, xerr=[[estimate - low], [high - estimate]], fmt="o",
                color="#235671", capsize=2.7, markersize=4)
ax.axvline(0, color="#58626c", linestyle="--", linewidth=0.8)
ax.set_yticks([2, 1, 0], labels=["Inventory", "HotpotQA", "Tau2"])
ax.set_title("(a) Ranking contrast", loc="left", fontweight="bold", fontsize=8.6)
ax.set_ylim(-0.4, 2.4)
ax.set_xlabel("Kendall difference (GATES − Tree-mean)")
for arm, style, name in (("full", "-", "Full"), ("static-tree", "--", "Static tree")):
    head = [[r["heldout_successes"] for r in seed[arm]] for seed in main["E4"].values()]
    lora = [seed[arm] for seed in cuda["per_seed_success_counts"].values()]
    for traces, color, kind in ((head, "#235671", "Head"), (lora, "#932a3b", "LoRA")):
        mean = [fmean(run[i] for run in traces) / 144 for i in range(11)]
        bx.plot(range(11), mean, label=f"{kind}, {name}", linewidth=1.35,
                color=color, linestyle=style, marker="o" if kind == "Head" else "s",
                markevery=[10], markersize=3.0)
bx.set_title("(b) Ten-round curriculum replay", loc="left",
             fontweight="bold", fontsize=8.6)
bx.set_xlabel("Round")
bx.set_ylabel("Exact success rate")
bx.set_xticks(range(0, 11, 2))
bx.grid(axis="y", color="#d8dfe5", linewidth=0.55)
bx.legend(loc="upper center", bbox_to_anchor=(0.5, -0.29), ncol=2, frameon=False,
          fontsize=7.25, columnspacing=0.9)
cx.set_title("(c) CUDA endpoints by seed", loc="left", fontweight="bold", fontsize=8.6)
for at, (seed, runs) in zip((2, 1, 0), sorted(cuda["per_seed_success_counts"].items())):
    difference = 100 * (runs["full"][-1] - runs["static-tree"][-1]) / 144
    cx.plot(difference, at, "o", color="#932a3b", markersize=4)
cx.axvline(0, color="#58626c", linestyle="--", linewidth=0.8)
cx.set_yticks([2, 1, 0], labels=["Seed 13", "Seed 29", "Seed 47"])
cx.set_ylim(-0.4, 2.4)
cx.set_xlabel("Full − Static tree (percentage points)")
figure.savefig(FIG / "fig5_empirical.pdf", metadata={"Title": "Controlled empirical results"})
