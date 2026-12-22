#!/usr/bin/env python3
"""Run the controlled simulation of Appendix L and write results/.

Usage:  python3 run_sim.py [--seed 20261223] [--n 300]

The output is a diagnostic, not a deployment run: judges are synthetic and the
tree is the seed tree grown by deficit-driven insert-steps.
"""

from __future__ import annotations

import argparse
import json
import os

from wttrsi.sim import SimConfig, run

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=20261223)
    ap.add_argument("--n", type=int, default=300)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    res = run(SimConfig(seed=args.seed, n_traj=args.n))
    path = os.path.join(OUT, f"sim_{args.seed}.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2, sort_keys=True)
    print(f"wrote {path}")
    print(f"{'scorer':<10}{'tau_b':>8}{'ECE':>8}{'d_adv':>8}{'gate':>8}")
    for k, v in res["results"].items():
        print(f"{k:<10}{v['kendall_tau_b']:>8.3f}{v['ece']:>8.3f}"
              f"{v['delta_adv']:>8.3f}{v['gate_acc']:>8.3f}")
    print(f"credit MAE (m<=8): {res['credit']['mae_exact_vs_sampled']:.4f}")


if __name__ == "__main__":
    main()
