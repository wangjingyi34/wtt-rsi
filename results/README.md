# Result slots · E1–E7

This folder is the **only** place where deployment results may enter the paper.
The CSVs enumerate the deployment experiments in the appendix
(`paper/sections/13-appendix.tex`, `\label{app:results}`).

## Conventions

| Cell | Meaning |
| --- | --- |
| empty | slot pending: no frozen run artefact yet; the paper prints `—` |
| `na` | not applicable (the paper prints `n/a`, e.g. the reference row's GC/H) |
| number | a real measured value (mean over seeds; CI goes to the manifest/evidence) |
| `manifest_id` | **required** once any metric cell of the row is filled |

`manifest_id` names the pinned run record
`<snapshot_id, tree_version, params_sha256, git_commit>` (plus seed and
`run_id`); keep the full record in `../evidence/` or in the lake table and put
its id here.  A filled row without a manifest is rejected by the checker.

## Mapping to the appendix tables

| CSV | Appendix table | Experiment | Notes |
| --- | --- | --- | --- |
| `E1_scoring.csv` | `tab:app-e1` | E1 scoring fidelity | columns: `scorer, tau_b, rho, d_adv, ece, credit_mae`; APB `process_reference = mean(y)`, `gate_ref = 1[final_human == 1]`; non-GATES `credit_mae` is `na` |
| `E2_granularity.csv` | `tab:app-e2` | E2 granularity S/J/C | `pass` column for S/J/C rows; the `Composition (C given leaves)` row carries its value in `composition` and `na` elsewhere |
| `E3_posttrain.csv` | `tab:app-e3` | E3 post-training | `Reference (Opus 5.5)` row: `GC` and `H` are `na` |
| `E4_rsi_rounds.csv` | `tab:app-rsi` | E4 RSI rounds | milestone rows 0, 1, 2, 4, 6, 8, 10; `levels`/`leaves` come from the complete per-arm ledger; `q_1_minus_alpha` is the round quantile |
| `E5_ablation.csv` | `tab:app-e5` | E5 leave-one-out | paired on identical draws/episodes: `delta_tau_b`, `delta_C_pass`, `delta_S_G` = with − without (positive favours full); `delta_d_adv` = `Δ_adv(with) − Δ_adv(without)` where `Δ_adv` is mean score drop under attack (negative favours full) |
| `E6_attribution.csv` | `tab:app-e6` (also text §10) | E6 attribution | 45 paired calibration episodes merged across two 1,500 s budget-capped shards (target 100/shard not reached in budget); precision@5 and judge `S^G` intervention gain per arm, plus rule-verifier exact recovery in `evidence/deployment/E6/summary.json` |
| `E7_cost.csv` | `tab:app-e7` (also text §10) | E7 cost sweep | 48 fixed keys `(K,B,m)`. `per-leaf` denotes the uncapped condition. Record total prompt and completion tokens and marginal τ_b per additional 1,000 judge calls. |

## Validate

From the repository root (in the manuscript handoff tree, use `cd oss` instead):

```bash
python3 check_results.py
python3 -m experiments.compute_supplementary_stats --check
python3 -m experiments.fill_paper_from_results --check
```

Expected `check_results.py` summary: `TOTAL 81, filled=80, pending=1, na=40, RESULT: OK`.
The checker enforces the schema, rejects non-numeric cells, and verifies that every
filled row references a `dlrsi.manifest/v2` record whose declared artifact SHA-256
hashes match the files under `evidence/`.

## Filling the paper

1. Put the measured values into the CSV (one pinned run per seed; report the
   mean in the CSV, keep seed-level rows in the evidence archive).
2. Regenerate the managed LaTeX blocks (do not hand-edit between the
   `DEPLOYMENT TABLES` / `MAIN DEPLOYMENT SUMMARY` markers):
   `python3 -m experiments.fill_paper_from_results --write`.
3. Never fill a deployment cell from the diagnostic simulator outputs
   (`results/sim_*.json` or `results/inventory_*_*.json`), which live in this
   folder only as historical controlled-simulator records.
4. Rebuild and check (`cd paper && make distclean && make && python3 verify_layout.py`):
   body and Limitations/Acknowledgments stay ≤ 8 pages (References may continue),
   appendices follow References, and there are 0 undefined references and 0
   overfull boxes.

## 冻结证据校验

有数值的行必须引用 `evidence/manifests/<manifest_id>.json`。清单使用
`dlrsi.manifest/v2`，声明 `kind=deployment`、对应实验和 manifest ID，
并记录快照包标识、树版本、冻结参数摘要、完整代码提交和证据文件摘要。
`benchmark/manifest.example.json` 是字段示例（`oss/` 镜像布局下为 `oss/benchmark/manifest.example.json`）。校验器核对文件存在性、
边界及 SHA-256，拒绝 NaN、无穷和诊断清单。提交入表前还需人工核对
运行身份、逐条记录与聚合程序，内容摘要只能核验一致性。
