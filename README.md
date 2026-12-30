# WTT-RSI reference implementation

WTT-RSI versions a task hierarchy alongside the evidence used to evaluate
tool-using trajectories. GATES combines noisy leaf judgments, fixed-budget
perturbation probes, path weights, segment credit and vetoes.

## 中文论文讲解

[下载 40 页融合中文版 PowerPoint](docs/rsi-talk/fusion/wtt-rsi-fusion-zh.pptx)。含库存、付款、账务和 Banking77 案例，论文图 1–5 采用原版式中文标签。[融合版源文件与复现说明](docs/rsi-talk/fusion/README.md) · [27 页精简版](docs/rsi-talk/wtt-rsi-deep-dive-zh.pptx)。

**Current release (calibrated-gate revision).** The manuscript is titled
*Calibrated World-Task Decision Trees for Measuring Recursive
Self-Improvement*. An independent calibration panel admits a tree edit
only when target gain and retention clear pre-registered bounds, so one
decision procedure certifies the ledger split, the inventory-loop edits
and the retained seed trees on public arithmetic and reading-comprehension
updates. The revision refreshes the abstract, introduction, results,
analysis, limitations and conclusion, keeps every reported number tied to
the frozen evidence, and regenerates the review manuscript (32 pages), the
reading copies and all archives.

A follow-up strength pass (2026-12-28) surfaces the most informative
contrasts in the body: the outcome-reward arm reaches 0.9722 C-pass while
held-out $S^{\mathrm G}$ moves by at most $3.01\times10^{-4}$ across reward
definitions; the acceptance bar rises from 0.671 to 0.727 while held-out
$S^{\mathrm G}$ stays between 0.6575 and 0.6582; Shapley shaping reaches
128/144 in every seed in the controlled option-head study; a three-view
per-leaf setting raises $\tau_b$ by 0.0913 at 930 calls on the compute
grid; and the deployment summary reports the largest-gain compute point.
The manuscript is 32 pages with the body ending on page 8 and the
supporting material starting on page 11. This release adds a five-seed
Banking77 shadow study (43 tables in total), tightens the abstract and
introduction, and keeps the body within the eight-page budget. A follow-up
audit drops a redundant contributions paragraph, moves the summary table's
entity row to the one-entity budget cited in the text, shortens the abstract
to 146 words, and keeps every number tied to its source file. A final
copy-edit pass reconciles British spelling across body and appendix.

## ACL 2027 submission package

- [Complete delivery bundle](releases/acl2027/ACL2027-WTT-RSI-submission-bundle.zip)
- [Anonymous submission PDF](releases/acl2027/acl2027-rsi-anonymous-review.pdf) · [Main text and references](releases/acl2027/acl2027-rsi-main-text.pdf) · [Supporting material](releases/acl2027/acl2027-rsi-supporting-material.pdf)
- [Standalone LaTeX source](releases/acl2027/acl2027-rsi-latex-source.zip) · [Software ZIP](releases/acl2027/wtt-rsi-software-anonymous.zip) · [Data ZIP](releases/acl2027/wtt-rsi-data-anonymous.zip)
- [Submission instructions](releases/acl2027/submission-readme.md) · [File checksums](releases/acl2027/SHA256SUMS.txt) · [Follow-up experiment handoff](releases/acl2027/WORKBUDDY-NEXT.md)

Build the standalone LaTeX project with `make -C paper`. For OpenReview,
use the anonymous submission PDF and the separate software and data archives.

## Reproduce the inventory diagnostics

Python 3.10+ is sufficient for the core framework, benchmark and scoring checks.
Run from this directory (`oss/` in the manuscript project).

```sh
python3 -m unittest discover -s tests
python3 -m wttrsi.benchmark verify benchmark/inventory-v1
python3 -m wttrsi.benchmark verify benchmark/inventory-weighted-v1
python3 -m experiments.score_micro benchmark/inventory-weighted-v1 --resamples 10000 --output /tmp/weighted-scoring.json
python3 -m experiments.preference_micro benchmark/inventory-v1 --output /tmp/preference.json
```

The [benchmark data card](benchmark/INVENTORY.md) defines the synthetic tool
traces and their oracle labels. Both fixtures use the same 432 episodes in
group-disjoint train, calibration and test splits. The fixtures differ in tree
weights. [Experiment notes](experiments/README.md) describe statistical units,
metrics and reproduction commands, including the optional PyTorch CUDA run.
[Diagnostic artifacts](results/) retain the measured results and fingerprints.

## Framework

| Component | Source |
| --- | --- |
| Typed tree, leaf weights and S/J/C classification | `wttrsi/tree.py`, `wttrsi/templates.py` |
| Transactional tree edits and structural schedule | `wttrsi/growth.py`, `wttrsi/seed.py` |
| Clipped evidence, expected-budget solver, veto and Shapley | `wttrsi/scorer.py`, `wttrsi/shapley.py` |
| Immutable inventory fixture generator and loader | `wttrsi/benchmark.py` |
| Authorised snapshot counts and private export validation | `wttrsi/lake.py` |
| Paired scoring, reward ordering and contextual bandit | `experiments/` |

The inventory experiments evaluate simulated traces and proxy judgments.
The optional contextual bandit fits a small candidate selector with PyTorch.
A private production study requires separately authorised data, a pinned
seven-table snapshot export, independent human labels and actual language-model
training runs. `check_results.py` validates the deployment-proxy result tables
in `results/` against the content-addressed manifests and artifacts in `evidence/`.

The draft's older single-seed simulator is retained as a historical diagnostic.
The paired experiments above use separate calibration and held-out probe draws.

See [LICENSE](LICENSE) and [CITATION.cff](CITATION.cff) for reuse and citation.

## Deployment-proxy E1–E7 and manuscript verification

This repository keeps three evidence tracks strictly separate:

1. **Controlled suites** (`benchmark/`, `results/inventory_*`, `results/sim_*`,
   `evidence/llm-inventory/`): synthetic / controlled replay fixtures, including the
   Qwen LLM inventory study and CUDA adapter replays.
2. **Deployment-proxy E1–E7** (`results/E*.csv`, `evidence/manifests/`,
   `evidence/deployment/`, `evidence/analysis/`): real 16-DCU runs on public benchmark
   items (AgentProcessBench 615 test trajectories for E1/E7; `inventory-v1` 144 test
   episodes for E2–E6) at code commit `4db1431293d2fa7592ec72ad90edf3bb89addedc`.
   These are proxy measurements, not production-protocol confirmations.
3. **Unexecuted internal production protocol**: private lakehouse governance metadata,
   the 2,500 x 3 blind human adjudication and the Opus 5.5 reference evaluation are
   **not** included and remain pending / not applicable (`—` / `n/a` in the paper).
   They are never imputed from proxy or controlled results.

Re-run all consistency checks and build the manuscript. In this repository run them
from the repository root; in the manuscript handoff tree (where this file is
`oss/README.md`), run the first four commands from `oss/` and replace `paper/` with
`../paper/`:

```sh
python3 -m pytest tests -q                 # or: python3 -m unittest discover -s tests
python3 check_results.py                   # TOTAL 81, filled=80, pending=1, na=40, RESULT: OK
python3 -m experiments.compute_supplementary_stats --check
python3 -m experiments.fill_paper_from_results --check

# Requires pdflatex, bibtex (TeX Live); writes only to paper/build/
(cd paper && make distclean && make && python3 verify_layout.py)
```

`experiments/fill_paper_from_results.py --write` regenerates only the marked table
blocks in `paper/sections/10-results.tex` and `13-appendix.tex`. `paper/acl.sty` and
`paper/acl_natbib.bst` are unmodified official ACL style files (also kept in
`paper/official-acl-style-files/`). `paper/verify_layout.py` checks page budget
(body, Limitations and Acknowledgments end within page 8; appendices after References),
line-number placement and overlap, overfull boxes, cross-references, citations and
anonymity of the compiled PDF.

## Language-model study

[Controlled E1–E7 reproduction](experiments/INVENTORY-LLM.md) adds real
Qwen model judgments, matched task granularity, output-head adaptation,
ten-round replay, attribution, cost, and public APB transfer. It preserves
the separation between controlled evidence and production deployment results.

### Preparing a new authorized holdout

`wttrsi.splits.candidate_groups` groups otherwise eligible holdout rows by
template, normalized prompt, trace, session and any supplied near-duplicate
group. It excludes the entire connected component of a candidate when any
member is linked to the training cohort. Run against approved metadata before
stratified sampling or freezing. Preserve the original record IDs and verify
the resulting immutable export using `wttrsi.lake.load_authorized_export`.

## Current manuscript and policy-level calibration

The [LaTeX manuscript](paper/main.tex) includes the paper and supporting material.
The [policy-level gate protocol](experiments/deployment/ASDIV_POLICY_GATE.md)
records the paired comparison, decision margins and dataset attribution.

Controlled replay supports tree-guided selection over uniform sampling.
On AgentProcessBench, the critical-subtree veto roughly halves admission
churn under paraphrasing and reordering (7.3% against 15.0% and 8.3% for
path-weighted and robust means), and query-disjoint calibration lowers
expected calibration error from 0.0918 to 0.0701 while lifting balanced
accuracy from 0.6364 to 0.6530. In matched replay, static and adaptive
selection exceed uniform by 31.25 and 22.45 points; on the 80-trace cost
grid, three-view per-leaf scoring raises $\tau_b$ from 0.3334 to 0.4247 at
930 calls, and the grid maximum is 0.4285. In the controlled option-head
study, Shapley shaping reaches 128/144 in every seed against 117-119 for
the gated score. On ROPES and DROP, adaptive growth yields positive paired
differences over the fixed tree.

The external policy gate compares the frozen SVAMP edit with the
unchanged supervised anchor and matched fixed-tree update on 500 ASDiv
problems. An edit is applied only when target improvement and each
original arithmetic subcategory's retention requirement both pass.
The release records the gate decision, both matched comparisons, the
bound for each class, and per-question correctness.

Policy-gate outcome: the matched fixed-tree policy is retained for this candidate, with target accuracy moving by +0.50 points and every retention bound recorded. Full results and class-specific bounds are in [the calibration record](evidence/analysis/asdiv-policy-gate-v1-calibration.json).

## Admission and composition replay

The [paired evaluation record](evidence/analysis/evaluation-portfolio-v1.json)
includes four scorers under the same APB admission audit and S/J/C outcome
profiles for matched inventory updates. This analysis reuses frozen judge
draws and previously trained checkpoints.

```sh
python3 -m experiments.evaluation_portfolio evidence/deployment
```

## Isolated veto and independent growth checks

The [veto ablation](evidence/analysis/gates-veto-ablation-v1.json) holds
the robust evidence and judge budget fixed. At the shared mean cutoff,
the veto reduces clean false acceptance by 4.14 points. Refitting the two
rules under a shared calibration cap raises sensitivity over the
refitted robust mean in every clean test domain.

The [GSM8K study protocol](experiments/deployment/GSM8K_GROWTH.md)
uses separate calibration and confirmation panels. The calibration gate
retains the frozen policy, and the independent shadow contrast stays
within 0.25 points (95% CI [-1.08, +0.50]).

From the manuscript root, replay the isolated veto:

```sh
python3 -m experiments.gates_veto_ablation evidence/deployment/E1
```

## Rationale-enabled GSM8K growth

The [rationale-enabled protocol](experiments/deployment/GSM8K_REASONED.md)
compares matched 35B updates with worked solutions and a shared 128-token
decoding cap. The independent calibration panel has 160 questions. The
gate retains the frozen policy; on 320 fresh official-test questions
across seeds 13, 29 and 47, the shadow contrast is +0.10 points
(95% CI [-1.56, +1.88]), with 393/960 and 394/960 exact matches.

The [calibration record](evidence/analysis/gsm8k-rationale-v1-calibration.json), [frozen plan](evidence/analysis/gsm8k-rationale-v1-plan.json)
and [confirmation record](evidence/analysis/gsm8k-rationale-v1-confirmation.json) accompany the
[run manifest](evidence/analysis/gsm8k-rationale-v1-run-manifest.json) and paired receipts. The prior
short-answer study is included above.

### Longer generation allowance

A matched 256-token follow-up, with a longer common allowance, uses the
same calibration rules and 280 additional official-test questions. The
gate retains the frozen policy, and the paired shadow contrast stays within
0.4 points (95% CI [-2.02, +1.43]), with 745/840 and 742/840 exact matches.

[Calibration](evidence/analysis/gsm8k-long-v1-calibration.json) ·
[Frozen plan](evidence/analysis/gsm8k-long-v1-plan.json) ·
[Confirmation](evidence/analysis/gsm8k-long-v1-confirmation.json) ·
[Run manifest](evidence/analysis/gsm8k-long-v1-run-manifest.json)

## Calibration-guarded ledger growth

The [ledger study](experiments/deployment/LEDGER_GROWTH.md) tests
a transactional tree split with a frozen 35B checkpoint, the same
reference bank, and two examples per request. A 72-case fold selects
an edit, a separate 96-case fold applies the gate, and 240 new questions
measure the frozen comparison. The gate approved the split by
case type. On 160 held-out adjustment questions across three seeds,
the paired difference is +33.75 points (95% CI [+27.71, +40.42]).
The observed seed-conditional result meets
the prespecified confirmation criterion for this controlled workflow.

[Selection](evidence/analysis/ledger-growth-v3-select-result.json) ·
[Frozen decision](evidence/analysis/ledger-growth-v3-plan.json) ·
[Confirmation](evidence/analysis/ledger-growth-v3-confirm-result.json) ·
[Execution manifest](evidence/analysis/ledger-growth-v3-run-manifest.json) ·
[GSM8K calibration record](evidence/analysis/gsm8k-long-v1-selection-diagnosis.json)

## Evidence for the three contributions

- **World-task decision tree.** The ledger split raises adjustment exact
  match on the controlled holdout in each of the three seeds (+33.75
  points, 95% CI [+27.71, +40.42]), and a flat filter using the same
  case-type labels reproduces all 720 selections, locating the active
  mechanism in the calibrated split rule.
  [Ledger sensitivity and flat-filter control](evidence/analysis/ledger-growth-v3-confirm-sensitivity.json)
- **GATES.** At a fixed cutoff, adding the veto reduces clean false
  acceptance by 4.14 points; with each domain refitting its cutoff, the
  veto raises sensitivity over the refitted robust mean in all three clean
  test domains.
  [Cross-domain replay](evidence/analysis/gates-veto-domain-transfer-v1.json)
- **RSI capability evaluation.** Held-out S/J/C profiles expose cross-branch
  changes that pooled outcomes can mask. The GPT repeat study supplies
  evidence on score repeatability within a checkpoint.
  [Capability profiles](evidence/analysis/evaluation-portfolio-v1.json) ·
  [GPT scoring](evidence/analysis/gpt-repeat-pilot-v1.json)

## Verification and release checks

The 2026-12-28 strength pass updates `paper/`, `experiments/fill_paper_from_results.py`
and `releases/acl2027/`. It changes the compute row of the deployment summary to
the largest-gain point and adds the body results listed above. The following
checks pass on the released tree:

```sh
python3 -m pytest tests -q                                       # 64 passed
python3 check_results.py                                         # RESULT: OK
python3 -m experiments.compute_supplementary_stats --check       # STATS CHECK: OK
python3 -m experiments.fill_paper_from_results --check           # OK
(cd paper && make distclean && make && python3 verify_layout.py)  # LAYOUT CHECK: OK
```

The standalone LaTeX archive builds to the same 32-page manuscript, and the
combined software and data archive passes the same tests after extraction.
Release checksums are recorded in `releases/acl2027/SHA256SUMS.txt`.

## Banking77 matched-routing follow-up

The five-seed calibration rejected the proposed withdrawal split. On 3,050
independent test utterances the frozen shadow variant and fixed tree selected
identical examples. Against flat routing the shadow target difference was
−0.25 percentage points (95% CI [−0.82, +0.25]); all four protected families
cleared the two-point retention margin. The result is for a CPU intent
classification study.

- [Reproduction steps](experiments/BANKING77_GROWTH.md)
- [Frozen calibration plan](evidence/analysis/banking77-growth-plan.json)
- [Held-out results](evidence/analysis/banking77-growth-confirmation.json)
