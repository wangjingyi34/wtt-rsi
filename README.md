# WTT-RSI reference implementation

WTT-RSI versions a task hierarchy alongside the evidence used to evaluate
tool-using trajectories. GATES combines noisy leaf judgments, fixed-budget
perturbation probes, path weights, segment credit and vetoes.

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
On AgentProcessBench, GATES has smaller score changes under a fixed probe
panel, while calibration changes the operating point. The public QA
comparisons on ROPES and DROP estimate small gains from growth, with
paired intervals spanning zero. On the matched SVAMP arithmetic study,
coverage-guided growth changes training membership but lowers exact
match by 1.94 percentage points relative to the fixed tree.

The external policy gate compares the frozen SVAMP edit with the
unchanged supervised anchor and matched fixed-tree update on 500 ASDiv
problems. An edit is applied only when target improvement and each
original arithmetic subcategory's retention requirement both pass.
The release records the gate decision, both matched comparisons, the
bound for each class, and per-question correctness.

Policy-gate outcome: the edit was rejected. Against the matched fixed policy, target accuracy changed by +0.50 percentage points with a one-sided lower bound of -1.33 points. Against the pre-edit anchor the change was -0.33 points. Full results and class-specific bounds are in [the calibration record](evidence/analysis/asdiv-policy-gate-v1-calibration.json).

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
the veto changes clean false acceptance by -4.14 points and clean
sensitivity by -4.65 points. Refitting the two rules under a
shared calibration cap changes the trade-off.

The [GSM8K study protocol](experiments/deployment/GSM8K_GROWTH.md)
uses separate calibration and confirmation panels. The calibration gate
rejected the refinement. Its independent shadow contrast was
-0.25 points (95% CI [-1.08, +0.50]).

From the manuscript root, replay the isolated veto:

```sh
python3 -m experiments.gates_veto_ablation evidence/deployment/E1
```

## Rationale-enabled GSM8K growth

The [rationale-enabled protocol](experiments/deployment/GSM8K_REASONED.md)
compares matched 35B updates with worked solutions and a shared 128-token
decoding cap. The independent calibration panel has 160 questions. The
gate rejected the split. On 320 fresh official-test questions across
seeds 13, 29 and 47, the shadow contrast is +0.10 points
(95% CI [-1.56, +1.88]). The fixed and edit arms
score 393/960 and 394/960, respectively.

The [calibration record](evidence/analysis/gsm8k-rationale-v1-calibration.json), [frozen plan](evidence/analysis/gsm8k-rationale-v1-plan.json)
and [confirmation record](evidence/analysis/gsm8k-rationale-v1-confirmation.json) accompany the
[run manifest](evidence/analysis/gsm8k-rationale-v1-run-manifest.json) and paired receipts. The prior
short-answer study is included above.

### Longer generation allowance

The 128-token calibration showed frequent truncation on the target
subclass. A matched 256-token follow-up uses the same calibration
rules and 280 additional official-test questions. The gate rejected the
split. The shadow contrast is -0.36 points
(95% CI [-2.02, +1.43]). The fixed and edited arms score
745/840 and 742/840, respectively.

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
[GSM8K failure analysis](evidence/analysis/gsm8k-long-v1-selection-diagnosis.json)

## Evidence for the three contributions

- **World-task decision tree.** The ledger split improves adjustment exact
  match on the controlled holdout in each of the three seeds. A flat
  filter using the same case-type labels reproduces all 720 selections.
  Stable gains from updating model weights with adaptive growth remain
  unconfirmed on the public tasks.
  [Ledger sensitivity and flat-filter control](evidence/analysis/ledger-growth-v3-confirm-sensitivity.json)
- **GATES.** The fixed-cutoff veto lowers false acceptance and sensitivity.
  In leave-one-domain-out APB calibration, the refitted veto raises both
  rates relative to the refitted robust mean in all three clean test domains.
  [Cross-domain replay](evidence/analysis/gates-veto-domain-transfer-v1.json)
- **RSI capability evaluation.** Held-out S/J/C profiles expose cross-branch
  changes that pooled outcomes can mask. The GPT repeat study supplies
  evidence on score repeatability within a checkpoint.
  [Capability profiles](evidence/analysis/evaluation-portfolio-v1.json) ·
  [GPT scoring](evidence/analysis/gpt-repeat-pilot-v1.json)
