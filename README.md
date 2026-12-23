# WTT-RSI reference implementation

WTT-RSI versions a task hierarchy alongside the evidence used to evaluate
tool-using trajectories. GATES combines noisy leaf judgments, fixed-budget
perturbation probes, path weights, segment credit and vetoes.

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
A private deployment study requires separately authorised data, a pinned
seven-table snapshot export, independent human labels and actual language-model
training runs. `check_results.py` validates deployment result tables when used
with the manuscript project's adjacent `results/` and `evidence/` trees.

The draft's older single-seed simulator is retained as a historical diagnostic.
The paired experiments above use separate calibration and held-out probe draws.

See [LICENSE](LICENSE) and [CITATION.cff](CITATION.cff) for reuse and citation.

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
