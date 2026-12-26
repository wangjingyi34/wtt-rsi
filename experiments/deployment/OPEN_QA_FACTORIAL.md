# Open-response 35B LoRA factorial study

The study randomises the initial LoRA and candidate ordering by seed, then uses
paired initial state and candidate questions within each seed. The interventions
form a two-by-two comparison of rubric refinement and branch reweighting. The
fixed update budget is 12 candidates and four selected trajectories per round,
four rounds, and one optimiser step per round. Each generation has a 20-token
cap; token counts are observed and can differ.

The ranking judge sees passages, questions and model answers. Public SQuAD
answer keys support shared supervised warm-up on the training split, threshold
selection on calibration, and normalized exact-match evaluation on test. The
calibration and test article identities are disjoint from train. Question IDs
from the earlier reading-comprehension probe are excluded from all three
cohorts. The earlier study and the factorial study can share articles.

To regenerate the prompt manifest from the official SQuAD 2.0 dev JSON and the
prior release receipt:

```sh
python3 -m experiments.open_qa_factorial_cohort dev-v2.0.json \
  evidence/analysis/squad-gate-study-v1.json cases.json
```

Use the 35B BF16 model and tokenizer at `/model/bf16`, the Qwen3-0.6B rubric
judge at `/judge`, and the pinned Transformer runtime at `/deps/runtime`.
The worker imports the existing `bf16_common` and its dependencies plus
`squad_gate_transfer` and `production_e1_hygon_smoke`. Stage `cases.json`
in the read-only worker code mount. Set `CASE_SHA256`, `N_DCU`, `SEEDS` and
the generation microbatch size `GEN_BS`. The worker emits numerical
`QA_ANCHOR`, `QA_ROUND`, `QA_TEST` and `QA_DONE` receipts to standard output.

The result checker requires both completed Job receipts. It validates overlap,
arm and seed coverage, membership of each update, equal budgets, refinement
and weight trajectories, gate shortfalls, and identical held-out coverage.
It resamples complete held-out articles for the paired contrasts and the
growth-by-reweighting interaction.
