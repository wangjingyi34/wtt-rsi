# Rationale-enabled tree growth on GSM8K

We use the [original GSM8K release](https://github.com/openai/grade-school-math).
The panel builder groups questions after normalizing case and punctuation
and masking digits. It excludes every group used in the earlier short-answer
study. It also excludes groups shared with official test from the training
and calibration pools. A deterministic hash separates training and
calibration groups within official train. Training, calibration and
confirmation contain 160, 160 and 320 questions, respectively. Confirmation
comes from official test. Each panel is balanced across four strata, formed
by crossing calculation depth (at least four annotated calculations) with
the presence of division. Exact grouping leaves possible paraphrase and
pretraining overlap.

The proposed edit splits the longer-calculation branch into division and
non-division children. Training examples include the released worked
solutions with inline calculator annotations stripped. At inference the
policy receives the question and a request to show calculations and end
with a numeric final-answer line. A deterministic verifier compares that
line to the reference using decimal arithmetic. An absent or invalid final
line counts as incorrect. The gold solution and routing labels are excluded
from inference prompts.

The three seeds are 13, 29 and 47. Each Qwen4-35B-A3B attention LoRA
worker uses two Hygon DCUs and BF16. Two policies share the same
supervised anchor (16 examples in four updates), then take eight updates
of four examples each. Both policies use the same two retention
examples per update and choose two from the same four target examples.
The fixed tree samples across the parent. The proposed edit takes one
from each child. The optimizer settings, number of examples and update
steps, decoding policy and 128-token generation cap match. Realized
token counts may differ. Each arm uses greedy decoding.

The calibration panel has 80 target and 80 retention questions. The
candidate is eligible only when the one-sided paired 95% lower bound on
the target contrast is strictly positive and the retention lower bound
exceeds -2 percentage points. The decision is frozen and hashed before
the confirmation workers are submitted. When the gate rejects the
candidate, the fixed arm remains active and confirmation measures the
candidate in shadow mode. Confirmation uses the same 320 questions in
all three seeds. We report seed-specific contrasts and a two-sided 95%
paired interval from 10,000 question-group resamples, stratified by
depth and conditional on the three observed seeds. Confirmation requires
changed selections in each seed, three positive seed-level effects and
a strictly positive pooled lower endpoint.

Run the following from the exported software root to regenerate the
cohort and verify the aggregate records. Use the source hashes in the
design record to identify the data release.

```sh
export PYTHONPATH=experiments:experiments/deployment
python3 experiments/gsm8k_reasoned_cohort.py train.jsonl test.jsonl cohort.json
stem=evidence/analysis/gsm8k-rationale-v1
python3 experiments/gsm8k_reasoned_stats.py calibrate \
  "$stem-calibrate-receipts.json" cohort.json "$stem-calibrate-dispatch.json"
python3 experiments/gsm8k_reasoned_stats.py confirm \
  "$stem-confirm-receipts.json" cohort.json "$stem-confirm-dispatch.json" \
  --plan "$stem-plan.json"
```

The public records contain anonymized execution receipts, question
digests, selection IDs, correctness bits and answer-format diagnostics.
Obtain question and solution text from the original release.

## Longer generation allowance

Over 80% of the target completions in the 128-token calibration run
reached the token cap in both arms. The follow-up raises the common cap
to 256 tokens to measure accuracy with more room for the calculation.
The training and calibration groups, update schedule and eligibility
rule carry over. The batch size is 20 in both arms. The 280-item
confirmation panel uses 70 items in each of the four strata, all from
official test groups unused by the short-answer and 128-token studies.

```sh
python3 experiments/gsm8k_long_budget_cohort.py train.jsonl test.jsonl cohort-long.json
stem=evidence/analysis/gsm8k-long-v1
python3 experiments/gsm8k_reasoned_stats.py calibrate \
  "$stem-calibrate-receipts.json" cohort-long.json "$stem-calibrate-dispatch.json"
python3 experiments/gsm8k_reasoned_stats.py confirm \
  "$stem-confirm-receipts.json" cohort-long.json "$stem-confirm-dispatch.json" \
  --plan "$stem-plan.json"
```

The 256-token comparisons use `experiments/deployment/gsm8k_long_budget_worker.py`.
The worker applies the same objective and verifier as the initial study.
Compare arms within each panel. The two confirmation panels contain
different questions.
