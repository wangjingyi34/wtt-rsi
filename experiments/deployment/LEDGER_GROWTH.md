# Calibration-guarded growth on ledger reconciliation

This is an original controlled benchmark. The two adjustment conventions
apply a reserve before or after valuation. The convention must be inferred
from the reference cases. Balance and invoice are established sibling
families with explicit instructions. All answers have an integer oracle.
The held-out panel uses new arithmetic tuples and different wording. It
tests transfer across these changes within the generated workflow.

Three policies use one Qwen4-35B-A3B BF16 checkpoint and the same bank of
96 reference cases. They choose two examples per request using one
IDF-weighted lexical ranker, with identical input and output token caps.
The fixed tree ranks within the existing parent. Two possible ramify edits
split adjustments by the case type or the office named in the request.
The split changes the eligible candidates for the same ranker. The
three seeds vary the deterministic retrieval tie-breaker under one
checkpoint and generation policy. Code routes
from visible fields, while the verifier reads the separate integer oracle.
The edit uses the native WTT transaction and leaves both sibling branches
intact. This is a change to a demonstration-based policy with frozen
weights. The existing LoRA results measure policy training separately.

Selection uses 72 cases to choose the largest paired adjustment gain
among edits preserving both sibling families. This fold also fixes the
absolute accuracy floor independently for each old family from the one-sided Wilson bound of the worst fixed-tree seed, rounded
down in five-point steps. This absolute floor is an operating check.
Exact paired preservation is the retention criterion.
The separate 96-case gate requires a positive one-sided 95% paired lower
bound on adjustment accuracy. For each old family and seed, the selected
implementation must preserve the original prompts and exact outcomes
and reach its frozen accuracy floor. This design preserves the old
routing by construction, then checks its observable behavior. It tests
that isolation strategy within this workflow.

The confirmation worker receives the frozen decision before seeing the
240 held-out cases. Stability requires a committed edit, changed
selections and positive adjustment contrasts in every seed, positive
pooled and adjustment two-sided 95% lower endpoints, and the same
old-family protection. Intervals condition on the three observed seeds
and use 10,000 paired block resamples. Each block contains the same
proportions of all three families. Token counts and answer parsing are
recorded separately. Model weights and private environment settings
come from the experiment runner.

A 96-token preflight used the selection fold only. We increased both
arms' budget to 384 and allowed typographic markup on the numeric final
line before the full selection run. Mixed-family generation batches yielded occasional discordance on old
requests with identical prompts. We kept that diagnostic and repeated
selection with task families in separate batches. Guard and confirmation
use this family-isolated protocol. The response token cap is shared across arms.

Run from the exported software root after extracting the software and
data archives together.

```sh
export PYTHONPATH=.:experiments:experiments/deployment
stem=evidence/analysis/ledger-growth-v3
python3 experiments/ledger_growth_audit.py select "$stem-select-receipts.json" "$stem-select-dispatch.json" \
  --freeze /tmp/ledger-selection.json
python3 experiments/ledger_growth_audit.py guard "$stem-guard-receipts.json" "$stem-guard-dispatch.json" \
  --plan /tmp/ledger-selection.json --freeze /tmp/ledger-plan.json
python3 experiments/ledger_growth_audit.py confirm "$stem-confirm-receipts.json" "$stem-confirm-dispatch.json" \
  --plan /tmp/ledger-plan.json
```

To replay the GSM8K 256-token diagnostic from the preceding study:

```sh
python3 experiments/gsm8k_growth_diagnosis.py evidence/analysis/gsm8k-long-v1-confirmation.json
```

The data archive also contains the reference bank and three generated
panels in `evidence/analysis/ledger-growth-v3-cohorts.json`. The dispatch
digests pin the exact selection, guard and confirmation payloads.

A flat selector given the same case-type filter would retrieve the
same examples for the single split. The fixed comparator uses the
parent grouping and the shared lexical ranker.
