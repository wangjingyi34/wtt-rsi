# Policy-gated structural refinement on GSM8K

The released GSM8K train and test JSONL files are pinned in the design
record. The adaptation and calibration panels are drawn from official
train using disjoint normalized question groups. Official test supplies
the independent confirmation panel. Grouping masks digits and normalizes
case and punctuation. Exact normalized groups shared with official test
are removed before sampling. Near paraphrases and pretraining exposure
remain possible. Each panel uses one item per group. Calibration has 100
target and 100 retention items. Confirmation has 200 per stratum, which
defines a balanced-panel estimand rather than the official test average.

A calculation annotation is one delimited arithmetic expression in the
released solution. The base tree distinguishes shorter problems from
problems with at least four calculations. The candidate edit divides
the latter into questions whose annotation includes division and those
whose annotation does not. Annotations route training examples and
define evaluation groups. Policy prompts contain only the question and
a request for the final number.

For each seed, the fixed and edit policies share an initial supervised
adapter fitted on 16 examples, then use eight updates of four reference
answers each. The two retention cases per update are identical. Two
target examples come from four available candidates, with two per
proposed child. The fixed tree samples any two; the edited tree takes
one from each child. Both see identical pools, along with the same
objective and generation cap. Sample counts and optimizer steps match;
text lengths may differ across selected examples. The independent
verifier compares the decimal numeric answer to the released reference.

The edit can be submitted only if the one-sided paired 95% lower
bound against the fixed policy on calibration is positive for the
target and above -2 percentage points for retention. The candidate
policy is evaluated on confirmation in shadow mode even if it fails
calibration. A rejected edit leaves the fixed policy active. This
reports an independent contrast for the frozen proposal without
promoting it. Across three fixed seeds, the prespecified confirmation
criterion requires changed selections in all seeds, positive changes
in every seed and a strictly positive two-sided 95% lower bound on the
balanced confirmation panel. The intervals use 10,000 paired resamples
over question groups, stratified by depth for the pooled contrast.
No decision threshold is updated after opening confirmation.

Repository: [original GSM8K release](https://github.com/openai/grade-school-math).
Only question digests, update IDs and verified outcome bits are distributed
in the evidence. This experiment uses Qwen4-35B BF16 attention LoRA.

To recreate the panel from the original release and verify the frozen
receipts locally, run the following from the exported software root.
The reducer expects the Kubernetes receipt export for each seed and
phase. The released reports retain the selected training IDs and binary
outcomes, allowing readers to reconstruct paired counts without
running the 35B model.

```sh
python3 experiments/gsm8k_growth_cohort.py train.jsonl test.jsonl cohort.json
PYTHONPATH=experiments:experiments/deployment \
  python3 experiments/gsm8k_growth_stats.py confirm workers.json cohort.json dispatch.json --plan plan.json
```

Two initial candidate-arm evaluations stopped on reference numbers with
digit-grouping commas. The retry parses predictions and references with
the same decimal normaliser. The unchanged fixed-arm outcomes and all
seed-47 outcomes are retained. Before combining the retry, the readback
verifies the frozen plan, input digest, anchor IDs and every candidate
selection against the original worker. The run manifest records both
code digests and the affected seeds.
