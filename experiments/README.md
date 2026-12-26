# Inventory diagnostics

Run from `oss/` with the standard library and the bundled immutable benchmark.
The commands verify the input bundle before reading its splits.

```sh
python3 -m experiments.score_micro benchmark/inventory-v1
python3 -m experiments.score_micro benchmark/inventory-weighted-v1
python3 -m experiments.preference_micro benchmark/inventory-v1
```

The two scorer comparisons use the same states, actions, reference labels and
proxy judge draws. The weighted variant changes tree shares and probe costs. This
paired stress test shows whether the pipeline responds to weighting when the
rule-based reference still values every check equally. The uniform run remains
an equal-share control. Within each run, gate thresholds use calibration groups.
Test groups remain separate and three deterministic noise seeds reuse the same
test inputs. The confidence interval resamples groups by shape and keeps all
seed- and arm-level rows for selected groups together. It quantifies the
descriptive contrast for this synthetic design and its fixed calibrators.
Use `--case-output path.jsonl` to save per-state scores and decisions.

The matched reward diagnostic checks one exact and four altered actions per
held-out state. It derives rewards from a proxy judge and uses deterministic
segment outcomes for Shapley shaping. The report counts strict preferences,
ties and inversions. There are no trained policies, real judge model calls,
human annotations or deployment measurements in these diagnostics. Store
their outputs under `oss/results/`. The E1–E7 deployment CSVs use their
separate evidence contract.

## Deployment review

- **E1.** Report an independently adjudicated human reference, its reliability
  interval and status on the first blind rating pass. Specify a secondary
  adjudication policy up front. Cluster by task/session or other independent
  source. Define one primary fidelity contrast against a prespecified control.
  If the aim is noninferiority, commit a substantive margin before seeing
  test results. Use the 500-item independent calibration pilot to simulate
  correlated expert/judge rankings and estimate power with the same grouped
  design and test planned for E1. Publish the pilot and power method, then set
  the sample size. The synthetic group interval cannot substitute for this.
- **E1 robustness.** Rank independently shifted or perturbed cases using the
  same scoring function in each condition and match judge draw allocations.
  Freeze prices and decide whether the quantity is an expectation-budget
  LP objective or degradation under individual affordable perturbations.
  Keep construction probes separate from the held-out perturbation panel.
  Report coverage when no nontrivial perturbation is affordable and track
  accuracy after perturbation alongside score change. Calibrate each
  thresholded comparator on development before computing gate metrics.
- **E2.** Distinct S/J/C suites do not provide the matched binary pairs that
  McNemar requires. For a matched composition estimand, pair C completion
  with the indicator that all its constituent isolated tasks pass, using
  the same evaluation context and accounting for shared leaf groups. Separate
  that contrast from marginal suite rates by shape. Record the distinct entity
  or dataset groups used to prevent leakage.
- **E3.** Keep training rewards, development validation and final outcome
  adjudication independent. Prespecify the outcome and the paired contrast of
  Full versus the gate-only arm. Name concrete served model and judge IDs,
  training checkpoints, token/rollout budgets and seed allocation. Define
  gap closed only when its reference denominator is stable and nonzero.
  Training arm assignments and final scoring must be reproducible from run
  manifests. A pilot should measure throughput before a 35B run is scheduled:
  27,000 GPU-hours alone on 32 continuously used GPUs implies about 35 days.
- **E4/E5.** Never append generated J/C tasks to the frozen test. Keep a
  separately versioned adaptive validation split and record edit proposals,
  commits and rejections independently from outcome improvement. Compare
  variants at common full-length seed coverage or report the missing pairs.
  A curve that drifts in judge score alone does not establish recursive
  transfer to an independently scored outcome.
- **E6/E7.** Use an independent root-cause label source and a randomized,
  budget-matched intervention. Freeze the cost basis, model/token accounting,
  concurrency and warm/cold settings. Report below-budget failures and
  Pareto uncertainty. The listed K × B × segment grid has 48 settings when K
  includes 1, 3, 5 and 9.

## CUDA candidate-policy training

Install a compatible PyTorch build, then run from the project root (the `oss/`
directory in the manuscript workspace).

```sh
CUBLAS_WORKSPACE_CONFIG=:4096:8 python3 -m experiments.train_micro \
  benchmark/inventory-weighted-v1 --device cuda --output /tmp/cuda-training.json
```

An RTX 6000D run used PyTorch 2.9.0+cu128. Each of the four reward arms shares
the same 150-step Adam schedule and per-seed initialisation. A
two-layer candidate selector chooses a complete allocation over the candidate
set. The candidate pool includes an exact rule-based solution, and threshold
calibration uses calibration states. Training optimises the expected score over
the candidate set on training states. Test reporting uses independent rule
outcomes. `--device cpu` is available for a smoke test.

On the 144 test states, exact successes for seeds 13, 29 and 47 were 144/143/144
(binary outcome), 125/141/142 (flat proxy), 135/143/143 (gated), and 137/143/143
(gated plus shaping). The outcome reward is an oracle control. All four trained
arms end near the candidate-set ceiling on these states. The bandit is a reward
interface diagnostic and uses no LLM or operational data.

## Production E1 rating-file audit

Install `krippendorff==0.8.1` in the evaluation environment. Provide the
approved frozen roster CSV with `blind_sample_id,split,type` and the three
independent raters' CSV with
`blind_sample_id,rater_id,score_1_5,rubric_version`. Use pseudonyms and
keep these files on the evaluation side. Verify the coverage and rubric
version before using the median ranks. The receipt gives ordinal agreement
overall within each split and by S/J/C subtype. Under the production
protocol, agreement below 0.70 triggers rubric review and an independent
replication sample. Document the rater independence separately.

```sh
python -m experiments.production_blind_ratings /approved/roster.csv \
  /approved/ratings.csv --rubric-version v1 --output /approved/rating-audit.json
```

[Ordinal agreement implementation](https://github.com/pln-fing-udelar/fast-krippendorff)

### Private frozen-split preparation and rating packets

The Gold component planner reads versioned, de-identified fingerprint
projections. Each row has a record ID, trace hash, nullable session hash,
first normalized prompt hash and template-proxy hash, in that order. Pass
the two gzip streams and their independently generated snapshot receipt
to `experiments.production_gold_components`. The payload deduplicator
checks the component plan and full-payload hash streams before emitting
canonical, digest-pinned cohort membership lists. Keep the projections and
plans in the approved lake environment.

The review packet tool proposes T0 leaves from the goal text. Evaluation
reviewers enter independently confirmed leaf IDs as a space-separated
list, `include` or `exclude` for eligibility, and `sufficient` or
`insufficient` for the evidence available after masking. Score and
outcome are outside the task-mapping decision. Review the text for
residual identifiers before giving it to raters.

```sh
python -m experiments.production_e1_review /private/mapping-and-strata.json \
  /private/task-mapping-reviewed.csv
```

The check derives S/J/C from the confirmed leaves and reports the size
deficit for an approximately even cohort in each split.

Once evaluators have approved the redacted 500/2,000 calibration/test
export and mapped the three task strata, generate individual queues.

```sh
python -m experiments.production_blind_queue /approved/eval-export \
  --manifest-sha256 <expected-digest> --rubric-version <rubric-version> \
  --output /approved/new-e1-queue
```

The export uses the seven-table snapshot manifest. Each selected row
carries `id`, `group_id`, `prompt_sha256`, `type`, and a
`blind_payload` containing only approved text. Distribute only each
rater's assigned folder through the independent evaluation workflow.

### Production E2 structural templates

```sh
python -m experiments.production_e2_templates /private/new-e2-t0-templates.jsonl
```

The generator enumerates 44 single-leaf and 121 within-task templates.
It selects 300 within-root, cross-task combinations by ordering candidates
on their template digests and taking 20 per root and leaf-set size from
two to six. Before evaluating, bind each template to frozen task inputs,
an initial environment state and an outcome check. Constituent runs
reuse the compound task's initial state.

### Accelerator checks

From the framework root, use the designated eight-card node for the BF16
collective and sharded optimisation check. With the official BF16 checkpoint
mounted at `/model/bf16`, the projection check uses four cards and verifies
the published index and immutability of the frozen tensor.

```sh
HSA_FORCE_FINE_GRAIN_PCIE=1 torchrun --standalone --nproc_per_node=8 \
  -m experiments.production_e3_hygon_preflight
HSA_FORCE_FINE_GRAIN_PCIE=1 torchrun --standalone --nproc_per_node=4 \
  -m experiments.production_e3_hygon_projection
```

Both checks use generated inputs. Each records a runtime receipt for
reproducing the test conditions.

For the Hygon FP8 inventory replication, prepare the 144 test prompts and
252 same-state constituent prompts from the published inventory fixture.
The FP8 server constrains its next token to the four option IDs, with
temperature zero. Save all case records and the summary.

```sh
python -m experiments.prepare_hygon_inventory benchmark/inventory-weighted-v1 \
  /tmp/inventory-prompts.json
python experiments/hygon_fp8_inventory.py /model/fp8 <weight-manifest-sha256> \
  /tmp/inventory-prompts.json <prompt-file-sha256>
```

The full BF16 replay check runs one supervised adapter step on a generated
sequence. It expects the pinned model at `/model/bf16`, Transformers 5.27.1
in the isolated runtime with its compatibility receipt at
`/deps/runtime/wtt-runtime-receipt.json`, and four allocatable devices.
Accelerate records actual model placement. This check uses reference
PyTorch operations in place of optional architecture-specific kernels.
