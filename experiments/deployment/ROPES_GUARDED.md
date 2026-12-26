# Guarded growth replication on ROPES

Regenerate the exact cohort from the authors' [ROPES train/dev archive](https://ropes-dataset.s3-us-west-2.amazonaws.com/train_and_dev/ropes-train-dev-v1.0.tar.gz)
using `python -m experiments.ropes_guarded_cohort ARCHIVE CASES`. The manifest
pins the archive checksum and the generated cohort. The source data are
attributed to Lin et al. (2019) under the dataset's CC BY 4.0 license. This
bundle distributes derived numerical records and sample identifiers.

The executable uses the BF16 runtime and masked actor/judge setup described in
`OPEN_QA_FACTORIAL.md`, with `open_qa_guarded.py` as the worker, and
`guarded_growth.py` staged alongside it. The 35B actor, Qwen3-0.6B judge,
frozen rubric and adapter configuration are shared by all arms. Within a seed,
all arms start at the same adapter and use matched candidate pools, selection
counts, optimizer steps and token caps. Seed-level sampling numbers are paired.
The fixed and unconditional-growth arms score the same rubric views as the
guarded arm. Token counts and guard decisions are recorded. The fixed tree
holds rubric structure constant. The unconditional arm accepts its nominated
edit at each of the two scheduled checkpoints. The guarded arm commits only
on evidence from the frozen calibration pool.

The numerical reducer `experiments.ropes_guarded_stats` checks worker completion,
sample coverage, selection and optimizer budgets, and the observed edit
transition against the rule. The primary estimand is the guarded-minus-fixed
difference in normalized exact match on the 120-question development sample,
averaged over the three recorded seeds. Paired 95% intervals resample
background groups. The uncertainty estimate is conditional on these seeds.
