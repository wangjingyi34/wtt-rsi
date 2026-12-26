# Policy-level gate for a tree edit

The candidate is the coverage-guided edit evaluated in the SVAMP study.
Replay its frozen supervised update selections and the fixed-tree
control selections, without selecting new examples from either
evaluation panel. Compare the unchanged anchor, the fixed-tree update
and the candidate update from the same seed-specific 35B BF16 anchor.
The two updated arms share twelve optimizer steps and four verified
numeric targets per step. Anchor and update reconstruction use the
frozen SVAMP selection IDs. All evaluation prompts use problem text
and questions without operation annotations.

Calibration uses ASDiv, a separate benchmark that contributed source
examples to SVAMP. Exclude story groups seen anywhere in SVAMP, and
exclude ASDiv stories having at least 0.8 Jaccard similarity to a SVAMP
story on three-token shingles after masking numbers. This removes
direct and high-overlap matches; paraphrases may remain. Only one
question is selected per normalized story. The external calibration set
includes 200 multi-operation targets and 75 single-operation items for
each arithmetic operator. The source is cited and the code regenerates
the panel. This package does not redistribute the ASDiv problem text.

## Frozen decision rule

- Target improvement: the one-sided 95% lower paired bound for the
  candidate minus each comparison policy must exceed zero on the 200
  target problems.
- Retention: for each single-operation class, the corresponding lower
  paired bound must exceed −2 percentage points against each comparison
  policy. The retention margin is a design choice, equivalent to a
  maximum tolerated loss of two correct answers per 100 in a class.
- Comparisons are against both the unchanged anchor and the equal-budget
  fixed-tree update. An edit is accepted only when all ten conditions
  pass. This is an intersection-union gate; the reported intervals
  are individual one-sided bounds for these predeclared comparisons.
- We sample 10,000 paired story-group bootstrap replicates and average
  seed effects within each question before resampling. Inference is
  conditional on seeds 13, 29 and 47. Point effects by seed are included.
- Rejecting an edit retains the incumbent. Neither calibration scores
  nor rejection authorize a claim of improved held-out performance.

Source: Miao, Liang and Su (ACL 2020),
https://aclanthology.org/2020.acl-main.92/. The authors license ASDiv under
CC BY-NC 4.0. Benchmark text stays with the source distribution.

From the software artifact root, regenerate the calibration IDs with:

```sh
python3 experiments/svamp_growth_cohort.py SVAMP.json svamp_cases.json
python3 experiments/asdiv_policy_gate_cohort.py svamp_cases.json ASDiv.xml policy_gate_cases.json
```
