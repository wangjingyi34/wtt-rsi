# Coverage-driven refinement on SVAMP

The earlier QA studies changed few selected positions. The DROP adaptive and
random selections coincided in all observed rounds. This experiment tests an
intervention that changes the curriculum's support. It uses a supervised update
because SVAMP provides independently verifiable numeric references. Results
measure growth within this supervised curriculum.

The public SVAMP challenge set is deterministically repartitioned into 308
adaptation, 193 calibration and 499 confirmation questions. The grouping key
uses case-normalized story text with numbers replaced by a common token; no
group crosses partitions. This custom split concerns experiment-level
isolation. The checkpoint's pretraining exposure is unknown. Equation
annotation is used only for offline curriculum routing and subgroup analysis.
The model sees the problem text and question.

The fixed tree has four arithmetic parents. Creating two children separates
single-operation from multi-operation annotations. For a candidate parent,
estimate the children's anchor error rates with one success and one failure of
smoothing. Open the higher-error leaf when the pooled risk gap is at least
3.5 points, the higher-risk child has at least three errors, and the direction
agrees in at least two of seeds 13, 29 and 47. The calibration panel never
generates training examples. Freeze the leaf decisions before mounting the
confirmation questions. If no parent meets the rule, record an inactive edit
and leave the holdout unopened.

All arms use the same four-step supervised anchor per seed. Per update they
see four candidates per parent, two per child. The 12 candidate matrices are
the same across arms within each seed. One reference-labelled example is
selected from each parent, giving 48 training examples and 12 optimizer steps
per arm. All selectors prioritize the anchor's verified errors within the
eligible candidates. The fixed tree uses the whole parent pool. The balanced
control alternates child assignments. Under an approved split, the adaptive
tree assigns three of every four parent updates to the higher-risk child
and leaves one for the sibling. When a split is rejected, the adaptive arm
retains the fixed-tree rule for that parent. Repeat exposure is allowed and
counts against the shared budget.

The primary outcome is numeric exact match on all 499 unseen questions.
Use 10,000 paired template-group bootstrap resamples, with equal weighting
of the three fixed seeds within each question. Report seed changes and both
directions of discordance. Stable improvement on this task requires actual
edits and changed training membership, all positive seed contrasts and a
positive lower 95% interval bound against the fixed tree. A positive lower
bound against balanced leaf selection is additional evidence for preferential
allocation rather than stratified coverage alone. Full-cohort outcomes take
precedence over leaf-level diagnostics.

Source: Patel, Bhattamishra and Goyal (NAACL 2021),
https://aclanthology.org/2021.naacl-main.168/.

To recreate the cohort from the public source, run the following from the
software artifact root. The structure and archive digests are in the design
record, which is part of the accompanying data artifact.

```sh
python3 experiments/svamp_growth_cohort.py SVAMP.json svamp_growth_cases.json
```

The calibration and confirmation JSON files retain public question IDs,
group digests, exact-match outcomes and the selected training IDs. When all
splits are activated, the adaptive schedule allots nine of the 12 rounds
per parent to the identified higher-risk leaf. The balanced arm allots six
rounds to each leaf.
