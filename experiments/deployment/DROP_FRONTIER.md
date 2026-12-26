# Independent test of boundary substitutions on DROP

Prior 35B runs reused most selected positions. The latest ROPES comparison
shared 33 of 36 positions with the fixed tree, and one seed shared every
position. The earlier design also changed the training reward when it edited
the scoring tree. The DROP experiment can separate the selection pathway
from the reward pathway.

Use the official single-number DROP subset, with numeric comparisons made
by exact decimal equality against released references. The split has 72
anchor/pool questions, 144 development calibration questions and 600
confirmation questions. Normalized passages define the sampling groups.
The confirmation questions come from the official development partition;
the calibration and adaptation groups come from official training.
Pretraining exposure is unknown. These results apply to the sampled
single-number subset of DROP.

Each candidate edit may replace one boundary item in a four-item selection.
A replacement must retain the boundary item's base veto status or improve
it, fall within a calibrated base-score margin and outrank the boundary
under the edited tree and child evidence. Train all policies with the
base-tree reward. The fixed arm keeps all four original items, the adaptive
arm chooses the highest-ranked eligible item, and the unguided arm draws
uniformly from the same eligibility rule on its own trajectories. The two
swap arms therefore share the eligibility test. Their comparison measures
ranking within that set.

On the independent calibration panel, choose the base threshold maximizing
balanced accuracy in the 15–85% pass-rate range. If this grid has no feasible
threshold, use 0.40 and report the realized pass rate. Compare the two edit
targets, three child masses and four boundary margins. A rule qualifies for
promotion if its calibration swap rate is at least a third, pooled precision
improves, and at least two seeds improve. If no rule qualifies but at least
one makes a swap, the best nonzero-exposure rule is still tested as an
exploratory intervention. Calibration results remain visible. If every
configuration produces zero swaps, stop before unblinding confirmation and
report the mechanism failure.

For confirmation, run seeds 13, 29 and 47. Freeze one plan and use the same
35B backbone, same supervised anchor within each seed, four rounds, twelve
candidate questions per round, four selected responses, a 16-token cap and
one optimizer step per round. Report realized sampled and trained token
counts by arm. Count distinct replacements and all paired discordances.

Primary outcome: normalized single-number exact match on 600 new holdout
questions. Compute paired percentile intervals from 10,000 passage-group
draws, averaging seed contrasts within each question. The interval is
conditional on the three seeds. Require positive adaptive-minus-fixed
contrasts in every seed and a strictly positive 95% lower bound for a
stable gain on this subset. Require a positive 95% lower bound against
unguided swapping to attribute an additional benefit to the adaptive
ordering. Report both comparisons regardless of sign. The exploration
fallback can measure an active policy; it does not retroactively pass
the calibration promotion rule.

The public cohort can be regenerated from the official DROP archive with
the command below. The design record stores the archive digest and the
three sample counts. The calibration and confirmation records use public
question IDs and passage-group digests. The original dataset supplies
passage text and reference answers.

```sh
python3 experiments/drop_frontier_cohort.py drop_dataset.zip drop_frontier_cases.json
```
