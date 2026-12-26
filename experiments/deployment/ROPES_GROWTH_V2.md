# ROPES growth confirmation

The previous guarded arm rejected six proposals, all of which changed
the calibration selection. Four left selected-set exact match unchanged.
The other two gained 6.25 percentage points, with one-sided lower bounds
of zero and −12.5 points. The previous rule required a point gain of at
least two percentage points and a strictly positive lower bound.

The follow-up retains 60 adaptation cases. Its two additional panels come
from the official training distribution. They exclude all dev backgrounds
and every background used in the earlier run. Deterministic background and
question hashes select 144 calibration questions in 144 groups and 360
confirmation questions in 182 other groups. This split establishes
experiment-level isolation. Checkpoint pretraining overlap is unknown.

After four supervised anchor updates, each of three seeds samples one
response per calibration question. Optimize the base threshold for balanced
agreement with exact match in the 15–85% pooled admission range. Ties favor
proximity to 0.4, then the lower threshold. Evaluate two edit orders and
child masses 0.25, 0.50 and 0.75. Each edit must increase pooled correctness
by at least two of 144 selected responses and improve at least two seeds.
Choose the configuration with highest final calibration correctness. Break
ties by fewer edits, smaller mass and then support-first order.

After plan freeze, the confirmation workers receive only the training cases,
the confirmation panel and the plan. The guarded arm applies approved
edits, the unconditional arm applies both proposals, and the fixed arm
retains the starting tree. Match candidate question IDs, generation seeds,
scoring calls, selected-trajectory counts and optimizer steps. All arms use
three rounds, twelve candidates and four selected responses per round.
The generation cap is shared. Actual response lengths are recorded by arm.

The primary outcome is normalized exact match averaged over seeds 13, 29
and 47. Use 10,000 paired 95% percentile bootstrap draws of background
groups with common draws across arms and seeds. Report each seed contrast
and both directions of discordance. The stability criterion requires an
applied edit, a positive lower bound and a positive contrast in every seed.
The interval quantifies background-sampling uncertainty for these seeds.
Report all three contrasts regardless of the confirmation outcome.
