# Banking77 matched growth follow-up

The experiment compares hierarchical routing with fixed and adaptive
topologies and flat routing under the same leaf priorities and candidate
ranking. Each arm refits the same multinomial naive Bayes classifier
using 308 additional examples per seed. The official intent labels
provide exact-match verification. Training and inference run on CPU.

The [Banking77 source](https://github.com/PolyAI-LDN/task-specific-datasets/tree/57ec275d8078af65b7731c2a98be812d844a6d6b/banking_data)
is distributed under CC BY 4.0. Cite Casanueva et al. (2020),
[Efficient Intent Detection with Dual Sentence Encoders](https://aclanthology.org/2020.nlp4convai-1.5/).
The release contains normalized utterance hashes, labels, selections and
paired correctness bits. Obtain the original utterances from the source.

From the artifact root, where `experiments/` is a Python package:

```sh
scratch=$(mktemp -d)
source=https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/57ec275d8078af65b7731c2a98be812d844a6d6b/banking_data
curl -fLsS "$source/train.csv" -o "$scratch/train.csv"
python3 -m experiments.banking77_growth calibrate "$scratch/train.csv" \
  --plan "$scratch/plan.json" --output "$scratch/calibration.json"
curl -fLsS "$source/test.csv" -o "$scratch/test.csv"
python3 -m experiments.banking77_growth confirm "$scratch/train.csv" \
  --test "$scratch/test.csv" --plan "$scratch/plan.json" \
  --output "$scratch/confirmation.json"
cmp "$scratch/plan.json" evidence/analysis/banking77-growth-plan.json
cmp "$scratch/calibration.json" evidence/analysis/banking77-growth-calibration.json
cmp "$scratch/confirmation.json" evidence/analysis/banking77-growth-confirmation.json
```

The independent calibration gate rejected the edit. In frozen shadow
evaluation the adaptive and fixed trees selected identical sets in
every seed. The target difference relative to flat routing was −0.25
percentage points (paired 95% CI [−0.82, +0.25]). Each protected family
met the two-point non-inferiority margin. The analysis conditions on
the observed seeds and addresses a single supervised routing edit.
