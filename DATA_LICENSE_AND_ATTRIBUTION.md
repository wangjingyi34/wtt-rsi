# Data licensing, attribution and scope

## Original artifacts in this archive

Result CSVs (`results/E1_*.csv` ... `results/E7_*.csv`), synthetic `inventory-v1`
run records and derived statistics (`evidence/analysis/`, `evidence/llm-inventory/`
controlled fixtures) produced by this project are released under the Apache License,
Version 2.0 (see `LICENSE` at the root of the accompanying software archive, which
unpacks into the same `wttrsi-artifact/` root directory).

## Third-party benchmark data (AgentProcessBench)

Deployment-proxy E1 and E7 raw shard records under `evidence/deployment/E1/` and
`evidence/deployment/E7/` embed or derive from trajectories, step positions and public
human step labels of **AgentProcessBench** (Fan et al., 2026, *AgentProcessBench:
Diagnosing Step-Level Process Quality in Tool-Using Agents*, arXiv:2603.14465,
published version in KDD 2026, DOI `10.1145/3770855.3814794`). The [public release](https://huggingface.co/datasets/LulaCola/AgentProcessBench) lists MIT. All credit for those
original trajectories and human annotations belongs to their original authors.
Those third-party portions remain subject to the terms and license of the original
AgentProcessBench release; users must review and comply with the original release's
terms before any further use or redistribution. They are included in this anonymous
archive solely so reviewers can reproduce the derived scoring, calibration and
bootstrap calculations reported in the paper.

## SQuAD 2.0 transfer data

The open-response transfer uses the [official SQuAD 2.0 development set](https://rajpurkar.github.io/SQuAD-explorer/index.html)
(Rajpurkar, Jia, and Liang, ACL 2018). The review data includes case identifiers,
article hashes, exact-match bits, and judge votes. Download the original
dataset from its authors to regenerate the frozen prompts with
`experiments/squad_gate_transfer.py`. The dataset text is distributed by
its publishers under their stated terms.

## Human-participant and unexecuted-protocol scope

- This study recruited **no new human annotators** and collected **no new human labels**.
- Human step labels referenced in E1 are the published labels of AgentProcessBench above.
- The internal confirmatory protocol described in the paper ($2{,}500$ episodes with
  $3$ blind human labels each, $7{,}500$ labels total, Krippendorff alpha, and Opus 5.5
  external reference $M_{\mathrm{ref}}$ / $GC$) is **unexecuted**: $0/7{,}500$ labels
  collected and Opus 5.5 never queried. Corresponding cells are intentionally left
  blank (`—` / `na` in CSVs) and are never imputed or simulated.

The ASDiv policy-gate files contain public benchmark IDs, derived correctness
indicators and statistics. The benchmark text is not redistributed. ASDiv is
by Miao, Liang and Su (ACL 2020), [paper](https://aclanthology.org/2020.acl-main.92/)
and [source distribution](https://github.com/chaochun/nlu-asdiv-dataset).
The source distribution is licensed [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).

The GSM8K growth study uses the original MIT-licensed [GSM8K release](https://github.com/openai/grade-school-math).
The study artifacts retain question digests, cohort metadata, selected IDs and verified outcome bits.
The benchmark questions and model weights come from their original distributions.

## Banking77

The matched intent-classification study uses the [Banking77 release](https://github.com/PolyAI-LDN/task-specific-datasets/tree/57ec275d8078af65b7731c2a98be812d844a6d6b/banking_data)
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
See [Casanueva et al. (2020)](https://aclanthology.org/2020.nlp4convai-1.5/).
The records released here contain normalized utterance hashes, intent labels,
selections, paired correctness bits and derived statistics. The original
utterances are available from the upstream dataset.
