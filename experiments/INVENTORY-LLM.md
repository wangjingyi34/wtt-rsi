# Inventory language-model experiments

This study includes real open-weight model inference and a controlled
candidate-policy adaptation benchmark. The inventory environment and
training proxy are reproducible simulations. AgentProcessBench (APB)
transfer reaggregates the authors' published judge predictions.

## Reproduce

Run from the artifact code root. Install PyTorch and Transformers into an
isolated environment. Capture used torch 2.16.0 and transformers 4.57.6.
Use the original Qwen2.5-0.5B-Instruct and Qwen3-0.6B checkpoint directories
with their tokenizers. The scripts record exact weights, tokenizer, data and
source digests. CPU, Apple MPS and CUDA inference are supported; latency is
hardware-dependent. The adaptation and analysis use CPU.

```sh
mkdir -p /tmp/wtt-v4
python -m experiments.inventory_llm_capture benchmark/inventory-weighted-v1 \
  --model /path/to/Qwen2.5-0.5B-Instruct --role actor --batch 24 \
  --output /tmp/wtt-v4/actor.json
python -m experiments.inventory_llm_capture benchmark/inventory-weighted-v1 \
  --model /path/to/Qwen3-0.6B --role judge --batch 32 \
  --output /tmp/wtt-v4/judge.json
python -m experiments.inventory_llm_capture benchmark/inventory-weighted-v1 \
  --model /path/to/Qwen3-0.6B --role actor --batch 24 \
  --output /tmp/wtt-v4/reference-actor.json
python -m experiments.inventory_llm_suite benchmark/inventory-weighted-v1 \
  --actor /tmp/wtt-v4/actor.json --judge /tmp/wtt-v4/judge.json \
  --reference /tmp/wtt-v4/reference-actor.json --output /tmp/wtt-v4/report.json
git clone https://github.com/RUCBM/AgentProcessBench.git /tmp/wtt-v4/apb-source
git -C /tmp/wtt-v4/apb-source checkout 0a42606b178a8c69d40c5765dc05c342f921e578
python -m experiments.agentprocess_transfer /tmp/wtt-v4/apb-source \
  --output /tmp/wtt-v4/apb-transfer.json
python -m experiments.verify_inventory_llm benchmark/inventory-weighted-v1 /tmp/wtt-v4 \
  --write-cost-csv /tmp/wtt-v4/cost-grid.csv
```

The output directory may also be the supplied capture evidence directory
when verifying an archive. Do not point a capture at an existing file.
The production experiment uses a different evidence class and manifest.

- **E1** pairs six scoring rules on the same leaf verdicts and includes
  position-counterbalanced clean views, a fitted prompt probe, and an
  out-of-panel rewording. The exact-vs-sampled Shapley check uses 200
  permutations. APB uses three archived clean judges plus separate fitted
  and held-out judge views.
- **E2** conditions compound success on successful constituent selections
  in the same input state, with disjoint choices per task.
- **E3** freezes language representations and adapts a rank-eight correction
  on four candidate logits. The four reward conditions share their SFT
  checkpoint, data, step budget and KL regulariser. The stronger-parameter
  zero-shot reference need not achieve a higher score.
- **E4** retains per-variant, per-seed, per-round admissions, evidence
  receipts, weight response, tree size and exact held-out results. The
  feedback does not consume validation or test responses. The number of
  examples admitted varies with the rule being measured.
- **E5–E7** keep scorer and loop ablations, paired single-action repair
  results and the full measured cost grid. Repair uses an oracle candidate.
  Scoring-only p50/p95 timing excludes inference.

Upstream APB input is fetched by revision with recorded digests. The
repository packages evaluation code and numeric results without original
APB conversation text. Refer to the upstream project for original data.

## Calibration-only precision simulation

The paired group bootstrap uses the inventory calibration split to estimate
the detectable absolute difference in Kendall rank correlation between GATES
and Tree-mean. Its estimates are conditional on the calibration population
and an additive shift model. Deployment power needs an independent human
pilot and its preregistered multiplicity adjustment.

```sh
python -m experiments.inventory_mde benchmark/inventory-weighted-v1 \
  /tmp/wtt-v4/judge.json --output /tmp/wtt-v4/calibration-mde.json
```

## Official Qwen4 policy reference

The optional reference uses Qwen4-35B-A3B with official BF16 weights, its
`tokenizer-compat/` files and Transformers 5.27.1. It evaluates the same
four choices on 144 public synthetic held-out inventory states. The
recorded run used two RTX 6000D GPUs, explicit per-device memory caps, and
CPU weight offload. Provision host memory for the full weights and validate
headroom on shared GPUs before starting. The model runs offline using the
local release files, and uses a PyTorch MoE path and no optional fused
kernels. Measurements describe the recorded runtime.

```sh
HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0,1 \
  python -m experiments.qwen4_inventory benchmark/inventory-weighted-v1 \
  /path/to/Qwen4-35B-A3B --caps 47 13 --batch 4 \
  --output /tmp/wtt-v4/qwen4-action-test.json
python -m experiments.verify_qwen4_inventory benchmark/inventory-weighted-v1 \
  /tmp/wtt-v4/qwen4-action-test.json /tmp/wtt-v4/actor.json \
  --output /tmp/wtt-v4/qwen4-action-summary.json
```

### Qwen4 matched composition, post-training and replay

Capture held-out, calibration and training logits and frozen features.
The same command captures matched constituent queries. Reuse the original
judge capture for scoring, so the replicated experimental portions here are
actor composition, output-head adaptation and curriculum replay.

```sh
HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0,1 \
  python -m experiments.qwen4_full_capture benchmark/inventory-weighted-v1 \
  /path/to/Qwen4-35B-A3B --caps 47 13 --batch 8 \
  --output /tmp/wtt-v4/qwen4-full-actor.json
python -m experiments.inventory_llm_suite benchmark/inventory-weighted-v1 \
  --actor /tmp/wtt-v4/qwen4-full-actor.json --judge /tmp/wtt-v4/judge.json \
  --output /tmp/wtt-v4/qwen4-full-report.json
```

The archived full capture and scoring-only run use different batch sizes
and request different model outputs, so their option choices may differ.
The published checkpoint file digests are in `qwen4-release-files.json`.

## Attention LoRA on CUDA

Use a CUDA PyTorch environment with a compatible Transformers release. The
recorded run used torch 2.9.0+cu128 and Transformers 5.27.1. Select one visible
GPU per worker. Retain seed-specific reports and adapter files on a shared
research directory.

```sh
for seed in 13 29 47; do
  CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
    python -m experiments.inventory_cuda_lora benchmark/inventory-weighted-v1 \
    --model /path/to/Qwen2.5-0.5B-Instruct --seed "$seed" \
    --checkpoints /tmp/wtt-cuda/adapters \
    --output "/tmp/wtt-cuda/cuda-lora-$seed.json"
done
python -m experiments.verify_cuda_lora benchmark/inventory-weighted-v1 /tmp/wtt-cuda \
    --summary /tmp/wtt-cuda/summary.json
```

The LoRA replication changes query/value projections in the last four
layers. It preserves the constrained four-option objective and fixed oracle.
Complete CUDA reports and adapter hashes support independent checkpoint replay.

Reload saved adapters in a fresh process to compare every held-out action
outcome against the recorded evaluation.

```sh
CUDA_VISIBLE_DEVICES=0 python -m experiments.replay_cuda_lora \
    benchmark/inventory-weighted-v1 /path/to/Qwen2.5-0.5B-Instruct /tmp/wtt-cuda \
    --output /tmp/wtt-cuda/checkpoint-replay.json
```

### Run all CUDA curriculum arms

The CUDA curriculum starts from each saved supervised adapter. Each seed
executes all six variants for ten rounds on the same group-held-out benchmark.
Use one CUDA device per worker.

```sh
for seed in 13 29 47; do
  CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
    python -m experiments.inventory_cuda_replay benchmark/inventory-weighted-v1 \
    /path/to/Qwen2.5-0.5B-Instruct /tmp/wtt-cuda --seed "$seed"
done
python -m experiments.verify_cuda_curriculum benchmark/inventory-weighted-v1 \
    /tmp/wtt-cuda --summary /tmp/wtt-cuda/curriculum-summary.json
```
