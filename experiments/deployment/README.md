# Deployment-proxy experiment suite (E1–E7, open-ended generation)

This directory contains the **exact training and scoring workers** that produced the deployment-proxy
rows of `results/E1_scoring.csv` … `results/E7_cost.csv` on Hygon DCU (`dcu-node-a` and `dcu-node-b`, 8 DCUs
each, 144 GiB HBM per device). It complements — and must not be confused with — the frozen
2,500-task / 3-rater production protocol in `docs/EXPERIMENTS.md` (the original 22,800 GPU·h protocol
and the Opus 5.5 `M_ref` reference row were **not** executed).

## Two distinct evaluation substrates

1. **AgentProcessBench (APB) projection (E1 and E7)** — public benchmark trajectories with human step
   labels `y ∈ {0, 0.5, 1}` and human final outcome:
   - `process_reference = mean(step y)` (reference scalar for `tau_b`, Spearman `rho`).
   - `gate_ref = 1[final_human == 1]` (binary reference label for 10-bin `ECE`).
   - Projection: `experiments/e1_projection.py`, `projection_version = e1-proj-v2`, leaf format
     `compact_ao`, `max_leaves = 8` (at most 8 leaf nodes per trajectory). Projected tree has levels
     computed from the 8-leaf projection and global shares `pi`.
   - Scorer/judge for E1/E7: **Qwen4-35B-A3B FP8** served by vLLM (`served-model-name = wtt-qwen4-judge`).
     Six rubric-view expectation draws per leaf (`PRM` rubric views, scores 1–5 mapped to `[0, 1]` via
     logit expectations over digits 1–5). Perturbations re-query the same PRM scorer on perturbed text
     (`pert_draws`), and E1 ablations are computed **paired on identical shared draws**.
   - E1 sample sizes: APB bundle contains 135 calibration trajectories (45 per shard via `row[part::3]`,
     `part ∈ {0,1,2}`) and 615 test trajectories (205 per shard via `row[part::3]`). Canonical E1 aggregation
     uses all 615 test trajectories (`n_test` in `evidence/deployment/E1/summary.json` equals 615).

2. **Inventory `inventory-v1` open-ended tool environment (E2, E3, E4, E5, E6)** — two-turn JSON tool
   interaction (`toolinv_env.py`, version `toolinv-v3-prio-budget`) on 36-leaf measurement tree `T_0`
   (5 levels, 36 leaves, 102 nodes; global leaf weight `W(l) = 1/12`). Test split is 144 rows
   (48 S / 48 J / 48 C), episodes built with `variant_seed = 100 + i`.
   - Policy: **Qwen4-35B-A3B BF16** full backbone frozen, LoRA (`r = 8, alpha = 16`) on `q_proj` and `v_proj`
     only (20 linear modules, 1,024,000 trainable parameters). Unadapted base used for E2; SFT from gold
     adapter trajectories used as common anchor for E3/E4 (`sft_steps = 40`, `lr` in `sft_worker.py`).
   - GATES judge for inventory experiments: **Qwen3-0.6B BF16** on `cuda:0` computing counterbalanced
     `P(A) = sigmoid(z_A - z_B)` over A/B labels. `K = 6` draws per leaf:
     - `view = "clean"` (E3/E4 training rewards): `("clean", "rephrased", "fact_order") × (normal, reversed A/B)`.
     - `view = "holdout"` (E3/E4 held-out `S_G` and E6): `("holdout", "clean", "fit") × (normal, reversed A/B)`.
   - GATES configuration everywhere: `beta = 0.5, lam = 0.5, B = 0.5, theta = 0.4, T = 200` Shapley samples
     (`exact` credit used when `len(ex) <= 8` in `gates_eval_batch`), `eta = 0.2` weight update, `kappa = 0.2`
     Shapley shaping, frontier band `ζ ∈ [0.2, 0.8]`, growth budgets `(g, Δn, ΔM) = (1, 1, 0.1)`, quantile `α = 0.5`.
   - RL (E3, `rl_worker.py`): 4 arms (`outcome`, `flat`, `gate`, `full`) × seeds `{13, 29, 47}`.
     `RL_STEPS = 16` per run, 6 prompts per step (2 S + 2 J + 2 C) × group size `G = 4` = 24 trajectories
     per step; group-normalized advantages (population std); PPO clip `0.2`, `N_INNER = 2`, `beta_kl = 0.02`
     against frozen SFT reference (`k3` KL estimator), `lr = 5e-5` (AdamW), rollback and halve `lr` if step
     `kl > 0.1` or non-finite. Final `S_G`, `C_pass`, `tool_use` and `H` evaluated on the full 144-row test split.
     - Reward definitions:
       - `outcome`: rule-verified episode exact pass (`0/1`).
       - `flat`: unweighted mean of clean per-leaf judge means.
       - `gate`: gated `S^G` (without Shapley term, `κ = 0`).
       - `full` (Eq. 13): `S^G + G(τ) · κ · Σ_s φ_s g_s` where `G(τ)` is the critical-gate indicator (shaping is
         gated off when `G = 0`) and `g_s` is the rule-verified leaf indicator.
     - `H = (S_G - S_G_SFT) - (C_pass - C_pass_SFT)` computed pairwise per seed against the common seed's SFT
       checkpoint, then averaged over 3 seeds. `GC` requires Opus 5.5 `M_ref` (not measured → `na`).
   - RSI loop (E4, `e4_worker.py`): 6 variants × 3 seeds, 10 rounds; pool of `16` weighted-sampled training
     episodes per round; atomic growth commits of `insert_step` within `Budgets(g=1, dn=1, dM=0.1)`;
     decontamination assertion against test `group_id`s; novelty key = `sha256(group_id | alloc_vec)` over
     lineage history (applied from subsequent rounds). Milestone panel is a fixed 64 episodes
     (8 S + 8 J + 48 C), scored greedily on the **frozen initial measurement tree** (`tree_init`).
     Row `r` reports held-out metrics measured after `r` rounds, and process metrics `(P_t, D_t, M_t, q)`
     from completed round `r - 1` (`r = 0` has `n/a` for these four; `D_t` is also `n/a` at `r = 1` because
     round 0 has no prior-round deficit). `P_t` is append-only ledger receipt retention (equals `1.0` by
     construction of the ledger prefix check, which is separately asserted in `rounds[*].prefix_intact`).

## Memory-safety equivalence note (`BF16_MEM_SAFE_V2`)

The first three RL runs (`full-s13`, `gate-s13`, `outcome-s13` initial launches) loaded `bf16_common.py`
with `max_memory = 72 GiB` per device and no gradient checkpointing; for memory safety all subsequently
scheduled RL/E4 pods (and `gate-s13`, `outcome-s13` relaunches) loaded `BF16_MEM_SAFE_V2` (`max_memory`
56 GiB per device for `n_dcu=2` plus non-reentrant gradient checkpointing). Non-reentrant gradient
checkpointing recomputes identical operators on identical inputs and is automatically skipped in
`model.eval()`; hyperparameters (`micro_bs = 8`, learning rate, objective, seeds) were unchanged.
`fast_moe.py` replaces per-expert loops with stable sorted group GEMMs (same top-k routing, weights and
activations; same floating-point reductions per expert, summing expert contributions in original slot
order). `ORCHESTRATOR` job placements also removed hostname pinning for queued jobs so 2-DCU jobs pack
onto whichever node has free DCUs; this changes scheduling only, not any random seed or data order.

## Reproducing

1. `wttrsi` package: workers import `wttrsi` (`scorer`, `tree`, `growth`, `shapley`). Mount or copy the
   repository's `wttrsi/` package to `/nvme-art/wttrsi` (as in the recorded runs) or add the repository
   root to `PYTHONPATH`.
2. Assemble `/code` for a worker:
   ```sh
   python3 -m experiments.deployment.assemble_code --worker rl --out-dir /tmp/wtt-code-rl
   ```
   `assemble_code.py` includes `e1_projection.py`, `toolinv_env.py`, `fast_moe.py`, `bf16_common.py`,
   `e1e7_common.py` as required by each worker. Workers communicate with a simple HTTP PUT/GET relay at
   `RELAY_URL` (default `http://wttrsi-relay-svc:18888/`). The APB bundle (`apb_bundle.json`) SHA-256 in the
   recorded runs was `80cf09e342848f2e7c61ba009fe712986336652877f47632d3c3f303f68858e9`; `inventory-v1`
   `manifest.json` SHA-256 was `e46aa00ffc04d638635de9dd344d3550e04fe5f0ea616e85212477e025c35d8b`.
3. Generate Job manifests for all 36 tasks (dry-run offline, CI-safe):
   ```sh
   python3 -m experiments.deployment.k8s_launch --dry-run
   ```
4. Aggregate downloaded relay artifacts into the 7 CSVs and signed manifests:
   ```sh
   python3 -m experiments.build_deployment_results \
     --raw-dir /path/to/raw --results-dir ./results --evidence-dir ./evidence \
     --git-commit <40-char-commit> \
     --inventory-manifest-sha e46aa00ffc04d638635de9dd344d3550e04fe5f0ea616e85212477e025c35d8b \
     --apb-bundle-sha 80cf09e342848f2e7c61ba009fe712986336652877f47632d3c3f303f68858e9
   python3 check_results.py
   ```
