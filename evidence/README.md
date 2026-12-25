# Experiment evidence

`llm-inventory/` contains measurements on the controlled synthetic fixture and derived
results from the published AgentProcessBench evaluation (including the Hygon DCU FP8
inventory replication `hygon-fp8-controlled-inventory.json`). The diagnostic simulation
under `results/` (`sim_*.json`, `inventory_*_scoring.json`) cannot supply deployment rows.

Deployment-proxy results (E1–E7 on the 16-DCU pool) are recorded under:

```
evidence/
├── manifests/          <manifest_id>.json   dlrsi.manifest/v2, kind=deployment
├── analysis/           deployment_proxy_stats.json (paired bootstrap & diagnostics)
├── deployment/
│   ├── E1/             raw shard JSONs + summary.json (APB 615 test trajectories)
│   ├── E2/             base_raw.json + summary.json
│   ├── E3/             SFT and 4 RL arms x 3 seeds + summary.json (seed CIs)
│   ├── E4/             6 variants x 3 seeds + summary.json (all milestones + round-10 CIs)
│   ├── E5_summary.json paired ablation deltas
│   ├── E6/             raw parts + summary.json (P@5, judge S^G gain, rule-verifier recovery)
│   └── E7/             2 shard files (48 grid points) + summary.json
└── llm-inventory/      earlier controlled-synthetic / inventory fixtures and CUDA replays
```

Internal lakehouse governance metadata (private Iceberg table names, production Iceberg
snapshot IDs, and SSO session receipts collected during production input auditing) is **not**
distributed in this repository; the manifest `snapshot_id` values above are content-addressed
SHA-256 bundle identifiers for public benchmark fixtures. Internal production-protocol blind
adjudication (2,500 x 3 = 7,500 human labels) and Opus 5.5 `M_ref` reference measurements are
also not executed here: Opus 5.5 `M_ref` cells remain pending (blank) and `GC`/`H` are `na`.
