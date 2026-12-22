# Inventory benchmark

The benchmark contains 432 synthetic inventory episodes across three worlds and
three task shapes. Each split contains 144 episodes. Each (world, shape) stratum
contains four disjoint leaf-template groups per split and each group has four
correlated episodes. Group members share the same exercised leaves and vary the
inventory values and recorded actions. Group assignment keeps a leaf set in a
single split. Individual leaves and inventory rules recur across splits.

The corresponding weighted and uniform fixture rows are paired. Treat the two
fixtures as alternative scoring conditions for the same 432 episodes. Analyze
the four correlated rows within each template group together.

| Field | Meaning |
| --- | --- |
| `id`, `group_id` | Episode identifier and digest of the sorted leaf set |
| `type`, `leaves` | S, J or C taxonomy label and exercised leaves |
| `input.items` | SKU, requested quantity and available quantity per leaf |
| `actions` | Observed SKU and quantity per leaf |
| `target` | Requested SKU and the smaller of available and requested quantities |
| `label` | Whether every observed identity and quantity is correct |
| `rank` | One plus four times the fraction of correct identity and quantity checks, rounded down |
| `gate_label` | Whether every observed SKU matches the requested SKU |
| `draws` | Five simulated proxy scores per leaf |
| `perturbations` | Clean mean-score vector and one synthetic score downshift per leaf, priced by path share |
| `segments` | A partition with one exercised leaf per segment |

Use `input` as the model's task input. For judge evaluation, supply `input` and
`actions`. Reference fields are reserved for metric computation. The rule
oracle and proxy judge are deliberately separate. The proxy rewards fulfillment
more strongly than identifier correctness, so this dataset provides a controlled
test of scoring behavior. Its labels and score-vector probes support component
diagnostics. Deployment effectiveness requires separately observed traces,
labels, and perturbation replays.

Run from `oss/`:

```sh
python3 -m wttrsi.benchmark verify benchmark/inventory-v1
python3 -m wttrsi.benchmark verify benchmark/inventory-weighted-v1
python3 -m wttrsi.benchmark generate /tmp/inventory-release-replay --weighted
```

The manifest pins the tree and each JSONL file. Supply
`--manifest-sha256` to pin the manifest itself. The verifier also checks the exact
group boundary, split sizes, labels, template taxonomy and perturbation costs.
The developer API is `wttrsi.benchmark.load_benchmark`.
