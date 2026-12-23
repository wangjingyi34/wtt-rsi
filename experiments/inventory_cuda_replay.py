"""Run the six adaptive curricula with actual CUDA attention LoRA updates."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import fmean
import time

import torch
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from wttrsi.benchmark import load_benchmark
from wttrsi.growth import Budgets, commit, insert_step
from . import inventory_cuda_lora as lora
from .inventory_llm_capture import OPTIONS
from .inventory_llm_policy import LOOP_ARMS, ROUND_POOL, ROUNDS, assess, choose_labels, reward_vector, update_weights
from .score_micro import file_digest, SEEDS, seeded_rng, spearman

ROUND_STEPS = 15


def replay_arm(arm, seed, data, model, params, weights, initial, train_x, test_x, save_dir):
    lora.restore(params, initial)
    lora.SFT_STEPS = ROUND_STEPS
    train, test = data.splits["train"], data.splits["test"]
    candidate = [choose_labels(row)[0] for row in train]
    test_outcomes = [choose_labels(row)[1] for row in test]
    tree = data.tree.clone()
    refined = {}
    history = set()
    deficits = {}
    ledger = []
    for turn in range(ROUNDS + 1):
        frozen = lora.predictions(model, test_x, weights, len(test))
        heldout = assess(frozen, test_outcomes, test)
        entry = {"round": turn, "exact": heldout["successes"], "expected": heldout["expected_exact"],
                 "C_exact": heldout["C_successes"], "tree_leaves": len(tree.leaves()),
                 "tree_nodes": len(tree.nodes), "cumulative_receipts": len(history)}
        ledger.append(entry)
        if turn == ROUNDS:
            break
        rng = seeded_rng(seed, str(turn), "curriculum")
        priority = [1 + 4 * fmean(deficits.get(leaf, 0.0) for leaf in row["leaves"]) for row in train]
        indices = sorted(range(len(train)),
                         key=lambda i: -math.log(max(rng.random(), 1e-12)) / priority[i])[:ROUND_POOL]
        with torch.no_grad():
            probs = lora.logits(model, train_x, weights, torch.tensor(indices)).softmax(-1).cpu().tolist()
        candidate_scores = []
        new = defaultdict(list)
        for idx, propensity in zip(indices, probs):
            choice = rng.choices(range(4), weights=propensity)[0]
            signal, verdict = reward_vector(tree, train[idx], candidate[idx][choice], seed,
                                            refined, probe=arm != "no-probe")
            candidate_scores.append((idx, choice, signal[-1], verdict.G))
            for leaf in train[idx]["leaves"]:
                new[leaf].append(1 - verdict.s_gated[leaf])
        q = sorted(record[2] for record in candidate_scores)[len(candidate_scores) // 2]
        accepted = [(i, choice, value) for i, choice, value, gate in candidate_scores
                    if gate and (arm == "no-quantile" or value >= q)
                    and (arm == "no-novelty" or (i, choice) not in history)]
        response = (spearman([(value, len(new.get(leaf, ()))) for leaf, value in deficits.items()])
                    if deficits else None)
        if accepted:
            labels = torch.full((len(train),), -1)
            for i, choice, _ in accepted:
                labels[i] = choice
                history.add((i, choice))
            lora.train(model, params, train_x, weights,
                       torch.tensor([i for i, _, _ in accepted]), seed + turn, labels=labels)
        deficits = {leaf: fmean(values) for leaf, values in new.items()}
        weights_response = (update_weights(tree, deficits) if arm != "no-weight-update" else None)
        edit = None
        if arm != "static-tree":
            eligible = [leaf for leaf in deficits if leaf not in refined]
            if eligible:
                proposal = max(eligible, key=lambda leaf: (tree.W(leaf) * deficits[leaf], leaf))
                original = set(tree.leaves())
                tree, committed, _ = commit(tree, lambda t: insert_step(t, proposal, "Stock bound"),
                                             Budgets(g=1, dn=1, dM=0.1))
                if committed:
                    refined[proposal] = (set(tree.leaves()) - original).pop()
                    edit = proposal
        entry.update({"admitted": len(accepted), "quantile": q, "weighted_dependence": response,
                      "weight_response": weights_response, "edit": edit})
    final = save_dir / f"{seed}-{arm}.safetensors"
    save_file(lora.snapshot(params), final)
    return {"rounds": ledger, "final_adapter_sha256": file_digest(final),
            "test_results": heldout}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        parser.error("select one CUDA device")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(0.10)
    data = load_benchmark(args.benchmark)
    seed_report = json.loads((args.evidence / f"cuda-lora-{args.seed}.json").read_text())
    weights_hash = file_digest(args.model / "model.safetensors")
    if weights_hash != seed_report["weights_sha256"] or data.manifest_sha256 != seed_report["benchmark_sha256"]:
        raise ValueError("available weights or benchmark differ from the SFT run")
    parent = args.evidence / "adapters" / f"{args.seed}-SFT.safetensors"
    if file_digest(parent) != seed_report["arms"]["SFT"]["adapter_sha256"]:
        raise ValueError("SFT initialization hash changed")
    initial = load_file(parent)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    tokenizer.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, local_files_only=True,
                                               attn_implementation="sdpa").to("cuda").eval()
    params = lora.install_lora(model)
    ids = [tokenizer.encode(letter, add_special_tokens=False)[0] for letter in OPTIONS]
    weights = model.get_output_embeddings().weight[ids].detach()
    train_x = lora.encode(tokenizer, data.splits["train"])
    test_x = lora.encode(tokenizer, data.splits["test"])
    final_dir = args.evidence / "loop-adapters"
    final_dir.mkdir(exist_ok=True)
    start = time.perf_counter()
    arms = {}
    for arm in LOOP_ARMS:
        result = replay_arm(arm, args.seed, data, model, params, weights, initial, train_x, test_x, final_dir)
        arms[arm] = result
        print(args.seed, arm, [r["exact"] for r in result["rounds"]], flush=True)
    result = {"kind": "controlled_cuda_lora_curriculum", "is_deployment": False,
              "seed": args.seed, "arms": arms, "round_steps": ROUND_STEPS, "round_pool": ROUND_POOL,
              "benchmark_sha256": data.manifest_sha256, "weights_sha256": weights_hash,
              "initial_adapter_sha256": file_digest(parent), "source_sha256": file_digest(Path(__file__)),
              "gpu": torch.cuda.get_device_name(), "seconds": time.perf_counter() - start,
              "peak_cuda_allocated_bytes": int(torch.cuda.max_memory_allocated())}
    with (args.evidence / f"cuda-curriculum-{args.seed}.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
