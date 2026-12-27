"""Summarize the paired 256-token results without conditioning primary inference."""
import argparse
from collections import Counter
import json
from pathlib import Path


def diagnose(report):
    groups = {"all": Counter(), "target": Counter(), "retention": Counter()}
    for record in report["per_seed"]:
        by_arm = {"fixed": {}, "edit": {}}
        for block in record["outcomes"]:
            by_arm[block["arm"]].update({r["id"]: r for r in block["rows"]})
        if by_arm["fixed"].keys() != by_arm["edit"].keys():
            raise ValueError("Unpaired assessment")
        for key, fixed in by_arm["fixed"].items():
            edit = by_arm["edit"][key]
            if fixed["target"] != edit["target"]:
                raise ValueError("Stratum changed between arms")
            pair = f'{fixed["exact"]}{edit["exact"]}'
            for group in ("all", "target" if fixed["target"] else "retention"):
                summary = groups[group]
                summary[f"outcome_{pair}"] += 1
                summary["fixed_cap_hits"] += fixed["completion_tokens"] == 256
                summary["edit_cap_hits"] += edit["completion_tokens"] == 256
                if fixed["parsed"] and edit["parsed"]:
                    summary[f"both_parsed_outcome_{pair}"] += 1
    return {"groups": groups, "seeds": report["seeds"],
            "changed_training_slots": report["changed_slots_by_seed"],
            "training_slots_per_seed": 4 * 8,
            "interpretation": "Conditioning on parseable answers is descriptive. All rows remain in the paired primary analysis."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    print(json.dumps(diagnose(json.loads(args.receipt.read_text())), indent=2, sort_keys=True))
