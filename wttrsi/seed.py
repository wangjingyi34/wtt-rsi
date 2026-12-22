"""The deployed seed tree T0 (3 roots, 11 tasks, 22 branches, 44 leaves)."""

from __future__ import annotations

from typing import Dict, List

from .tree import Tree

# Three task worlds (data domains); 4 + 4 + 3 task categories = 11.
DOMAINS: Dict[str, List[str]] = {
    "gold": ["data-query", "report-gen", "schema-edit", "code-fix"],
    "eval": ["rubric-judge", "unit-test", "compliance", "retrieval"],
    "ops": ["triage", "oncall", "billing"],
}

# Capability / tool / persona entities attached to leaves (knowledge graph mu).
ENTITY_CYCLE = [
    "sql", "catalog", "trino", "schema", "flink", "checkpoint",
    "judge", "rubric", "pytest", "policy", "retrieval", "rerank",
    "alert", "runbook", "billing", "quota", "spark", "iceberg",
]


def build_seed(n_branches: int = 2, n_steps: int = 2) -> Tree:
    """Build T0: every branch carries a chain of ``n_steps`` steps, one leaf each."""
    t = Tree()
    leaf_i = 0
    for domain, tasks in DOMAINS.items():
        t.add(domain, "root")
        for task in tasks:
            task_id = f"{domain}/{task}"
            t.add(task_id, "task", domain, 1.0 / len(tasks), crit=task)
            for bi in range(n_branches):
                bid = f"{task_id}/b{bi}"
                t.add(bid, "branch", task_id, 1.0 / n_branches, crit=f"strategy {bi}")
                prev = bid
                for si in range(n_steps):
                    sid = f"{bid}/s{si}"
                    w_step = 1.0 if si == 0 else 0.5
                    t.add(
                        sid,
                        "step",
                        prev,
                        w_step,
                        critical=(si == 0),  # instruction adherence precondition
                        crit=f"stage {si} of {task}",
                    )
                    w_leaf = 0.5 if si < n_steps - 1 else 1.0
                    t.add(
                        f"{sid}/l",
                        "leaf",
                        sid,
                        w_leaf,
                        crit=f"{task}: accept stage {si}",
                        entities=(ENTITY_CYCLE[leaf_i % len(ENTITY_CYCLE)],),
                    )
                    leaf_i += 1
                    prev = sid
    return t


def uniform_schedule(n_rounds: int = 12, **kwargs) -> List[Tree]:
    from .growth import uniform_insert_step_round

    out = [build_seed(**kwargs)]
    for _ in range(n_rounds):
        out.append(uniform_insert_step_round(out[-1]))
    return out
