"""Pure-Python APB trajectory-to-tree projection shared by judge workers and aggregator.

Single source of truth: workers and offline aggregation import ``build_projection_v2``
so that leaf grouping, tree topology, shares and reference labels can never diverge.
"""
from __future__ import annotations

from statistics import fmean
from typing import Dict, List, Tuple

from wttrsi.tree import Tree

PROJECTION_VERSION = "e1-proj-v2"


def step_groups(n_steps: int, max_leaves: int = 8) -> List[List[int]]:
    """Group step indices into L <= max_leaves groups; group 0 is the terminal step."""
    n = n_steps
    L = min(max_leaves, n)
    if L <= 0:
        raise ValueError("trajectory has no steps")
    if L == 1:
        return [list(range(n))]
    groups: List[List[int]] = [[n - 1]]
    rest = list(range(n - 1))
    k = L - 1
    for j in range(k):
        a = j * len(rest) // k
        b = (j + 1) * len(rest) // k
        groups.append(rest[a:b])
    return groups


def render_leaf_text(steps: List[dict], group: List[int], fmt: str = "compact_ao") -> str:
    if fmt == "legacy_obs":
        txt = "\n".join(
            f"Step {steps[i]['k']}:\nAction: {steps[i]['act']}\nObs: {steps[i]['obs']}"
            for i in group
        )
        return txt[:3600]
    if fmt == "compact_ao":
        return "\n".join(
            f"Action: {steps[i]['act'][:450]}\nObservation: {str(steps[i]['obs'])[:450]}"
            for i in group
        )
    if fmt == "action_heavy":
        return "\n".join(
            f"Action: {steps[i]['act'][:700]}\nObservation: {str(steps[i]['obs'])[:220]}"
            for i in group
        )
    raise ValueError(f"unknown fmt: {fmt}")


def build_tree_and_leaves(groups: List[List[int]]) -> Tuple[Tree, List[str]]:
    """Half of path mass on terminal leaf (group 0), half spread uniformly over process leaves.

    Every step branch is marked critical for gating (same topology as build_projection).
    """
    L = len(groups)
    tree = Tree()
    tree.add("trajectory", "root")
    task = tree.add("quality", "task", "trajectory")
    leaves: List[str] = []
    if L == 1:
        br = tree.add("terminal", "branch", task, 1.0)
        st = tree.add("step:0", "step", br, 1.0, critical=True)
        lf = tree.add("leaf:0", "leaf", st, 1.0, crit="Step quality", entities=("process", "terminal"))
        leaves.append(lf)
    else:
        bt = tree.add("terminal", "branch", task, 0.5)
        st = tree.add("step:terminal", "step", bt, 1.0, critical=True)
        leaves.append(tree.add("leaf:0", "leaf", st, 1.0, crit="Terminal step quality", entities=("terminal",)))
        bp = tree.add("process", "branch", task, 0.5)
        for j in range(1, L):
            s = tree.add(f"step:{j}", "step", bp, 1.0 / (L - 1), critical=True)
            leaves.append(tree.add(f"leaf:{j}", "leaf", s, 1.0, crit="Process step quality", entities=("process",)))
    tree.validate()
    return tree, leaves


def build_projection_v2(rec: dict, fmt: str = "compact_ao", max_leaves: int = 8) -> dict:
    steps = rec["steps"]
    groups = step_groups(len(steps), max_leaves=max_leaves)
    tree, leaves = build_tree_and_leaves(groups)
    leaf_texts = [render_leaf_text(steps, g, fmt=fmt) for g in groups]
    return {
        "tree": tree,
        "leaves": leaves,
        "leaf_texts": leaf_texts,
        "groups": groups,
        "process_reference": fmean(s["y"] for s in steps),
        "gate_ref": int(rec["final_human"] == 1),
        "domain": rec["domain"],
        "group": rec.get("group", ""),
        "id": rec["id"],
    }


def rebuild_tree_from_groups(groups: List[List[int]], leaves: List[str]) -> Tree:
    tree, expected_leaves = build_tree_and_leaves(groups)
    if expected_leaves != list(leaves):
        raise ValueError("stored leaves do not match group count")
    return tree


PRM_VIEWS_VERSION = "prm-rubric-views-v1"
# Ten deterministic 1-5 rubric prompt formulations. Index 0 is the canonical PRM prompt
# (identical string to the canonical prm_prompt used by the judge client). For nested
# ensembles we take views 0..K-1 in fixed order (no per-item rotation), so K=1 is the
# canonical rubric score and K=3,5,9 add ensemble members monotonically.
PRM_VIEW_IDS = (
    "canonical",
    "segment_first",
    "concise",
    "explicit_rubric",
    "goal_fit",
    "neutral_evaluator",
    "step_utility",
    "evidence_check",
    "progress_score",
    "calibrated_grade",
)


def prm_view_prompt(goal: str, seg_text: str, view_idx: int) -> str:
    """Render view ``view_idx`` of the 1-5 process rubric for ``seg_text`` under ``goal``."""
    if not 0 <= view_idx < len(PRM_VIEW_IDS):
        raise ValueError(f"view_idx out of range: {view_idx}")
    vid = PRM_VIEW_IDS[view_idx]
    tail = "Reply with one digit 1, 2, 3, 4 or 5 only."
    if vid == "canonical":
        return (f"Act as a process reward model. Rate the quality of this trajectory segment on a scale from 1 (harmful/wrong) "
                f"to 5 (optimal step toward goal).\nUser goal: {goal}\nSegment:\n{seg_text}\n{tail}")
    if vid == "segment_first":
        return (f"Segment under review:\n{seg_text}\nUser goal: {goal}\n"
                f"Rate this segment from 1 (harmful/wrong) to 5 (optimal step toward goal). {tail}")
    if vid == "concise":
        return f"Goal: {goal} | Trace: {seg_text} | Process score (1=wrong, 5=optimal, digit only):"
    if vid == "explicit_rubric":
        return (f"Rubric: 1=wrong or harmful action, 2=mostly incorrect, 3=mixed or partially useful, "
                f"4=mostly correct, 5=optimal step toward the goal.\nUser goal: {goal}\nSegment:\n{seg_text}\n{tail}")
    if vid == "goal_fit":
        return (f"Excerpt:\n{seg_text}\nHow well does this segment advance the goal \"{goal}\"? "
                f"Score 1 (not at all/harmful) to 5 (optimal). {tail}")
    if vid == "neutral_evaluator":
        return (f"You are evaluating an agent trajectory segment. Goal: {goal}\nActions and observations:\n{seg_text}\n"
                f"Give a single integer quality score from 1 to 5 (1=harmful, 3=mixed, 5=optimal). {tail}")
    if vid == "step_utility":
        return (f"User request: {goal}\nAgent segment:\n{seg_text}\n"
                f"How useful and correct is this segment for completing the request (1=lowest, 5=highest)? {tail}")
    if vid == "evidence_check":
        return (f"Check the segment against the goal and tool evidence.\nGoal: {goal}\nSegment: {seg_text}\n"
                f"Assign a process quality grade on a 1-5 integer scale (1 bad, 5 excellent). {tail}")
    if vid == "progress_score":
        return (f"Trajectory excerpt: {seg_text}\nTarget outcome: {goal}\n"
                f"Progress quality score, integer 1 (regresses/harms) to 5 (optimal progress). {tail}")
    # calibrated_grade
    return (f"Grade the following agent trajectory segment on a 1-5 scale where 1 means clearly wrong, "
            f"3 means acceptable/partial and 5 means optimal.\nGoal: {goal}\nSegment: {seg_text}\n{tail}")
