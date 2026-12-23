"""Construct contamination-closed candidate groups from approved metadata."""

from __future__ import annotations

from dataclasses import dataclass


LINK_FIELDS = ("group_id", "prompt_sha256", "trace_id", "session_id", "near_duplicate_group")


@dataclass(frozen=True)
class HoldoutGroups:
    eligible: tuple[tuple[str, ...], ...]
    excluded: tuple[tuple[str, ...], ...]


def candidate_groups(train, holdout) -> HoldoutGroups:
    """Keep whole candidate components out of training before stratified sampling.

    Each record contains an ID, a template group, a normalized prompt digest and
    a trace ID. Session and previously computed near-duplicate groups are nullable.
    Call in the evaluation environment with only approved metadata. The function
    plans groups for a new research version, before either split is frozen.
    """
    parents = {}
    sizes = {}
    linked = {}
    cohort = {}

    def root(record_id):
        while parents[record_id] != record_id:
            parents[record_id] = parents[parents[record_id]]
            record_id = parents[record_id]
        return record_id

    for is_training, records in ((True, train), (False, holdout)):
        for row in records:
            record_id = row["id"]
            if not isinstance(record_id, str) or not record_id or record_id in cohort:
                raise ValueError("missing or duplicate metadata record ID")
            parents[record_id] = record_id
            sizes[record_id] = 1
            cohort[record_id] = is_training
            for field in LINK_FIELDS:
                value = row.get(field)
                if value is None and field in {"session_id", "near_duplicate_group"}:
                    continue
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"missing or invalid {field}")
                if field == "prompt_sha256":
                    value = value.lower()
                    if len(value) != 64 or any(char not in "0123456789abcdef" for char in value):
                        raise ValueError("invalid prompt digest")
                other = linked.setdefault((field, value), record_id)
                left, right = root(record_id), root(other)
                if left != right:
                    if sizes[left] < sizes[right]:
                        left, right = right, left
                    parents[right] = left
                    sizes[left] += sizes[right]

    training = {root(record_id) for record_id, in_train in cohort.items() if in_train}
    candidates = {}
    for record_id, in_train in cohort.items():
        if not in_train:
            candidates.setdefault(root(record_id), []).append(record_id)

    eligible, excluded = [], []
    for combined, ids in candidates.items():
        result = excluded if combined in training else eligible
        result.append(tuple(sorted(ids)))
    return HoldoutGroups(tuple(sorted(eligible)), tuple(sorted(excluded)))
