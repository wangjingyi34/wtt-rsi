import unittest

from wttrsi.splits import HoldoutGroups, candidate_groups


def row(record_id, value, **keys):
    return {
        "id": record_id, "group_id": record_id, "trace_id": record_id,
        "prompt_sha256": value * 64, **keys,
    }


class CandidateGroupsTest(unittest.TestCase):
    def test_excludes_transitive_cross_split_links(self):
        train = [row("train", "a", session_id="session")]
        holdout = [row("overlap", "b", session_id="session"), row("linked", "b"),
                   row("clean1", "c", near_duplicate_group="clean"),
                   row("clean2", "d", near_duplicate_group="clean")]
        plan = HoldoutGroups((("clean1", "clean2"),), (("linked", "overlap"),))
        self.assertEqual(candidate_groups(train, holdout), plan)
        self.assertEqual(candidate_groups(train, list(reversed(holdout))), plan)

    def test_rejects_missing_prompt_fingerprint(self):
        missing = row("test", "c", prompt_sha256="")
        with self.assertRaisesRegex(ValueError, "prompt_sha256"):
            candidate_groups([row("train", "c")], [missing])
