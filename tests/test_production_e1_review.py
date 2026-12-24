import json
import unittest

from experiments.production_e1_review import mask, presentation, review_status, spreadsheet_text, strata
from wttrsi.seed import build_seed
from wttrsi.templates import classify


class ProductionE1ReviewTest(unittest.TestCase):
    def test_proposed_strata_follow_seed_tree_lca(self):
        examples = (
            ("查询数据库中的记录", "S"),
            ("查询数据库中的记录并验证结果", "J"),
            ("查询数据库中的记录并生成报告", "C"),
        )
        tree = build_seed()
        for goal, expected in examples:
            with self.subTest(goal=goal):
                label, leaves = strata(goal)
                self.assertEqual(label, expected)
                self.assertEqual(classify(tree, leaves), expected)
        self.assertEqual(strata("查询数据库记录并排查服务故障"), ("cross_root_review", []))
        self.assertEqual(strata("继续"), ("unresolved", []))

    def test_presentation_hides_system_messages_and_tool_arguments(self):
        raw = {"messages": json.dumps({
            "input": [{"role": "system", "content": "system-only-fixture"},
                      {"role": "user", "content": "Return a draft, then email user@example.test."}],
            "output": [{"role": "assistant", "parts": [
                {"type": "tool_call", "name": "query", "arguments": "private-fixture"},
                {"type": "text", "content": "Report available at https://example.test/x."}]}],
        })}
        _, _, view = presentation(raw)
        displayed = json.dumps(view)
        for literal in ("system-only-fixture", "private-fixture", "example.test"):
            self.assertNotIn(literal, displayed)
        self.assertEqual(view["trajectory"], "查询 1 次")

    def test_mask_windows_path(self):
        self.assertNotIn("Users", mask(r"Open C:\Users\Example\file.txt", 180))

    def test_task_sheet_protects_formula_like_objectives(self):
        self.assertEqual(spreadsheet_text(" =1+1"), "' =1+1")
        self.assertEqual(spreadsheet_text("Verify this result"), "Verify this result")

    def test_review_counts_only_confirmed_eligible_leaves(self):
        mapping = [{"blind_sample_id": "a", "split": "calibration"},
                   {"blind_sample_id": "b", "split": "test"}]
        reviewed = [{"blind_sample_id": "a", "confirmed_leaf_ids": "gold/data-query/b0/s0/l",
                     "eligibility": "include", "evidence_quality": "sufficient"}]
        status = review_status(mapping, reviewed)
        self.assertEqual(status["calibration"]["confirmed"], {"S": 1, "J": 0, "C": 0})
        self.assertEqual(status["calibration"]["additional_eligible_cases_for_balanced_queue"], 499)
        self.assertEqual(status["test"]["pending"], 1)
        reviewed[0]["confirmed_leaf_ids"] += " ops/triage/b0/s0/l"
        with self.assertRaisesRegex(ValueError, "leaves span several roots"):
            review_status(mapping, reviewed)
