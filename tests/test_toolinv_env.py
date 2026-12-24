import unittest

from experiments import toolinv_env as T
from wttrsi.benchmark import load_benchmark
from pathlib import Path


FIXTURES = Path(__file__).resolve().parents[1] / "benchmark"


class TestToolInvEnv(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bench = load_benchmark(FIXTURES / "inventory-v1")
        cls.test_rows = cls.bench.splits["test"]

    def test_deterministic_build_and_seed_sensitivity(self):
        row = self.test_rows[60]
        e1 = T.build_episode(row, variant_seed=123)
        e2 = T.build_episode(row, variant_seed=123)
        e3 = T.build_episode(row, variant_seed=124)
        self.assertEqual(e1["prompt"], e2["prompt"])
        self.assertEqual(e1["oracle"], e2["oracle"])
        self.assertNotEqual(e1["id"], e3["id"])
        self.assertEqual(e1["env_version"], "toolinv-v3-prio-budget")

    def test_catalogue_exclusion_and_priority_order(self):
        for row in self.test_rows[:40]:
            ep = T.build_episode(row, variant_seed=7)
            self.assertEqual(len(ep["order_ids"]), len(ep["leaves"]))
            for iid in ep["order_ids"]:
                self.assertEqual(ep["db"][iid]["tag"], "ORDER")
            cats = [k for k, v in ep["db"].items() if v["tag"] == "CATALOGUE_ONLY"]
            self.assertEqual(len(cats), 3)
            self.assertFalse(set(cats) & set(ep["order_ids"]))
            po = T.priority_order(ep)
            keys = [(ep["db"][i]["prio"], int(i[1:])) for i in po]
            self.assertEqual(keys, sorted(keys))

    def test_budget_binds_on_multi_leaf_and_not_on_single(self):
        s_rows = [r for r in self.test_rows if r["type"] == "S"][:10]
        c_rows = [r for r in self.test_rows if r["type"] == "C"][:10]
        for r in s_rows:
            ep = T.build_episode(r, variant_seed=5)
            self.assertIsNone(ep["cap_ratio"])
            # S budget non-binding: equals full stock-capped request allocation
            for iid in ep["order_ids"]:
                d = ep["db"][iid]
                self.assertEqual(ep["oracle"][iid], min(d["requested"], d["stock"]))
        binding_seen = 0
        for r in c_rows:
            ep = T.build_episode(r, variant_seed=5)
            self.assertLess(ep["budget"], sum(min(ep["db"][i]["requested"], ep["db"][i]["stock"]) for i in ep["order_ids"]))
            self.assertGreaterEqual(ep["budget"], 1)
            # total allocated never exceeds budget
            self.assertLessEqual(sum(ep["oracle"].values()), ep["budget"])
            # oracle never exceeds stock or request
            for iid in ep["order_ids"]:
                q = ep["oracle"][iid]
                self.assertLessEqual(q, ep["db"][iid]["stock"])
                self.assertLessEqual(q, ep["db"][iid]["requested"])
                self.assertGreaterEqual(q, 0)
            if sum(ep["oracle"].values()) == ep["budget"]:
                binding_seen += 1
        self.assertGreater(binding_seen, 0)

    def test_gold_trajectory_grades_exact_and_tool_ok(self):
        for row in self.test_rows[:30]:
            ep = T.build_episode(row, variant_seed=99)
            a1 = T.gold_turn1_text(ep)
            msg2, ids_q, exact_ids = T.tool_response(ep, a1)
            self.assertTrue(exact_ids)
            self.assertIn("<tool_response>", msg2)
            a2 = T.gold_turn2_text(ep)
            g = T.grade_turn2(ep, a1, a2, ids_q)
            self.assertEqual(g["exact"], 1)
            self.assertEqual(g["tool_use"], 1)
            self.assertEqual(g["item_exact_rate"], 1.0)
            for lf in ep["leaves"]:
                self.assertIn(lf, g["seg_texts"])
                self.assertIn(lf, g["per_leaf"])
                self.assertEqual(g["per_leaf"][lf]["exact"], 1)

    def test_wrong_stock_field_and_extra_ids_fail_grader(self):
        c_row = next(r for r in self.test_rows if r["type"] == "C")
        ep = T.build_episode(c_row, variant_seed=17)
        # Use in_transit instead of stock -> exact must fail unless coincidence
        bad_alloc = [{"id": iid, "sku": ep["db"][iid]["sku"], "quantity": ep["db"][iid]["in_transit"]}
                     for iid in ep["order_ids"]]
        import json
        a2 = json.dumps({"allocations": bad_alloc})
        g = T.grade_turn2(ep, T.gold_turn1_text(ep), a2, list(ep["order_ids"]))
        self.assertEqual(g["exact"], 0)
        # Querying catalogue ids as well fails tool_use exact check
        bad_ids = list(ep["order_ids"]) + [k for k, v in ep["db"].items() if v["tag"] == "CATALOGUE_ONLY"]
        a1_bad = json.dumps({"tool": "check_stock", "ids": bad_ids})
        _, ids_q, exact_ids = T.tool_response(ep, a1_bad)
        self.assertFalse(exact_ids)
        g2 = T.grade_turn2(ep, a1_bad, T.gold_turn2_text(ep), ids_q)
        self.assertEqual(g2["tool_use"], 0)
        self.assertEqual(g2["exact"], 1)  # allocation itself can still be exact; tool_use is separate

    def test_constituent_episode_preserves_item_state(self):
        c_row = next(r for r in self.test_rows if r["type"] == "C")
        ep = T.build_episode(c_row, variant_seed=31)
        for lf in ep["leaves"]:
            sub = T.constituent_episode(ep, lf)
            self.assertEqual(sub["leaves"], [lf])
            self.assertEqual(sub["type"], "S")
            iid_parent = next(k for k in ep["order_ids"] if ep["db"][k]["leaf"] == lf)
            iid_sub = sub["order_ids"][0]
            self.assertEqual(iid_sub, iid_parent)
            self.assertEqual(sub["db"][iid_sub]["stock"], ep["db"][iid_parent]["stock"])
            self.assertEqual(sub["db"][iid_sub]["requested"], ep["db"][iid_parent]["requested"])
            self.assertGreaterEqual(sub["budget"], ep["budget"])
            self.assertGreaterEqual(sub["budget"], sub["db"][iid_sub]["stock"])
            # Non-binding budget on single-leaf constituent -> oracle equals min(req, stock)
            self.assertEqual(sub["oracle"][iid_sub], min(sub["db"][iid_sub]["requested"], sub["db"][iid_sub]["stock"]))

    def test_extract_json_handles_prose_and_nested_braces(self):
        txt = 'Sure, here is the result:\n{"allocations": [{"id": "I1", "sku": "A{B}1", "quantity": 3}]}\nDone.'
        j = T.extract_json(txt)
        self.assertIsNotNone(j)
        self.assertEqual(j["allocations"][0]["quantity"], 3)
        self.assertIsNone(T.extract_json("no json here"))
        self.assertIsNone(T.extract_json("{broken: json"))


if __name__ == "__main__":
    unittest.main()
