import unittest
from collections import Counter

from experiments.production_e2_templates import templates
from wttrsi.seed import build_seed
from wttrsi.templates import classify


class ProductionE2TemplateTest(unittest.TestCase):
    def test_t0_frozen_suite_counts_and_taxonomy(self):
        rows = templates()
        self.assertEqual(len({row["template_id"] for row in rows}), 465)
        self.assertEqual(Counter(row["type"] for row in rows), {"S": 44, "J": 121, "C": 300})
        tree = build_seed()
        for row in rows:
            self.assertEqual(classify(tree, row["leaves"]), row["type"])
        self.assertEqual(Counter(len(row["leaves"]) for row in rows if row["type"] == "J"),
                         {2: 66, 3: 44, 4: 11})
        strata = Counter((row["lca"], len(row["leaves"])) for row in rows if row["type"] == "C")
        self.assertEqual(strata, {(root, size): 20 for size in range(2, 7) for root in tree.roots()})
