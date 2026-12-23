import unittest

from wttrsi.scorer import GATESConfig, score
from wttrsi.tree import Tree


class TestGateMargin(unittest.TestCase):
    def setUp(self):
        self.tree = Tree()
        root = self.tree.add("root", "root")
        task = self.tree.add("task", "task", root)
        branch = self.tree.add("branch", "branch", task)
        step = self.tree.add("critical", "step", branch, critical=True)
        self.share = 0.002
        self.tree.add("small", "leaf", step, self.share)
        self.tree.add("large", "leaf", step, 1 - self.share)
        self.tree.validate()

    def score(self, small, large):
        return score(self.tree, ["small", "large"], {"small": [small], "large": [large]},
                     GATESConfig(theta=0.4), use_adversary=False)

    def test_low_cost_probe_can_flip_full_subtree(self):
        epsilon = 0.1
        value = 0.4 - self.share * epsilon
        before = self.score(value, value)
        after = self.score(value + 2 * epsilon, value)
        self.assertEqual((before.G, after.G), (0, 1))
        self.assertLessEqual(abs(after.S - before.S), self.share)
        self.assertGreater(abs(after.SG - before.SG), 0.4)

    def test_sufficient_margin_preserves_gate(self):
        base = self.score(0.6, 0.6)
        for changed in (0.0, 1.0):
            outcome = self.score(changed, 0.6)
            self.assertEqual(base.G, outcome.G)
            self.assertLessEqual(abs(base.SG - outcome.SG), self.share)
