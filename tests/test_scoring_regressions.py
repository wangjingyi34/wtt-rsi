import unittest

from wttrsi.growth import Budgets, commit, insert_step, ramify
from wttrsi.scorer import GATESConfig, adversarial_value, score
from wttrsi.seed import build_seed


class TestScoringRegressions(unittest.TestCase):
    def setUp(self):
        self.tree = build_seed()
        self.leaf = self.tree.leaves()[0]

    def test_budget_can_mix_an_unaffordable_probe(self):
        self.assertAlmostEqual(adversarial_value([0.8, 0.2], [0.0, 0.5], 0.1), 0.68)
        with self.assertRaises(ValueError):
            adversarial_value([0.8], [0.5], 0.1)

    def test_dispersion_penalty_cannot_create_negative_credit(self):
        result = score(self.tree, [self.leaf], {self.leaf: [0, 1]}, GATESConfig(beta=2))
        self.assertEqual((result.S, result.SG, result.G), (0.0, 0.0, 0))

    def test_critical_root_is_in_its_own_subtree(self):
        root = self.tree.ancestor_of_kind(self.leaf, "root")
        self.tree.nodes[root].critical = True
        result = score(self.tree, [self.leaf], {self.leaf: [0.1]})
        self.assertIn(root, result.failed)
        self.assertEqual(result.SG, 0.0)

    def test_duplicate_leaf_or_segment_is_rejected(self):
        with self.assertRaises(ValueError):
            score(self.tree, [self.leaf, self.leaf], {self.leaf: [0.7]})
        with self.assertRaises(ValueError):
            score(self.tree, [self.leaf], {self.leaf: [0.7]},
                  segments={0: [self.leaf], 1: [self.leaf]})

    def test_atomicity_when_an_edit_mutates_before_rejecting(self):
        original = self.tree.nodes[self.leaf].weight

        def invalid_edit(tree):
            tree.nodes[self.leaf].weight = -1.0
            return tree

        result, accepted, _ = commit(self.tree, invalid_edit, Budgets())
        self.assertFalse(accepted)
        self.assertIs(result, self.tree)
        self.assertEqual(self.tree.nodes[self.leaf].weight, original)

    def test_refinement_retains_entity_linkage(self):
        entities = self.tree.nodes[self.leaf].entities
        for result in (ramify(self.tree, self.leaf, 2), insert_step(self.tree, self.leaf)):
            new_leaves = set(result.leaves()) - set(self.tree.leaves())
            self.assertTrue(new_leaves)
            self.assertTrue(all(result.nodes[leaf].entities == entities for leaf in new_leaves))
