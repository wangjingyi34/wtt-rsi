import math
import random
import unittest

from wttrsi.growth import (
    Budgets,
    check_admissible,
    commit,
    insert_step,
    prune,
    ramify,
    sprout,
)
from wttrsi.scorer import GATESConfig, score, adversarial_value, weighted_score
from wttrsi.seed import build_seed
from wttrsi.templates import classify, counts, verify_taxonomy
from wttrsi import shapley


class TestTree(unittest.TestCase):
    def setUp(self):
        self.t = build_seed()

    def test_seed_shape(self):
        self.assertEqual(self.t.count_kinds(),
                         {"root": 3, "task": 11, "branch": 22, "step": 44, "leaf": 44})
        self.assertEqual(len(self.t.nodes), 124)
        self.assertEqual(self.t.levels(), 6)
        self.assertEqual(len(self.t.leaves()), 44)

    def test_weights_sum_to_one(self):
        self.assertEqual(self.t.bad_weight_sums(), [])
        for r in self.t.roots():
            self.assertAlmostEqual(self.t.M(r), 1.0, places=9)

    def test_path_weight_is_joint_probability(self):
        self.assertAlmostEqual(sum(self.t.W(l) for l in self.t.leaves()), 3.0, places=9)
        for l in self.t.leaves():
            self.assertGreater(self.t.W(l), 0.0)
            self.assertLessEqual(self.t.W(l), 1.0)


class TestTemplates(unittest.TestCase):
    def setUp(self):
        self.t = build_seed()

    def test_seed_counts_match_paper(self):
        c = counts(self.t)
        self.assertEqual(c["S"], 44)
        self.assertEqual(c["J"], 121)
        self.assertEqual(c["C"], 135000)
        self.assertEqual(c["total"], 135165)

    def test_taxonomy_exhaustive_and_disjoint(self):
        seen = verify_taxonomy(self.t, "ops")     # 12 leaves -> 4095 subsets
        self.assertEqual(sum(seen.values()), 2**12 - 1)
        c = counts(self.t)
        self.assertEqual(seen["S"], 12)
        self.assertEqual(seen["J"], 33)
        self.assertEqual(seen["C"], 4050)

    def test_classification_rules(self):
        leaves = self.t.leaves("gold")
        self.assertEqual(classify(self.t, [leaves[0]]), "S")
        # two leaves of one branch are J; two leaves of different tasks are C
        by_branch = {}
        by_task = {}
        for l in leaves:
            by_branch.setdefault(self.t.ancestor_of_kind(l, "branch"), []).append(l)
            by_task.setdefault(self.t.ancestor_of_kind(l, "task"), []).append(l)
        pair = next(v for v in by_branch.values() if len(v) == 2)
        self.assertEqual(classify(self.t, pair), "J")
        tasks = list(by_task.values())
        self.assertEqual(classify(self.t, [tasks[0][0], tasks[1][0]]), "C")


class TestGrowth(unittest.TestCase):
    def setUp(self):
        self.t = build_seed()

    def test_ramify_preserves_mass(self):
        leaf = self.t.leaves()[0]
        parent = self.t.nodes[leaf].parent
        before_m = {v: self.t.M(v) for v in self.t.nodes}
        t2 = ramify(self.t, leaf, 3)
        self.assertAlmostEqual(sum(t2.W(l) for l in t2.leaves(parent)), self.t.M(parent), places=9)
        for v, m in before_m.items():
            if v == leaf:
                continue
            if v in t2.nodes:
                self.assertAlmostEqual(t2.M(v), m, places=9)
        self.assertEqual(t2.bad_weight_sums(), [])

    def test_insert_step_adds_step_and_leaf(self):
        leaf = self.t.leaves()[0]
        t2 = insert_step(self.t, leaf)
        self.assertEqual(len(t2.nodes), len(self.t.nodes) + 2)
        self.assertEqual(len(t2.leaves()), len(self.t.leaves()) + 1)
        self.assertAlmostEqual(sum(t2.W(l) for l in t2.leaves(self.t.nodes[leaf].parent)),
                               self.t.M(self.t.nodes[leaf].parent), places=9)
        self.assertGreaterEqual(t2.levels(), self.t.levels())

    def test_sprout_and_prune(self):
        step = next(v for v in self.t.nodes if self.t.nodes[v].kind == "step")
        t2 = sprout(self.t, step, "new criterion", alpha=0.3)
        self.assertEqual(t2.bad_weight_sums(), [])
        self.assertEqual(len(t2.leaves()), len(self.t.leaves()) + 1)
        t3 = prune(self.t, self.t.path(self.t.leaves()[0])[1])
        self.assertLess(len(t3.nodes), len(self.t.nodes))
        self.assertEqual(t3.bad_weight_sums(), [])

    def test_admissibility_and_rollback(self):
        b = Budgets(g=1, dn=2, dM=0.5)
        leaf = self.t.leaves()[0]
        ok, acc, why = commit(self.t, lambda t: insert_step(t, leaf), b)
        self.assertTrue(acc, why)
        # 22 branches extended at once violates dn = 2
        too_many = Budgets(g=1, dn=2, dM=0.5)
        t_big = self.t
        for l in self.t.leaves()[:5]:
            t_big = insert_step(t_big, l)
        self.assertTrue(check_admissible(self.t, t_big, too_many))
        back, acc2, why2 = commit(self.t, lambda t: t_big, b)
        self.assertFalse(acc2)
        self.assertIs(back, self.t)   # I5: rollback leaves T unchanged


class TestScorer(unittest.TestCase):
    def setUp(self):
        self.t = build_seed()
        self.ex = ["gold/data-query/b0/s0/l"]
        self.cfg = GATESConfig()

    def test_evidence_lower_confidence_bound(self):
        draws = {"x": [0.8, 0.9, 0.7, 0.95, 0.85]}
        r = score(self.t, self.ex, {self.ex[0]: draws[self.ex[0]] if False else [0.8, 0.9, 0.7, 0.95, 0.85]},
                  self.cfg, use_adversary=False, use_gate=False)
        mu = sum([0.8, 0.9, 0.7, 0.95, 0.85]) / 5
        sd = (sum((x - mu) ** 2 for x in [0.8, 0.9, 0.7, 0.95, 0.85]) / 4) ** 0.5
        self.assertAlmostEqual(r.s[self.ex[0]], mu - self.cfg.beta * sd, places=9)

    def test_bounded_and_sensitive_day(self):
        rng = random.Random(0)
        s1, s2 = {}, {}
        for l in self.t.leaves():
            s1[l] = rng.random()
            s2[l] = min(1.0, s1[l] + rng.uniform(-0.02, 0.02))
        ex = self.t.leaves("gold")[:4]
        v1 = weighted_score(self.t, ex, s1)
        v2 = weighted_score(self.t, ex, s2)
        self.assertTrue(0.0 <= v1 <= 1.0)
        self.assertLessEqual(abs(v1 - v2), max(abs(s1[l] - s2[l]) for l in ex) + 1e-12)

    def test_certified_adversarial_influence(self):
        rng = random.Random(1)
        ex = self.t.leaves("gold")[:3]
        s = {l: rng.random() for l in ex}
        S0 = weighted_score(self.t, ex, s)
        for _ in range(50):
            A = [l for l in ex if rng.random() < 0.5] or [ex[0]]
            pi = self.t.shares(ex)
            c = sum(pi[l] for l in A)
            s_after = {l: (rng.random() if l in A else s[l]) for l in ex}
            S1 = weighted_score(self.t, ex, s_after)
            self.assertLessEqual(abs(S0 - S1), c + 1e-12)

    def test_gate_is_non_compensatory(self):
        ex = self.t.leaves("gold")[:4]
        draws = {l: [0.9] * 5 for l in ex}
        # the two leaves under the first branch share one critical step (precondition)
        draws[ex[0]] = [0.05] * 5
        draws[ex[1]] = [0.10] * 5
        r = score(self.t, ex, draws, self.cfg, use_adversary=False, use_gate=True)
        self.assertEqual(r.G, 0)
        self.assertLessEqual(r.SG, 1.0 - sum(self.t.shares(ex)[l] for l in r.vetoed) + 1e-12)

    def test_adversarial_value_dual(self):
        a = [0.9, 0.4, 0.7]
        c = [0.1, 0.5, 0.3]
        B = 0.2
        v = adversarial_value(a, c, B)
        # primal brute force over simplex on an eps grid is >= dual value
        grid = [i / 20 for i in range(21)]
        best = 1.0
        for q0 in grid:
            for q1 in grid:
                for q2 in grid:
                    if abs(q0 + q1 + q2 - 1.0) > 1e-9:
                        continue
                    if q0 * c[0] + q1 * c[1] + q2 * c[2] <= B + 1e-9:
                        best = min(best, q0 * a[0] + q1 * a[1] + q2 * a[2])
        self.assertAlmostEqual(v, best, places=6)

    def test_shapley_efficiency(self):
        rng = random.Random(3)
        ex = self.t.leaves("gold")[:4]
        s = {l: rng.random() for l in ex}
        segs = {i: [l] for i, l in enumerate(ex)}
        phi = shapley.exact(self.t, s, segs)
        self.assertAlmostEqual(sum(phi.values()), weighted_score(self.t, ex, s), places=9)
        samp = shapley.sampled(self.t, s, segs, 200, 0)
        self.assertLess(max(abs(phi[i] - samp[i]) for i in segs), 0.05)


if __name__ == "__main__":
    unittest.main()
