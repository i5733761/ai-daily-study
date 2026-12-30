"""Day 17 - treespec 단위 테스트: 확률 도우미 · 제한 제안 거절 샘플링 · 트리/마스크 · E[N] · typical · roofline.

    python3 -m pytest day17 -q
    python3 -m unittest discover -s day17 -t . -v
"""

from __future__ import annotations

import math
import random
import unittest

try:  # 패키지로 import 될 때
    from . import treespec as ts
except ImportError:  # 폴더 안에서 단독 실행될 때
    import treespec as ts  # type: ignore[no-redef]

try:  # Day 12와의 교차 확인(같은 저장소 안에 있으면)
    from day12 import specdec as d12
except Exception:  # pragma: no cover
    d12 = None  # type: ignore[assignment]


def _random_pair(vocab: int, sigma: float, rng: random.Random) -> tuple[list[float], list[float]]:
    z = [rng.gauss(0.0, 1.5) for _ in range(vocab)]
    q_logits = [zi + sigma * rng.gauss(0.0, 1.0) for zi in z]
    return ts.softmax(z), ts.softmax(q_logits)


class TestSoftmaxEntropy(unittest.TestCase):
    def test_softmax_basic(self):
        p = ts.softmax([0.0, 0.0, 0.0])
        for v in p:
            self.assertAlmostEqual(v, 1.0 / 3.0, places=15)
        q = ts.softmax([0.0, math.log(3.0)])
        self.assertAlmostEqual(q[0], 0.25, places=14)
        self.assertAlmostEqual(q[1], 0.75, places=14)

    def test_softmax_temperature(self):
        sharp = ts.softmax([1.0, 0.0], temperature=0.5)
        flat = ts.softmax([1.0, 0.0], temperature=2.0)
        self.assertGreater(sharp[0], flat[0])
        self.assertAlmostEqual(sum(sharp), 1.0, places=15)

    def test_softmax_shift_invariance(self):
        a = ts.softmax([1.0, 2.0, 3.0])
        b = ts.softmax([101.0, 102.0, 103.0])
        for x, y in zip(a, b):
            self.assertAlmostEqual(x, y, places=12)

    def test_softmax_invalid(self):
        with self.assertRaises(ts.TreeSpecError):
            ts.softmax([])
        with self.assertRaises(ts.TreeSpecError):
            ts.softmax([0.0], temperature=0.0)
        with self.assertRaises(ts.TreeSpecError):
            ts.softmax([float("nan"), 0.0])
        with self.assertRaises(ts.TreeSpecError):
            ts.softmax([float("inf"), 0.0])

    def test_entropy_values(self):
        self.assertAlmostEqual(ts.entropy([0.5, 0.5]), math.log(2.0), places=14)
        self.assertAlmostEqual(ts.entropy([1.0, 0.0, 0.0]), 0.0, places=15)
        self.assertAlmostEqual(ts.entropy(ts.softmax([0.0] * 8)), math.log(8.0), places=13)

    def test_kl_and_tv(self):
        p = [0.5, 0.5]
        q = [0.25, 0.75]
        self.assertAlmostEqual(ts.kl_divergence(p, p), 0.0, places=15)
        self.assertAlmostEqual(ts.kl_divergence(p, q), 0.5 * math.log(2.0) + 0.5 * math.log(2.0 / 3.0), places=13)
        self.assertTrue(math.isinf(ts.kl_divergence([0.5, 0.5], [1.0, 0.0])))
        self.assertAlmostEqual(ts.total_variation(p, q), 0.25, places=15)
        self.assertAlmostEqual(ts.total_variation(p, q), ts.total_variation(q, p), places=15)

    def test_argmax_tie_first(self):
        self.assertEqual(ts.argmax([0.1, 0.5, 0.5]), 1)
        self.assertEqual(ts.argmax([2.0, 1.0]), 0)
        with self.assertRaises(ts.TreeSpecError):
            ts.argmax([])

    def test_check_distribution_errors(self):
        with self.assertRaises(ts.TreeSpecError):
            ts.check_distribution([])
        with self.assertRaises(ts.TreeSpecError):
            ts.check_distribution([0.5, 0.4])
        with self.assertRaises(ts.TreeSpecError):
            ts.check_distribution([1.2, -0.2])
        with self.assertRaises(ts.TreeSpecError):
            ts.check_distribution([0.5, True])  # type: ignore[list-item]


class TestCandidatesProposal(unittest.TestCase):
    def test_top_k_order_and_ties(self):
        q = [0.1, 0.3, 0.3, 0.3]
        self.assertEqual(ts.top_k_candidates(q, 2), [1, 2])
        self.assertEqual(ts.top_k_candidates([0.25, 0.25, 0.25, 0.25], 3), [0, 1, 2])
        with self.assertRaises(ts.TreeSpecError):
            ts.top_k_candidates(q, 0)
        with self.assertRaises(ts.TreeSpecError):
            ts.top_k_candidates(q, 5)

    def test_restricted_proposal(self):
        q = [0.1, 0.4, 0.3, 0.2]
        r = ts.restricted_proposal(q, [1, 3])
        self.assertAlmostEqual(r[1], 0.4 / 0.6, places=15)
        self.assertAlmostEqual(r[3], 0.2 / 0.6, places=15)
        self.assertEqual(r[0], 0.0)
        self.assertEqual(r[2], 0.0)
        self.assertAlmostEqual(sum(r), 1.0, places=15)

    def test_restricted_proposal_errors(self):
        q = [0.5, 0.5]
        with self.assertRaises(ts.TreeSpecError):
            ts.restricted_proposal(q, [])
        with self.assertRaises(ts.TreeSpecError):
            ts.restricted_proposal(q, [0, 0])
        with self.assertRaises(ts.TreeSpecError):
            ts.restricted_proposal(q, [2])
        with self.assertRaises(ts.TreeSpecError):
            ts.restricted_proposal([1.0, 0.0], [1])

    def test_acceptance_identity(self):
        rng = random.Random(1)
        for _ in range(10):
            p, q = _random_pair(8, 1.0, rng)
            r = ts.restricted_proposal(q, ts.top_k_candidates(q, 3))
            a = ts.acceptance_with_proposal(p, r)
            self.assertAlmostEqual(a, 1.0 - ts.total_variation(p, r), places=14)

    def test_exact_step_distribution_restricted(self):
        rng = random.Random(2)
        max_err = 0.0
        for _ in range(20):
            p, q = _random_pair(10, 1.2, rng)
            r = ts.restricted_proposal(q, ts.top_k_candidates(q, 3))
            exact = ts.exact_step_distribution(p, r)
            self.assertAlmostEqual(sum(exact), 1.0, places=12)
            max_err = max(max_err, max(abs(a - b) for a, b in zip(exact, p)))
        self.assertLess(max_err, 1e-14)

    def test_residual_only_from_excess_mass(self):
        p = [0.5, 0.3, 0.2]
        r = [0.1, 0.5, 0.4]
        res = ts.residual_after_proposal(p, r)
        self.assertAlmostEqual(res[0], 1.0, places=15)
        self.assertEqual(res[1], 0.0)
        self.assertEqual(res[2], 0.0)

    def test_residual_errors_when_no_rejection(self):
        p = [0.5, 0.5]
        with self.assertRaises(ts.TreeSpecError):
            ts.residual_after_proposal(p, p)
        with self.assertRaises(ts.TreeSpecError):
            ts.exact_step_distribution([], [])

    def test_exact_step_when_identical(self):
        p = [0.2, 0.8]
        self.assertEqual(ts.exact_step_distribution(p, p), [0.2, 0.8])

    def test_accepted_only_is_biased(self):
        p = [0.4, 0.2, 0.1, 0.05, 0.05, 0.05, 0.05, 0.1]
        q = [0.1, 0.3, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1]
        only = ts.accepted_only_distribution(p, q)
        self.assertGreater(ts.total_variation(only, p), 0.05)
        with self.assertRaises(ts.TreeSpecError):
            ts.accepted_only_distribution([0.0, 1.0], [1.0, 0.0])  # 수락 질량 0


class TestRejectionStep(unittest.TestCase):
    def test_identical_distributions_always_accept_from_r(self):
        p = [0.25, 0.5, 0.25]
        rng = random.Random(7)
        for _ in range(50):
            token, ok = ts.rejection_step(p, p, rng)
            self.assertTrue(ok)
            self.assertIn(token, (0, 1, 2))

    def test_greedy_proposal_accepts_only_when_argmax_matches_target(self):
        # r이 토큰 0에 집중: p[0] 확률로만 수락되고 거절 시 residual에서 뽑는다
        p = [0.3, 0.7]
        r = [1.0, 0.0]
        rng = random.Random(3)
        acc = 0
        counts = [0, 0]
        n = 6000
        for _ in range(n):
            token, ok = ts.rejection_step(p, r, rng)
            counts[token] += 1
            acc += int(ok)
        self.assertAlmostEqual(acc / n, 0.3, delta=0.03)
        self.assertAlmostEqual(counts[0] / n, 0.3, delta=0.03)
        self.assertAlmostEqual(counts[1] / n, 0.7, delta=0.03)

    def test_monte_carlo_distribution_matches_p(self):
        rng = random.Random(11)
        p, q = _random_pair(6, 1.0, rng)
        r = ts.restricted_proposal(q, ts.top_k_candidates(q, 3))
        rng_draw = random.Random(12)
        counts = [0] * 6
        n = 8000
        for _ in range(n):
            token, _ok = ts.rejection_step(p, r, rng_draw)
            counts[token] += 1
        emp = [c / n for c in counts]
        self.assertLess(ts.total_variation(emp, p), 0.04)

    def test_sample_from_probs_edge(self):
        rng = random.Random(0)
        self.assertEqual(ts.sample_from_probs([0.0, 0.0, 1.0], rng), 2)
        self.assertEqual(ts.sample_from_probs([1.0, 0.0], rng), 0)

    def test_rejection_step_invalid_rng(self):
        with self.assertRaises(ts.TreeSpecError):
            ts.rejection_step([0.5, 0.5], [0.5, 0.5], "not-rng")  # type: ignore[arg-type]
        with self.assertRaises(ts.TreeSpecError):
            ts.sample_from_probs([0.5, 0.5], None)  # type: ignore[arg-type]


class TestTrees(unittest.TestCase):
    def test_linear_tree_structure(self):
        tree = ts.build_linear_tree([3, 1, 4])
        self.assertEqual(tree.num_nodes, 3)
        self.assertEqual(tree.max_depth, 3)
        self.assertEqual(tree.parents, [-1, 0, 1])
        self.assertEqual(tree.tokens, [3, 1, 4])
        self.assertEqual(tree.depths, [1, 2, 3])
        self.assertEqual(tree.children, ((1,), (2,), ()))
        self.assertEqual(ts.nodes_per_level(tree), [1, 1, 1])
        with self.assertRaises(ts.TreeSpecError):
            ts.build_linear_tree([])

    def test_full_tree_counts_and_parents(self):
        tree = ts.build_full_tree(2, 3)
        self.assertEqual(tree.num_nodes, 14)
        self.assertEqual(tree.max_depth, 3)
        self.assertEqual(ts.nodes_per_level(tree), [2, 4, 8])
        self.assertEqual(tree.parents[:4], [-1, -1, 0, 0])
        self.assertEqual(tree.parents[4:6], [1, 1])
        self.assertEqual(tree.children[0], (2, 3))
        self.assertEqual(tree.children[13], ())
        self.assertEqual(tree.tokens[:2], [0, 1])

    def test_full_tree_offset_and_invalid(self):
        tree = ts.build_full_tree(3, 1, token_offset=5)
        self.assertEqual(tree.num_nodes, 3)
        self.assertEqual(tree.tokens, [5, 6, 7])
        with self.assertRaises(ts.TreeSpecError):
            ts.build_full_tree(0, 2)
        with self.assertRaises(ts.TreeSpecError):
            ts.build_full_tree(2, 0)
        with self.assertRaises(ts.TreeSpecError):
            ts.build_full_tree(2, 1, token_offset=-1)

    def test_tree_node_count(self):
        self.assertEqual(ts.tree_node_count(1, 4), 4)
        self.assertEqual(ts.tree_node_count(2, 3), 14)
        self.assertEqual(ts.tree_node_count(4, 2), 20)
        self.assertEqual(ts.tree_node_count(3, 1), 3)
        self.assertEqual(ts.tree_node_count(2, 1), 2)

    def test_build_tree_from_levels(self):
        tree = ts.build_tree_from_levels([[[1, 2]], [[3], [4]]])
        self.assertEqual(tree.num_nodes, 4)
        self.assertEqual(tree.parents, [-1, -1, 0, 1])
        self.assertEqual(tree.depths, [1, 1, 2, 2])
        self.assertEqual(tree.tokens, [1, 2, 3, 4])

    def test_build_tree_from_levels_errors(self):
        with self.assertRaises(ts.TreeSpecError):
            ts.build_tree_from_levels([])
        with self.assertRaises(ts.TreeSpecError):
            ts.build_tree_from_levels([[[1, 2]], [[3]]])  # 부모 2개인데 후보 목록 1개
        with self.assertRaises(ts.TreeSpecError):
            ts.build_tree_from_levels([[[1, 2]], [[], [3]]])  # 후보 없음
        with self.assertRaises(ts.TreeSpecError):
            ts.build_tree_from_levels([[[1, -2]]])

    def test_ancestors_and_path(self):
        tree = ts.build_full_tree(2, 3)
        self.assertEqual(ts.ancestor_indices(tree, 0), [0])
        self.assertEqual(ts.ancestor_indices(tree, 8), [0, 3, 8])
        self.assertEqual(ts.tree_path_tokens(tree, 8), [0, 1, 0])
        with self.assertRaises(ts.TreeSpecError):
            ts.ancestor_indices(tree, 14)
        with self.assertRaises(ts.TreeSpecError):
            ts.ancestor_indices(tree, -1)

    def test_tree_values_are_immutable_tuples(self):
        tree = ts.build_full_tree(2, 2)
        self.assertIsInstance(tree.nodes, tuple)
        self.assertIsInstance(tree.children, tuple)
        self.assertIsInstance(tree.children[0], tuple)


class TestTreeAttention(unittest.TestCase):
    def test_mask_shape_and_prefix_columns(self):
        tree = ts.build_full_tree(2, 2)
        mask = ts.tree_attention_mask(tree, prefix_length=3)
        self.assertEqual(len(mask), tree.num_nodes)
        for row in mask:
            self.assertEqual(len(row), 3 + tree.num_nodes)
            self.assertTrue(all(row[:3]))

    def test_mask_row_ones_equal_prefix_plus_depth(self):
        tree = ts.build_full_tree(3, 3)
        plen = 4
        mask = ts.tree_attention_mask(tree, prefix_length=plen)
        for i, node in enumerate(tree.nodes):
            self.assertEqual(sum(mask[i]), plen + node.depth)

    def test_mask_no_sibling_or_cousin_visible(self):
        tree = ts.build_full_tree(2, 3)
        mask = ts.tree_attention_mask(tree, prefix_length=0)
        for i in range(tree.num_nodes):
            anc = set(ts.ancestor_indices(tree, i))
            for j in range(tree.num_nodes):
                self.assertEqual(mask[i][j], j in anc)
        self.assertFalse(mask[2][3])  # 형제
        self.assertFalse(mask[8][9])  # 자매
        self.assertTrue(mask[8][3])  # 부모
        self.assertTrue(mask[8][0])  # 조부모

    def test_linear_mask_lower_triangular(self):
        tree = ts.build_linear_tree([1, 2, 3, 4])
        mask = ts.tree_attention_mask(tree)
        for i in range(4):
            for j in range(4):
                self.assertEqual(mask[i][j], j <= i)

    def test_positions_follow_depth(self):
        tree = ts.build_full_tree(2, 3)
        pos = ts.tree_positions(tree, prefix_length=5)
        self.assertEqual(pos[0], 5)
        self.assertEqual(pos[1], 5)
        self.assertEqual(pos[2], 6)
        self.assertEqual(pos[-1], 7)
        self.assertEqual(len(set(pos)), tree.max_depth)

    def test_prefix_length_validation(self):
        tree = ts.build_linear_tree([1, 2])
        with self.assertRaises(ts.TreeSpecError):
            ts.tree_attention_mask(tree, prefix_length=-1)
        with self.assertRaises(ts.TreeSpecError):
            ts.tree_positions(tree, prefix_length=-1)


class TestExpectedTokens(unittest.TestCase):
    def test_formula(self):
        self.assertAlmostEqual(ts.expected_tokens(0.5, 1), 1.5, places=15)
        self.assertAlmostEqual(ts.expected_tokens(0.5, 2), 1.75, places=15)
        self.assertAlmostEqual(ts.expected_tokens(0.5, 4), 1.9375, places=15)
        self.assertEqual(ts.expected_tokens(1.0, 4), 5.0)
        self.assertEqual(ts.expected_tokens(0.0, 4), 1.0)

    def test_monotone(self):
        prev = 0.0
        for a in (0.1, 0.3, 0.5, 0.7, 0.9):
            cur = ts.expected_tokens(a, 3)
            self.assertGreater(cur, prev)
            prev = cur

    def test_heterogeneous_equals_uniform(self):
        for a in (0.2, 0.65, 0.9):
            self.assertAlmostEqual(ts.expected_tokens_heterogeneous([a, a, a]), ts.expected_tokens(a, 3), places=13)

    def test_heterogeneous_zero_blocks(self):
        self.assertAlmostEqual(ts.expected_tokens_heterogeneous([0.0, 0.9, 0.9]), 1.0, places=15)
        self.assertEqual(ts.expected_tokens_heterogeneous([]), 1.0)

    def test_validation(self):
        with self.assertRaises(ts.TreeSpecError):
            ts.expected_tokens(1.2, 2)
        with self.assertRaises(ts.TreeSpecError):
            ts.expected_tokens(0.5, 0)
        with self.assertRaises(ts.TreeSpecError):
            ts.expected_tokens(0.5, 1.5)  # type: ignore[arg-type]
        with self.assertRaises(ts.TreeSpecError):
            ts.expected_tokens_heterogeneous([0.5, 1.5])
        with self.assertRaises(ts.TreeSpecError):
            ts.tokens_per_node(2.0, 0)
        with self.assertRaises(ts.TreeSpecError):
            ts.tokens_per_node(0.0, 2)

    def test_tokens_per_node(self):
        self.assertAlmostEqual(ts.tokens_per_node(2.0, 4), 0.5, places=15)
        self.assertEqual(ts.tree_expected_tokens(0.5, 3), ts.expected_tokens(0.5, 3))

    def test_agrees_with_day12(self):
        if d12 is None:
            self.skipTest("day12 없음")
        for a in (0.1, 0.35, 0.7, 0.95):
            for g in (1, 3, 8):
                self.assertAlmostEqual(ts.expected_tokens(a, g), d12.expected_tokens(a, g), places=13)
        rng = random.Random(21)
        for _ in range(10):
            p, q = _random_pair(8, 1.0, rng)
            # 후보 = q의 지지집합 전체 → r = q (Day 12의 전체 q 제안과 동일)
            cands = [i for i, v in enumerate(q) if v > 0.0]
            r = ts.restricted_proposal(q, cands)
            self.assertAlmostEqual(ts.acceptance_with_proposal(p, r), d12.acceptance_probability(p, q), places=13)
            exact = ts.exact_step_distribution(p, r)
            exact12 = d12.exact_output_distribution(p, q)
            self.assertLess(max(abs(a - b) for a, b in zip(exact, exact12)), 1e-13)
            res = ts.residual_after_proposal(p, r)
            res12 = d12.residual_distribution(p, q)
            self.assertLess(max(abs(a - b) for a, b in zip(res, res12)), 1e-12)


class TestTypicalAcceptance(unittest.TestCase):
    def test_threshold(self):
        self.assertAlmostEqual(ts.typical_threshold(1.0, 0.09, 0.1), 0.1 * math.exp(-1.0), places=15)
        self.assertAlmostEqual(ts.typical_threshold(1.0, 0.09, 0.3), 0.09, places=15)  # min(0.09, 0.1104)
        self.assertAlmostEqual(ts.typical_threshold(0.0, 0.09, 0.3), 0.09, places=15)
        self.assertAlmostEqual(ts.typical_threshold(5.0, 0.4, 1.0), 1.0 * math.exp(-5.0), places=15)
        with self.assertRaises(ts.TreeSpecError):
            ts.typical_threshold(-1.0, 0.09, 0.3)
        with self.assertRaises(ts.TreeSpecError):
            ts.typical_threshold(1.0, -0.1, 0.3)

    def test_mask_uses_entropy(self):
        p = [0.5, 0.3, 0.2]
        h = ts.entropy(p)
        th = min(0.3, 0.5 * math.exp(-h))
        mask = ts.typical_accept_mask(p, 0.3, 0.5)
        self.assertEqual(mask, [v >= th for v in p])

    def test_step_distribution_normalized(self):
        rng = random.Random(5)
        for _ in range(5):
            p, q = _random_pair(8, 1.0, rng)
            dist, a = ts.typical_step_distribution(p, q, 0.09, 0.3)
            self.assertAlmostEqual(sum(dist), 1.0, places=12)
            self.assertAlmostEqual(a, sum(qi for qi, ok in zip(q, ts.typical_accept_mask(p, 0.09, 0.3)) if ok), places=14)

    def test_identical_draft_still_biased(self):
        # draft = target이어도 typical acceptance는 손실이 있다: TVD = m(1−m)
        p = [0.6, 0.3, 0.05, 0.03, 0.02]
        th = ts.typical_threshold(ts.entropy(p), 0.09, 0.3)
        m = sum(v for v in p if v < th)
        dist, a = ts.typical_step_distribution(p, p, 0.09, 0.3, "sample")
        self.assertAlmostEqual(a, 1.0 - m, places=12)
        self.assertAlmostEqual(ts.total_variation(dist, p), m * (1.0 - m), places=12)
        self.assertGreater(ts.total_variation(dist, p), 0.0)

    def test_zero_threshold_accepts_everything(self):
        p = [0.4, 0.3, 0.2, 0.1]
        q = [0.1, 0.2, 0.3, 0.4]
        dist, a = ts.typical_step_distribution(p, q, 0.0, 0.0)
        self.assertAlmostEqual(a, 1.0, places=12)
        self.assertAlmostEqual(ts.total_variation(dist, q), 0.0, places=12)
        self.assertAlmostEqual(ts.total_variation(dist, p), 0.4, places=12)

    def test_argmax_fallback(self):
        p = [0.5, 0.3, 0.2]
        q = [0.2, 0.5, 0.3]
        # 문턱 0.6 > 모든 p → 전부 거절 → argmax(p)=0을 출력
        dist, a = ts.typical_step_distribution(p, q, 0.6, 10.0, "argmax")
        self.assertAlmostEqual(a, 0.0, places=12)
        self.assertEqual(dist, [1.0, 0.0, 0.0])
        # 문턱 0.1 < 모든 p → 전부 수락 → 출력은 q 그대로
        dist2, a2 = ts.typical_step_distribution(p, q, 0.1, 0.4, "argmax")
        self.assertAlmostEqual(a2, 1.0, places=12)
        for x, y in zip(dist2, q):
            self.assertAlmostEqual(x, y, places=12)
        with self.assertRaises(ts.TreeSpecError):
            ts.typical_step_distribution(p, q, 0.1, 0.1, "median")

    def test_typical_tvd_helper(self):
        p = [0.5, 0.3, 0.2]
        q = [0.2, 0.5, 0.3]
        tvd, a = ts.typical_tvd(p, q, 0.2, 0.5)
        dist, a2 = ts.typical_step_distribution(p, q, 0.2, 0.5)
        self.assertEqual(a, a2)
        self.assertAlmostEqual(tvd, ts.total_variation(dist, p), places=15)


class TestModelHardware(unittest.TestCase):
    def test_dense_transformer_params_known_sizes(self):
        self.assertEqual(ts.dense_transformer_params(4096, 32, 11008, 32, 32, 32000, False, True), 6_738_681_856)
        self.assertEqual(ts.dense_transformer_params(8192, 80, 28672, 64, 8, 32000, False, True), 68_977_967_104)
        self.assertEqual(ts.dense_transformer_params(2048, 16, 8192, 32, 8, 128256, True, True), 1_235_881_984)

    def test_dense_transformer_params_options(self):
        untied = ts.dense_transformer_params(64, 1, 128, 4, 4, 100, tied=False, swiglu=True)
        tied = ts.dense_transformer_params(64, 1, 128, 4, 4, 100, tied=True, swiglu=True)
        self.assertEqual(untied - tied, 100 * 64)
        ffn3 = ts.dense_transformer_params(64, 1, 128, 4, 4, 100, swiglu=True)
        ffn2 = ts.dense_transformer_params(64, 1, 128, 4, 4, 100, swiglu=False)
        self.assertEqual(ffn3 - ffn2, 64 * 128)

    def test_dense_transformer_params_errors(self):
        with self.assertRaises(ts.TreeSpecError):
            ts.dense_transformer_params(64, 1, 128, 3, 3, 100)  # 64 % 3 != 0
        with self.assertRaises(ts.TreeSpecError):
            ts.dense_transformer_params(64, 1, 128, 4, 8, 100)  # kv > heads
        with self.assertRaises(ts.TreeSpecError):
            ts.dense_transformer_params(0, 1, 128, 4, 4, 100)

    def test_model_config_bytes(self):
        model = ts.ModelConfig("toy", 1000, 2, 4, 8)
        self.assertEqual(model.weight_bytes(2.0), 2000.0)
        self.assertEqual(model.kv_bytes_per_token(2.0), 2 * 2 * 4 * 8 * 2.0)
        self.assertEqual(model.weight_bytes(0.5), 500.0)

    def test_hardware_ridge_point(self):
        h100 = ts.HardwareConfig("H100 SXM", 3.35, 989.4, 1)
        self.assertAlmostEqual(h100.ridge_point, 295.34328358, places=6)
        two = ts.HardwareConfig("H100 SXM ×2", 3.35, 989.4, 2)
        self.assertAlmostEqual(two.aggregate_bw_tbs, 6.7, places=12)
        self.assertAlmostEqual(two.ridge_point, h100.ridge_point, places=12)

    def test_memory_and_compute_time(self):
        model = ts.ModelConfig("toy", 1000, 2, 4, 8)
        hw = ts.HardwareConfig("toy-hw", 1.0, 100.0, 1)
        mem = ts.memory_time_ms(model, hw, batch=2, positions=3, context=5)
        moved = 2000 + 2 * (5 + 3) * (2 * 2 * 4 * 8 * 2)
        self.assertAlmostEqual(mem, moved / 1e12 * 1000.0, places=15)
        comp = ts.compute_time_ms(model, hw, batch=2, positions=3)
        self.assertAlmostEqual(comp, 2.0 * 1000 * 2 * 3 / 100e12 * 1000.0, places=15)

    def test_pass_latency_picks_max(self):
        model = ts.ModelConfig("big", 1_000_000_000, 2, 4, 8)
        hw = ts.HardwareConfig("toy-hw", 1.0, 100.0, 1)
        res = ts.pass_latency_ms(model, hw, batch=1, positions=1, context=0)
        self.assertFalse(res["compute_bound"])
        self.assertAlmostEqual(res["latency_ms"], res["memory_ms"], places=15)
        res_big = ts.pass_latency_ms(model, hw, batch=1000, positions=1, context=0)
        self.assertTrue(res_big["compute_bound"])
        self.assertAlmostEqual(res_big["latency_ms"], res_big["compute_ms"], places=15)

    def test_memory_bound_batch_limit(self):
        model = ts.ModelConfig("llama_7b", 6_738_681_856, 32, 32, 128)
        hw = ts.HardwareConfig("H100 SXM", 3.35, 989.4, 1)
        limit = ts.memory_bound_batch_limit(model, hw, positions=1, context=0)
        self.assertGreaterEqual(limit, 290)
        self.assertLessEqual(limit, 310)
        small = ts.memory_bound_batch_limit(model, hw, positions=8, context=0)
        self.assertLess(small, limit)
        # 경계: limit은 compute_bound == False, limit+1은 True
        self.assertFalse(ts.pass_latency_ms(model, hw, limit, 1, 0)["compute_bound"])
        self.assertTrue(ts.pass_latency_ms(model, hw, limit + 1, 1, 0)["compute_bound"])

    def test_speculative_pass_consistency(self):
        target = ts.ModelConfig("llama_7b", 6_738_681_856, 32, 32, 128)
        draft = ts.ModelConfig("llama_1b", 1_235_881_984, 16, 8, 64)
        hw = ts.HardwareConfig("H100 SXM", 3.35, 989.4, 1)
        res = ts.speculative_pass(target, draft, hw, batch=1, gamma=4, accept_prob=0.7, context=0)
        self.assertAlmostEqual(res["expected_tokens"], ts.expected_tokens(0.7, 4), places=14)
        self.assertAlmostEqual(res["speedup"], res["baseline_ms_per_token"] / res["spec_ms_per_token"], places=12)
        self.assertAlmostEqual(res["target_context_positions"], 5)
        self.assertFalse(res["target_compute_bound"])
        # 분석 공식 E[N]/(1+γ·r)과 배치 1에서 거의 일치(가중치 메모리 바운드, 소량 KV)
        approx = ts.expected_tokens(0.7, 4) / (1.0 + 4.0 * draft.params / target.params)
        self.assertAlmostEqual(res["speedup"], approx, delta=0.03)

    def test_speculative_pass_compute_bound_at_large_batch(self):
        target = ts.ModelConfig("llama_7b", 6_738_681_856, 32, 32, 128)
        draft = ts.ModelConfig("llama_1b", 1_235_881_984, 16, 8, 64)
        hw = ts.HardwareConfig("H100 SXM", 3.35, 989.4, 1)
        large = ts.speculative_pass(target, draft, hw, batch=128, gamma=8, accept_prob=0.7, context=0)
        self.assertTrue(large["target_compute_bound"])
        small = ts.speculative_pass(target, draft, hw, batch=1, gamma=8, accept_prob=0.7, context=0)
        self.assertGreater(small["speedup"], large["speedup"])

    def test_speculative_pass_alpha_one_never_beats_one_at_equal_size(self):
        model = ts.ModelConfig("llama_7b", 6_738_681_856, 32, 32, 128)
        hw = ts.HardwareConfig("H100 SXM", 3.35, 989.4, 1)
        res = ts.speculative_pass(model, model, hw, batch=1, gamma=4, accept_prob=1.0, context=0)
        self.assertAlmostEqual(res["speedup"], 1.0, delta=0.02)


class TestCheckHelpers(unittest.TestCase):
    def test_check_int_and_probability(self):
        self.assertEqual(ts.check_int(3, "k"), 3)
        with self.assertRaises(ts.TreeSpecError):
            ts.check_int(True, "k")
        with self.assertRaises(ts.TreeSpecError):
            ts.check_int(1.0, "k")  # type: ignore[arg-type]
        with self.assertRaises(ts.TreeSpecError):
            ts.check_int(-1, "k", minimum=0)
        with self.assertRaises(ts.TreeSpecError):
            ts.check_probability(1.5)
        with self.assertRaises(ts.TreeSpecError):
            ts.check_probability(float("nan"))

    def test_check_pair_length_mismatch(self):
        with self.assertRaises(ts.TreeSpecError):
            ts.check_pair([0.5, 0.5], [1.0])
        with self.assertRaises(ts.TreeSpecError):
            ts.check_pair("abcd", [0.5, 0.5])  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
