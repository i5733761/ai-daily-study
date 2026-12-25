"""Day 12 - MiniGPT KV Cache 위의 Speculative Decoding 엔진 단위 테스트.

    python3 -m pytest day12 -q
    python3 -m unittest discover -s day12 -t . -v
"""

from __future__ import annotations

import random
import unittest

from day07.decoder import MiniGPT
from day07.sampling import softmax_with_temperature

try:  # 패키지로 import 될 때
    from . import engine as eng
    from . import specdec as sd
except ImportError:  # 폴더 안에서 단독 실행될 때
    import engine as eng  # type: ignore[no-redef]
    import specdec as sd  # type: ignore[no-redef]


def _tiny_target(seed: int = 0) -> MiniGPT:
    return MiniGPT(8, 8, 2, 16, 1, activation="gelu", seed=seed)


def _tiny_draft(seed: int = 1) -> MiniGPT:
    return MiniGPT(8, 4, 2, 8, 1, activation="gelu", seed=seed)


class TestModelChecks(unittest.TestCase):
    def test_check_model_pair_rejects_non_model(self):
        target = _tiny_target()
        with self.assertRaises(eng.EngineError):
            eng.SpeculativeDecoder(target, object())  # type: ignore[arg-type]
        with self.assertRaises(eng.EngineError):
            eng.SpeculativeDecoder(object(), _tiny_draft())  # type: ignore[arg-type]

    def test_check_model_pair_rejects_vocab_mismatch(self):
        target = _tiny_target()
        small_vocab = MiniGPT(4, 4, 1, 4, 1, activation="gelu", seed=1)
        with self.assertRaises(eng.EngineError):
            eng.SpeculativeDecoder(target, small_vocab)

    def test_engine_error_is_specdec_error(self):
        self.assertTrue(issubclass(eng.EngineError, sd.SpecDecError))


class TestPrefill(unittest.TestCase):
    def test_prefill_sets_state(self):
        target, draft = _tiny_target(), _tiny_draft()
        decoder = eng.SpeculativeDecoder(target, draft).prefill([0, 1, 3])
        self.assertEqual(decoder.position, 3)
        self.assertEqual(sd.cache_length(decoder.target_cache), 3)
        self.assertEqual(sd.cache_length(decoder.draft_cache), 3)
        self.assertIsNotNone(decoder.target_logits)
        self.assertIsNotNone(decoder.draft_logits)
        # 캐시를 거친 logits은 전체 forward의 마지막 행과 같아야 한다
        expected = target.forward([0, 1, 3])[-1]
        for a, b in zip(decoder.target_logits, expected):
            self.assertAlmostEqual(a, b, places=10)

    def test_prefill_validation(self):
        decoder = eng.SpeculativeDecoder(_tiny_target(), _tiny_draft())
        with self.assertRaises(eng.EngineError):
            decoder.prefill([])
        with self.assertRaises(eng.EngineError):
            decoder.prefill([0, 8])  # 어휘 범위 밖
        with self.assertRaises(eng.EngineError):
            decoder.prefill([0, -1])
        with self.assertRaises(eng.EngineError):
            decoder.prefill([0, "1"])  # type: ignore[list-item]
        with self.assertRaises(eng.EngineError):
            decoder.prefill([0, True])  # type: ignore[list-item]
        with self.assertRaises(eng.EngineError):
            decoder.prefill("01")  # type: ignore[arg-type]
        with self.assertRaises(eng.EngineError):
            decoder.prefill(3)  # type: ignore[arg-type]
        self.assertEqual(decoder.position, 0)


class TestStepValidation(unittest.TestCase):
    def test_step_before_prefill_raises(self):
        decoder = eng.SpeculativeDecoder(_tiny_target(), _tiny_draft())
        with self.assertRaises(eng.EngineError):
            decoder.step(2, random.Random(0))

    def test_step_invalid_arguments(self):
        decoder = eng.SpeculativeDecoder(_tiny_target(), _tiny_draft()).prefill([0, 1])
        rng = random.Random(0)
        for gamma in (0, -1, 1.5, True):
            with self.assertRaises(sd.SpecDecError):
                decoder.step(gamma, rng)  # type: ignore[arg-type]
        with self.assertRaises(sd.SpecDecError):
            decoder.step(1, 5)  # type: ignore[arg-type]
        with self.assertRaises(eng.EngineError):
            decoder.step(1, rng, mode="beam")
        for bad_temperature in (0.0, -0.5, float("nan"), float("inf"), True, "1.0"):
            with self.assertRaises(eng.EngineError):
                decoder.step(1, rng, temperature=bad_temperature)  # type: ignore[arg-type]
        # 실패한 호출은 상태를 바꾸지 않는다
        self.assertEqual(decoder.position, 2)
        self.assertEqual(sd.cache_length(decoder.target_cache), 2)

    def test_step_temperature_ignored_in_greedy_mode(self):
        decoder = eng.SpeculativeDecoder(_tiny_target(), _tiny_draft()).prefill([0, 1])
        outcome = decoder.step(2, random.Random(3), temperature=0.0, mode="greedy")
        self.assertGreaterEqual(outcome.num_emitted, 1)


class TestGreedyMode(unittest.TestCase):
    def test_greedy_exact_match(self):
        target, draft = _tiny_target(2), _tiny_draft(5)
        prompts = [[0, 1, 3], [5], [2, 2], [7, 0, 4, 6]]
        for gamma in (1, 2, 3, 4):
            rng = random.Random(100 + gamma)
            for prompt in prompts:
                reference = eng.greedy_generate(target, prompt, 6)
                speculative, _ = eng.speculative_generate(
                    target, draft, prompt, 6, gamma, rng, mode="greedy"
                )
                self.assertEqual(speculative, reference)
                self.assertEqual(len(speculative), 6)

    def test_greedy_outcome_fields(self):
        target, draft = _tiny_target(3), _tiny_draft(4)
        decoder = eng.SpeculativeDecoder(target, draft).prefill([0, 1])
        logits0 = decoder.target_logits
        assert logits0 is not None
        first_argmax = max(range(len(logits0)), key=lambda i: (logits0[i], -i))
        outcome = decoder.step(3, random.Random(0), mode="greedy")
        self.assertEqual(outcome.gamma, 3)
        self.assertEqual(len(outcome.draft_tokens), 3)
        self.assertEqual(outcome.num_emitted, outcome.num_accepted + 1)
        self.assertEqual(outcome.emitted[: outcome.num_accepted], outcome.draft_tokens[: outcome.num_accepted])
        self.assertEqual(outcome.emitted[outcome.num_accepted], first_argmax)
        self.assertEqual(
            outcome.accepted_flags, [i < outcome.num_accepted for i in range(3)]
        )

    def test_greedy_generate_validation(self):
        target = _tiny_target()
        for bad in (0, -1, True, 1.5):
            with self.assertRaises(eng.EngineError):
                eng.greedy_generate(target, [0], bad)  # type: ignore[arg-type]
            with self.assertRaises(eng.EngineError):
                eng.sample_generate(target, [0], bad, random.Random(0))  # type: ignore[arg-type]
            with self.assertRaises(eng.EngineError):
                eng.speculative_generate(target, _tiny_draft(), [0], bad, 1, random.Random(0))  # type: ignore[arg-type]


class TestCacheIntegrity(unittest.TestCase):
    def _check_against_fresh_forward(self, decoder, tokens):
        full_target = decoder.target.forward(tokens)[-1]
        full_draft = decoder.draft.forward(tokens)[-1]
        for a, b in zip(decoder.target_logits, full_target):
            self.assertAlmostEqual(a, b, places=8)
        for a, b in zip(decoder.draft_logits, full_draft):
            self.assertAlmostEqual(a, b, places=8)

    def test_sampling_steps_keep_caches_consistent(self):
        target, draft = _tiny_target(4), _tiny_draft(9)
        decoder = eng.SpeculativeDecoder(target, draft).prefill([0, 1, 3])
        tokens = [0, 1, 3]
        rng = random.Random(42)
        rejections = 0
        for _ in range(10):
            outcome = decoder.step(3, rng, temperature=1.0, mode="sample")
            tokens.extend(outcome.emitted)
            self.assertEqual(decoder.position, len(tokens))
            self.assertEqual(sd.cache_length(decoder.target_cache), len(tokens))
            self.assertEqual(sd.cache_length(decoder.draft_cache), len(tokens))
            self._check_against_fresh_forward(decoder, tokens)
            if outcome.num_accepted < 3:
                rejections += 1
        self.assertGreater(rejections, 0)  # 되감기가 실제로 일어나는 경로를 지나갔다

    def test_greedy_steps_keep_caches_consistent(self):
        target, draft = _tiny_target(6), _tiny_draft(7)
        decoder = eng.SpeculativeDecoder(target, draft).prefill([5])
        tokens = [5]
        for _ in range(6):
            outcome = decoder.step(4, random.Random(0), mode="greedy")
            tokens.extend(outcome.emitted)
            self.assertEqual(decoder.position, len(tokens))
            self.assertEqual(sd.cache_length(decoder.target_cache), len(tokens))
            self.assertEqual(sd.cache_length(decoder.draft_cache), len(tokens))
            self._check_against_fresh_forward(decoder, tokens)

    def test_target_as_draft_accepts_everything(self):
        target = _tiny_target(8)
        decoder = eng.SpeculativeDecoder(target, target).prefill([0, 1])
        outcome = decoder.step(4, random.Random(1), temperature=1.0)
        self.assertEqual(outcome.num_accepted, 4)
        self.assertEqual(outcome.num_emitted, 5)
        self.assertEqual(decoder.position, 2 + 5)

    def test_generation_stats_via_full_run(self):
        target, draft = _tiny_target(1), _tiny_draft(2)
        tokens, stats = eng.speculative_generate(
            target, draft, [0, 1], 10, 2, random.Random(5), temperature=1.0
        )
        self.assertEqual(len(tokens), 10)
        self.assertGreaterEqual(stats.emitted, 10)
        self.assertEqual(stats.emitted, sum(stats.per_iteration_emitted))
        self.assertEqual(stats.emitted, stats.accepted + stats.iterations)
        self.assertEqual(stats.drafted, stats.iterations * 2)
        self.assertEqual(len(stats.per_position_drafted), 2)
        self.assertEqual(stats.per_position_drafted[0], stats.iterations)
        self.assertTrue(0.0 <= stats.acceptance_rate <= 1.0)
        described = stats.describe()
        self.assertEqual(described["iterations"], stats.iterations)
        self.assertEqual(described["position_acceptance"], stats.position_acceptance)


class TestGeneration(unittest.TestCase):
    def test_speculative_generate_deterministic_with_seed(self):
        target, draft = _tiny_target(11), _tiny_draft(12)
        a, _ = eng.speculative_generate(target, draft, [0, 2], 7, 3, random.Random(77))
        b, _ = eng.speculative_generate(target, draft, [0, 2], 7, 3, random.Random(77))
        self.assertEqual(a, b)
        self.assertEqual(eng.sample_generate(target, [0, 2], 7, random.Random(77)),
                         eng.sample_generate(target, [0, 2], 7, random.Random(77)))

    def test_lossless_first_token_distribution(self):
        target, draft = _tiny_target(13), _tiny_draft(14)
        prompt = [0]
        cache_logits = target.forward(prompt)[-1]
        p0 = softmax_with_temperature(cache_logits, 1.0)
        trials = 1600
        rng = random.Random(2026)
        spec_counts = [0] * target.vocab_size
        base_counts = [0] * target.vocab_size
        for _ in range(trials):
            tokens, _ = eng.speculative_generate(target, draft, prompt, 1, 2, rng, temperature=1.0)
            spec_counts[tokens[0]] += 1
            tokens = eng.sample_generate(target, prompt, 1, rng, temperature=1.0)
            base_counts[tokens[0]] += 1
        spec_emp = [c / trials for c in spec_counts]
        base_emp = [c / trials for c in base_counts]
        self.assertLess(sd.total_variation(spec_emp, p0), 0.07)
        self.assertLess(sd.total_variation(base_emp, p0), 0.07)
        self.assertLess(sd.total_variation(spec_emp, base_emp), 0.09)

    def test_sample_generate_matches_manual_cache(self):
        target = _tiny_target(15)
        prompt = [1, 4]
        tokens = eng.sample_generate(target, prompt, 5, random.Random(3), temperature=0.8)
        self.assertEqual(len(tokens), 5)
        # 직접 다시 계산해 확인: 같은 rng로 같은 토큰이 나와야 한다
        rng = random.Random(3)
        logits = target.forward(prompt)[-1]
        expected = []
        for _ in range(5):
            probs = softmax_with_temperature(logits, 0.8)
            token = sd.sample_from_probs(probs, rng)
            expected.append(token)
            logits = target.forward(prompt + expected)[-1]
        self.assertEqual(tokens, expected)

    def test_speculative_generate_temperature_changes_samples(self):
        target, draft = _tiny_target(16), _tiny_draft(17)
        low = [eng.speculative_generate(target, draft, [0, 1], 4, 2, random.Random(9), temperature=0.2)[0]
               for _ in range(5)]
        high = [eng.speculative_generate(target, draft, [0, 1], 4, 2, random.Random(9), temperature=2.0)[0]
                for _ in range(5)]
        # 온도가 다르면 같은 시드라도 토큰열이 달라질 수 있다(적어도 하나는 달라야 정상)
        self.assertNotEqual(low, high)

    def test_speculative_generate_rejects_bad_prompt(self):
        target, draft = _tiny_target(), _tiny_draft()
        with self.assertRaises(sd.SpecDecError):
            eng.speculative_generate(target, draft, [], 3, 2, random.Random(0))
        with self.assertRaises(sd.SpecDecError):
            eng.speculative_generate(target, draft, [0], 3, 0, random.Random(0))


class TestGenerationStatsUnit(unittest.TestCase):
    def test_add_and_describe(self):
        stats = eng.GenerationStats()
        stats.add(eng.StepOutcome(emitted=[1, 2], num_accepted=1, gamma=2,
                                  draft_tokens=[1, 3], accepted_flags=[True, False]))
        stats.add(eng.StepOutcome(emitted=[4, 5, 6], num_accepted=2, gamma=2,
                                  draft_tokens=[4, 5], accepted_flags=[True, True]))
        self.assertEqual(stats.iterations, 2)
        self.assertEqual(stats.emitted, 5)
        self.assertEqual(stats.drafted, 4)
        self.assertEqual(stats.accepted, 3)
        self.assertEqual(stats.acceptance_rate, 3 / 4)
        self.assertEqual(stats.tokens_per_iteration, 2.5)
        self.assertEqual(stats.per_position_accepted, [2, 1])
        self.assertEqual(stats.per_position_drafted, [2, 2])
        self.assertEqual(stats.position_acceptance, [1.0, 0.5])
        self.assertEqual(stats.per_iteration_emitted, [2, 3])
        self.assertEqual(stats.target_positions, 4)
        self.assertEqual(stats.target_maintenance_steps, 2)

    def test_add_with_varying_gamma_extends_positions(self):
        stats = eng.GenerationStats()
        stats.add(eng.StepOutcome(emitted=[1], num_accepted=0, gamma=1,
                                  draft_tokens=[2], accepted_flags=[False]))
        stats.add(eng.StepOutcome(emitted=[3, 4, 5], num_accepted=2, gamma=3,
                                  draft_tokens=[3, 4, 6], accepted_flags=[True, True, False]))
        self.assertEqual(len(stats.per_position_drafted), 3)
        self.assertEqual(stats.per_position_drafted, [2, 1, 1])
        self.assertEqual(stats.per_position_accepted, [1, 1, 0])
        self.assertEqual(stats.position_acceptance, [0.5, 1.0, 0.0])
        self.assertAlmostEqual(stats.acceptance_rate, 2 / 4, places=15)

    def test_empty_stats(self):
        stats = eng.GenerationStats()
        self.assertEqual(stats.acceptance_rate, 0.0)
        self.assertEqual(stats.tokens_per_iteration, 0.0)
        self.assertEqual(stats.position_acceptance, [])


if __name__ == "__main__":
    unittest.main()
