"""Day 08 - 실험 도우미·분할·어휘 격자·기준선·머지 동향·사용 분석·저장 단위 테스트.

    python3 -m pytest day08 -q
    python3 -m unittest discover -s day08 -t . -v
"""

from __future__ import annotations

import json
import math
import os
import random
import tempfile
import unittest

try:  # 패키지로 import 될 때
    from . import bpe as bpe_mod
    from . import experiment as exp
except ImportError:  # 폴더 안에서 단독 실행될 때
    import bpe as bpe_mod  # type: ignore[no-redef]
    import experiment as exp  # type: ignore[no-redef]


SMALL_TRAIN = (
    "BPE tokenizer splits text into subword tokens. "
    "토크나이저는 텍스트를 토큰으로 나눕니다. "
    "the quick brown fox the quick brown fox. "
    "토큰 토큰 토크나이저 token token token."
)
SMALL_VAL = (
    "BPE splits unseen words into tokens. "
    "토크나이저는 처음 보는 단어도 토큰으로 나눕니다. "
    "the quick fox jumps over the lazy dog."
)


class TestHelpers(unittest.TestCase):
    def test_round_and_clean(self):
        cleaned = exp._clean(
            {
                "small": 3.743e-5,
                "tiny": 6.7e-7,
                "big": 137.2841234,
                "nan": float("nan"),
                "inf": [float("inf"), 1.23456789],
                "int": 3,
                "bool": True,
                "zero": 0.0,
                "text": "토큰",
                "none": None,
            }
        )
        self.assertAlmostEqual(cleaned["small"], 3.743e-5, places=10)
        self.assertAlmostEqual(cleaned["tiny"], 6.7e-7, places=13)
        self.assertAlmostEqual(cleaned["big"], 137.284, places=6)
        self.assertIsNone(cleaned["nan"])
        self.assertIsNone(cleaned["inf"][0])
        self.assertIsNotNone(cleaned["inf"][1])
        self.assertEqual(cleaned["int"], 3)
        self.assertIs(cleaned["bool"], True)
        self.assertEqual(cleaned["zero"], 0.0)
        self.assertEqual(cleaned["text"], "토큰")
        self.assertIsNone(cleaned["none"])

    def test_safe_div(self):
        self.assertEqual(exp._safe_div(6, 3), 2.0)
        self.assertIsNone(exp._safe_div(1, 0))
        self.assertIsNone(exp._safe_div(0, 0))

    def test_extract_language_words(self):
        text = "안녕 세상 hello world 123 안녕"
        self.assertEqual(exp.extract_language_words(text, "ko"), ["안녕", "세상", "안녕"])
        self.assertEqual(exp.extract_language_words(text, "en"), ["hello", "world"])
        self.assertEqual(exp.extract_language_words("", "ko"), [])
        with self.assertRaises(ValueError):
            exp.extract_language_words(text, "fr")

    def test_language_token_stats_with_byte_tokenizer(self):
        tokenizer = bpe_mod.BPETokenizer()
        stats = exp.language_token_stats(tokenizer, "안녕 hi there")
        self.assertEqual(stats["ko_words"], 1)
        self.assertEqual(stats["ko_chars"], 2)
        self.assertEqual(stats["ko_tokens"], 6)  # 한글 2자 = 6바이트
        self.assertAlmostEqual(stats["ko_tokens_per_char"], 3.0)
        self.assertAlmostEqual(stats["ko_tokens_per_word"], 6.0)
        self.assertEqual(stats["en_words"], 2)
        self.assertEqual(stats["en_chars"], 7)
        self.assertEqual(stats["en_tokens"], 7)
        self.assertAlmostEqual(stats["en_tokens_per_char"], 1.0)

    def test_language_token_stats_empty(self):
        stats = exp.language_token_stats(bpe_mod.BPETokenizer(), "123")
        self.assertEqual(stats["ko_words"], 0)
        self.assertIsNone(stats["ko_tokens_per_char"])
        self.assertIsNone(stats["ko_tokens_per_word"])

    def test_classify_merge_bytes(self):
        self.assertEqual(exp.classify_merge_bytes("한".encode("utf-8")), "hangul")
        self.assertEqual(exp.classify_merge_bytes(" 한국".encode("utf-8")), "hangul")
        self.assertEqual(exp.classify_merge_bytes(b"\xed\x95"), "non_ascii")  # 부분 한글
        self.assertEqual(exp.classify_merge_bytes("→".encode("utf-8")), "non_ascii")
        self.assertEqual(exp.classify_merge_bytes(b"model"), "ascii_alnum")
        self.assertEqual(exp.classify_merge_bytes(b" 0"), "ascii_alnum")
        self.assertEqual(exp.classify_merge_bytes(b" |"), "space_punct")
        self.assertEqual(exp.classify_merge_bytes(b"\n "), "space_punct")
        self.assertEqual(exp.classify_merge_bytes(b" \xec"), "non_ascii")

    def test_category_ranges(self):
        self.assertEqual(exp.category_ranges(0), [])
        self.assertEqual(exp.category_ranges(50), [(1, 50)])
        self.assertEqual(exp.category_ranges(100), [(1, 100)])
        self.assertEqual(exp.category_ranges(250), [(1, 100), (101, 250)])
        self.assertEqual(exp.category_ranges(3000), [(1, 100), (101, 500), (501, 1500), (1501, 3000)])
        self.assertEqual(
            exp.category_ranges(3500),
            [(1, 100), (101, 500), (501, 1500), (1501, 3000), (3001, 3500)],
        )
        for total in (50, 250, 3000, 3500):
            ranges = exp.category_ranges(total)
            self.assertEqual(sum(end - start + 1 for start, end in ranges), total)

    def test_length_histogram(self):
        self.assertEqual(exp._length_histogram([]), [])
        self.assertEqual(exp._length_histogram([1]), [1])
        self.assertEqual(exp._length_histogram([1, 2, 2, 4]), [1, 2, 0, 1])

    def test_zipf_slope(self):
        harmonic = [round(1000 / rank) for rank in range(1, 101)]
        slope = exp.zipf_slope(harmonic)
        self.assertIsNotNone(slope)
        self.assertLess(slope, -0.9)
        self.assertGreater(slope, -1.1)
        self.assertIsNone(exp.zipf_slope([]))
        self.assertIsNone(exp.zipf_slope([5]))
        self.assertAlmostEqual(exp.zipf_slope([1, 1, 1]), 0.0)
        self.assertIsNotNone(exp.zipf_slope([0, 5, 3, 1]))


class TestCorpusAndSplit(unittest.TestCase):
    def test_corpus_files_and_stats(self):
        stats = exp.corpus_file_stats()
        self.assertEqual(len(stats), 7)
        self.assertEqual(
            [item["path"] for item in stats],
            [f"{directory}/NOTES.md" for directory in exp.CORPUS_DIRS],
        )
        for item in stats:
            self.assertGreater(item["chars"], 0)
            self.assertGreaterEqual(item["bytes"], item["chars"])
            self.assertGreater(item["lines"], 0)

    def test_load_corpus_concatenates_files_in_order(self):
        expected = "\n\n".join(
            open(path, encoding="utf-8").read() for path in exp.corpus_files()
        )
        self.assertEqual(exp.load_corpus(), expected)
        self.assertGreater(len(expected), 50000)

    def test_missing_corpus_raises(self):
        with self.assertRaises(FileNotFoundError):
            exp.corpus_files("/nonexistent/root/for/test")

    def test_split_is_deterministic(self):
        text = "\n".join(f"line {index} 토큰 token" for index in range(100))
        train1, val1, info1 = exp.split_train_val(text, 0.1, 42)
        train2, val2, info2 = exp.split_train_val(text, 0.1, 42)
        self.assertEqual(train1, train2)
        self.assertEqual(val1, val2)
        self.assertEqual(info1, info2)
        self.assertEqual(info1["total_lines"], 100)
        self.assertEqual(info1["val_lines"], 10)
        self.assertEqual(info1["train_lines"], 90)
        self.assertEqual(info1["train_lines"] + info1["val_lines"], 100)
        self.assertEqual(info1["train_bytes"], len(train1.encode("utf-8")))
        self.assertEqual(info1["val_bytes"], len(val1.encode("utf-8")))

    def test_split_uses_all_lines_and_seed_matters(self):
        text = "\n".join(f"line {index}" for index in range(200))
        _, val_a, _ = exp.split_train_val(text, 0.1, 1)
        _, val_b, _ = exp.split_train_val(text, 0.1, 2)
        self.assertNotEqual(val_a, val_b)
        train_lines = exp.split_train_val(text, 0.1, 1)[0].split("\n")
        val_lines = val_a.split("\n")
        self.assertEqual(len(train_lines), 180)
        self.assertEqual(len(val_lines), 20)
        # 줄 인덱스 집합이 서로 겹치지 않고 전체를 덮는다
        self.assertEqual(len(set(train_lines) & set(val_lines)), 0)
        self.assertEqual(len(set(train_lines) | set(val_lines)), 200)

    def test_split_small_fraction_still_has_one_val_line(self):
        text = "a\nb\nc"
        _, val, info = exp.split_train_val(text, 0.01, 0)
        self.assertEqual(info["val_lines"], 1)
        self.assertEqual(len(val.split("\n")), 1)

    def test_split_zero_fraction_and_empty_text(self):
        train, val, info = exp.split_train_val("a\nb\nc", 0.0, 0)
        self.assertEqual(train, "a\nb\nc")
        self.assertEqual(val, "")
        self.assertEqual(info["val_lines"], 0)
        train_e, val_e, info_e = exp.split_train_val("", 0.1, 0)
        self.assertEqual(train_e, "")
        self.assertEqual(val_e, "")
        self.assertEqual(info_e["total_lines"], 1)  # "".split("\n") == [""]

    def test_split_invalid_arguments(self):
        with self.assertRaises(TypeError):
            exp.split_train_val(123, 0.1, 0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            exp.split_train_val("abc", 1.0, 0)
        with self.assertRaises(ValueError):
            exp.split_train_val("abc", -0.1, 0)


class TestVocabExperiment(unittest.TestCase):
    def setUp(self):
        self.tokenizer, self.history = bpe_mod.train_bpe(SMALL_TRAIN, 12)

    def test_grid_rows_structure_and_monotonicity(self):
        rows = exp.evaluate_vocab_grid(self.tokenizer, SMALL_TRAIN, SMALL_VAL, (0, 2, 6, 12))
        self.assertEqual([row["merges"] for row in rows], [0, 2, 6, 12])
        self.assertEqual([row["vocab_size"] for row in rows], [256, 258, 262, 268])
        self.assertEqual(rows[0]["val_bytes_per_token"], 1.0)
        self.assertEqual(rows[0]["train_bytes_per_token"], 1.0)
        previous = 0.0
        previous_tokens = float("inf")
        for row in rows:
            self.assertTrue(row["roundtrip_ok"])
            self.assertGreaterEqual(row["val_bytes_per_token"], previous)
            self.assertLessEqual(row["val_tokens"], previous_tokens)
            previous = row["val_bytes_per_token"]
            previous_tokens = row["val_tokens"]
            self.assertGreaterEqual(row["unseen_chunk_token_fraction"], 0.0)
            self.assertLessEqual(row["unseen_chunk_token_fraction"], 1.0)
            self.assertEqual(row["val_tokens"], len(self.tokenizer.snapshot(row["merges"]).encode(SMALL_VAL)))
            self.assertAlmostEqual(
                row["val_bytes_per_token"],
                len(SMALL_VAL.encode("utf-8")) / row["val_tokens"],
                places=9,
            )

    def test_grid_language_columns(self):
        rows = exp.evaluate_vocab_grid(self.tokenizer, SMALL_TRAIN, SMALL_VAL, (0, 12))
        for row in rows:
            self.assertEqual(row["ko_words"], 6)
            self.assertEqual(row["en_words"], 14)
            self.assertIsNotNone(row["ko_tokens_per_char"])
            self.assertIsNotNone(row["en_tokens_per_char"])
            self.assertGreaterEqual(row["ko_tokens_per_char"], row["en_tokens_per_char"])

    def test_grid_rejects_empty_text(self):
        with self.assertRaises(ValueError):
            exp.evaluate_vocab_grid(self.tokenizer, "", SMALL_VAL, (0,))
        with self.assertRaises(ValueError):
            exp.evaluate_vocab_grid(self.tokenizer, SMALL_TRAIN, "", (0,))

    def test_baseline_experiment(self):
        result = exp.run_baseline_experiment(SMALL_TRAIN, SMALL_VAL, self.tokenizer)
        self.assertEqual(set(result), {"byte_level", "char_level", "word_level", "bpe"})
        self.assertEqual(result["byte_level"]["val_tokens"], len(SMALL_VAL.encode("utf-8")))
        self.assertEqual(result["byte_level"]["oov_token_rate"], 0.0)
        self.assertEqual(result["char_level"]["val_tokens_per_char"], 1.0)
        self.assertEqual(result["char_level"]["num_chars"] + 1, result["char_level"]["vocab_size"])
        self.assertEqual(result["bpe"]["oov_token_rate"], 0.0)
        self.assertTrue(result["bpe"]["roundtrip_ok"])
        self.assertEqual(result["bpe"]["merges"], 12)
        self.assertEqual(result["bpe"]["val_tokens"], len(self.tokenizer.encode(SMALL_VAL)))
        for key in ("oov_token_rate", "korean_word_oov_rate", "english_word_oov_rate"):
            value = result["word_level"][key]
            self.assertGreaterEqual(value, 0.0)
            self.assertLessEqual(value, 1.0)
        self.assertGreater(result["word_level"]["oov_token_rate"], result["char_level"]["oov_token_rate"])

    def test_baseline_char_oov_detects_unseen_characters(self):
        result = exp.run_baseline_experiment("abc", "abz", bpe_mod.BPETokenizer())
        self.assertEqual(result["char_level"]["oov_tokens"], 1)
        self.assertEqual(result["char_level"]["oov_types"], 1)
        self.assertFalse(result["char_level"]["roundtrip_ok"])


class TestMergeDynamics(unittest.TestCase):
    def setUp(self):
        self.tokenizer, self.history = bpe_mod.train_bpe(SMALL_TRAIN, 12)

    def test_structure_and_consistency(self):
        dynamics = exp.run_merge_dynamics_experiment(
            self.tokenizer, self.history, milestones=(1, 5, 12, 99)
        )
        self.assertEqual([item["step"] for item in dynamics["milestones"]], [1, 5, 12])
        self.assertEqual(len(dynamics["first_merges"]), 12)
        self.assertEqual(dynamics["token_counts"], self.history.token_counts)
        self.assertEqual(dynamics["merge_counts"], self.history.merge_counts)
        self.assertEqual(dynamics["vocab_sizes"], self.history.vocab_sizes)
        self.assertEqual(dynamics["num_pretokens"], self.history.num_pretokens)
        self.assertEqual(sum(dynamics["category_overall"].values()), 12)
        self.assertEqual(
            sum(item["num_merges"] for item in dynamics["category_ranges"]), 12
        )
        for item in dynamics["category_ranges"]:
            self.assertEqual(sum(item["counts"].values()), item["num_merges"])
        for record in dynamics["milestones"]:
            self.assertEqual(record["token_id"], 255 + record["step"])
            self.assertEqual(record["pair"], list(self.history.merges[record["step"] - 1]))
            self.assertEqual(record["count"], self.history.merge_counts[record["step"] - 1])
            self.assertEqual(record["byte_length"], len(self.tokenizer.vocab[record["token_id"]]))
            self.assertEqual(record["repr"], bpe_mod.render_bytes(self.tokenizer.vocab[record["token_id"]]))

    def test_longest_tokens_sorted_by_byte_length(self):
        dynamics = exp.run_merge_dynamics_experiment(self.tokenizer, self.history, milestones=(1,))
        longest = dynamics["longest_tokens"]
        self.assertLessEqual(len(longest), exp.LONGEST_TOKEN_COUNT)
        lengths = [item["byte_length"] for item in longest]
        self.assertEqual(lengths, sorted(lengths, reverse=True))
        for item in longest:
            self.assertEqual(
                item["byte_length"], len(self.tokenizer.vocab[item["token_id"]])
            )

    def test_tokenize_examples(self):
        sentences = ({"label": "ko", "text": "토큰 토크나이저"}, {"label": "en", "text": "token token"})
        examples = exp.tokenize_examples(self.tokenizer, budgets=(0, 4, 12), sentences=sentences)
        self.assertEqual(len(examples), 2)
        for example in examples:
            snapshots = example["snapshots"]
            self.assertEqual([item["merges"] for item in snapshots], [0, 4, 12])
            counts = [item["token_count"] for item in snapshots]
            self.assertEqual(counts, sorted(counts, reverse=True))
            for item in snapshots:
                self.assertTrue(item["roundtrip_ok"])
                self.assertEqual(item["token_count"], len(item["pieces_repr"]))
                self.assertEqual(item["token_count"], len(item["pieces_text"]))
                self.assertEqual(item["vocab_size"], 256 + item["merges"])
            self.assertEqual(example["bytes"], len(example["text"].encode("utf-8")))
            self.assertEqual(example["chars"], len(example["text"]))

    def test_tokenize_examples_out_of_range(self):
        with self.assertRaises(ValueError):
            exp.tokenize_examples(self.tokenizer, budgets=(-1,))
        with self.assertRaises(ValueError):
            exp.tokenize_examples(self.tokenizer, budgets=(13,))


class TestUsageExperiment(unittest.TestCase):
    def setUp(self):
        self.tokenizer, _ = bpe_mod.train_bpe(SMALL_TRAIN, 12)

    def test_usage_structure(self):
        usage = exp.run_usage_experiment(self.tokenizer, SMALL_TRAIN, SMALL_VAL)
        self.assertTrue(usage["roundtrip_ok"])
        self.assertEqual(usage["vocab_size"], 268)
        self.assertEqual(usage["merges"], 12)
        self.assertLessEqual(usage["unique_tokens_used"], usage["vocab_size"])
        self.assertAlmostEqual(
            usage["used_vocab_fraction"], usage["unique_tokens_used"] / 268, places=9
        )
        val_ids = self.tokenizer.encode(SMALL_VAL)
        self.assertEqual(usage["val_tokens"], len(val_ids))
        self.assertEqual(sum(usage["vocab_length_histogram"]), 268)
        self.assertEqual(sum(usage["usage_length_histogram"]), len(val_ids))
        self.assertLessEqual(len(usage["rank_frequency"]), exp.RANK_CURVE_POINTS)
        self.assertLessEqual(len(usage["top_tokens"]), exp.TOP_TOKEN_COUNT)
        self.assertEqual(usage["top_tokens"][0]["count"], usage["rank_frequency"][0])
        for item in usage["top_tokens"]:
            self.assertGreaterEqual(item["byte_length"], 1)
            self.assertGreaterEqual(item["share"], 0.0)
            self.assertLessEqual(item["share"], 1.0)
            self.assertEqual(item["repr"], self.tokenizer.render_token(item["token_id"]))

    def test_coverage_is_monotonic_and_reaches_one(self):
        usage = exp.run_usage_experiment(self.tokenizer, SMALL_TRAIN, SMALL_VAL)
        coverage = [item["coverage"] for item in usage["coverage"]]
        self.assertEqual(coverage, sorted(coverage))
        self.assertAlmostEqual(coverage[-1], 1.0, places=9)
        for item in usage["coverage"]:
            self.assertLessEqual(item["covered_tokens"], usage["val_tokens"])
            self.assertLessEqual(item["k_effective"], item["k"])

    def test_chunk_and_word_stats(self):
        usage = exp.run_usage_experiment(self.tokenizer, SMALL_TRAIN, SMALL_VAL)
        chunks = usage["chunk_stats"]
        self.assertEqual(
            chunks["seen"]["occurrences"] + chunks["unseen"]["occurrences"],
            len(bpe_mod.pretokenize(SMALL_VAL)),
        )
        self.assertEqual(chunks["seen"]["tokens"] + chunks["unseen"]["tokens"], usage["val_tokens"])
        words = usage["word_stats"]
        self.assertEqual(
            words["ko_seen"]["words"] + words["ko_unseen"]["words"],
            len(exp.extract_language_words(SMALL_VAL, "ko")),
        )
        self.assertEqual(
            words["en_seen"]["words"] + words["en_unseen"]["words"],
            len(exp.extract_language_words(SMALL_VAL, "en")),
        )
        for language in ("ko", "en"):
            total_share = (
                words[f"{language}_seen"]["share_of_language_tokens"]
                + words[f"{language}_unseen"]["share_of_language_tokens"]
            )
            self.assertAlmostEqual(total_share, 1.0, places=9)

    def test_determinism_check(self):
        self.assertTrue(exp.check_determinism(SMALL_TRAIN, 10))


class TestSavingAndFormatting(unittest.TestCase):
    def test_save_results_roundtrip(self):
        payload = {
            "day": 8,
            "value": 1.23456789,
            "small": 3.743e-5,
            "nan": float("nan"),
            "text": "토큰",
            "nested": [{"a": 0.5}],
        }
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "results", "out.json")
            saved = exp.save_results(payload, path)
            self.assertEqual(saved, path)
            with open(path, encoding="utf-8") as fh:
                raw = fh.read()
                loaded = json.loads(raw)
            self.assertIn("토큰", raw)  # ensure_ascii=False
            self.assertEqual(loaded["day"], 8)
            self.assertAlmostEqual(loaded["value"], 1.23457, places=6)
            self.assertAlmostEqual(loaded["small"], 3.743e-5, places=10)
            self.assertIsNone(loaded["nan"])
            self.assertEqual(loaded["text"], "토큰")
            self.assertEqual(loaded["nested"], [{"a": 0.5}])

    def test_format_vocab_table(self):
        row = {
            "merges": 100,
            "vocab_size": 356,
            "val_bytes_per_token": 1.4451,
            "train_bytes_per_token": 1.4512,
            "val_tokens_per_char": 1.082,
            "ko_tokens_per_char": 2.004,
            "en_tokens_per_char": 0.954,
            "unseen_chunk_token_fraction": 0.218,
        }
        table = exp.format_vocab_table([row])
        lines = table.split("\n")
        self.assertEqual(len(lines), 3)
        self.assertIn("| 100 | 356 | 1.445 | 1.451 | 1.082 | 2.004 | 0.954 | 0.218 |", lines[2])

    def test_constants_are_consistent(self):
        self.assertEqual(exp.BASE_VOCAB_SIZE, 256)
        self.assertEqual(exp.MERGE_GRID[-1], exp.MAX_MERGES)
        self.assertEqual(exp.MILESTONES[-1], exp.MAX_MERGES)
        self.assertEqual(exp.EXAMPLE_MERGE_BUDGETS[-1], exp.MAX_MERGES)
        self.assertEqual(set(exp.MERGE_CATEGORY_LABELS), set(exp.MERGE_CATEGORIES))


if __name__ == "__main__":
    unittest.main()
