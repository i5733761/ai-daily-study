"""Day 08 - 기준선 토크나이저(문자 수준·단어 수준) 단위 테스트.

    python3 -m pytest day08 -q
    python3 -m unittest discover -s day08 -t . -v
"""

from __future__ import annotations

import unittest

try:
    from . import baselines as base
except ImportError:
    import baselines as base  # type: ignore[no-redef]


class TestWordSplitting(unittest.TestCase):
    def test_splits_letters_digits_symbols(self):
        self.assertEqual(
            base.tokenize_words("안녕 세상 hello world 123!"),
            ["안녕", "세상", "hello", "world", "123", "!"],
        )

    def test_punctuation_and_underscore_grouped(self):
        self.assertEqual(
            base.tokenize_words("a_b **c** (d)"),
            ["a", "_", "b", "**", "c", "**", "(", "d", ")"],
        )
        self.assertEqual(
            base.tokenize_words("snake_case __init__"),
            ["snake", "_", "case", "__", "init", "__"],
        )

    def test_concatenation_ignoring_whitespace_is_preserved(self):
        text = "Day 08: 바이트 레벨 BPE — `붙여넣기` (test_1)!"
        self.assertEqual("".join(base.tokenize_words(text)), "".join(text.split()))

    def test_empty_and_whitespace(self):
        self.assertEqual(base.tokenize_words(""), [])
        self.assertEqual(base.tokenize_words(" \n\t "), [])

    def test_type_error(self):
        with self.assertRaises(TypeError):
            base.tokenize_words(123)  # type: ignore[arg-type]


class TestCharTokenizer(unittest.TestCase):
    def test_fit_builds_sorted_vocab_with_unk(self):
        tokenizer = base.CharTokenizer.fit("cab")
        self.assertEqual(tokenizer.vocab_size, 4)  # <unk> + a, b, c
        self.assertEqual(tokenizer.unk_id, 0)
        self.assertEqual(tokenizer.id_to_char[0], "<unk>")
        self.assertEqual(tokenizer.char_to_id, {"a": 1, "b": 2, "c": 3})

    def test_encode_decode_roundtrip(self):
        tokenizer = base.CharTokenizer.fit("안녕 hello")
        text = "안녕 hello"
        ids = tokenizer.encode(text)
        self.assertEqual(len(ids), len(text))
        self.assertEqual(tokenizer.decode(ids), text)

    def test_encode_maps_unseen_to_unk_and_oov_counts(self):
        tokenizer = base.CharTokenizer.fit("abc")
        ids = tokenizer.encode("axb")
        self.assertEqual(ids, [1, 0, 2])
        self.assertEqual(tokenizer.oov_counts("axb"), (1, 3))
        self.assertEqual(tokenizer.oov_counts(""), (0, 0))
        self.assertEqual(tokenizer.decode(ids), "a<unk>b")

    def test_empty_fit(self):
        tokenizer = base.CharTokenizer.fit("")
        self.assertEqual(tokenizer.vocab_size, 1)
        self.assertEqual(tokenizer.encode("x"), [0])

    def test_invalid_arguments(self):
        with self.assertRaises(ValueError):
            base.CharTokenizer(["ab"])
        with self.assertRaises(TypeError):
            base.CharTokenizer.fit(123)  # type: ignore[arg-type]
        tokenizer = base.CharTokenizer.fit("abc")
        with self.assertRaises(ValueError):
            tokenizer.decode([99])
        with self.assertRaises(TypeError):
            tokenizer.encode(None)  # type: ignore[arg-type]

    def test_duplicates_in_input_are_removed(self):
        tokenizer = base.CharTokenizer(["b", "a", "b"])
        self.assertEqual(tokenizer.vocab_size, 3)


class TestWordTokenizer(unittest.TestCase):
    def test_fit_encodes_known_words_and_unk(self):
        tokenizer = base.WordTokenizer.fit("hello world hello")
        self.assertEqual(tokenizer.vocab_size, 3)  # <unk> + hello, world
        self.assertEqual(tokenizer.encode("hello brave world"), [1, 0, 2])
        self.assertEqual(tokenizer.decode([1, 0, 2]), "hello <unk> world")

    def test_oov_counts_and_type_counts(self):
        tokenizer = base.WordTokenizer.fit("hello world hello")
        self.assertEqual(tokenizer.oov_counts("hello brave world brave"), (2, 4))
        self.assertEqual(tokenizer.oov_type_counts("hello brave world brave"), (1, 3))
        self.assertEqual(tokenizer.oov_counts(""), (0, 0))
        self.assertEqual(tokenizer.oov_type_counts(""), (0, 0))

    def test_empty_fit(self):
        tokenizer = base.WordTokenizer.fit("")
        self.assertEqual(tokenizer.vocab_size, 1)
        self.assertEqual(tokenizer.encode("anything"), [0])

    def test_invalid_arguments(self):
        with self.assertRaises(ValueError):
            base.WordTokenizer(["has space"])
        with self.assertRaises(ValueError):
            base.WordTokenizer([""])
        with self.assertRaises(TypeError):
            base.WordTokenizer.fit(123)  # type: ignore[arg-type]
        tokenizer = base.WordTokenizer.fit("abc")
        with self.assertRaises(ValueError):
            tokenizer.decode([99])

    def test_duplicates_removed(self):
        tokenizer = base.WordTokenizer(["b", "a", "b"])
        self.assertEqual(tokenizer.vocab_size, 3)

    def test_token_frequency_helper(self):
        counts = base.token_frequency(["a", "b", "a"])
        self.assertEqual(counts["a"], 2)
        self.assertEqual(counts["b"], 1)


if __name__ == "__main__":
    unittest.main()
