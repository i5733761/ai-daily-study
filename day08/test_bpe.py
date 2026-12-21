"""Day 08 - 바이트 레벨 BPE 토크나이저 단위 테스트.

unittest와 pytest 어느 쪽으로도 실행된다.

    python3 -m pytest day08 -q
    python3 -m unittest discover -s day08 -t . -v

검증하는 것
    1) 사전 토큰화: 조각을 이어 붙이면 원문과 같다(한글·영어·기호·공백·축약형)
    2) 바이트-유니코드 표: 256개 전단사, 역방향 일치, 표시 문자열(Ġ, Ċ)
    3) 학습: 작은 예제의 머지 순서·빈도·토큰 수 궤적, 동점 사전순 규칙, min_frequency
    4) 인코딩/디코딩: 한글·이모지·혼합 텍스트 왕복 일치, 빈 문자열, 캐시 독립성
    5) 스냅샷: 앞 m개 머지만 쓰는 토크나이저(경계·예외 포함)
    6) 어휘/토큰 조회 예외, 머지 검증 예외, 결정적 재현, 기록 일관성
"""

from __future__ import annotations

import unittest
from collections import Counter

try:  # 패키지로 import 될 때
    from . import bpe
except ImportError:  # 폴더 안에서 단독 실행될 때
    import bpe  # type: ignore[no-redef]


class TestPretokenize(unittest.TestCase):
    def test_concatenation_preserves_text(self):
        samples = [
            "",
            "hello world",
            "it's 12 apples, 안녕하세요!",
            "Day 08 — 바이트 `BPE`\n\n| 표 | 값 |\n",
            "  leading and trailing   spaces  ",
            "emoji 😀 and symbols <- += ()[]{}",
            "snake_case_name _under_score_ 3.14e-5",
            "don't can't we're I've I'm they'll they'd",
        ]
        for text in samples:
            chunks = bpe.pretokenize(text)
            self.assertEqual("".join(chunks), text, msg=repr(text))

    def test_leading_space_attaches_to_word(self):
        self.assertEqual(bpe.pretokenize("hello world"), ["hello", " world"])
        self.assertEqual(bpe.pretokenize("the quick"), ["the", " quick"])

    def test_korean_words_are_single_chunks(self):
        chunks = bpe.pretokenize("안녕하세요 세상")
        self.assertEqual(chunks, ["안녕하세요", " 세상"])

    def test_contractions_and_numbers(self):
        chunks = bpe.pretokenize("it's 12 apples")
        self.assertIn("'s", chunks)
        self.assertIn(" 12", chunks)
        self.assertEqual(chunks, ["it", "'s", " 12", " apples"])

    def test_punctuation_and_underscore_grouped(self):
        chunks = bpe.pretokenize("a**b __c__")
        self.assertIn("**", chunks)
        self.assertIn(" __", chunks)
        self.assertEqual("".join(chunks), "a**b __c__")

    def test_type_error_on_non_string(self):
        with self.assertRaises(TypeError):
            bpe.pretokenize(123)  # type: ignore[arg-type]


class TestByteUnicodeMap(unittest.TestCase):
    def test_bijection_of_256_bytes(self):
        forward = bpe.bytes_to_unicode()
        backward = bpe.unicode_to_bytes()
        self.assertEqual(len(forward), 256)
        self.assertEqual(len(set(forward.values())), 256)
        self.assertEqual(len(set(forward)), 256)
        for byte in range(256):
            self.assertEqual(backward[forward[byte]], byte)

    def test_printable_ascii_maps_to_itself(self):
        forward = bpe.bytes_to_unicode()
        self.assertEqual(forward[ord("A")], "A")
        self.assertEqual(forward[ord("!")], "!")
        self.assertEqual(forward[ord("~")], "~")

    def test_space_and_newline_are_visible(self):
        forward = bpe.bytes_to_unicode()
        self.assertEqual(forward[32], "Ġ")
        self.assertEqual(forward[10], "Ċ")

    def test_render_bytes(self):
        self.assertEqual(bpe.render_bytes(b" hello\n"), "ĠhelloĊ")
        self.assertEqual(bpe.render_bytes(b""), "")
        self.assertEqual(len(bpe.render_bytes(bytes(range(256)))), 256)

    def test_returned_tables_are_copies(self):
        first = bpe.bytes_to_unicode()
        first[32] = "X"
        self.assertEqual(bpe.bytes_to_unicode()[32], "Ġ")
        second = bpe.unicode_to_bytes()
        second["Ġ"] = 0
        self.assertEqual(bpe.unicode_to_bytes()["Ġ"], 32)


class TestTraining(unittest.TestCase):
    def test_classic_merge_sequence(self):
        tokenizer, history = bpe.train_bpe("aaabdaaabac", 5)
        self.assertEqual(history.merges, [(97, 97), (97, 98), (256, 257)])
        self.assertEqual(history.merge_counts, [4, 2, 2])
        self.assertEqual(history.token_counts, [11, 9, 7, 5])
        self.assertEqual(history.vocab_sizes, [256, 257, 258, 259])
        self.assertEqual(tokenizer.num_merges, 3)
        self.assertTrue(history.stopped_early)
        self.assertEqual(tokenizer.vocab_size, 259)
        self.assertEqual(tokenizer.vocab[256], b"aa")
        self.assertEqual(tokenizer.vocab[257], b"ab")
        self.assertEqual(tokenizer.vocab[258], b"aaab")

    def test_word_frequencies_weight_pair_counts(self):
        tokenizer, history = bpe.train_bpe("ab ab ab cab", 5)
        self.assertEqual(history.merges, [(97, 98), (32, 256)])
        self.assertEqual(history.merge_counts, [4, 2])
        self.assertEqual(history.token_counts, [12, 8, 6])
        self.assertEqual(tokenizer.vocab[256], b"ab")
        self.assertEqual(tokenizer.vocab[257], b" ab")
        self.assertTrue(history.stopped_early)

    def test_tie_break_chooses_lexicographically_smallest_pair(self):
        _, history = bpe.train_bpe("ab ac", 1, min_frequency=1)
        self.assertEqual(history.merges[0], (32, 97))  # ' a' vs 'ab', ' ac'의 ' a'가 같은 빈도 1
        _, history2 = bpe.train_bpe("ab ac", 3, min_frequency=1)
        self.assertEqual(history2.merges, [(32, 97), (97, 98), (256, 99)])
        self.assertFalse(history2.stopped_early)

    def test_min_frequency_stops_early(self):
        tokenizer, history = bpe.train_bpe("abcd", 10, min_frequency=2)
        self.assertEqual(history.merges, [])
        self.assertEqual(tokenizer.vocab_size, 256)
        self.assertTrue(history.stopped_early)
        tokenizer1, history1 = bpe.train_bpe("abcd", 10, min_frequency=1)
        self.assertEqual(history1.merges, [(97, 98), (99, 100), (256, 257)])
        self.assertEqual(tokenizer1.vocab_size, 259)
        self.assertTrue(history1.stopped_early)

    def test_stopped_early_false_when_exact_request_met(self):
        _, history = bpe.train_bpe("banana bandana banana", 4)
        self.assertEqual(len(history.merges), 4)
        self.assertFalse(history.stopped_early)
        _, history_more = bpe.train_bpe("banana bandana banana", 20)
        self.assertEqual(len(history_more.merges), 4)
        self.assertTrue(history_more.stopped_early)

    def test_zero_merges_is_byte_tokenizer(self):
        tokenizer, history = bpe.train_bpe("hello hello", 0)
        self.assertEqual(tokenizer.num_merges, 0)
        self.assertEqual(tokenizer.vocab_size, 256)
        self.assertEqual(history.token_counts, [len("hello hello".encode("utf-8"))])
        self.assertEqual(history.merges, [])
        self.assertEqual(tokenizer.encode("hi"), [104, 105])
        self.assertFalse(history.stopped_early)

    def test_empty_and_whitespace_text(self):
        tokenizer, history = bpe.train_bpe("", 5)
        self.assertEqual(history.merges, [])
        self.assertEqual(history.token_counts, [0])
        self.assertEqual(history.num_pretokens, 0)
        self.assertTrue(history.stopped_early)
        self.assertEqual(tokenizer.encode(""), [])
        self.assertEqual(tokenizer.decode([]), "")

        _, ws_history = bpe.train_bpe("  \n ", 5)
        self.assertEqual(ws_history.merges, [])
        self.assertEqual(ws_history.token_counts, [4])

    def test_history_token_counts_match_encoding(self):
        text = "안녕 세상 hello hello world 안녕 world"
        tokenizer, history = bpe.train_bpe(text, 12)
        chunks = Counter(bpe.pretokenize(text))
        for merges, recorded in enumerate(history.token_counts):
            snapshot = tokenizer.snapshot(merges)
            actual = sum(len(snapshot.encode_chunk(chunk)) * freq for chunk, freq in chunks.items())
            self.assertEqual(recorded, actual)
        self.assertEqual(history.num_pretokens, sum(chunks.values()))
        self.assertEqual(history.num_unique_pretokens, len(chunks))

    def test_merge_counts_match_naive_recount(self):
        # 증분 카운터(_MergeState)가 매 머지의 쌍 빈도를 순진한 재계산과 같게 내는지
        text = "banana bandana banana 안녕 안녕하세요 세상 hello hello world"
        _, history = bpe.train_bpe(text, 25)
        words: dict[tuple[int, ...], int] = {
            tuple(chunk.encode("utf-8")): freq
            for chunk, freq in Counter(bpe.pretokenize(text)).items()
        }
        naive_counts = []
        for index, (a, b) in enumerate(history.merges):
            counts: Counter[tuple[int, int]] = Counter()
            for word, freq in words.items():
                for pair in zip(word, word[1:]):
                    counts[pair] += freq
            naive_counts.append(counts[(a, b)])
            new_id = 256 + index
            next_words: dict[tuple[int, ...], int] = {}
            for word, freq in words.items():
                merged: list[int] = []
                i = 0
                while i < len(word):
                    if i + 1 < len(word) and word[i] == a and word[i + 1] == b:
                        merged.append(new_id)
                        i += 2
                    else:
                        merged.append(word[i])
                        i += 1
                key = tuple(merged)
                next_words[key] = next_words.get(key, 0) + freq
            words = next_words
        self.assertEqual(naive_counts, history.merge_counts)
        self.assertGreater(len(naive_counts), 0)

    def test_each_merge_token_is_concatenation_of_pair(self):
        text = "the quick brown fox jumps over the lazy dog the quick fox"
        tokenizer, history = bpe.train_bpe(text, 25)
        for index, (a, b) in enumerate(history.merges):
            token_id = 256 + index
            self.assertEqual(tokenizer.vocab[token_id], tokenizer.vocab[a] + tokenizer.vocab[b])

    def test_vocab_sizes_and_merge_counts_lengths(self):
        _, history = bpe.train_bpe("banana bandana", 30)
        count = len(history.merges)
        self.assertEqual(len(history.merge_counts), count)
        self.assertEqual(len(history.token_counts), count + 1)
        self.assertEqual(len(history.vocab_sizes), count + 1)
        self.assertEqual(history.vocab_sizes[0], 256)
        self.assertEqual(history.vocab_sizes[-1], 256 + count)
        for earlier, later in zip(history.token_counts, history.token_counts[1:]):
            self.assertLessEqual(later, earlier)
        for earlier, later in zip(history.merge_counts, history.merge_counts[1:]):
            self.assertGreaterEqual(earlier, later)

    def test_training_is_deterministic(self):
        text = "BPE 토크나이저 테스트 문장입니다. BPE tokenizer test sentence."
        first, history1 = bpe.train_bpe(text, 40)
        second, history2 = bpe.train_bpe(text, 40)
        self.assertEqual(first.merges, second.merges)
        self.assertEqual(history1.merge_counts, history2.merge_counts)
        self.assertEqual(history1.token_counts, history2.token_counts)

    def test_invalid_training_arguments(self):
        with self.assertRaises(TypeError):
            bpe.train_bpe(123, 5)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            bpe.train_bpe("abc", -1)
        with self.assertRaises(ValueError):
            bpe.train_bpe("abc", True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            bpe.train_bpe("abc", 1.5)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            bpe.train_bpe("abc", 5, min_frequency=0)
        with self.assertRaises(ValueError):
            bpe.train_bpe("abc", 5, min_frequency=True)


class TestTokenizer(unittest.TestCase):
    def setUp(self):
        self.text = (
            "Byte-level BPE는 한글도 바이트에서 시작합니다. "
            "Byte-level BPE starts from bytes. 안녕하세요 BPE!"
        )
        self.tokenizer, self.history = bpe.train_bpe(self.text, 30)

    def test_roundtrip_mixed_text(self):
        self.assertEqual(self.tokenizer.decode(self.tokenizer.encode(self.text)), self.text)

    def test_roundtrip_new_text_with_unseen_characters(self):
        fresh = "처음 보는 문자 𠀀é café 🚀 — new unseen symbols!"
        ids = self.tokenizer.encode(fresh)
        self.assertTrue(ids)
        self.assertEqual(self.tokenizer.decode(ids), fresh)
        self.assertNotIn(0, ids)  # 바이트라서 미등록 토큰이 없다

    def test_byte_base_ids_for_korean_and_emoji(self):
        bare = bpe.BPETokenizer()
        self.assertEqual(bare.encode("한"), [237, 149, 156])
        self.assertEqual(bare.encode("😀"), [240, 159, 152, 128])
        self.assertEqual(bare.decode(bare.encode("한😀")), "한😀")
        self.assertEqual(bare.decode(bare.encode("")), "")
        self.assertEqual(bare.encode(""), [])

    def test_token_ids_within_vocab_and_decode_roundtrip(self):
        ids = self.tokenizer.encode(self.text)
        for token_id in ids:
            self.assertGreaterEqual(token_id, 0)
            self.assertLess(token_id, self.tokenizer.vocab_size)
            self.assertIn(token_id, self.tokenizer)
        self.assertEqual(self.tokenizer.decode(ids), self.text)
        self.assertGreater(max(ids), 255)

    def test_encode_returns_independent_lists(self):
        first = self.tokenizer.encode("BPE 테스트")
        first.append(999999)
        first[0] = -1
        second = self.tokenizer.encode("BPE 테스트")
        self.assertNotIn(999999, second)
        self.assertTrue(all(token_id >= 0 for token_id in second))

    def test_encode_chunk_matches_encode(self):
        chunk = " 바이트"
        ids = self.tokenizer.encode_chunk(chunk)
        self.assertEqual(ids, self.tokenizer.encode(chunk))
        self.assertEqual(self.tokenizer.decode(ids), chunk)

    def test_snapshot_prefix_property(self):
        small = self.tokenizer.snapshot(5)
        self.assertEqual(small.num_merges, 5)
        self.assertEqual(small.vocab_size, 261)
        self.assertEqual(small.merges, self.tokenizer.merges[:5])
        self.assertEqual(small.encode("Byte-level BPE").__len__() > 0, True)
        # 같은 조각이라도 머지 수가 다르면 토큰 수가 다를 수 있다
        snap_ids = small.encode(self.text)
        full_ids = self.tokenizer.encode(self.text)
        self.assertGreaterEqual(len(snap_ids), len(full_ids))
        self.assertEqual(small.decode(snap_ids), self.text)

    def test_snapshot_zero_and_full(self):
        zero = self.tokenizer.snapshot(0)
        self.assertEqual(zero.encode("BPE"), list(b"BPE"))
        full = self.tokenizer.snapshot(self.tokenizer.num_merges)
        self.assertEqual(full.merges, self.tokenizer.merges)
        self.assertEqual(full.encode(self.text), self.tokenizer.encode(self.text))

    def test_snapshot_isolation_of_cache(self):
        full, _ = bpe.train_bpe("the quick the quick", 8)
        small = full.snapshot(3)
        self.assertNotEqual(full.encode("the"), small.encode("the"))
        self.assertEqual(full.decode(full.encode("the")), "the")
        self.assertEqual(small.decode(small.encode("the")), "the")
        self.assertEqual(small.vocab_size, 259)

    def test_snapshot_invalid_arguments(self):
        with self.assertRaises(ValueError):
            self.tokenizer.snapshot(-1)
        with self.assertRaises(ValueError):
            self.tokenizer.snapshot(self.tokenizer.num_merges + 1)
        with self.assertRaises(TypeError):
            self.tokenizer.snapshot(True)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            self.tokenizer.snapshot(1.5)  # type: ignore[arg-type]

    def test_token_accessors(self):
        token_id = 256
        data = self.tokenizer.token_bytes(token_id)
        self.assertIsInstance(data, bytes)
        self.assertEqual(self.tokenizer.render_token(token_id), bpe.render_bytes(data))
        self.assertEqual(self.tokenizer.tokenize_to_pieces("BPE"), [
            self.tokenizer.render_token(token_id) for token_id in self.tokenizer.encode("BPE")
        ])
        with self.assertRaises(ValueError):
            self.tokenizer.token_bytes(10**9)
        with self.assertRaises(ValueError):
            self.tokenizer.render_token(-1)

    def test_decode_errors(self):
        with self.assertRaises(ValueError):
            self.tokenizer.decode([10**9])
        with self.assertRaises(ValueError):
            self.tokenizer.decode([True])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            self.tokenizer.decode(["256"])  # type: ignore[list-item]
        # 부분 바이트 토큰(깨진 UTF-8)은 errors='replace'로 읽힌다
        partial = [byte for byte in "한".encode("utf-8")[:2]]
        self.assertIn("\ufffd", self.tokenizer.decode(partial))

    def test_encode_type_errors(self):
        with self.assertRaises(TypeError):
            self.tokenizer.encode(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            self.tokenizer.encode_chunk(b"bytes")  # type: ignore[arg-type]

    def test_len_and_contains(self):
        self.assertEqual(len(self.tokenizer), self.tokenizer.vocab_size)
        self.assertIn(0, self.tokenizer)
        self.assertIn(255, self.tokenizer)
        self.assertNotIn(self.tokenizer.vocab_size, self.tokenizer)
        self.assertNotIn("0", self.tokenizer)

    def test_invalid_tokenizer_construction(self):
        with self.assertRaises(ValueError):
            bpe.BPETokenizer([(300, 1)])  # 아직 없는 토큰 참조
        with self.assertRaises(ValueError):
            bpe.BPETokenizer([(97, 98), (256, 300)])
        with self.assertRaises(ValueError):
            bpe.BPETokenizer([(97,)])  # type: ignore[arg-type]
        empty = bpe.BPETokenizer()
        self.assertEqual(empty.vocab_size, 256)
        self.assertEqual(empty.num_merges, 0)


if __name__ == "__main__":
    unittest.main()
