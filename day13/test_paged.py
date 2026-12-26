"""Day 13 - 블록 할당자 · 블록 테이블(COW) · Paged 어텐션 · MiniGPT 등가성 테스트.

    python3 -m pytest day13 -q
    python3 -m unittest discover -s day13 -t . -v
"""

from __future__ import annotations

import math
import random
import unittest

from day07.decoder import KVCache, MiniGPT

try:  # 패키지로 import 될 때
    from . import paged as pg
except ImportError:  # 폴더 안에서 단독 실행될 때
    import paged as pg  # type: ignore[no-redef]


def _tiny_model() -> MiniGPT:
    return MiniGPT(vocab_size=8, d_model=8, num_heads=2, d_ff=16, depth=2, seed=7)


class TestBlockAllocator(unittest.TestCase):
    def test_initial_state(self):
        alloc = pg.BlockAllocator(4, 3)
        self.assertEqual(alloc.used_blocks, 0)
        self.assertEqual(alloc.free_blocks, 4)
        self.assertEqual(alloc.shared_blocks, 0)
        self.assertEqual(alloc.capacity_slots(), 12)
        self.assertEqual(alloc.allocated_slots(), 0)
        self.assertEqual(alloc.ref_count, [0, 0, 0, 0])
        self.assertTrue(alloc.can_allocate(4))
        self.assertFalse(alloc.can_allocate(5))

    def test_validation(self):
        for bad in (0, -1, 1.5, True, "4"):
            with self.assertRaises(pg.PagedError):
                pg.BlockAllocator(bad, 4)  # type: ignore[arg-type]
            with self.assertRaises(pg.PagedError):
                pg.BlockAllocator(4, bad)  # type: ignore[arg-type]
        with self.assertRaises(pg.PagedError):
            pg.BlockAllocator(4, 4).can_allocate(-1)

    def test_allocate_is_fifo_and_sets_ref(self):
        alloc = pg.BlockAllocator(3, 2)
        self.assertEqual([alloc.allocate(), alloc.allocate(), alloc.allocate()], [0, 1, 2])
        self.assertEqual(alloc.ref_count, [1, 1, 1])
        self.assertEqual(alloc.used_blocks, 3)
        self.assertFalse(alloc.can_allocate())
        with self.assertRaises(pg.OutOfBlocksError):
            alloc.allocate()

    def test_free_returns_block_to_back_and_reuses(self):
        alloc = pg.BlockAllocator(3, 2)
        b0, b1, b2 = alloc.allocate(), alloc.allocate(), alloc.allocate()
        self.assertEqual(alloc.free(b1), 0)
        self.assertEqual(alloc.free_blocks, 1)
        self.assertEqual(alloc.ref_count[b1], 0)
        self.assertEqual(alloc.allocate(), b1)  # 빈 목록은 FIFO: 남은 1, 2 다음에 반납한 1
        alloc.free(b0)
        alloc.free(b2)
        alloc.free(b1)
        self.assertEqual(alloc.used_blocks, 0)
        self.assertEqual(alloc.allocate(), 0)
        self.assertEqual(alloc.allocate(), 2)
        self.assertEqual(alloc.allocate(), 1)

    def test_retain_and_free_reference_counting(self):
        alloc = pg.BlockAllocator(2, 4)
        b = alloc.allocate()
        self.assertEqual(alloc.retain(b), 2)
        self.assertEqual(alloc.retain(b), 3)
        self.assertEqual(alloc.shared_blocks, 1)
        self.assertEqual(alloc.free(b), 2)
        self.assertEqual(alloc.free(b), 1)
        self.assertEqual(alloc.used_blocks, 1)  # 아직 참조 1
        self.assertEqual(alloc.allocated_slots(), 4)
        self.assertEqual(alloc.free(b), 0)
        self.assertEqual(alloc.used_blocks, 0)
        self.assertEqual(alloc.shared_blocks, 0)

    def test_errors_on_invalid_blocks(self):
        alloc = pg.BlockAllocator(2, 4)
        for bad in (-1, 2, 100, "0", 1.0, True):
            with self.assertRaises(pg.PagedError):
                alloc.free(bad)  # type: ignore[arg-type]
            with self.assertRaises(pg.PagedError):
                alloc.retain(bad)  # type: ignore[arg-type]
        b = alloc.allocate()
        alloc.free(b)
        with self.assertRaises(pg.PagedError):
            alloc.free(b)  # 이중 반납
        with self.assertRaises(pg.PagedError):
            alloc.retain(b)  # 반납된 블록은 공유 불가

    def test_snapshot(self):
        alloc = pg.BlockAllocator(2, 4)
        b = alloc.allocate()
        alloc.retain(b)
        snap = alloc.snapshot()
        self.assertEqual(snap, {"num_blocks": 2, "block_size": 4, "used_blocks": 1, "free_blocks": 1, "shared_blocks": 1})


class TestPagedSequence(unittest.TestCase):
    def _cache(self, num_blocks=32, block_size=4):
        return pg.PagedKVCache(1, 1, 1, block_size, num_blocks)

    def test_append_slot_block_table(self):
        cache = self._cache()
        seq = cache.new_sequence()
        slots = [seq.append_slot() for _ in range(10)]
        # B=4: 위치 0..3 -> 블록 0, 4..7 -> 블록 1, 8..9 -> 블록 2
        self.assertEqual(seq.blocks, [0, 1, 2])
        self.assertEqual([b for b, _ in slots], [0, 0, 0, 0, 1, 1, 1, 1, 2, 2])
        self.assertEqual([o for _, o in slots], [0, 1, 2, 3, 0, 1, 2, 3, 0, 1])
        self.assertEqual(seq.length, 10)
        self.assertEqual(seq.logical_blocks, 3)
        self.assertEqual(seq.allocated_slots(), 12)
        self.assertEqual(seq.internal_fragmentation(), 2)
        self.assertEqual(seq.table(), [0, 1, 2])
        self.assertEqual(cache.allocator.used_blocks, 3)

    def test_positions_and_block_table_entry(self):
        seq = self._cache().new_sequence()
        for _ in range(7):
            seq.append_slot()
        pairs = list(seq.positions())
        self.assertEqual(len(pairs), 7)
        self.assertEqual(pairs[0], (0, 0))
        self.assertEqual(pairs[3], (0, 3))
        self.assertEqual(pairs[4], (1, 0))
        self.assertEqual(pairs[6], (1, 2))
        self.assertEqual(seq.block_table_entry(5), (1, 1))
        self.assertEqual(seq.block_table_entry(0), (0, 0))
        for bad in (-1, 7, 1.0, True):
            with self.assertRaises(pg.PagedError):
                seq.block_table_entry(bad)  # type: ignore[arg-type]

    def test_empty_sequence_positions(self):
        seq = self._cache().new_sequence()
        self.assertEqual(list(seq.positions()), [])
        self.assertEqual(seq.internal_fragmentation(), 0)
        self.assertEqual(seq.allocated_slots(), 0)

    def test_release_frees_all_blocks(self):
        cache = self._cache()
        seq = cache.new_sequence()
        for _ in range(9):
            seq.append_slot()
        self.assertEqual(cache.allocator.used_blocks, 3)
        seq.release()
        self.assertEqual(cache.allocator.used_blocks, 0)
        self.assertEqual(seq.blocks, [])
        self.assertEqual(seq.length, 0)
        # 반납 뒤 다시 append 하면 블록을 새로 받는다
        block, offset = seq.append_slot()
        self.assertEqual(offset, 0)
        self.assertEqual(len(seq.blocks), 1)
        self.assertEqual(cache.allocator.used_blocks, 1)
        self.assertEqual(cache.allocator.ref_count[block], 1)

    def test_fork_shares_blocks_with_refcount(self):
        cache = self._cache()
        root = cache.new_sequence()
        for _ in range(6):
            root.append_slot()  # 블록 0(꽉 참), 블록 1(2칸)
        child = root.fork()
        self.assertEqual(child.blocks, root.blocks)
        self.assertEqual(child.length, 6)
        self.assertEqual(cache.allocator.ref_count[:2], [2, 2])
        self.assertEqual(cache.allocator.used_blocks, 2)
        self.assertEqual(cache.allocator.shared_blocks, 2)
        self.assertEqual(child.cow_copies, 0)
        # 자식의 테이블을 바꿔도 부모 테이블은 그대로
        child.append_slot()
        self.assertEqual(root.blocks, [0, 1])
        self.assertNotEqual(child.blocks, root.blocks)
        self.assertEqual(root.length, 6)

    def test_cow_copies_only_partial_block(self):
        cache = self._cache(block_size=4)
        root = cache.new_sequence()
        for _ in range(6):
            root.append_slot()  # [0, 1], 블록 1에 오프셋 0,1 사용
        child = root.fork()
        block, offset = child.append_slot()
        self.assertEqual(offset, 2)
        self.assertEqual(child.cow_copies, 1)
        self.assertEqual(child.tokens_copied, 2)  # 경계 블록에 채워져 있던 2슬롯만 복사
        self.assertEqual(len(child.blocks), 2)
        self.assertEqual(child.blocks[0], 0)  # 꽉 찬 블록 0은 계속 공유
        self.assertNotEqual(child.blocks[1], 1)  # 부분 블록 1만 새 블록으로
        self.assertEqual(block, child.blocks[1])
        self.assertEqual(cache.allocator.ref_count[0], 2)  # 꽉 찬 블록 공유 유지
        self.assertEqual(cache.allocator.ref_count[1], 1)  # 부모만 남음
        self.assertEqual(cache.allocator.ref_count[block], 1)
        self.assertEqual(cache.allocator.used_blocks, 3)

    def test_cow_last_reference_does_not_copy(self):
        cache = self._cache(block_size=4)
        root = cache.new_sequence()
        for _ in range(6):
            root.append_slot()
        a = root.fork()
        b = root.fork()
        self.assertEqual(cache.allocator.ref_count[1], 3)
        # 첫 append: 공유 중이므로 COW → 다음 append 두 번째: COW → 마지막: refcount 1이라 복사 없음
        a.append_slot()
        b.append_slot()
        root.append_slot()
        self.assertEqual(a.cow_copies, 1)
        self.assertEqual(b.cow_copies, 1)
        self.assertEqual(root.cow_copies, 0)
        self.assertEqual(cache.allocator.ref_count[1], 1)  # 마지막 남은 참조(루트)는 복사 없이 그대로 쓴다
        self.assertEqual(cache.allocator.used_blocks, 4)  # 블록 0(공유) + 갈래 3개 경계 블록
        self.assertNotEqual(a.blocks[-1], 1)
        self.assertNotEqual(b.blocks[-1], 1)
        self.assertEqual(root.blocks[-1], 1)

    def test_aligned_fork_needs_no_cow(self):
        cache = self._cache(block_size=4)
        root = cache.new_sequence()
        for _ in range(4):
            root.append_slot()  # 블록 0이 딱 꽉 참
        a = root.fork()
        b = root.fork()
        block_a, offset_a = a.append_slot()
        block_b, offset_b = b.append_slot()
        self.assertEqual((offset_a, offset_b), (0, 0))
        self.assertEqual(a.cow_copies, 0)
        self.assertEqual(b.cow_copies, 0)
        self.assertNotIn(block_a, (0,))
        self.assertNotEqual(block_a, block_b)
        self.assertEqual(cache.allocator.ref_count[0], 3)  # 꽉 찬 블록은 영원히 공유
        self.assertEqual(cache.allocator.ref_count[block_a], 1)

    def test_cow_copy_preserves_kv_contents(self):
        cache = pg.PagedKVCache(2, 2, 3, 4, 16)
        root = cache.new_sequence()
        for i in range(6):
            block, offset = root.append_slot()
            for layer in range(2):
                for head in range(2):
                    cache.write(block, offset, layer, head, [i, layer, head], [-i, layer + head, 0.5])
        child = root.fork()
        new_block, offset = child.append_slot()  # COW
        self.assertEqual(offset, 2)
        for layer in range(2):
            for head in range(2):
                for i in range(2):  # 경계 블록(블록 1)에 있던 첫 2토큰(위치 4,5)이 복사돼 있어야 한다
                    k, v = cache.read(new_block, i, layer, head)
                    self.assertEqual(k, [4 + i, layer, head])
                    self.assertEqual(v, [-(4 + i), layer + head, 0.5])
                with self.assertRaises(pg.PagedError):
                    cache.read(new_block, 3, layer, head)  # 아직 안 쓴 슬롯
        # 새 토큰을 자식에 쓰면 부모의 원래 블록 1은 영향을 받지 않는다
        cache.write(new_block, offset, 0, 0, [99, 99, 99], [99, 99, 99])
        k_parent, _ = cache.read(1, 0, 0, 0)
        self.assertEqual(k_parent, [4, 0, 0])
        with self.assertRaises(pg.PagedError):
            cache.read(1, 2, 0, 0)  # 부모 블록의 슬롯 2는 여전히 비어 있다 (자식 쓰기가 새지 않음)
        k_child, _ = cache.read(new_block, 2, 0, 0)
        self.assertEqual(k_child, [99, 99, 99])

    def test_cow_oom_leaves_sequence_unchanged(self):
        cache = pg.PagedKVCache(1, 1, 1, 4, 1)  # 블록 1개뿐
        root = cache.new_sequence()
        for _ in range(2):
            root.append_slot()  # 블록 0만으로 꽉 참(블록 풀 소진)
        child = root.fork()
        with self.assertRaises(pg.OutOfBlocksError):
            child.append_slot()  # COW용 새 블록이 없음
        self.assertEqual(child.length, 2)
        self.assertEqual(child.blocks, [0])
        self.assertEqual(child.cow_copies, 0)
        self.assertEqual(cache.allocator.ref_count, [2])

    def test_append_oom_leaves_sequence_unchanged(self):
        cache = pg.PagedKVCache(1, 1, 1, 2, 1)
        seq = cache.new_sequence()
        seq.append_slot()
        seq.append_slot()
        before = list(seq.blocks)
        with self.assertRaises(pg.OutOfBlocksError):
            seq.append_slot()
        self.assertEqual(seq.length, 2)
        self.assertEqual(seq.blocks, before)


class TestHelpers(unittest.TestCase):
    def test_slots_and_blocks_needed(self):
        self.assertEqual(pg.slots_needed(0, 16), 0)
        self.assertEqual(pg.blocks_needed(0, 16), 0)
        self.assertEqual(pg.slots_needed(1, 16), 16)
        self.assertEqual(pg.blocks_needed(16, 16), 1)
        self.assertEqual(pg.blocks_needed(17, 16), 2)
        self.assertEqual(pg.slots_needed(130, 16), 144)
        self.assertEqual(pg.blocks_needed(130, 16), 9)
        for bad in (-1, 1.0, True):
            with self.assertRaises(pg.PagedError):
                pg.slots_needed(bad, 16)  # type: ignore[arg-type]
            with self.assertRaises(pg.PagedError):
                pg.blocks_needed(5, bad)  # type: ignore[arg-type]


class TestPagedKVCacheAttention(unittest.TestCase):
    def test_write_read_roundtrip(self):
        cache = pg.PagedKVCache(2, 3, 4, 5, 8)
        cache.write(1, 2, 1, 2, [1, 2, 3, 4], [5, 6, 7, 8])
        k, v = cache.read(1, 2, 1, 2)
        self.assertEqual(k, [1.0, 2.0, 3.0, 4.0])
        self.assertEqual(v, [5.0, 6.0, 7.0, 8.0])
        # 다른 layer/head/offset는 아직 비어 있음
        with self.assertRaises(pg.PagedError):
            cache.read(1, 2, 0, 2)
        with self.assertRaises(pg.PagedError):
            cache.read(1, 3, 1, 2)

    def test_write_validation(self):
        cache = pg.PagedKVCache(2, 2, 3, 4, 4)
        with self.assertRaises(pg.PagedError):
            cache.write(4, 0, 0, 0, [1, 2, 3], [1, 2, 3])  # 블록 범위 밖
        with self.assertRaises(pg.PagedError):
            cache.write(0, 4, 0, 0, [1, 2, 3], [1, 2, 3])  # 오프셋 범위 밖
        with self.assertRaises(pg.PagedError):
            cache.write(0, 0, 2, 0, [1, 2, 3], [1, 2, 3])  # layer 범위 밖
        with self.assertRaises(pg.PagedError):
            cache.write(0, 0, 0, 2, [1, 2, 3], [1, 2, 3])  # head 범위 밖
        with self.assertRaises(pg.PagedError):
            cache.write(0, 0, 0, 0, [1, 2], [1, 2, 3])  # head_dim 불일치
        with self.assertRaises(pg.PagedError):
            cache.write(0, 0, 0, 0, [1, 2, 3], [1, 2])  # 길이 불일치

    def test_attention_single_token_equals_value(self):
        cache = pg.PagedKVCache(1, 1, 3, 4, 2)
        seq = cache.new_sequence()
        block, offset = seq.append_slot()
        cache.write(block, offset, 0, 0, [1.0, 2.0, 3.0], [0.25, -0.5, 0.75])
        out = cache.attention(seq, 0, 0, [10.0, 20.0, 30.0])
        self.assertEqual(out, [0.25, -0.5, 0.75])

    def test_attention_matches_dense_across_block_sizes_and_lengths(self):
        rng = random.Random(2026)
        dim = 8
        for block_size in (1, 2, 4, 8, 16):
            for length in (1, 2, 3, 5, 8, 14, 17):
                cache = pg.PagedKVCache(1, 1, dim, block_size, pg.blocks_needed(length, block_size) + 2)
                seq = cache.new_sequence()
                keys, values = [], []
                for _ in range(length):
                    block, offset = seq.append_slot()
                    k = [rng.gauss(0.0, 1.0) for _ in range(dim)]
                    v = [rng.gauss(0.0, 1.0) for _ in range(dim)]
                    cache.write(block, offset, 0, 0, k, v)
                    keys.append(k)
                    values.append(v)
                query = [rng.gauss(0.0, 1.0) for _ in range(dim)]
                got = cache.attention(seq, 0, 0, query)
                expected = pg.dense_attention(query, keys, values)
                self.assertEqual(got, expected)  # 계산 순서가 같아 부동소수점까지 동일
                self.assertEqual(pg.paged_attention(cache, seq, 0, 0, query), expected)

    def test_attention_ignores_unused_last_block_slots(self):
        cache = pg.PagedKVCache(1, 1, 4, 8, 4)
        seq = cache.new_sequence()
        keys, values = [], []
        for i in range(5):  # B=8, 5토큰 -> 마지막 블록에 3슬롯 남음
            block, offset = seq.append_slot()
            k = [float(i + 1)] * 4
            v = [float(i + 1) * 0.1] * 4
            cache.write(block, offset, 0, 0, k, v)
            keys.append(k)
            values.append(v)
        last_block = seq.blocks[-1]
        for offset in range(5, 8):
            cache.write(last_block, offset, 0, 0, [1e6] * 4, [-1e6] * 4)
        query = [0.5, -0.5, 0.25, 1.0]
        got = cache.attention(seq, 0, 0, query)
        expected = pg.dense_attention(query, keys, values)
        self.assertEqual(got, expected)

    def test_attention_scale_argument(self):
        cache = pg.PagedKVCache(1, 1, 2, 4, 2)
        seq = cache.new_sequence()
        block, offset = seq.append_slot()
        cache.write(block, offset, 0, 0, [1.0, 0.0], [1.0, 2.0])
        block, offset = seq.append_slot()
        cache.write(block, offset, 0, 0, [0.0, 1.0], [3.0, 4.0])
        query = [1.0, 0.0]
        default = cache.attention(seq, 0, 0, query)
        scaled = cache.attention(seq, 0, 0, query, scale=1.0)
        # scale=1이면 점수 [1, 0] -> 가중치 e/(e+1), 1/(e+1)
        w = math.e / (math.e + 1.0)
        self.assertAlmostEqual(scaled[0], w * 1.0 + (1 - w) * 3.0, places=12)
        self.assertAlmostEqual(scaled[1], w * 2.0 + (1 - w) * 4.0, places=12)
        # 기본 scale(1/sqrt(2))은 점수 차이를 줄여 가중치가 더 고르다
        self.assertLess(abs(default[0] - 2.0), abs(scaled[0] - 2.0))

    def test_attention_errors(self):
        cache = pg.PagedKVCache(1, 1, 2, 4, 2)
        other = pg.PagedKVCache(1, 1, 2, 4, 2)
        seq = cache.new_sequence()
        with self.assertRaises(pg.PagedError):
            cache.attention(seq, 0, 0, [1.0, 2.0])  # 길이 0 시퀀스
        block, offset = seq.append_slot()
        cache.write(block, offset, 0, 0, [1.0, 2.0], [3.0, 4.0])
        with self.assertRaises(pg.PagedError):
            cache.attention(other.new_sequence(), 0, 0, [1.0, 2.0])  # 다른 cache의 시퀀스
        with self.assertRaises(pg.PagedError):
            cache.attention(seq, 1, 0, [1.0, 2.0])  # layer 범위 밖
        with self.assertRaises(pg.PagedError):
            cache.attention(seq, 0, 1, [1.0, 2.0])  # head 범위 밖
        with self.assertRaises(pg.PagedError):
            cache.attention(seq, 0, 0, [1.0])  # query 길이 불일치
        with self.assertRaises(pg.PagedError):
            pg.dense_attention([1.0], [], [])  # 빈 keys
        with self.assertRaises(pg.PagedError):
            pg.dense_attention([1.0], [[1.0]], [[1.0], [2.0]])  # 길이 불일치

    def test_materialize_matches_positions(self):
        cache = pg.PagedKVCache(1, 2, 2, 3, 4)
        seq = cache.new_sequence()
        for i in range(5):
            block, offset = seq.append_slot()
            cache.write(block, offset, 0, 1, [i, i + 1], [i * 10, i * 10 + 1])
        keys, values = cache.materialize(seq, 0, 1)
        self.assertEqual(keys, [[float(i), float(i + 1)] for i in range(5)])
        self.assertEqual(values, [[float(i * 10), float(i * 10 + 1)] for i in range(5)])
        with self.assertRaises(pg.PagedError):
            cache.materialize(seq, 0, 2)  # head 범위 밖

    def test_attention_after_fork_reads_shared_prefix(self):
        cache = pg.PagedKVCache(1, 1, 3, 4, 8)
        root = cache.new_sequence()
        keys, values = [], []
        rng = random.Random(5)
        for _ in range(5):  # 블록 0 꽉 참 + 블록 1에 1칸
            block, offset = root.append_slot()
            k = [rng.gauss(0, 1) for _ in range(3)]
            v = [rng.gauss(0, 1) for _ in range(3)]
            cache.write(block, offset, 0, 0, k, v)
            keys.append(k)
            values.append(v)
        child = root.fork()
        new_block, offset = child.append_slot()  # COW (블록 1 복사)
        k6 = [0.5, -0.25, 0.75]
        v6 = [1.0, 2.0, 3.0]
        cache.write(new_block, offset, 0, 0, k6, v6)
        query = [0.3, 0.1, -0.2]
        expected_root = pg.dense_attention(query, keys, values)
        expected_child = pg.dense_attention(query, keys + [k6], values + [v6])
        self.assertEqual(cache.attention(root, 0, 0, query), expected_root)
        self.assertEqual(cache.attention(child, 0, 0, query), expected_child)


class TestMiniGPTEquivalence(unittest.TestCase):
    def test_paged_greedy_decode_matches_dense(self):
        model = _tiny_model()
        prompt = [0, 3, 5]
        dense_logits, dense_tokens = pg.dense_decode_greedy(model, prompt, 7)
        self.assertEqual(len(dense_logits), len(prompt) + 7)
        self.assertEqual(len(dense_tokens), 7)
        for block_size in (1, 2, 3, 4, 8, 16):
            cache = pg.PagedKVCache(model.depth, model.num_heads, model.d_model // model.num_heads, block_size, 64)
            paged_logits, paged_tokens, seq = pg.paged_decode_greedy(model, prompt, 7, cache)
            self.assertEqual(paged_tokens, dense_tokens)
            self.assertEqual(len(paged_logits), len(dense_logits))
            for row_p, row_d in zip(paged_logits, dense_logits):
                max_error = max(abs(a - b) for a, b in zip(row_p, row_d))
                self.assertLess(max_error, 1e-12)
            self.assertEqual(seq.length, len(prompt) + 7)
            self.assertEqual(cache.allocator.used_blocks, pg.blocks_needed(len(prompt) + 7, block_size))

    def test_default_head_dim_matches_model_d_model(self):
        model = _tiny_model()
        cache = pg.PagedKVCache(model.depth, model.num_heads, model.d_model // model.num_heads, 4, 16)
        self.assertEqual(cache.head_dim * model.num_heads, model.d_model)

    def test_prefix_fork_shared_cache_matches_dense(self):
        model = _tiny_model()
        prompt = [1, 4, 2, 6, 0]
        branch_tokens = ([7, 3, 1], [5, 5, 2])
        cache = pg.PagedKVCache(model.depth, model.num_heads, model.d_model // model.num_heads, 4, 16)
        root = cache.new_sequence()
        for token in prompt:
            pg.paged_forward_step(model, token, root)
        self.assertEqual(root.length, 5)
        a = root.fork()
        b = root.fork()
        for branch, tokens in ((a, branch_tokens[0]), (b, branch_tokens[1])):
            for i, token in enumerate(tokens):
                logits = pg.paged_forward_step(model, token, branch)
                dense_cache = KVCache(model.depth, model.num_heads)
                expected = None
                for t in prompt + list(tokens[: i + 1]):
                    expected = model.forward_step(t, dense_cache)
                max_error = max(abs(x - y) for x, y in zip(logits, expected))
                self.assertLess(max_error, 1e-12)
        # B=4, P=5(오프셋 1) -> 두 갈래 모두 COW 1회씩, 채워진 1슬롯만 복사
        self.assertEqual(a.cow_copies + b.cow_copies, 2)
        self.assertEqual(a.tokens_copied + b.tokens_copied, 2)
        # 루트의 프리픽스는 그대로 (자식 append가 루트를 바꾸지 않는다)
        self.assertEqual(root.length, 5)
        self.assertEqual(root.cow_copies, 0)

    def test_paged_forward_step_validation(self):
        model = _tiny_model()
        cache = pg.PagedKVCache(model.depth, model.num_heads, 4, 4, 8)
        seq = cache.new_sequence()
        with self.assertRaises(pg.PagedError):
            pg.paged_forward_step(model, 8, seq)  # 어휘 범위 밖
        with self.assertRaises(pg.PagedError):
            pg.paged_forward_step(model, -1, seq)
        with self.assertRaises(pg.PagedError):
            pg.paged_forward_step("not a model", 0, seq)  # type: ignore[arg-type]
        with self.assertRaises(pg.PagedError):
            pg.paged_forward_step(model, 0, "not a sequence")  # type: ignore[arg-type]
        wrong_heads = pg.PagedKVCache(model.depth, 3, 4, 4, 8)
        with self.assertRaises(pg.PagedError):
            pg.paged_forward_step(model, 0, wrong_heads.new_sequence())
        wrong_dim = pg.PagedKVCache(model.depth, model.num_heads, 3, 4, 8)
        with self.assertRaises(pg.PagedError):
            pg.paged_forward_step(model, 0, wrong_dim.new_sequence())
        wrong_depth = pg.PagedKVCache(3, model.num_heads, 4, 4, 8)
        with self.assertRaises(pg.PagedError):
            pg.paged_forward_step(model, 0, wrong_depth.new_sequence())

    def test_decode_helpers_require_prompt(self):
        model = _tiny_model()
        cache = pg.PagedKVCache(model.depth, model.num_heads, 4, 4, 8)
        with self.assertRaises(pg.PagedError):
            pg.dense_decode_greedy(model, [], 3)
        with self.assertRaises(pg.PagedError):
            pg.paged_decode_greedy(model, [], 3, cache)


if __name__ == "__main__":
    unittest.main()
