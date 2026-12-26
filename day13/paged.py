"""Day 13 - PagedAttention: 블록 기반 KV Cache, Copy-on-Write 접두사 공유, Paged Attention.

Day 07의 KV Cache는 시퀀스 하나가 자기 K/V를 하나의 연속된 리스트로 들고 있었다.
Day 10(GQA)·Day 11(INT8 양자화)이 한 토큰이 차지하는 메모리 크기를 줄였다면,
오늘은 **KV Cache를 메모리에 어떻게 배치하고 나눠 쓰는가**(Kwon et al. 2023, vLLM)를 다룬다.

- 물리 메모리를 `block_size` 슬롯짜리 **물리 블록** 여러 개로 쪼개고, 시퀀스는 논리 위치 → (블록 id, 오프셋)
  **블록 테이블(block table)** 로만 자기 K/V를 가리킨다. 마지막 블록의 안 쓰는 슬롯만 낭비(내부 단편화).
- 시퀀스를 `fork()` 하면 블록 테이블만 복사하고 물리 블록은 참조 카운트(refcount)로 공유한다.
  공유 중인 **부분 블록**에 새 토큰을 쓸 때만 그 블록을 복사(**copy-on-write**), 꽉 찬 블록은 영원히 공유한다.
- 어텐션은 블록 테이블을 따라 흩어진 K/V를 모아(scores → softmax → 가중합) 계산한다. 값은 dense 어텐션과 같다.

이 파일은 표준 라이브러리만 사용한다(Day 07의 MiniGPT를 paged cache로 돌리는 `paged_forward_step` 포함).
"""

from __future__ import annotations

import math
from collections import deque
from typing import Iterable, Iterator, Sequence

from day07.decoder import KVCache, MiniGPT, argmax_row


class PagedError(ValueError):
    """블록·시퀀스 사용 규칙이 약속과 다를 때 발생한다."""


class OutOfBlocksError(PagedError):
    """물리 블록 풀에 빈 블록이 없어 할당할 수 없을 때 발생한다."""


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _check_positive_int(value: object, name: str) -> int:
    if not _is_int(value) or value <= 0:  # type: ignore[operator]
        raise PagedError(f"{name}은(는) 양의 정수여야 합니다 (받은 값: {value!r})")
    return value  # type: ignore[return-value]


def _check_non_negative_int(value: object, name: str) -> int:
    if not _is_int(value) or value < 0:  # type: ignore[operator]
        raise PagedError(f"{name}은(는) 0 이상의 정수여야 합니다 (받은 값: {value!r})")
    return value  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# 물리 블록 풀
# ---------------------------------------------------------------------------
class BlockAllocator:
    """`num_blocks`개의 물리 블록을 참조 카운트와 함께 관리하는 풀.

    - `allocate()`: 빈 블록 하나를 꺼내 참조 카운트 1로 준다. 빈 블록이 없으면 `OutOfBlocksError`.
    - `retain(block)`: fork — 참조 카운트 +1 (공유 시작).
    - `free(block)`: 참조 카운트 −1, 0이 된 블록만 빈 목록으로 돌아간다.
    - 빈 목록은 FIFO(deque)라 할당 순서가 결정적이다: 0, 1, 2, ... → 반납한 블록은 맨 뒤에 붙는다.
    """

    def __init__(self, num_blocks: int, block_size: int) -> None:
        self.num_blocks = _check_positive_int(num_blocks, "num_blocks")
        self.block_size = _check_positive_int(block_size, "block_size")
        self.ref_count: list[int] = [0] * self.num_blocks
        self._free: deque[int] = deque(range(self.num_blocks))
        self._free_count = self.num_blocks

    # -- 상태 ----------------------------------------------------------
    @property
    def free_blocks(self) -> int:
        return self._free_count

    @property
    def used_blocks(self) -> int:
        return self.num_blocks - self._free_count

    @property
    def shared_blocks(self) -> int:
        """참조 카운트가 2 이상인 물리 블록 수(둘 이상의 시퀀스가 같이 쓰는 블록)."""
        return sum(1 for count in self.ref_count if count > 1)

    def capacity_slots(self) -> int:
        return self.num_blocks * self.block_size

    def allocated_slots(self) -> int:
        return self.used_blocks * self.block_size

    def can_allocate(self, count: int = 1) -> bool:
        _check_non_negative_int(count, "count")
        return self._free_count >= count

    def _check_block(self, block: object) -> int:
        if not _is_int(block) or not (0 <= block < self.num_blocks):  # type: ignore[operator]
            raise PagedError(f"블록 번호가 범위 [0, {self.num_blocks}) 밖입니다 (받은 값: {block!r})")
        return block  # type: ignore[return-value]

    # -- 할당·반납 ------------------------------------------------------
    def allocate(self) -> int:
        if self._free_count == 0:
            raise OutOfBlocksError(
                f"빈 물리 블록이 없습니다 (전체 {self.num_blocks}블록, {self.capacity_slots()}슬롯 모두 사용 중)"
            )
        block = self._free.popleft()
        self.ref_count[block] = 1
        self._free_count -= 1
        return block

    def retain(self, block: int) -> int:
        """이미 쓰고 있는 블록을 하나 더 공유한다(fork). 새 참조 카운트를 반환."""
        block = self._check_block(block)
        if self.ref_count[block] == 0:
            raise PagedError(f"반납된 블록 {block}은(는) 공유할 수 없습니다")
        self.ref_count[block] += 1
        return self.ref_count[block]

    def free(self, block: int) -> int:
        """참조를 하나 반납한다. 남은 참조 카운트를 반환."""
        block = self._check_block(block)
        if self.ref_count[block] == 0:
            raise PagedError(f"블록 {block}은(는) 이미 반납되었습니다")
        self.ref_count[block] -= 1
        if self.ref_count[block] == 0:
            self._free.append(block)
            self._free_count += 1
        return self.ref_count[block]

    def snapshot(self) -> dict[str, int]:
        return {
            "num_blocks": self.num_blocks,
            "block_size": self.block_size,
            "used_blocks": self.used_blocks,
            "free_blocks": self.free_blocks,
            "shared_blocks": self.shared_blocks,
        }


# ---------------------------------------------------------------------------
# Paged Attention을 위한 블록 저장소
# ---------------------------------------------------------------------------
class PagedKVCache:
    """물리 블록마다 층·헤드별 K/V 슬롯(`block_size`칸)을 두는 저장소.

    저장 구조: `keys[block][layer][head][offset] -> d차원 행(리스트) 또는 None`.
    블록 저장 공간은 실제로 첫 `write`가 일어날 때 만든다(메모리 실험에서 블록 수가 커도 가볍도록).
    """

    def __init__(self, num_layers: int, num_heads: int, head_dim: int, block_size: int, num_blocks: int) -> None:
        self.num_layers = _check_positive_int(num_layers, "num_layers")
        self.num_heads = _check_positive_int(num_heads, "num_heads")
        self.head_dim = _check_positive_int(head_dim, "head_dim")
        self.block_size = _check_positive_int(block_size, "block_size")
        self.allocator = BlockAllocator(num_blocks, block_size)
        self._keys: list[list[list[list[list[float] | None]]] | None] = [None] * self.allocator.num_blocks
        self._values: list[list[list[list[list[float] | None]]] | None] = [None] * self.allocator.num_blocks

    # -- 블록 생명주기 --------------------------------------------------
    def _empty_block(self) -> list[list[list[list[float] | None]]]:
        return [
            [[None] * self.block_size for _ in range(self.num_heads)]
            for _ in range(self.num_layers)
        ]

    def _allocate_block(self) -> int:
        block = self.allocator.allocate()
        self._keys[block] = None
        self._values[block] = None
        return block

    def _release_block(self, block: int) -> int:
        remaining = self.allocator.free(block)
        if remaining == 0:
            self._keys[block] = None
            self._values[block] = None
        return remaining

    def _ensure_storage(self, block: int) -> tuple[list, list]:
        if self._keys[block] is None:
            self._keys[block] = self._empty_block()
            self._values[block] = self._empty_block()
        return self._keys[block], self._values[block]  # type: ignore[return-value]

    def _copy_block_slots(self, source: int, target: int, filled: int) -> None:
        """`source` 블록의 0..filled-1 슬롯을 `target`으로 복사한다(COW)."""
        if self._keys[source] is None:
            return
        keys_src, values_src = self._keys[source], self._values[source]
        keys_dst = self._empty_block()
        values_dst = self._empty_block()
        for layer in range(self.num_layers):
            for head in range(self.num_heads):
                for offset in range(filled):
                    k_row = keys_src[layer][head][offset]  # type: ignore[index]
                    v_row = values_src[layer][head][offset]  # type: ignore[index]
                    keys_dst[layer][head][offset] = None if k_row is None else list(k_row)
                    values_dst[layer][head][offset] = None if v_row is None else list(v_row)
        self._keys[target] = keys_dst
        self._values[target] = values_dst

    # -- 시퀀스 만들기 --------------------------------------------------
    def new_sequence(self) -> "PagedSequence":
        return PagedSequence(self)

    @property
    def num_blocks(self) -> int:
        return self.allocator.num_blocks

    # -- K/V 읽고 쓰기 --------------------------------------------------
    def write(self, block: int, offset: int, layer: int, head: int, k_row: Sequence[float], v_row: Sequence[float]) -> None:
        if not _is_int(block) or not (0 <= block < self.num_blocks):
            raise PagedError(f"블록 번호가 범위 [0, {self.num_blocks}) 밖입니다 (받은 값: {block!r})")
        if not _is_int(offset) or not (0 <= offset < self.block_size):
            raise PagedError(f"슬롯 오프셋이 범위 [0, {self.block_size}) 밖입니다 (받은 값: {offset!r})")
        if not _is_int(layer) or not (0 <= layer < self.num_layers):
            raise PagedError(f"layer가 범위 [0, {self.num_layers}) 밖입니다 (받은 값: {layer!r})")
        if not _is_int(head) or not (0 <= head < self.num_heads):
            raise PagedError(f"head가 범위 [0, {self.num_heads}) 밖입니다 (받은 값: {head!r})")
        if len(k_row) != self.head_dim or len(v_row) != self.head_dim:
            raise PagedError(
                f"k_row와 v_row는 head_dim={self.head_dim} 길이여야 합니다 (받은 길이: {len(k_row)}, {len(v_row)})"
            )
        keys, values = self._ensure_storage(block)
        keys[layer][head][offset] = [float(x) for x in k_row]
        values[layer][head][offset] = [float(x) for x in v_row]

    def read(self, block: int, offset: int, layer: int, head: int) -> tuple[list[float], list[float]]:
        if not _is_int(block) or not (0 <= block < self.num_blocks):
            raise PagedError(f"블록 번호가 범위 [0, {self.num_blocks}) 밖입니다 (받은 값: {block!r})")
        if not _is_int(offset) or not (0 <= offset < self.block_size):
            raise PagedError(f"슬롯 오프셋이 범위 [0, {self.block_size}) 밖입니다 (받은 값: {offset!r})")
        if not _is_int(layer) or not (0 <= layer < self.num_layers):
            raise PagedError(f"layer가 범위 [0, {self.num_layers}) 밖입니다 (받은 값: {layer!r})")
        if not _is_int(head) or not (0 <= head < self.num_heads):
            raise PagedError(f"head가 범위 [0, {self.num_heads}) 밖입니다 (받은 값: {head!r})")
        keys, values = self._keys[block], self._values[block]
        if keys is None:
            raise PagedError(f"블록 {block}에 아직 아무 K/V도 쓰이지 않았습니다")
        k_row = keys[layer][head][offset]
        v_row = values[layer][head][offset]
        if k_row is None or v_row is None:
            raise PagedError(f"블록 {block} 슬롯 {offset}에 K/V가 없습니다 (아직 쓰이지 않음)")
        return k_row, v_row

    # -- 어텐션 ---------------------------------------------------------
    def attention(
        self,
        sequence: "PagedSequence",
        layer: int,
        head: int,
        query: Sequence[float],
        scale: float | None = None,
    ) -> list[float]:
        """블록 테이블을 따라 `sequence`의 0..length-1 위치 K/V로 단일 쿼리 어텐션.

        마지막 블록의 남는 슬롯은 읽지 않는다(무엇이 들어 있어도 무시).
        """
        if not isinstance(sequence, PagedSequence) or sequence.cache is not self:
            raise PagedError("sequence가 이 PagedKVCache의 시퀀스가 아닙니다")
        if sequence.length == 0:
            raise PagedError("길이 0인 시퀀스에는 어텐션을 계산할 수 없습니다")
        if not _is_int(layer) or not (0 <= layer < self.num_layers):
            raise PagedError(f"layer가 범위 [0, {self.num_layers}) 밖입니다 (받은 값: {layer!r})")
        if not _is_int(head) or not (0 <= head < self.num_heads):
            raise PagedError(f"head가 범위 [0, {self.num_heads}) 밖입니다 (받은 값: {head!r})")
        if len(query) != self.head_dim:
            raise PagedError(f"query는 head_dim={self.head_dim} 길이여야 합니다 (받은 길이: {len(query)})")
        if scale is None:
            scale = 1.0 / math.sqrt(self.head_dim)
        q = [float(x) for x in query]
        dim = self.head_dim

        scores: list[float] = []
        value_rows: list[list[float]] = []
        for block, offset in sequence.positions():
            keys, values = self._keys[block], self._values[block]
            if keys is None:
                raise PagedError(f"블록 {block}에 K/V가 없습니다")
            k_row = keys[layer][head][offset]
            v_row = values[layer][head][offset]
            if k_row is None or v_row is None:
                raise PagedError(f"블록 {block} 슬롯 {offset}에 K/V가 없습니다")
            scores.append(scale * sum(q[t] * k_row[t] for t in range(dim)))
            value_rows.append(v_row)

        top = max(scores)
        exps = [math.exp(score - top) for score in scores]
        denom = sum(exps)
        weights = [e / denom for e in exps]
        return [sum(weights[pos] * value_rows[pos][t] for pos in range(len(weights))) for t in range(dim)]

    def materialize(self, sequence: "PagedSequence", layer: int, head: int) -> tuple[list[list[float]], list[list[float]]]:
        """블록 테이블 순서대로 K/V 행을 펼쳐 돌려준다(dense 어텐션과 비교용)."""
        if not isinstance(sequence, PagedSequence) or sequence.cache is not self:
            raise PagedError("sequence가 이 PagedKVCache의 시퀀스가 아닙니다")
        keys_out: list[list[float]] = []
        values_out: list[list[float]] = []
        for block, offset in sequence.positions():
            k_row, v_row = self.read(block, offset, layer, head)
            keys_out.append(list(k_row))
            values_out.append(list(v_row))
        return keys_out, values_out


# ---------------------------------------------------------------------------
# 시퀀스의 블록 테이블
# ---------------------------------------------------------------------------
class PagedSequence:
    """한 시퀀스의 논리 토큰 → 물리 (블록, 오프셋) 매핑.

    `blocks[i]`는 논리 블록 i(토큰 위치 i*B .. i*B+B-1)가 사는 물리 블록 번호다.
    """

    def __init__(self, cache: PagedKVCache) -> None:
        self.cache = cache
        self.allocator = cache.allocator
        self.block_size = cache.block_size
        self.blocks: list[int] = []
        self.length = 0
        self.cow_copies = 0
        self.tokens_copied = 0

    # -- 논리 위치 ------------------------------------------------------
    def positions(self) -> Iterator[tuple[int, int]]:
        """0번 위치부터 `length-1`까지 (물리 블록, 오프셋)을 차례로."""
        for pos in range(self.length):
            yield self.blocks[pos // self.block_size], pos % self.block_size

    def block_table_entry(self, position: int) -> tuple[int, int]:
        if not _is_int(position) or not (0 <= position < self.length):
            raise PagedError(f"위치가 범위 [0, {self.length}) 밖입니다 (받은 값: {position!r})")
        return self.blocks[position // self.block_size], position % self.block_size

    # -- 슬롯 추가(COW 포함) --------------------------------------------
    def append_slot(self) -> tuple[int, int]:
        """다음 논리 위치의 슬롯을 확보하고 (물리 블록, 오프셋)을 반환한다.

        - 논리 블록이 처음 시작되는 위치(offset 0)면 새 물리 블록을 할당한다.
        - 부분 블록에 이어 쓰려는데 그 블록이 공유 중(refcount > 1)이면
          그 블록을 새 블록으로 복사(copy-on-write)한 뒤 참조를 하나 반납한다.
        """
        offset = self.length % self.block_size
        if offset == 0:
            block = self.cache._allocate_block()
            self.blocks.append(block)
        else:
            block = self.blocks[-1]
            if self.allocator.ref_count[block] > 1:
                new_block = self.cache._allocate_block()
                self.cache._copy_block_slots(block, new_block, offset)
                self._free_block(block)
                self.blocks[-1] = new_block
                block = new_block
                self.cow_copies += 1
                self.tokens_copied += offset
        self.length += 1
        return block, offset

    def _free_block(self, block: int) -> None:
        self.cache._release_block(block)

    # -- fork / release ------------------------------------------------
    def fork(self) -> "PagedSequence":
        """블록 테이블만 복사하고 모든 물리 블록의 참조 카운트를 +1 (지금은 같은 토큰열을 공유)."""
        child = PagedSequence(self.cache)
        child.blocks = list(self.blocks)
        child.length = self.length
        for block in child.blocks:
            self.allocator.retain(block)
        return child

    def release(self) -> None:
        for block in self.blocks:
            self._free_block(block)
        self.blocks = []
        self.length = 0

    # -- 메모리 회계 -----------------------------------------------------
    @property
    def logical_blocks(self) -> int:
        return len(self.blocks)

    def allocated_slots(self) -> int:
        return len(self.blocks) * self.block_size

    def internal_fragmentation(self) -> int:
        """할당된 슬롯 중 아직 토큰이 없는 칸(마지막 블록의 남는 칸) 수."""
        return self.allocated_slots() - self.length

    def table(self) -> list[int]:
        return list(self.blocks)


def slots_needed(length: int, block_size: int) -> int:
    """`length`개 토큰을 담는 데 필요한 슬롯 수 = ceil(length / block_size) * block_size."""
    if not _is_int(length) or length < 0:
        raise PagedError(f"length는 0 이상의 정수여야 합니다 (받은 값: {length!r})")
    block_size = _check_positive_int(block_size, "block_size")
    return ((length + block_size - 1) // block_size) * block_size


def blocks_needed(length: int, block_size: int) -> int:
    """`length`개 토큰을 담는 데 필요한 물리 블록 수."""
    return slots_needed(length, block_size) // _check_positive_int(block_size, "block_size")


# ---------------------------------------------------------------------------
# Dense 어텐션(비교 기준) 과 paged 어텐션
# ---------------------------------------------------------------------------
def dense_attention(
    query: Sequence[float],
    keys: Sequence[Sequence[float]],
    values: Sequence[Sequence[float]],
    scale: float | None = None,
) -> list[float]:
    """Day 07 KV Cache가 하던 것과 같은 단일 쿼리 어텐션(연속 리스트)."""
    if len(keys) == 0:
        raise PagedError("keys가 비어 있습니다")
    if len(keys) != len(values):
        raise PagedError(f"keys와 values의 길이가 다릅니다 ({len(keys)} != {len(values)})")
    dim = len(query)
    if dim == 0:
        raise PagedError("query가 비어 있습니다")
    if scale is None:
        scale = 1.0 / math.sqrt(dim)
    q = [float(x) for x in query]
    scores = [scale * sum(q[t] * k[t] for t in range(dim)) for k in keys]
    top = max(scores)
    exps = [math.exp(score - top) for score in scores]
    denom = sum(exps)
    weights = [e / denom for e in exps]
    return [sum(weights[pos] * values[pos][t] for pos in range(len(weights))) for t in range(dim)]


def paged_attention(
    cache: PagedKVCache,
    sequence: PagedSequence,
    layer: int,
    head: int,
    query: Sequence[float],
    scale: float | None = None,
) -> list[float]:
    """`PagedKVCache.attention`의 함수 형태 별칭."""
    return cache.attention(sequence, layer, head, query, scale=scale)


# ---------------------------------------------------------------------------
# Day 07 MiniGPT를 paged KV cache로 돌리기
# ---------------------------------------------------------------------------
def paged_forward_step(model: MiniGPT, token_id: int, sequence: PagedSequence) -> list[float]:
    """Day 07 `MiniGPT.forward_step`과 같은 계산을 paged KV cache 위에서 수행한다.

    토큰 하나를 `sequence`에 append(필요하면 COW 복사)한 뒤, 층마다 그 위치의 Q·K·V를 투영해
    K·V는 해당 물리 블록 슬롯에 쓰고, Q는 블록 테이블을 따라 모은 K/V 전체를 본다.
    반환값은 다음 토큰 logits (`vocab_size`개).
    """
    if not isinstance(model, MiniGPT):
        raise PagedError("model은 MiniGPT 인스턴스여야 합니다")
    if not _is_int(token_id) or token_id < 0 or token_id >= model.vocab_size:
        raise PagedError(
            f"token_id가 어휘 범위 [0, {model.vocab_size}) 밖입니다 (받은 값: {token_id!r})"
        )
    if not isinstance(sequence, PagedSequence):
        raise PagedError("sequence는 PagedSequence여야 합니다")
    cache = sequence.cache
    if cache.num_layers != model.depth or cache.num_heads != model.num_heads:
        raise PagedError(
            f"캐시 모양이 모델과 다릅니다 (캐시 layers={cache.num_layers}, heads={cache.num_heads} / "
            f"모델 layers={model.depth}, heads={model.num_heads})"
        )
    if cache.head_dim * model.num_heads != model.d_model:
        raise PagedError(
            f"head_dim({cache.head_dim}) x num_heads({model.num_heads})가 d_model({model.d_model})과 다릅니다"
        )

    position = sequence.length
    pe_row = model._positional(position + 1)[position]  # type: ignore[attr-defined]
    h = [[model.embed.weight[token_id][j] + pe_row[j] for j in range(model.d_model)]]

    block_id, offset = sequence.append_slot()
    for layer_index, block in enumerate(model.stack.blocks):
        attn = block.attn
        d_model = model.d_model
        d_k = attn.d_k  # type: ignore[attr-defined]
        a = block.ln1.forward(h)
        x_row = a[0]
        bias = attn.bias  # type: ignore[attr-defined]
        q = [
            (attn.b_q[j] if bias else 0.0)  # type: ignore[attr-defined]
            + sum(x_row[t] * attn.W_q[t][j] for t in range(d_model))  # type: ignore[attr-defined]
            for j in range(d_model)
        ]
        k = [
            (attn.b_k[j] if bias else 0.0)  # type: ignore[attr-defined]
            + sum(x_row[t] * attn.W_k[t][j] for t in range(d_model))  # type: ignore[attr-defined]
            for j in range(d_model)
        ]
        v = [
            (attn.b_v[j] if bias else 0.0)  # type: ignore[attr-defined]
            + sum(x_row[t] * attn.W_v[t][j] for t in range(d_model))  # type: ignore[attr-defined]
            for j in range(d_model)
        ]

        concat: list[float] = []
        for head_index in range(model.num_heads):
            start = head_index * d_k
            end = start + d_k
            q_h = q[start:end]
            k_h = k[start:end]
            v_h = v[start:end]
            cache.write(block_id, offset, layer_index, head_index, k_h, v_h)
            scale = attn.heads[head_index].resolve_scale(d_k)  # type: ignore[attr-defined]
            out_h = cache.attention(sequence, layer_index, head_index, q_h, scale=scale)
            concat.extend(out_h)

        attn_out = [
            (attn.b_o[j] if bias else 0.0)  # type: ignore[attr-defined]
            + sum(concat[t] * attn.W_o[t][j] for t in range(d_model))  # type: ignore[attr-defined]
            for j in range(d_model)
        ]
        h = [[h[0][j] + attn_out[j] for j in range(d_model)]]
        b = block.ln2.forward(h)
        ffn_out = block.ffn.forward(b)
        h = [[h[0][j] + ffn_out[0][j] for j in range(d_model)]]

    if model.stack.final_norm is not None:
        h = model.stack.final_norm.forward(h)
    logits = model.head.forward(h)
    return logits[0]


def dense_decode_greedy(model: MiniGPT, prompt: Iterable[int], steps: int) -> tuple[list[list[float]], list[int]]:
    """비교 기준: Day 07 `KVCache` + `MiniGPT.forward_step`으로 탐욕 디코딩.

    프롬프트 토큰을 차례로 먹인 뒤 `steps`개 토큰을 더 생성한다. 각 호출의 logits와 생성 토큰열을 반환.
    """
    cache = KVCache(model.depth, model.num_heads)
    logits_history: list[list[float]] = []
    generated: list[int] = []
    prompt_list = list(prompt)
    if len(prompt_list) == 0:
        raise PagedError("prompt가 비어 있습니다")
    for token in prompt_list:
        logits_history.append(model.forward_step(token, cache))
    for _ in range(steps):
        next_token = argmax_row(logits_history[-1])
        generated.append(next_token)
        logits_history.append(model.forward_step(next_token, cache))
    return logits_history, generated


def paged_decode_greedy(
    model: MiniGPT,
    prompt: Iterable[int],
    steps: int,
    cache: PagedKVCache,
    sequence: PagedSequence | None = None,
) -> tuple[list[list[float]], list[int], PagedSequence]:
    """paged KV cache로 같은 탐욕 디코딩. logits·생성 토큰열·사용한 시퀀스를 반환."""
    prompt_list = list(prompt)
    if len(prompt_list) == 0:
        raise PagedError("prompt가 비어 있습니다")
    seq = sequence if sequence is not None else cache.new_sequence()
    logits_history: list[list[float]] = []
    generated: list[int] = []
    for token in prompt_list:
        logits_history.append(paged_forward_step(model, token, seq))
    for _ in range(steps):
        next_token = argmax_row(logits_history[-1])
        generated.append(next_token)
        logits_history.append(paged_forward_step(model, next_token, seq))
    return logits_history, generated, seq
