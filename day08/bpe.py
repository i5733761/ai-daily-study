"""Day 08 - 바이트 레벨 BPE(Byte Pair Encoding) 토크나이저를 처음부터 구현한다.

Day 07의 미니 GPT는 이미 정수로 바뀐 토큰 ID를 먹고 다음 토큰을 예측했다. 그런데
실제 텍스트(한글·영어·기호)가 그 정수 ID가 되려면 **토크나이저**를 거쳐야 한다.
Day 08은 그 첫 단계인 **바이트 레벨 BPE**를 표준 라이브러리만으로 직접 만든다.

동작은 세 단계다.

1) 사전 토큰화(pre-tokenization)
   텍스트를 공백/문자 종류 기준의 작은 조각(chunk)으로 나눈다. 같은 조각이 반복되는
   곳(예: " the", "이 ")은 한 번만 세어도 되도록 조각별 빈도로 압축한다.

       "'s" | " ?글자들" | " ?숫자들" | " ?기호/밑줄" | 공백

2) 학습(train)
   모든 조각을 UTF-8 바이트(0~255)의 나열로 본다. 그러면 어떤 문자든(한글 3바이트,
   이모지 4바이트) **미등록 토큰(<unk>)이 원리적으로 없다**. 이웃한 바이트 쌍의 빈도를
   조각 빈도로 가중해 세고, 가장 잦은 쌍을 새 토큰(256, 257, ...)으로 합친다.
   합친 토큰은 다음 라운드의 쌍 빈도에도 그대로 쓰인다.

       가장 잦은 쌍 (a, b) -> 새 토큰 id = 256 + step,  bytes[new] = bytes[a] + bytes[b]

   빈도가 같으면 (a, b) 튜플이 사전순으로 작은 쌍을 고른다(결정적).

3) 인코딩/디코딩(encode / decode)
   인코딩은 학습 때 기록한 머지 순서(rank)를 따라 각 조각 안에서 가장 먼저 합쳐진
   쌍부터 차례로 합친다. 디코딩은 토큰 ID를 바이트로 되돌려 이어 붙인 뒤 UTF-8로 읽는다.

       encode("...") -> [id, ...]      decode([id, ...]) -> "..."

이 파일은 NumPy 없이 표준 라이브러리만 쓴다.

실행 예:
    python3 day08/bpe.py
"""

from __future__ import annotations

import heapq
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from typing import Iterable, Sequence

# GPT-2 스타일 사전 토큰화: 축약형 → 글자(한글 포함) → 숫자 → 기호/밑줄 → 공백.
# 조각들을 그대로 이어 붙이면 원문과 정확히 같아진다(테스트에서 확인).
PRETOKEN_PATTERN = re.compile(
    r"'(?:s|t|re|ve|m|ll|d)"
    r"| ?[^\W\d_]+"
    r"| ?\d+"
    r"| ?(?:[^\s\w]|_)+"
    r"|\s+(?!\S)"
    r"|\s+"
)

BASE_VOCAB_SIZE = 256  # 바이트 0~255는 항상 기본 토큰으로 존재한다.


# ---------------------------------------------------------------------------
# 사전 토큰화와 표시용 바이트-유니코드 매핑
# ---------------------------------------------------------------------------
def pretokenize(text: str) -> list[str]:
    """텍스트를 BPE가 세는 단위(조각)로 나눈다. 조각을 이어 붙이면 원문과 같다."""
    if not isinstance(text, str):
        raise TypeError("text는 str이어야 합니다")
    return PRETOKEN_PATTERN.findall(text)


@lru_cache(maxsize=1)
def _bytes_to_unicode_table() -> tuple[dict[int, str], dict[str, int]]:
    """GPT-2식 가역 매핑: 바이트 → 눈에 보이는 유니코드 문자, 그리고 그 역방향."""
    printable = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    byte_values = printable[:]
    char_values = printable[:]
    extra = 0
    for byte in range(256):
        if byte not in printable:
            byte_values.append(byte)
            char_values.append(256 + extra)
            extra += 1
    byte_to_char = {byte: chr(char) for byte, char in zip(byte_values, char_values)}
    char_to_byte = {char: byte for byte, char in byte_to_char.items()}
    return byte_to_char, char_to_byte


def bytes_to_unicode() -> dict[int, str]:
    """바이트 값을 공백·줄바꿈까지 눈에 보이게 표현하는 유니코드 문자로 바꾸는 표."""
    return dict(_bytes_to_unicode_table()[0])


def unicode_to_bytes() -> dict[str, int]:
    """`bytes_to_unicode()`의 역방향 표."""
    return dict(_bytes_to_unicode_table()[1])


def render_bytes(data: bytes) -> str:
    """토큰의 바이트 열을 GPT-2처럼 보이는 문자열로 표시한다(공백은 'Ġ', 줄바꿈은 'Ċ')."""
    table = _bytes_to_unicode_table()[0]
    return "".join(table[byte] for byte in data)


# ---------------------------------------------------------------------------
# 학습 기록
# ---------------------------------------------------------------------------
@dataclass
class TrainingHistory:
    """BPE 학습 과정에서 기록한 수치.

    attributes:
        merges         머지한 (a, b) 쌍 목록. i번째 머지가 토큰 id 256+i 가 된다.
        merge_counts   각 머지 시점의 선택한 쌍 빈도(학습 조각 빈도로 가중한 값).
        token_counts   i번째 머지 직후의 학습 조각 전체 토큰 수. 길이는 len(merges)+1
                       (0번째는 바이트 그대로일 때의 토큰 수).
        num_pretokens        학습 텍스트의 전체 조각 수(중복 포함).
        num_unique_pretokens 중복을 합친 고유 조각 수.
        vocab_sizes          각 머지 직후의 어휘 크기(256 + 머지 수). 길이 len(merges)+1.
        requested_merges     요청한 머지 수.
        min_frequency        머지를 멈추는 최소 쌍 빈도.
        stopped_early        빈도 조건 때문에 요청보다 일찍 멈췄는지.
    """

    merges: list[tuple[int, int]]
    merge_counts: list[int]
    token_counts: list[int]
    vocab_sizes: list[int]
    num_pretokens: int
    num_unique_pretokens: int
    requested_merges: int
    min_frequency: int
    stopped_early: bool


# ---------------------------------------------------------------------------
# BPE 토크나이저
# ---------------------------------------------------------------------------
class BPETokenizer:
    """학습된 머지 목록으로 텍스트를 토큰 ID로 바꾸고 되돌린다.

    어휘는 항상 바이트 0~255(기본)와 머지 토큰 256, 257, ... 로 이뤄진다.
    이전 단계(더 적은 머지)만 필요하면 `snapshot(m)`으로 앞의 m개 머지만 쓰는
    토크나이저를 만든다(학습 한 번으로 어휘 크기별 성능을 잴 수 있다).
    """

    def __init__(self, merges: Iterable[Sequence[int]] = ()):
        self.merges: list[tuple[int, int]] = []
        vocab: dict[int, bytes] = {byte: bytes([byte]) for byte in range(BASE_VOCAB_SIZE)}
        ranks: dict[tuple[int, int], int] = {}
        for index, raw_pair in enumerate(merges):
            pair = tuple(raw_pair)
            if len(pair) != 2:
                raise ValueError(f"머지는 (a, b) 쌍이어야 합니다: {raw_pair!r}")
            a, b = int(pair[0]), int(pair[1])
            if a not in vocab or b not in vocab:
                raise ValueError(
                    f"{index}번째 머지 ({a}, {b})가 아직 없는 토큰을 참조합니다"
                )
            new_id = BASE_VOCAB_SIZE + index
            vocab[new_id] = vocab[a] + vocab[b]
            ranks[(a, b)] = index
            self.merges.append((a, b))
        self.vocab: dict[int, bytes] = vocab
        self._ranks = ranks
        self._chunk_cache: dict[str, tuple[int, ...]] = {}

    # ---- 크기/조회 -------------------------------------------------------
    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def __len__(self) -> int:
        return len(self.vocab)

    def __contains__(self, token_id: object) -> bool:
        return isinstance(token_id, int) and token_id in self.vocab

    @property
    def num_merges(self) -> int:
        return len(self.merges)

    def snapshot(self, num_merges: int) -> "BPETokenizer":
        """앞의 `num_merges`개 머지만 적용한 토크나이저를 돌려준다."""
        if not isinstance(num_merges, int) or isinstance(num_merges, bool):
            raise TypeError("num_merges는 int여야 합니다")
        if num_merges < 0 or num_merges > len(self.merges):
            raise ValueError(
                f"num_merges는 0~{len(self.merges)} 범위여야 합니다: {num_merges}"
            )
        return BPETokenizer(self.merges[:num_merges])

    def token_bytes(self, token_id: int) -> bytes:
        try:
            return self.vocab[token_id]
        except (KeyError, TypeError):
            raise ValueError(f"어휘에 없는 토큰 ID입니다: {token_id!r}") from None

    def token_text(self, token_id: int, errors: str = "replace") -> str:
        """토큰이 나타내는 바이트를 UTF-8 문자열로 읽는다(조각이면 깨진 글자 대체)."""
        return self.token_bytes(token_id).decode("utf-8", errors=errors)

    def render_token(self, token_id: int) -> str:
        """토큰을 GPT-2 표기(공백=Ġ, 줄바꿈=Ċ)로 눈에 보이게 보여준다."""
        return render_bytes(self.token_bytes(token_id))

    # ---- 인코딩/디코딩 ---------------------------------------------------
    def _merge_chunk(self, ids: list[int]) -> list[int]:
        """머지 순서(rank)가 가장 빠른 쌍부터 차례로 합친다."""
        while len(ids) > 1:
            best_pair: tuple[int, int] | None = None
            best_rank = len(self.merges) + 1
            for left, right in zip(ids, ids[1:]):
                rank = self._ranks.get((left, right))
                if rank is not None and rank < best_rank:
                    best_rank = rank
                    best_pair = (left, right)
            if best_pair is None:
                break
            a, b = best_pair
            merged_id = BASE_VOCAB_SIZE + best_rank
            out: list[int] = []
            i = 0
            while i < len(ids):
                if i + 1 < len(ids) and ids[i] == a and ids[i + 1] == b:
                    out.append(merged_id)
                    i += 2
                else:
                    out.append(ids[i])
                    i += 1
            ids = out
        return ids

    def encode_chunk(self, chunk: str) -> list[int]:
        """조각 하나를 토큰 ID 목록으로 바꾼다(같은 조각은 캐시)."""
        if not isinstance(chunk, str):
            raise TypeError("chunk는 str이어야 합니다")
        cached = self._chunk_cache.get(chunk)
        if cached is None:
            ids = self._merge_chunk(list(chunk.encode("utf-8")))
            cached = tuple(ids)
            self._chunk_cache[chunk] = cached
        return list(cached)

    def encode(self, text: str) -> list[int]:
        """텍스트를 토큰 ID 목록으로 인코딩한다."""
        out: list[int] = []
        for chunk in pretokenize(text):
            out.extend(self.encode_chunk(chunk))
        return out

    def decode(self, token_ids: Iterable[int], errors: str = "replace") -> str:
        """토큰 ID 목록을 바이트로 되돌려 UTF-8 문자열로 읽는다."""
        pieces: list[bytes] = []
        for token_id in token_ids:
            if isinstance(token_id, bool) or not isinstance(token_id, int):
                raise ValueError(f"토큰 ID는 int여야 합니다: {token_id!r}")
            try:
                pieces.append(self.vocab[token_id])
            except KeyError:
                raise ValueError(f"어휘에 없는 토큰 ID입니다: {token_id!r}") from None
        return b"".join(pieces).decode("utf-8", errors=errors)

    def tokenize_to_pieces(self, text: str) -> list[str]:
        """인코딩 결과를 GPT-2 표기 문자열 목록으로 돌려준다(디버깅·시각화용)."""
        return [self.render_token(token_id) for token_id in self.encode(text)]


# ---------------------------------------------------------------------------
# BPE 학습
# ---------------------------------------------------------------------------
class _MergeState:
    """머지 후보를 빠르게 고르기 위한 증분 카운터.

    모든 조각을 매 머지마다 다시 세면 O(머지 × 조각 길이)지만, 어떤 쌍이 합쳐질 때
    그 쌍을 품은 조각만 바뀐다. 그래서 바뀐 조각의 옛 쌍 빈도를 빼고 새 쌍 빈도를
    더한 뒤, 갱신된 빈도를 최대 힙에 넣는다. 힙의 오래된 항목은 꺼낼 때 현재 빈도와
    비교해 걸러낸다(지연 삭제).
    """

    def __init__(self, chunk_counts: Counter[str], min_frequency: int):
        self.min_frequency = min_frequency
        self.chunks: list[list[int]] = []
        self.freqs: list[int] = []
        self.pair_counts: dict[tuple[int, int], int] = defaultdict(int)
        self.pair_chunks: dict[tuple[int, int], set[int]] = defaultdict(set)
        self.heap: list[tuple[int, tuple[int, int]]] = []

        for chunk, frequency in chunk_counts.items():
            ids = list(chunk.encode("utf-8"))
            index = len(self.chunks)
            self.chunks.append(ids)
            self.freqs.append(frequency)
            seen: set[tuple[int, int]] = set()
            for pair in zip(ids, ids[1:]):
                self.pair_counts[pair] += frequency
                seen.add(pair)
            for pair in seen:
                self.pair_chunks[pair].add(index)

        self.heap = [
            (-count, pair)
            for pair, count in self.pair_counts.items()
            if count >= min_frequency
        ]
        heapq.heapify(self.heap)

    def best_pair(self) -> tuple[tuple[int, int], int] | None:
        """빈도가 가장 큰 쌍을 꺼낸다. 같으면 사전순으로 작은 쌍."""
        while self.heap:
            negative_count, pair = heapq.heappop(self.heap)
            count = self.pair_counts.get(pair, 0)
            if count == -negative_count and count >= self.min_frequency:
                return pair, count
        return None

    def apply_merge(self, pair: tuple[int, int], new_id: int) -> int:
        """`pair`의 모든 (겹치지 않는, 왼쪽부터) 등장을 new_id로 바꾼다.

        반환값은 학습 조각 전체에서 줄어든 토큰 수.
        """
        a, b = pair
        affected = list(self.pair_chunks.pop(pair, ()))
        saved = 0
        for index in affected:
            word = self.chunks[index]
            if len(word) < 2:
                continue
            frequency = self.freqs[index]
            old_pairs: set[tuple[int, int]] = set()
            for old in zip(word, word[1:]):
                self.pair_counts[old] -= frequency
                old_pairs.add(old)
            for old in old_pairs:
                if old != pair:
                    holders = self.pair_chunks.get(old)
                    if holders is not None:
                        holders.discard(index)

            merged: list[int] = []
            i = 0
            while i < len(word):
                if i + 1 < len(word) and word[i] == a and word[i + 1] == b:
                    merged.append(new_id)
                    i += 2
                else:
                    merged.append(word[i])
                    i += 1
            self.chunks[index] = merged
            saved += frequency * (len(word) - len(merged))

            new_pairs: set[tuple[int, int]] = set()
            for new in zip(merged, merged[1:]):
                self.pair_counts[new] += frequency
                self.pair_chunks[new].add(index)
                new_pairs.add(new)

            # 바뀐 쌍들의 새 빈도를 힙에 넣는다(줄어든 쌍도 다시 넣어야 나중에 후보가 된다).
            for changed in old_pairs | new_pairs:
                count = self.pair_counts.get(changed, 0)
                if count >= self.min_frequency:
                    heapq.heappush(self.heap, (-count, changed))
        # pair 자체는 더 이상 어떤 조각에도 없다.
        self.pair_counts.pop(pair, None)
        return saved


def train_bpe(
    text: str,
    num_merges: int,
    min_frequency: int = 2,
) -> tuple[BPETokenizer, TrainingHistory]:
    """`text`로 바이트 레벨 BPE를 학습한다.

    args:
        text          학습 텍스트(UTF-8).
        num_merges    최대 머지 수. 어휘 크기는 256 + 실제 머지 수.
        min_frequency 최선 쌍의 빈도가 이 값보다 작으면 멈춘다(기본 2).
    returns:
        (tokenizer, history)
    """
    if not isinstance(text, str):
        raise TypeError("text는 str이어야 합니다")
    if not isinstance(num_merges, int) or isinstance(num_merges, bool) or num_merges < 0:
        raise ValueError("num_merges는 0 이상의 int여야 합니다")
    if not isinstance(min_frequency, int) or isinstance(min_frequency, bool) or min_frequency < 1:
        raise ValueError("min_frequency는 1 이상의 int여야 합니다")

    chunks = Counter(pretokenize(text))
    initial_tokens = sum(len(chunk.encode("utf-8")) * frequency for chunk, frequency in chunks.items())

    state = _MergeState(chunks, min_frequency)
    merges: list[tuple[int, int]] = []
    merge_counts: list[int] = []
    token_counts: list[int] = [initial_tokens]
    vocab_sizes: list[int] = [BASE_VOCAB_SIZE]
    total_tokens = initial_tokens
    stopped_early = False

    for step in range(num_merges):
        chosen = state.best_pair()
        if chosen is None:
            stopped_early = True
            break
        pair, count = chosen
        new_id = BASE_VOCAB_SIZE + step
        merges.append(pair)
        merge_counts.append(count)
        total_tokens -= state.apply_merge(pair, new_id)
        token_counts.append(total_tokens)
        vocab_sizes.append(BASE_VOCAB_SIZE + step + 1)

    tokenizer = BPETokenizer(merges)
    history = TrainingHistory(
        merges=merges,
        merge_counts=merge_counts,
        token_counts=token_counts,
        vocab_sizes=vocab_sizes,
        num_pretokens=sum(chunks.values()),
        num_unique_pretokens=len(chunks),
        requested_merges=num_merges,
        min_frequency=min_frequency,
        stopped_early=stopped_early,
    )
    return tokenizer, history


def main() -> None:
    sample = (
        "Byte-level BPE는 한글 '토큰'도 바이트에서 시작합니다. "
        "Day 08에서는 직접 학습해 봅니다."
    )
    tokenizer, history = train_bpe(sample, num_merges=20)
    ids = tokenizer.encode(sample)
    print(f"학습 조각: {history.num_pretokens}개 (고유 {history.num_unique_pretokens}개)")
    print(f"머지 {tokenizer.num_merges}개 → 어휘 {tokenizer.vocab_size}개")
    print(f"토큰 수: {len(sample.encode('utf-8'))}바이트 → {len(ids)}토큰")
    print("조각:", " | ".join(tokenizer.tokenize_to_pieces(sample)))
    print("복원:", tokenizer.decode(ids))
    print("일치:", tokenizer.decode(ids) == sample)


if __name__ == "__main__":
    main()
