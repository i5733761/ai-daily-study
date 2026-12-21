"""Day 08 - 비교용 기준 토크나이저: 문자 수준(CharTokenizer)과 단어 수준(WordTokenizer).

바이트 레벨 BPE가 얼마나 압축하는지, 미등록 토큰(<unk>) 문제를 어떻게 없애는지
비교하기 위한 아주 단순한 기준선이다.

- `CharTokenizer`: 학습 텍스트에 나온 유니코드 문자(코드 포인트) 하나가 토큰 하나.
  한글 음절 하나도 1토큰이라 토큰 수는 적어 보이지만, 처음 보는 문자는 전부 <unk>가 된다.
- `WordTokenizer`: 글자 뭉치·숫자 뭉치·기호 뭉치를 단어로 본다. 토큰 수는 가장 적지만
  처음 보는 단어는 전부 <unk>가 된다.
- 바이트 레벨 BPE: 기본 어휘가 바이트 256개라 <unk>가 원리적으로 없다(모든 것은
  결국 바이트로 표현된다). 대신 더 많은 토큰이 들 수 있다.

모두 표준 라이브러리만 쓴다.
"""

from __future__ import annotations

import re
from collections import Counter

UNK_TOKEN = "<unk>"

# 단어 수준 기준선의 분리 규칙: 글자(한글 포함) 뭉치 | 숫자 뭉치 | 기호/밑줄 뭉치.
# 공백은 토큰에서 빠진다(단어 수준 기준선은 공백을 따로 세지 않는다).
WORD_PATTERN = re.compile(r"[^\W\d_]+|\d+|(?:_|[^\s\w])+")


def tokenize_words(text: str) -> list[str]:
    """단어 수준 기준선이 텍스트를 나누는 방식."""
    if not isinstance(text, str):
        raise TypeError("text는 str이어야 합니다")
    return WORD_PATTERN.findall(text)


class CharTokenizer:
    """학습 텍스트의 유니코드 문자를 사전으로 쓰는 문자 수준 토크나이저."""

    def __init__(self, chars: list[str] | tuple[str, ...] | set[str]):
        ordered = sorted(set(chars))
        self.id_to_char: dict[int, str] = {0: UNK_TOKEN}
        self.char_to_id: dict[str, int] = {}
        for index, char in enumerate(ordered, start=1):
            if len(char) != 1:
                raise ValueError(f"문자 토크나이저의 어휘는 길이 1인 문자여야 합니다: {char!r}")
            self.id_to_char[index] = char
            self.char_to_id[char] = index
        self.unk_id = 0

    @classmethod
    def fit(cls, text: str) -> "CharTokenizer":
        if not isinstance(text, str):
            raise TypeError("text는 str이어야 합니다")
        return cls(list(set(text)))

    @property
    def vocab_size(self) -> int:
        return len(self.id_to_char)

    def __len__(self) -> int:
        return len(self.id_to_char)

    def encode(self, text: str) -> list[int]:
        if not isinstance(text, str):
            raise TypeError("text는 str이어야 합니다")
        return [self.char_to_id.get(char, self.unk_id) for char in text]

    def decode(self, token_ids: list[int]) -> str:
        pieces: list[str] = []
        for token_id in token_ids:
            if token_id not in self.id_to_char:
                raise ValueError(f"어휘에 없는 토큰 ID입니다: {token_id!r}")
            pieces.append(self.id_to_char[token_id])
        return "".join(pieces)

    def oov_counts(self, text: str) -> tuple[int, int]:
        """(미등록 토큰 수, 전체 토큰 수)."""
        total = len(text)
        oov = sum(1 for char in text if char not in self.char_to_id)
        return oov, total


class WordTokenizer:
    """학습 텍스트의 단어(글자·숫자·기호 뭉치)를 사전으로 쓰는 단어 수준 토크나이저."""

    def __init__(self, words: list[str] | tuple[str, ...] | set[str]):
        ordered = sorted(set(words))
        self.id_to_word: dict[int, str] = {0: UNK_TOKEN}
        self.word_to_id: dict[str, int] = {}
        for index, word in enumerate(ordered, start=1):
            if not word or any(char.isspace() for char in word):
                raise ValueError(f"단어 토큰은 공백이 아닌 비어 있지 않은 문자열이어야 합니다: {word!r}")
            self.id_to_word[index] = word
            self.word_to_id[word] = index
        self.unk_id = 0

    @classmethod
    def fit(cls, text: str) -> "WordTokenizer":
        if not isinstance(text, str):
            raise TypeError("text는 str이어야 합니다")
        return cls(tokenize_words(text))

    @property
    def vocab_size(self) -> int:
        return len(self.id_to_word)

    def __len__(self) -> int:
        return len(self.id_to_word)

    def encode(self, text: str) -> list[int]:
        return [self.word_to_id.get(word, self.unk_id) for word in tokenize_words(text)]

    def decode(self, token_ids: list[int]) -> str:
        pieces: list[str] = []
        for token_id in token_ids:
            if token_id not in self.id_to_word:
                raise ValueError(f"어휘에 없는 토큰 ID입니다: {token_id!r}")
            pieces.append(self.id_to_word[token_id])
        return " ".join(pieces)

    def oov_counts(self, text: str) -> tuple[int, int]:
        """(미등록 토큰 수, 전체 토큰 수)."""
        words = tokenize_words(text)
        oov = sum(1 for word in words if word not in self.word_to_id)
        return oov, len(words)

    def oov_type_counts(self, text: str) -> tuple[int, int]:
        """(미등록 토큰 종류 수, 전체 토큰 종류 수)."""
        types = set(tokenize_words(text))
        oov_types = sum(1 for word in types if word not in self.word_to_id)
        return oov_types, len(types)


def token_frequency(tokens: list[str]) -> Counter[str]:
    """조각 목록의 빈도표(기준선 분석용 도우미)."""
    return Counter(tokens)


def main() -> None:
    train = "안녕 세상 hello world 안녕"
    test = "안녕 세상 hello brave new world"
    char_tok = CharTokenizer.fit(train)
    word_tok = WordTokenizer.fit(train)
    print("CharTokenizer vocab:", char_tok.vocab_size, "OOV:", char_tok.oov_counts(test))
    print("WordTokenizer vocab:", word_tok.vocab_size, "OOV:", word_tok.oov_counts(test))
    print("단어 토큰:", tokenize_words(test))


if __name__ == "__main__":
    main()
