"""Day 08 실험 - 바이트 레벨 BPE 토크나이저: 어휘 크기·압축률·머지 동향·토큰 사용.

말뭉치는 이 저장소의 Day 01~07 `NOTES.md`를 그대로 쓴다(한국어·영어·코드·마크다운이
섞인 약 10만 바이트의 기술 문서, 개인정보 없음). 파일 순서를 고정하고, 줄 단위로
시드 42로 섞어 90%를 학습, 10%를 평가(held-out)로 나눈다.

실험은 네 부분이다.

[1] 어휘 크기 vs 압축률 (vocab_experiment)
    학습 말뭉치로 머지 3000개까지 한 번에 학습한 뒤, 앞의 m개 머지만 쓰는 스냅샷
    (m = 0, 50, ..., 3000)으로 평가 말뭉치를 인코딩한다. 지표:
        bytes/token = 평가 바이트 수 / 토큰 수 (높을수록 압축 잘됨)
        tokens/char, 한국어 단어와 영어 단어의 토큰/글자·토큰/단어
        unseen_chunk_token_fraction: 학습에서 못 본 사전 조각(chunk)에 쓰인 토큰 비율

[2] 기준선 비교 (baseline_experiment)
    같은 학습/평가 분할에서 바이트 그대로(byte-level), 유니코드 문자(CharTokenizer),
    단어(WordTokenizer)를 비교한다. 특히 <unk> 비율과 한·영 단어 OOV를 잰다.

[3] 머지 동향 (merge_dynamics_experiment)
    머지가 진행되며 학습 조각의 토큰 수가 어떻게 줄어드는지, 어떤 쌍이 선택됐는지
    (초기·중간·후기 표본), 가장 긴 토큰, 머지 구간별 성격 분류(완성 한글/비ASCII
    바이트·조각/ASCII 글자·숫자/공백·기호), 그리고 새 문장 3개의 토큰화 예시.

[4] 토큰 사용과 커버리지 (usage_experiment)
    최종 모델(머지 3000)로 평가 말뭉치를 인코딩했을 때의 토큰 빈도 분포(Zipf 형태),
    상위 k개 토큰이 덮는 비율, 토큰 길이(바이트) 분포(어휘 vs 실제 사용량),
    학습에서 본 조각/못 본 조각, 본 단어/못 본 단어의 토큰 수(fertility).

실행:
    python3 day08/experiment.py
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import sys
from collections import Counter
from typing import Sequence

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:  # 스크립트로 단독 실행될 때 day08을 찾기 위해
    sys.path.insert(0, _ROOT)

try:  # 패키지로 import 될 때
    from . import baselines as base
    from . import bpe as bpe_mod
    from .bpe import BASE_VOCAB_SIZE, BPETokenizer, TrainingHistory, pretokenize, train_bpe
except ImportError:  # 저장소 루트가 sys.path에 있을 때 (python3 -m pytest 등)
    import baselines as base  # type: ignore[no-redef]
    import bpe as bpe_mod  # type: ignore[no-redef]
    from bpe import BASE_VOCAB_SIZE, BPETokenizer, TrainingHistory, pretokenize, train_bpe  # type: ignore[no-redef]

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULT_DIR = os.path.join(BASE_DIR, "results")
RESULT_PATH = os.path.join(RESULT_DIR, "day08_results.json")

# 말뭉치: 이 저장소 Day 01~07의 NOTES.md (고정된 과거 파일만 쓴다)
CORPUS_DIRS = (
    "day01_gradient_descent",
    "day02",
    "day03",
    "day04",
    "day05",
    "day06",
    "day07",
)
CORPUS_FILENAME = "NOTES.md"

# 실험 설정
VAL_FRACTION = 0.10
SPLIT_SEED = 42
MAX_MERGES = 3000
MIN_FREQUENCY = 2
MERGE_GRID = (0, 50, 100, 200, 400, 800, 1200, 1600, 2000, 3000)
MILESTONES = (1, 10, 50, 100, 200, 400, 800, 1200, 1600, 2000, 3000)
TOP_K_COVERAGE = (1, 5, 10, 50, 100, 500, 1000, 2000)
MERGE_CATEGORIES = ("hangul", "non_ascii", "ascii_alnum", "space_punct")
MERGE_CATEGORY_LABELS = {
    "hangul": "완성 한글 포함",
    "non_ascii": "비ASCII 바이트·조각",
    "ascii_alnum": "ASCII 글자·숫자",
    "space_punct": "공백·기호",
}
LONGEST_TOKEN_COUNT = 10
TOP_TOKEN_COUNT = 15
RANK_CURVE_POINTS = 200
EXAMPLE_MERGE_BUDGETS = (0, 200, 1200, 3000)
EXAMPLE_SENTENCES = (
    {"label": "한국어", "text": "바이트 레벨 BPE 토크나이저를 직접 구현했습니다."},
    {"label": "English", "text": "Byte-level BPE splits unseen words into subword tokens."},
    {"label": "혼합(코드)", "text": "loss = -log softmax(logits)[target]  # 기울기"},
)

KOREAN_WORD_PATTERN = re.compile(r"[가-힣]+")
ENGLISH_WORD_PATTERN = re.compile(r"[A-Za-z]+")


# ---------------------------------------------------------------------------
# 말뭉치와 분할
# ---------------------------------------------------------------------------
def corpus_files(repo_root: str | None = None) -> list[str]:
    root = repo_root or _ROOT
    paths = [os.path.join(root, directory, CORPUS_FILENAME) for directory in CORPUS_DIRS]
    missing = [path for path in paths if not os.path.isfile(path)]
    if missing:
        raise FileNotFoundError(f"말뭉치 파일이 없습니다: {missing}")
    return paths


def corpus_file_stats(repo_root: str | None = None) -> list[dict[str, object]]:
    root = repo_root or _ROOT
    stats: list[dict[str, object]] = []
    for path in corpus_files(root):
        with open(path, encoding="utf-8") as fh:
            text = fh.read()
        stats.append(
            {
                "path": os.path.relpath(path, root).replace(os.sep, "/"),
                "chars": len(text),
                "bytes": len(text.encode("utf-8")),
                "lines": len(text.split("\n")),
            }
        )
    return stats


def load_corpus(repo_root: str | None = None) -> str:
    """Day 01~07 NOTES.md를 고정 순서로 이어 붙인 말뭉치."""
    texts: list[str] = []
    for path in corpus_files(repo_root):
        with open(path, encoding="utf-8") as fh:
            texts.append(fh.read())
    return "\n\n".join(texts)


def split_train_val(
    text: str,
    val_fraction: float = VAL_FRACTION,
    seed: int = SPLIT_SEED,
) -> tuple[str, str, dict[str, object]]:
    """줄 단위로 섞어 학습/평가 텍스트를 나눈다(같은 seed면 항상 같은 분할)."""
    if not isinstance(text, str):
        raise TypeError("text는 str이어야 합니다")
    if not 0.0 <= val_fraction < 1.0:
        raise ValueError("val_fraction은 0 이상 1 미만이어야 합니다")
    lines = text.split("\n")
    total = len(lines)
    order = list(range(total))
    random.Random(seed).shuffle(order)
    n_val = 0 if total == 0 else int(round(total * val_fraction))
    if total > 0 and val_fraction > 0 and n_val == 0:
        n_val = 1
    val_indices = set(order[:n_val])
    train_lines = [line for index, line in enumerate(lines) if index not in val_indices]
    val_lines = [line for index, line in enumerate(lines) if index in val_indices]
    train_text = "\n".join(train_lines)
    val_text = "\n".join(val_lines)
    info: dict[str, object] = {
        "unit": "line_shuffle",
        "seed": seed,
        "val_fraction": val_fraction,
        "total_lines": total,
        "train_lines": len(train_lines),
        "val_lines": len(val_lines),
        "train_chars": len(train_text),
        "val_chars": len(val_text),
        "train_bytes": len(train_text.encode("utf-8")),
        "val_bytes": len(val_text.encode("utf-8")),
        "train_hangul_syllables": sum(1 for ch in train_text if "\uac00" <= ch <= "\ud7a3"),
        "val_hangul_syllables": sum(1 for ch in val_text if "\uac00" <= ch <= "\ud7a3"),
    }
    return train_text, val_text, info


# ---------------------------------------------------------------------------
# 작은 도우미
# ---------------------------------------------------------------------------
def _safe_div(numerator: float, denominator: float) -> float | None:
    if denominator == 0:
        return None
    return numerator / denominator


def extract_language_words(text: str, language: str) -> list[str]:
    if language == "ko":
        return KOREAN_WORD_PATTERN.findall(text)
    if language == "en":
        return ENGLISH_WORD_PATTERN.findall(text)
    raise ValueError(f"language는 'ko' 또는 'en'이어야 합니다: {language!r}")


def language_token_stats(tokenizer: BPETokenizer, text: str) -> dict[str, object]:
    """평가 텍스트의 한국어 단어/영어 단어를 따로 떼어 토큰 수를 잰다.

    단어 하나를 독립적으로 인코딩한다(사전 토큰화가 단어 경계에서 나뉘므로 실제
    스트림에서도 같은 조각이 된다. 다만 문장 맨 앞 단어의 앞 공백은 빠져 있다).
    """
    result: dict[str, object] = {}
    for language, prefix in (("ko", "ko"), ("en", "en")):
        words = extract_language_words(text, language)
        chars = sum(len(word) for word in words)
        tokens = sum(len(tokenizer.encode(word)) for word in words)
        result[f"{prefix}_words"] = len(words)
        result[f"{prefix}_chars"] = chars
        result[f"{prefix}_tokens"] = tokens
        result[f"{prefix}_tokens_per_char"] = _safe_div(tokens, chars)
        result[f"{prefix}_tokens_per_word"] = _safe_div(tokens, len(words))
    return result


# ---------------------------------------------------------------------------
# [1] 어휘 크기 vs 압축률
# ---------------------------------------------------------------------------
def evaluate_vocab_grid(
    tokenizer: BPETokenizer,
    train_text: str,
    val_text: str,
    merge_grid: Sequence[int] = MERGE_GRID,
) -> list[dict[str, object]]:
    train_bytes = len(train_text.encode("utf-8"))
    val_bytes = len(val_text.encode("utf-8"))
    val_chars = len(val_text)
    if not train_text or not val_text:
        raise ValueError("train_text와 val_text는 비어 있으면 안 됩니다")
    train_chunks = set(pretokenize(train_text))
    val_chunks = Counter(pretokenize(val_text))

    rows: list[dict[str, object]] = []
    for merges in merge_grid:
        snapshot = tokenizer.snapshot(merges)
        train_ids = snapshot.encode(train_text)
        val_ids = snapshot.encode(val_text)
        language_stats = language_token_stats(snapshot, val_text)
        unseen_tokens = sum(
            frequency * len(snapshot.encode_chunk(chunk))
            for chunk, frequency in val_chunks.items()
            if chunk not in train_chunks
        )
        row: dict[str, object] = {
            "merges": merges,
            "vocab_size": snapshot.vocab_size,
            "train_tokens": len(train_ids),
            "val_tokens": len(val_ids),
            "train_bytes_per_token": _safe_div(train_bytes, len(train_ids)),
            "val_bytes_per_token": _safe_div(val_bytes, len(val_ids)),
            "val_tokens_per_byte": _safe_div(len(val_ids), val_bytes),
            "val_tokens_per_char": _safe_div(len(val_ids), val_chars),
            "unseen_chunk_types": sum(1 for chunk in val_chunks if chunk not in train_chunks),
            "unseen_chunk_token_fraction": _safe_div(unseen_tokens, len(val_ids)),
            "roundtrip_ok": snapshot.decode(val_ids) == val_text,
        }
        row.update(language_stats)
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# [2] 기준선 비교
# ---------------------------------------------------------------------------
def run_baseline_experiment(
    train_text: str,
    val_text: str,
    tokenizer: BPETokenizer,
) -> dict[str, object]:
    val_bytes = len(val_text.encode("utf-8"))
    val_chars = len(val_text)
    val_char_types = set(val_text)
    word_tok = base.WordTokenizer.fit(train_text)

    char_tok = base.CharTokenizer.fit(train_text)
    char_ids = char_tok.encode(val_text)
    char_oov_tokens, _ = char_tok.oov_counts(val_text)
    char_oov_types = sum(1 for char in val_char_types if char not in char_tok.char_to_id)

    word_ids = word_tok.encode(val_text)
    word_oov_tokens, word_total = word_tok.oov_counts(val_text)
    word_oov_types, word_total_types = word_tok.oov_type_counts(val_text)
    ko_words = extract_language_words(val_text, "ko")
    en_words = extract_language_words(val_text, "en")
    ko_oov = sum(1 for word in ko_words if word not in word_tok.word_to_id)
    en_oov = sum(1 for word in en_words if word not in word_tok.word_to_id)

    bpe_ids = tokenizer.encode(val_text)

    return {
        "byte_level": {
            "vocab_size": BASE_VOCAB_SIZE,
            "val_tokens": val_bytes,
            "val_tokens_per_byte": 1.0,
            "val_tokens_per_char": _safe_div(val_bytes, val_chars),
            "val_bytes_per_token": 1.0,
            "oov_token_rate": 0.0,
        },
        "char_level": {
            "vocab_size": char_tok.vocab_size,
            "num_chars": char_tok.vocab_size - 1,
            "val_tokens": len(char_ids),
            "val_tokens_per_byte": _safe_div(len(char_ids), val_bytes),
            "val_tokens_per_char": _safe_div(len(char_ids), val_chars),
            "val_bytes_per_token": _safe_div(val_bytes, len(char_ids)),
            "oov_tokens": char_oov_tokens,
            "oov_token_rate": _safe_div(char_oov_tokens, len(char_ids)),
            "oov_types": char_oov_types,
            "oov_type_rate": _safe_div(char_oov_types, len(val_char_types)),
            "roundtrip_ok": char_tok.decode(char_ids) == val_text,
        },
        "word_level": {
            "vocab_size": word_tok.vocab_size,
            "num_words": word_tok.vocab_size - 1,
            "val_tokens": len(word_ids),
            "val_tokens_per_byte": _safe_div(len(word_ids), val_bytes),
            "val_tokens_per_char": _safe_div(len(word_ids), val_chars),
            "val_bytes_per_token": _safe_div(val_bytes, len(word_ids)),
            "oov_tokens": word_oov_tokens,
            "oov_token_rate": _safe_div(word_oov_tokens, word_total),
            "oov_types": word_oov_types,
            "oov_type_rate": _safe_div(word_oov_types, word_total_types),
            "korean_word_oov_rate": _safe_div(ko_oov, len(ko_words)),
            "english_word_oov_rate": _safe_div(en_oov, len(en_words)),
        },
        "bpe": {
            "merges": tokenizer.num_merges,
            "vocab_size": tokenizer.vocab_size,
            "val_tokens": len(bpe_ids),
            "val_tokens_per_byte": _safe_div(len(bpe_ids), val_bytes),
            "val_tokens_per_char": _safe_div(len(bpe_ids), val_chars),
            "val_bytes_per_token": _safe_div(val_bytes, len(bpe_ids)),
            "oov_tokens": 0,
            "oov_token_rate": 0.0,
            "roundtrip_ok": tokenizer.decode(bpe_ids) == val_text,
        },
    }


# ---------------------------------------------------------------------------
# [3] 머지 동향
# ---------------------------------------------------------------------------
def classify_merge_bytes(token_bytes: bytes) -> str:
    """머지로 만들어진 토큰 바이트를 네 성격 중 하나로 분류한다."""
    try:
        text = token_bytes.decode("utf-8")
    except UnicodeDecodeError:
        text = None
    if text is not None and any("\uac00" <= char <= "\ud7a3" for char in text):
        return "hangul"
    if any(byte >= 0x80 for byte in token_bytes):
        return "non_ascii"
    ascii_text = token_bytes.decode("ascii")
    if any(char.isalnum() for char in ascii_text):
        return "ascii_alnum"
    return "space_punct"


def _merge_record(tokenizer: BPETokenizer, history: TrainingHistory, step: int) -> dict[str, object]:
    index = step - 1
    token_id = BASE_VOCAB_SIZE + index
    data = tokenizer.vocab[token_id]
    return {
        "step": step,
        "pair": list(history.merges[index]),
        "count": history.merge_counts[index],
        "token_id": token_id,
        "byte_length": len(data),
        "text": data.decode("utf-8", errors="replace"),
        "repr": bpe_mod.render_bytes(data),
    }


def category_ranges(num_merges: int) -> list[tuple[int, int]]:
    """머지 구간(1부터 시작하는 단계, 양 끝 포함)."""
    if num_merges <= 0:
        return []
    edges = ((1, 100), (101, 500), (501, 1500), (1501, 3000))
    ranges: list[tuple[int, int]] = []
    for start, end_limit in edges:
        if start > num_merges:
            break
        ranges.append((start, min(end_limit, num_merges)))
    if num_merges > 3000:
        ranges.append((3001, num_merges))
    return ranges


def run_merge_dynamics_experiment(
    tokenizer: BPETokenizer,
    history: TrainingHistory,
    milestones: Sequence[int] = MILESTONES,
) -> dict[str, object]:
    total = tokenizer.num_merges
    milestone_records = [
        _merge_record(tokenizer, history, step)
        for step in milestones
        if 1 <= step <= total
    ]
    first_merges = [
        _merge_record(tokenizer, history, step)
        for step in range(1, min(20, total) + 1)
    ]

    longest_ids = sorted(
        range(BASE_VOCAB_SIZE, BASE_VOCAB_SIZE + total),
        key=lambda token_id: (-len(tokenizer.vocab[token_id]), token_id),
    )[:LONGEST_TOKEN_COUNT]
    longest_tokens = []
    for token_id in longest_ids:
        data = tokenizer.vocab[token_id]
        longest_tokens.append(
            {
                "step": token_id - BASE_VOCAB_SIZE + 1,
                "token_id": token_id,
                "byte_length": len(data),
                "text": data.decode("utf-8", errors="replace"),
                "repr": bpe_mod.render_bytes(data),
            }
        )

    overall = {category: 0 for category in MERGE_CATEGORIES}
    range_summaries = []
    for start, end in category_ranges(total):
        counts = {category: 0 for category in MERGE_CATEGORIES}
        for index in range(start - 1, end):
            token_id = BASE_VOCAB_SIZE + index
            category = classify_merge_bytes(tokenizer.vocab[token_id])
            counts[category] += 1
            overall[category] += 1
        range_summaries.append(
            {
                "start": start,
                "end": end,
                "num_merges": end - start + 1,
                "counts": counts,
            }
        )

    return {
        "milestones": milestone_records,
        "first_merges": first_merges,
        "longest_tokens": longest_tokens,
        "category_overall": overall,
        "category_ranges": range_summaries,
        "token_counts": list(history.token_counts),
        "merge_counts": list(history.merge_counts),
        "vocab_sizes": list(history.vocab_sizes),
        "num_pretokens": history.num_pretokens,
        "num_unique_pretokens": history.num_unique_pretokens,
        "min_frequency": history.min_frequency,
        "stopped_early": history.stopped_early,
    }


def tokenize_examples(
    tokenizer: BPETokenizer,
    budgets: Sequence[int] = EXAMPLE_MERGE_BUDGETS,
    sentences: Sequence[dict[str, str]] = EXAMPLE_SENTENCES,
) -> list[dict[str, object]]:
    for merges in budgets:
        if merges < 0 or merges > tokenizer.num_merges:
            raise ValueError(
                f"예시 머지 예산은 0~{tokenizer.num_merges} 범위여야 합니다: {merges}"
            )
    examples: list[dict[str, object]] = []
    for sentence in sentences:
        text = sentence["text"]
        snapshots = []
        for merges in budgets:
            snapshot = tokenizer.snapshot(merges)
            ids = snapshot.encode(text)
            snapshots.append(
                {
                    "merges": merges,
                    "vocab_size": snapshot.vocab_size,
                    "token_count": len(ids),
                    "roundtrip_ok": snapshot.decode(ids) == text,
                    "pieces_repr": [snapshot.render_token(token_id) for token_id in ids],
                    "pieces_text": [snapshot.token_text(token_id) for token_id in ids],
                }
            )
        examples.append(
            {
                "label": sentence["label"],
                "text": text,
                "bytes": len(text.encode("utf-8")),
                "chars": len(text),
                "snapshots": snapshots,
            }
        )
    return examples


# ---------------------------------------------------------------------------
# [4] 토큰 사용과 커버리지
# ---------------------------------------------------------------------------
def zipf_slope(frequencies: Sequence[int]) -> float | None:
    """log10(순위)에 대한 log10(빈도)의 최소제곱 기울기."""
    points = [
        (math.log10(rank), math.log10(count))
        for rank, count in enumerate(frequencies, start=1)
        if count > 0
    ]
    if len(points) < 2:
        return None
    mean_x = sum(x for x, _ in points) / len(points)
    mean_y = sum(y for _, y in points) / len(points)
    denominator = sum((x - mean_x) ** 2 for x, _ in points)
    if denominator == 0:
        return None
    numerator = sum((x - mean_x) * (y - mean_y) for x, y in points)
    return numerator / denominator


def _length_histogram(lengths: Sequence[int]) -> list[int]:
    if not lengths:
        return []
    maximum = max(lengths)
    counts = [0] * maximum
    for length in lengths:
        counts[length - 1] += 1
    return counts


def run_usage_experiment(
    tokenizer: BPETokenizer,
    train_text: str,
    val_text: str,
) -> dict[str, object]:
    val_ids = tokenizer.encode(val_text)
    frequencies = Counter(val_ids)
    total_tokens = len(val_ids)
    ranked = frequencies.most_common()

    top_tokens = [
        {
            "token_id": token_id,
            "repr": tokenizer.render_token(token_id),
            "text": tokenizer.token_text(token_id),
            "byte_length": len(tokenizer.vocab[token_id]),
            "count": count,
            "share": _safe_div(count, total_tokens),
        }
        for token_id, count in ranked[:TOP_TOKEN_COUNT]
    ]

    coverage = []
    for k in TOP_K_COVERAGE:
        k_eff = min(k, len(ranked))
        covered = sum(count for _, count in ranked[:k_eff])
        coverage.append(
            {
                "k": k,
                "k_effective": k_eff,
                "covered_tokens": covered,
                "coverage": _safe_div(covered, total_tokens),
            }
        )

    rank_curve = [count for _, count in ranked[:RANK_CURVE_POINTS]]
    usage_lengths: list[int] = []
    for token_id, count in ranked:
        usage_lengths.extend([len(tokenizer.vocab[token_id])] * count)
    vocab_lengths = [len(data) for data in tokenizer.vocab.values()]

    train_chunks = set(pretokenize(train_text))
    val_chunks = Counter(pretokenize(val_text))
    chunk_groups = {"seen": [], "unseen": []}
    for chunk, frequency in val_chunks.items():
        group = "seen" if chunk in train_chunks else "unseen"
        chunk_groups[group].append((chunk, frequency))
    chunk_stats: dict[str, object] = {}
    for group in ("seen", "unseen"):
        entries = chunk_groups[group]
        occurrences = sum(frequency for _, frequency in entries)
        tokens = sum(
            len(tokenizer.encode_chunk(chunk)) * frequency for chunk, frequency in entries
        )
        raw_bytes = sum(len(chunk.encode("utf-8")) * frequency for chunk, frequency in entries)
        chunk_stats[group] = {
            "chunk_types": len(entries),
            "occurrences": occurrences,
            "tokens": tokens,
            "tokens_per_chunk": _safe_div(tokens, occurrences),
            "bytes_per_token": _safe_div(raw_bytes, tokens),
        }

    word_stats: dict[str, object] = {}
    for language in ("ko", "en"):
        train_word_set = set(extract_language_words(train_text, language))
        val_words = extract_language_words(val_text, language)
        language_total_tokens = sum(len(tokenizer.encode(word)) for word in val_words)
        for group, predicate in (
            ("seen", lambda word: word in train_word_set),
            ("unseen", lambda word: word not in train_word_set),
        ):
            words = [word for word in val_words if predicate(word)]
            chars = sum(len(word) for word in words)
            tokens = sum(len(tokenizer.encode(word)) for word in words)
            word_stats[f"{language}_{group}"] = {
                "words": len(words),
                "chars": chars,
                "tokens": tokens,
                "tokens_per_word": _safe_div(tokens, len(words)),
                "tokens_per_char": _safe_div(tokens, chars),
                "share_of_language_tokens": _safe_div(tokens, language_total_tokens),
            }

    return {
        "merges": tokenizer.num_merges,
        "vocab_size": tokenizer.vocab_size,
        "val_tokens": total_tokens,
        "unique_tokens_used": len(frequencies),
        "used_vocab_fraction": _safe_div(len(frequencies), tokenizer.vocab_size),
        "top_tokens": top_tokens,
        "coverage": coverage,
        "rank_frequency": rank_curve,
        "zipf_slope": zipf_slope(rank_curve),
        "vocab_length_histogram": _length_histogram(vocab_lengths),
        "usage_length_histogram": _length_histogram(usage_lengths),
        "chunk_stats": chunk_stats,
        "word_stats": word_stats,
        "roundtrip_ok": tokenizer.decode(val_ids) == val_text,
    }


def check_determinism(train_text: str, num_merges: int, min_frequency: int = MIN_FREQUENCY) -> bool:
    """같은 입력으로 두 번 학습했을 때 머지 목록이 완전히 같은지."""
    first, _ = train_bpe(train_text, num_merges, min_frequency)
    second, _ = train_bpe(train_text, num_merges, min_frequency)
    return first.merges == second.merges


# ---------------------------------------------------------------------------
# 저장과 출력
# ---------------------------------------------------------------------------
def _round(value: float, sig: int = 6) -> float | None:
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    if value == 0.0:
        return 0.0
    exponent = math.floor(math.log10(abs(value)))
    decimals = max(sig - 1 - exponent, 0)
    return round(value, min(decimals, 15))


def _clean(obj: object) -> object:
    if isinstance(obj, dict):
        return {key: _clean(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [_clean(value) for value in obj]
    if isinstance(obj, (str, bool)):
        return obj
    if isinstance(obj, int):
        return obj
    if isinstance(obj, float):
        return _round(obj)
    return obj


def save_results(payload: dict[str, object], path: str = RESULT_PATH) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(_clean(payload), fh, ensure_ascii=False, indent=2)
    return path


def format_vocab_table(rows: Sequence[dict[str, object]]) -> str:
    lines = [
        "| 머지 | 어휘 | 평가 B/T | 학습 B/T | 평가 tok/char | 한 tok/char | 영 tok/char | unseen토큰비율 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        lines.append(
            "| {merges} | {vocab_size} | {vbt:.3f} | {tbt:.3f} | {tpc:.3f} | {kpc:.3f} | {epc:.3f} | {unseen:.3f} |".format(
                merges=row["merges"],
                vocab_size=row["vocab_size"],
                vbt=row["val_bytes_per_token"],
                tbt=row["train_bytes_per_token"],
                tpc=row["val_tokens_per_char"],
                kpc=row["ko_tokens_per_char"],
                epc=row["en_tokens_per_char"],
                unseen=row["unseen_chunk_token_fraction"],
            )
        )
    return "\n".join(lines)


def main() -> None:
    print("[말뭉치] Day 01~07 NOTES.md")
    file_stats = corpus_file_stats()
    corpus_text = load_corpus()
    for item in file_stats:
        print(f"    {item['path']}: {item['chars']:,}자 / {item['bytes']:,}바이트")
    print(f"    합계: {len(corpus_text):,}자 / {len(corpus_text.encode('utf-8')):,}바이트")
    print()

    train_text, val_text, split_info = split_train_val(corpus_text)
    print(
        f"[분할] 시드 {split_info['seed']} 줄 섞기, 평가 {split_info['val_fraction']:.0%} → "
        f"학습 {split_info['train_lines']}줄({split_info['train_bytes']:,}B), "
        f"평가 {split_info['val_lines']}줄({split_info['val_bytes']:,}B)"
    )
    print()

    print(f"[학습] 최대 머지 {MAX_MERGES}, min_frequency {MIN_FREQUENCY}, 시드 없음(결정적)")
    tokenizer, history = train_bpe(train_text, MAX_MERGES, MIN_FREQUENCY)
    print(
        f"    머지 {tokenizer.num_merges}개 → 어휘 {tokenizer.vocab_size}개, "
        f"학습 토큰 {history.token_counts[0]:,} → {history.token_counts[-1]:,}"
    )
    print()

    print("[1] 어휘 크기 vs 압축률 (평가 말뭉치)")
    vocab_rows = evaluate_vocab_grid(tokenizer, train_text, val_text)
    print(format_vocab_table(vocab_rows))
    print()

    print("[2] 기준선 비교")
    baselines = run_baseline_experiment(train_text, val_text, tokenizer)
    for name, stats in baselines.items():
        print(f"    {name}: {stats}")
    print()

    print("[3] 머지 동향")
    merge_dynamics = run_merge_dynamics_experiment(tokenizer, history)
    for record in merge_dynamics["milestones"]:
        print(
            f"    머지 {record['step']:>4}: 빈도 {record['count']:>5} "
            f"토큰={record['repr']!r} ({record['byte_length']}B)"
        )
    examples = tokenize_examples(tokenizer)
    merge_dynamics["examples"] = examples
    print()

    print("[4] 토큰 사용과 커버리지")
    usage = run_usage_experiment(tokenizer, train_text, val_text)
    print(
        f"    평가 토큰 {usage['val_tokens']:,}, 사용된 토큰 종류 {usage['unique_tokens_used']:,}"
        f" / 어휘 {usage['vocab_size']:,} ({usage['used_vocab_fraction']:.3f}), "
        f"Zipf 기울기 {usage['zipf_slope']:.3f}"
    )
    for item in usage["coverage"]:
        print(f"    상위 {item['k']:>4}개 토큰 커버리지: {item['coverage']:.4f}")
    deterministic = check_determinism(train_text, MAX_MERGES, MIN_FREQUENCY)
    print(f"    결정적 재현: {deterministic}")
    print()

    payload: dict[str, object] = {
        "day": 8,
        "date": "2026-12-21",
        "tokenizer_config": {
            "base_vocab_size": BASE_VOCAB_SIZE,
            "max_merges": MAX_MERGES,
            "min_frequency": MIN_FREQUENCY,
            "val_fraction": VAL_FRACTION,
            "split_seed": SPLIT_SEED,
            "pretoken_pattern": bpe_mod.PRETOKEN_PATTERN.pattern,
            "merge_tiebreak": "highest count, then lexicographically smallest pair",
        },
        "corpus": {
            "files": file_stats,
            "total_chars": len(corpus_text),
            "total_bytes": len(corpus_text.encode("utf-8")),
        },
        "split": split_info,
        "vocab_experiment": vocab_rows,
        "baseline_experiment": baselines,
        "merge_dynamics_experiment": merge_dynamics,
        "usage_experiment": usage,
        "deterministic": deterministic,
    }
    path = save_results(payload)
    print(f"결과 저장: {os.path.relpath(path, os.getcwd())}")


if __name__ == "__main__":
    main()
