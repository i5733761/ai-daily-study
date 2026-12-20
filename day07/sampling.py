"""Day 07 - 디코딩 샘플링: Temperature / Top-k / Top-p.

언어 모델은 위치마다 어휘 크기의 logits(z)를 내놓는다. 다음 토큰을 고르는 방법이
디코딩 전략이고, 여기서는 세 가지 손잡이를 직접 구현한다.

    Temperature T > 0
        p_i = softmax(z_i / T)
        T < 1이면 분포가 뾰족해지고(가장 큰 logit 쪽으로 쏠림), T > 1이면 평평해진다.

    Top-k (k >= 1)
        확률이 가장 큰 k개 토큰만 남기고 나머지는 0으로 (재정규화).

    Top-p / Nucleus (0 < p <= 1)
        확률을 큰 순서로 누적해 누적합이 처음으로 p 이상이 되는 토큰까지 남기고
        나머지는 0으로 (재정규화). 남기는 토큰 수가 분포 모양에 따라 달라진다.

파이프라인 순서(표준):
    logits --(/T)--> softmax --> top-k --> 재정규화 --> top-p --> 재정규화 --> 샘플링
(top-k로 자른 뒤 재정규화한 분포에서 top-p를 적용한다 — HuggingFace 등 구현과 같은 순서)

동점 처리와 경계:
    - 정렬은 (-확률, 인덱스) 순이라 확률이 같으면 인덱스가 작은 토큰이 먼저 남는다.
    - top-k는 k >= 어휘 수이면 아무것도 자르지 않는다.
    - top-p는 p >= 1이면 아무것도 자르지 않고, 가장 큰 확률 토큰 하나는 항상 남는다.
    - 확률이 0인 토큰은 top-p에서 "남긴 토큰"으로 세지 않는다.

NumPy 없이 표준 라이브러리만 쓴다. 난수는 주입한 random.Random 인스턴스로만 뽑아
시드를 고정하면 완전히 재현된다.

실행 예:
    python3 day07/sampling.py
"""

from __future__ import annotations

import math
import random
from typing import Iterable, Sequence


class SamplingError(ValueError):
    """샘플링 인자나 확률분포가 약속과 다를 때 발생한다."""


def _check_finite_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SamplingError(f"{name}은(는) 실수여야 합니다 (받은 값: {value!r})")
    result = float(value)
    if not math.isfinite(result):
        raise SamplingError(f"{name}은(는) 유한한 값이어야 합니다 (받은 값: {value!r})")
    return result


def _check_logits(logits: Iterable[float]) -> list[float]:
    try:
        raw = list(logits)
    except TypeError as exc:
        raise SamplingError("logits는 실수 목록이어야 합니다") from exc
    if not raw:
        raise SamplingError("logits가 비어 있습니다")
    return [_check_finite_float(value, "logits") for value in raw]


def _check_probs(probs: Iterable[float]) -> list[float]:
    try:
        raw = list(probs)
    except TypeError as exc:
        raise SamplingError("probs는 실수 목록이어야 합니다") from exc
    if not raw:
        raise SamplingError("probs가 비어 있습니다")
    checked: list[float] = []
    for value in raw:
        result = _check_finite_float(value, "probs")
        if result < 0.0:
            raise SamplingError(f"probs에는 음수가 들어갈 수 없습니다 (받은 값: {value!r})")
        checked.append(result)
    total = sum(checked)
    if total <= 0.0:
        raise SamplingError("probs의 합이 0보다 커야 합니다")
    return checked


# ---------------------------------------------------------------------------
# Temperature softmax
# ---------------------------------------------------------------------------
def softmax_with_temperature(logits: Iterable[float], temperature: float = 1.0) -> list[float]:
    """p_i = softmax(z_i / T). 수치 안정성을 위해 max(z/T)를 뺀다."""
    t = _check_finite_float(temperature, "temperature")
    if t <= 0.0:
        raise SamplingError(f"temperature는 0보다 커야 합니다 (받은 값: {temperature!r})")
    row = _check_logits(logits)
    scaled = [value / t for value in row]
    top = max(scaled)
    exps = [math.exp(value - top) for value in scaled]
    total = sum(exps)
    if not math.isfinite(total) or total <= 0.0:  # pragma: no cover - 유한한 입력에서는 닿지 않음
        raise SamplingError("softmax의 합이 유효하지 않습니다")
    return [value / total for value in exps]


# ---------------------------------------------------------------------------
# Top-k / Top-p 필터
# ---------------------------------------------------------------------------
def _order_by_probability(probs: Sequence[float]) -> list[int]:
    """확률 내림차순, 동점이면 인덱스 오름차순."""
    return sorted(range(len(probs)), key=lambda index: (-probs[index], index))


def top_k_filter(probs: Iterable[float], k: int) -> list[float]:
    """확률이 가장 큰 k개 토큰만 남기고 나머지는 0으로 만든다(재정규화 전)."""
    checked = _check_probs(probs)
    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise SamplingError(f"top_k는 1 이상의 정수여야 합니다 (받은 값: {k!r})")
    if k >= len(checked):
        return list(checked)
    keep = set(_order_by_probability(checked)[:k])
    return [value if index in keep else 0.0 for index, value in enumerate(checked)]


def top_p_filter(probs: Iterable[float], top_p: float) -> list[float]:
    """누적확률이 처음으로 top_p 이상이 되는 토큰까지 남긴다(재정규화 전)."""
    checked = _check_probs(probs)
    p = _check_finite_float(top_p, "top_p")
    if p <= 0.0 or p > 1.0:
        raise SamplingError(f"top_p는 0보다 크고 1 이하여야 합니다 (받은 값: {top_p!r})")
    if p >= 1.0:
        return list(checked)
    keep = [False] * len(checked)
    cumulative = 0.0
    for index in _order_by_probability(checked):
        if checked[index] <= 0.0:
            break
        keep[index] = True
        cumulative += checked[index]
        if cumulative >= p - 1e-12:
            break
    return [value if keep[index] else 0.0 for index, value in enumerate(checked)]


def _renormalize(probs: Sequence[float]) -> list[float]:
    total = sum(probs)
    if total <= 0.0 or not math.isfinite(total):
        raise SamplingError("재정규화할 확률의 합이 유효하지 않습니다")
    return [value / total for value in probs]


def process_logits(
    logits: Iterable[float],
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
) -> list[float]:
    """logits -> 디코딩 확률분포 (temperature -> top-k -> 재정규화 -> top-p -> 재정규화)."""
    probs = softmax_with_temperature(logits, temperature)
    if top_k is not None:
        probs = _renormalize(top_k_filter(probs, top_k))
    if top_p is not None:
        probs = _renormalize(top_p_filter(probs, top_p))
    return probs


def kept_counts(
    logits: Iterable[float],
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
) -> dict[str, object]:
    """필터 전후의 남은 토큰 수와 원래 분포에서 보존된 확률 질량을 돌려준다."""
    base = softmax_with_temperature(logits, temperature)
    if top_k is not None:
        after_k = _renormalize(top_k_filter(base, top_k))
    else:
        after_k = list(base)
    if top_p is not None:
        after_p = _renormalize(top_p_filter(after_k, top_p))
    else:
        after_p = list(after_k)
    kept_mass = sum(base[i] for i in range(len(base)) if after_p[i] > 0.0)
    return {
        "vocab_size": len(base),
        "kept_by_k": sum(1 for value in after_k if value > 0.0),
        "kept_by_p": sum(1 for value in after_p if value > 0.0),
        "kept_mass_of_base": kept_mass,
    }


# ---------------------------------------------------------------------------
# 샘플링 / 탐욕
# ---------------------------------------------------------------------------
def greedy_token(logits: Iterable[float]) -> int:
    """가장 큰 logit의 인덱스. 동점이면 작은 인덱스."""
    row = _check_logits(logits)
    best_index = 0
    best_value = row[0]
    for index in range(1, len(row)):
        if row[index] > best_value:
            best_value = row[index]
            best_index = index
    return best_index


def sample_from_probs(probs: Iterable[float], rng: random.Random) -> int:
    """주어진 확률분포에서 하나를 뽑는다(역변환법). rng는 random.Random이어야 한다."""
    checked = _check_probs(probs)
    if not isinstance(rng, random.Random):
        raise SamplingError("rng는 random.Random 인스턴스여야 합니다")
    total = sum(checked)
    u = rng.random() * total
    cumulative = 0.0
    last_positive = 0
    for index, value in enumerate(checked):
        if value > 0.0:
            last_positive = index
        cumulative += value
        if u < cumulative:
            return index
    return last_positive  # 부동소수점 오차로 경계를 넘긴 경우


def sample_next_token(
    logits: Iterable[float],
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    rng: random.Random | None = None,
) -> int:
    """logits -> process_logits -> 샘플링 한 번. rng를 주지 않으면 새 난수기로 뽑는다."""
    if rng is None:
        rng = random.Random()
    if not isinstance(rng, random.Random):
        raise SamplingError("rng는 random.Random 인스턴스여야 한다")
    probs = process_logits(logits, temperature=temperature, top_k=top_k, top_p=top_p)
    return sample_from_probs(probs, rng)


# ---------------------------------------------------------------------------
# 분포 통계
# ---------------------------------------------------------------------------
def entropy(probs: Iterable[float]) -> float:
    """섀넌 엔트로피 H(p) = -sum p log p (자연로그, nats). 0인 항은 건너뛴다."""
    checked = _check_probs(probs)
    total = sum(checked)
    if abs(total - 1.0) > 1e-6:
        # probs가 정규화돼 있지 않으면 오해를 막기 위해 오류를 낸다
        raise SamplingError(f"probs의 합이 1이어야 합니다 (받은 값: {total})")
    result = 0.0
    for value in checked:
        if value > 0.0:
            result -= value * math.log(value)
    return max(0.0, result)


def perplexity_from_entropy(ent: float) -> float:
    """exp(H). 분포가 균등하면 어휘 수, one-hot이면 1."""
    value = _check_finite_float(ent, "entropy")
    if value < 0.0:
        raise SamplingError("entropy는 0 이상이어야 합니다")
    return math.exp(value)


def distribution_entropy(probs: Iterable[float]) -> float:
    """정규화 전 확률(합 <= 1)도 받아 정규화한 뒤 엔트로피를 낸다."""
    checked = _check_probs(probs)
    return entropy(_renormalize(checked))


def main() -> None:
    """작은 logits로 temperature·top-k·top-p가 분포를 어떻게 바꾸는지 출력한다."""
    logits = [2.0, 1.5, 1.0, 0.5, -0.5, -1.0, -2.0, -3.0]
    for temperature in (0.3, 1.0, 1.5):
        probs = softmax_with_temperature(logits, temperature)
        ent = entropy(probs)
        print(
            f"T={temperature:>3}: max prob {max(probs):.4f}, 엔트로피 {ent:.4f}, "
            f"perplexity {math.exp(ent):.2f}"
        )
    for top_k in (1, 3, 5):
        probs = process_logits(logits, temperature=1.0, top_k=top_k)
        print(f"top_k={top_k}: 남은 토큰 {sum(1 for p in probs if p > 0)}, argmax {greedy_token(logits)}")
    for top_p in (0.5, 0.9, 0.99):
        probs = process_logits(logits, temperature=1.0, top_p=top_p)
        print(f"top_p={top_p}: 남은 토큰 {sum(1 for p in probs if p > 0)}")

    rng = random.Random(0)
    counts = [0] * len(logits)
    for _ in range(1000):
        counts[sample_next_token(logits, temperature=1.0, rng=rng)] += 1
    print("1,000회 샘플 비율(반올림):", [round(c / 1000, 3) for c in counts])


if __name__ == "__main__":
    main()
