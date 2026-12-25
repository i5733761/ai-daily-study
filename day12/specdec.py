"""Day 12 - Speculative Decoding의 확률 이론과 검증 규칙.

이 파일은 모델에 의존하지 않는 순수 함수만 담는다(표준 라이브러리만 사용).

핵심 두 가지
------------
1. **Lossless rejection sampling** (Leviathan et al. 2023, Chen et al. 2023)
   target 분포 p, draft 분포 q가 있을 때:

       x ~ q 로 뽑고,  u ~ U(0,1) < min(1, p(x)/q(x)) 이면 x를 수락.
       거절하면  residual = normalize(max(0, p - q)) 에서 다시 뽑는다.

   이 규칙이 내놓는 토큰 분포는 정확히 p다(근사가 아님):

       P(X = x) = min(p(x), q(x)) + (1 - Σ min(p, q)) · residual(x) = p(x)

   한 스텝의 수락 확률은 a = Σ min(p, q) = 1 - TV(p, q)다.

2. **기대 토큰 수와 속도의 산술**
   γ개 초안을 검증하면 한 번의 반복에서 기대 토큰 수는
       E[N] = Σ_{i=0}^{γ} a^i = (1 - a^{γ+1}) / (1 - a)
   (초안은 수락 확률 a로 i번 연속 통과해야 i+1번째까지 가므로).
   "한 번의 target 검증 호출"이 γ개 초안을 병렬로 처리한다고 보고 호출 비용을 1이라 두면
       speedup(γ) = E[N] / (1 + γ·r)      (r = draft 한 토큰 비용 / target 검증 호출 비용)
   로 절약 조건은 r < (E[N] - 1) / γ = breakeven_draft_cost.
   target이 계산하는 토큰 위치 수는 (γ+1)/E[N]배로 **오히려 늘어난다** — speculative decoding은
   계산량을 줄이는 장치가 아니라 순차 디코딩 스텝 수를 줄이는 지연 시간 장치다.
"""

from __future__ import annotations

import math
import random
from typing import Iterable, Sequence

PROB_TOLERANCE = 1e-6


class SpecDecError(ValueError):
    """speculative decoding 인자나 확률분포가 약속과 다를 때 발생한다."""


# ---------------------------------------------------------------------------
# 입력 검사
# ---------------------------------------------------------------------------
def _check_finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SpecDecError(f"{name}은(는) 실수여야 합니다 (받은 값: {value!r})")
    result = float(value)
    if not math.isfinite(result):
        raise SpecDecError(f"{name}은(는) 유한한 값이어야 합니다 (받은 값: {value!r})")
    return result


def check_distribution(probs: Iterable[float], name: str = "probs") -> list[float]:
    """확률분포(원소 ≥ 0, 합 = 1 ± 1e-6)를 검증해 실수 목록으로 돌려준다."""
    try:
        raw = list(probs)
    except TypeError as exc:
        raise SpecDecError(f"{name}은(는) 실수 목록이어야 합니다") from exc
    if not raw:
        raise SpecDecError(f"{name}가 비어 있습니다")
    checked: list[float] = []
    for value in raw:
        result = _check_finite(value, name)
        if result < 0.0:
            raise SpecDecError(f"{name}에는 음수가 들어갈 수 없습니다 (받은 값: {value!r})")
        checked.append(result)
    total = sum(checked)
    if abs(total - 1.0) > PROB_TOLERANCE:
        raise SpecDecError(f"{name}의 합이 1이 아닙니다 (합: {total!r})")
    return checked


def check_pair(p: Iterable[float], q: Iterable[float]) -> tuple[list[float], list[float]]:
    """길이가 같은 두 분포 (p, q)를 검증한다."""
    p_list = check_distribution(p, "p")
    q_list = check_distribution(q, "q")
    if len(p_list) != len(q_list):
        raise SpecDecError(f"p와 q의 길이가 다릅니다 ({len(p_list)} != {len(q_list)})")
    return p_list, q_list


def check_gamma(gamma: object) -> int:
    """초안 개수 γ는 1 이상의 정수여야 한다."""
    if isinstance(gamma, bool) or not isinstance(gamma, int) or gamma < 1:
        raise SpecDecError(f"gamma는 1 이상의 정수여야 합니다 (받은 값: {gamma!r})")
    return gamma


def check_probability(value: object, name: str = "accept_prob") -> float:
    """[0, 1] 사이의 확률."""
    result = _check_finite(value, name)
    if result < 0.0 or result > 1.0:
        raise SpecDecError(f"{name}은(는) 0 이상 1 이하여야 합니다 (받은 값: {value!r})")
    return result


def check_cost_ratio(value: object, name: str = "draft_cost_ratio") -> float:
    """draft/target 비용 비율 r은 0 이상."""
    result = _check_finite(value, name)
    if result < 0.0:
        raise SpecDecError(f"{name}은(는) 0 이상이어야 합니다 (받은 값: {value!r})")
    return result


def check_rng(rng: object) -> random.Random:
    if not isinstance(rng, random.Random):
        raise SpecDecError("rng는 random.Random 인스턴스여야 합니다")
    return rng


# ---------------------------------------------------------------------------
# 분포 거리와 수락 확률
# ---------------------------------------------------------------------------
def total_variation(p: Sequence[float], q: Sequence[float]) -> float:
    """TV(p, q) = 0.5 · Σ |p - q|."""
    return 0.5 * sum(abs(a - b) for a, b in zip(p, q))


def kl_divergence(p: Sequence[float], q: Sequence[float]) -> float:
    """KL(p || q) (nats). p_i > 0인데 q_i = 0이면 +inf."""
    total = 0.0
    for pi, qi in zip(p, q):
        if pi <= 0.0:
            continue
        if qi <= 0.0:
            return math.inf
        total += pi * math.log(pi / qi)
    return total


def acceptance_probability(p: Sequence[float], q: Sequence[float]) -> float:
    """한 초안을 수락할 확률 a = Σ min(p, q) = 1 - TV(p, q)."""
    return sum(min(pi, qi) for pi, qi in zip(p, q))


def residual_distribution(p: Sequence[float], q: Sequence[float]) -> list[float]:
    """거절 시 뽑는 분포 normalize(max(0, p - q)).

    p = q이면 분포가 없으므로(거절이 일어나지 않음) 오류를 낸다.
    """
    raw = [max(0.0, pi - qi) for pi, qi in zip(p, q)]
    total = sum(raw)
    if total <= 1e-15:
        raise SpecDecError("p와 q가 같아 residual 분포가 없습니다 (거절이 일어나지 않는 경우)")
    return [value / total for value in raw]


def accepted_distribution(p: Sequence[float], q: Sequence[float]) -> list[float]:
    """수락된 토큰만 모았을 때의 분포 normalize(min(p, q)) — p와 다르다(편향)."""
    raw = [min(pi, qi) for pi, qi in zip(p, q)]
    total = sum(raw)
    if total <= 0.0:
        raise SpecDecError("수락 질량 Σ min(p, q)이 0입니다")
    return [value / total for value in raw]


def exact_output_distribution(p: Sequence[float], q: Sequence[float]) -> list[float]:
    """거절 샘플링 규칙이 내놓는 토큰의 정확한 분포.

    한 번의 시도(q에서 뽑아 수락/거절 후 residual에서 뽑기)로 나오는 분포:
        min(p, q) + (1 - a) · residual,   a = Σ min(p, q)
    """
    p_list, q_list = check_pair(p, q)
    a = acceptance_probability(p_list, q_list)
    if a >= 1.0 - 1e-15:
        return [min(pi, qi) for pi, qi in zip(p_list, q_list)]
    residual = residual_distribution(p_list, q_list)
    return [min(pi, qi) + (1.0 - a) * ri for pi, qi, ri in zip(p_list, q_list, residual)]


def sample_from_probs(probs: Sequence[float], rng: random.Random) -> int:
    """역변환법으로 분포에서 토큰 하나를 뽑는다."""
    check_rng(rng)
    u = rng.random() * sum(probs)
    cumulative = 0.0
    last_positive = 0
    for index, value in enumerate(probs):
        if value > 0.0:
            last_positive = index
        cumulative += value
        if u < cumulative:
            return index
    return last_positive  # 부동소수점 경계 넘김


def rejection_sample(
    p: Sequence[float], q: Sequence[float], rng: random.Random
) -> tuple[int, bool]:
    """초안 q에서 뽑고 p로 검사하는 거절 샘플링 한 토큰.

    반환: (토큰, 수락 여부). 수락했으면 q에서 뽑은 토큰이 그대로, 거절했으면
    residual(max(0, p - q))에서 새로 뽑은 토큰이다.
    """
    p_list, q_list = check_pair(p, q)
    check_rng(rng)
    draft = sample_from_probs(q_list, rng)
    q_d = q_list[draft]
    if q_d <= 0.0:  # pragma: no cover - q에서 뽑힌 토큰의 질량은 항상 > 0
        raise SpecDecError("q에서 뽑힌 토큰의 확률이 0입니다")
    threshold = min(1.0, p_list[draft] / q_d)
    if rng.random() < threshold:
        return draft, True
    residual = residual_distribution(p_list, q_list)
    return sample_from_probs(residual, rng), False


# ---------------------------------------------------------------------------
# 검증 규칙 (분포 목록 -> 내놓는 토큰 목록)
# ---------------------------------------------------------------------------
def verify_sampling(
    p_list: Sequence[Sequence[float]],
    q_list: Sequence[Sequence[float]],
    draft_tokens: Sequence[int],
    rng: random.Random,
) -> tuple[list[int], int]:
    """γ개 초안을 lossless rejection sampling으로 검증한다.

    p_list: [p_0, ..., p_γ] — 접두사 뒤, 그리고 초안 i개를 붙인 뒤의 target 분포 (γ+1개)
    q_list: [q_0, ..., q_{γ-1}] — 같은 자리의 draft 분포 (γ개)
    반환: (내놓는 토큰 목록, 수락한 초안 수 k). 내놓는 토큰 수는 항상 k + 1개다.
    """
    check_rng(rng)
    gamma = len(draft_tokens)
    if gamma < 1:
        raise SpecDecError("draft_tokens는 1개 이상이어야 합니다")
    if len(p_list) != gamma + 1:
        raise SpecDecError(f"p_list는 γ+1={gamma + 1}개여야 합니다 (받은 값: {len(p_list)})")
    if len(q_list) != gamma:
        raise SpecDecError(f"q_list는 γ={gamma}개여야 합니다 (받은 값: {len(q_list)})")

    accepted: list[int] = []
    for i, draft in enumerate(draft_tokens):
        p = check_distribution(p_list[i], f"p_list[{i}]")
        q = check_distribution(q_list[i], f"q_list[{i}]")
        if len(p) != len(q):
            raise SpecDecError(f"p_list[{i}]와 q_list[{i}]의 길이가 다릅니다")
        if isinstance(draft, bool) or not isinstance(draft, int) or not (0 <= draft < len(q)):
            raise SpecDecError(f"draft_tokens[{i}]가 어휘 범위 밖입니다 (받은 값: {draft!r})")
        q_d = q[draft]
        if q_d <= 0.0:
            raise SpecDecError(f"draft_tokens[{i}]의 draft 확률이 0입니다 — 표본이 나올 수 없습니다")
        if rng.random() < min(1.0, p[draft] / q_d):
            accepted.append(draft)
            continue
        # 첫 거절: residual에서 새 토큰을 뽑아 내놓고 끝낸다
        residual = residual_distribution(p, q)
        return accepted + [sample_from_probs(residual, rng)], i
    # 초안 γ개를 모두 수락: p_γ에서 보너스 토큰 하나를 뽑는다
    bonus = sample_from_probs(check_distribution(p_list[-1], "p_list[-1]"), rng)
    return accepted + [bonus], gamma


def verify_greedy(
    target_greedy: Sequence[int], draft_tokens: Sequence[int]
) -> tuple[list[int], int]:
    """탐욕 검증: draft 토큰이 target argmax와 같은 동안만 수락한다.

    target_greedy: [g_0, ..., g_γ] — 각 자리의 target argmax (γ+1개)
    반환: (내놓는 토큰 목록, 수락한 초안 수 k). 내놓는 토큰 수는 k + 1개고,
    결과는 항상 target 탐욕 디코딩과 정확히 같은 토큰열이다.
    """
    gamma = len(draft_tokens)
    if not isinstance(target_greedy, Sequence) or len(target_greedy) != gamma + 1:
        raise SpecDecError(f"target_greedy는 γ+1={gamma + 1}개여야 합니다")
    for i, draft in enumerate(draft_tokens):
        if isinstance(draft, bool) or not isinstance(draft, int):
            raise SpecDecError(f"draft_tokens[{i}]는 정수여야 합니다 (받은 값: {draft!r})")
        if draft == target_greedy[i]:
            continue
        return list(draft_tokens[:i]) + [target_greedy[i]], i
    return list(draft_tokens) + [target_greedy[-1]], gamma


# ---------------------------------------------------------------------------
# 기대 토큰 수와 속도 산술
# ---------------------------------------------------------------------------
def expected_tokens(accept_prob: float, gamma: object) -> float:
    """한 번의 반복(γ개 초안 검증)이 내놓는 기대 토큰 수 E[N] = Σ_{i=0}^{γ} a^i."""
    a = check_probability(accept_prob)
    g = check_gamma(gamma)
    if a >= 1.0:
        return float(g + 1)
    return (1.0 - a ** (g + 1)) / (1.0 - a)


def expected_accepted(accept_prob: float, gamma: object) -> float:
    """반복당 기대 수락 수 = E[N] - 1."""
    return expected_tokens(accept_prob, gamma) - 1.0


def target_positions_per_token(accept_prob: float, gamma: object) -> float:
    """내놓는 토큰 하나당 target이 계산하는 토큰 위치 수 = (γ+1) / E[N]. 기준선은 1.0."""
    return (check_gamma(gamma) + 1) / expected_tokens(accept_prob, gamma)


def target_passes_per_token(accept_prob: float, gamma: object) -> float:
    """내놓는 토큰 하나당 검증 호출 수(병렬 패스 기준) = 1 / E[N]. 기준선은 1.0."""
    return 1.0 / expected_tokens(accept_prob, gamma)


def speedup(accept_prob: float, gamma: object, draft_cost_ratio: float) -> float:
    """병렬 target 검증 호출 비용을 1로 둔 지연 시간 모델의 속도비.

        speedup = E[N] / (1 + γ·r)

    r = draft 한 토큰 비용 / target 검증 호출 비용. 기준선(초안 없이 target만) 대비.
    """
    g = check_gamma(gamma)
    r = check_cost_ratio(draft_cost_ratio)
    return expected_tokens(accept_prob, g) / (1.0 + g * r)


def breakeven_draft_cost(accept_prob: float, gamma: object) -> float:
    """speedup ≥ 1이 되는 최대 draft 비용 비율 r = (E[N] - 1) / γ."""
    g = check_gamma(gamma)
    return (expected_tokens(accept_prob, g) - 1.0) / g


def optimal_gamma(
    accept_prob: float, draft_cost_ratio: float, gamma_max: int = 32
) -> tuple[int, float]:
    """speedup을 최대로 하는 γ와 그때의 speedup. γ는 1..gamma_max."""
    check_probability(accept_prob)
    check_cost_ratio(draft_cost_ratio)
    g_max = check_gamma(gamma_max)
    best_gamma = 1
    best_value = speedup(accept_prob, 1, draft_cost_ratio)
    for g in range(2, g_max + 1):
        value = speedup(accept_prob, g, draft_cost_ratio)
        if value > best_value:
            best_value = value
            best_gamma = g
    return best_gamma, best_value


# ---------------------------------------------------------------------------
# Day 07 KVCache 되감기
# ---------------------------------------------------------------------------
def cache_length(cache: object) -> int:
    """KVCache의 현재 길이(모든 층·헤드가 같은지 확인)."""
    keys = getattr(cache, "keys", None)
    values = getattr(cache, "values", None)
    if keys is None or values is None:
        raise SpecDecError("cache는 keys/values를 가진 KVCache여야 합니다")
    length = cache.length(0, 0)  # type: ignore[attr-defined]
    for layer in range(cache.num_layers):  # type: ignore[attr-defined]
        for head in range(cache.num_heads):  # type: ignore[attr-defined]
            if cache.length(layer, head) != length:  # type: ignore[attr-defined]
                raise SpecDecError("캐시의 층·헤드별 길이가 서로 다릅니다 — 캐시가 손상되었습니다")
    return length


def truncate_cache(cache: object, length: int) -> None:
    """KVCache를 앞의 length개 행만 남기고 잘라낸다(거절된 초안의 K/V를 버린다).

    Day 07의 KVCache는 append만 있고 되감기가 없다 — speculative decoding이 캐시에서
    거절된 초안을 지우려면 이 되감기가 필요하다.
    """
    if isinstance(length, bool) or not isinstance(length, int) or length < 0:
        raise SpecDecError(f"length는 0 이상의 정수여야 합니다 (받은 값: {length!r})")
    current = cache_length(cache)
    if length > current:
        raise SpecDecError(f"캐시 길이 {current}보다 큰 길이 {length}로 자를 수 없습니다")
    for layer in range(cache.num_layers):  # type: ignore[attr-defined]
        for head in range(cache.num_heads):  # type: ignore[attr-defined]
            del cache.keys[layer][head][length:]  # type: ignore[attr-defined]
            del cache.values[layer][head][length:]  # type: ignore[attr-defined]
