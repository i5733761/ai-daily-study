"""Day 09 - 위치 인코딩: Sinusoidal Positional Encoding과 RoPE(Rotary Position Embedding)를 직접 구현한다.

Day 05에서 causal 마스크가 없는 어텐션은 토큰 순서를 바꿔도 출력이 그대로 따라 바뀌는
**순서 등변성(permutation equivariance)** 을 보인다는 것을 확인했다. 어텐션만으로는
"누가 앞에 있고 누가 뒤에 있는지"를 모른다. 위치 인코딩(positional encoding)은 이
빈자리를 채운다. 오늘은 두 가지를 라이브러리 없이 직접 구현한다.

1. **Sinusoidal Positional Encoding** (Vaswani et al., 2017, "Attention Is All You Need")
    위치 pos의 벡터 PE(pos) ∈ R^d의 각 차원 쌍 i = 0 .. d/2-1:

        theta_i = base^(-2i/d)          (기본 base = 10000)
        PE(pos)[2i]   = sin(pos * theta_i)
        PE(pos)[2i+1] = cos(pos * theta_i)

    각 쌍은 서로 다른 각속도 theta_i로 도는 시계바늘이다(주기 2π/theta_i).
    위치가 다르면 벡터가 달라지고, 두 위치의 내적은 절대 위치와 무관하게 차이 delta만의
    함수가 된다:

        PE(p) · PE(p + delta) = sum_i cos(delta * theta_i)

    (sin·sin + cos·cos 합차 공식으로 p가 사라진다.)

2. **RoPE — Rotary Position Embedding** (Su et al., 2021, "RoFormer")
    위치 인코딩을 입력에 **더하지 않고**, 질의 q·키 k를 위치에 비례한 각도로 **회전**시킨다.
    d차원 벡터를 2차원 쌍 (x_{2i}, x_{2i+1})로 나누고, 위치 pos에서 각 쌍을 각도
    pos * theta_i 만큼 회전한다:

        (x_{2i}, x_{2i+1}) -> (x_{2i} cos(phi) - x_{2i+1} sin(phi),
                               x_{2i} sin(phi) + x_{2i+1} cos(phi)),   phi = pos * theta_i

    회전은 노름을 보존하는 직교 변환이므로 역회전(-pos)으로 원래 벡터를 되돌릴 수 있다.
    질의 위치 m, 키 위치 n의 회전된 내적은 상대 위치 delta = m - n만의 함수다:

        RoPE(q, m) · RoPE(k, n) = q · R(delta) k
            = sum_i [ (q_{2i} k_{2i} + q_{2i+1} k_{2i+1}) cos(delta * theta_i)
                    + (q_{2i} k_{2i+1} - q_{2i+1} k_{2i}) sin(delta * theta_i) ]

    어느 절대 위치로 옮겨도 같은 상대 오프셋의 점수가 같다는 **이동 불변성**이 구조적으로
    보장된다. 한편 q와 자기 자신을 delta만큼 회전한 벡터의 코사인 유사도는

        (q · R(delta) q) / ||q||^2 = (sum_i (q_{2i}^2 + q_{2i+1}^2) cos(delta * theta_i)) / ||q||^2

    로, 무작위 q에 대해 평균 내면 (1/(d/2)) sum_i cos(delta * theta_i) — 위의 sinusoidal
    위치 벡터 코사인 유사도와 **같은 함수**다(가까운 상대 위치일수록 닮고 멀어질수록
    식어드는 '장기 감쇠' 곡선).

이 파일은 표준 라이브러리만 사용한다.

실행 예:
    python3 day09/positional.py
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence

Matrix = list[list[float]]
DEFAULT_BASE = 10000.0


class PositionalError(ValueError):
    """위치 인코딩 함수의 인자나 입력이 약속과 다를 때 발생한다."""


# ---------------------------------------------------------------------------
# 입력 검증
# ---------------------------------------------------------------------------
def _check_positive_int(value: object, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise PositionalError(f"{name}는 1 이상의 정수여야 합니다 (받은 값: {value!r})")
    return value


def _check_even_d_model(d_model: object) -> int:
    d_model = _check_positive_int(d_model, "d_model")
    if d_model % 2 != 0:
        raise PositionalError(f"d_model은 짝수여야 합니다 (받은 값: {d_model})")
    return d_model


def _check_base(base: object) -> float:
    if isinstance(base, bool) or not isinstance(base, (int, float)):
        raise PositionalError(f"base는 실수여야 합니다 (받은 값: {base!r})")
    value = float(base)
    if not math.isfinite(value) or value <= 0.0:
        raise PositionalError(f"base는 0보다 큰 유한한 실수여야 합니다 (받은 값: {base!r})")
    return value


def _to_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PositionalError(f"{name}는 실수여야 합니다 (받은 값: {value!r})")
    result = float(value)
    if not math.isfinite(result):
        raise PositionalError(f"{name}는 유한한 실수여야 합니다 (받은 값: {value!r})")
    return result


def _check_vector(vector: Iterable[float], name: str, even: bool = False) -> list[float]:
    try:
        raw = list(vector)
    except TypeError as exc:
        raise PositionalError(f"{name}은(는) 1차원 실수 목록이어야 합니다") from exc
    if not raw:
        raise PositionalError(f"{name}이(가) 비어 있습니다")
    if even and len(raw) % 2 != 0:
        raise PositionalError(f"{name}의 길이는 짝수여야 합니다 (받은 값: {len(raw)})")
    return [_to_float(value, f"{name}[{index}]") for index, value in enumerate(raw)]


def _check_matrix(matrix: Iterable[Iterable[float]], name: str, even: bool = False) -> Matrix:
    try:
        rows = [list(row) for row in matrix]
    except TypeError as exc:
        raise PositionalError(f"{name}은(는) 2차원 실수 리스트여야 합니다") from exc
    if not rows:
        raise PositionalError(f"{name}의 행이 비어 있습니다")
    width = len(rows[0])
    if width == 0:
        raise PositionalError(f"{name}의 열 수가 0입니다")
    checked: Matrix = []
    for index, row in enumerate(rows):
        if len(row) != width:
            raise PositionalError(
                f"{name}의 {index}번째 행 길이가 다릅니다 ({len(row)} != {width})"
            )
        checked.append(_check_vector(row, f"{name}[{index}]", even=even))
    return checked


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


# ---------------------------------------------------------------------------
# Sinusoidal Positional Encoding
# ---------------------------------------------------------------------------
def sinusoidal_angles(d_model: int, base: float = DEFAULT_BASE) -> list[float]:
    """차원 쌍 i의 각속도 theta_i = base^(-2i / d_model) 목록 (길이 d_model/2)."""
    d_model = _check_even_d_model(d_model)
    base = _check_base(base)
    return [base ** (-2.0 * i / d_model) for i in range(d_model // 2)]


def sinusoidal_wavelengths(d_model: int, base: float = DEFAULT_BASE) -> list[float]:
    """차원 쌍 i의 주기(파장) 2π / theta_i = 2π * base^(2i / d_model) 목록."""
    angles = sinusoidal_angles(d_model, base)
    return [2.0 * math.pi / angle for angle in angles]


def sinusoidal_encoding(seq_len: int, d_model: int, base: float = DEFAULT_BASE) -> Matrix:
    """사인·코사인 위치 인코딩 행렬 PE (seq_len x d_model).

        PE[pos][2i]   = sin(pos * theta_i)
        PE[pos][2i+1] = cos(pos * theta_i),   theta_i = base^(-2i / d_model)

    위치 0은 (sin 0, cos 0) = (0, 1)이다. d_model은 짝수여야 한다.
    """
    seq_len = _check_positive_int(seq_len, "seq_len")
    angles = sinusoidal_angles(d_model, base)
    pe: Matrix = []
    for pos in range(seq_len):
        row: list[float] = []
        for angle in angles:
            phi = pos * angle
            row.append(math.sin(phi))
            row.append(math.cos(phi))
        pe.append(row)
    return pe


def sinusoidal_dot(d_model: int, delta: int, base: float = DEFAULT_BASE) -> float:
    """상대 위치 delta 떨어진 두 사인 위치 벡터의 내적 PE(p)·PE(p+delta).

    합차 공식으로 p가 사라져 delta만의 함수다: sum_i cos(delta * theta_i).
    """
    if not isinstance(delta, int) or isinstance(delta, bool):
        raise PositionalError(f"delta는 정수여야 합니다 (받은 값: {delta!r})")
    angles = sinusoidal_angles(d_model, base)
    return sum(math.cos(delta * angle) for angle in angles)


def sinusoidal_similarity(d_model: int, delta: int, base: float = DEFAULT_BASE) -> float:
    """PE(p)와 PE(p+delta)의 코사인 유사도 = sinusoidal_dot / (d_model/2).

    각 위치 벡터의 노름은 sqrt(d_model/2)로 모두 같다.
    """
    d_model = _check_even_d_model(d_model)
    return sinusoidal_dot(d_model, delta, base) / (d_model // 2)


def add_positional_encoding(X: Iterable[Iterable[float]], pe: Iterable[Iterable[float]]) -> Matrix:
    """입력 X (T x d)에 위치 인코딩 PE (T x d)를 원소별로 더한다."""
    checked_x = _check_matrix(X, "X")
    checked_pe = _check_matrix(pe, "pe")
    if len(checked_x) != len(checked_pe):
        raise PositionalError(
            f"X와 pe의 행 수가 다릅니다 ({len(checked_x)} != {len(checked_pe)})"
        )
    if len(checked_x[0]) != len(checked_pe[0]):
        raise PositionalError(
            f"X와 pe의 열 수가 다릅니다 ({len(checked_x[0])} != {len(checked_pe[0])})"
        )
    return [
        [x + p for x, p in zip(row_x, row_p)]
        for row_x, row_p in zip(checked_x, checked_pe)
    ]


# ---------------------------------------------------------------------------
# RoPE — Rotary Position Embedding
# ---------------------------------------------------------------------------
def rotate_vector(vector: Iterable[float], position: float, base: float = DEFAULT_BASE) -> list[float]:
    """RoPE 회전: 벡터를 위치 position만큼 2차원 쌍마다 회전한다.

        pair (x_{2i}, x_{2i+1}) -> (x_{2i} cos phi - x_{2i+1} sin phi,
                                    x_{2i} sin phi + x_{2i+1} cos phi),
        phi = position * theta_i,   theta_i = base^(-2i / d_model)

    position은 음수나 실수여도 된다(음수는 역회전). 벡터 길이는 짝수여야 한다.
    """
    x = _check_vector(vector, "vector", even=True)
    if isinstance(position, bool) or not isinstance(position, (int, float)):
        raise PositionalError(f"position은 실수여야 합니다 (받은 값: {position!r})")
    position = _to_float(position, "position")
    base = _check_base(base)
    d_model = len(x)
    out: list[float] = []
    for i in range(d_model // 2):
        theta = base ** (-2.0 * i / d_model)
        angle = position * theta
        cos_a = math.cos(angle)
        sin_a = math.sin(angle)
        a = x[2 * i]
        b = x[2 * i + 1]
        out.append(a * cos_a - b * sin_a)
        out.append(a * sin_a + b * cos_a)
    return out


def rotate_vector_inverse(vector: Iterable[float], position: float, base: float = DEFAULT_BASE) -> list[float]:
    """RoPE 회전의 역변환: rotate_vector(vector, -position, base)와 같다."""
    if isinstance(position, bool) or not isinstance(position, (int, float)):
        raise PositionalError(f"position은 실수여야 합니다 (받은 값: {position!r})")
    return rotate_vector(vector, -_to_float(position, "position"), base=base)


def apply_rope(
    matrix: Iterable[Iterable[float]],
    positions: Sequence[int | float] | None = None,
    base: float = DEFAULT_BASE,
) -> Matrix:
    """행렬(T x d)의 각 행(토큰 벡터)을 자기 위치로 회전한다.

    positions를 생략하면 0, 1, ..., T-1을 쓴다.
    """
    checked = _check_matrix(matrix, "matrix", even=True)
    seq_len = len(checked)
    d_model = len(checked[0])
    if positions is None:
        pos_list = [float(p) for p in range(seq_len)]
    else:
        try:
            pos_raw = list(positions)
        except TypeError as exc:
            raise PositionalError("positions는 반복 가능한 숫자 목록이어야 합니다") from exc
        if len(pos_raw) != seq_len:
            raise PositionalError(
                f"positions 길이가 행 수와 다릅니다 ({len(pos_raw)} != {seq_len})"
            )
        pos_list = []
        for index, value in enumerate(pos_raw):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise PositionalError(f"positions[{index}]는 실수여야 합니다 (받은 값: {value!r})")
            pos_list.append(_to_float(value, f"positions[{index}]"))
    return [rotate_vector(row, pos, base=base) for row, pos in zip(checked, pos_list)]


def rope_dot(
    q: Iterable[float],
    k: Iterable[float],
    pos_q: float,
    pos_k: float,
    base: float = DEFAULT_BASE,
) -> float:
    """RoPE를 적용한 질의·키의 내적: rotate(q, pos_q) · rotate(k, pos_k)."""
    q_vec = _check_vector(q, "q", even=True)
    k_vec = _check_vector(k, "k", even=True)
    if len(q_vec) != len(k_vec):
        raise PositionalError(f"q와 k의 길이가 다릅니다 ({len(q_vec)} != {len(k_vec)})")
    return _dot(rotate_vector(q_vec, pos_q, base=base), rotate_vector(k_vec, pos_k, base=base))


def rope_relative_score(
    q: Iterable[float],
    k: Iterable[float],
    delta: float,
    base: float = DEFAULT_BASE,
) -> float:
    """상대 위치 delta = pos_q - pos_k만으로 쓴 RoPE 내적의 닫힌 공식.

        sum_i [ (q_{2i} k_{2i} + q_{2i+1} k_{2i+1}) cos(delta * theta_i)
              + (q_{2i} k_{2i+1} - q_{2i+1} k_{2i}) sin(delta * theta_i) ]
    """
    q_vec = _check_vector(q, "q", even=True)
    k_vec = _check_vector(k, "k", even=True)
    if len(q_vec) != len(k_vec):
        raise PositionalError(f"q와 k의 길이가 다릅니다 ({len(q_vec)} != {len(k_vec)})")
    if isinstance(delta, bool) or not isinstance(delta, (int, float)):
        raise PositionalError(f"delta는 실수여야 합니다 (받은 값: {delta!r})")
    delta = _to_float(delta, "delta")
    base = _check_base(base)
    d_model = len(q_vec)
    total = 0.0
    for i in range(d_model // 2):
        theta = base ** (-2.0 * i / d_model)
        angle = delta * theta
        cos_a = math.cos(angle)
        sin_a = math.sin(angle)
        a, b = q_vec[2 * i], q_vec[2 * i + 1]
        c, d = k_vec[2 * i], k_vec[2 * i + 1]
        total += (a * c + b * d) * cos_a + (a * d - b * c) * sin_a
    return total


def rope_self_similarity(
    q: Iterable[float], delta: float, base: float = DEFAULT_BASE
) -> float:
    """q와 q를 delta만큼 회전한 벡터의 코사인 유사도 (q · R(delta) q) / ||q||^2.

    쌍별 항은 (q_{2i}^2 + q_{2i+1}^2) cos(delta * theta_i)로 교차항이 사라진다.
    """
    q_vec = _check_vector(q, "q", even=True)
    norm_sq = _dot(q_vec, q_vec)
    if norm_sq == 0.0:
        raise PositionalError("노름이 0인 벡터의 코사인 유사도는 정의되지 않습니다")
    rotated = rotate_vector(q_vec, delta, base=base)
    return _dot(q_vec, rotated) / norm_sq


def main() -> None:
    """작은 예제로 sinusoidal PE와 RoPE의 상대 위치 성질을 확인한다."""
    d_model = 8
    pe = sinusoidal_encoding(5, d_model)
    print(f"sinusoidal PE: {len(pe)}개 위치 x {d_model}차원")
    for pos in (0, 1, 4):
        print(f"  pos {pos}: {[round(v, 4) for v in pe[pos]]}")
    print("  PE(1)·PE(3) =", round(_dot(pe[1], pe[3]), 12),
          " vs sum cos(2*theta_i) =", round(sinusoidal_dot(d_model, 2), 12))
    print("  파장(theta_i = 10000^(-2i/d)):", [round(w, 2) for w in sinusoidal_wavelengths(d_model)])

    q = [1.0, 0.0, 0.5, -0.5, 0.2, 0.1, 0.0, -0.3]
    k = [0.0, 1.0, -0.2, 0.4, -0.1, 0.3, 0.2, 0.0]
    print("RoPE 이동 불변성 (delta = 2):")
    for shift in (0, 10, 100):
        print(f"  m={shift + 2}, n={shift}: {rope_dot(q, k, shift + 2, shift):.12f}")
    print("  q · R(2) k 닫힌 공식:", round(rope_relative_score(q, k, 2), 12))
    print("  q와 2칸 회전한 q의 코사인 유사도:", round(rope_self_similarity(q, 2), 6))


if __name__ == "__main__":
    main()
