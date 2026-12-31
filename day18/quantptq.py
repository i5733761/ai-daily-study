"""Day 18 - LLM Weight Quantization (PTQ) · 이상치 채널 · SmoothQuant · AWQ · GPTQ · 메모리/대역폭 산술.

Day 11이 **KV Cache**의 양자화(INT8/INT4, per-token/per-channel/group-wise)를 다뤘다면,
Day 18은 **가중치(weight)와 활성화(activation)**의 학습 후 양자화(Post-Training Quantization)를 다룬다.
같은 균일 양자화 도구를 쓰지만 질문이 다르다.

1. **가중치 전용 양자화의 스케일 배치**
   - `per_tensor`(행렬 전체에 스케일 1개) — 이상치 하나가 모든 열의 계단을 키운다.
   - `per_channel`(출력 채널 = 한 행마다 스케일) — 행마다 범위가 달라도 각자 맞춤.
   - `per_group`(한 행을 입력 방향 g개씩 잘라 스케일) — GPTQ/AWQ가 쓰는 g=128(또는 64, 32) 그룹.
   - 대칭(symmetric, `[-qmax, qmax]`)과 비대칭(asymmetric, `min–max` + offset).
     비대칭은 레벨이 1개 더 많고(INT4: 15 vs 16 단계) 분포가 한쪽으로 치우칠 때 유리하다.

2. **활성화 이상치와 SmoothQuant (Xiao et al., 2023)**
   LLM 활성화에는 특정 입력 채널이 다른 채널보다 수십 배 큰 **이상치 채널(outlier channel)**이
   반복된다. W8A8(가중치·활성화 모두 INT8)에서 활성화를 per-tensor로 양자화하면 이 채널이
   스케일을 지배해 나머지 채널이 뭉개진다. SmoothQuant는 채널별 스케일 s를 양쪽에 옮겨 끼운다:
       s_j = max|X_:,j|^α / max|W_:,j|^(1-α)
       W'_oj = W_oj · s_j ,   X'_tj = X_tj / s_j   →  W' X'^T = W X^T (정확히 같다)
   α∈[0,1]로 "활성화에서 가중치로 난이도를 얼마나 넘길지"를 조절한다. α=0이면 W의 채널별 최대를
   1로 맞추고(난이도를 전부 활성화에 남김), α=1이면 X의 채널별 최대를 1로 맞춘다(난이도를 전부
   가중치로 넘김). α=0.5쯤에서 양쪽 범위가 비슷해진다. W8A8 양자화는 이 smoothed 공간에서
   per-tensor로 수행한다.

3. **AWQ (Activation-aware Weight Quantization, Lin et al., 2024) — 가중치 전용 INT4**
   W4A16에서는 활성화를 양자화하지 않으므로 스케일을 활성화 쪽으로 넘길 필요가 없다.
   대신 **활성화가 큰 입력 채널의 가중치를 과보호**한다: 그 채널의 가중치에 큰 스케일 s_j를 곱해
   그룹의 계단 위에서 상대적으로 정밀하게 남기고, 복원 시 1/s_j로 되돌린다.
       s_j = mean|X_:,j|^α / mean|W_:,j|^(1-α),   W' = W·diag(s),  X' = diag(1/s)·X
   양자화는 W'에만 그룹별로 하고, 복원된 Ŵ'을 다시 1/s로 나눈 Ŵ를 쓴다. α는 출력 오차를 최소로 하는
   값으로 작은 그리드에서 고른다.

4. **GPTQ (Frantar et al., 2023) — 오차 보상(error compensation)**
   RTN(round-to-nearest)은 가중치 하나를 양자화할 때 생긴 오차를 그냥 버린다.
   GPTQ는 보정용 표본 입력 X로 만든 Hessian H = 2 X^T X에 대해, 열 j를 양자화한 뒤
   그 오차를 **아직 양자화하지 않은 뒤쪽 열들**에 나눠 넘긴다:
       q_j = Q(w_j),   e_j = (w_j - q_j) / [H^{-1}]_jj
       w_{j+1:} ← w_{j+1:} - e_j · H^{-1}_{j, j+1:}
   이렇게 하면 같은 양자화 가중치 오차로도 **출력(WX) 오차**가 줄어든다. `act_order`는
   diag(H)가 큰(중요한) 열을 먼저 양자화하는 순서 최적화다.

5. **메모리 · 대역폭 산술**
   디코드 배치 1은 산술 강도 ≈ 1 FLOP/byte로 메모리 바운드다. 가중치 바이트 / BW가 한 스텝 지연이다.
   4비트 가중치의 실제 비트/파라미터는 코드 4비트 + 그룹 스케일(16비트) + offset(비대칭 16비트)으로
   4.125(대칭) ~ 4.25(비대칭) 비트다. 모델이 GPU 한 장에 들어가느냐에 따라 GPU 수가 줄며
   기대만큼 빨라지지 않을 수 있다(70B INT8 on H100 80GB: 2장→1장 → 토큰/초 이득 0).

이 파일은 표준 라이브러리만 사용한다(그림만 matplotlib).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from operator import mul
from typing import Iterable, Sequence

Matrix = list[list[float]]

GRANULARITIES = ("per_tensor", "per_channel", "per_group")

if hasattr(math, "sumprod"):  # Python 3.12+
    def _dot(a: Sequence[float], b: Sequence[float]) -> float:
        return math.sumprod(a, b)
else:  # pragma: no cover - 구버전 대비
    def _dot(a: Sequence[float], b: Sequence[float]) -> float:
        return sum(map(mul, a, b))


class QuantPTQError(ValueError):
    """인자나 행렬이 약속과 다를 때 발생한다."""


# ---------------------------------------------------------------------------
# 입력 검사
# ---------------------------------------------------------------------------
def _check_finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise QuantPTQError(f"{name}은(는) 실수여야 합니다 (받은 값: {value!r})")
    result = float(value)
    if not math.isfinite(result):
        raise QuantPTQError(f"{name}은(는) 유한한 값이어야 합니다 (받은 값: {value!r})")
    return result


def check_positive_int(value: object, name: str, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise QuantPTQError(f"{name}은(는) {minimum} 이상의 정수여야 합니다 (받은 값: {value!r})")
    return value


def check_bits(bits: object) -> int:
    """정수 코드의 비트 수. 2 이상 8 이하(INT2~INT8)만 다룬다."""
    if isinstance(bits, bool) or not isinstance(bits, int) or bits < 2 or bits > 8:
        raise QuantPTQError(f"bits는 2 이상 8 이하의 정수여야 합니다 (받은 값: {bits!r})")
    return bits


def check_granularity(gran: object, group_size: object = None) -> tuple[str, int | None]:
    if not isinstance(gran, str) or gran not in GRANULARITIES:
        raise QuantPTQError(f"gran은 {GRANULARITIES} 중 하나여야 합니다 (받은 값: {gran!r})")
    if gran == "per_group":
        if group_size is None:
            raise QuantPTQError("per_group은 group_size가 필요합니다")
        return gran, check_positive_int(group_size, "group_size")
    if group_size is not None:
        raise QuantPTQError(f"gran={gran}에서는 group_size를 지정하지 않습니다 (받은 값: {group_size!r})")
    return gran, None


def check_matrix(matrix: object, name: str = "matrix") -> Matrix:
    """비어 있지 않은 직사각형 실수 행렬을 검증해 새 list[list[float]]로 돌려준다."""
    if isinstance(matrix, (str, bytes)) or not isinstance(matrix, Sequence):
        raise QuantPTQError(f"{name}은(는) 행렬(목록의 목록)이어야 합니다")
    rows: Matrix = []
    width: int | None = None
    for i, row in enumerate(matrix):
        if isinstance(row, (str, bytes)) or not isinstance(row, Sequence):
            raise QuantPTQError(f"{name}의 {i}번째 행이 목록이 아닙니다")
        checked: list[float] = []
        for j, value in enumerate(row):
            checked.append(_check_finite(value, f"{name}[{i}][{j}]"))
        if not checked:
            raise QuantPTQError(f"{name}의 {i}번째 행이 비어 있습니다")
        if width is None:
            width = len(checked)
        elif len(checked) != width:
            raise QuantPTQError(f"{name}는 직사각형이어야 합니다 ({width} != {len(checked)})")
        rows.append(checked)
    if not rows:
        raise QuantPTQError(f"{name}이(가) 비어 있습니다")
    return rows


def _same_shape(a: Matrix, b: Matrix, names: tuple[str, str] = ("a", "b")) -> None:
    if len(a) != len(b) or len(a[0]) != len(b[0]):
        raise QuantPTQError(
            f"{names[0]}와 {names[1]}의 모양이 다릅니다 "
            f"({len(a)}x{len(a[0])} != {len(b)}x{len(b[0])})"
        )


# ---------------------------------------------------------------------------
# 균일 양자화 기본
# ---------------------------------------------------------------------------
def symmetric_qmax(bits: int) -> int:
    return 2 ** (check_bits(bits) - 1) - 1


def asymmetric_levels(bits: int) -> int:
    return 2 ** check_bits(bits) - 1


def round_half_away(value: float) -> int:
    """0.5를 0에서 먼 쪽으로 반올림한다(파이썬 round의 짝수 반올림과 다름)."""
    if value >= 0.0:
        return int(math.floor(value + 0.5))
    return -int(math.floor(-value + 0.5))


def _clip_int(value: int, low: int, high: int) -> int:
    if value < low:
        return low
    if value > high:
        return high
    return value


def _symmetric_block_params(values: Sequence[float], bits: int) -> tuple[float, int]:
    qmax = symmetric_qmax(bits)
    max_abs = max(abs(v) for v in values)
    if max_abs == 0.0:
        return 0.0, qmax
    return max_abs / qmax, qmax


def _asymmetric_block_params(values: Sequence[float], bits: int) -> tuple[float, float, int]:
    levels = asymmetric_levels(bits)
    lo = min(values)
    hi = max(values)
    if hi == lo:
        return 0.0, lo, levels
    return (hi - lo) / levels, lo, levels


def _block_layout(cols: int, gran: str, group_size: int | None) -> list[tuple[int, int]]:
    """한 행을 (start, end) 블록 목록으로 나눈다."""
    if gran in ("per_tensor", "per_channel"):
        return [(0, cols)]
    assert group_size is not None
    return [(start, min(cols, start + group_size)) for start in range(0, cols, group_size)]


@dataclass(frozen=True)
class QuantizedWeight:
    """양자화된 가중치: 정수 코드 + 블록별 스케일(+ 비대칭이면 offset)."""

    rows: int
    cols: int
    bits: int
    symmetric: bool
    gran: str
    group_size: int | None
    codes: list[list[int]]
    scales: list[list[float]]
    zeros: list[list[float]] | None = None

    def blocks_per_row(self) -> int:
        if self.gran == "per_group":
            assert self.group_size is not None
            return (self.cols + self.group_size - 1) // self.group_size
        return 1

    @property
    def num_blocks(self) -> int:
        if self.gran == "per_tensor":
            return 1
        return self.rows * self.blocks_per_row()

    def scale_for(self, row: int, col: int) -> tuple[float, float]:
        if self.gran == "per_tensor":
            scale = self.scales[0][0]
            zero = 0.0 if self.zeros is None else self.zeros[0][0]
            return scale, zero
        if self.gran == "per_channel":
            scale = self.scales[row][0]
            zero = 0.0 if self.zeros is None else self.zeros[row][0]
            return scale, zero
        assert self.group_size is not None
        block = col // self.group_size
        scale = self.scales[row][block]
        zero = 0.0 if self.zeros is None else self.zeros[row][block]
        return scale, zero

    def storage_bytes(self, scale_bytes: int = 2, zero_bytes: int = 2) -> dict[str, float]:
        """저장 바이트 산술: 코드 bits·N/8 + 블록마다 스케일 2바이트(+ offset 2바이트)."""
        check_positive_int(scale_bytes, "scale_bytes")
        check_positive_int(zero_bytes, "zero_bytes")
        code_bytes = self.rows * self.cols * self.bits / 8.0
        per_block = scale_bytes + (0 if self.symmetric else zero_bytes)
        aux_bytes = self.num_blocks * per_block
        total = code_bytes + aux_bytes
        return {
            "code_bytes": code_bytes,
            "aux_bytes": float(aux_bytes),
            "total_bytes": total,
            "bits_per_param": total * 8.0 / (self.rows * self.cols),
        }


def quantize_symmetric(
    matrix: Sequence[Sequence[float]],
    bits: int,
    gran: str = "per_channel",
    group_size: int | None = None,
) -> QuantizedWeight:
    """대칭 균일 양자화: qmax = 2^(b-1)-1, scale = max|x_block|/qmax, q=clip(round(x/scale))."""
    w = check_matrix(matrix)
    bits = check_bits(bits)
    gran, group_size = check_granularity(gran, group_size)
    rows, cols = len(w), len(w[0])
    layout = _block_layout(cols, gran, group_size)

    codes: list[list[int]] = [[0] * cols for _ in range(rows)]
    if gran == "per_tensor":
        flat = [v for row in w for v in row]
        scale, qmax = _symmetric_block_params(flat, bits)
        for i in range(rows):
            for j in range(cols):
                if scale == 0.0:
                    codes[i][j] = 0
                else:
                    codes[i][j] = _clip_int(round_half_away(w[i][j] / scale), -qmax, qmax)
        return QuantizedWeight(rows, cols, bits, True, gran, None, codes, [[scale]], None)

    scales: list[list[float]] = []
    for i in range(rows):
        row_scales: list[float] = []
        for start, end in layout:
            scale, qmax = _symmetric_block_params(w[i][start:end], bits)
            row_scales.append(scale)
            for j in range(start, end):
                if scale == 0.0:
                    codes[i][j] = 0
                else:
                    codes[i][j] = _clip_int(round_half_away(w[i][j] / scale), -qmax, qmax)
        scales.append(row_scales)
    return QuantizedWeight(rows, cols, bits, True, gran, group_size, codes, scales, None)


def quantize_asymmetric(
    matrix: Sequence[Sequence[float]],
    bits: int,
    gran: str = "per_channel",
    group_size: int | None = None,
) -> QuantizedWeight:
    """비대칭 균일 양자화: levels=2^b-1, scale=(max-min)/levels, offset=min, q=clip(round((x-offset)/scale))."""
    w = check_matrix(matrix)
    bits = check_bits(bits)
    gran, group_size = check_granularity(gran, group_size)
    rows, cols = len(w), len(w[0])
    layout = _block_layout(cols, gran, group_size)

    codes: list[list[int]] = [[0] * cols for _ in range(rows)]

    def encode(i: int, j: int, scale: float, offset: float, levels: int) -> int:
        if scale == 0.0:
            return 0
        return _clip_int(int(math.floor((w[i][j] - offset) / scale + 0.5)), 0, levels)

    if gran == "per_tensor":
        flat = [v for row in w for v in row]
        scale, offset, levels = _asymmetric_block_params(flat, bits)
        for i in range(rows):
            for j in range(cols):
                codes[i][j] = encode(i, j, scale, offset, levels)
        return QuantizedWeight(rows, cols, bits, False, gran, None, codes, [[scale]], [[offset]])

    scales: list[list[float]] = []
    zeros: list[list[float]] = []
    for i in range(rows):
        row_scales: list[float] = []
        row_zeros: list[float] = []
        for start, end in layout:
            scale, offset, levels = _asymmetric_block_params(w[i][start:end], bits)
            row_scales.append(scale)
            row_zeros.append(offset)
            for j in range(start, end):
                codes[i][j] = encode(i, j, scale, offset, levels)
        scales.append(row_scales)
        zeros.append(row_zeros)
    return QuantizedWeight(rows, cols, bits, False, gran, group_size, codes, scales, zeros)


def quantize(
    matrix: Sequence[Sequence[float]],
    bits: int,
    symmetric: bool = True,
    gran: str = "per_channel",
    group_size: int | None = None,
) -> QuantizedWeight:
    if symmetric:
        return quantize_symmetric(matrix, bits, gran, group_size)
    return quantize_asymmetric(matrix, bits, gran, group_size)


def dequantize(qw: QuantizedWeight) -> Matrix:
    """코드와 스케일로 복원한 실수 행렬."""
    out: Matrix = []
    if qw.symmetric:
        if qw.gran == "per_tensor":
            scale = qw.scales[0][0]
            for i in range(qw.rows):
                row_codes = qw.codes[i]
                out.append([c * scale for c in row_codes])
            return out
        if qw.gran == "per_channel":
            for i in range(qw.rows):
                scale = qw.scales[i][0]
                out.append([c * scale for c in qw.codes[i]])
            return out
        assert qw.group_size is not None
        for i in range(qw.rows):
            scales = qw.scales[i]
            row_codes = qw.codes[i]
            out.append([c * scales[j // qw.group_size] for j, c in enumerate(row_codes)])
        return out
    if qw.gran == "per_tensor":
        scale = qw.scales[0][0]
        offset = qw.zeros[0][0]  # type: ignore[index]
        for i in range(qw.rows):
            out.append([c * scale + offset for c in qw.codes[i]])
        return out
    if qw.gran == "per_channel":
        for i in range(qw.rows):
            scale = qw.scales[i][0]
            offset = qw.zeros[i][0]  # type: ignore[index]
            out.append([c * scale + offset for c in qw.codes[i]])
        return out
    assert qw.group_size is not None and qw.zeros is not None
    for i in range(qw.rows):
        scales = qw.scales[i]
        zeros = qw.zeros[i]
        row_codes = qw.codes[i]
        out.append(
            [c * scales[j // qw.group_size] + zeros[j // qw.group_size] for j, c in enumerate(row_codes)]
        )
    return out


def fake_quantize(
    matrix: Sequence[Sequence[float]],
    bits: int,
    symmetric: bool = True,
    gran: str = "per_channel",
    group_size: int | None = None,
) -> Matrix:
    """양자화했다가 바로 복원한(fake-quantized) 행렬."""
    return dequantize(quantize(matrix, bits, symmetric, gran, group_size))


# ---------------------------------------------------------------------------
# 오차 지표 · 행렬 연산
# ---------------------------------------------------------------------------
def frobenius_sq(matrix: Sequence[Sequence[float]]) -> float:
    return sum(v * v for row in matrix for v in row)


def relative_frobenius_error(reference: Sequence[Sequence[float]], approx: Sequence[Sequence[float]]) -> float:
    ref = check_matrix(reference, "reference")
    app = check_matrix(approx, "approx")
    _same_shape(ref, app, ("reference", "approx"))
    err_sq = sum((a - b) ** 2 for ra, rb in zip(ref, app) for a, b in zip(ra, rb))
    ref_sq = frobenius_sq(ref)
    if ref_sq == 0.0:
        return 0.0 if err_sq == 0.0 else math.inf
    return math.sqrt(err_sq / ref_sq)


def sqnr_db(reference: Sequence[Sequence[float]], approx: Sequence[Sequence[float]]) -> float:
    """신호 대 양자화 잡음비(dB): 10 log10(||ref||² / ||ref-approx||²)."""
    ref = check_matrix(reference, "reference")
    app = check_matrix(approx, "approx")
    _same_shape(ref, app, ("reference", "approx"))
    ref_sq = frobenius_sq(ref)
    err_sq = sum((a - b) ** 2 for ra, rb in zip(ref, app) for a, b in zip(ra, rb))
    if ref_sq == 0.0:
        raise QuantPTQError("reference가 영행렬이면 SQNR을 정의할 수 없습니다")
    if err_sq == 0.0:
        return math.inf
    return 10.0 * math.log10(ref_sq / err_sq)


def max_abs_error(reference: Sequence[Sequence[float]], approx: Sequence[Sequence[float]]) -> float:
    ref = check_matrix(reference, "reference")
    app = check_matrix(approx, "approx")
    _same_shape(ref, app, ("reference", "approx"))
    return max(abs(a - b) for ra, rb in zip(ref, app) for a, b in zip(ra, rb))


def transpose(a: Sequence[Sequence[float]]) -> Matrix:
    m = check_matrix(a)
    return [[m[i][j] for i in range(len(m))] for j in range(len(m[0]))]


def matmul(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> Matrix:
    """(m x k) @ (k x n)."""
    left = check_matrix(a, "a")
    right = check_matrix(b, "b")
    if len(left[0]) != len(right):
        raise QuantPTQError(f"안쪽 차원이 맞지 않습니다 ({len(left[0])} != {len(right)})")
    b_t = [[right[k][j] for k in range(len(right))] for j in range(len(right[0]))]
    return [[_dot(row, col) for col in b_t] for row in left]


def linear_forward(x: Sequence[Sequence[float]], weight: Sequence[Sequence[float]]) -> Matrix:
    """Y = X @ W^T. X는 (토큰 x 입력), W는 (출력 x 입력) — 토치 nn.Linear와 같은 배치."""
    xm = check_matrix(x, "x")
    wm = check_matrix(weight, "weight")
    if len(xm[0]) != len(wm[0]):
        raise QuantPTQError(f"입력 차원이 맞지 않습니다 (X {len(xm[0])} != W {len(wm[0])})")
    return [[_dot(xrow, wrow) for wrow in wm] for xrow in xm]


# ---------------------------------------------------------------------------
# 활성화 양자화
# ---------------------------------------------------------------------------
def quantize_activation(
    x: Sequence[Sequence[float]],
    bits: int = 8,
    per_token: bool = True,
    symmetric: bool = True,
) -> Matrix:
    """활성화(토큰 x 입력채널)의 fake quantization.

    per_token=True: 토큰(행)마다 스케일 — 토큰별 동적(dynamic) 양자화에 해당.
    per_token=False: 행렬 전체에 스케일 1개(per-tensor) — 이상치 채널 하나에 지배된다.
    """
    xm = check_matrix(x, "x")
    gran = "per_channel" if per_token else "per_tensor"
    return fake_quantize(xm, bits, symmetric=symmetric, gran=gran)


def activation_channel_max(x: Sequence[Sequence[float]]) -> list[float]:
    xm = check_matrix(x, "x")
    return [max(abs(xm[t][j]) for t in range(len(xm))) for j in range(len(xm[0]))]


def activation_channel_mean(x: Sequence[Sequence[float]]) -> list[float]:
    xm = check_matrix(x, "x")
    tokens = len(xm)
    return [sum(abs(xm[t][j]) for t in range(tokens)) / tokens for j in range(len(xm[0]))]


def weight_channel_max(weight: Sequence[Sequence[float]]) -> list[float]:
    wm = check_matrix(weight, "weight")
    return [max(abs(row[j]) for row in wm) for j in range(len(wm[0]))]


def weight_channel_mean(weight: Sequence[Sequence[float]]) -> list[float]:
    wm = check_matrix(weight, "weight")
    rows = len(wm)
    return [sum(abs(row[j]) for row in wm) / rows for j in range(len(wm[0]))]


# ---------------------------------------------------------------------------
# SmoothQuant
# ---------------------------------------------------------------------------
def _check_alpha(alpha: object) -> float:
    a = _check_finite(alpha, "alpha")
    if a < 0.0 or a > 1.0:
        raise QuantPTQError(f"alpha는 0 이상 1 이하여야 합니다 (받은 값: {alpha!r})")
    return a


def _clamp(value: float, low: float, high: float) -> float:
    return low if value < low else high if value > high else value


def smoothquant_scales(
    weight: Sequence[Sequence[float]],
    x: Sequence[Sequence[float]],
    alpha: float,
    eps: float = 1e-8,
    clamp: float = 1e4,
) -> list[float]:
    """s_j = max|X_:,j|^α / max|W_:,j|^(1-α) (채널별). 0 채널은 eps로 막고 [1/clamp, clamp]로 자른다."""
    wm = check_matrix(weight, "weight")
    xm = check_matrix(x, "x")
    if len(wm[0]) != len(xm[0]):
        raise QuantPTQError(f"입력 채널 수가 다릅니다 (W {len(wm[0])} != X {len(xm[0])})")
    a = _check_alpha(alpha)
    if eps <= 0.0 or not math.isfinite(eps):
        raise QuantPTQError("eps는 0보다 큰 유한한 수여야 합니다")
    act = activation_channel_max(xm)
    wmax = weight_channel_max(wm)
    scales: list[float] = []
    for aj, wj in zip(act, wmax):
        num = max(aj, eps) ** a
        den = max(wj, eps) ** (1.0 - a)
        scales.append(_clamp(num / den, 1.0 / clamp, clamp))
    return scales


def apply_smoothquant(
    weight: Sequence[Sequence[float]],
    x: Sequence[Sequence[float]],
    scales: Sequence[float],
) -> tuple[Matrix, Matrix]:
    """W' = W·s (입력 채널 방향), X' = X / s. 곱은 그대로다: W' X'^T = W X^T."""
    wm = check_matrix(weight, "weight")
    xm = check_matrix(x, "x")
    sc = [_check_finite(s, "scale") for s in scales]
    if len(sc) != len(wm[0]) or len(sc) != len(xm[0]):
        raise QuantPTQError("스케일 수가 입력 채널 수와 다릅니다")
    if any(s <= 0.0 for s in sc):
        raise QuantPTQError("스케일은 0보다 커야 합니다")
    w_scaled = [[row[j] * sc[j] for j in range(len(sc))] for row in wm]
    x_scaled = [[row[j] / sc[j] for j in range(len(sc))] for row in xm]
    return w_scaled, x_scaled


def smoothquant_quantize(
    weight: Sequence[Sequence[float]],
    x: Sequence[Sequence[float]],
    alpha: float,
    bits: int = 8,
    weight_gran: str = "per_tensor",
    group_size: int | None = None,
    act_per_token: bool = False,
    symmetric: bool = True,
    eps: float = 1e-8,
    clamp: float = 1e4,
) -> tuple[Matrix, Matrix]:
    """smoothed 공간에서 W와 X를 각각 양자화해 복원한 (W_hat, X_hat)을 돌려준다.

    두 행렬은 서로 스케일이 흡수된 공간이므로 `linear_forward(X_hat, W_hat)`이 원 출력의 근사다.
    """
    scales = smoothquant_scales(weight, x, alpha, eps=eps, clamp=clamp)
    w_scaled, x_scaled = apply_smoothquant(weight, x, scales)
    w_hat = fake_quantize(w_scaled, bits, symmetric=symmetric, gran=weight_gran, group_size=group_size)
    x_hat = quantize_activation(x_scaled, bits, per_token=act_per_token, symmetric=symmetric)
    return w_hat, x_hat


# ---------------------------------------------------------------------------
# AWQ
# ---------------------------------------------------------------------------
def awq_scales(
    weight: Sequence[Sequence[float]],
    x: Sequence[Sequence[float]],
    alpha: float,
    eps: float = 1e-8,
    clamp: float = 1e4,
) -> list[float]:
    """AWQ 채널 스케일 s_j = mean|X_:,j|^α / mean|W_:,j|^(1-α) (max 대신 mean)."""
    wm = check_matrix(weight, "weight")
    xm = check_matrix(x, "x")
    if len(wm[0]) != len(xm[0]):
        raise QuantPTQError(f"입력 채널 수가 다릅니다 (W {len(wm[0])} != X {len(xm[0])})")
    a = _check_alpha(alpha)
    if eps <= 0.0 or not math.isfinite(eps):
        raise QuantPTQError("eps는 0보다 큰 유한한 수여야 합니다")
    act = activation_channel_mean(xm)
    wmean = weight_channel_mean(wm)
    scales: list[float] = []
    for aj, wj in zip(act, wmean):
        num = max(aj, eps) ** a
        den = max(wj, eps) ** (1.0 - a)
        scales.append(_clamp(num / den, 1.0 / clamp, clamp))
    return scales


def awq_quantize(
    weight: Sequence[Sequence[float]],
    x: Sequence[Sequence[float]],
    alpha: float,
    bits: int = 4,
    gran: str = "per_group",
    group_size: int | None = 128,
    symmetric: bool = True,
) -> Matrix:
    """가중치 전용 AWQ: W' = W·diag(s)를 양자화·복원한 뒤 1/s를 곱해 유효 가중치 Ŵ를 돌려준다.

    활성화는 fp16 그대로 두므로 출력 근사는 `linear_forward(X, Ŵ)`다.
    """
    wm = check_matrix(weight, "weight")
    xm = check_matrix(x, "x")
    scales = awq_scales(wm, xm, alpha)
    w_scaled = [[row[j] * scales[j] for j in range(len(scales))] for row in wm]
    w_hat_scaled = fake_quantize(w_scaled, bits, symmetric=symmetric, gran=gran, group_size=group_size)
    return [[row[j] / scales[j] for j in range(len(scales))] for row in w_hat_scaled]


# ---------------------------------------------------------------------------
# GPTQ
# ---------------------------------------------------------------------------
def invert_matrix(matrix: Sequence[Sequence[float]]) -> Matrix:
    """가우스-조던(부분 피벗) 역행렬. 특이하면 QuantPTQError."""
    a = check_matrix(matrix, "matrix")
    n = len(a)
    if len(a[0]) != n:
        raise QuantPTQError(f"정방행렬만 역행렬을 구할 수 있습니다 ({n}x{len(a[0])})")
    aug = [a[i][:] + [1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for col in range(n):
        pivot_row = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot_row][col]) < 1e-14:
            raise QuantPTQError("행렬이 특이(singular)해 역행렬이 없습니다")
        if pivot_row != col:
            aug[col], aug[pivot_row] = aug[pivot_row], aug[col]
        pivot = aug[col][col]
        inv_pivot = 1.0 / pivot
        row_c = aug[col]
        for j in range(col, 2 * n):
            row_c[j] *= inv_pivot
        for r in range(n):
            if r == col:
                continue
            factor = aug[r][col]
            if factor == 0.0:
                continue
            row_r = aug[r]
            for j in range(col, 2 * n):
                row_r[j] -= factor * row_c[j]
    return [row[n:] for row in aug]


def hessian_xx(x: Sequence[Sequence[float]]) -> Matrix:
    """H = X^T X (입력 차원 x 입력 차원). 보정 표본 X는 (토큰 x 입력)."""
    xm = check_matrix(x, "x")
    cols = len(xm[0])
    xt = transpose(xm)
    return [[_dot(xt[i], xt[j]) for j in range(cols)] for i in range(cols)]


def gptq_prepare(
    x: Sequence[Sequence[float]],
    damp: float = 0.01,
) -> dict[str, object]:
    """H = X^T X + damp·mean(diag) I 의 역행렬과 diag를 미리 계산한다(여러 설정에서 재사용)."""
    xm = check_matrix(x, "x")
    d = _check_finite(damp, "damp")
    if d < 0.0:
        raise QuantPTQError(f"damp는 0 이상이어야 합니다 (받은 값: {damp!r})")
    h = hessian_xx(xm)
    n = len(h)
    diag = [h[i][i] for i in range(n)]
    mean_diag = sum(diag) / n
    if mean_diag <= 0.0:
        raise QuantPTQError("보정 표본 X가 영행렬이라 Hessian을 만들 수 없습니다")
    if d > 0.0:
        for i in range(n):
            h[i][i] += d * mean_diag
    hinv = invert_matrix(h)
    return {"hinv": hinv, "diag": diag, "mean_diag": mean_diag, "damp": d}


def gptq_quantize(
    weight: Sequence[Sequence[float]],
    x: Sequence[Sequence[float]],
    bits: int = 4,
    group_size: int | None = 128,
    symmetric: bool = False,
    damp: float = 0.01,
    act_order: bool = False,
    prepared: dict[str, object] | None = None,
) -> QuantizedWeight:
    """GPTQ 오차 보상 양자화.

    열을 하나씩 양자화한 뒤 그 오차를 H^{-1}로 나눠 아직 양자화하지 않은 뒤쪽 열에 넘긴다.
    - group_size: None이면 per_channel(행 전체가 한 블록).
    - act_order=True: diag(H)가 큰 열부터 먼저 양자화(순서 최적화). 이때는 블록이 처리 순서
      기준이므로 그룹 경계가 원래 열과 어긋난다 → per_channel(group_size=None)에서만 지원한다.
    """
    wm = check_matrix(weight, "weight")
    xm = check_matrix(x, "x")
    bits = check_bits(bits)
    if len(wm[0]) != len(xm[0]):
        raise QuantPTQError(f"입력 차원이 맞지 않습니다 (W {len(wm[0])} != X {len(xm[0])})")
    if group_size is not None:
        group_size = check_positive_int(group_size, "group_size")
    if act_order and group_size is not None:
        raise QuantPTQError("act_order=True는 group_size=None(per_channel)에서만 지원합니다")

    rows, cols = len(wm), len(wm[0])
    if prepared is None:
        prepared = gptq_prepare(xm, damp)
    hinv = prepared["hinv"]
    diag = prepared["diag"]
    assert isinstance(hinv, list) and isinstance(diag, list)

    if act_order:
        perm = sorted(range(cols), key=lambda j: -diag[j])
        h_p = [[hinv[perm[a]][perm[b]] for b in range(cols)] for a in range(cols)]
    else:
        perm = list(range(cols))
        h_p = hinv

    display_group = group_size if group_size is not None else None
    block = group_size if group_size is not None else cols
    qmax = symmetric_qmax(bits)
    levels = asymmetric_levels(bits)

    codes_orig: list[list[int]] = [[0] * cols for _ in range(rows)]
    scales_out: list[list[float]] = []
    zeros_out: list[list[float]] = [] if not symmetric else None  # type: ignore[assignment]

    for r in range(rows):
        wp = [wm[r][perm[a]] for a in range(cols)]
        row_scales: list[float] = []
        row_zeros: list[float] = []
        for b0 in range(0, cols, block):
            b1 = min(cols, b0 + block)
            segment = wp[b0:b1]
            if symmetric:
                max_abs = max(abs(v) for v in segment)
                scale = 0.0 if max_abs == 0.0 else max_abs / qmax
                offset = 0.0
            else:
                lo, hi = min(segment), max(segment)
                scale = 0.0 if hi == lo else (hi - lo) / levels
                offset = lo
            row_scales.append(scale)
            row_zeros.append(offset)
            for a in range(b0, b1):
                cur = wp[a]
                if symmetric:
                    code = 0 if scale == 0.0 else _clip_int(round_half_away(cur / scale), -qmax, qmax)
                    deq = code * scale
                else:
                    code = 0 if scale == 0.0 else _clip_int(
                        int(math.floor((cur - offset) / scale + 0.5)), 0, levels
                    )
                    deq = code * scale + offset
                err = (cur - deq) / h_p[a][a]
                if err != 0.0:
                    for b in range(a + 1, cols):
                        wp[b] -= err * h_p[a][b]
                wp[a] = deq
                codes_orig[r][perm[a]] = code
        scales_out.append(row_scales)
        if zeros_out is not None:
            zeros_out.append(row_zeros)

    if group_size is None:
        gran: str = "per_channel"
        stored_group = None
    else:
        gran = "per_group"
        stored_group = display_group
    return QuantizedWeight(
        rows=rows,
        cols=cols,
        bits=bits,
        symmetric=symmetric,
        gran=gran,
        group_size=stored_group,
        codes=codes_orig,
        scales=scales_out,
        zeros=zeros_out,
    )


def gptq_quantize_dequantize(
    weight: Sequence[Sequence[float]],
    x: Sequence[Sequence[float]],
    **kwargs: object,
) -> Matrix:
    return dequantize(gptq_quantize(weight, x, **kwargs))  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 메모리 · 대역폭 산술
# ---------------------------------------------------------------------------
def format_bits_per_param(
    bits: int,
    symmetric: bool = True,
    gran: str = "per_group",
    group_size: int | None = 128,
    out_channels: int = 4096,
    scale_bytes: int = 2,
    zero_bytes: int = 2,
) -> float:
    """실제 저장 비트/파라미터(코드 + 스케일/offset 보조 비트)."""
    bits = check_bits(bits) if bits <= 8 else _check_fp16_bits(bits)
    if bits == 16:
        return 16.0
    if gran != "per_group":
        group_size = None
    else:
        group_size = check_positive_int(group_size, "group_size")
    gran, group_size = check_granularity(gran, group_size)
    if gran == "per_tensor":
        return float(bits)
    if gran == "per_channel":
        aux_per_row = scale_bytes + (0 if symmetric else zero_bytes)
        return bits + 8.0 * aux_per_row / out_channels
    assert group_size is not None
    aux_per_group = scale_bytes + (0 if symmetric else zero_bytes)
    return bits + 8.0 * aux_per_group / group_size


def _check_fp16_bits(bits: object) -> int:
    if bits != 16:
        raise QuantPTQError(f"bits는 2~8 또는 16(fp16)이어야 합니다 (받은 값: {bits!r})")
    return 16


def model_weight_bytes(
    num_params: int,
    bits: int,
    symmetric: bool = True,
    gran: str = "per_group",
    group_size: int | None = 128,
    out_channels: int = 4096,
    scale_bytes: int = 2,
    zero_bytes: int = 2,
) -> dict[str, float]:
    """모델 전체 가중치 저장 바이트. 보조 바이트 수는 파라미터 수에서 바로 센다."""
    check_positive_int(num_params, "num_params")
    bpp = format_bits_per_param(bits, symmetric, gran, group_size, out_channels, scale_bytes, zero_bytes)
    total = num_params * bpp / 8.0
    if bits == 16:
        aux = 0.0
    elif gran == "per_tensor":
        aux = float(scale_bytes + (0 if symmetric else zero_bytes))
    elif gran == "per_channel":
        aux = float(out_channels * (scale_bytes + (0 if symmetric else zero_bytes)))
    else:
        assert group_size is not None
        blocks = num_params // group_size
        aux = float(blocks * (scale_bytes + (0 if symmetric else zero_bytes)))
    return {"total_bytes": total, "aux_bytes": aux, "bits_per_param": bpp}

def gpus_needed(total_bytes: float, capacity_bytes: float = 80e9) -> int:
    if capacity_bytes <= 0.0:
        raise QuantPTQError("capacity_bytes는 0보다 커야 합니다")
    return max(1, int(math.ceil(total_bytes / capacity_bytes)))


def decode_time_ms(total_bytes: float, bandwidth_bytes_s: float, n_gpu: int = 1) -> float:
    """배치 1 디코드 한 스텝의 메모리 바운드 지연(ms): 가중치 바이트 / (GPU 수 × BW)."""
    if bandwidth_bytes_s <= 0.0:
        raise QuantPTQError("bandwidth_bytes_s는 0보다 커야 합니다")
    check_positive_int(n_gpu, "n_gpu")
    return total_bytes / (bandwidth_bytes_s * n_gpu) * 1000.0


def tokens_per_second(total_bytes: float, bandwidth_bytes_s: float, n_gpu: int = 1) -> float:
    ms = decode_time_ms(total_bytes, bandwidth_bytes_s, n_gpu)
    return 1000.0 / ms


def context_tokens_to_match_weights(total_bytes: float, kv_bytes_per_token: float) -> float:
    """KV 캐시가 가중치와 같은 바이트가 되는 컨텍스트 길이(토큰)."""
    if kv_bytes_per_token <= 0.0:
        raise QuantPTQError("kv_bytes_per_token은 0보다 커야 합니다")
    return total_bytes / kv_bytes_per_token
