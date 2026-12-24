"""Day 11 - KV Cache Quantization (INT8 / INT4): 대칭·비대칭 양자화와 per-token / per-channel / group-wise 배치.

Day 10에서 GQA/MQA로 KV 헤드 수를 줄여 KV 캐시 메모리를 아꼈다. 그런데 GQA를 쓰더라도
긴 컨텍스트의 캐시는 여전히 fp16으로 크다. Day 11은 **캐시에 담기는 숫자 자체를 낮은 비트로**
줄이는 KV Cache Quantization을 다룬다.

핵심 아이디어: K와 V의 분포가 다르다.
  - Key는 **채널(특징) 방향 이상치**가 모든 토큰에 걸쳐 반복된다 → 채널별(per-channel) 스케일이 잘 맞는다.
  - Value는 **토큰 방향 이상치**가 간헐적으로 크다 → 토큰별(per-token) 스케일이 잘 맞는다.
(KIVI: Liu et al., 2024가 K는 per-channel, V는 per-token으로 양자화하는 이유다.)

이 파일이 구현하는 것:
  - `quantize`, `dequantize`, `quantize_dequantize` — 대칭(symmetric)·비대칭(asymmetric) 균일 양자화.
    스케일 블록 배치 5가지:
        per_tensor       전체 행렬에 스케일 1개
        per_token        행(토큰)마다 1개 — 모든 채널을 하나의 스케일로
        per_channel      열(채널)마다 1개 — 모든 토큰을 하나의 스케일로
        per_group_rows   채널마다 토큰을 group_size개씩 묶어 스케일 1개
        per_group_cols   토큰마다 채널을 group_size개씩 묶어 스케일 1개
  - `QuantizedMatrix` — 코드(정수) + 블록 스케일(+offset)을 들고 있는양자화 행렬. 저장 바이트 수 계산.
  - `sqnr_db`, `relative_frobenius_error`, `max_abs_error`, `error_summary` — 양자화 오차 지표.
  - `attention_output`, `attention_metrics` — fp16 어텐션과 양자화 캐시 어텐션의 출력 오차·가중치 TV·argmax 일치율.
  - `QuantizedKVCache`, `kv_cache_quant_bytes`, `kv_cache_fp16_bytes`, `mixed_cache_bytes` — KV 캐시 저장량 산술.

구현·테스트는 표준 라이브러리만 사용한다. (NumPy 미사용)
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence

Matrix = list[list[float]]

__all__ = [
    "QuantError",
    "QuantizedMatrix",
    "QuantizedKVCache",
    "MODES",
    "check_matrix",
    "softmax",
    "block_count",
    "storage_bytes",
    "quantize",
    "dequantize",
    "quantize_dequantize",
    "sqnr_db",
    "relative_frobenius_error",
    "max_abs_error",
    "error_summary",
    "attention_output",
    "attention_metrics",
    "kv_cache_fp16_bytes",
    "kv_cache_quant_bytes",
    "mixed_cache_bytes",
]


class QuantError(ValueError):
    """Day 11 양자화 구현에서 잘못된 입력·차원을 알리는 예외."""


MODES = ("per_tensor", "per_token", "per_channel", "per_group_rows", "per_group_cols")
_GROUP_MODES = ("per_group_rows", "per_group_cols")


# ---------------------------------------------------------------------------
# 입력 검증
# ---------------------------------------------------------------------------
def _check_positive_int(value: object, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise QuantError(f"{name}는 1 이상의 정수여야 합니다 (받은 값: {value!r})")
    return value


def _check_bits(bits: object) -> int:
    if not isinstance(bits, int) or isinstance(bits, bool) or not (2 <= bits <= 8):
        raise QuantError(f"bits는 2~8 사이의 정수여야 합니다 (받은 값: {bits!r})")
    return bits


def _check_mode(mode: object, group_size: object = None) -> tuple[str, int | None]:
    if mode not in MODES:
        raise QuantError(f"mode는 {MODES} 중 하나여야 합니다 (받은 값: {mode!r})")
    if mode in _GROUP_MODES:
        group_size = _check_positive_int(group_size, "group_size")
        return mode, group_size
    if group_size is not None:
        raise QuantError(f"mode={mode!r}는 group_size를 받지 않습니다 (받은 값: {group_size!r})")
    return mode, None


def _to_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise QuantError(f"{name}는 실수여야 합니다 (받은 값: {value!r})")
    out = float(value)
    if not math.isfinite(out):
        raise QuantError(f"{name}는 유한한 실수여야 합니다 (받은 값: {value!r})")
    return out


def check_matrix(
    matrix: Iterable[Iterable[float]],
    name: str = "matrix",
    num_features: int | None = None,
    min_rows: int = 1,
) -> Matrix:
    """2차원 실수 행렬을 복사해 검증한다. 빈 행·열, NaN/inf, 들쭉날쭉한 행 길이를 거부한다."""
    try:
        rows = list(matrix)  # type: ignore[arg-type]
    except TypeError as exc:
        raise QuantError(f"{name}는 2차원 행렬이어야 합니다") from exc
    if len(rows) < min_rows:
        raise QuantError(f"{name}의 행이 {min_rows}개 이상이어야 합니다 (받은 값: {len(rows)})")
    out: Matrix = []
    width: int | None = None
    for r, row in enumerate(rows):
        if isinstance(row, (str, bytes)):
            raise QuantError(f"{name}의 {r}번째 행이 시퀀스가 아닙니다")
        try:
            values = list(row)
        except TypeError as exc:
            raise QuantError(f"{name}는 2차원 행렬이어야 합니다 ({r}번째 행)") from exc
        if not values:
            raise QuantError(f"{name}의 {r}번째 행이 비어 있습니다")
        if width is None:
            width = len(values)
        elif len(values) != width:
            raise QuantError(
                f"{name}의 행 길이가 일정해야 합니다 ({r}번째 행: {len(values)}, 기대: {width})"
            )
        out.append([_to_float(value, f"{name}[{r}][{c}]") for c, value in enumerate(values)])
    if num_features is not None and width != num_features:
        raise QuantError(
            f"{name}의 열 수가 {num_features}이어야 합니다 (받은 값: {width})"
        )
    return out


def _check_same_shape(a: Matrix, b: Matrix, names: tuple[str, str] = ("a", "b")) -> None:
    if len(a) != len(b) or len(a[0]) != len(b[0]):
        raise QuantError(
            f"{names[0]}와 {names[1]}의 모양이 같아야 합니다 "
            f"({len(a)}x{len(a[0])} vs {len(b)}x{len(b[0])})"
        )
    for r, (ra, rb) in enumerate(zip(a, b)):
        if len(ra) != len(rb):
            raise QuantError(f"{names[0]}와 {names[1]}의 {r}행 길이가 다릅니다")


# ---------------------------------------------------------------------------
# 스케일 블록 배치
# ---------------------------------------------------------------------------
def _block_layout(
    rows: int, cols: int, mode: str, group_size: int | None
) -> tuple[list[int], list[int], int, int]:
    """각 행·열이 속한 스케일 블록 인덱스와 블록 격자 모양 (n_row_blocks, n_col_blocks)."""
    if mode == "per_tensor":
        return [0] * rows, [0] * cols, 1, 1
    if mode == "per_token":
        return list(range(rows)), [0] * cols, rows, 1
    if mode == "per_channel":
        return [0] * rows, list(range(cols)), 1, cols
    assert group_size is not None
    if mode == "per_group_rows":
        row_block = [i // group_size for i in range(rows)]
        col_block = list(range(cols))
        return row_block, col_block, (rows + group_size - 1) // group_size, cols
    # per_group_cols
    row_block = list(range(rows))
    col_block = [j // group_size for j in range(cols)]
    return row_block, col_block, rows, (cols + group_size - 1) // group_size


def block_count(rows: int, cols: int, mode: str, group_size: int | None = None) -> int:
    """행렬 하나에 필요한 스케일 블록(스케일 값) 개수."""
    rows = _check_positive_int(rows, "rows")
    cols = _check_positive_int(cols, "cols")
    mode, group_size = _check_mode(mode, group_size)
    _, _, nr, nc = _block_layout(rows, cols, mode, group_size)
    return nr * nc


def storage_bytes(
    rows: int,
    cols: int,
    bits: int,
    mode: str = "per_token",
    group_size: int | None = None,
    symmetric: bool = True,
    aux_bytes: int = 2,
) -> dict[str, int]:
    """양자화 행렬 하나의 저장 바이트 수.

    - 코드: `rows*cols*bits` 비트를 바이트로 올림(INT4는 두 원소를 1바이트에 패킹).
    - 보조 값: 블록마다 스케일 1개(fp16=2바이트). 비대칭이면 offset 1개를 더한다.
    """
    rows = _check_positive_int(rows, "rows")
    cols = _check_positive_int(cols, "cols")
    bits = _check_bits(bits)
    mode, group_size = _check_mode(mode, group_size)
    _check_positive_int(aux_bytes, "aux_bytes")
    if not isinstance(symmetric, bool):
        raise QuantError("symmetric은 True/False여야 합니다")
    blocks = block_count(rows, cols, mode, group_size)
    code_bytes = (rows * cols * bits + 7) // 8
    scale_bytes = blocks * aux_bytes
    offset_bytes = 0 if symmetric else blocks * aux_bytes
    return {
        "blocks": blocks,
        "code_bytes": code_bytes,
        "scale_bytes": scale_bytes,
        "offset_bytes": offset_bytes,
        "total_bytes": code_bytes + scale_bytes + offset_bytes,
    }


# ---------------------------------------------------------------------------
# 양자화 행렬
# ---------------------------------------------------------------------------
def _round_half_away(value: float) -> int:
    """0.5를 0에서 멀어지는 쪽으로 반올림한다(파이썬 round의 짝수 반올림과 다름)."""
    if value >= 0.0:
        return int(math.floor(value + 0.5))
    return -int(math.floor(-value + 0.5))


class QuantizedMatrix:
    """균일 양자화된 행렬: 정수 코드 + 블록별 스케일(+ 비대칭이면 offset).

    대칭(symmetric):  q = clip(round(x / scale), -qmax, qmax),  qmax = 2^(bits-1) - 1
                       x_hat = q * scale
    비대칭(asymmetric): scale = (max - min) / (2^bits - 1),  offset = min
                       q = clip(floor((x - offset) / scale + 0.5), 0, 2^bits - 1)
                       x_hat = q * scale + offset
    블록의 범위가 0이면 scale = 0, 코드는 0으로 두고 복원값은 0(대칭) 또는 min(비대칭)이다.
    """

    def __init__(
        self,
        rows: int,
        cols: int,
        bits: int,
        mode: str,
        group_size: int | None,
        symmetric: bool,
        codes: Matrix,
        scales: Matrix,
        offsets: Matrix | None,
    ) -> None:
        self.rows = rows
        self.cols = cols
        self.bits = bits
        self.mode = mode
        self.group_size = group_size
        self.symmetric = symmetric
        self.codes = codes
        self.scales = scales
        self.offsets = offsets
        self._row_block, self._col_block, self.num_row_blocks, self.num_col_blocks = _block_layout(
            rows, cols, mode, group_size
        )

    @property
    def num_scale_blocks(self) -> int:
        return self.num_row_blocks * self.num_col_blocks

    @property
    def qmax(self) -> int:
        return (1 << (self.bits - 1)) - 1

    @property
    def num_levels(self) -> int:
        return (1 << self.bits) - 1

    def dequantize(self) -> Matrix:
        out: Matrix = []
        for i in range(self.rows):
            rb = self._row_block[i]
            code_row = self.codes[i]
            row: list[float] = []
            for j in range(self.cols):
                cb = self._col_block[j]
                value = code_row[j] * self.scales[rb][cb]
                if self.offsets is not None:
                    value += self.offsets[rb][cb]
                row.append(value)
            out.append(row)
        return out

    def storage_breakdown(self, aux_bytes: int = 2) -> dict[str, int]:
        rows, cols = self.rows, self.cols
        blocks = self.num_scale_blocks
        code_bytes = (rows * cols * self.bits + 7) // 8
        scale_bytes = blocks * aux_bytes
        offset_bytes = 0 if self.symmetric else blocks * aux_bytes
        return {
            "blocks": blocks,
            "code_bytes": code_bytes,
            "scale_bytes": scale_bytes,
            "offset_bytes": offset_bytes,
            "total_bytes": code_bytes + scale_bytes + offset_bytes,
        }

    def total_bytes(self, aux_bytes: int = 2) -> int:
        return self.storage_breakdown(aux_bytes)["total_bytes"]

    def describe(self) -> dict[str, object]:
        info: dict[str, object] = {
            "rows": self.rows,
            "cols": self.cols,
            "bits": self.bits,
            "mode": self.mode,
            "group_size": self.group_size,
            "symmetric": self.symmetric,
            "num_scale_blocks": self.num_scale_blocks,
        }
        info.update(self.storage_breakdown())
        return info


def quantize(
    matrix: Iterable[Iterable[float]],
    bits: int,
    mode: str = "per_token",
    group_size: int | None = None,
    symmetric: bool = True,
) -> QuantizedMatrix:
    """행렬을 균일 양자화해 `QuantizedMatrix`로 돌려준다."""
    x = check_matrix(matrix, "matrix")
    rows = len(x)
    cols = len(x[0])
    bits = _check_bits(bits)
    mode, group_size = _check_mode(mode, group_size)
    if not isinstance(symmetric, bool):
        raise QuantError("symmetric은 True/False여야 합니다")
    row_block, col_block, nr, nc = _block_layout(rows, cols, mode, group_size)

    mins = [[math.inf] * nc for _ in range(nr)]
    maxs = [[-math.inf] * nc for _ in range(nr)]
    for i in range(rows):
        rb = row_block[i]
        for j in range(cols):
            cb = col_block[j]
            value = x[i][j]
            if value < mins[rb][cb]:
                mins[rb][cb] = value
            if value > maxs[rb][cb]:
                maxs[rb][cb] = value

    scales = [[0.0] * nc for _ in range(nr)]
    offsets: Matrix | None = None if symmetric else [[0.0] * nc for _ in range(nr)]
    codes: Matrix = [[0] * cols for _ in range(rows)]

    if symmetric:
        qmax = (1 << (bits - 1)) - 1
        for r in range(nr):
            for c in range(nc):
                magnitude = max(abs(mins[r][c]), abs(maxs[r][c]))
                scales[r][c] = magnitude / qmax if magnitude > 0.0 else 0.0
        for i in range(rows):
            rb = row_block[i]
            for j in range(cols):
                cb = col_block[j]
                scale = scales[rb][cb]
                if scale == 0.0:
                    codes[i][j] = 0
                else:
                    q = _round_half_away(x[i][j] / scale)
                    codes[i][j] = max(-qmax, min(qmax, q))
    else:
        levels = (1 << bits) - 1
        assert offsets is not None
        for r in range(nr):
            for c in range(nc):
                lo = mins[r][c]
                hi = maxs[r][c]
                span = hi - lo
                scales[r][c] = span / levels if span > 0.0 else 0.0
                offsets[r][c] = lo
        for i in range(rows):
            rb = row_block[i]
            for j in range(cols):
                cb = col_block[j]
                scale = scales[rb][cb]
                if scale == 0.0:
                    codes[i][j] = 0
                else:
                    q = int(math.floor((x[i][j] - offsets[rb][cb]) / scale + 0.5))
                    codes[i][j] = max(0, min(levels, q))

    return QuantizedMatrix(rows, cols, bits, mode, group_size, symmetric, codes, scales, offsets)


def dequantize(qm: QuantizedMatrix) -> Matrix:
    if not isinstance(qm, QuantizedMatrix):
        raise QuantError("dequantize는 QuantizedMatrix를 받아야 합니다")
    return qm.dequantize()


def quantize_dequantize(
    matrix: Iterable[Iterable[float]],
    bits: int,
    mode: str = "per_token",
    group_size: int | None = None,
    symmetric: bool = True,
) -> Matrix:
    """양자화했다가 곧바로 복원한(fake-quant) 행렬을 돌려준다."""
    return quantize(matrix, bits, mode=mode, group_size=group_size, symmetric=symmetric).dequantize()


# ---------------------------------------------------------------------------
# 오차 지표
# ---------------------------------------------------------------------------
def _frobenius_sq(a: Matrix) -> float:
    return sum(value * value for row in a for value in row)


def sqnr_db(reference: Matrix, approx: Matrix) -> float:
    """신호 대 양자화 잡음비(dB): 10 * log10(Σx² / Σ(x - x̂)²). 잡음이 0이면 +inf."""
    ref = check_matrix(reference, "reference")
    q = check_matrix(approx, "approx")
    _check_same_shape(ref, q, ("reference", "approx"))
    signal = _frobenius_sq(ref)
    if signal == 0.0:
        raise QuantError("reference가 모두 0이어서 SQNR을 정의할 수 없습니다")
    noise = sum((a - b) ** 2 for ra, rb in zip(ref, q) for a, b in zip(ra, rb))
    if noise == 0.0:
        return math.inf
    return 10.0 * math.log10(signal / noise)


def relative_frobenius_error(reference: Matrix, approx: Matrix) -> float:
    ref = check_matrix(reference, "reference")
    q = check_matrix(approx, "approx")
    _check_same_shape(ref, q, ("reference", "approx"))
    signal = _frobenius_sq(ref)
    if signal == 0.0:
        raise QuantError("reference가 모두 0이어서 상대 오차를 정의할 수 없습니다")
    noise = sum((a - b) ** 2 for ra, rb in zip(ref, q) for a, b in zip(ra, rb))
    return math.sqrt(noise / signal)


def max_abs_error(reference: Matrix, approx: Matrix) -> float:
    ref = check_matrix(reference, "reference")
    q = check_matrix(approx, "approx")
    _check_same_shape(ref, q, ("reference", "approx"))
    return max(abs(a - b) for ra, rb in zip(ref, q) for a, b in zip(ra, rb))


def error_summary(reference: Matrix, approx: Matrix) -> dict[str, float]:
    return {
        "sqnr_db": sqnr_db(reference, approx),
        "relative_error": relative_frobenius_error(reference, approx),
        "max_abs_error": max_abs_error(reference, approx),
    }


# ---------------------------------------------------------------------------
# 어텐션과 양자화 오차
# ---------------------------------------------------------------------------
def softmax(values: Sequence[float]) -> list[float]:
    """최댓값을 빼는 안정적인 softmax. 빈 입력·모두 -inf면 QuantError."""
    if not values:
        raise QuantError("softmax 입력이 비어 있습니다")
    items = [_to_float(value, "softmax") if value != float("-inf") else value for value in values]
    peak = max(items)
    if peak == float("-inf"):
        raise QuantError("softmax 입력이 모두 -inf입니다")
    exps = [math.exp(value - peak) for value in items]
    total = sum(exps)
    if total <= 0.0 or not math.isfinite(total):
        raise QuantError("softmax 정규화 값이 유효하지 않습니다")
    return [value / total for value in exps]


def attention_output(
    Q: Iterable[Iterable[float]],
    K: Iterable[Iterable[float]],
    V: Iterable[Iterable[float]],
    scale: float | None = None,
) -> tuple[Matrix, Matrix]:
    """단일 head 어텐션: O = softmax(scale * Q K^T) V. (O, P)를 돌려준다.

    Q: n_q x d, K: n_k x d, V: n_k x d_v. scale이 None이면 1/sqrt(d).
    """
    q = check_matrix(Q, "Q")
    k = check_matrix(K, "K")
    v = check_matrix(V, "V")
    d = len(q[0])
    if len(k[0]) != d:
        raise QuantError(f"Q와 K의 열 수가 달라야 합니다 ({d} vs {len(k[0])})")
    if len(v) != len(k):
        raise QuantError(f"K와 V의 행 수(토큰 수)가 달라야 합니다 ({len(k)} vs {len(v)})")
    if scale is None:
        scale_value = 1.0 / math.sqrt(d)
    else:
        _to_float(scale, "scale")
        if scale <= 0:
            raise QuantError("scale은 0보다 커야 합니다")
        scale_value = float(scale)

    probs: Matrix = []
    out: Matrix = []
    d_v = len(v[0])
    for i in range(len(q)):
        scores = [
            scale_value * sum(q[i][t] * k[j][t] for t in range(d)) for j in range(len(k))
        ]
        p_row = softmax(scores)
        probs.append(p_row)
        out.append([sum(p_row[j] * v[j][t] for j in range(len(v))) for t in range(d_v)])
    return out, probs


def attention_metrics(
    Q: Iterable[Iterable[float]],
    K: Iterable[Iterable[float]],
    V: Iterable[Iterable[float]],
    K_hat: Iterable[Iterable[float]],
    V_hat: Iterable[Iterable[float]],
    scale: float | None = None,
) -> dict[str, float]:
    """fp16 어텐션(K, V)과 양자화 캐시 어텐션(K_hat, V_hat)을 비교한다.

    반환: output_relative_error, output_max_abs_error, weight_tv_distance,
          weight_max_abs_error, argmax_match_rate
    """
    exact_out, exact_p = attention_output(Q, K, V, scale=scale)
    approx_out, approx_p = attention_output(Q, K_hat, V_hat, scale=scale)
    _check_same_shape(exact_out, approx_out, ("exact_out", "approx_out"))

    out_rel = relative_frobenius_error(exact_out, approx_out)
    out_max = max_abs_error(exact_out, approx_out)

    tv_total = 0.0
    weight_max = 0.0
    matches = 0
    n_q = len(exact_p)
    n_k = len(exact_p[0])
    for i in range(n_q):
        tv_total += 0.5 * sum(abs(a - b) for a, b in zip(exact_p[i], approx_p[i]))
        weight_max = max(weight_max, max(abs(a - b) for a, b in zip(exact_p[i], approx_p[i])))
        if max(range(n_k), key=lambda j: exact_p[i][j]) == max(
            range(n_k), key=lambda j: approx_p[i][j]
        ):
            matches += 1
    return {
        "output_relative_error": out_rel,
        "output_max_abs_error": out_max,
        "weight_tv_distance": tv_total / n_q,
        "weight_max_abs_error": weight_max,
        "argmax_match_rate": matches / n_q,
    }


# ---------------------------------------------------------------------------
# 양자화 KV 캐시와 저장량 산술
# ---------------------------------------------------------------------------
def _normalize_spec(spec: dict[str, object]) -> dict[str, object]:
    bits = _check_bits(spec.get("bits"))
    mode, group_size = _check_mode(spec.get("mode", "per_token"), spec.get("group_size"))
    symmetric = spec.get("symmetric", True)
    if not isinstance(symmetric, bool):
        raise QuantError("symmetric은 True/False여야 합니다")
    return {"bits": bits, "mode": mode, "group_size": group_size, "symmetric": symmetric}


class QuantizedKVCache:
    """여러 층·KV 헤드의 K/V 행렬(T x d_k)을 QuantizedMatrix로 보관하는 정적 캐시.

    `quantize_from(keys, values)`에 [layer][kv_head] → (T x d_k) 행렬 중첩 리스트를 넘기면
    각 행렬을 스펙대로 양자화해 들고 있다가 `num_bytes()`로 실제 저장량을 셀 수 있다.
    (디코딩 중 토큰이 늘어날 때마다 다시 양자화하는 온라인 캐시가 아니라, 모아 둔 캐시를
    한 번에 양자화하는 off-line 표현이다.)
    """

    def __init__(
        self,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        k_spec: dict[str, object],
        v_spec: dict[str, object],
    ) -> None:
        self.num_layers = _check_positive_int(num_layers, "num_layers")
        self.num_kv_heads = _check_positive_int(num_kv_heads, "num_kv_heads")
        self.head_dim = _check_positive_int(head_dim, "head_dim")
        self.k_spec = _normalize_spec(k_spec)
        self.v_spec = _normalize_spec(v_spec)
        self.keys: list[list[QuantizedMatrix | None]] = [
            [None] * self.num_kv_heads for _ in range(self.num_layers)
        ]
        self.values: list[list[QuantizedMatrix | None]] = [
            [None] * self.num_kv_heads for _ in range(self.num_layers)
        ]
        self.seq_len: int | None = None

    def quantize_from(self, keys: Sequence[Sequence[Matrix]], values: Sequence[Sequence[Matrix]]) -> None:
        if len(keys) != self.num_layers or len(values) != self.num_layers:
            raise QuantError(
                f"층 수가 {self.num_layers}이어야 합니다 (받은 값: {len(keys)}, {len(values)})"
            )
        self.seq_len = None
        for layer in range(self.num_layers):
            if len(keys[layer]) != self.num_kv_heads or len(values[layer]) != self.num_kv_heads:
                raise QuantError(
                    f"{layer}층의 KV 헤드 수가 {self.num_kv_heads}이어야 합니다 "
                    f"(받은 값: {len(keys[layer])}, {len(values[layer])})"
                )
            for g in range(self.num_kv_heads):
                k_mat = check_matrix(keys[layer][g], f"keys[{layer}][{g}]")
                v_mat = check_matrix(values[layer][g], f"values[{layer}][{g}]")
                if len(k_mat[0]) != self.head_dim or len(v_mat[0]) != self.head_dim:
                    raise QuantError(
                        f"head_dim이 {self.head_dim}이어야 합니다 "
                        f"(받은 값: {len(k_mat[0])}, {len(v_mat[0])})"
                    )
                if len(k_mat) != len(v_mat):
                    raise QuantError(
                        f"K와 V의 토큰 수가 달라야 합니다 ({len(k_mat)} vs {len(v_mat)})"
                    )
                if self.seq_len is None:
                    self.seq_len = len(k_mat)
                elif len(k_mat) != self.seq_len:
                    raise QuantError(
                        f"모든 KV 헤드의 토큰 수가 {self.seq_len}이어야 합니다 ({layer}층 {g}번: {len(k_mat)})"
                    )
                self.keys[layer][g] = quantize(k_mat, **self.k_spec)  # type: ignore[arg-type]
                self.values[layer][g] = quantize(v_mat, **self.v_spec)  # type: ignore[arg-type]

    def storage_breakdown(self, aux_bytes: int = 2) -> dict[str, int]:
        totals = {"blocks": 0, "code_bytes": 0, "scale_bytes": 0, "offset_bytes": 0, "total_bytes": 0}
        for grid in (self.keys, self.values):
            for layer in grid:
                for item in layer:
                    if item is None:
                        continue
                    info = item.storage_breakdown(aux_bytes)
                    for key in totals:
                        totals[key] += info[key]
        return totals

    def num_bytes(self, aux_bytes: int = 2) -> int:
        return self.storage_breakdown(aux_bytes)["total_bytes"]

    def dequantized(self) -> tuple[list[list[Matrix]], list[list[Matrix]]]:
        if self.seq_len is None:
            raise QuantError("quantize_from을 먼저 호출해야 합니다")
        keys_out: list[list[Matrix]] = []
        values_out: list[list[Matrix]] = []
        for layer in range(self.num_layers):
            k_layer: list[Matrix] = []
            v_layer: list[Matrix] = []
            for g in range(self.num_kv_heads):
                k_item = self.keys[layer][g]
                v_item = self.values[layer][g]
                assert k_item is not None and v_item is not None
                k_layer.append(k_item.dequantize())
                v_layer.append(v_item.dequantize())
            keys_out.append(k_layer)
            values_out.append(v_layer)
        return keys_out, values_out

    def describe(self) -> dict[str, object]:
        info: dict[str, object] = {
            "num_layers": self.num_layers,
            "num_kv_heads": self.num_kv_heads,
            "head_dim": self.head_dim,
            "seq_len": self.seq_len,
            "k_spec": dict(self.k_spec),
            "v_spec": dict(self.v_spec),
        }
        info.update(self.storage_breakdown())
        return info


def kv_cache_fp16_bytes(
    seq_len: int,
    num_kv_heads: int,
    head_dim: int,
    num_layers: int,
    batch_size: int = 1,
    dtype_bytes: int = 2,
) -> int:
    """fp16 KV 캐시 바이트: 2(K,V) * B * L * G * T * d_k * dtype_bytes."""
    seq_len = _check_positive_int(seq_len, "seq_len")
    num_kv_heads = _check_positive_int(num_kv_heads, "num_kv_heads")
    head_dim = _check_positive_int(head_dim, "head_dim")
    num_layers = _check_positive_int(num_layers, "num_layers")
    batch_size = _check_positive_int(batch_size, "batch_size")
    dtype_bytes = _check_positive_int(dtype_bytes, "dtype_bytes")
    return 2 * batch_size * num_layers * num_kv_heads * seq_len * head_dim * dtype_bytes


def kv_cache_quant_bytes(
    seq_len: int,
    num_kv_heads: int,
    head_dim: int,
    num_layers: int,
    spec: dict[str, object],
    batch_size: int = 1,
    aux_bytes: int = 2,
) -> dict[str, int]:
    """K와 V를 같은 스펙으로 양자화했을 때 KV 캐시 저장 바이트(배치 B, 층 L, KV 헤드 G)."""
    seq_len = _check_positive_int(seq_len, "seq_len")
    num_kv_heads = _check_positive_int(num_kv_heads, "num_kv_heads")
    head_dim = _check_positive_int(head_dim, "head_dim")
    num_layers = _check_positive_int(num_layers, "num_layers")
    batch_size = _check_positive_int(batch_size, "batch_size")
    normalized = _normalize_spec(spec)
    per_matrix = storage_bytes(
        seq_len,
        head_dim,
        normalized["bits"],  # type: ignore[arg-type]
        normalized["mode"],  # type: ignore[arg-type]
        normalized["group_size"],  # type: ignore[arg-type]
        normalized["symmetric"],  # type: ignore[arg-type]
        aux_bytes,
    )
    matrices = 2 * batch_size * num_layers * num_kv_heads
    result = {key: value * matrices for key, value in per_matrix.items()}
    result["bytes_per_token"] = result["total_bytes"] // (batch_size * seq_len)
    return result


def mixed_cache_bytes(
    seq_len: int,
    num_kv_heads: int,
    head_dim: int,
    num_layers: int,
    k_spec: dict[str, object] | None,
    v_spec: dict[str, object] | None,
    batch_size: int = 1,
    aux_bytes: int = 2,
) -> dict[str, int]:
    """K와 V에 서로 다른 스펙을 주는 혼합 정밀도 캐시 바이트. None이면 그쪽은 fp16(2바이트)."""
    seq_len = _check_positive_int(seq_len, "seq_len")
    num_kv_heads = _check_positive_int(num_kv_heads, "num_kv_heads")
    head_dim = _check_positive_int(head_dim, "head_dim")
    num_layers = _check_positive_int(num_layers, "num_layers")
    batch_size = _check_positive_int(batch_size, "batch_size")
    matrices_one_side = batch_size * num_layers * num_kv_heads
    totals = {"blocks": 0, "code_bytes": 0, "scale_bytes": 0, "offset_bytes": 0, "total_bytes": 0}

    for spec in (k_spec, v_spec):
        if spec is None:
            # 그대로 fp16(2바이트)로 둔 쪽
            totals["code_bytes"] += seq_len * head_dim * 2 * matrices_one_side
            continue
        normalized = _normalize_spec(spec)
        per_matrix = storage_bytes(
            seq_len,
            head_dim,
            normalized["bits"],  # type: ignore[arg-type]
            normalized["mode"],  # type: ignore[arg-type]
            normalized["group_size"],  # type: ignore[arg-type]
            normalized["symmetric"],  # type: ignore[arg-type]
            aux_bytes,
        )
        for key in ("blocks", "code_bytes", "scale_bytes", "offset_bytes"):
            totals[key] += per_matrix[key] * matrices_one_side
    totals["total_bytes"] = (
        totals["code_bytes"] + totals["scale_bytes"] + totals["offset_bytes"]
    )
    totals["bytes_per_token"] = totals["total_bytes"] // (batch_size * seq_len)
    return totals


def _fmt(value: float) -> str:
    return f"{value:.6g}"


def main() -> None:  # pragma: no cover - 간단한 손 확인용
    matrix = [[1.0, -2.0, 0.5], [3.0, 0.25, -1.5]]
    qm = quantize(matrix, bits=4, mode="per_token")
    back = dequantize(qm)
    print("INT4 per-token 예:", back)
    print("SQNR(dB):", _fmt(sqnr_db(matrix, back)))
    print("저장 바이트:", qm.total_bytes())


if __name__ == "__main__":
    main()
