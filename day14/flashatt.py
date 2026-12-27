"""Day 14 - FlashAttention: 타일 어텐션 · online softmax · 참조 구현.

표준 라이브러리만 사용한다(numpy 미사용).

핵심 아이디어(FlashAttention, Dao et al. 2022):
- 어텐션 행렬 S = Q K^T / sqrt(d) 와 P = softmax(S) 를 (N×N) 통째로 HBM에 만들지 않는다.
- Q를 `block_q` 행씩, K/V를 `block_k` 행씩 잘라 **타일 단위**로 SRAM 안에서만 계산한다.
- K/V 타일을 하나씩 흘려보내며 softmax 통계를 **스트리밍**으로 갱신한다(online softmax):
    m_new = max(m_old, max(s_tile))
    l_new = l_old * exp(m_old − m_new) + Σ_j exp(s_j − m_new)
    acc_new = acc_old * exp(m_old − m_new) + Σ_j exp(s_j − m_new) · v_j
  마지막에 acc / l 이 정확히 softmax(S)·V 와 같다(근사가 아니다).
- causal 마스크는 대각선 위 타일을 통째로 건너뛴다(타일 안쪽 대각선 타일만 원소별 마스크).

이 모듈은 위 세 가지를 표준 라이브러리로 직접 구현하고, 비교용 참조 구현
(`dense_attention` 안정 두-패스, `naive_unstable_attention` 최댓값 빼기 없는 구현)을 함께 둔다.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

# exp(x) 가 IEEE-754 배정도에서 유한한 가장 큰 x ≈ log(DBL_MAX)
LOG_DOUBLE_MAX = math.log(1.7976931348623157e308)  # ≈ 709.78


class FlashAttentionError(ValueError):
    """입력이 약속한 형태(비어 있지 않은 2차원 숫자 행렬 등)와 다를 때 발생한다."""


# ---------------------------------------------------------------------------
# 검증·준비 도우미
# ---------------------------------------------------------------------------
def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def check_block_size(value: object, name: str = "block") -> int:
    if not _is_int(value) or value < 1:
        raise FlashAttentionError(f"{name}은 1 이상의 정수여야 합니다")
    return int(value)  # type: ignore[arg-type]


def resolve_scale(d: object, scale: object = None) -> float:
    """스케일이 None이면 1/sqrt(d), 아니면 0보다 큰 유한한 수."""
    if not _is_int(d) or d < 1:
        raise FlashAttentionError("d는 1 이상의 정수여야 합니다")
    if scale is None:
        return 1.0 / math.sqrt(float(d))  # type: ignore[arg-type]
    if isinstance(scale, bool) or not isinstance(scale, (int, float)):
        raise FlashAttentionError("scale은 숫자여야 합니다")
    value = float(scale)
    if math.isnan(value) or math.isinf(value) or value <= 0.0:
        raise FlashAttentionError("scale은 0보다 큰 유한한 수여야 합니다")
    return value


def _as_matrix(matrix: object, name: str) -> list[list[float]]:
    if not isinstance(matrix, (list, tuple)) or len(matrix) == 0:
        raise FlashAttentionError(f"{name}: 비어 있지 않은 2차원 행렬이어야 합니다")
    rows: list[list[float]] = []
    width: int | None = None
    for r, row in enumerate(matrix):
        if not isinstance(row, (list, tuple)) or len(row) == 0:
            raise FlashAttentionError(f"{name}[{r}]: 비어 있지 않은 행이어야 합니다")
        if width is None:
            width = len(row)
        elif len(row) != width:
            raise FlashAttentionError(f"{name}: 모든 행의 길이가 같아야 합니다")
        converted: list[float] = []
        for x in row:
            if isinstance(x, bool) or not isinstance(x, (int, float)):
                raise FlashAttentionError(f"{name}[{r}]: 숫자가 아닌 값이 있습니다")
            value = float(x)
            if math.isnan(value) or math.isinf(value):
                raise FlashAttentionError(f"{name}[{r}]: NaN/Inf는 허용하지 않습니다")
            converted.append(value)
        rows.append(converted)
    return rows


def prepare_qkv(
    Q: object,
    K: object,
    V: object,
    causal: object = False,
    scale: object = None,
) -> tuple[list[list[float]], list[list[float]], list[list[float]], float]:
    """Q, K, V를 검증하고 (q, k, v, scale)을 돌려준다. d_k = d_v = d 로 같다고 본다."""
    q = _as_matrix(Q, "Q")
    k = _as_matrix(K, "K")
    v = _as_matrix(V, "V")
    d = len(q[0])
    if len(k[0]) != d or len(v[0]) != d:
        raise FlashAttentionError("Q, K, V의 마지막 차원이 같아야 합니다")
    if len(k) != len(v):
        raise FlashAttentionError("K와 V의 길이(키 개수)가 같아야 합니다")
    if not isinstance(causal, bool):
        raise FlashAttentionError("causal은 bool이어야 합니다")
    if causal and len(q) != len(k):
        raise FlashAttentionError("causal 마스크는 질의 수와 키 수가 같을 때만 정의합니다")
    s = resolve_scale(d, scale)
    return q, k, v, s


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    total = 0.0
    for x, y in zip(a, b):
        total += x * y
    return total


# ---------------------------------------------------------------------------
# 참조 구현 (같은 double 정밀도, 경쟁 상대)
# ---------------------------------------------------------------------------
def softmax_row(scores: Sequence[float]) -> list[float]:
    """안정 softmax — 행 최댓값을 빼고 exp."""
    if not scores:
        raise FlashAttentionError("softmax_row: 비어 있는 점수열입니다")
    m = max(scores)
    exps = [math.exp(s - m) for s in scores]
    total = sum(exps)
    return [e / total for e in exps]


def dense_attention(
    Q: object,
    K: object,
    V: object,
    causal: bool = False,
    scale: object = None,
) -> list[list[float]]:
    """표준(비융합) 어텐션: (n_q×n_k) 점수 행렬과 확률 행렬을 통째로 만든다.

    softmax는 행 최댓값을 빼는 안정 버전(두 패스: max → exp·합).
    causal이면 질의 i는 키 0..i 만 본다(n_q == n_k).
    """
    q, k, v, s = prepare_qkv(Q, K, V, causal=causal, scale=scale)
    n_q, n_k, d = len(q), len(k), len(q[0])
    out: list[list[float]] = []
    for i in range(n_q):
        limit = min(i + 1, n_k) if causal else n_k
        scores = [s * _dot(q[i], k[j]) for j in range(limit)]
        probs = softmax_row(scores)
        acc = [0.0] * d
        for j, p in enumerate(probs):
            vj = v[j]
            for t in range(d):
                acc[t] += p * vj[t]
        out.append(acc)
    return out


def naive_unstable_attention(
    Q: object,
    K: object,
    V: object,
    causal: bool = False,
    scale: object = None,
) -> tuple[list[list[float]], dict[str, object]]:
    """최댓값을 빼지 않고 exp(s)를 바로 계산하는 '교과서 그대로' 어텐션.

    점수가 log(DBL_MAX) ≈ 709.78을 넘으면 exp가 inf로 넘쳐 합이 inf가 되고,
    inf/inf = NaN 이 된다. 어느 행이 실패했는지 함께 돌려준다.
    """
    q, k, v, s = prepare_qkv(Q, K, V, causal=causal, scale=scale)
    n_q, n_k, d = len(q), len(k), len(q[0])
    out: list[list[float]] = []
    overflow_rows: list[int] = []
    zero_sum_rows: list[int] = []
    max_logit = -math.inf
    for i in range(n_q):
        limit = min(i + 1, n_k) if causal else n_k
        scores = [s * _dot(q[i], k[j]) for j in range(limit)]
        row_max = max(scores)
        if row_max > max_logit:
            max_logit = row_max
        exps: list[float] = []
        overflow = False
        for x in scores:
            try:
                exps.append(math.exp(x))
            except OverflowError:
                exps.append(math.inf)
                overflow = True
        total = sum(exps)
        if overflow or not math.isfinite(total):
            overflow_rows.append(i)
            out.append([math.nan] * d)
            continue
        if total == 0.0:
            zero_sum_rows.append(i)
            out.append([math.nan] * d)
            continue
        acc = [0.0] * d
        for j, e in enumerate(exps):
            p = e / total
            vj = v[j]
            for t in range(d):
                acc[t] += p * vj[t]
        out.append(acc)
    info: dict[str, object] = {
        "failed_rows": len(overflow_rows) + len(zero_sum_rows),
        "overflow_rows": overflow_rows,
        "zero_sum_rows": zero_sum_rows,
        "max_logit": max_logit,
        "overflow_threshold": LOG_DOUBLE_MAX,
    }
    return out, info


# ---------------------------------------------------------------------------
# Online softmax (스트리밍) — FlashAttention의 핵심
# ---------------------------------------------------------------------------
class OnlineSoftmaxRow:
    """한 질의 행의 online softmax 누적 상태 (m, l, acc)와 재척도 이벤트 기록.

    m   : 지금까지 본 점수 중 최댓값 (러닝 최댓값)
    l   : Σ exp(s − m)
    acc : Σ exp(s − m) · v       (길이 d_v 벡터)
    새 타일의 최댓값이 m을 넘으면 m을 올리고, 이전 l·acc에 exp(m_old − m_new)를 곱해
    같은 기준(새 m)으로 다시 맞춘다 → 이것이 rescaling.
    """

    __slots__ = (
        "d_v",
        "m",
        "l",
        "acc",
        "updates",
        "rescale_events",
        "rescale_delta_max",
        "rescale_delta_sum",
    )

    def __init__(self, d_v: int):
        if not _is_int(d_v) or d_v < 1:
            raise FlashAttentionError("d_v는 1 이상의 정수여야 합니다")
        self.d_v = int(d_v)
        self.m = -math.inf
        self.l = 0.0
        self.acc = [0.0] * self.d_v
        self.updates = 0
        self.rescale_events = 0
        self.rescale_delta_max = 0.0
        self.rescale_delta_sum = 0.0

    def update(self, scores: Sequence[float], values: Sequence[Sequence[float]], rescale: bool = True) -> bool:
        """타일 하나(유효한 점수들 + 대응하는 V 행들)를 흘려보낸다. 재척도가 일어났으면 True."""
        if len(scores) == 0:
            return False
        if len(scores) != len(values):
            raise FlashAttentionError("scores와 values의 개수가 같아야 합니다")
        if not isinstance(rescale, bool):
            raise FlashAttentionError("rescale은 bool이어야 합니다")
        self.updates += 1
        m_tile = max(scores)
        rescaled = False
        if m_tile > self.m:
            if self.m != -math.inf:
                delta = m_tile - self.m
                self.rescale_events += 1
                self.rescale_delta_sum += delta
                if delta > self.rescale_delta_max:
                    self.rescale_delta_max = delta
                rescaled = True
                if rescale:  # 버그 재현용: rescale=False 면 m만 올리고 이전 누적은 안 고친다
                    correction = math.exp(self.m - m_tile)
                    self.l *= correction
                    acc = self.acc
                    for t in range(self.d_v):
                        acc[t] *= correction
            self.m = m_tile
        acc = self.acc
        added = 0.0
        for s, vj in zip(scores, values):
            if len(vj) != self.d_v:
                raise FlashAttentionError("values 행의 길이가 d_v와 다릅니다")
            w = math.exp(s - self.m)
            added += w
            for t in range(self.d_v):
                acc[t] += w * vj[t]
        self.l += added
        return rescaled

    def normalized(self) -> list[float]:
        """acc / l — 지금까지 본 모든 키에 대한 어텐션 출력."""
        if self.l <= 0.0 or not math.isfinite(self.l):
            raise FlashAttentionError("normalized: l이 양의 유한수가 아닙니다")
        return [a / self.l for a in self.acc]


def streaming_softmax_summary(scores: Sequence[float], block_k: int) -> dict[str, float]:
    """1차원 점수열을 block_k씩 흘려보내며 online softmax 통계 (m, l)를 갱신한다.

    값 벡터를 1.0으로 두면 acc == l 이 되므로 마지막 l을 정확한 두-패스 값과 비교할 수 있다.
    """
    bk = check_block_size(block_k, "block_k")
    values = list(scores)
    if not values:
        raise FlashAttentionError("streaming_softmax_summary: 비어 있는 점수열입니다")
    numeric: list[float] = []
    for x in values:
        if isinstance(x, bool) or not isinstance(x, (int, float)):
            raise FlashAttentionError("scores는 숫자여야 합니다")
        xf = float(x)
        if math.isnan(xf) or math.isinf(xf):
            raise FlashAttentionError("scores에 NaN/Inf가 있습니다")
        numeric.append(xf)
    row = OnlineSoftmaxRow(1)
    for start in range(0, len(numeric), bk):
        tile = numeric[start : start + bk]
        row.update(tile, [[1.0] for _ in tile])
    exact_m = max(numeric)
    exact_l = sum(math.exp(x - exact_m) for x in numeric)
    return {
        "m": row.m,
        "l": row.l,
        "rescale_events": row.rescale_events,
        "rescale_delta_max": row.rescale_delta_max,
        "exact_m": exact_m,
        "exact_l": exact_l,
        "l_rel_error": abs(row.l - exact_l) / exact_l,
    }


# ---------------------------------------------------------------------------
# 타일(블록) 어텐션 = FlashAttention 순전파
# ---------------------------------------------------------------------------
@dataclass
class TileStats:
    """tiled_attention 한 번의 실행 기록 — 타일 수·마스크 낭비·재척도 이벤트."""

    n_q: int
    n_k: int
    d: int
    block_q: int
    block_k: int
    causal: bool
    rescale: bool = True
    tiles_grid: int = 0
    tiles_computed: int = 0
    tiles_skipped: int = 0
    tiles_partial: int = 0
    computed_elements: int = 0   # 커널이 점수 계산을 수행한 타일 면적 (마스크된 슬롯 포함)
    valid_elements: int = 0      # 실제로 어텐션에 쓰이는 (i, j) 쌍
    rescale_events_total: int = 0
    rescale_delta_max: float = 0.0
    rescale_delta_mean: float = 0.0
    per_row_rescale_events: list[int] = field(default_factory=list)
    max_logit: float = -math.inf
    min_logit: float = math.inf

    def to_dict(self) -> dict[str, object]:
        computed = self.computed_elements
        valid = self.valid_elements
        return {
            "n_q": self.n_q,
            "n_k": self.n_k,
            "d": self.d,
            "block_q": self.block_q,
            "block_k": self.block_k,
            "causal": self.causal,
            "rescale": self.rescale,
            "tiles_grid": self.tiles_grid,
            "tiles_computed": self.tiles_computed,
            "tiles_skipped": self.tiles_skipped,
            "tiles_partial": self.tiles_partial,
            "computed_elements": computed,
            "valid_elements": valid,
            "masked_waste_fraction": (1.0 - valid / computed) if computed > 0 else 0.0,
            "rescale_events_total": self.rescale_events_total,
            "rescale_events_mean": (self.rescale_events_total / self.n_q) if self.n_q > 0 else 0.0,
            "rescale_delta_max": self.rescale_delta_max,
            "rescale_delta_mean": self.rescale_delta_mean,
            "max_logit": self.max_logit,
            "min_logit": self.min_logit,
        }


def tiled_attention(
    Q: object,
    K: object,
    V: object,
    block_q: int,
    block_k: int,
    causal: bool = False,
    scale: object = None,
    rescale: bool = True,
) -> tuple[list[list[float]], TileStats]:
    """FlashAttention 순전파 (표준 라이브러리 구현).

    - 바깥 루프: 질의 타일 Q_i (block_q 행)
    - 안쪽 루프: 키/값 타일 K_j, V_j (block_k 행) — online softmax로 누적
    - causal이면 키 타일의 첫 위치가 질의 타일 끝보다 뒤일 때 타일을 통째로 건너뛴다.
    - rescale=False 는 rescaling을 일부러 빼는 버그 재현용 스위치.
    """
    q, k, v, s = prepare_qkv(Q, K, V, causal=causal, scale=scale)
    bq = check_block_size(block_q, "block_q")
    bk = check_block_size(block_k, "block_k")
    if not isinstance(rescale, bool):
        raise FlashAttentionError("rescale은 bool이어야 합니다")
    n_q, n_k, d = len(q), len(k), len(q[0])
    stats = TileStats(
        n_q=n_q, n_k=n_k, d=d, block_q=bq, block_k=bk, causal=causal, rescale=rescale
    )
    n_q_blocks = (n_q + bq - 1) // bq
    n_k_blocks = (n_k + bk - 1) // bk
    stats.tiles_grid = n_q_blocks * n_k_blocks

    out: list[list[float]] = []
    max_logit = -math.inf
    min_logit = math.inf
    delta_sum = 0.0

    for q_start in range(0, n_q, bq):
        q_end = min(q_start + bq, n_q)
        rows = [OnlineSoftmaxRow(d) for _ in range(q_end - q_start)]
        for k_start in range(0, n_k, bk):
            k_end = min(k_start + bk, n_k)
            if causal and k_start >= q_end:
                # 이 키 타일의 모든 키가 질의 타일의 마지막 질의보다 뒤 → 통째로 건너뜀
                stats.tiles_skipped += 1
                continue
            stats.tiles_computed += 1
            stats.computed_elements += (q_end - q_start) * (k_end - k_start)
            if causal and k_end - 1 > q_start:
                stats.tiles_partial += 1  # 대각선에 걸친 타일: 원소별 마스크
            for r, i in enumerate(range(q_start, q_end)):
                qi = q[i]
                j_last = min(k_end, i + 1) if causal else k_end
                if j_last <= k_start:
                    continue
                scores = [s * _dot(qi, k[j]) for j in range(k_start, j_last)]
                tile_max = max(scores)
                if tile_max > max_logit:
                    max_logit = tile_max
                tile_min = min(scores)
                if tile_min < min_logit:
                    min_logit = tile_min
                rows[r].update(scores, v[k_start:j_last], rescale=rescale)
        for row in rows:
            out.append(row.normalized())
            stats.per_row_rescale_events.append(row.rescale_events)
            stats.rescale_events_total += row.rescale_events
            delta_sum += row.rescale_delta_sum
            if row.rescale_delta_max > stats.rescale_delta_max:
                stats.rescale_delta_max = row.rescale_delta_max

    stats.valid_elements = n_q * (n_q + 1) // 2 if causal else n_q * n_k
    stats.rescale_delta_mean = (delta_sum / stats.rescale_events_total) if stats.rescale_events_total > 0 else 0.0
    stats.max_logit = max_logit
    stats.min_logit = min_logit
    return out, stats


# ---------------------------------------------------------------------------
# 비교 지표
# ---------------------------------------------------------------------------
def attention_error(reference: Sequence[Sequence[float]], output: Sequence[Sequence[float]]) -> dict[str, float]:
    """참조 어텐션과의 오차. NaN/Inf가 있으면 개수만 세고 나머지로 지표를 계산한다."""
    if len(reference) == 0 or len(output) == 0:
        raise FlashAttentionError("비어 있지 않은 행렬이어야 합니다")
    if len(reference) != len(output) or len(reference[0]) != len(output[0]):
        raise FlashAttentionError("두 행렬의 크기가 같아야 합니다")
    n = len(reference)
    d = len(reference[0])
    nan_count = 0
    max_abs = 0.0
    total_abs = 0.0
    sq_diff = 0.0
    sq_ref = 0.0
    finite_count = 0
    for i in range(n):
        for j in range(d):
            r = float(reference[i][j])
            o = float(output[i][j])
            sq_ref += r * r
            if math.isnan(o) or math.isinf(o):
                nan_count += 1
                continue
            diff = abs(o - r)
            if diff > max_abs:
                max_abs = diff
            total_abs += diff
            sq_diff += diff * diff
            finite_count += 1
    total = n * d
    rel = math.sqrt(sq_diff / sq_ref) if sq_ref > 0.0 else (0.0 if sq_diff == 0.0 else math.inf)
    return {
        "max_abs_error": max_abs,
        "mean_abs_error": total_abs / total,
        "relative_l2_error": rel,
        "nan_count": float(nan_count),
        "finite_fraction": finite_count / total,
    }


def max_abs_difference(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> float:
    """두 행렬의 원소별 최대 절대 차 (NaN은 불일치로 센다)."""
    if len(a) != len(b) or len(a[0]) != len(b[0]):
        raise FlashAttentionError("두 행렬의 크기가 같아야 합니다")
    best = 0.0
    for row_a, row_b in zip(a, b):
        for x, y in zip(row_a, row_b):
            if math.isnan(x) or math.isnan(y):
                return math.inf
            diff = abs(x - y)
            if diff > best:
                best = diff
    return best
