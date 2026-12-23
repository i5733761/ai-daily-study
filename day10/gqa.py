"""Day 10 - Grouped-Query Attention (GQA)와 Multi-Query Attention (MQA)를 직접 구현한다.

Day 05에서 Multi-Head Attention(MHA)을 만들었고, Day 07에서 KV Cache로 디코딩 비용을
줄이는 방법을 봤다. 그런데 KV Cache는 **KV 헤드 수에 비례해서** 커진다. Day 09(위치 인코딩)
뒤에 현대 LLM이 가장 널리 쓰는 변형이 바로 **KV 헤드를 질의 헤드보다 적게 두는 것**이다.

    MHA  (Multi-Head Attention)      : 질의 헤드 H개, KV 헤드 H개  (1:1)
    GQA  (Grouped-Query Attention)   : 질의 헤드 H개, KV 헤드 G개  (H/G개 질의가 KV 1개 공유)
    MQA  (Multi-Query Attention)     : 질의 헤드 H개, KV 헤드 1개  (모든 질의가 KV 1개 공유)

    Q = X W_q + b_q        (n x d_model,  H = num_heads 개 head, head 차원 d_k = d_model / H)
    K = X W_k + b_k        (n x G*d_k)    G = num_kv_heads,  group_size = H / G
    V = X W_v + b_v        (n x G*d_k)
    질의 head h는 KV head g = h // group_size 를 본다.
    O_h, P_h = Attention(Q_h, K_g, V_g, mask)
    C = [O_0 | O_1 | ... | O_{H-1}],   Y = C W_o + b_o

    파라미터 수:
        MHA:  W_q, W_o (d x d) + W_k, W_v (d x d)         = 4 d^2 (+ bias 4d)
        GQA:  W_q, W_o (d x d) + W_k, W_v (d x G*d_k)     = 2 d^2 + 2 d^2 * G/H
        MQA:  2 d^2 + 2 d^2 / H
    KV Cache(한 토큰, 한 층)의 실수 개수:  2 * G * d_k   (K와 V)
    → GQA/MQA가 줄이는 것은 **KV 캐시 메모리와 디코딩 시 KV 읽기량**이지,
      QK^T 점수 계산(질의 헤드 H개 × 모든 키)이 아니다(실험 3에서 확인).

디코딩용 `GQAKVCache`와 한 토큰씩 처리하는 `GroupedQueryAttention.decode_step`도 넣었다.
그리고 학습된 MHA를 GQA/MQA로 바꾸는 표준 요령 **KV 헤드 평균 풀링**(uptraining 초기화)
`mean_pool_kv_to_gqa`도 구현한다.

NumPy 없이 표준 라이브러리만 쓴다(Day 01~09와 같은 이유).

실행 예:
    python3 day10/gqa.py
"""

from __future__ import annotations

import math
import random
from typing import Iterable, Sequence

Matrix = list[list[float]]
BoolMatrix = list[list[bool]]


class GQAError(ValueError):
    """GQA 층의 인자나 입력이 약속과 다를 때 발생한다."""


# ---------------------------------------------------------------------------
# 입력 검증과 기본 도우미
# ---------------------------------------------------------------------------
def _check_positive_int(value: object, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise GQAError(f"{name}은(는) 1 이상의 정수여야 합니다 (받은 값: {value!r})")
    return value


def _check_non_negative_int(value: object, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise GQAError(f"{name}은(는) 0 이상의 정수여야 합니다 (받은 값: {value!r})")
    return value


def _to_float(value: object, name: str) -> float:
    try:
        result = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise GQAError(f"{name}에는 실수만 들어갈 수 있습니다") from exc
    if not math.isfinite(result):
        raise GQAError(f"{name}에는 유한한 실수만 들어갈 수 있습니다")
    return result


def check_matrix(
    values: Iterable[Iterable[float]],
    name: str = "X",
    num_features: int | None = None,
) -> Matrix:
    """2차원 리스트를 검증하고 실수 행렬로 복사한다."""
    try:
        rows = [list(row) for row in values]
    except TypeError as exc:
        raise GQAError(f"{name}은(는) 2차원 리스트여야 합니다") from exc
    if not rows:
        raise GQAError(f"{name}의 토큰이 비어 있습니다 (행이 0개)")
    width = len(rows[0])
    if width == 0:
        raise GQAError(f"{name}의 특징 수가 0입니다")
    if num_features is not None and width != num_features:
        raise GQAError(f"{name}의 특징 수가 {num_features}여야 합니다 (받은 값: {width})")
    matrix: Matrix = []
    for i, row in enumerate(rows):
        if len(row) != width:
            raise GQAError(f"{name}의 {i}번째 행 길이가 {width}가 아닙니다 (받은 값: {len(row)})")
        matrix.append([_to_float(value, f"{name}[{i}]") for value in row])
    return matrix


def softmax(values: Sequence[float]) -> list[float]:
    """최댓값을 빼는 안정적인 softmax. -inf(마스크된 자리)는 정확히 0이 된다."""
    if not values:
        raise GQAError("softmax에 빈 벡터가 들어왔습니다")
    finite = [value for value in values if value != float("-inf")]
    if not finite:
        raise GQAError("softmax에 볼 수 있는 키가 하나도 없습니다 (모두 마스크됨)")
    peak = max(finite)
    exps = [0.0 if value == float("-inf") else math.exp(value - peak) for value in values]
    total = sum(exps)
    if total <= 0.0 or not math.isfinite(total):
        raise GQAError("softmax 정규화 합이 0이거나 유한하지 않습니다")
    return [value / total for value in exps]


def causal_mask(size: int) -> BoolMatrix:
    """True = 볼 수 있음. 아래삼각형(i번째 질의가 0..i번째 키만 봄)."""
    size = _check_positive_int(size, "size")
    return [[j <= i for j in range(size)] for i in range(size)]


def _check_mask(mask: object, n_q: int, n_k: int) -> BoolMatrix:
    try:
        rows = [list(row) for row in mask]  # type: ignore[union-attr]
    except TypeError as exc:
        raise GQAError("mask는 2차원 리스트여야 합니다") from exc
    if len(rows) != n_q:
        raise GQAError(f"mask의 행 수가 질의 수와 다릅니다 ({len(rows)} != {n_q})")
    checked: BoolMatrix = []
    for i, row in enumerate(rows):
        if len(row) != n_k:
            raise GQAError(f"mask의 {i}번째 행 길이가 키 수와 다릅니다 ({len(row)} != {n_k})")
        checked.append([bool(value) for value in row])
    return checked


def _zeros_like(param: list[float] | Matrix) -> list[float] | Matrix:
    if param and isinstance(param[0], list):
        return [[0.0] * len(row) for row in param]  # type: ignore[union-attr]
    return [0.0] * len(param)


def _count_values(param: list[float] | Matrix) -> int:
    if param and isinstance(param[0], list):
        return sum(len(row) for row in param)  # type: ignore[union-attr]
    return len(param)


def _sum_squares(param: list[float] | Matrix) -> float:
    if param and isinstance(param[0], list):
        return sum(value * value for row in param for value in row)  # type: ignore[union-attr]
    return sum(value * value for value in param)  # type: ignore[union-attr]


def _zero_values(param: list[float] | Matrix) -> None:
    if param and isinstance(param[0], list):
        for row in param:  # type: ignore[union-attr]
            for i in range(len(row)):
                row[i] = 0.0
    else:
        for i in range(len(param)):
            param[i] = 0.0  # type: ignore[index]


def _sgd_update(values: list[float] | Matrix, grads: list[float] | Matrix, lr: float) -> None:
    if values and isinstance(values[0], list):
        for value_row, grad_row in zip(values, grads):  # type: ignore[arg-type]
            for i in range(len(value_row)):
                value_row[i] -= lr * grad_row[i]
    else:
        for i in range(len(values)):
            values[i] -= lr * grads[i]  # type: ignore[index, operator]


def kv_group_index(head: int, num_heads: int, num_kv_heads: int) -> int:
    """질의 헤드 h가 어느 KV 헤드 그룹에 속하는지(연속 그룹: h // (H/G))."""
    if num_heads % num_kv_heads != 0:
        raise GQAError(
            f"num_heads({num_heads})가 num_kv_heads({num_kv_heads})로 나누어떨어져야 합니다"
        )
    if not (0 <= head < num_heads):
        raise GQAError(f"head가 범위 [0, {num_heads}) 밖입니다 (받은 값: {head})")
    return head // (num_heads // num_kv_heads)


# ---------------------------------------------------------------------------
# KV Cache와 비용 공식
# ---------------------------------------------------------------------------
def kv_cache_scalars(
    seq_len: int,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    batch_size: int = 1,
) -> int:
    """배치 전체의 KV Cache 실수 개수: 2(K,V) * B * L * G * T * d_k."""
    values = (
        _check_non_negative_int(seq_len, "seq_len"),
        _check_positive_int(num_layers, "num_layers"),
        _check_positive_int(num_kv_heads, "num_kv_heads"),
        _check_positive_int(head_dim, "head_dim"),
        _check_positive_int(batch_size, "batch_size"),
    )
    seq, layers, kv_heads, dim, batch = values
    return 2 * batch * layers * kv_heads * seq * dim


def kv_cache_bytes(
    seq_len: int,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    dtype_bytes: int = 2,
    batch_size: int = 1,
) -> int:
    """KV Cache 바이트 수 (fp16=2, fp32=4, int8=1)."""
    _check_positive_int(dtype_bytes, "dtype_bytes")
    return (
        kv_cache_scalars(seq_len, num_layers, num_kv_heads, head_dim, batch_size) * dtype_bytes
    )


def kv_read_scalars(seq_len: int, num_kv_heads: int, head_dim: int, batch_size: int = 1) -> int:
    """디코딩 한 토큰에서 한 층이 KV Cache에서 읽는 실수 개수 (K와 V)."""
    return (
        2
        * _check_positive_int(batch_size, "batch_size")
        * _check_positive_int(num_kv_heads, "num_kv_heads")
        * _check_non_negative_int(seq_len, "seq_len")
        * _check_positive_int(head_dim, "head_dim")
    )


def score_scalars(seq_len: int, num_heads: int, head_dim: int, batch_size: int = 1) -> int:
    """디코딩 한 토큰에서 한 층의 QK^T + AV 곱셈 수: 2 * B * H * T * d_k.

    질의 헤드 수 H에만 비례한다 — GQA/MQA에서도 Q 헤드는 H개 그대로다.
    """
    return (
        2
        * _check_positive_int(batch_size, "batch_size")
        * _check_positive_int(num_heads, "num_heads")
        * _check_non_negative_int(seq_len, "seq_len")
        * _check_positive_int(head_dim, "head_dim")
    )


def kv_projection_scalars(d_model: int, num_kv_heads: int, head_dim: int) -> int:
    """토큰 하나가 한 층에서 K·V 투영에 쓰는 곱셈 수: 2(K,V) * d_model * G * d_k."""
    return (
        2
        * _check_positive_int(d_model, "d_model")
        * _check_positive_int(num_kv_heads, "num_kv_heads")
        * _check_positive_int(head_dim, "head_dim")
    )


class GQAKVCache:
    """GQA/MQA 층을 위한 KV Cache: 층·KV 헤드별로 K/V 행을 쌓는다.

    keys[layer][kv_head]는 (지금까지의 토큰 수 x d_k) 행 리스트다.
    MHA(kv_heads = heads)면 Day 07의 KVCache와 같은 크기, MQA(kv_heads = 1)면 1/H로 줄어든다.
    """

    def __init__(self, num_layers: int, num_kv_heads: int, head_dim: int) -> None:
        self.num_layers = _check_positive_int(num_layers, "num_layers")
        self.num_kv_heads = _check_positive_int(num_kv_heads, "num_kv_heads")
        self.head_dim = _check_positive_int(head_dim, "head_dim")
        self.keys: list[list[Matrix]] = [
            [[] for _ in range(self.num_kv_heads)] for _ in range(self.num_layers)
        ]
        self.values: list[list[Matrix]] = [
            [[] for _ in range(self.num_kv_heads)] for _ in range(self.num_layers)
        ]

    def _check_place(self, layer: int, kv_head: int) -> None:
        if not isinstance(layer, int) or isinstance(layer, bool) or not (0 <= layer < self.num_layers):
            raise GQAError(f"layer가 범위 [0, {self.num_layers}) 밖입니다 (받은 값: {layer!r})")
        if (
            not isinstance(kv_head, int)
            or isinstance(kv_head, bool)
            or not (0 <= kv_head < self.num_kv_heads)
        ):
            raise GQAError(
                f"kv_head가 범위 [0, {self.num_kv_heads}) 밖입니다 (받은 값: {kv_head!r})"
            )

    def append(self, layer: int, kv_head: int, k_row: Sequence[float], v_row: Sequence[float]) -> None:
        self._check_place(layer, kv_head)
        if len(k_row) != self.head_dim or len(v_row) != self.head_dim:
            raise GQAError(
                f"k_row와 v_row의 길이는 {self.head_dim}이어야 합니다 "
                f"(받은 값: {len(k_row)}, {len(v_row)})"
            )
        self.keys[layer][kv_head].append([_to_float(value, "k_row") for value in k_row])
        self.values[layer][kv_head].append([_to_float(value, "v_row") for value in v_row])

    def length(self, layer: int = 0, kv_head: int = 0) -> int:
        self._check_place(layer, kv_head)
        return len(self.keys[layer][kv_head])

    def reset(self) -> None:
        for layer in range(self.num_layers):
            for kv_head in range(self.num_kv_heads):
                self.keys[layer][kv_head] = []
                self.values[layer][kv_head] = []

    def num_scalars(self) -> int:
        """캐시가 들고 있는 실수(Key + Value)의 총 개수."""
        total = 0
        for layer in range(self.num_layers):
            for kv_head in range(self.num_kv_heads):
                total += sum(len(row) for row in self.keys[layer][kv_head])
                total += sum(len(row) for row in self.values[layer][kv_head])
        return total

    def num_bytes(self, dtype_bytes: int = 2) -> int:
        _check_positive_int(dtype_bytes, "dtype_bytes")
        return self.num_scalars() * dtype_bytes

    def describe(self) -> dict[str, object]:
        return {
            "num_layers": self.num_layers,
            "num_kv_heads": self.num_kv_heads,
            "head_dim": self.head_dim,
            "length": self.length(0, 0),
            "num_scalars": self.num_scalars(),
        }


# ---------------------------------------------------------------------------
# Grouped-Query Attention
# ---------------------------------------------------------------------------
class GroupedQueryAttention:
    """MHA·GQA·MQA를 하나의 클래스로 구현한다.

        num_kv_heads == num_heads  →  MHA (Multi-Head Attention)
        1 < num_kv_heads < num_heads  →  GQA (Grouped-Query Attention)
        num_kv_heads == 1  →  MQA (Multi-Query Attention)

    W_q, W_o는 (d_model x d_model), W_k, W_v는 (d_model x G*d_k)이다.
    Q = X W_q + b_q 처럼 행벡터가 오른쪽에서 곱해진다(Day 05와 같은 규약).

    head h의 질의는 KV head g = h // group_size 의 K, V를 본다.
    역전파에서 공유 KV head의 기울기는 그 그룹의 질의 헤드 H/G개에서 온 기울기의 합이다.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        num_kv_heads: int | None = None,
        causal: bool = False,
        scale: float | None = None,
        bias: bool = True,
        seed: int = 0,
    ) -> None:
        d_model = _check_positive_int(d_model, "d_model")
        num_heads = _check_positive_int(num_heads, "num_heads")
        if num_kv_heads is None:
            num_kv_heads = num_heads
        num_kv_heads = _check_positive_int(num_kv_heads, "num_kv_heads")
        if d_model % num_heads != 0:
            raise GQAError(
                f"d_model({d_model})이 num_heads({num_heads})로 나누어떨어져야 합니다"
            )
        if num_heads % num_kv_heads != 0:
            raise GQAError(
                f"num_heads({num_heads})가 num_kv_heads({num_kv_heads})로 나누어떨어져야 합니다"
            )
        if num_kv_heads > num_heads:
            raise GQAError(
                f"num_kv_heads({num_kv_heads})는 num_heads({num_heads})보다 클 수 없습니다"
            )
        if not isinstance(causal, bool):
            raise GQAError("causal은 True/False여야 합니다")
        if not isinstance(bias, bool):
            raise GQAError("bias는 True/False여야 합니다")
        if scale is not None:
            if not isinstance(scale, (int, float)) or isinstance(scale, bool):
                raise GQAError("scale은 양의 실수 또는 None이어야 합니다")
            if not math.isfinite(scale) or scale <= 0:
                raise GQAError("scale은 양의 유한한 실수여야 합니다")
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise GQAError("seed는 정수여야 합니다")

        self.d_model = d_model
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.d_k = d_model // num_heads
        self.head_dim = self.d_k
        self.group_size = num_heads // num_kv_heads
        self.kv_dim = num_kv_heads * self.d_k
        self.causal = causal
        self.scale = None if scale is None else float(scale)
        self.bias = bias
        self.seed = seed

        rng = random.Random(seed)

        def new_weight(fan_out: int) -> Matrix:
            limit = math.sqrt(6.0 / (d_model + fan_out))  # Xavier uniform
            return [[rng.uniform(-limit, limit) for _ in range(fan_out)] for _ in range(d_model)]

        self.W_q: Matrix = new_weight(d_model)
        self.W_k: Matrix = new_weight(self.kv_dim)
        self.W_v: Matrix = new_weight(self.kv_dim)
        self.W_o: Matrix = new_weight(d_model)

        self.b_q: list[float] | None = [0.0] * d_model if bias else None
        self.b_k: list[float] | None = [0.0] * self.kv_dim if bias else None
        self.b_v: list[float] | None = [0.0] * self.kv_dim if bias else None
        self.b_o: list[float] | None = [0.0] * d_model if bias else None

        self.grad_W_q: Matrix = _zeros_like(self.W_q)  # type: ignore[assignment]
        self.grad_W_k: Matrix = _zeros_like(self.W_k)  # type: ignore[assignment]
        self.grad_W_v: Matrix = _zeros_like(self.W_v)  # type: ignore[assignment]
        self.grad_W_o: Matrix = _zeros_like(self.W_o)  # type: ignore[assignment]
        self.grad_b_q: list[float] | None = [0.0] * d_model if bias else None
        self.grad_b_k: list[float] | None = [0.0] * self.kv_dim if bias else None
        self.grad_b_v: list[float] | None = [0.0] * self.kv_dim if bias else None
        self.grad_b_o: list[float] | None = [0.0] * d_model if bias else None

        self.weights: list[Matrix] | None = None
        self._cache: tuple[Matrix, Matrix, Matrix, Matrix, list[Matrix], Matrix] | None = None

    # -- 도우미 ---------------------------------------------------------
    @property
    def kind(self) -> str:
        if self.num_kv_heads == self.num_heads:
            return "MHA"
        if self.num_kv_heads == 1:
            return "MQA"
        return "GQA"

    def resolve_scale(self, d_k: int | None = None) -> float:
        if self.scale is not None:
            return self.scale
        dim = self.d_k if d_k is None else d_k
        return 1.0 / math.sqrt(dim)

    def kv_head_of(self, head: int) -> int:
        return kv_group_index(head, self.num_heads, self.num_kv_heads)

    def _project(self, X: Matrix, W: Matrix, b: list[float] | None) -> Matrix:
        n = len(X)
        fan_out = len(W[0])
        d = self.d_model
        out: Matrix = []
        for i in range(n):
            row = X[i]
            produced = [0.0] * fan_out
            for j in range(fan_out):
                total = b[j] if b is not None else 0.0
                for t in range(d):
                    total += row[t] * W[t][j]
                produced[j] = total
            out.append(produced)
        return out

    # -- 순전파 ---------------------------------------------------------
    def forward(
        self,
        X: Iterable[Iterable[float]],
        mask: Iterable[Iterable[bool]] | None = None,
    ) -> tuple[Matrix, list[Matrix]]:
        """X(n x d_model) → (Y(n x d_model), 질의 head별 어텐션 가중치 목록)."""
        x = check_matrix(X, "X", self.d_model)
        n = len(x)
        d = self.d_model
        d_k = self.d_k
        scale = self.resolve_scale()

        effective_mask: BoolMatrix | None = None
        if mask is not None:
            effective_mask = _check_mask(mask, n, n)
        elif self.causal:
            effective_mask = causal_mask(n)

        Q = self._project(x, self.W_q, self.b_q)
        K = self._project(x, self.W_k, self.b_k)
        V = self._project(x, self.W_v, self.b_v)

        head_outs: list[Matrix] = []
        head_weights: list[Matrix] = []
        for h in range(self.num_heads):
            g = h // self.group_size
            q_lo = h * d_k
            kv_lo = g * d_k
            Q_h = [row[q_lo : q_lo + d_k] for row in Q]
            K_g = [row[kv_lo : kv_lo + d_k] for row in K]
            V_g = [row[kv_lo : kv_lo + d_k] for row in V]

            # 점수와 softmax (가중치 행렬 P_h: n x n)
            P_h: Matrix = []
            for i in range(n):
                scores: list[float] = []
                for j in range(n):
                    if effective_mask is not None and not effective_mask[i][j]:
                        scores.append(float("-inf"))
                    else:
                        scores.append(scale * sum(Q_h[i][t] * K_g[j][t] for t in range(d_k)))
                P_h.append(softmax(scores))

            # O_h = P_h V_g
            O_h: Matrix = [
                [sum(P_h[i][j] * V_g[j][t] for j in range(n)) for t in range(d_k)]
                for i in range(n)
            ]
            head_outs.append(O_h)
            head_weights.append(P_h)

        concat: Matrix = []
        for i in range(n):
            row_out: list[float] = []
            for h in range(self.num_heads):
                row_out.extend(head_outs[h][i])
            concat.append(row_out)

        out = self._project(concat, self.W_o, self.b_o)
        self._cache = (x, Q, K, V, head_weights, concat)
        self.weights = head_weights
        return out, head_weights

    # -- 역전파 ---------------------------------------------------------
    def backward(self, dOut: Iterable[Iterable[float]]) -> Matrix:
        """dL/dY → dL/dX. W_q·W_k·W_v·W_o와 bias 기울기는 grad_*에 저장한다.

        공유된 KV head g로는 그 그룹의 질의 헤드 H/G개가 보낸 dK_g, dV_g를 **합산**한다.
        """
        if self._cache is None:
            raise GQAError("backward 전에 forward를 먼저 호출해야 합니다")
        x, Q, K, V, head_weights, concat = self._cache
        n = len(x)
        d = self.d_model
        d_k = self.d_k
        kv_dim = self.kv_dim
        scale = self.resolve_scale()
        grad_out = check_matrix(dOut, "dOut", d)
        if len(grad_out) != n:
            raise GQAError(f"dOut의 행 수가 X와 다릅니다 ({len(grad_out)} != {n})")

        # 출력 투영 Y = concat W_o + b_o
        self.grad_W_o = [
            [sum(concat[i][t] * grad_out[i][j] for i in range(n)) for j in range(d)]
            for t in range(d)
        ]  # type: ignore[assignment]
        if self.bias:
            self.grad_b_o = [sum(grad_out[i][j] for i in range(n)) for j in range(d)]
        dC = [
            [sum(grad_out[i][j] * self.W_o[t][j] for j in range(d)) for t in range(d)]
            for i in range(n)
        ]

        dQ = [[0.0] * d for _ in range(n)]
        dK = [[0.0] * kv_dim for _ in range(n)]
        dV = [[0.0] * kv_dim for _ in range(n)]

        for h in range(self.num_heads):
            g = h // self.group_size
            q_lo = h * d_k
            kv_lo = g * d_k
            P_h = head_weights[h]
            Q_h = [row[q_lo : q_lo + d_k] for row in Q]
            K_g = [row[kv_lo : kv_lo + d_k] for row in K]
            V_g = [row[kv_lo : kv_lo + d_k] for row in V]
            dO_h = [row[q_lo : q_lo + d_k] for row in dC]

            # dV_g += P_h^T dO_h
            for j in range(n):
                for t in range(d_k):
                    total = sum(P_h[i][j] * dO_h[i][t] for i in range(n))
                    dV[j][kv_lo + t] += total

            # dP[i][j] = <dO_h[i], V_g[j]>
            dP = [
                [sum(dO_h[i][t] * V_g[j][t] for t in range(d_k)) for j in range(n)]
                for i in range(n)
            ]
            # softmax 역전파: dS = P * (dP - sum_j P*dP)
            for i in range(n):
                dot = sum(P_h[i][j] * dP[i][j] for j in range(n))
                for j in range(n):
                    dS = P_h[i][j] * (dP[i][j] - dot)
                    if dS == 0.0:
                        continue
                    coeff = scale * dS
                    for t in range(d_k):
                        dQ[i][q_lo + t] += coeff * K_g[j][t]
                        dK[j][kv_lo + t] += coeff * Q_h[i][t]

        # 입력 투영 Q = X W_q + b_q 등
        self.grad_W_q = [
            [sum(x[i][t] * dQ[i][j] for i in range(n)) for j in range(d)]
            for t in range(d)
        ]  # type: ignore[assignment]
        self.grad_W_k = [
            [sum(x[i][t] * dK[i][j] for i in range(n)) for j in range(kv_dim)]
            for t in range(d)
        ]  # type: ignore[assignment]
        self.grad_W_v = [
            [sum(x[i][t] * dV[i][j] for i in range(n)) for j in range(kv_dim)]
            for t in range(d)
        ]  # type: ignore[assignment]
        if self.bias:
            self.grad_b_q = [sum(dQ[i][j] for i in range(n)) for j in range(d)]
            self.grad_b_k = [sum(dK[i][j] for i in range(n)) for j in range(kv_dim)]
            self.grad_b_v = [sum(dV[i][j] for i in range(n)) for j in range(kv_dim)]

        dX = [
            [
                sum(dQ[i][j] * self.W_q[t][j] for j in range(d))
                + sum(dK[i][j] * self.W_k[t][j] for j in range(kv_dim))
                + sum(dV[i][j] * self.W_v[t][j] for j in range(kv_dim))
                for t in range(d)
            ]
            for i in range(n)
        ]
        return dX

    # -- 한 토큰 디코딩 --------------------------------------------------
    def decode_step(self, x_row: Sequence[float], cache: GQAKVCache, layer: int = 0) -> list[float]:
        """한 토큰(x_row: d_model)을 KV Cache에 이어 붙이고 다음 표현 한 벡터를 돌려준다.

        캐시에 이미 쌓인 토큰과 자기 자신까지만 본다(인과적). `causal=True`인 forward의
        같은 행과 정확히 같다. MHA면 캐시에 KV 헤드 H개, GQA/MQA면 G개만 쌓인다.
        """
        if len(x_row) != self.d_model:
            raise GQAError(f"x_row의 길이가 {self.d_model}여야 합니다 (받은 값: {len(x_row)})")
        if cache.num_kv_heads != self.num_kv_heads or cache.head_dim != self.d_k:
            raise GQAError("cache의 num_kv_heads/head_dim이 이 층과 맞지 않습니다")
        scale = self.resolve_scale()
        q_vec = [0.0] * self.d_model
        for j in range(self.d_model):
            total = self.b_q[j] if self.b_q is not None else 0.0
            for t in range(self.d_model):
                total += x_row[t] * self.W_q[t][j]
            q_vec[j] = total
        k_vec = [0.0] * self.kv_dim
        v_vec = [0.0] * self.kv_dim
        for j in range(self.kv_dim):
            total_k = self.b_k[j] if self.b_k is not None else 0.0
            total_v = self.b_v[j] if self.b_v is not None else 0.0
            for t in range(self.d_model):
                total_k += x_row[t] * self.W_k[t][j]
                total_v += x_row[t] * self.W_v[t][j]
            k_vec[j] = total_k
            v_vec[j] = total_v

        d_k = self.d_k
        for g in range(self.num_kv_heads):
            cache.append(
                layer,
                g,
                k_vec[g * d_k : (g + 1) * d_k],
                v_vec[g * d_k : (g + 1) * d_k],
            )

        outputs: list[float] = []
        for h in range(self.num_heads):
            g = h // self.group_size
            q_h = q_vec[h * d_k : (h + 1) * d_k]
            keys = cache.keys[layer][g]
            values = cache.values[layer][g]
            scores = [scale * sum(q_h[t] * key[t] for t in range(d_k)) for key in keys]
            probs = softmax(scores)
            outputs.extend(
                sum(probs[j] * values[j][t] for j in range(len(values))) for t in range(d_k)
            )

        out = [0.0] * self.d_model
        for j in range(self.d_model):
            total = self.b_o[j] if self.b_o is not None else 0.0
            for t in range(self.d_model):
                total += outputs[t] * self.W_o[t][j]
            out[j] = total
        return out

    # -- 파라미터 -------------------------------------------------------
    def parameter_pairs(self) -> list[tuple[list[float] | Matrix, list[float] | Matrix]]:
        pairs: list[tuple[list[float] | Matrix, list[float] | Matrix]] = [
            (self.W_q, self.grad_W_q),
            (self.W_k, self.grad_W_k),
            (self.W_v, self.grad_W_v),
            (self.W_o, self.grad_W_o),
        ]
        if self.bias:
            pairs.extend(
                [
                    (self.b_q, self.grad_b_q),  # type: ignore[list-item]
                    (self.b_k, self.grad_b_k),  # type: ignore[list-item]
                    (self.b_v, self.grad_b_v),  # type: ignore[list-item]
                    (self.b_o, self.grad_b_o),  # type: ignore[list-item]
                ]
            )
        return pairs

    def num_parameters(self) -> int:
        return sum(_count_values(values) for values, _ in self.parameter_pairs())

    def num_kv_parameters(self) -> int:
        """W_k, W_v(와 bias) 파라미터 수 — KV 공유로 줄어드는 부분."""
        return sum(
            _count_values(values)
            for values, _ in self.parameter_pairs()
            if values is self.W_k or values is self.W_v or values is self.b_k or values is self.b_v
        )

    def zero_grad(self) -> None:
        for _, grads in self.parameter_pairs():
            _zero_values(grads)

    def gradient_norm(self) -> float:
        return math.sqrt(sum(_sum_squares(grads) for _, grads in self.parameter_pairs()))

    def step(self, learning_rate: float) -> None:
        """SGD 한 스텝: p ← p − lr * grad."""
        if not math.isfinite(learning_rate) or learning_rate <= 0:
            raise GQAError(
                f"learning_rate는 0보다 큰 유한한 값이어야 합니다 (받은 값: {learning_rate})"
            )
        for values, grads in self.parameter_pairs():
            _sgd_update(values, grads, learning_rate)

    def describe(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "d_model": self.d_model,
            "num_heads": self.num_heads,
            "num_kv_heads": self.num_kv_heads,
            "d_k": self.d_k,
            "group_size": self.group_size,
            "causal": self.causal,
            "bias": self.bias,
            "num_parameters": self.num_parameters(),
            "num_kv_parameters": self.num_kv_parameters(),
        }

    def __repr__(self) -> str:  # pragma: no cover - 디버깅용
        return f"GroupedQueryAttention({self.describe()})"


# ---------------------------------------------------------------------------
# MHA → GQA/MQA 변환 (KV 헤드 평균 풀링, uptraining 초기화)
# ---------------------------------------------------------------------------
def mean_pool_kv_to_gqa(
    mha: GroupedQueryAttention,
    num_kv_heads: int,
) -> GroupedQueryAttention:
    """학습된 MHA(kv=heads)의 K/V 헤드를 그룹 평균해 GQA/MQA 초기값을 만든다.

    MHA의 KV 헤드 h = g*group_size .. (g+1)*group_size - 1 의 W_k, W_v 열 블록과
    bias를 산술평균해 새 KV 헤드 g로 넣는다. W_q, W_o, b_q, b_o는 그대로 복사한다.
    그룹 안의 KV 헤드들이 원래 같았다면 결과는 원래 MHA와 정확히 같다(테스트로 확인).
    """
    if mha.num_kv_heads != mha.num_heads:
        raise GQAError("mean_pool_kv_to_gqa는 KV 헤드가 질의 헤드와 같은 MHA에만 적용합니다")
    num_kv_heads = _check_positive_int(num_kv_heads, "num_kv_heads")
    if mha.num_heads % num_kv_heads != 0:
        raise GQAError(
            f"num_heads({mha.num_heads})가 num_kv_heads({num_kv_heads})로 나누어떨어져야 합니다"
        )
    if num_kv_heads > mha.num_heads:
        raise GQAError("num_kv_heads가 num_heads보다 클 수 없습니다")

    new = GroupedQueryAttention(
        mha.d_model,
        mha.num_heads,
        num_kv_heads,
        causal=mha.causal,
        scale=mha.scale,
        bias=mha.bias,
        seed=mha.seed,
    )
    d = mha.d_model
    group_size = mha.num_heads // num_kv_heads
    d_k = mha.d_k

    # W_q, W_o, b_q, b_o는 깊은 복사
    new.W_q = [row[:] for row in mha.W_q]
    new.W_o = [row[:] for row in mha.W_o]
    if mha.bias:
        new.b_q = list(mha.b_q)  # type: ignore[arg-type]
        new.b_o = list(mha.b_o)  # type: ignore[arg-type]

    # K/V: 그룹 안 헤드의 열 블록 평균
    new.W_k = [[0.0] * new.kv_dim for _ in range(d)]
    new.W_v = [[0.0] * new.kv_dim for _ in range(d)]
    new.b_k = [0.0] * new.kv_dim if mha.bias else None
    new.b_v = [0.0] * new.kv_dim if mha.bias else None

    for g in range(num_kv_heads):
        members = list(range(g * group_size, (g + 1) * group_size))
        out_lo = g * d_k
        for t in range(d):
            for offset in range(d_k):
                new.W_k[t][out_lo + offset] = (
                    sum(mha.W_k[t][h * d_k + offset] for h in members) / group_size
                )
                new.W_v[t][out_lo + offset] = (
                    sum(mha.W_v[t][h * d_k + offset] for h in members) / group_size
                )
        if mha.bias:
            for offset in range(d_k):
                new.b_k[out_lo + offset] = (
                    sum(mha.b_k[h * d_k + offset] for h in members) / group_size  # type: ignore[index]
                )
                new.b_v[out_lo + offset] = (
                    sum(mha.b_v[h * d_k + offset] for h in members) / group_size  # type: ignore[index]
                )

    new.zero_grad()
    return new


def build_replicated_mha(gqa: GroupedQueryAttention) -> GroupedQueryAttention:
    """GQA에 대응하는 '같은 함수'의 MHA를 만든다(KV 열을 그룹 크기만큼 복제).

    GQA의 동치 기준: 각 KV 헤드를 group_size번 복제한 MHA는 GQA와 출력·가중치·기울기가
    정확히 같아야 한다. 이 기준 모델을 만드는 도우미다.
    """
    mha = GroupedQueryAttention(
        gqa.d_model,
        gqa.num_heads,
        gqa.num_heads,
        causal=gqa.causal,
        scale=gqa.scale,
        bias=gqa.bias,
        seed=gqa.seed,
    )
    d = gqa.d_model
    d_k = gqa.d_k
    group_size = gqa.group_size

    mha.W_q = [row[:] for row in gqa.W_q]
    mha.W_o = [row[:] for row in gqa.W_o]
    if gqa.bias:
        mha.b_q = list(gqa.b_q)  # type: ignore[arg-type]
        mha.b_o = list(gqa.b_o)  # type: ignore[arg-type]
        mha.b_k = [0.0] * d
        mha.b_v = [0.0] * d

    mha.W_k = [[0.0] * d for _ in range(d)]
    mha.W_v = [[0.0] * d for _ in range(d)]
    for h in range(gqa.num_heads):
        g = h // group_size
        src_lo = g * d_k
        dst_lo = h * d_k
        for t in range(d):
            for offset in range(d_k):
                mha.W_k[t][dst_lo + offset] = gqa.W_k[t][src_lo + offset]
                mha.W_v[t][dst_lo + offset] = gqa.W_v[t][src_lo + offset]
        if gqa.bias:
            for offset in range(d_k):
                mha.b_k[dst_lo + offset] = gqa.b_k[src_lo + offset]  # type: ignore[index]
                mha.b_v[dst_lo + offset] = gqa.b_v[src_lo + offset]  # type: ignore[index]

    mha.zero_grad()
    return mha


def main() -> None:
    """작은 예제로 MHA/GQA/MQA의 파라미터 수와 출력·캐시 크기를 비교한다."""
    d_model, num_heads = 32, 8
    X = [[math.sin(0.3 * i + 0.1 * j) for j in range(d_model)] for i in range(5)]
    print(f"d_model={d_model}, num_heads={num_heads}, d_k={d_model // num_heads}")
    print(f"{'종류':>4} | {'KV 헤드':>7} | {'group':>5} | {'파라미터':>8} | {'KV 파라미터':>10} | {'캐시 실수(길이 8)':>16}")
    print("-" * 78)
    for kv_heads in (8, 4, 2, 1):
        attn = GroupedQueryAttention(d_model, num_heads, kv_heads, seed=0)
        out, _ = attn.forward(X)
        cache = GQAKVCache(1, kv_heads, attn.d_k)
        for row in X:
            attn.decode_step(row, cache)
        print(
            f"{attn.kind:>4} | {kv_heads:>7} | {attn.group_size:>5} | "
            f"{attn.num_parameters():>8} | {attn.num_kv_parameters():>10} | {cache.num_scalars():>16}"
        )
        _ = out


if __name__ == "__main__":
    main()
