"""Day 05 - Scaled Dot-Product Attention과 Multi-Head Attention을 직접 구현한다.

Day 04까지는 한 샘플 안의 특징들을 다뤘다. Day 05는 **여러 토큰이 서로를 보는**
어텐션을 다룬다. 문장이 들어오면 각 토큰(질의, query)이 모든 토큰(키, key)과의
관련도를 점수로 매기고, 그 점수를 softmax로 확률(가중치)로 바꾼 뒤 값(value)을
가중평균한다.

    Scaled Dot-Product Attention
        S      = scale * (Q K^T)            (n_q x n_k)
        P      = softmax_rows(S)            (mask된 자리는 0)
        O      = P V                        (n_q x d_v)

        scale = 1 / sqrt(d_k)  (논문의 기본값). scale=None이면 이 값을 쓰고,
        scale=1.0으로 주면 스케일을 쓰지 않은 원래의 dot-product attention이 된다.

    Multi-Head Attention
        Q = X W_q + b_q,  K = X W_k + b_k,  V = X W_v + b_v     (각 n x d_model)
        각 head h는 d_model을 num_heads개로 나눈 d_k열 묶음을 따로 어텐션한다.
        O_h, A_h = ScaledDotProductAttention(Q_h, K_h, V_h, mask)
        C = [O_0 | O_1 | ... | O_{H-1}]     (n x d_model, head 출력을 이어 붙임)
        Y = C W_o + b_o                       (n x d_model)

        W_q, W_k, W_v, W_o는 (d_model x d_model)이고 Q = X W 처럼 행벡터가
        오른쪽에서 곱해진다. PyTorch Linear의 W^T와는 전치 방향이 다르다.

mask는 (n_q, n_k) 행렬로 True(또는 1) = 볼 수 있음, False(또는 0) = 가림이다.
causal=True이면 i번째 질의가 0..i번째 키만 보는 아래삼각형 마스크를 쓴다.

모든 구현은 2차원 리스트 `(토큰, 특징)`를 받고 NumPy 없이 표준 라이브러리만
쓴다(Day 01~04와 같은 이유: 식이 코드에 그대로 보이고, 작은 실험에 충분하다).

실행 예:
    python3 day05/attention.py
"""

from __future__ import annotations

import math
import random
from typing import Iterable, Sequence

Matrix = list[list[float]]
BoolMatrix = list[list[bool]]


class AttentionError(ValueError):
    """어텐션 층의 인자나 입력이 약속과 다를 때 발생한다."""


# ---------------------------------------------------------------------------
# 입력 검증
# ---------------------------------------------------------------------------
def _to_float(value: object, name: str) -> float:
    try:
        result = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise AttentionError(f"{name}에는 실수만 들어갈 수 있습니다") from exc
    if not math.isfinite(result):
        raise AttentionError(f"{name}에는 유한한 실수만 들어갈 수 있습니다")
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
        raise AttentionError(f"{name}은(는) 2차원 리스트여야 합니다") from exc
    if not rows:
        raise AttentionError(f"{name}의 토큰이 비어 있습니다 (행이 0개)")
    width = len(rows[0])
    if width == 0:
        raise AttentionError(f"{name}의 특징 수가 0입니다")
    if num_features is not None and width != num_features:
        raise AttentionError(f"{name}의 특징 수가 {num_features}여야 합니다 (받은 값: {width})")
    matrix: Matrix = []
    for index, row in enumerate(rows):
        if len(row) != width:
            raise AttentionError(f"{name}의 {index}번째 행 길이가 다릅니다 ({len(row)} != {width})")
        matrix.append([_to_float(value, name) for value in row])
    return matrix


def _check_positive_int(value: object, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise AttentionError(f"{name}는 1 이상의 정수여야 합니다 (받은 값: {value!r})")
    return value


def _check_scale(value: object, name: str = "scale") -> float | None:
    if value is None:
        return None
    return _to_float(value, name)


# ---------------------------------------------------------------------------
# softmax와 마스크
# ---------------------------------------------------------------------------
def softmax(values: Sequence[float]) -> list[float]:
    """수치적으로 안정한 softmax. 최댓값을 빼고 exp를 취한다."""
    row = [_to_float(value, "logits") for value in values]
    if not row:
        raise AttentionError("softmax에 빈 입력이 들어왔습니다")
    top = max(row)
    exps = [math.exp(value - top) for value in row]
    total = sum(exps)
    if not math.isfinite(total) or total <= 0.0:
        raise AttentionError("softmax의 합이 유효하지 않습니다")
    return [value / total for value in exps]


def causal_mask(size: int) -> BoolMatrix:
    """i번째 질의가 0..i번째 키만 볼 수 있는 아래삼각형 마스크 (True = 허용)."""
    _check_positive_int(size, "size")
    return [[j <= i for j in range(size)] for i in range(size)]


def _check_mask(mask: object, n_q: int, n_k: int) -> BoolMatrix:
    """(n_q, n_k) 마스크를 True/False 행렬로 검증한다. True(1) = 허용."""
    try:
        rows = [list(row) for row in mask]  # type: ignore[union-attr]
    except TypeError as exc:
        raise AttentionError("mask는 2차원 리스트여야 합니다") from exc
    if len(rows) != n_q:
        raise AttentionError(f"mask의 행 수가 질의 수와 다릅니다 ({len(rows)} != {n_q})")
    allowed: BoolMatrix = []
    for i, row in enumerate(rows):
        if len(row) != n_k:
            raise AttentionError(f"mask의 {i}번째 행 길이가 키 수와 다릅니다 ({len(row)} != {n_k})")
        checked: list[bool] = []
        for entry in row:
            if isinstance(entry, bool):
                checked.append(entry)
            elif isinstance(entry, (int, float)) and entry in (0, 1, 0.0, 1.0):
                checked.append(bool(entry))
            else:
                raise AttentionError("mask의 각 원소는 True/False 또는 0/1이어야 합니다")
        allowed.append(checked)
    return allowed


# ---------------------------------------------------------------------------
# Scaled Dot-Product Attention
# ---------------------------------------------------------------------------
class ScaledDotProductAttention:
    """Scaled Dot-Product Attention: softmax(Q K^T / sqrt(d_k)) V.

    scale=None이면 1/sqrt(d_k)를 쓴다(논문의 기본값). scale=1.0으로 주면 스케일을
    쓰지 않은 dot-product attention이 되어, 실험 1에서 둘을 비교한다.
    causal=True이면 아래삼각형 마스크를 쓴다(정방: n_q == n_k일 때만).
    """

    def __init__(self, scale: float | None = None, causal: bool = False) -> None:
        if not isinstance(causal, bool):
            raise AttentionError("causal은 True/False여야 합니다")
        self.scale = _check_scale(scale)
        self.causal = causal
        self.weights: Matrix | None = None
        self._cache: tuple[Matrix, Matrix, Matrix, Matrix, float] | None = None

    def resolve_scale(self, d_k: int) -> float:
        """실제로 곱할 scale 값. None이면 1/sqrt(d_k)."""
        _check_positive_int(d_k, "d_k")
        if self.scale is None:
            return 1.0 / math.sqrt(d_k)
        return self.scale

    def _effective_mask(
        self, n_q: int, n_k: int, mask: Iterable[Iterable[bool]] | None
    ) -> BoolMatrix | None:
        allowed: BoolMatrix | None = None
        if self.causal:
            if n_q != n_k:
                raise AttentionError(
                    f"causal=True는 질의·키 수가 같을 때만 쓸 수 있습니다 ({n_q} != {n_k})"
                )
            allowed = causal_mask(n_q)
        if mask is not None:
            explicit = _check_mask(mask, n_q, n_k)
            if allowed is None:
                allowed = explicit
            else:
                allowed = [
                    [a and b for a, b in zip(row_a, row_b)]
                    for row_a, row_b in zip(allowed, explicit)
                ]
        if allowed is not None:
            for i, row in enumerate(allowed):
                if not any(row):
                    raise AttentionError(f"mask로 모든 키를 가린 질의 행이 있습니다 (행 {i})")
        return allowed

    def forward(
        self,
        Q: Iterable[Iterable[float]],
        K: Iterable[Iterable[float]],
        V: Iterable[Iterable[float]],
        mask: Iterable[Iterable[bool]] | None = None,
    ) -> tuple[Matrix, Matrix]:
        """Q(n_q x d_k), K(n_k x d_k), V(n_k x d_v) -> (O(n_q x d_v), P(n_q x n_k))."""
        q = check_matrix(Q, "Q")
        k = check_matrix(K, "K")
        v = check_matrix(V, "V")
        n_q, d_k = len(q), len(q[0])
        n_k = len(k)
        if len(k[0]) != d_k:
            raise AttentionError(f"Q와 K의 마지막 차원이 다릅니다 ({d_k} != {len(k[0])})")
        if len(v) != n_k:
            raise AttentionError(f"K와 V의 행 수가 다릅니다 ({n_k} != {len(v)})")
        d_v = len(v[0])

        scale = self.resolve_scale(d_k)
        allowed = self._effective_mask(n_q, n_k, mask)

        weights: Matrix = []
        for i in range(n_q):
            if allowed is None:
                scores = [scale * sum(q[i][t] * k[j][t] for t in range(d_k)) for j in range(n_k)]
                weights.append(softmax(scores))
            else:
                allowed_cols = [j for j in range(n_k) if allowed[i][j]]
                top = max(
                    scale * sum(q[i][t] * k[j][t] for t in range(d_k)) for j in allowed_cols
                )
                exps = [0.0] * n_k
                for j in allowed_cols:
                    score = scale * sum(q[i][t] * k[j][t] for t in range(d_k))
                    exps[j] = math.exp(score - top)
                total = sum(exps)
                weights.append([value / total for value in exps])

        out = [
            [sum(weights[i][j] * v[j][t] for j in range(n_k)) for t in range(d_v)]
            for i in range(n_q)
        ]
        self._cache = (q, k, v, weights, scale)
        self.weights = weights
        return out, weights

    def backward(self, dOut: Iterable[Iterable[float]]) -> tuple[Matrix, Matrix, Matrix]:
        """dL/dO -> (dL/dQ, dL/dK, dL/dV).

        O = P V,  P = softmax_rows(S),  S = scale * Q K^T 이므로
            dP = dO V^T
            dV = P^T dO
            dS = P * (dP - sum_j P*dP)         (softmax의 야코비안)
            dQ = scale * dS K
            dK = scale * dS^T Q
        mask된 자리는 P=0이라 dS=0이 되어 기울기도 흐르지 않는다.
        """
        if self._cache is None:
            raise AttentionError("backward 전에 forward를 먼저 호출해야 합니다")
        q, k, v, weights, scale = self._cache
        n_q, d_k = len(q), len(q[0])
        n_k = len(k)
        d_v = len(v[0])
        grad_out = check_matrix(dOut, "dOut", d_v)
        if len(grad_out) != n_q:
            raise AttentionError(f"dOut의 행 수가 Q와 다릅니다 ({len(grad_out)} != {n_q})")

        # dP[i][j] = sum_t dOut[i][t] * V[j][t]
        dP = [
            [sum(grad_out[i][t] * v[j][t] for t in range(d_v)) for j in range(n_k)]
            for i in range(n_q)
        ]
        # dV[j][t] = sum_i P[i][j] * dOut[i][t]
        dV = [
            [sum(weights[i][j] * grad_out[i][t] for i in range(n_q)) for t in range(d_v)]
            for j in range(n_k)
        ]
        # dS[i][j] = P[i][j] * (dP[i][j] - sum_j' P[i][j'] * dP[i][j'])
        dS: Matrix = []
        for i in range(n_q):
            dot = sum(weights[i][j] * dP[i][j] for j in range(n_k))
            dS.append([weights[i][j] * (dP[i][j] - dot) for j in range(n_k)])
        # dQ[i][t] = scale * sum_j dS[i][j] * K[j][t]
        dQ = [
            [scale * sum(dS[i][j] * k[j][t] for j in range(n_k)) for t in range(d_k)]
            for i in range(n_q)
        ]
        # dK[j][t] = scale * sum_i dS[i][j] * Q[i][t]
        dK = [
            [scale * sum(dS[i][j] * q[i][t] for i in range(n_q)) for t in range(d_k)]
            for j in range(n_k)
        ]
        return dQ, dK, dV

    def __repr__(self) -> str:  # pragma: no cover - 디버깅용
        return f"ScaledDotProductAttention(scale={self.scale}, causal={self.causal})"


# ---------------------------------------------------------------------------
# Multi-Head Attention
# ---------------------------------------------------------------------------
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
        for vrow, grow in zip(values, grads):  # type: ignore[arg-type]
            for i in range(len(vrow)):
                vrow[i] -= lr * grow[i]
    else:
        for i in range(len(values)):
            values[i] -= lr * grads[i]  # type: ignore[index]


class MultiHeadAttention:
    """Multi-Head Attention 한 층(자기어텐션·교차어텐션 공용).

        Q = X W_q + b_q,  K = X W_k + b_k,  V = X W_v + b_v      (n x d_model)
        head h: d_model을 H개로 나눈 d_k = d_model // H 열 묶음
        O_h, A_h = ScaledDotProductAttention(Q_h, K_h, V_h, mask)
        C = [O_0 | O_1 | ... | O_{H-1}]                          (n x d_model)
        Y = C W_o + b_o                                            (n x d_model)

    파라미터 수는 4*d_model^2 (+ bias 4*d_model)로 **head 수와 무관**하다.
    head를 늘리면 각 head의 d_k = d_model / H가 그만큼 줄어든다(실험 2에서 확인).
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        causal: bool = False,
        scale: float | None = None,
        bias: bool = True,
        seed: int = 0,
    ) -> None:
        d_model = _check_positive_int(d_model, "d_model")
        num_heads = _check_positive_int(num_heads, "num_heads")
        if d_model % num_heads != 0:
            raise AttentionError(
                f"d_model({d_model})이 num_heads({num_heads})로 나누어떨어져야 합니다"
            )
        if not isinstance(causal, bool):
            raise AttentionError("causal은 True/False여야 합니다")
        if not isinstance(bias, bool):
            raise AttentionError("bias는 True/False여야 합니다")
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise AttentionError("seed는 정수여야 합니다")

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.causal = causal
        self.scale = _check_scale(scale)
        self.bias = bias
        self.seed = seed

        rng = random.Random(seed)
        limit = math.sqrt(6.0 / (d_model + d_model))  # Xavier uniform

        def new_weight() -> Matrix:
            return [[rng.uniform(-limit, limit) for _ in range(d_model)] for _ in range(d_model)]

        self.W_q = new_weight()
        self.W_k = new_weight()
        self.W_v = new_weight()
        self.W_o = new_weight()
        self.b_q: list[float] | None = [0.0] * d_model if bias else None
        self.b_k: list[float] | None = [0.0] * d_model if bias else None
        self.b_v: list[float] | None = [0.0] * d_model if bias else None
        self.b_o: list[float] | None = [0.0] * d_model if bias else None

        self.grad_W_q: Matrix = _zeros_like(self.W_q)  # type: ignore[assignment]
        self.grad_W_k: Matrix = _zeros_like(self.W_k)  # type: ignore[assignment]
        self.grad_W_v: Matrix = _zeros_like(self.W_v)  # type: ignore[assignment]
        self.grad_W_o: Matrix = _zeros_like(self.W_o)  # type: ignore[assignment]
        self.grad_b_q: list[float] | None = [0.0] * d_model if bias else None
        self.grad_b_k: list[float] | None = [0.0] * d_model if bias else None
        self.grad_b_v: list[float] | None = [0.0] * d_model if bias else None
        self.grad_b_o: list[float] | None = [0.0] * d_model if bias else None

        self.heads: list[ScaledDotProductAttention] = [
            ScaledDotProductAttention(scale=scale, causal=causal) for _ in range(num_heads)
        ]

        self.weights: list[Matrix] | None = None
        self._cache: tuple[Matrix, Matrix, Matrix, Matrix, Matrix] | None = None

    # -- 순전파 ---------------------------------------------------------
    def _project(
        self, X: Matrix, W: Matrix, b: list[float] | None
    ) -> Matrix:
        n = len(X)
        d = self.d_model
        out: Matrix = []
        for i in range(n):
            row = X[i]
            produced = [0.0] * d
            for j in range(d):
                total = b[j] if b is not None else 0.0
                for t in range(d):
                    total += row[t] * W[t][j]
                produced[j] = total
            out.append(produced)
        return out

    def forward(
        self,
        X: Iterable[Iterable[float]],
        mask: Iterable[Iterable[bool]] | None = None,
    ) -> tuple[Matrix, list[Matrix]]:
        """X(n x d_model) -> (Y(n x d_model), head별 어텐션 가중치 목록)."""
        x = check_matrix(X, "X", self.d_model)
        n = len(x)

        Q = self._project(x, self.W_q, self.b_q)
        K = self._project(x, self.W_k, self.b_k)
        V = self._project(x, self.W_v, self.b_v)

        d_k = self.d_k
        head_outs: list[Matrix] = []
        head_weights: list[Matrix] = []
        for h, head in enumerate(self.heads):
            start = h * d_k
            end = start + d_k
            Q_h = [row[start:end] for row in Q]
            K_h = [row[start:end] for row in K]
            V_h = [row[start:end] for row in V]
            out_h, weights_h = head.forward(Q_h, K_h, V_h, mask=mask)
            head_outs.append(out_h)
            head_weights.append(weights_h)

        # head 출력을 특징 방향으로 이어 붙인다: C[i] = [O_0[i] | O_1[i] | ...]
        concat: Matrix = []
        for i in range(n):
            row: list[float] = []
            for h in range(self.num_heads):
                row.extend(head_outs[h][i])
            concat.append(row)

        out = self._project(concat, self.W_o, self.b_o)
        self._cache = (x, Q, K, V, concat)
        self.weights = head_weights
        return out, head_weights

    # -- 역전파 ---------------------------------------------------------
    def backward(self, dOut: Iterable[Iterable[float]]) -> Matrix:
        """dL/dY -> dL/dX. W_q·W_k·W_v·W_o와 bias 기울기는 grad_*에 저장한다."""
        if self._cache is None:
            raise AttentionError("backward 전에 forward를 먼저 호출해야 합니다")
        x, Q, K, V, concat = self._cache
        n = len(x)
        d = self.d_model
        d_k = self.d_k
        grad_out = check_matrix(dOut, "dOut", d)
        if len(grad_out) != n:
            raise AttentionError(f"dOut의 행 수가 X와 다릅니다 ({len(grad_out)} != {n})")

        # 출력 투영 Y = C W_o + b_o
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

        # head별 역전파 → dQ, dK, dV를 다시 이어 붙인다
        dQ = [[0.0] * d for _ in range(n)]
        dK = [[0.0] * d for _ in range(n)]
        dV = [[0.0] * d for _ in range(n)]
        for h, head in enumerate(self.heads):
            start = h * d_k
            end = start + d_k
            dOut_h = [row[start:end] for row in dC]
            dQ_h, dK_h, dV_h = head.backward(dOut_h)
            for i in range(n):
                for t in range(d_k):
                    dQ[i][start + t] = dQ_h[i][t]
                    dK[i][start + t] = dK_h[i][t]
                    dV[i][start + t] = dV_h[i][t]

        # 입력 투영 Q = X W_q + b_q 등
        self.grad_W_q = [
            [sum(x[i][t] * dQ[i][j] for i in range(n)) for j in range(d)]
            for t in range(d)
        ]  # type: ignore[assignment]
        self.grad_W_k = [
            [sum(x[i][t] * dK[i][j] for i in range(n)) for j in range(d)]
            for t in range(d)
        ]  # type: ignore[assignment]
        self.grad_W_v = [
            [sum(x[i][t] * dV[i][j] for i in range(n)) for j in range(d)]
            for t in range(d)
        ]  # type: ignore[assignment]
        if self.bias:
            self.grad_b_q = [sum(dQ[i][j] for i in range(n)) for j in range(d)]
            self.grad_b_k = [sum(dK[i][j] for i in range(n)) for j in range(d)]
            self.grad_b_v = [sum(dV[i][j] for i in range(n)) for j in range(d)]

        dX = [
            [
                sum(
                    dQ[i][j] * self.W_q[t][j]
                    + dK[i][j] * self.W_k[t][j]
                    + dV[i][j] * self.W_v[t][j]
                    for j in range(d)
                )
                for t in range(d)
            ]
            for i in range(n)
        ]
        return dX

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

    def zero_grad(self) -> None:
        for _, grads in self.parameter_pairs():
            _zero_values(grads)

    def gradient_norm(self) -> float:
        """지금 쌓여 있는 기울기의 L2 노름(모든 파라미터)."""
        return math.sqrt(sum(_sum_squares(grads) for _, grads in self.parameter_pairs()))

    def step(self, learning_rate: float) -> None:
        """SGD 한 스텝: p <- p - lr * grad."""
        if not math.isfinite(learning_rate) or learning_rate <= 0:
            raise AttentionError(
                f"learning_rate는 0보다 큰 유한한 값이어야 합니다 (받은 값: {learning_rate})"
            )
        for values, grads in self.parameter_pairs():
            _sgd_update(values, grads, learning_rate)

    def describe(self) -> dict[str, object]:
        return {
            "d_model": self.d_model,
            "num_heads": self.num_heads,
            "d_k": self.d_k,
            "causal": self.causal,
            "scale": self.scale,
            "bias": self.bias,
            "num_parameters": self.num_parameters(),
        }

    def __repr__(self) -> str:  # pragma: no cover - 디버깅용
        return f"MultiHeadAttention({self.describe()})"


# ---------------------------------------------------------------------------
# 위치 인코딩
# ---------------------------------------------------------------------------
def sinusoidal_positional_encoding(seq_len: int, d_model: int) -> Matrix:
    """트랜스포머의 사인·코사인 위치 인코딩 (Vaswani et al., 2017).

        PE[pos][2i]   = sin(pos / 10000^(2i / d_model))
        PE[pos][2i+1] = cos(pos / 10000^(2i / d_model))

    각 차원 쌍이 서로 다른 주기의 사인·코사인이라, 위치가 다르면 벡터가 달라지고
    상대적 위치가 선형 변환으로 표현된다. d_model은 짝수여야 한다.
    """
    seq_len = _check_positive_int(seq_len, "seq_len")
    _check_positive_int(d_model, "d_model")
    if d_model % 2 != 0:
        raise AttentionError(f"d_model은 짝수여야 합니다 (받은 값: {d_model})")
    pe: Matrix = []
    for pos in range(seq_len):
        row: list[float] = []
        for i in range(d_model // 2):
            angle = pos / (10000.0 ** (2 * i / d_model))
            row.append(math.sin(angle))
            row.append(math.cos(angle))
        pe.append(row)
    return pe


def main() -> None:
    """작은 예제로 어텐션 가중치 모양과 head별 차이를 확인한다."""
    X = [
        [1.0, 0.0, 0.5, -0.5, 0.2, 0.1, 0.0, -0.3],
        [0.0, 1.0, -0.2, 0.4, -0.1, 0.3, 0.2, 0.0],
        [0.3, -0.4, 1.0, 0.2, 0.0, -0.2, 0.1, 0.4],
        [-0.5, 0.2, 0.1, 0.9, 0.3, 0.0, -0.4, 0.2],
    ]
    layer = MultiHeadAttention(d_model=8, num_heads=2, seed=0)
    out, weights = layer.forward(X)
    print(f"입력 {len(X)}토큰 x {len(X[0])}차원 -> 출력 {len(out)}토큰 x {len(out[0])}차원")
    print(f"파라미터 수: {layer.num_parameters()}")
    for h, w in enumerate(weights):
        print(f"head {h} 첫 질의 행 가중치: {[round(v, 4) for v in w[0]]}")

    causal_layer = MultiHeadAttention(d_model=8, num_heads=2, causal=True, seed=0)
    _, causal_weights = causal_layer.forward(X)
    print("causal head 0 첫 행:", [round(v, 4) for v in causal_weights[0][0]])
    print("causal head 0 마지막 행:", [round(v, 4) for v in causal_weights[0][-1]])

    pe = sinusoidal_positional_encoding(seq_len=4, d_model=4)
    print("위치 인코딩(4 x 4) 첫 행:", [round(v, 4) for v in pe[0]])
    print("위치 인코딩(4 x 4) 둘째 행:", [round(v, 4) for v in pe[1]])


if __name__ == "__main__":
    main()
