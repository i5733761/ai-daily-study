"""Day 06 - Transformer Block: 잔차 연결, Pre-LN vs Post-LN, FFN(ReLU vs GELU).

Day 05에서 어텐션(Multi-Head Attention) 한 층을 만들었다. 하지만 트랜스포머는
어텐션 한 층이 아니라, 어텐션과 FFN(위치별 피드포워드)을 **잔차 연결**로 감싸고
**LayerNorm**을 어디에 두느냐(pre-LN / post-LN)로 쌓아 올린 블록의 반복이다.

    Pre-LN 블록
        h = x + Attention(LN1(x))
        y = h + FFN(LN2(h))

    Post-LN 블록
        h = LN1(x + Attention(x))
        y = LN2(h + FFN(h))

    FFN (위치마다 따로 적용되는 2층 MLP)
        H_pre = X W1 + b1          (n x d_model -> n x d_ff)
        H     = activation(H_pre)  (ReLU / GELU / ...)
        Y     = H W2 + b2          (n x d_ff -> n x d_model)

    잔차 연결 residual=True가 기본이고, 실험 1에서 residual=False(잔차를 끈 밑단
    없는 깊은 스택)와 비교한다.

이 파일은 Day 04의 LayerNorm(learnable gamma/beta, 수동 역전파)과 Day 05의
MultiHeadAttention을 그대로 가져다 쓰고, 그 사이에 들어가는 활성화 함수·FFN·
TransformerBlock·TransformerStack을 새로 구현한다. NumPy 없이 표준 라이브러리만
쓴다(Day 01~05와 같은 이유: 식이 코드에 그대로 보이고, 작은 실험에 충분하다).

실행 예:
    python3 day06/transformer.py
"""

from __future__ import annotations

import math
import os
import random
import sys
from typing import Iterable, Sequence

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:  # 스크립트로 단독 실행될 때 day04/day05를 찾기 위해
    sys.path.insert(0, _ROOT)

try:  # 패키지로 import 될 때
    from ..day04.normalization import LayerNorm  # type: ignore[import-not-found]
    from ..day05.attention import (  # type: ignore[import-not-found]
        AttentionError,
        Matrix,
        MultiHeadAttention,
        check_matrix,
    )
except ImportError:  # 저장소 루트가 sys.path에 있을 때 (python3 -m pytest 등)
    from day04.normalization import LayerNorm  # type: ignore[no-redef]
    from day05.attention import (  # type: ignore[no-redef]
        AttentionError,
        Matrix,
        MultiHeadAttention,
        check_matrix,
    )


class TransformerError(ValueError):
    """트랜스포머 블록의 인자나 입력이 약속과 다를 때 발생한다."""


ACTIVATIONS = ("relu", "gelu", "gelu_tanh", "tanh")


def _check_positive_int(value: object, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise TransformerError(f"{name}는 1 이상의 정수여야 합니다 (받은 값: {value!r})")
    return value


def _check_activation(name: object) -> str:
    if name not in ACTIVATIONS:
        raise TransformerError(
            f"activation은 {ACTIVATIONS} 중 하나여야 합니다 (받은 값: {name!r})"
        )
    return str(name)


def _check_norm(name: object) -> str:
    if name not in ("pre", "post"):
        raise TransformerError(f"norm은 'pre' 또는 'post'여야 합니다 (받은 값: {name!r})")
    return str(name)


def _check_bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise TransformerError(f"{name}은 True/False여야 합니다 (받은 값: {value!r})")
    return value


# ---------------------------------------------------------------------------
# 활성화 함수 (값과 미분)
# ---------------------------------------------------------------------------
_SQRT2 = math.sqrt(2.0)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
_SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)
_GELU_TANH_COEF = 0.044715


def relu(x: float) -> float:
    """ReLU. x>0이면 x, 아니면 0."""
    return x if x > 0.0 else 0.0


def relu_grad(x: float) -> float:
    """ReLU의 미분. x<=0에서 0 (x=0은 관례적으로 0)."""
    return 1.0 if x > 0.0 else 0.0


def gelu(x: float) -> float:
    """정확한 GELU: x * Phi(x) = 0.5*x*(1 + erf(x/sqrt(2)))."""
    return 0.5 * x * (1.0 + math.erf(x / _SQRT2))


def gelu_grad(x: float) -> float:
    """정확한 GELU의 미분: Phi(x) + x*phi(x).

    Phi(x) = 0.5*(1 + erf(x/sqrt(2))),  phi(x) = exp(-x^2/2)/sqrt(2*pi).
    """
    cdf = 0.5 * (1.0 + math.erf(x / _SQRT2))
    pdf = math.exp(-0.5 * x * x) * _INV_SQRT_2PI
    return cdf + x * pdf


def gelu_tanh(x: float) -> float:
    """tanh 근사 GELU: 0.5*x*(1 + tanh(sqrt(2/pi)*(x + 0.044715 x^3)))."""
    inner = _SQRT_2_OVER_PI * (x + _GELU_TANH_COEF * x * x * x)
    return 0.5 * x * (1.0 + math.tanh(inner))


def gelu_tanh_grad(x: float) -> float:
    """tanh 근사 GELU의 미분."""
    inner = _SQRT_2_OVER_PI * (x + _GELU_TANH_COEF * x * x * x)
    t = math.tanh(inner)
    d_inner = _SQRT_2_OVER_PI * (1.0 + 3.0 * _GELU_TANH_COEF * x * x)
    return 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * d_inner


def tanh_act(x: float) -> float:
    return math.tanh(x)


def tanh_grad(x: float) -> float:
    t = math.tanh(x)
    return 1.0 - t * t


_ACT_FUNCS = {
    "relu": (relu, relu_grad),
    "gelu": (gelu, gelu_grad),
    "gelu_tanh": (gelu_tanh, gelu_tanh_grad),
    "tanh": (tanh_act, tanh_grad),
}


def activate(name: str, x: float) -> float:
    """이름으로 활성화 함수를 적용한다."""
    return _ACT_FUNCS[_check_activation(name)][0](x)


def activation_grad(name: str, x: float) -> float:
    """이름으로 활성화 함수의 미분값을 구한다."""
    return _ACT_FUNCS[_check_activation(name)][1](x)


# ---------------------------------------------------------------------------
# 재귀 파라미터 도우미 (day05/experiment.py와 같은 규약)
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
    return sum(value * value for value in param)


def _zero_values(param: list[float] | Matrix) -> None:
    if param and isinstance(param[0], list):
        for row in param:  # type: ignore[union-attr]
            for i in range(len(row)):
                row[i] = 0.0
    else:
        for i in range(len(param)):
            param[i] = 0.0  # type: ignore[index]


def frobenius_norm(matrix: Matrix) -> float:
    """행렬 원소 제곱합의 제곱근."""
    return math.sqrt(sum(value * value for row in matrix for value in row))


def rms(matrix: Matrix) -> float:
    """행렬 원소의 제곱평균제곱근."""
    count = sum(len(row) for row in matrix)
    if count == 0:
        raise ValueError("RMS를 낼 원소가 없습니다")
    return math.sqrt(sum(value * value for row in matrix for value in row) / count)


# ---------------------------------------------------------------------------
# FFN (위치별 2층 피드포워드)
# ---------------------------------------------------------------------------
class FeedForward:
    """Transformer의 FFN: Linear(d_model -> d_ff) -> activation -> Linear(d_ff -> d_model).

        H_pre = X W1 + b1
        H     = activation(H_pre)
        Y     = H W2 + b2

    X는 (토큰 수, d_model)이고 토큰마다 같은 가중치를 따로 적용한다.
    W1은 (d_model, d_ff), W2는 (d_ff, d_model)이고 행벡터가 오른쪽에서 곱해진다
    (Day 05 어텐션 투영과 같은 방향). 초기화는 Xavier uniform, bias는 0이다.
    backward는 기울기를 더하지 않고 새 값으로 덮어쓴다(Day 04·05와 같은 규약).
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        activation: str = "gelu",
        bias: bool = True,
        seed: int = 0,
    ) -> None:
        d_model = _check_positive_int(d_model, "d_model")
        d_ff = _check_positive_int(d_ff, "d_ff")
        activation = _check_activation(activation)
        bias = _check_bool(bias, "bias")
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise TransformerError("seed는 정수여야 합니다")

        self.d_model = d_model
        self.d_ff = d_ff
        self.activation = activation
        self.bias = bias
        self.seed = seed

        rng = random.Random(seed)
        limit1 = math.sqrt(6.0 / (d_model + d_ff))
        limit2 = math.sqrt(6.0 / (d_ff + d_model))
        self.W1: Matrix = [[rng.uniform(-limit1, limit1) for _ in range(d_ff)] for _ in range(d_model)]
        self.W2: Matrix = [[rng.uniform(-limit2, limit2) for _ in range(d_model)] for _ in range(d_ff)]
        self.b1: list[float] | None = [0.0] * d_ff if bias else None
        self.b2: list[float] | None = [0.0] * d_model if bias else None

        self.grad_W1: Matrix = _zeros_like(self.W1)  # type: ignore[assignment]
        self.grad_W2: Matrix = _zeros_like(self.W2)  # type: ignore[assignment]
        self.grad_b1: list[float] | None = [0.0] * d_ff if bias else None
        self.grad_b2: list[float] | None = [0.0] * d_model if bias else None

        self._cache: tuple[Matrix, Matrix, Matrix] | None = None
        self.last_hidden: Matrix | None = None  # 진단용: 마지막 H
        self.last_hidden_pre: Matrix | None = None  # 진단용: 마지막 H_pre

    def forward(self, X: Iterable[Iterable[float]]) -> Matrix:
        """X(n x d_model) -> Y(n x d_model)."""
        x = check_matrix(X, "X", self.d_model)
        n = len(x)
        d = self.d_model
        d_ff = self.d_ff

        h_pre: Matrix = []
        for i in range(n):
            row = x[i]
            produced = [0.0] * d_ff
            for j in range(d_ff):
                total = self.b1[j] if self.b1 is not None else 0.0
                for t in range(d):
                    total += row[t] * self.W1[t][j]
                produced[j] = total
            h_pre.append(produced)

        act = _ACT_FUNCS[self.activation][0]
        h = [[act(value) for value in row] for row in h_pre]

        out: Matrix = []
        for i in range(n):
            row = h[i]
            produced = [0.0] * d
            for j in range(d):
                total = self.b2[j] if self.b2 is not None else 0.0
                for t in range(d_ff):
                    total += row[t] * self.W2[t][j]
                produced[j] = total
            out.append(produced)

        self._cache = (x, h_pre, h)
        self.last_hidden = h
        self.last_hidden_pre = h_pre
        return out

    def backward(self, dY: Iterable[Iterable[float]]) -> Matrix:
        """dL/dY(n x d_model) -> dL/dX(n x d_model). 파라미터 기울기는 grad_*에 저장."""
        if self._cache is None:
            raise TransformerError("backward 전에 forward를 먼저 호출해야 합니다")
        x, h_pre, h = self._cache
        n = len(x)
        d = self.d_model
        d_ff = self.d_ff
        grad_out = check_matrix(dY, "dY", d)
        if len(grad_out) != n:
            raise TransformerError(f"dY의 행 수가 forward와 다릅니다 ({len(grad_out)} != {n})")

        # Y = H W2 + b2
        self.grad_W2 = [
            [sum(h[i][t] * grad_out[i][j] for i in range(n)) for j in range(d)]
            for t in range(d_ff)
        ]
        if self.bias:
            self.grad_b2 = [sum(grad_out[i][j] for i in range(n)) for j in range(d)]
        dH = [
            [sum(grad_out[i][j] * self.W2[t][j] for j in range(d)) for t in range(d_ff)]
            for i in range(n)
        ]

        # H = activation(H_pre)
        grad_act = _ACT_FUNCS[self.activation][1]
        dH_pre = [
            [dH[i][j] * grad_act(h_pre[i][j]) for j in range(d_ff)]
            for i in range(n)
        ]

        # H_pre = X W1 + b1
        self.grad_W1 = [
            [sum(x[i][t] * dH_pre[i][j] for i in range(n)) for j in range(d_ff)]
            for t in range(d)
        ]
        if self.bias:
            self.grad_b1 = [sum(dH_pre[i][j] for i in range(n)) for j in range(d_ff)]
        dX = [
            [sum(dH_pre[i][j] * self.W1[t][j] for j in range(d_ff)) for t in range(d)]
            for i in range(n)
        ]
        return dX

    def parameter_pairs(self) -> list[tuple[list[float] | Matrix, list[float] | Matrix]]:
        pairs: list[tuple[list[float] | Matrix, list[float] | Matrix]] = [
            (self.W1, self.grad_W1),
            (self.W2, self.grad_W2),
        ]
        if self.bias:
            pairs.append((self.b1, self.grad_b1))  # type: ignore[arg-type]
            pairs.append((self.b2, self.grad_b2))  # type: ignore[arg-type]
        return pairs

    def num_parameters(self) -> int:
        return sum(_count_values(values) for values, _ in self.parameter_pairs())

    def zero_grad(self) -> None:
        for _, grads in self.parameter_pairs():
            _zero_values(grads)

    def gradient_norm(self) -> float:
        return math.sqrt(sum(_sum_squares(grads) for _, grads in self.parameter_pairs()))

    def describe(self) -> dict[str, object]:
        return {
            "d_model": self.d_model,
            "d_ff": self.d_ff,
            "activation": self.activation,
            "bias": self.bias,
            "num_parameters": self.num_parameters(),
        }

    def __repr__(self) -> str:  # pragma: no cover - 디버깅용
        return f"FeedForward({self.describe()})"


# ---------------------------------------------------------------------------
# Transformer Block
# ---------------------------------------------------------------------------
class TransformerBlock:
    """Pre-LN 또는 Post-LN 트랜스포머 블록 한 층.

    norm="pre":
        h = x + Attention(LN1(x))
        y = h + FFN(LN2(h))

    norm="post":
        h = LN1(x + Attention(x))
        y = LN2(h + FFN(h))

    residual=False이면 `+ x` / `+ h` 잔차를 뺀다(실험 1의 비교용):
        pre : y = FFN(LN2(Attention(LN1(x))))
        post: y = LN2(FFN(LN1(Attention(x))))

    어텐션은 Day 05의 MultiHeadAttention, LayerNorm은 Day 04의 LayerNorm을 그대로 쓴다.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        activation: str = "gelu",
        norm: str = "pre",
        causal: bool = True,
        residual: bool = True,
        bias: bool = True,
        seed: int = 0,
        eps: float = 1e-5,
    ) -> None:
        d_model = _check_positive_int(d_model, "d_model")
        _check_positive_int(num_heads, "num_heads")
        _check_positive_int(d_ff, "d_ff")
        activation = _check_activation(activation)
        norm = _check_norm(norm)
        causal = _check_bool(causal, "causal")
        residual = _check_bool(residual, "residual")
        bias = _check_bool(bias, "bias")
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise TransformerError("seed는 정수여야 합니다")
        if not isinstance(eps, (int, float)) or isinstance(eps, bool) or not math.isfinite(eps) or eps < 0:
            raise TransformerError("eps는 0 이상의 유한한 값이어야 합니다")

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_ff = d_ff
        self.activation = activation
        self.norm = norm
        self.causal = causal
        self.residual = residual
        self.bias = bias
        self.seed = seed

        self.attn = MultiHeadAttention(
            d_model, num_heads, causal=causal, bias=bias, seed=seed
        )
        self.ffn = FeedForward(d_model, d_ff, activation=activation, bias=bias, seed=seed + 17)
        self.ln1 = LayerNorm(d_model, eps=float(eps))
        self.ln2 = LayerNorm(d_model, eps=float(eps))
        self.weights: list[Matrix] | None = None  # 마지막 forward의 head별 어텐션 가중치
        self._cache = None

    def forward(
        self,
        X: Iterable[Iterable[float]],
        mask: Iterable[Iterable[bool]] | None = None,
    ) -> Matrix:
        """X(n x d_model) -> Y(n x d_model)."""
        x = check_matrix(X, "X", self.d_model)

        if self.norm == "pre":
            a = self.ln1.forward(x)
            attn_out, weights = self.attn.forward(a, mask=mask)
            if self.residual:
                h = [[x[i][t] + attn_out[i][t] for t in range(self.d_model)] for i in range(len(x))]
            else:
                h = [row[:] for row in attn_out]
            b = self.ln2.forward(h)
            ffn_out = self.ffn.forward(b)
            if self.residual:
                y = [[h[i][t] + ffn_out[i][t] for t in range(self.d_model)] for i in range(len(x))]
            else:
                y = [row[:] for row in ffn_out]
            self._cache = ("pre", x, h)
        else:
            attn_out, weights = self.attn.forward(x, mask=mask)
            if self.residual:
                s = [[x[i][t] + attn_out[i][t] for t in range(self.d_model)] for i in range(len(x))]
            else:
                s = [row[:] for row in attn_out]
            h = self.ln1.forward(s)
            ffn_out = self.ffn.forward(h)
            if self.residual:
                t_out = [[h[i][t] + ffn_out[i][t] for t in range(self.d_model)] for i in range(len(x))]
            else:
                t_out = [row[:] for row in ffn_out]
            y = self.ln2.forward(t_out)
            self._cache = ("post", x, h)

        self.weights = weights
        return y

    def backward(self, dY: Iterable[Iterable[float]]) -> Matrix:
        """dL/dY -> dL/dX. 하위 층(어텐션·FFN·LN)의 기울기도 각자 저장한다."""
        if self._cache is None:
            raise TransformerError("backward 전에 forward를 먼저 호출해야 합니다")
        mode, x, h = self._cache
        grad = check_matrix(dY, "dY", self.d_model)
        if len(grad) != len(x):
            raise TransformerError(f"dY의 행 수가 forward와 다릅니다 ({len(grad)} != {len(x)})")

        if mode == "pre":
            # y = h + FFN(LN2(h))  (또는 잔차를 끄면 y = FFN(LN2(h)))
            d_b = self.ffn.backward(grad)
            d_h = self._add(grad, self.ln2.backward(d_b)) if self.residual else self.ln2.backward(d_b)
            # h = x + Attention(LN1(x))
            d_a = self.attn.backward(d_h)
            d_x = self._add(d_h, self.ln1.backward(d_a)) if self.residual else self.ln1.backward(d_a)
            return d_x

        # post: y = LN2(t), t = h + FFN(h), h = LN1(s), s = x + Attention(x)
        if self.residual:
            d_t = self.ln2.backward(grad)
            d_h = self._add(d_t, self.ffn.backward(d_t))
            d_s = self.ln1.backward(d_h)
            return self._add(d_s, self.attn.backward(d_s))
        # 잔차를 끄면: y = LN2(FFN(LN1(Attention(x))))
        d_h = self.ln2.backward(grad)
        d_s = self.ln1.backward(self.ffn.backward(d_h))
        return self.attn.backward(d_s)

    def _add(self, a: Matrix, b: Matrix) -> Matrix:
        return [[a[i][t] + b[i][t] for t in range(self.d_model)] for i in range(len(a))]

    # -- 파라미터 -------------------------------------------------------
    def parameter_pairs(self) -> list[tuple[list[float] | Matrix, list[float] | Matrix]]:
        pairs: list[tuple[list[float] | Matrix, list[float] | Matrix]] = []
        pairs.extend(self.attn.parameter_pairs())
        pairs.extend(self.ffn.parameter_pairs())
        pairs.extend(self.ln1.parameter_pairs())
        pairs.extend(self.ln2.parameter_pairs())
        return pairs

    def num_parameters(self) -> int:
        return sum(_count_values(values) for values, _ in self.parameter_pairs())

    def zero_grad(self) -> None:
        for _, grads in self.parameter_pairs():
            _zero_values(grads)

    def gradient_norm(self) -> float:
        """지금 쌓여 있는 이 블록 파라미터 전체의 기울기 L2 노름."""
        return math.sqrt(sum(_sum_squares(grads) for _, grads in self.parameter_pairs()))

    def describe(self) -> dict[str, object]:
        return {
            "d_model": self.d_model,
            "num_heads": self.num_heads,
            "d_ff": self.d_ff,
            "activation": self.activation,
            "norm": self.norm,
            "causal": self.causal,
            "residual": self.residual,
            "bias": self.bias,
            "num_parameters": self.num_parameters(),
            "attention_parameters": self.attn.num_parameters(),
            "ffn_parameters": self.ffn.num_parameters(),
            "layernorm_parameters": sum(
                _count_values(v) for v, _ in self.ln1.parameter_pairs() + self.ln2.parameter_pairs()
            ),
        }

    def __repr__(self) -> str:  # pragma: no cover - 디버깅용
        return f"TransformerBlock({self.describe()})"


# ---------------------------------------------------------------------------
# Transformer Stack (같은 블록을 깊이만큼 쌓는다)
# ---------------------------------------------------------------------------
class TransformerStack:
    """TransformerBlock을 depth개 쌓은 스택.

    Pre-LN은 잔차 스트림을 정규화하지 않으므로 표준적으로 마지막 출력에
    LayerNorm을 하나 더 건다(final_norm 기본값: norm == "pre"). Post-LN은 각 블록이
    이미 출력을 정규화하므로 기본값에서 final_norm을 걸지 않는다.

    backward는 각 블록 **출력에 들어가는 기울기의 노름**(last_block_output_grads,
    인덱스 0이 입력에 가장 가까운 아래 블록)을 기록한다. 실험 1·2에서 층별 기울기
    흐름을 볼 때 쓴다.
    """

    def __init__(
        self,
        depth: int,
        d_model: int,
        num_heads: int,
        d_ff: int,
        activation: str = "gelu",
        norm: str = "pre",
        causal: bool = True,
        residual: bool = True,
        bias: bool = True,
        seed: int = 0,
        eps: float = 1e-5,
        final_norm: bool | None = None,
    ) -> None:
        depth = _check_positive_int(depth, "depth")
        norm = _check_norm(norm)
        _check_bool(causal, "causal")
        _check_bool(residual, "residual")
        _check_bool(bias, "bias")
        if final_norm is not None:
            _check_bool(final_norm, "final_norm")
        if final_norm is None:
            final_norm = norm == "pre"

        self.depth = depth
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_ff = d_ff
        self.activation = activation
        self.norm = norm
        self.causal = causal
        self.residual = residual
        self.bias = bias
        self.seed = seed

        self.blocks = [
            TransformerBlock(
                d_model,
                num_heads,
                d_ff,
                activation=activation,
                norm=norm,
                causal=causal,
                residual=residual,
                bias=bias,
                seed=seed + 101 * index,
                eps=eps,
            )
            for index in range(depth)
        ]
        self.final_norm: LayerNorm | None = LayerNorm(d_model, eps=float(eps)) if final_norm else None
        self.last_block_output_grads: list[float] | None = None
        self.last_weights: list[list[Matrix]] | None = None

    def forward(
        self,
        X: Iterable[Iterable[float]],
        mask: Iterable[Iterable[bool]] | None = None,
    ) -> Matrix:
        current = check_matrix(X, "X", self.d_model)
        all_weights: list[list[Matrix]] = []
        for block in self.blocks:
            current = block.forward(current, mask=mask)
            all_weights.append(block.weights or [])
        if self.final_norm is not None:
            current = self.final_norm.forward(current)
        self.last_weights = all_weights
        return current

    def backward(self, dOut: Iterable[Iterable[float]]) -> Matrix:
        grad = check_matrix(dOut, "dOut", self.d_model)
        if self.final_norm is not None:
            grad = self.final_norm.backward(grad)
        grads_by_block = [0.0] * len(self.blocks)
        for index in range(len(self.blocks) - 1, -1, -1):
            grads_by_block[index] = frobenius_norm(grad)
            grad = self.blocks[index].backward(grad)
        self.last_block_output_grads = grads_by_block
        return grad

    def last_block_parameter_grad_norms(self) -> list[float]:
        """마지막 backward 뒤 블록별 파라미터 기울기 L2 노름."""
        return [block.gradient_norm() for block in self.blocks]

    def parameter_pairs(self) -> list[tuple[list[float] | Matrix, list[float] | Matrix]]:
        pairs: list[tuple[list[float] | Matrix, list[float] | Matrix]] = []
        for block in self.blocks:
            pairs.extend(block.parameter_pairs())
        if self.final_norm is not None:
            pairs.extend(self.final_norm.parameter_pairs())
        return pairs

    def num_parameters(self) -> int:
        return sum(_count_values(values) for values, _ in self.parameter_pairs())

    def zero_grad(self) -> None:
        for _, grads in self.parameter_pairs():
            _zero_values(grads)

    def gradient_norm(self) -> float:
        return math.sqrt(sum(_sum_squares(grads) for _, grads in self.parameter_pairs()))

    def describe(self) -> dict[str, object]:
        return {
            "depth": self.depth,
            "d_model": self.d_model,
            "num_heads": self.num_heads,
            "d_ff": self.d_ff,
            "activation": self.activation,
            "norm": self.norm,
            "causal": self.causal,
            "residual": self.residual,
            "final_norm": self.final_norm is not None,
            "num_parameters": self.num_parameters(),
        }

    def __repr__(self) -> str:  # pragma: no cover - 디버깅용
        return f"TransformerStack({self.describe()})"


def main() -> None:
    """작은 예제로 블록의 모양·파라미터 수·잔차 유무에 따른 출력 크기를 확인한다."""
    rng = random.Random(0)
    X = [[rng.gauss(0.0, 1.0) for _ in range(8)] for _ in range(4)]

    for norm in ("pre", "post"):
        block = TransformerBlock(8, 2, 16, activation="gelu", norm=norm, causal=True, seed=0)
        out = block.forward(X)
        print(
            f"{norm}-LN 블록: 입력 {len(X)}토큰 x {len(X[0])}차원 -> 출력 {len(out)}토큰 x {len(out[0])}차원, "
            f"파라미터 {block.num_parameters()}개, 출력 RMS {rms(out):.4f}"
        )

    ffn = FeedForward(8, 16, activation="gelu", seed=0)
    print(f"FFN(8 -> 16 -> 8, GELU) 파라미터: {ffn.num_parameters()}개")
    print("ReLU(1.0), GELU(1.0), GELU(-1.0):", round(relu(1.0), 4), round(gelu(1.0), 4), round(gelu(-1.0), 4))
    print("GELU 미분(-0.75, 0, 1):", round(gelu_grad(-0.75), 4), round(gelu_grad(0.0), 4), round(gelu_grad(1.0), 4))

    for depth in (4, 16):
        for residual in (True, False):
            stack = TransformerStack(
                depth, 8, 2, 16, activation="gelu", norm="pre", causal=False,
                residual=residual, seed=0,
            )
            out = stack.forward(X)
            dOut = [[1.0 if (i + t) % 2 == 0 else -1.0 for t in range(8)] for i in range(4)]
            dX = stack.backward(dOut)
            print(
                f"depth {depth:>2}, residual={str(residual):<5}: 출력 RMS {rms(out):.4f}, "
                f"||dX||/||dOut|| = {frobenius_norm(dX) / frobenius_norm(dOut):.4f}"
            )


if __name__ == "__main__":
    main()
