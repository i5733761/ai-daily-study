"""Day 04 - 정규화 층과 드롭아웃을 끼울 수 있는 작은 MLP와 학습 루프.

구조 (회귀, 출력 1개):

    X -(Linear)-> (정규화) -> tanh -(Dropout)-> (Linear) -> 예측값

    norm="none"  : 정규화 없음
    norm="batch" : BatchNorm1d(hidden)   (학습 모드=배치 통계, 추론 모드=running 통계)
    norm="layer" : LayerNorm(hidden)     (학습/추론 동일)

정규화 층을 첫 Linear 뒤, tanh 앞에 둔다. tanh 앞에서 스케일을 정리하지 않으면
입력 스케일이 클 때 tanh가 포화되어 기울기가 0에 가까워지는 문제를 그대로 본다.

역전파는 각 층의 backward를 역순으로 부르는 식으로 직접 구현한다. 각 층은
parameter_pairs()로 (값 리스트, 기울기 리스트) 쌍을 내주므로, 학습 루프는 그
리스트만 보면 SGD로 갱신할 수 있다.

실행 예:
    python3 day04/mlp.py
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Iterable, Sequence

try:  # 패키지로 import 될 때
    from .dropout import Dropout
    from .normalization import BatchNorm1d, LayerNorm, NormError, check_matrix
except ImportError:  # 스크립트로 단독 실행될 때
    from dropout import Dropout  # type: ignore[no-redef]
    from normalization import (  # type: ignore[no-redef]
        BatchNorm1d,
        LayerNorm,
        NormError,
        check_matrix,
    )

NORM_KINDS = ("none", "batch", "layer")

Matrix = list[list[float]]
Column = list[float]


class MLPError(ValueError):
    """MLP 구성이나 입력이 약속과 다를 때 발생한다."""


# ---------------------------------------------------------------------------
# 층
# ---------------------------------------------------------------------------
class Layer:
    """모든 층이 따르는 최소 인터페이스."""

    kind = "layer"

    def forward(self, X: Matrix, training: bool = True) -> Matrix:
        raise NotImplementedError

    def backward(self, dY: Matrix) -> Matrix:
        raise NotImplementedError

    def parameter_pairs(self) -> list[tuple[list[float], list[float]]]:
        """(값 리스트, 기울기 리스트) 쌍. 파라미터가 없는 층은 빈 리스트."""
        return []


class Linear(Layer):
    """y = X W + b. W는 (in_features * out_features) 길이의 1차원 리스트(출력 기준 행 우선)."""

    kind = "linear"

    def __init__(self, in_features: int, out_features: int, rng: random.Random) -> None:
        for value, name in ((in_features, "in_features"), (out_features, "out_features")):
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise MLPError(f"{name}는 1 이상의 정수여야 합니다")
        self.in_features = in_features
        self.out_features = out_features

        # Xavier uniform: tanh와 함께 쓸 때 각 층의 활성 분산을 비슷하게 유지한다.
        limit = math.sqrt(6.0 / (in_features + out_features))
        self.weight = [rng.uniform(-limit, limit) for _ in range(in_features * out_features)]
        self.bias = [0.0] * out_features
        self.grad_weight = [0.0] * (in_features * out_features)
        self.grad_bias = [0.0] * out_features
        self._input: Matrix | None = None

    def forward(self, X: Matrix, training: bool = True) -> Matrix:
        width = self.in_features
        x = check_matrix(X, "X", width)
        self._input = x
        out_width = self.out_features
        out: Matrix = []
        for row in x:
            produced = [0.0] * out_width
            for j in range(out_width):
                base = j * width
                total = self.bias[j]
                for i in range(width):
                    total += row[i] * self.weight[base + i]
                produced[j] = total
            out.append(produced)
        return out

    def backward(self, dY: Matrix) -> Matrix:
        if self._input is None:
            raise MLPError("backward 전에 forward를 먼저 호출해야 합니다")
        grad_out = check_matrix(dY, "dY", self.out_features)
        x = self._input
        batch = len(x)
        if len(grad_out) != batch:
            raise MLPError(f"dY의 배치 크기가 forward와 다릅니다 ({len(grad_out)} != {batch})")
        width = self.in_features
        out_width = self.out_features

        grad_weight = [0.0] * (width * out_width)
        grad_bias = [0.0] * out_width
        dx: Matrix = [[0.0] * width for _ in range(batch)]
        for b in range(batch):
            row = x[b]
            dy = grad_out[b]
            drow = dx[b]
            for j in range(out_width):
                g = dy[j]
                grad_bias[j] += g
                base = j * width
                for i in range(width):
                    grad_weight[base + i] += g * row[i]
                    drow[i] += g * self.weight[base + i]
        self.grad_weight = grad_weight
        self.grad_bias = grad_bias
        return dx

    def parameter_pairs(self) -> list[tuple[list[float], list[float]]]:
        return [(self.weight, self.grad_weight), (self.bias, self.grad_bias)]


class Tanh(Layer):
    """tanh 활성. 포화되면 기울기가 1-y^2 때문에 0에 가까워진다."""

    kind = "tanh"

    def __init__(self) -> None:
        self._output: Matrix | None = None

    def forward(self, X: Matrix, training: bool = True) -> Matrix:
        x = check_matrix(X, "X")
        self._output = [[math.tanh(value) for value in row] for row in x]
        return self._output

    def backward(self, dY: Matrix) -> Matrix:
        if self._output is None:
            raise MLPError("backward 전에 forward를 먼저 호출해야 합니다")
        grad_out = check_matrix(dY, "dY")
        if len(grad_out) != len(self._output):
            raise MLPError("dY의 배치 크기가 forward와 다릅니다")
        return [
            [g * (1.0 - value * value) for g, value in zip(grad_row, row)]
            for grad_row, row in zip(grad_out, self._output)
        ]


# ---------------------------------------------------------------------------
# MLP
# ---------------------------------------------------------------------------
class MLP:
    """은닉층 하나(정규화·드롭아웃 포함)의 회귀 MLP."""

    def __init__(
        self,
        in_features: int,
        hidden: int = 8,
        out_features: int = 1,
        norm: str = "none",
        dropout: float = 0.0,
        seed: int = 0,
        dropout_seed: int | None = None,
    ) -> None:
        if norm not in NORM_KINDS:
            raise MLPError(f"norm은 {NORM_KINDS} 중 하나여야 합니다 (받은 값: {norm!r})")
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise MLPError("seed는 정수여야 합니다")
        if not isinstance(hidden, int) or isinstance(hidden, bool) or hidden < 1:
            raise MLPError("hidden은 1 이상의 정수여야 합니다")

        rng = random.Random(seed)
        self.in_features = in_features
        self.hidden = hidden
        self.out_features = out_features
        self.norm_kind = norm

        self.layers: list[Layer] = [Linear(in_features, hidden, rng)]
        self.norm: BatchNorm1d | LayerNorm | None
        if norm == "batch":
            self.norm = BatchNorm1d(hidden)
            self.layers.append(self.norm)
        elif norm == "layer":
            self.norm = LayerNorm(hidden)
            self.layers.append(self.norm)
        else:
            self.norm = None
        self.layers.append(Tanh())
        if dropout > 0.0:
            self.layers.append(Dropout(dropout, seed=seed + 7919 if dropout_seed is None else dropout_seed))
        self.layers.append(Linear(hidden, out_features, rng))

    # -- 순전파/역전파 ---------------------------------------------------
    def forward(self, X: Iterable[Iterable[float]], training: bool = True) -> Matrix:
        out = check_matrix(X, "X", self.in_features)
        for layer in self.layers:
            out = layer.forward(out, training=training)
        return out

    def backward(self, dY: Iterable[Iterable[float]]) -> Matrix:
        grad = check_matrix(dY, "dY", self.out_features)
        for layer in reversed(self.layers):
            grad = layer.backward(grad)
        return grad

    def predict(self, X: Iterable[Iterable[float]]) -> Column:
        """추론 모드 출력 (BatchNorm은 running 통계, 드롭아웃은 끔)."""
        return [row[0] for row in self.forward(X, training=False)]

    # -- 손실과 기울기 ---------------------------------------------------
    def loss(self, X: Iterable[Iterable[float]], y: Sequence[float]) -> float:
        """추론 모드 예측의 평균제곱오차."""
        pred = self.predict(X)
        if len(pred) != len(y):
            raise MLPError(f"X와 y의 길이가 다릅니다 ({len(pred)} != {len(y)})")
        if not pred:
            raise MLPError("빈 데이터로 손실을 낼 수 없습니다")
        return sum((p - t) ** 2 for p, t in zip(pred, y)) / len(pred)

    def parameter_pairs(self) -> list[tuple[list[float], list[float]]]:
        pairs: list[tuple[list[float], list[float]]] = []
        for layer in self.layers:
            pairs.extend(layer.parameter_pairs())
        return pairs

    def num_parameters(self) -> int:
        return sum(len(values) for values, _ in self.parameter_pairs())

    def zero_grad(self) -> None:
        for _, grads in self.parameter_pairs():
            for i in range(len(grads)):
                grads[i] = 0.0

    def gradient_norm(self) -> float:
        """지금 쌓여 있는 기울기의 L2 노름(모든 파라미터)."""
        total = 0.0
        for _, grads in self.parameter_pairs():
            total += sum(g * g for g in grads)
        return math.sqrt(total)

    def step(self, learning_rate: float) -> None:
        """SGD 한 스텝: p <- p - lr * grad."""
        if not math.isfinite(learning_rate) or learning_rate <= 0:
            raise MLPError(f"learning_rate는 0보다 큰 유한한 값이어야 합니다 (받은 값: {learning_rate})")
        for values, grads in self.parameter_pairs():
            for i in range(len(values)):
                values[i] -= learning_rate * grads[i]

    # -- 상태 -----------------------------------------------------------
    def describe(self) -> dict[str, object]:
        return {
            "in_features": self.in_features,
            "hidden": self.hidden,
            "out_features": self.out_features,
            "norm": self.norm_kind,
            "dropout": next((layer.p for layer in self.layers if isinstance(layer, Dropout)), 0.0),
            "num_parameters": self.num_parameters(),
        }

    def __repr__(self) -> str:  # pragma: no cover - 디버깅용
        return f"MLP({self.describe()})"


# ---------------------------------------------------------------------------
# 학습 루프
# ---------------------------------------------------------------------------
@dataclass
class TrainLog:
    """학습 중 기록. 손실은 모두 '추론 모드'로 잰 값이다."""

    batch_losses: list[float] = field(default_factory=list)
    record_steps: list[int] = field(default_factory=list)
    train_losses: list[float] = field(default_factory=list)
    eval_losses: list[float] = field(default_factory=list)
    first_step_gradient_norm: float = float("nan")

    @property
    def steps(self) -> int:
        return len(self.batch_losses)


def _batch_indices(n: int, batch_size: int, rng: random.Random, pool: list[int]) -> list[int]:
    """에포크마다 섞어서 중복 없이 배치를 뽑는다(마지막 배치는 작아질 수 있다)."""
    take = min(batch_size, n)
    if not pool:
        pool.extend(range(n))
        rng.shuffle(pool)
    taken = [pool.pop() for _ in range(min(take, len(pool)))]
    return taken


def train_regression(
    model: MLP,
    X_train: Sequence[Sequence[float]],
    y_train: Sequence[float],
    steps: int = 400,
    learning_rate: float = 0.05,
    batch_size: int | None = 32,
    seed: int = 0,
    eval_every: int = 20,
    X_eval: Sequence[Sequence[float]] | None = None,
    y_eval: Sequence[float] | None = None,
) -> TrainLog:
    """미니배치 SGD로 회귀 MLP를 학습하고 손실 기록을 돌려준다.

    손실은 매 eval_every 스텝마다 '추론 모드'로 전체 학습셋(과 평가셋)에서 잰다.
    BatchNorm의 running 통계도 함께 갱신되므로, 곡선은 실제 추론 성능에 가깝다.
    """
    if not isinstance(steps, int) or isinstance(steps, bool) or steps < 1:
        raise MLPError("steps는 1 이상의 정수여야 합니다")
    n = len(X_train)
    if n == 0:
        raise MLPError("학습 데이터가 비어 있습니다")
    if len(y_train) != n:
        raise MLPError(f"X와 y의 길이가 다릅니다 ({n} != {len(y_train)})")
    if X_eval is not None and len(X_eval) != len(y_eval or []):
        raise MLPError("X_eval과 y_eval의 길이가 다릅니다")

    rng = random.Random(seed)
    pool: list[int] = []
    log = TrainLog()

    for step in range(1, steps + 1):
        indices = _batch_indices(n, batch_size or n, rng, pool)
        inputs = [list(X_train[i]) for i in indices]
        targets = [y_train[i] for i in indices]
        batch = len(inputs)

        pred = model.forward(inputs, training=True)
        log.batch_losses.append(
            sum((row[0] - t) ** 2 for row, t in zip(pred, targets)) / batch
        )
        # MSE = mean((pred - y)^2) -> dPred = 2 * (pred - y) / batch
        d_pred = [[2.0 * (row[0] - t) / batch] for row, t in zip(pred, targets)]
        model.backward(d_pred)
        if step == 1:
            log.first_step_gradient_norm = model.gradient_norm()
        model.step(learning_rate)

        if step % eval_every == 0 or step == steps:
            log.record_steps.append(step)
            log.train_losses.append(model.loss(X_train, y_train))
            if X_eval is not None:
                log.eval_losses.append(model.loss(X_eval, y_eval or []))

    return log


def prediction_gap(model: MLP, X: Sequence[Sequence[float]]) -> float:
    """같은 데이터에서 학습 모드 예측과 추론 모드 예측이 평균 얼마나 다른지.

    BatchNorm은 추론 모드에서 running 통계를 쓰므로 학습 모드(배치 통계)와
    출력이 다르다. NoNorm과 LayerNorm은 0에 가깝다(난수 드롭아웃이 없을 때).
    """
    train_pred = [row[0] for row in model.forward(X, training=True)]
    eval_pred = model.predict(X)
    return sum(abs(a - b) for a, b in zip(train_pred, eval_pred)) / len(eval_pred)


def main() -> None:
    """세 정규화 방식을 아주 작은 합성 데이터에서 한 번씩 돌려 본다."""
    rng = random.Random(0)
    weights = [0.8, -0.5, 0.3, 1.1, -0.7, 0.4]
    Z = [[rng.gauss(0, 1) for _ in range(6)] for _ in range(160)]
    X = [[row[i] * (100.0 if i < 3 else 1.0) for i in range(6)] for row in Z]
    y = [sum(w * value for w, value in zip(weights, row)) + 0.1 * rng.gauss(0, 1) for row in Z]
    for norm in NORM_KINDS:
        model = MLP(6, hidden=8, norm=norm, seed=1)
        log = train_regression(model, X, y, steps=200, learning_rate=0.05, batch_size=32, seed=2)
        print(
            f"norm={norm:<6} 첫 스텝 기울기 노름 {log.first_step_gradient_norm:8.3f}  "
            f"학습 손실 {log.train_losses[0]:.3f} -> {log.train_losses[-1]:.3f}"
        )


if __name__ == "__main__":
    main()
