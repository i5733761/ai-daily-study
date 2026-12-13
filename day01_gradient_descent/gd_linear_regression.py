"""Day 01 - 경사하강법(Gradient Descent)으로 구현하는 단일 변수 선형 회귀.

NumPy 없이 표준 라이브러리만 사용한다. 학습 목적의 구현이므로
배치 경사하강법(batch gradient descent, 전체 데이터를 매 스텝 사용)만 다룬다.

모델:      h(x) = w * x + b
손실:      J(w, b) = (1/n) * sum((h(x_i) - y_i)^2)          (평균 제곱 오차, MSE)
기울기:    dJ/dw = (2/n) * sum((h(x_i) - y_i) * x_i)
           dJ/db = (2/n) * sum((h(x_i) - y_i))
갱신:      w <- w - lr * dJ/dw,   b <- b - lr * dJ/db

실행 예:
    python3 day01_gradient_descent/gd_linear_regression.py
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Iterable, Sequence

# 이 값을 넘는 파라미터는 수치적으로 발산한 것으로 본다(오버플로로 inf가 되기 전에 잡기 위함).
DIVERGENCE_THRESHOLD = 1e12

STOP_CONVERGED = "converged"
STOP_MAX_EPOCHS = "max_epochs"
STOP_DIVERGED = "diverged"


class GradientDescentError(ValueError):
    """입력이 잘못되었거나 학습이 발산했을 때 발생한다."""


# ---------------------------------------------------------------------------
# 입력 검증
# ---------------------------------------------------------------------------
def _to_float_list(values: Iterable[float], name: str) -> list[float]:
    """숫자 시퀀스를 float 리스트로 바꾸고 비어 있음/비정상 값을 거른다."""
    try:
        result = [float(v) for v in values]
    except (TypeError, ValueError) as exc:
        raise GradientDescentError(f"{name}에는 실수만 들어갈 수 있습니다") from exc
    if not result:
        raise GradientDescentError(f"{name}이(가) 비어 있습니다")
    for v in result:
        if not math.isfinite(v):
            raise GradientDescentError(f"{name}에는 유한한 실수만 들어갈 수 있습니다")
    return result


def _check_dataset(xs: Sequence[float], ys: Sequence[float]) -> tuple[list[float], list[float]]:
    x_list = _to_float_list(xs, "xs")
    y_list = _to_float_list(ys, "ys")
    if len(x_list) != len(y_list):
        raise GradientDescentError(
            f"xs와 ys의 길이가 다릅니다 (xs={len(x_list)}, ys={len(y_list)})"
        )
    return x_list, y_list


def _check_positive_finite(value: float, name: str) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise GradientDescentError(f"{name}은(는) 실수여야 합니다") from exc
    if not math.isfinite(value) or value <= 0:
        raise GradientDescentError(f"{name}은(는) 0보다 큰 유한한 값이어야 합니다 (받은 값: {value})")
    return value


def _check_finite_float(value: float, name: str) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise GradientDescentError(f"{name}은(는) 실수여야 합니다") from exc
    if not math.isfinite(value):
        raise GradientDescentError(f"{name}은(는) 유한한 실수여야 합니다 (받은 값: {value})")
    return value


# ---------------------------------------------------------------------------
# 모델과 손실
# ---------------------------------------------------------------------------
def predict(x: float, w: float, b: float) -> float:
    """단일 입력에 대한 예측값 h(x) = w*x + b."""
    return w * x + b


def predict_all(xs: Iterable[float], w: float, b: float) -> list[float]:
    return [predict(x, w, b) for x in xs]


def mean_squared_error(xs: Iterable[float], ys: Iterable[float], w: float = 0.0, b: float = 0.0) -> float:
    """평균 제곱 오차 J(w, b)."""
    x_list, y_list = _check_dataset(xs, ys)
    w = _check_finite_float(w, "w")
    b = _check_finite_float(b, "b")
    total = 0.0
    for x, y in zip(x_list, y_list):
        error = predict(x, w, b) - y
        total += error * error
    return total / len(x_list)


def gradients(xs: Iterable[float], ys: Iterable[float], w: float, b: float) -> tuple[float, float]:
    """MSE의 w, b에 대한 해석적 기울기 (dJ/dw, dJ/db)."""
    x_list, y_list = _check_dataset(xs, ys)
    w = _check_finite_float(w, "w")
    b = _check_finite_float(b, "b")
    dw = 0.0
    db = 0.0
    n = len(x_list)
    for x, y in zip(x_list, y_list):
        error = predict(x, w, b) - y
        dw += error * x
        db += error
    return (2.0 / n) * dw, (2.0 / n) * db


# ---------------------------------------------------------------------------
# 학습 결과
# ---------------------------------------------------------------------------
@dataclass
class FitResult:
    """경사하강법 한 번의 실행 결과."""

    learning_rate: float
    w: float
    b: float
    epochs_run: int
    stop_reason: str
    loss_history: list[float] = field(default_factory=list)

    @property
    def final_loss(self) -> float:
        return self.loss_history[-1] if self.loss_history else float("nan")

    @property
    def initial_loss(self) -> float:
        return self.loss_history[0] if self.loss_history else float("nan")

    @property
    def converged(self) -> bool:
        return self.stop_reason == STOP_CONVERGED

    @property
    def diverged(self) -> bool:
        return self.stop_reason == STOP_DIVERGED


# ---------------------------------------------------------------------------
# 학습
# ---------------------------------------------------------------------------
def fit_linear_regression(
    xs: Sequence[float],
    ys: Sequence[float],
    learning_rate: float = 0.01,
    epochs: int = 1000,
    init_w: float = 0.0,
    init_b: float = 0.0,
    tolerance: float = 1e-8,
    raise_on_divergence: bool = True,
) -> FitResult:
    """배치 경사하강법으로 w, b를 학습한다.

    Args:
        xs, ys: 같은 길이의 학습 데이터.
        learning_rate: 한 스텝에서 기울기를 곱해 빼는 크기. 반드시 0보다 커야 한다.
        epochs: 최대 갱신 횟수.
        init_w, init_b: 시작 파라미터.
        tolerance: 기울기 노름이 이 값 이하가 되면 수렴으로 보고 멈춘다.
        raise_on_divergence: True면 발산 시 GradientDescentError를 던지고,
            False면 stop_reason="diverged" 결과를 돌려준다(학습률 비교 실험용).

    Returns:
        FitResult: 학습된 파라미터와 손실 이력.

    Raises:
        GradientDescentError: 입력이 잘못되었거나, 발산했는데 raise_on_divergence=True일 때.
    """
    x_list, y_list = _check_dataset(xs, ys)
    lr = _check_positive_finite(learning_rate, "learning_rate")
    if not isinstance(epochs, int) or isinstance(epochs, bool):
        raise GradientDescentError("epochs는 정수여야 합니다")
    if epochs < 1:
        raise GradientDescentError("epochs는 1 이상이어야 합니다")
    if not isinstance(tolerance, (int, float)) or isinstance(tolerance, bool):
        raise GradientDescentError("tolerance는 실수여야 합니다")
    if not math.isfinite(tolerance) or tolerance < 0:
        raise GradientDescentError("tolerance는 0 이상의 유한한 값이어야 합니다")

    w = _check_finite_float(init_w, "init_w")
    b = _check_finite_float(init_b, "init_b")
    loss_history = [mean_squared_error(x_list, y_list, w, b)]
    stop_reason = STOP_MAX_EPOCHS
    epochs_run = 0

    for epoch in range(1, epochs + 1):
        dw, db = gradients(x_list, y_list, w, b)
        w -= lr * dw
        b -= lr * db
        epochs_run = epoch

        if not (math.isfinite(w) and math.isfinite(b)) or abs(w) > DIVERGENCE_THRESHOLD or abs(b) > DIVERGENCE_THRESHOLD:
            stop_reason = STOP_DIVERGED
            loss_history.append(float("inf"))
            break

        loss = mean_squared_error(x_list, y_list, w, b)
        if not math.isfinite(loss):
            stop_reason = STOP_DIVERGED
            loss_history.append(float("inf"))
            break
        loss_history.append(loss)

        if math.hypot(dw, db) <= tolerance:
            stop_reason = STOP_CONVERGED
            break

    result = FitResult(
        learning_rate=lr,
        w=w,
        b=b,
        epochs_run=epochs_run,
        stop_reason=stop_reason,
        loss_history=loss_history,
    )

    if result.diverged and raise_on_divergence:
        raise GradientDescentError(
            f"학습률 {lr:g}에서 발산했습니다 ({epochs_run}번째 갱신 후 |w|={abs(w):.3g}, |b|={abs(b):.3g}). "
            "학습률을 더 작게 잡으세요."
        )
    return result


def compare_learning_rates(
    xs: Sequence[float],
    ys: Sequence[float],
    learning_rates: Sequence[float],
    epochs: int = 1000,
    tolerance: float = 1e-8,
) -> list[FitResult]:
    """여러 학습률로 같은 데이터를 학습해 결과를 순서대로 돌려준다.

    발산한 학습률도 예외 없이 stop_reason="diverged"로 기록된다.
    """
    x_list, y_list = _check_dataset(xs, ys)
    rates = _to_float_list(learning_rates, "learning_rates")
    results = []
    for rate in rates:
        results.append(
            fit_linear_regression(
                x_list,
                y_list,
                learning_rate=rate,
                epochs=epochs,
                tolerance=tolerance,
                raise_on_divergence=False,
            )
        )
    return results


def format_comparison_table(results: Sequence[FitResult]) -> str:
    """학습률 비교 결과를 고정폭 텍스트 표로 만든다."""
    header = f"{'learning_rate':>13} | {'status':<11} | {'epochs':>6} | {'final_mse':>12} | {'w':>8} | {'b':>8}"
    lines = [header, "-" * len(header)]
    for r in results:
        loss = "inf" if not math.isfinite(r.final_loss) else f"{r.final_loss:.6f}"
        lines.append(
            f"{r.learning_rate:>13g} | {r.stop_reason:<11} | {r.epochs_run:>6d} | {loss:>12} | "
            f"{r.w:>8.4f} | {r.b:>8.4f}"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 실습용 데이터
# ---------------------------------------------------------------------------
def make_synthetic_dataset(
    n: int = 40,
    true_w: float = 3.0,
    true_b: float = -2.0,
    noise: float = 0.0,
    seed: int = 0,
    x_min: float = -3.0,
    x_max: float = 3.0,
) -> tuple[list[float], list[float]]:
    """y = true_w * x + true_b (+ 잡음) 형태의 재현 가능한 합성 데이터."""
    if n < 1:
        raise GradientDescentError("n은 1 이상이어야 합니다")
    if noise < 0 or not math.isfinite(noise):
        raise GradientDescentError("noise는 0 이상의 유한한 값이어야 합니다")
    rng = random.Random(seed)
    xs = [rng.uniform(x_min, x_max) for _ in range(n)]
    ys = [true_w * x + true_b + (rng.gauss(0.0, noise) if noise > 0 else 0.0) for x in xs]
    return xs, ys


def main() -> None:
    xs, ys = make_synthetic_dataset(n=40, true_w=3.0, true_b=-2.0, noise=0.5, seed=42)
    rates = [0.001, 0.01, 0.05, 0.1, 0.3, 1.0]
    results = compare_learning_rates(xs, ys, rates, epochs=2000, tolerance=1e-8)
    print("합성 데이터: y = 3x - 2 + N(0, 0.5), n=40, epochs=2000, 시작값 w=b=0")
    print(format_comparison_table(results))


if __name__ == "__main__":
    main()
