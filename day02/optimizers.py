"""Day 02 - Momentum, RMSProp, Adam을 직접 구현해 경사하강법의 '진동'을 줄이는 방법을 본다.

Day 01에서는 학습률 하나로만 수렴을 조절했다. 그런데 손실 곡면이 축마다
기울기가 다르면(비등방성), 같은 학습률로는 어떤 축은 느리고 어떤 축은
진동한다. Day 02는 그 진동을 줄이는 세 가지 아이디어를 표준 라이브러리만으로
구현하고, 같은 문제에서 궤적과 손실 곡선을 비교한다.

구현한 갱신식 (g_t는 t번째 스텝의 기울기, lr은 학습률)

    SGD      w <- w - lr * g
    Momentum v <- beta * v - lr * g                    (v는 처음에 0)
             w <- w + v
    RMSProp  s <- beta * s + (1 - beta) * g^2          (s는 처음에 0)
             w <- w - lr * g / (sqrt(s) + eps)
    Adam     m <- beta1 * m + (1 - beta1) * g
             v <- beta2 * v + (1 - beta2) * g^2
             m_hat = m / (1 - beta1^t),  v_hat = v / (1 - beta2^t)
             w <- w - lr * m_hat / (sqrt(v_hat) + eps)

NumPy를 쓰지 않는 이유는 Day 01과 같다. 라이브러리가 대신 해 주는 계산을
한 번은 직접 써 봐야 식이 손에 붙는다. 실험 규모(2차원)에서는 속도도 문제 없다.

실행 예:
    python3 day02/optimizers.py
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Iterable, Sequence

DIVERGENCE_THRESHOLD = 1e12

STOP_CONVERGED = "converged"
STOP_MAX_STEPS = "max_steps"
STOP_DIVERGED = "diverged"


class OptimizerError(ValueError):
    """인자가 잘못되었거나 학습이 발산했을 때 발생한다."""


# ---------------------------------------------------------------------------
# 입력 검증 (Day 01과 같은 규칙을 벡터로 확장)
# ---------------------------------------------------------------------------
def _check_vector(values: Iterable[float], name: str, dim: int | None = None) -> list[float]:
    try:
        result = [float(v) for v in values]
    except (TypeError, ValueError) as exc:
        raise OptimizerError(f"{name}에는 실수만 들어갈 수 있습니다") from exc
    if not result:
        raise OptimizerError(f"{name}이(가) 비어 있습니다")
    if dim is not None and len(result) != dim:
        raise OptimizerError(f"{name}의 길이가 {dim}이어야 합니다 (받은 길이: {len(result)})")
    for v in result:
        if not math.isfinite(v):
            raise OptimizerError(f"{name}에는 유한한 실수만 들어갈 수 있습니다")
    return result


def _check_positive(value: float, name: str) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise OptimizerError(f"{name}은(는) 실수여야 합니다") from exc
    if not math.isfinite(value) or value <= 0:
        raise OptimizerError(f"{name}은(는) 0보다 큰 유한한 값이어야 합니다 (받은 값: {value})")
    return value


def _check_beta(value: float, name: str) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise OptimizerError(f"{name}은(는) 실수여야 합니다") from exc
    if not (0.0 <= value < 1.0):
        raise OptimizerError(f"{name}은(는) 0 이상 1 미만이어야 합니다 (받은 값: {value})")
    return value


# ---------------------------------------------------------------------------
# 손실 함수: 축마다 곡률이 다른 2차 함수
# ---------------------------------------------------------------------------
def quadratic_loss(
    weights: Sequence[float],
    curvature: Sequence[float] = (1.0, 25.0),
    center: Sequence[float] = (0.0, 0.0),
) -> float:
    """f(w) = 0.5 * sum(k_i * (w_i - c_i)^2).

    곡률 k가 축마다 다르면 등고선이 타원이 된다. k가 큰 축은 조금만 움직여도
    손실이 확 커지므로, 작은 쪽 축에 맞춘 학습률로는 큰 쪽 축에서 진동한다.
    """
    w = _check_vector(weights, "weights")
    k = _check_vector(curvature, "curvature", dim=len(w))
    c = _check_vector(center, "center", dim=len(w))
    return 0.5 * sum(ki * (wi - ci) ** 2 for wi, ki, ci in zip(w, k, c))


def quadratic_gradient(
    weights: Sequence[float],
    curvature: Sequence[float] = (1.0, 25.0),
    center: Sequence[float] = (0.0, 0.0),
) -> list[float]:
    """위 손실의 해석적 기울기: df/dw_i = k_i * (w_i - c_i)."""
    w = _check_vector(weights, "weights")
    k = _check_vector(curvature, "curvature", dim=len(w))
    c = _check_vector(center, "center", dim=len(w))
    return [ki * (wi - ci) for wi, ki, ci in zip(w, k, c)]


def make_quadratic_problem(
    curvature: Sequence[float] = (1.0, 25.0),
    center: Sequence[float] = (0.0, 0.0),
) -> tuple[Callable[[Sequence[float]], float], Callable[[Sequence[float]], list[float]]]:
    """(loss, grad) 쌍을 만들어 돌려준다. 실험 스크립트에서 쓰기 편하게 묶은 것."""
    k = _check_vector(curvature, "curvature")
    c = _check_vector(center, "center", dim=len(k))

    def loss(weights: Sequence[float]) -> float:
        return quadratic_loss(weights, k, c)

    def grad(weights: Sequence[float]) -> list[float]:
        return quadratic_gradient(weights, k, c)

    return loss, grad


# ---------------------------------------------------------------------------
# 옵티마이저
# ---------------------------------------------------------------------------
class Optimizer:
    """모든 옵티마이저가 공유하는 최소 인터페이스.

    step()은 '이번 스텝에서 파라미터를 얼마나 옮길지'를 벡터로 돌려준다.
    상태(모멘텀, 제곱 기울기 평균 등)는 객체 안에 남는다.
    """

    name = "optimizer"

    def __init__(self, learning_rate: float = 0.1) -> None:
        self.learning_rate = _check_positive(learning_rate, "learning_rate")
        self._dim: int | None = None
        self.t = 0

    def _bind(self, grads: list[float]) -> list[float]:
        """첫 호출에서 벡터 차원을 정하고, 이후 차원이 바뀌면 막는다."""
        if self._dim is None:
            self._dim = len(grads)
            self.reset_state(self._dim)
        elif len(grads) != self._dim:
            raise OptimizerError(
                f"{self.name}: 기울기 차원이 바뀌었습니다 ({self._dim} -> {len(grads)})"
            )
        return grads

    def reset_state(self, dim: int) -> None:
        self.t = 0

    def step(self, grads: Iterable[float]) -> list[float]:
        raise NotImplementedError

    @property
    def config(self) -> dict[str, float]:
        return {"learning_rate": self.learning_rate}

    def __repr__(self) -> str:  # pragma: no cover - 디버깅용
        args = ", ".join(f"{k}={v:g}" for k, v in self.config.items())
        return f"{type(self).__name__}({args})"


class SGD(Optimizer):
    """가장 기본형. 기울기 방향으로 학습률만큼 그대로 내려간다."""

    name = "SGD"

    def step(self, grads: Iterable[float]) -> list[float]:
        g = self._bind(_check_vector(grads, "grads"))
        self.t += 1
        return [-self.learning_rate * gi for gi in g]


class Momentum(Optimizer):
    """이전 이동 방향을 beta만큼 기억해 관성처럼 더한다.

    진동하는 축은 부호가 번갈아 바뀌므로 서로 상쇄되고, 일정한 방향으로
    움직이는 축은 속도가 누적되어 빨라진다.
    """

    name = "Momentum"

    def __init__(self, learning_rate: float = 0.1, beta: float = 0.9) -> None:
        super().__init__(learning_rate)
        self.beta = _check_beta(beta, "beta")
        self._velocity: list[float] = []

    def reset_state(self, dim: int) -> None:
        super().reset_state(dim)
        self._velocity = [0.0] * dim

    def step(self, grads: Iterable[float]) -> list[float]:
        g = self._bind(_check_vector(grads, "grads"))
        self.t += 1
        lr = self.learning_rate
        self._velocity = [self.beta * v - lr * gi for v, gi in zip(self._velocity, g)]
        return list(self._velocity)

    @property
    def velocity(self) -> list[float]:
        return list(self._velocity)

    @property
    def config(self) -> dict[str, float]:
        return {**super().config, "beta": self.beta}


class RMSProp(Optimizer):
    """최근 기울기의 제곱 평균으로 축마다 보폭을 따로 조절한다.

    기울기가 큰 축은 sqrt(s)가 커져 보폭이 줄고, 작은 축은 상대적으로 커진다.
    그래서 '축마다 다른 곡률' 문제에서 진동이 눈에 띄게 줄어든다.
    """

    name = "RMSProp"

    def __init__(self, learning_rate: float = 0.01, beta: float = 0.9, eps: float = 1e-8) -> None:
        super().__init__(learning_rate)
        self.beta = _check_beta(beta, "beta")
        self.eps = _check_positive(eps, "eps")
        self._square_avg: list[float] = []

    def reset_state(self, dim: int) -> None:
        super().reset_state(dim)
        self._square_avg = [0.0] * dim

    def step(self, grads: Iterable[float]) -> list[float]:
        g = self._bind(_check_vector(grads, "grads"))
        self.t += 1
        lr, beta, eps = self.learning_rate, self.beta, self.eps
        self._square_avg = [
            beta * s + (1.0 - beta) * gi * gi for s, gi in zip(self._square_avg, g)
        ]
        return [-lr * gi / (math.sqrt(s) + eps) for gi, s in zip(g, self._square_avg)]

    @property
    def square_average(self) -> list[float]:
        return list(self._square_avg)

    @property
    def config(self) -> dict[str, float]:
        return {**super().config, "beta": self.beta, "eps": self.eps}


class Adam(Optimizer):
    """Momentum(방향 기억)과 RMSProp(축별 보폭)을 합친 것.

    m, v를 0에서 시작하면 초반 스텝에서 0 쪽으로 치우친 추정이 나오므로
    1 - beta^t로 나눠 보정한다(bias correction). 이 보정 덕분에 첫 스텝의
    보폭은 기울기 크기와 거의 무관하게 learning_rate에 가까워진다.
    """

    name = "Adam"

    def __init__(
        self,
        learning_rate: float = 0.1,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ) -> None:
        super().__init__(learning_rate)
        self.beta1 = _check_beta(beta1, "beta1")
        self.beta2 = _check_beta(beta2, "beta2")
        self.eps = _check_positive(eps, "eps")
        self._m: list[float] = []
        self._v: list[float] = []

    def reset_state(self, dim: int) -> None:
        super().reset_state(dim)
        self._m = [0.0] * dim
        self._v = [0.0] * dim

    def step(self, grads: Iterable[float]) -> list[float]:
        g = self._bind(_check_vector(grads, "grads"))
        self.t += 1
        lr, b1, b2, eps = self.learning_rate, self.beta1, self.beta2, self.eps
        self._m = [b1 * m + (1.0 - b1) * gi for m, gi in zip(self._m, g)]
        self._v = [b2 * v + (1.0 - b2) * gi * gi for v, gi in zip(self._v, g)]

        correction1 = 1.0 - b1 ** self.t
        correction2 = 1.0 - b2 ** self.t
        update = []
        for m, v in zip(self._m, self._v):
            m_hat = m / correction1
            v_hat = v / correction2
            update.append(-lr * m_hat / (math.sqrt(v_hat) + eps))
        return update

    @property
    def moments(self) -> tuple[list[float], list[float]]:
        return list(self._m), list(self._v)

    @property
    def config(self) -> dict[str, float]:
        return {**super().config, "beta1": self.beta1, "beta2": self.beta2, "eps": self.eps}


# ---------------------------------------------------------------------------
# 학습 루프
# ---------------------------------------------------------------------------
@dataclass
class RunResult:
    """한 옵티마이저의 실행 기록."""

    name: str
    config: dict[str, float]
    steps_run: int
    stop_reason: str
    points: list[list[float]] = field(default_factory=list)
    losses: list[float] = field(default_factory=list)
    grad_norms: list[float] = field(default_factory=list)

    @property
    def initial_loss(self) -> float:
        return self.losses[0] if self.losses else float("nan")

    @property
    def final_loss(self) -> float:
        return self.losses[-1] if self.losses else float("nan")

    @property
    def converged(self) -> bool:
        return self.stop_reason == STOP_CONVERGED


def optimize(
    optimizer: Optimizer,
    grad_fn: Callable[[Sequence[float]], list[float]],
    loss_fn: Callable[[Sequence[float]], float],
    init: Sequence[float] = (8.0, 8.0),
    steps: int = 200,
    tolerance: float = 1e-8,
    raise_on_divergence: bool = False,
) -> RunResult:
    """옵티마이저로 steps번(또는 수렴할 때까지) 갱신하며 궤적과 손실을 기록한다.

    Args:
        optimizer: SGD, Momentum, RMSProp, Adam 중 하나(또는 같은 인터페이스).
        grad_fn: 파라미터 벡터를 받아 기울기 벡터를 돌려주는 함수.
        loss_fn: 파라미터 벡터를 받아 손실을 돌려주는 함수.
        init: 시작 파라미터.
        steps: 최대 갱신 횟수(1 이상).
        tolerance: 기울기 노름이 이 값 이하면 수렴으로 본다(0이면 끄기).
        raise_on_divergence: True면 발산 시 예외를 던진다.
    """
    w = _check_vector(init, "init")
    if not isinstance(steps, int) or isinstance(steps, bool):
        raise OptimizerError("steps는 정수여야 합니다")
    if steps < 1:
        raise OptimizerError("steps는 1 이상이어야 합니다")
    if not isinstance(tolerance, (int, float)) or isinstance(tolerance, bool):
        raise OptimizerError("tolerance는 실수여야 합니다")
    if not math.isfinite(tolerance) or tolerance < 0:
        raise OptimizerError("tolerance는 0 이상의 유한한 값이어야 합니다")

    result = RunResult(
        name=optimizer.name,
        config=optimizer.config,
        steps_run=0,
        stop_reason=STOP_MAX_STEPS,
        points=[list(w)],
        losses=[float(loss_fn(w))],
        grad_norms=[],
    )

    for step in range(1, steps + 1):
        g = _check_vector(grad_fn(w), "grads", dim=len(w))
        norm = math.sqrt(sum(gi * gi for gi in g))
        result.grad_norms.append(norm)

        delta = optimizer.step(g)
        w = [wi + di for wi, di in zip(w, delta)]
        result.steps_run = step

        if any(not math.isfinite(wi) for wi in w) or any(abs(wi) > DIVERGENCE_THRESHOLD for wi in w):
            result.stop_reason = STOP_DIVERGED
            result.points.append(list(w))
            result.losses.append(float("inf"))
            if raise_on_divergence:
                raise OptimizerError(f"{optimizer.name}이(가) {step}스텝에서 발산했습니다")
            break

        loss = float(loss_fn(w))
        result.points.append(list(w))
        result.losses.append(loss)
        if not math.isfinite(loss):
            result.stop_reason = STOP_DIVERGED
            if raise_on_divergence:
                raise OptimizerError(f"{optimizer.name}이(가) {step}스텝에서 손실이 무한대가 되었습니다")
            break

        if tolerance > 0 and norm <= tolerance:
            result.stop_reason = STOP_CONVERGED
            break

    return result


def steps_to_reach(result: RunResult, target_loss: float) -> int | None:
    """손실이 target_loss 이하가 된 첫 스텝. 끝까지 못 내려가면 None."""
    for step, loss in enumerate(result.losses):
        if math.isfinite(loss) and loss <= target_loss:
            return step
    return None


def format_comparison_table(results: Sequence[RunResult], target_loss: float = 1e-6) -> str:
    """실행 결과를 고정폭 표로 만든다. 걸린 스텝과 최종 손실을 같이 보여 준다."""
    header = (
        f"{'optimizer':<10} | {'lr':>7} | {'steps':>5} | {'loss':>11} | "
        f"{'to ' + format(target_loss, '.0e'):>8} | {'stop':<9}"
    )
    lines = [header, "-" * len(header)]
    for r in results:
        reached = steps_to_reach(r, target_loss)
        loss_text = f"{r.final_loss:.3e}" if math.isfinite(r.final_loss) else "inf"
        lines.append(
            f"{r.name:<10} | {r.config['learning_rate']:>7g} | {r.steps_run:>5d} | "
            f"{loss_text:>11} | {('-' if reached is None else reached):>8} | {r.stop_reason:<9}"
        )
    return "\n".join(lines)


DEFAULT_CURVATURE = (1.0, 100.0)
DEFAULT_START = (10.0, 2.0)
DEFAULT_STEPS = 500
DEFAULT_TARGET_LOSS = 1e-6


def default_optimizers() -> list[Optimizer]:
    """실험에서 쓰는 기본 조합과 학습률.

    네 알고리즘은 보폭을 정하는 방식이 서로 달라서 같은 학습률을 쓰면 비교가
    되지 않는다. 그래서 experiment.py의 탐색(sweep)으로 각자 300스텝 안에서
    목표 손실에 가장 빨리 닿고 마지막까지 안정적인 학습률을 하나씩 골라 두었다.
        SGD 0.019 / Momentum 0.003 / RMSProp 0.03 / Adam 0.3
    (후보 전체 표는 experiment.py를 실행하면 다시 나온다.)
    """
    return [
        SGD(learning_rate=0.019),
        Momentum(learning_rate=0.003, beta=0.9),
        RMSProp(learning_rate=0.03, beta=0.9),
        Adam(learning_rate=0.3),
    ]


def main() -> None:
    loss_fn, grad_fn = make_quadratic_problem(curvature=DEFAULT_CURVATURE)
    results = [
        optimize(opt, grad_fn, loss_fn, init=DEFAULT_START, steps=DEFAULT_STEPS, tolerance=0.0)
        for opt in default_optimizers()
    ]
    print(
        f"문제: f(x, y) = 0.5 * (x^2 + {DEFAULT_CURVATURE[1]:g} * y^2)"
        f",  시작점 {DEFAULT_START},  {DEFAULT_STEPS}스텝,  목표 손실 {DEFAULT_TARGET_LOSS:.0e}"
    )
    print(format_comparison_table(results, target_loss=DEFAULT_TARGET_LOSS))
    print()
    for r in results:
        loss_text = f"{r.final_loss:.3e}" if math.isfinite(r.final_loss) else "inf"
        print(
            f"{r.name:<10} 최종 위치 ({r.points[-1][0]:+.8f}, {r.points[-1][1]:+.8f})  손실 {loss_text}"
        )


if __name__ == "__main__":
    main()
