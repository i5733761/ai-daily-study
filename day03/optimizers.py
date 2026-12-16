"""Day 03 - SGD(스케줄러 연동), Adam+L2, AdamW(decoupled weight decay)를 직접 구현한다.

Day 02의 Adam은 기울기 g로 m, v를 갱신하고 m_hat / sqrt(v_hat) 방향으로
-learning_rate만큼 움직였다. Day 03은 여기에 두 가지를 더한다.

1) 학습률 스케줄러 연동
   optimizer에 lr_schedule(schedulers.LRScheduler)을 넘기면 t번째 스텝에서
   lr_schedule.lr_at(t)를 학습률로 쓴다. 넘기지 않으면 learning_rate 고정.

2) 가중치 감쇠(weight decay) 두 가지 방식
   Adam+L2 (coupled):   g_eff = g + wd * w 로 기울기를 바꿔서 Adam을 그대로 적용
                        m <- b1*m + (1-b1)*g_eff,  v <- b2*v + (1-b2)*g_eff^2
                        w <- w - lr * m_hat / (sqrt(v_hat) + eps)
   AdamW (decoupled):   Adam 갱신과 별개로 파라미터를 직접 줄인다
                        w <- w - lr * m_hat / (sqrt(v_hat) + eps) - lr * wd * w

   (g는 현재 파라미터 w에서 계산한 손실의 기울기, wd는 weight_decay)

Adam+L2는 감쇠 성분이 기울기 안에 섞여 들어가 sqrt(v_hat)로 나뉘므로
기울기 크기(곡률)에 따라 실제 감쇠 정도가 달라진다. AdamW는 감쇠가
적응형 나눗셈을 거치지 않아 기울기 크기와 무관하게 같은 비율로 줄어든다.

NumPy를 쓰지 않는 이유는 Day 01·02와 같다. 실험 규모(2차원)에서는
표준 라이브러리만으로 충분히 빠르고, 식이 코드에 그대로 보인다.

실행 예:
    python3 day03/optimizers.py
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Callable, Iterable, Sequence

DIVERGENCE_THRESHOLD = 1e12

STOP_CONVERGED = "converged"
STOP_MAX_STEPS = "max_steps"
STOP_DIVERGED = "diverged"


class OptimizerError(ValueError):
    """인자가 잘못되었거나 학습이 발산했을 때 발생한다."""


# ---------------------------------------------------------------------------
# 입력 검증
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


def _check_positive(value: object, name: str) -> float:
    try:
        result = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise OptimizerError(f"{name}은(는) 실수여야 합니다") from exc
    if not math.isfinite(result) or result <= 0:
        raise OptimizerError(f"{name}은(는) 0보다 큰 유한한 값이어야 합니다 (받은 값: {value})")
    return result


def _check_non_negative(value: object, name: str) -> float:
    try:
        result = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise OptimizerError(f"{name}은(는) 실수여야 합니다") from exc
    if not math.isfinite(result) or result < 0:
        raise OptimizerError(f"{name}은(는) 0 이상의 유한한 값이어야 합니다 (받은 값: {value})")
    return result


def _check_beta(value: object, name: str) -> float:
    try:
        result = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise OptimizerError(f"{name}은(는) 실수여야 합니다") from exc
    if not (0.0 <= result < 1.0):
        raise OptimizerError(f"{name}은(는) 0 이상 1 미만이어야 합니다 (받은 값: {value})")
    return result


# ---------------------------------------------------------------------------
# 손실 함수: 축마다 곡률이 다른 2차 함수 (+ 선택적 기울기 잡음)
# ---------------------------------------------------------------------------
def quadratic_loss(
    weights: Sequence[float],
    curvature: Sequence[float] = (1.0, 1.0),
    center: Sequence[float] = (0.0, 0.0),
) -> float:
    """f(w) = 0.5 * sum(k_i * (w_i - c_i)^2)."""
    w = _check_vector(weights, "weights")
    k = _check_vector(curvature, "curvature", dim=len(w))
    c = _check_vector(center, "center", dim=len(w))
    return 0.5 * sum(ki * (wi - ci) ** 2 for wi, ki, ci in zip(w, k, c))


def quadratic_gradient(
    weights: Sequence[float],
    curvature: Sequence[float] = (1.0, 1.0),
    center: Sequence[float] = (0.0, 0.0),
) -> list[float]:
    """위 손실의 해석적 기울기: df/dw_i = k_i * (w_i - c_i)."""
    w = _check_vector(weights, "weights")
    k = _check_vector(curvature, "curvature", dim=len(w))
    c = _check_vector(center, "center", dim=len(w))
    return [ki * (wi - ci) for wi, ki, ci in zip(w, k, c)]


def make_quadratic_problem(
    curvature: Sequence[float] = (1.0, 1.0),
    center: Sequence[float] = (0.0, 0.0),
) -> tuple[Callable[[Sequence[float]], float], Callable[[Sequence[float]], list[float]]]:
    """(loss, grad) 쌍을 만들어 돌려준다."""
    k = _check_vector(curvature, "curvature")
    c = _check_vector(center, "center", dim=len(k))

    def loss(weights: Sequence[float]) -> float:
        return quadratic_loss(weights, k, c)

    def grad(weights: Sequence[float]) -> list[float]:
        return quadratic_gradient(weights, k, c)

    return loss, grad


def make_noisy_quadratic_problem(
    curvature: Sequence[float] = (1.0, 1.0),
    center: Sequence[float] = (0.0, 0.0),
    noise_std: float = 1.0,
    seed: int = 0,
) -> tuple[Callable[[Sequence[float]], float], Callable[[Sequence[float]], list[float]]]:
    """기울기에 정규분포 잡음 N(0, noise_std^2)을 좌표마다 더한 문제.

    같은 seed로 두 번 만들면 grad를 부르는 순서가 같을 때 똑같은 잡음이 나온다.
    스케줄러끼리 비교할 때 공평하도록, 비교 대상마다 이 함수로 새로 만들어
    같은 잡음 열을 보게 한다.
    """
    loss_fn, grad_fn = make_quadratic_problem(curvature, center)
    sigma = _check_non_negative(noise_std, "noise_std")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise OptimizerError("seed는 정수여야 합니다")
    rng = random.Random(seed)

    def noisy_grad(weights: Sequence[float]) -> list[float]:
        base = grad_fn(weights)
        return [gi + sigma * rng.gauss(0.0, 1.0) for gi in base]

    return loss_fn, noisy_grad


# ---------------------------------------------------------------------------
# 옵티마이저
# ---------------------------------------------------------------------------
class Optimizer:
    """모든 옵티마이저가 공유하는 인터페이스.

    step(grads, weights)가 '이번 스텝에서 파라미터를 얼마나 옮길지'를 벡터로 돌려준다.
    가중치 감쇠(AdamW)처럼 현재 파라미터가 필요한 갱신이 있어서 weights를 함께 받는다.
    lr_schedule을 넘기면 t번째 step에서 lr_schedule.lr_at(t)를 쓴다.
    """

    name = "optimizer"

    def __init__(self, learning_rate: float = 0.1, lr_schedule=None) -> None:
        self.learning_rate = _check_positive(learning_rate, "learning_rate")
        if lr_schedule is not None and not callable(getattr(lr_schedule, "lr_at", None)):
            raise OptimizerError("lr_schedule은 lr_at(step)을 가진 스케줄러여야 합니다")
        self.lr_schedule = lr_schedule
        self._dim: int | None = None
        self.t = 0
        self.last_lr = self.learning_rate

    def _bind(self, grads: Iterable[float], weights: Iterable[float]) -> tuple[list[float], list[float]]:
        g = _check_vector(grads, "grads")
        w = _check_vector(weights, "weights")
        if len(g) != len(w):
            raise OptimizerError(f"grads와 weights의 길이가 같아야 합니다 ({len(g)} != {len(w)})")
        if self._dim is None:
            self._dim = len(g)
            self.reset_state(self._dim)
        elif len(g) != self._dim:
            raise OptimizerError(
                f"{self.name}: 기울기 차원이 바뀌었습니다 ({self._dim} -> {len(g)})"
            )
        return g, w

    def reset_state(self, dim: int) -> None:
        self.t = 0
        self._dim = dim

    def _next_lr(self) -> float:
        """t를 하나 올리고 이번 스텝에 쓸 학습률을 정한다."""
        self.t += 1
        if self.lr_schedule is None:
            lr = self.learning_rate
        else:
            lr = self.lr_schedule.lr_at(self.t)
        self.last_lr = lr
        return lr

    def step(self, grads: Iterable[float], weights: Iterable[float]) -> list[float]:
        raise NotImplementedError

    @property
    def config(self) -> dict[str, object]:
        return {"learning_rate": self.learning_rate}

    def __repr__(self) -> str:  # pragma: no cover - 디버깅용
        return f"{type(self).__name__}({self.config})"


class SGD(Optimizer):
    """기본 경사하강법. 스케줄러 비교 실험에서 사용한다."""

    name = "SGD"

    def step(self, grads: Iterable[float], weights: Iterable[float]) -> list[float]:
        g, _ = self._bind(grads, weights)
        lr = self._next_lr()
        return [-lr * gi for gi in g]


class _AdamBase(Optimizer):
    """Adam의 모멘트 m, v와 편향 보정을 공유하는 기반 클래스."""

    def __init__(
        self,
        learning_rate: float = 0.1,
        weight_decay: float = 0.0,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        lr_schedule=None,
    ) -> None:
        super().__init__(learning_rate, lr_schedule=lr_schedule)
        self.weight_decay = _check_non_negative(weight_decay, "weight_decay")
        self.beta1 = _check_beta(beta1, "beta1")
        self.beta2 = _check_beta(beta2, "beta2")
        self.eps = _check_positive(eps, "eps")
        self._m: list[float] = []
        self._v: list[float] = []

    def reset_state(self, dim: int) -> None:
        super().reset_state(dim)
        self._m = [0.0] * dim
        self._v = [0.0] * dim

    def _adam_update(self, g: list[float], lr: float) -> list[float]:
        """주어진 기울기 g로 Adam의 이동량을 계산한다(self.t는 이미 이번 스텝)."""
        b1, b2 = self.beta1, self.beta2
        self._m = [b1 * m + (1.0 - b1) * gi for m, gi in zip(self._m, g)]
        self._v = [b2 * v + (1.0 - b2) * gi * gi for v, gi in zip(self._v, g)]
        correction1 = 1.0 - b1**self.t
        correction2 = 1.0 - b2**self.t
        return [
            -lr * (m / correction1) / (math.sqrt(v / correction2) + self.eps)
            for m, v in zip(self._m, self._v)
        ]

    @property
    def moments(self) -> tuple[list[float], list[float]]:
        return list(self._m), list(self._v)

    @property
    def config(self) -> dict[str, object]:
        return {
            **super().config,
            "weight_decay": self.weight_decay,
            "beta1": self.beta1,
            "beta2": self.beta2,
            "eps": self.eps,
        }


class AdamL2(_AdamBase):
    """가중치 감쇠를 기울기에 더하는(L2, coupled) Adam.

        g_eff = g + wd * w
        m <- b1*m + (1-b1)*g_eff,  v <- b2*v + (1-b2)*g_eff^2
        w <- w - lr * m_hat / (sqrt(v_hat) + eps)

    감쇠 성분이 sqrt(v_hat)로 나뉘므로 기울기가 큰 좌표에서는 감쇠가
    거의 묻히고, 기울기가 작은 좌표에서는 크게 작용한다. weight_decay=0이면
    Day 02의 Adam과 완전히 같다.
    """

    name = "Adam+L2"

    def step(self, grads: Iterable[float], weights: Iterable[float]) -> list[float]:
        g, w = self._bind(grads, weights)
        lr = self._next_lr()
        g_eff = [gi + self.weight_decay * wi for gi, wi in zip(g, w)]
        return self._adam_update(g_eff, lr)


class AdamW(_AdamBase):
    """가중치 감쇠를 Adam 갱신과 분리한(decoupled) Adam.

        m <- b1*m + (1-b1)*g,  v <- b2*v + (1-b2)*g^2
        w <- w - lr * m_hat / (sqrt(v_hat) + eps) - lr * wd * w

    감쇠가 적응형 나눗셈을 거치지 않으므로 모든 좌표가 스텝마다 같은 비율
    (1 - lr*wd)만큼, 기울기 크기와 무관하게 줄어든다.
    weight_decay=0이면 Adam과 같다.
    """

    name = "AdamW"

    def step(self, grads: Iterable[float], weights: Iterable[float]) -> list[float]:
        g, w = self._bind(grads, weights)
        lr = self._next_lr()
        update = self._adam_update(g, lr)
        return [u - lr * self.weight_decay * wi for u, wi in zip(update, w)]


# ---------------------------------------------------------------------------
# 학습 루프
# ---------------------------------------------------------------------------
@dataclass
class RunResult:
    """한 옵티마이저(+스케줄)의 실행 기록."""

    name: str
    config: dict[str, object]
    steps_run: int
    stop_reason: str
    points: list[list[float]] = field(default_factory=list)
    losses: list[float] = field(default_factory=list)
    lrs: list[float] = field(default_factory=list)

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
    init: Sequence[float] = (0.0, 0.0),
    steps: int = 400,
    name: str | None = None,
    divergence_threshold: float = DIVERGENCE_THRESHOLD,
) -> RunResult:
    """옵티마이저로 steps번 갱신하며 궤적·손실·학습률을 기록한다.

    tolerance로 조기 종료하지 않는다. 스케줄러 실험은 정해진 스텝 수를 끝까지
    돌려야 스케줄의 마지막 구간까지 보기 때문이다. 발산하면 그 시점에 멈춘다.
    """
    w = _check_vector(init, "init")
    if not isinstance(steps, int) or isinstance(steps, bool):
        raise OptimizerError("steps는 정수여야 합니다")
    if steps < 1:
        raise OptimizerError("steps는 1 이상이어야 합니다")
    threshold = _check_positive(divergence_threshold, "divergence_threshold")

    config = dict(optimizer.config)
    if optimizer.lr_schedule is not None:
        config["lr_schedule"] = optimizer.lr_schedule.name

    result = RunResult(
        name=name or optimizer.name,
        config=config,
        steps_run=0,
        stop_reason=STOP_MAX_STEPS,
        points=[list(w)],
        losses=[float(loss_fn(w))],
        lrs=[],
    )

    for step in range(1, steps + 1):
        g = _check_vector(grad_fn(w), "grads", dim=len(w))
        delta = optimizer.step(g, w)
        w = [wi + di for wi, di in zip(w, delta)]
        result.steps_run = step
        result.lrs.append(optimizer.last_lr)

        if any(not math.isfinite(wi) for wi in w) or any(abs(wi) > threshold for wi in w):
            result.stop_reason = STOP_DIVERGED
            result.points.append(list(w))
            result.losses.append(float("inf"))
            break

        loss = float(loss_fn(w))
        result.points.append(list(w))
        result.losses.append(loss)
        if not math.isfinite(loss):
            result.stop_reason = STOP_DIVERGED
            break

    return result


def main() -> None:
    """간단한 2차원 문제에서 Adam+L2와 AdamW를 한 번씩 비교해 본다."""
    curvature, center = (100.0, 1.0), (1.0, 1.0)
    loss_fn, grad_fn = make_quadratic_problem(curvature, center)
    for optimizer in (
        AdamW(learning_rate=0.05, weight_decay=0.0),
        AdamL2(learning_rate=0.05, weight_decay=0.1),
        AdamW(learning_rate=0.05, weight_decay=0.1),
    ):
        result = optimize(optimizer, grad_fn, loss_fn, init=(0.0, 0.0), steps=500)
        w = result.points[-1]
        print(f"{optimizer.name:<8} 최종 w = ({w[0]:+.6f}, {w[1]:+.6f})  손실 = {result.final_loss:.3e}")


if __name__ == "__main__":
    main()
