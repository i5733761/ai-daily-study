"""Day 03 - 학습률 스케줄러: ConstantLR, StepLR, CosineAnnealingLR, WarmupCosineLR.

Day 02에서 Adam·RMSProp은 보폭이 학습률 근처로 고정되어 최적점 근처에서도
손실이 잘 내려가지 않는다는 것을 확인했다(그래서 실전에서는 학습률을 줄여 간다).
Day 03은 학습률을 스텝마다 어떻게 바꿀지 정하는 스케줄러를 표준 라이브러리만으로
구현한다.

규약
    lr_at(step)의 step은 1부터 시작하는 '업데이트 번호'다.
    즉 lr_at(1)은 첫 번째 파라미터 갱신에 쓸 학습률이다.

      ConstantLR       모든 step에서 base_lr
      StepLR           step_size번마다 gamma배 (1..step_size는 base_lr)
      CosineAnnealingLR 1번째 업데이트(progress 0)에서 base_lr,
                       t_max+1번째 업데이트(progress 1)부터 eta_min에 고정
      WarmupCosineLR   warmup_steps 동안 base_lr * step / warmup_steps로 선형 증가,
                       그 뒤 total_steps까지 cosine으로 min_lr까지 감소, 이후 min_lr 고정

스케줄러는 lr_at(step)만 보면 되는 순수 함수에 가깝게 두었다.
같은 (step)에 대해 몇 번을 물어도 같은 값을 돌려주고, 내부 상태는
step()으로 차례로 부를 때만 바뀐다.

실행 예:
    python3 day03/schedulers.py
"""

from __future__ import annotations

import math


class SchedulerError(ValueError):
    """스케줄러 인자가 잘못되었을 때 발생한다."""


# ---------------------------------------------------------------------------
# 입력 검증
# ---------------------------------------------------------------------------
def _check_int_at_least(value: object, name: str, minimum: int) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise SchedulerError(f"{name}은(는) 정수여야 합니다 (받은 값: {value!r})")
    if value < minimum:
        raise SchedulerError(f"{name}은(는) {minimum} 이상이어야 합니다 (받은 값: {value})")
    return value


def _check_positive(value: object, name: str) -> float:
    try:
        result = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise SchedulerError(f"{name}은(는) 실수여야 합니다") from exc
    if not math.isfinite(result) or result <= 0:
        raise SchedulerError(f"{name}은(는) 0보다 큰 유한한 값이어야 합니다 (받은 값: {value})")
    return result


def _check_non_negative(value: object, name: str) -> float:
    try:
        result = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise SchedulerError(f"{name}은(는) 실수여야 합니다") from exc
    if not math.isfinite(result) or result < 0:
        raise SchedulerError(f"{name}은(는) 0 이상의 유한한 값이어야 합니다 (받은 값: {value})")
    return result


def _check_step(step: object) -> int:
    return _check_int_at_least(step, "step", 1)


# ---------------------------------------------------------------------------
# 스케줄러
# ---------------------------------------------------------------------------
class LRScheduler:
    """모든 학습률 스케줄러가 공유하는 인터페이스."""

    name = "scheduler"

    def __init__(self, base_lr: float) -> None:
        self.base_lr = _check_positive(base_lr, "base_lr")
        self._step = 0

    def lr_at(self, step: int) -> float:
        """step번째 업데이트(1부터 시작)에 쓸 학습률. 상태를 바꾸지 않는다."""
        raise NotImplementedError

    def __call__(self, step: int) -> float:
        return self.lr_at(step)

    def step(self) -> float:
        """다음 업데이트의 학습률을 돌려주고 내부 카운터를 하나 올린다."""
        self._step += 1
        return self.lr_at(self._step)

    def reset(self) -> None:
        self._step = 0

    @property
    def current_step(self) -> int:
        return self._step

    def schedule(self, steps: int) -> list[float]:
        """1..steps 업데이트에 쓸 학습률 목록."""
        steps = _check_int_at_least(steps, "steps", 1)
        return [self.lr_at(t) for t in range(1, steps + 1)]

    @property
    def config(self) -> dict[str, float]:
        return {"base_lr": self.base_lr}

    def __repr__(self) -> str:  # pragma: no cover - 디버깅용
        args = ", ".join(f"{k}={v:g}" for k, v in self.config.items())
        return f"{type(self).__name__}({args})"


class ConstantLR(LRScheduler):
    """학습률을 바꾸지 않는다. Day 02까지 쓴 방식이라 비교의 기준이 된다."""

    name = "Constant"

    def lr_at(self, step: int) -> float:
        _check_step(step)
        return self.base_lr


class StepLR(LRScheduler):
    """step_size번마다 학습률을 gamma배로 떨어뜨린다(계단식 감쇠).

    1..step_size번째 업데이트는 base_lr,
    step_size+1..2*step_size번째는 base_lr*gamma, 이런 식이다.
    """

    name = "StepLR"

    def __init__(self, base_lr: float, step_size: int = 100, gamma: float = 0.5) -> None:
        super().__init__(base_lr)
        self.step_size = _check_int_at_least(step_size, "step_size", 1)
        gamma_value = float(gamma)
        if not math.isfinite(gamma_value) or not (0.0 < gamma_value <= 1.0):
            raise SchedulerError(f"gamma는 0보다 크고 1 이하여야 합니다 (받은 값: {gamma})")
        self.gamma = gamma_value

    def lr_at(self, step: int) -> float:
        _check_step(step)
        drops = (step - 1) // self.step_size
        return self.base_lr * (self.gamma**drops)

    @property
    def config(self) -> dict[str, float]:
        return {**super().config, "step_size": self.step_size, "gamma": self.gamma}


class CosineAnnealingLR(LRScheduler):
    """코사인 곡선을 따라 eta_min까지 완만하게 줄인다.

    progress = min(step - 1, t_max) / t_max 로 두고

        lr = eta_min + 0.5 * (base_lr - eta_min) * (1 + cos(pi * progress))

    1번째 업데이트가 progress 0(base_lr)이고, t_max+1번째 업데이트에서
    progress 1(eta_min)에 닿는다. 그 뒤로는 eta_min에 머문다.
    """

    name = "CosineAnnealingLR"

    def __init__(self, base_lr: float, t_max: int, eta_min: float = 0.0) -> None:
        super().__init__(base_lr)
        self.t_max = _check_int_at_least(t_max, "t_max", 1)
        eta = _check_non_negative(eta_min, "eta_min")
        if eta > self.base_lr:
            raise SchedulerError(f"eta_min은 base_lr 이하여야 합니다 (받은 값: {eta_min})")
        self.eta_min = eta

    def lr_at(self, step: int) -> float:
        _check_step(step)
        progress = min(step - 1, self.t_max) / self.t_max
        return self.eta_min + 0.5 * (self.base_lr - self.eta_min) * (1.0 + math.cos(math.pi * progress))

    @property
    def config(self) -> dict[str, float]:
        return {**super().config, "t_max": self.t_max, "eta_min": self.eta_min}


class WarmupCosineLR(LRScheduler):
    """처음 warmup_steps 동안 학습률을 0에서 base_lr까지 선형으로 올린 뒤
    CosineAnnealingLR처럼 total_steps까지 min_lr로 줄인다.

        step <= warmup_steps:  lr = base_lr * step / warmup_steps
        그 뒤:                 progress = clamp((step - warmup_steps) / (total_steps - warmup_steps), 0, 1)
                              lr = min_lr + 0.5 * (base_lr - min_lr) * (1 + cos(pi * progress))

    warmup_steps=0이면 warmup 없이 total_steps 동안 cosine으로 줄인다
    (progress 0의 base_lr은 0번째 업데이트에 해당하고, 1번째 업데이트는 이미 조금 줄어 있다).
    """

    name = "WarmupCosineLR"

    def __init__(
        self,
        base_lr: float,
        warmup_steps: int,
        total_steps: int,
        min_lr: float = 0.0,
    ) -> None:
        super().__init__(base_lr)
        self.warmup_steps = _check_int_at_least(warmup_steps, "warmup_steps", 0)
        self.total_steps = _check_int_at_least(total_steps, "total_steps", 1)
        if self.total_steps <= self.warmup_steps:
            raise SchedulerError(
                f"total_steps는 warmup_steps보다 커야 합니다 (total_steps={total_steps}, warmup_steps={warmup_steps})"
            )
        minimum = _check_non_negative(min_lr, "min_lr")
        if minimum > self.base_lr:
            raise SchedulerError(f"min_lr은 base_lr 이하여야 합니다 (받은 값: {min_lr})")
        self.min_lr = minimum

    def lr_at(self, step: int) -> float:
        _check_step(step)
        if self.warmup_steps > 0 and step <= self.warmup_steps:
            return self.base_lr * step / self.warmup_steps
        decay_steps = self.total_steps - self.warmup_steps
        progress = (step - self.warmup_steps) / decay_steps
        progress = min(max(progress, 0.0), 1.0)
        return self.min_lr + 0.5 * (self.base_lr - self.min_lr) * (1.0 + math.cos(math.pi * progress))

    @property
    def config(self) -> dict[str, float]:
        return {
            **super().config,
            "warmup_steps": self.warmup_steps,
            "total_steps": self.total_steps,
            "min_lr": self.min_lr,
        }


def main() -> None:
    steps = 10
    schedules = [
        ConstantLR(0.1),
        StepLR(0.1, step_size=4, gamma=0.5),
        CosineAnnealingLR(0.1, t_max=steps),
        WarmupCosineLR(0.1, warmup_steps=3, total_steps=steps),
    ]
    print(f"{'step':>4} | " + " | ".join(f"{s.name:>16}" for s in schedules))
    print("-" * (7 + 19 * len(schedules)))
    for t in range(1, steps + 1):
        row = " | ".join(f"{s.lr_at(t):>16.6f}" for s in schedules)
        print(f"{t:>4} | {row}")


if __name__ == "__main__":
    main()
