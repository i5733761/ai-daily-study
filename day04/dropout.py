"""Day 04 - 드롭아웃(특히 Inverted Dropout)을 직접 구현한다.

드롭아웃은 학습할 때 각 활성값을 확률 `p`로 0으로 만들고, 남은 값을 어떤
스케일로 키우느냐로 두 가지 방식이 있다.

    Inverted Dropout (지금 표준, inverted=True)
        학습: y = mask * x / (1 - p)      (mask ~ Bernoulli(1-p))
        추론: y = x
        => 학습 때 이미 1/(1-p)를 곱해 두어 E[y] = x가 유지된다.
           추론 코드가 dropout을 그냥 통과시키면 끝이라, 학습/추론 스케일이 같다.

    Classic Dropout (원래 제안, inverted=False)
        학습: y = mask * x                => E[y] = (1-p) * x
        추론: y = (1-p) * x               => 추론에서 (1-p)를 곱해 기댓값을 맞춘다.
        => 추론 경로에 스케일 곱셈이 남고, p를 바꾸면 추론 코드도 함께 바뀐다.

두 방식 모두 E[y] = x로 기댓값은 보존되지만, 분산이 다르다.
    Inverted : Var[y_i] = x_i^2 * p / (1-p)
    Classic  : Var[y_i] = x_i^2 * p * (1-p)

드롭아웃은 학습할 때만 켠다(training=False면 항등). 배치·특징 단위로 독립인
마스크를 쓰므로, 배치 크기나 다른 샘플과 무관하게 샘플마다 따로 적용된다.

실행 예:
    python3 day04/dropout.py
"""

from __future__ import annotations

import math
import random
from typing import Iterable

Matrix = list[list[float]]


class DropoutError(ValueError):
    """드롭아웃 인자나 입력이 약속과 다를 때 발생한다."""


def _check_matrix(values: Iterable[Iterable[float]], name: str = "X") -> Matrix:
    try:
        rows = [[float(value) for value in row] for row in values]
    except (TypeError, ValueError) as exc:
        raise DropoutError(f"{name}에는 실수만 들어갈 수 있습니다") from exc
    if not rows:
        raise DropoutError(f"{name}의 배치가 비어 있습니다 (행이 0개)")
    width = len(rows[0])
    if width == 0:
        raise DropoutError(f"{name}의 특징 수가 0입니다")
    for index, row in enumerate(rows):
        if len(row) != width:
            raise DropoutError(f"{name}의 {index}번째 행 길이가 다릅니다 ({len(row)} != {width})")
        if any(not math.isfinite(value) for value in row):
            raise DropoutError(f"{name}에는 유한한 실수만 들어갈 수 있습니다")
    return rows


class Dropout:
    """학습할 때만 마스크를 씌우는 드롭아웃 층.

    p           : 0으로 만들 확률 (0 <= p < 1)
    seed        : 마스크를 만드는 난수 seed (같은 seed면 같은 순서로 같은 마스크)
    inverted    : True면 학습 시 1/(1-p)로 스케일(inverted dropout),
                  False면 스케일 없이 두고 추론에서 (1-p)를 곱한다(classic dropout)
    """

    kind = "dropout"

    def __init__(self, p: float = 0.5, seed: int = 0, inverted: bool = True) -> None:
        try:
            p_value = float(p)
        except (TypeError, ValueError) as exc:
            raise DropoutError("p는 실수여야 합니다") from exc
        if not math.isfinite(p_value) or not (0.0 <= p_value < 1.0):
            raise DropoutError(f"p는 0 이상 1 미만이어야 합니다 (받은 값: {p})")
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise DropoutError("seed는 정수여야 합니다")
        if not isinstance(inverted, bool):
            raise DropoutError("inverted는 True/False여야 합니다")
        self.p = p_value
        self.seed = seed
        self.inverted = inverted
        self._rng = random.Random(seed)
        self.mask: Matrix | None = None

    @property
    def keep_prob(self) -> float:
        return 1.0 - self.p

    @property
    def train_scale(self) -> float:
        """학습 때 남은 값에 곱하는 배율."""
        return 1.0 / self.keep_prob if self.inverted else 1.0

    @property
    def eval_scale(self) -> float:
        """추론 때 출력에 곱하는 배율."""
        return 1.0 if self.inverted else self.keep_prob

    def forward(self, X: Iterable[Iterable[float]], training: bool = True) -> Matrix:
        if not isinstance(training, bool):
            raise DropoutError("training은 True/False여야 합니다")
        inputs = _check_matrix(X, "X")

        if not training:
            self.mask = None
            scale = self.eval_scale
            if scale == 1.0:
                return inputs
            return [[value * scale for value in row] for row in inputs]

        if self.p == 0.0:
            self.mask = None
            return inputs

        keep = self.keep_prob
        scale = self.train_scale
        mask: Matrix = [
            [1.0 if self._rng.random() < keep else 0.0 for _ in row] for row in inputs
        ]
        self.mask = mask
        return [[value * m * scale for value, m in zip(row, mask_row)] for row, mask_row in zip(inputs, mask)]

    def backward(self, dY: Iterable[Iterable[float]]) -> Matrix:
        """dL/dY -> dL/dX. 학습 때 쓴 마스크와 같은 배율을 그대로 되돌린다."""
        grads = _check_matrix(dY, "dY")
        if self.mask is None:
            return grads
        if len(grads) != len(self.mask):
            raise DropoutError(f"dY의 배치 크기가 forward와 다릅니다 ({len(grads)} != {len(self.mask)})")
        scale = self.train_scale
        return [
            [g * m * scale for g, m in zip(row, mask_row)]
            for row, mask_row in zip(grads, self.mask)
        ]

    def reset(self) -> None:
        """마스크 난수를 seed 상태로 되돌린다(같은 실험을 다시 돌릴 때)."""
        self._rng = random.Random(self.seed)
        self.mask = None

    def parameter_pairs(self) -> list[tuple[list[float], list[float]]]:
        """드롭아웃은 학습할 파라미터가 없다(MLP가 층을 같은 방식으로 다루도록 둔다)."""
        return []

    @property
    def config(self) -> dict[str, object]:
        return {"p": self.p, "inverted": self.inverted, "seed": self.seed}

    def __repr__(self) -> str:  # pragma: no cover - 디버깅용
        kind = "inverted" if self.inverted else "classic"
        return f"Dropout(p={self.p}, {kind})"


def main() -> None:
    """스칼라 하나를 여러 번 통과시켜 기댓값이 보존되는지 눈으로 확인한다."""
    x = 2.0
    trials = 20000
    for p in (0.2, 0.5):
        for inverted in (True, False):
            layer = Dropout(p, seed=7, inverted=inverted)
            values = [layer.forward([[x]], training=True)[0][0] for _ in range(trials)]
            average = sum(values) / trials
            label = "inverted" if inverted else "classic"
            print(
                f"p={p:<4} {label:<8} 학습 출력 평균 {average:.4f}  "
                f"(입력 {x:g}, 비율 {average / x:.4f})  추론 배율 {layer.eval_scale:g}"
            )


if __name__ == "__main__":
    main()
