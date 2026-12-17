"""Day 04 - BatchNorm1d와 LayerNorm을 직접 구현한다.

두 정규화는 하는 일이 같다. 활성값을 평균 0, 분산 1로 바꾼 뒤 학습 가능한
`gamma`(스케일)와 `beta`(이동)를 곱하고 더한다. 다른 것은 **무엇을 기준으로
평균과 분산을 재는가**다.

    BatchNorm1d : 한 배치 안에서 '특징(feature)별로', 배치(샘플) 방향으로 통계를 낸다.
                  - 학습 모드: 지금 배치의 평균·분산을 그대로 쓴다.
                    같은 통계를 running_mean / running_var에 지수이동평균(EMA)으로 쌓는다.
                  - 추론 모드: 배치를 보지 않고 쌓아 둔 running 통계를 쓴다.
                  => 학습 모드와 추론 모드의 출력이 다르다. 배치 크기에 의존한다.
                     배치가 1개면 분산이 0이라 정규화가 정보를 지운다.

    LayerNorm   : 샘플 하나 안에서 '특징 방향으로' 통계를 낸다.
                  => 배치 크기와 무관하고, 학습/추론 모드의 출력이 같다.
                     쌓아 두는 상태(running stat)가 없다.

표기는 PyTorch의 BatchNorm1d / LayerNorm과 맞춘다.
    - 정규화에 쓰는 분산은 편향 추정량(biased, n으로 나눔)이다.
    - running_var에는 비편향 추정량(unbiased, n-1로 나눔)을 EMA로 쌓는다.
    - eps는 분산에 더한다: (x - mean) / sqrt(var + eps)

모든 구현은 2차원 리스트 `(batch, features)`를 받고 같은 모양을 돌려준다.
NumPy를 쓰지 않는 이유는 Day 01~03과 같다(2차원·소규모 실험에서는 표준
라이브러리만으로 충분하고, 식이 코드에 그대로 보인다).

실행 예:
    python3 day04/normalization.py
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence

Matrix = list[list[float]]


class NormError(ValueError):
    """정규화 층의 인자나 입력이 약속과 다를 때 발생한다."""


# ---------------------------------------------------------------------------
# 입력 검증
# ---------------------------------------------------------------------------
def _to_float(value: object, name: str) -> float:
    try:
        result = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise NormError(f"{name}에는 실수만 들어갈 수 있습니다") from exc
    if not math.isfinite(result):
        raise NormError(f"{name}에는 유한한 실수만 들어갈 수 있습니다")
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
        raise NormError(f"{name}은(는) 2차원 리스트여야 합니다") from exc
    if not rows:
        raise NormError(f"{name}의 배치가 비어 있습니다 (행이 0개)")
    width = len(rows[0])
    if width == 0:
        raise NormError(f"{name}의 특징 수가 0입니다")
    if num_features is not None and width != num_features:
        raise NormError(f"{name}의 특징 수가 {num_features}여야 합니다 (받은 값: {width})")
    matrix: Matrix = []
    for index, row in enumerate(rows):
        if len(row) != width:
            raise NormError(f"{name}의 {index}번째 행 길이가 다릅니다 ({len(row)} != {width})")
        matrix.append([_to_float(value, name) for value in row])
    return matrix


def _check_non_negative(value: object, name: str) -> float:
    """eps는 0을 허용한다(PyTorch와 같다). 0이면 분산이 0인 특징에서 나눗셈이 터진다."""
    result = _to_float(value, name)
    if result < 0:
        raise NormError(f"{name}은(는) 0 이상이어야 합니다 (받은 값: {value})")
    return result


def _check_momentum(value: object, name: str = "momentum") -> float:
    result = _to_float(value, name)
    if not (0.0 <= result <= 1.0):
        raise NormError(f"{name}은(는) 0 이상 1 이하여야 합니다 (받은 값: {value})")
    return result


def _check_affine(value: object) -> bool:
    if not isinstance(value, bool):
        raise NormError("affine은 True/False여야 합니다")
    return value


# ---------------------------------------------------------------------------
# 통계 도우미
# ---------------------------------------------------------------------------
def mean(values: Sequence[float]) -> float:
    if not values:
        raise NormError("평균을 낼 값이 비어 있습니다")
    return sum(values) / len(values)


def variance(values: Sequence[float], ddof: int = 0) -> float:
    """분산. ddof=0이면 편향(모집단) 분산, ddof=1이면 비편향 표본 분산."""
    n = len(values)
    if n == 0:
        raise NormError("분산을 낼 값이 비어 있습니다")
    if not isinstance(ddof, int) or isinstance(ddof, bool):
        raise NormError("ddof는 정수여야 합니다")
    if ddof < 0 or ddof >= n + (0 if ddof == 0 else 1):
        raise NormError(f"ddof가 너무 큽니다 (n={n}, ddof={ddof})")
    if n - ddof <= 0:
        raise NormError(f"n - ddof가 0보다 커야 합니다 (n={n}, ddof={ddof})")
    mu = sum(values) / n
    return sum((v - mu) ** 2 for v in values) / (n - ddof)


def column_stats(X: Matrix) -> tuple[list[float], list[float]]:
    """특징별(열별) 평균과 편향 분산. BatchNorm의 배치 통계."""
    batch, features = len(X), len(X[0])
    means = [0.0] * features
    for row in X:
        for i, value in enumerate(row):
            means[i] += value
    means = [value / batch for value in means]
    variances = [0.0] * features
    for row in X:
        for i, value in enumerate(row):
            diff = value - means[i]
            variances[i] += diff * diff
    return means, [value / batch for value in variances]


# ---------------------------------------------------------------------------
# BatchNorm1d
# ---------------------------------------------------------------------------
class BatchNorm1d:
    """배치 방향으로 특징별 정규화를 하는 층.

    학습 모드:
        mu_b, var_b = 배치 통계 (특징별, 편향 분산)
        xhat = (x - mu_b) / sqrt(var_b + eps)
        y = gamma * xhat + beta
        running_mean <- (1-m) * running_mean + m * mu_b
        running_var  <- (1-m) * running_var  + m * var_b * n/(n-1)   (n >= 2일 때만)
    추론 모드:
        xhat = (x - running_mean) / sqrt(running_var + eps)   (배치를 보지 않음)
    """

    kind = "batch"

    def __init__(
        self,
        num_features: int,
        momentum: float = 0.1,
        eps: float = 1e-5,
        affine: bool = True,
    ) -> None:
        if not isinstance(num_features, int) or isinstance(num_features, bool) or num_features < 1:
            raise NormError("num_features는 1 이상의 정수여야 합니다")
        self.num_features = num_features
        self.momentum = _check_momentum(momentum)
        self.eps = _check_non_negative(eps, "eps")
        self.affine = _check_affine(affine)

        self.gamma = [1.0] * num_features
        self.beta = [0.0] * num_features
        self.grad_gamma = [0.0] * num_features
        self.grad_beta = [0.0] * num_features

        self.running_mean = [0.0] * num_features
        self.running_var = [1.0] * num_features
        self.num_batches_tracked = 0

        self._cache: tuple[Matrix, Matrix, list[float], bool] | None = None

    # -- 순전파 ---------------------------------------------------------
    def forward(self, X: Iterable[Iterable[float]], training: bool = True) -> Matrix:
        if not isinstance(training, bool):
            raise NormError("training은 True/False여야 합니다")
        inputs = check_matrix(X, "X", self.num_features)
        batch = len(inputs)
        features = self.num_features

        if training:
            means, variances = column_stats(inputs)
            self.num_batches_tracked += 1
            momentum = self.momentum
            for i in range(features):
                self.running_mean[i] = (1.0 - momentum) * self.running_mean[i] + momentum * means[i]
                if batch >= 2:  # n=1이면 비편향 분산을 정의할 수 없어 갱신하지 않는다
                    unbiased = variances[i] * batch / (batch - 1)
                    self.running_var[i] = (1.0 - momentum) * self.running_var[i] + momentum * unbiased
        else:
            means = list(self.running_mean)
            variances = list(self.running_var)

        inv_std = [1.0 / math.sqrt(var + self.eps) for var in variances]
        xhat: Matrix = [
            [(value - means[i]) * inv_std[i] for i, value in enumerate(row)] for row in inputs
        ]
        if self.affine:
            out = [
                [self.gamma[i] * value + self.beta[i] for i, value in enumerate(row)]
                for row in xhat
            ]
        else:
            out = [row[:] for row in xhat]

        self._cache = (inputs, xhat, inv_std, training)
        return out

    # -- 역전파 ---------------------------------------------------------
    def backward(self, dY: Iterable[Iterable[float]]) -> Matrix:
        """dL/dY -> dL/dX. gamma/beta의 기울기는 grad_gamma, grad_beta에 쌓는다."""
        if self._cache is None:
            raise NormError("backward 전에 forward를 먼저 호출해야 합니다")
        grads = check_matrix(dY, "dY", self.num_features)
        inputs, xhat, inv_std, training = self._cache
        batch = len(inputs)
        if len(grads) != batch:
            raise NormError(f"dY의 배치 크기가 forward와 다릅니다 ({len(grads)} != {batch})")
        features = self.num_features

        # gamma, beta 기울기 (학습/추론 모드 모두 쌓는다)
        self.grad_gamma = [0.0] * features
        self.grad_beta = [0.0] * features
        for i in range(features):
            total = 0.0
            weighted = 0.0
            for b in range(batch):
                dy = grads[b][i]
                total += dy
                weighted += dy * xhat[b][i]
            self.grad_beta[i] = total
            self.grad_gamma[i] = weighted

        dx: Matrix = [[0.0] * features for _ in range(batch)]
        if training:
            # xhat = (x - mu)/sigma 는 mu, sigma를 통해 같은 배치의 다른 샘플에도 의존한다.
            #   dX = inv_std/B * (B*dxhat - sum(dxhat) - xhat*sum(dxhat*xhat))
            for i in range(features):
                gamma = self.gamma[i]
                sum_dxhat = 0.0
                sum_dxhat_xhat = 0.0
                for b in range(batch):
                    dxhat = grads[b][i] * gamma
                    sum_dxhat += dxhat
                    sum_dxhat_xhat += dxhat * xhat[b][i]
                scale = inv_std[i] / batch
                for b in range(batch):
                    dxhat = grads[b][i] * gamma
                    dx[b][i] = scale * (batch * dxhat - sum_dxhat - xhat[b][i] * sum_dxhat_xhat)
        else:
            # 추론 모드에서는 running 통계가 상수라 xhat이 x의 상수배다.
            for b in range(batch):
                for i in range(features):
                    dx[b][i] = grads[b][i] * self.gamma[i] * inv_std[i]
        return dx

    # -- 파라미터 -------------------------------------------------------
    def parameter_pairs(self) -> list[tuple[list[float], list[float]]]:
        if not self.affine:
            return []
        return [(self.gamma, self.grad_gamma), (self.beta, self.grad_beta)]

    @property
    def config(self) -> dict[str, object]:
        return {
            "num_features": self.num_features,
            "momentum": self.momentum,
            "eps": self.eps,
            "affine": self.affine,
        }

    def state(self) -> dict[str, object]:
        return {
            "running_mean": list(self.running_mean),
            "running_var": list(self.running_var),
            "num_batches_tracked": self.num_batches_tracked,
        }

    def __repr__(self) -> str:  # pragma: no cover - 디버깅용
        return f"BatchNorm1d({self.num_features}, momentum={self.momentum}, eps={self.eps})"


# ---------------------------------------------------------------------------
# LayerNorm
# ---------------------------------------------------------------------------
class LayerNorm:
    """샘플 하나 안에서 특징 방향으로 정규화를 하는 층.

        mu, var = 그 샘플의 특징들에 대한 평균·분산 (편향 분산)
        xhat = (x - mu) / sqrt(var + eps)
        y = gamma * xhat + beta

    배치를 보지 않으므로 학습/추론 모드가 같고, 배치 크기에도 의존하지 않는다.
    """

    kind = "layer"

    def __init__(self, num_features: int, eps: float = 1e-5, affine: bool = True) -> None:
        if not isinstance(num_features, int) or isinstance(num_features, bool) or num_features < 1:
            raise NormError("num_features는 1 이상의 정수여야 합니다")
        self.num_features = num_features
        self.eps = _check_non_negative(eps, "eps")
        self.affine = _check_affine(affine)

        self.gamma = [1.0] * num_features
        self.beta = [0.0] * num_features
        self.grad_gamma = [0.0] * num_features
        self.grad_beta = [0.0] * num_features

        self._cache: tuple[Matrix, Matrix, list[float]] | None = None

    def forward(self, X: Iterable[Iterable[float]], training: bool = True) -> Matrix:
        if not isinstance(training, bool):
            raise NormError("training은 True/False여야 합니다")
        inputs = check_matrix(X, "X", self.num_features)
        features = self.num_features

        xhat: Matrix = []
        inv_std: list[float] = []
        for row in inputs:
            mu = sum(row) / features
            var = sum((value - mu) ** 2 for value in row) / features
            std = 1.0 / math.sqrt(var + self.eps)
            inv_std.append(std)
            xhat.append([(value - mu) * std for value in row])

        if self.affine:
            out = [
                [self.gamma[i] * value + self.beta[i] for i, value in enumerate(row)]
                for row in xhat
            ]
        else:
            out = [row[:] for row in xhat]

        # 학습/추론 모드가 같으므로 training은 기록만 해 둔다(backward에서 쓰지 않는다).
        self._cache = (inputs, xhat, inv_std)
        return out

    def backward(self, dY: Iterable[Iterable[float]]) -> Matrix:
        if self._cache is None:
            raise NormError("backward 전에 forward를 먼저 호출해야 합니다")
        grads = check_matrix(dY, "dY", self.num_features)
        inputs, xhat, inv_std = self._cache
        batch = len(inputs)
        if len(grads) != batch:
            raise NormError(f"dY의 배치 크기가 forward와 다릅니다 ({len(grads)} != {batch})")
        features = self.num_features

        self.grad_gamma = [0.0] * features
        self.grad_beta = [0.0] * features
        for i in range(features):
            total = 0.0
            weighted = 0.0
            for b in range(batch):
                dy = grads[b][i]
                total += dy
                weighted += dy * xhat[b][i]
            self.grad_beta[i] = total
            self.grad_gamma[i] = weighted

        # BatchNorm과 같은 식이지만 합을 '배치'가 아니라 '한 샘플의 특징들'에 대해 낸다.
        dx: Matrix = [[0.0] * features for _ in range(batch)]
        for b in range(batch):
            sum_dxhat = 0.0
            sum_dxhat_xhat = 0.0
            for i in range(features):
                dxhat = grads[b][i] * self.gamma[i]
                sum_dxhat += dxhat
                sum_dxhat_xhat += dxhat * xhat[b][i]
            scale = inv_std[b] / features
            for i in range(features):
                dxhat = grads[b][i] * self.gamma[i]
                dx[b][i] = scale * (features * dxhat - sum_dxhat - xhat[b][i] * sum_dxhat_xhat)
        return dx

    def parameter_pairs(self) -> list[tuple[list[float], list[float]]]:
        if not self.affine:
            return []
        return [(self.gamma, self.grad_gamma), (self.beta, self.grad_beta)]

    @property
    def config(self) -> dict[str, object]:
        return {"num_features": self.num_features, "eps": self.eps, "affine": self.affine}

    def state(self) -> dict[str, object]:
        """LayerNorm은 쌓아 두는 상태가 없다."""
        return {}

    def __repr__(self) -> str:  # pragma: no cover - 디버깅용
        return f"LayerNorm({self.num_features}, eps={self.eps})"


def main() -> None:
    """같은 입력을 BatchNorm(학습/추론)과 LayerNorm으로 통과시켜 통계를 확인한다."""
    X = [[1.0, 2.0, 3.0], [4.0, 0.0, -2.0], [0.5, 1.5, 2.5]]
    for name, norm in (("BatchNorm1d", BatchNorm1d(3)), ("LayerNorm", LayerNorm(3))):
        train_out = norm.forward(X, training=True)
        eval_out = norm.forward(X, training=False)
        means, variances = column_stats(train_out)
        print(f"{name:<12} 학습 모드 특징별 평균 {[round(m, 4) for m in means]}")
        print(f"{'':<12} 학습 모드 특징별 분산 {[round(v, 4) for v in variances]}")
        print(f"{'':<12} 학습/추론 출력 같음? {train_out == eval_out}")


if __name__ == "__main__":
    main()
