"""Day 15 - LoRA (Low-Rank Adaptation): 저랭크 어댑터 · 병합 · 특이값 스펙트럼.

표준 라이브러리만 사용한다(numpy 미사용).

핵심 아이디어(LoRA, Hu et al. 2021):
- 사전학습 가중치 W (out×in) 를 동결하고, 업데이트를 저랭크 분해로 제한한다.
      W_eff = W + ΔW,    ΔW = (α / r) · B A,    B: out×r,  A: r×in,  r << min(in, out)
- 초기화: A ~ U(-1/√in, 1/√in) (Kaiming 균등, a=√5), B = 0.
  B = 0 이므로 학습 시작 시 ΔW = 0 — 사전학습 모델과 정확히 같은 함수에서 출발한다.
  (그래서 첫 스텝에서 B만 움직이고 A의 기울기는 0이다. 두 번째 스텝부터 A도 움직인다.)
- 학습 파라미터는 A, B 뿐이다: r(in + out) 개 vs 전체 in·out 개 (bias는 동결).
- 추론 시에는 W + (α/r)BA 를 미리 합쳐(merge) 두어 추가 연산이 0이 된다.

이 모듈은 다음을 직접 구현한다.
- `LoRALinear` — LoRA 모드(rank≥1, W 동결) / 전체 파인튜닝 모드(rank=None) / 동결 모드(frozen=True).
  수동 역전파(어댑터 경로 + 입력 기울기, 전체 모드에서는 W·b 기울기 누적).
- `LoRAMLP` — tanh 은닉층 하나를 가진 2층 MLP. 층마다 "full" / "lora" / "frozen"을 고를 수 있고
  `state_dict()`로 사전학습 가중치를 복사해 여러 적응 설정(LoRA rank, 전체 파인튜닝)을 비교한다.
- `jacobi_eigenvalues_symmetric`, `singular_values` — 대칭 행렬의 고유값(순환 Jacobi 회전)과
  특이값. 전체 파인튜닝이 만든 ΔW가 실제로 저랭크인지 보는 데 쓴다.
- `make_low_rank_matrix`, `random_matrix_with_norm` — 저랭크 목표 행렬(직교 U·V의 곱)과
  같은 프로베니우스 노름의 무작위 행렬.
- `apply_linear` — 병합된 유효 가중치로 선형층을 계산하는 추론용 도우미.
"""

from __future__ import annotations

import math
import random
from typing import Sequence

Matrix = list[list[float]]
Vector = list[float]


class LoRAError(ValueError):
    """입력이 약속한 형태(2차원 숫자 행렬, 양의 정수 차원 등)와 다를 때 발생한다."""


# ---------------------------------------------------------------------------
# 검증 · 기본 행렬 연산
# ---------------------------------------------------------------------------
def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _check_positive_int(value: object, name: str) -> int:
    if not _is_int(value) or value < 1:  # type: ignore[operator]
        raise LoRAError(f"{name}은 1 이상의 정수여야 합니다 (받은 값: {value!r})")
    return int(value)  # type: ignore[arg-type]


def _check_finite_number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise LoRAError(f"{name}은 숫자여야 합니다 (받은 값: {value!r})")
    result = float(value)
    if math.isnan(result) or math.isinf(result):
        raise LoRAError(f"{name}은 유한한 수여야 합니다 (받은 값: {value!r})")
    return result


def check_matrix(matrix: object, name: str = "matrix") -> Matrix:
    """비어 있지 않은 직사각형 2차원 숫자 행렬을 검증하고 float 사본을 돌려준다."""
    if not isinstance(matrix, (list, tuple)) or len(matrix) == 0:
        raise LoRAError(f"{name}: 비어 있지 않은 2차원 행렬이어야 합니다")
    rows: list[list[float]] = []
    width: int | None = None
    for r, row in enumerate(matrix):
        if not isinstance(row, (list, tuple)) or len(row) == 0:
            raise LoRAError(f"{name}[{r}]: 비어 있지 않은 행이어야 합니다")
        if width is None:
            width = len(row)
        elif len(row) != width:
            raise LoRAError(f"{name}: 모든 행의 길이가 같아야 합니다")
        converted: list[float] = []
        for c, x in enumerate(row):
            if isinstance(x, bool) or not isinstance(x, (int, float)):
                raise LoRAError(f"{name}[{r}][{c}]: 숫자가 아닌 값이 있습니다")
            value = float(x)
            if math.isnan(value) or math.isinf(value):
                raise LoRAError(f"{name}[{r}][{c}]: NaN/Inf는 허용하지 않습니다")
            converted.append(value)
        rows.append(converted)
    return rows


def _as_vector(vector: object, name: str = "vector") -> Vector:
    if not isinstance(vector, (list, tuple)) or len(vector) == 0:
        raise LoRAError(f"{name}: 비어 있지 않은 1차원 수열이어야 합니다")
    out: list[float] = []
    for i, x in enumerate(vector):
        if isinstance(x, bool) or not isinstance(x, (int, float)):
            raise LoRAError(f"{name}[{i}]: 숫자가 아닌 값이 있습니다")
        value = float(x)
        if math.isnan(value) or math.isinf(value):
            raise LoRAError(f"{name}[{i}]: NaN/Inf는 허용하지 않습니다")
        out.append(value)
    return out


def zeros_matrix(rows: int, cols: int) -> Matrix:
    rows = _check_positive_int(rows, "rows")
    cols = _check_positive_int(cols, "cols")
    return [[0.0] * cols for _ in range(rows)]


def zeros_vector(n: int) -> Vector:
    n = _check_positive_int(n, "n")
    return [0.0] * n


def copy_matrix(matrix: Sequence[Sequence[float]]) -> Matrix:
    return [[float(x) for x in row] for row in matrix]


def transpose(matrix: Sequence[Sequence[float]]) -> Matrix:
    if len(matrix) == 0 or len(matrix[0]) == 0:
        raise LoRAError("transpose: 비어 있는 행렬입니다")
    rows = len(matrix)
    cols = len(matrix[0])
    return [[float(matrix[r][c]) for r in range(rows)] for c in range(cols)]


def matmul(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> Matrix:
    """행렬 곱 A(m×k) @ B(k×n) → m×n."""
    if len(a) == 0 or len(b) == 0 or len(a[0]) == 0 or len(b[0]) == 0:
        raise LoRAError("matmul: 비어 있는 행렬입니다")
    k = len(a[0])
    if len(b) != k:
        raise LoRAError(f"matmul: 안쪽 차원이 맞지 않습니다 ({len(a)}×{k} vs {len(b)}×{len(b[0])})")
    b_t = [[float(b[r][c]) for r in range(len(b))] for c in range(len(b[0]))]
    return [[sum(x * y for x, y in zip(row, col)) for col in b_t] for row in a]


def matvec(matrix: Sequence[Sequence[float]], vector: Sequence[float]) -> Vector:
    if len(matrix) == 0 or len(matrix[0]) != len(vector):
        raise LoRAError("matvec: 차원이 맞지 않습니다")
    return [sum(float(x) * float(v) for x, v in zip(row, vector)) for row in matrix]


def add_matrices(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> Matrix:
    if len(a) != len(b) or len(a) == 0 or len(a[0]) != len(b[0]):
        raise LoRAError("add_matrices: 모양이 다릅니다")
    return [[float(a[i][j]) + float(b[i][j]) for j in range(len(a[0]))] for i in range(len(a))]


def sub_matrices(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> Matrix:
    if len(a) != len(b) or len(a) == 0 or len(a[0]) != len(b[0]):
        raise LoRAError("sub_matrices: 모양이 다릅니다")
    return [[float(a[i][j]) - float(b[i][j]) for j in range(len(a[0]))] for i in range(len(a))]


def scale_matrix(matrix: Sequence[Sequence[float]], scale: float) -> Matrix:
    if isinstance(scale, bool) or not isinstance(scale, (int, float)):
        raise LoRAError("scale_matrix: scale은 숫자여야 합니다")
    return [[float(x) * float(scale) for x in row] for row in matrix]


def add_inplace(target: Matrix, source: Sequence[Sequence[float]]) -> None:
    """target += source (같은 모양). 기울기 누적에 쓴다."""
    if len(target) != len(source) or len(target) == 0 or len(target[0]) != len(source[0]):
        raise LoRAError("add_inplace: 모양이 다릅니다")
    for i in range(len(target)):
        ti = target[i]
        si = source[i]
        for j in range(len(ti)):
            ti[j] += float(si[j])


def add_vector_inplace(target: Vector, source: Sequence[float]) -> None:
    if len(target) != len(source):
        raise LoRAError("add_vector_inplace: 길이가 다릅니다")
    for i in range(len(target)):
        target[i] += float(source[i])


def frobenius_norm(matrix: Sequence[Sequence[float]]) -> float:
    return math.sqrt(sum(float(x) * float(x) for row in matrix for x in row))


def max_abs_difference(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> float:
    if len(a) != len(b) or len(a) == 0 or len(a[0]) != len(b[0]):
        raise LoRAError("max_abs_difference: 모양이 다릅니다")
    best = 0.0
    for i in range(len(a)):
        for j in range(len(a[0])):
            diff = abs(float(a[i][j]) - float(b[i][j]))
            if diff > best:
                best = diff
    return best


def relative_l2_difference(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> float:
    """||A − B||_F / max(||B||_F, 1e-300)."""
    if len(a) != len(b) or len(a) == 0 or len(a[0]) != len(b[0]):
        raise LoRAError("relative_l2_difference: 모양이 다릅니다")
    diff = frobenius_norm(sub_matrices(a, b))
    denom = frobenius_norm(b)
    return diff / denom if denom > 0.0 else diff


def lora_scaling(rank: int | None, alpha: float | None) -> float:
    """(α / r). alpha가 None이면 α = r → 1.0. rank가 None(전체 파인튜닝)이면 1.0."""
    if rank is None:
        if alpha is not None:
            raise LoRAError("alpha는 rank가 있을 때만 지정합니다")
        return 1.0
    rank = _check_positive_int(rank, "rank")
    if alpha is None:
        return 1.0
    value = _check_finite_number(alpha, "alpha")
    if value < 0.0:
        raise LoRAError("alpha는 0 이상이어야 합니다")
    return value / rank


# ---------------------------------------------------------------------------
# LoRALinear
# ---------------------------------------------------------------------------
class LoRALinear:
    """y = x Wᵀ + b + (α/r) · (x Aᵀ) Bᵀ   (W: out×in, A: r×in, B: out×r)

    모드:
    - rank ≥ 1       → LoRA. W·b는 동결(기울기 0 유지), A·B만 학습.
    - rank = None    → 전체 파인튜닝. W·b(있으면) 학습. frozen=True면 동결.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        rank: int | None = None,
        alpha: float | None = None,
        bias: bool = True,
        frozen: bool = False,
        seed: int = 0,
        base_weight: Sequence[Sequence[float]] | None = None,
        base_bias: Sequence[float] | None = None,
    ) -> None:
        self.in_features = _check_positive_int(in_features, "in_features")
        self.out_features = _check_positive_int(out_features, "out_features")
        if not isinstance(bias, bool):
            raise LoRAError("bias는 bool이어야 합니다")
        if not isinstance(frozen, bool):
            raise LoRAError("frozen은 bool이어야 합니다")
        if not _is_int(seed):
            raise LoRAError("seed는 정수여야 합니다")
        if rank is not None:
            rank = _check_positive_int(rank, "rank")
        if frozen and rank is not None:
            raise LoRAError("frozen=True는 rank=None(전체 층)에서만 쓸 수 있습니다")
        if rank is None and alpha is not None:
            raise LoRAError("alpha는 rank가 있을 때만 지정합니다")

        self.rank = rank
        self.alpha = None if rank is None else (float(rank) if alpha is None else _check_finite_number(alpha, "alpha"))
        if self.alpha is not None and self.alpha < 0.0:
            raise LoRAError("alpha는 0 이상이어야 합니다")
        self.scaling = lora_scaling(rank, alpha)
        self.bias = bias
        self.frozen = bool(frozen)
        self.seed = int(seed)

        rng = random.Random(self.seed)
        if base_weight is None:
            limit = math.sqrt(6.0 / (self.in_features + self.out_features))
            w = [[rng.uniform(-limit, limit) for _ in range(self.in_features)] for _ in range(self.out_features)]
        else:
            w = check_matrix(base_weight, "base_weight")
            if len(w) != self.out_features or len(w[0]) != self.in_features:
                raise LoRAError(
                    f"base_weight 모양이 ({self.out_features}, {self.in_features})이어야 합니다 "
                    f"(받은 값: ({len(w)}, {len(w[0])}))"
                )
        self.W: Matrix = w
        if self.bias:
            if base_bias is None:
                self.b = [0.0] * self.out_features
            else:
                bv = _as_vector(base_bias, "base_bias")
                if len(bv) != self.out_features:
                    raise LoRAError(f"base_bias 길이가 {self.out_features}여야 합니다 (받은 값: {len(bv)})")
                self.b: Vector | None = bv
        else:
            if base_bias is not None:
                raise LoRAError("bias=False인데 base_bias가 주어졌습니다")
            self.b = None

        # 기저 가중치 기울기 (전체 파인튜닝 모드에서만 누적)
        self.grad_W: Matrix = zeros_matrix(self.out_features, self.in_features)
        self.grad_b: Vector | None = zeros_vector(self.out_features) if self.bias else None

        if self.rank is None:
            self.A: Matrix | None = None
            self.B: Matrix | None = None
            self.grad_A: Matrix | None = None
            self.grad_B: Matrix | None = None
        else:
            bound = 1.0 / math.sqrt(self.in_features)
            self.A = [[rng.uniform(-bound, bound) for _ in range(self.in_features)] for _ in range(self.rank)]
            self.B = zeros_matrix(self.out_features, self.rank)
            self.grad_A = zeros_matrix(self.rank, self.in_features)
            self.grad_B = zeros_matrix(self.out_features, self.rank)

        self.is_merged = False
        self._merged_W: Matrix | None = None
        self._cache: dict[str, object] | None = None

    # -- 모드 · 파라미터 수 -------------------------------------------------
    def is_lora(self) -> bool:
        return self.rank is not None

    def num_base_parameters(self) -> int:
        return self.out_features * self.in_features + (self.out_features if self.bias else 0)

    def num_adapter_parameters(self) -> int:
        if self.rank is None:
            return 0
        return self.rank * (self.in_features + self.out_features)

    def num_trainable_parameters(self) -> int:
        if self.frozen:
            return 0
        if self.rank is None:
            return self.num_base_parameters()
        return self.num_adapter_parameters()

    def parameter_pairs(self) -> list[tuple[Matrix | Vector, Matrix | Vector]]:
        """Adam 등 옵티마이저가 갱신할 (값, 기울기) 쌍. 학습 대상만 포함한다."""
        if self.frozen:
            return []
        if self.rank is None:
            pairs: list[tuple[Matrix | Vector, Matrix | Vector]] = [(self.W, self.grad_W)]
            if self.bias:
                assert self.b is not None and self.grad_b is not None
                pairs.append((self.b, self.grad_b))
            return pairs
        assert self.A is not None and self.B is not None
        assert self.grad_A is not None and self.grad_B is not None
        return [(self.A, self.grad_A), (self.B, self.grad_B)]

    def zero_grad(self) -> None:
        for row in self.grad_W:
            for j in range(len(row)):
                row[j] = 0.0
        if self.grad_b is not None:
            for j in range(len(self.grad_b)):
                self.grad_b[j] = 0.0
        if self.grad_A is not None:
            for row in self.grad_A:
                for j in range(len(row)):
                    row[j] = 0.0
        if self.grad_B is not None:
            for row in self.grad_B:
                for j in range(len(row)):
                    row[j] = 0.0

    # -- 어댑터 가중치 -------------------------------------------------------
    def delta_weight(self) -> Matrix:
        """ΔW = (α/r) · B A  (out×in). LoRA 모드가 아니면 오류."""
        if self.rank is None:
            raise LoRAError("LoRA 모드(rank≥1)가 아닙니다")
        assert self.A is not None and self.B is not None
        return scale_matrix(matmul(self.B, self.A), self.scaling)

    def merged_weight(self) -> Matrix:
        """W_eff = W + ΔW (out×in). LoRA 모드가 아니면 오류."""
        if self.rank is None:
            raise LoRAError("LoRA 모드(rank≥1)가 아닙니다")
        return add_matrices(self.W, self.delta_weight())

    def effective_weight(self) -> Matrix:
        """실제로 쓰이는 가중치 사본: LoRA면 W + ΔW, 전체/동결 모드면 W."""
        if self.rank is None:
            return copy_matrix(self.W)
        return self.merged_weight()

    def merge(self) -> None:
        """추론용으로 W_eff = W + ΔW를 미리 합쳐 둔다(W 자체는 바꾸지 않는다)."""
        if self.rank is None:
            raise LoRAError("LoRA 모드(rank≥1)가 아닙니다")
        if self.is_merged:
            raise LoRAError("이미 병합된 층입니다")
        self._merged_W = self.merged_weight()
        self.is_merged = True
        self._cache = None

    def unmerge(self) -> None:
        if not self.is_merged:
            raise LoRAError("병합되지 않은 층입니다")
        self.is_merged = False
        self._merged_W = None

    # -- 순전파 · 역전파 -----------------------------------------------------
    def _check_input(self, x: object) -> Matrix:
        xm = check_matrix(x, "x")
        if len(xm[0]) != self.in_features:
            raise LoRAError(
                f"x의 특징 수가 {self.in_features}여야 합니다 (받은 값: {len(xm[0])})"
            )
        return xm

    def _apply_weight(self, x: Matrix, w: Matrix) -> Matrix:
        # y_j = Σ_i x_i W[j][i] → x Wᵀ (W의 각 행과 내적)
        out_rows: Matrix = []
        for xi in x:
            row = [sum(a * b for a, b in zip(xi, wj)) for wj in w]
            if self.b is not None:
                row = [row[j] + self.b[j] for j in range(self.out_features)]
            out_rows.append(row)
        return out_rows

    def forward_merged(self, x: object) -> Matrix:
        """병합된 가중치로만 계산(상태 변경 없음). unmerged forward와 같아야 한다."""
        if self.rank is None:
            raise LoRAError("LoRA 모드(rank≥1)가 아닙니다")
        xm = self._check_input(x)
        return self._apply_weight(xm, self.merged_weight())

    def forward(self, x: object) -> Matrix:
        xm = self._check_input(x)
        if self.is_merged:
            assert self._merged_W is not None
            self._cache = None
            return self._apply_weight(xm, self._merged_W)
        base_out = self._apply_weight(xm, self.W)
        if self.rank is None:
            self._cache = {"X": copy_matrix(xm), "Z": None, "n": len(xm)}
            return base_out
        assert self.A is not None and self.B is not None
        # Z = X Aᵀ (n×r), P = Z Bᵀ (n×out)
        z = matmul(xm, transpose(self.A))
        p = matmul(z, transpose(self.B))
        out = [
            [base_out[i][j] + self.scaling * p[i][j] for j in range(self.out_features)]
            for i in range(len(xm))
        ]
        self._cache = {"X": copy_matrix(xm), "Z": z, "n": len(xm)}
        return out

    def backward(self, d_out: object) -> Matrix:
        if self.is_merged:
            raise LoRAError("병합된 층은 추론 전용이라 역전파할 수 없습니다")
        if self._cache is None:
            raise LoRAError("backward 전에 forward를 먼저 호출해야 합니다")
        dout = check_matrix(d_out, "d_out")
        n = int(self._cache["n"])  # type: ignore[arg-type]
        if len(dout) != n or len(dout[0]) != self.out_features:
            raise LoRAError(
                f"d_out 모양이 ({n}, {self.out_features})여야 합니다 (받은 값: ({len(dout)}, {len(dout[0])}))"
            )
        x = self._cache["X"]
        assert isinstance(x, list)

        # dX = dOut W  (n×in)
        dx = matmul(dout, self.W)

        if self.rank is None:
            if not self.frozen:
                # dW = dOutᵀ X (out×in), db = 열 합
                dw = matmul(transpose(dout), x)
                add_inplace(self.grad_W, dw)
                if self.grad_b is not None:
                    for i in range(n):
                        row = dout[i]
                        for j in range(self.out_features):
                            self.grad_b[j] += row[j]
            return dx

        assert self.A is not None and self.B is not None
        assert self.grad_A is not None and self.grad_B is not None
        z = self._cache["Z"]
        assert isinstance(z, list)
        dout_scaled = scale_matrix(dout, self.scaling)
        dz = matmul(dout_scaled, self.B)          # n×r
        db = matmul(transpose(dout_scaled), z)    # out×r
        da = matmul(transpose(dz), x)             # r×in
        add_inplace(self.grad_B, db)
        add_inplace(self.grad_A, da)
        if self.scaling != 0.0:
            add_inplace(dx, matmul(dz, self.A))   # n×in
        return dx

    def describe(self) -> dict[str, object]:
        return {
            "in_features": self.in_features,
            "out_features": self.out_features,
            "rank": self.rank,
            "alpha": self.alpha,
            "scaling": self.scaling,
            "bias": self.bias,
            "frozen": self.frozen,
            "base_parameters": self.num_base_parameters(),
            "adapter_parameters": self.num_adapter_parameters(),
            "trainable_parameters": self.num_trainable_parameters(),
        }

    def predict(self, x: object) -> Matrix:
        """유효 가중치(병합된 W + ΔW)로 계산하는 추론. 캐시·상태를 바꾸지 않는다."""
        return apply_linear(self, check_matrix(x, "x"))


# ---------------------------------------------------------------------------
# LoRAMLP — tanh 은닉층 하나의 2층 MLP
# ---------------------------------------------------------------------------
def _check_mode(mode: object, name: str) -> str:
    if mode not in ("full", "lora", "frozen"):
        raise LoRAError(f"{name}은 'full', 'lora', 'frozen' 중 하나여야 합니다 (받은 값: {mode!r})")
    return str(mode)


class LoRAMLP:
    """2층 MLP:  y = tanh(x W1ᵀ + b1) W2ᵀ + b2.

    층마다 모드를 고른다.
    - "full":   전체 파인튜닝 (W, b 학습)
    - "lora":   LoRA (rank1/rank2, alpha1/alpha2; 기저 W, b 동결)
    - "frozen": 동결 (학습 파라미터 0)
    `state_dict()`로 현재 기저 가중치를 꺼내 `base_state=`로 넘기면 같은 사전학습 모델에서
    여러 적응 설정을 시작할 수 있다.
    """

    def __init__(
        self,
        in_features: int,
        hidden: int,
        out_features: int,
        *,
        layer1: str = "full",
        layer2: str = "full",
        rank1: int = 4,
        rank2: int = 4,
        alpha1: float | None = None,
        alpha2: float | None = None,
        seed: int = 0,
        base_state: dict[str, object] | None = None,
    ) -> None:
        self.in_features = _check_positive_int(in_features, "in_features")
        self.hidden = _check_positive_int(hidden, "hidden")
        self.out_features = _check_positive_int(out_features, "out_features")
        self.mode1 = _check_mode(layer1, "layer1")
        self.mode2 = _check_mode(layer2, "layer2")
        if not _is_int(seed):
            raise LoRAError("seed는 정수여야 합니다")
        self.seed = int(seed)

        if base_state is None:
            base1 = LoRALinear(self.in_features, self.hidden, seed=self.seed)
            base2 = LoRALinear(self.hidden, self.out_features, seed=self.seed + 1)
            w1, b1 = base1.W, base1.b
            w2, b2 = base2.W, base2.b
        else:
            if not isinstance(base_state, dict):
                raise LoRAError("base_state는 dict여야 합니다")
            for key in ("W1", "b1", "W2", "b2"):
                if key not in base_state:
                    raise LoRAError(f"base_state에 '{key}'가 없습니다")
            w1 = check_matrix(base_state["W1"], "W1")
            w2 = check_matrix(base_state["W2"], "W2")
            b1 = _as_vector(base_state["b1"], "b1")
            b2 = _as_vector(base_state["b2"], "b2")
            if len(w1) != self.hidden or len(w1[0]) != self.in_features:
                raise LoRAError(f"W1 모양이 ({self.hidden}, {self.in_features})여야 합니다")
            if len(b1) != self.hidden:
                raise LoRAError(f"b1 길이가 {self.hidden}여야 합니다")
            if len(w2) != self.out_features or len(w2[0]) != self.hidden:
                raise LoRAError(f"W2 모양이 ({self.out_features}, {self.hidden})여야 합니다")
            if len(b2) != self.out_features:
                raise LoRAError(f"b2 길이가 {self.out_features}여야 합니다")

        self.layer1 = self._build_layer(self.in_features, self.hidden, self.mode1, rank1, alpha1, w1, b1, self.seed + 101)
        self.layer2 = self._build_layer(self.hidden, self.out_features, self.mode2, rank2, alpha2, w2, b2, self.seed + 202)
        self._hidden_activation: Matrix | None = None

    @staticmethod
    def _build_layer(
        in_f: int,
        out_f: int,
        mode: str,
        rank: int,
        alpha: float | None,
        weight: Matrix,
        bias: Vector,
        seed: int,
    ) -> LoRALinear:
        if mode == "full":
            return LoRALinear(in_f, out_f, rank=None, seed=seed, base_weight=weight, base_bias=bias)
        if mode == "frozen":
            return LoRALinear(in_f, out_f, rank=None, frozen=True, seed=seed, base_weight=weight, base_bias=bias)
        return LoRALinear(in_f, out_f, rank=rank, alpha=alpha, seed=seed, base_weight=weight, base_bias=bias)

    def state_dict(self) -> dict[str, object]:
        """현재 기저 가중치(W1, b1, W2, b2) 사본."""
        assert self.layer1.b is not None and self.layer2.b is not None
        return {
            "W1": copy_matrix(self.layer1.W),
            "b1": list(self.layer1.b),
            "W2": copy_matrix(self.layer2.W),
            "b2": list(self.layer2.b),
        }

    def forward(self, x: object) -> Matrix:
        xm = check_matrix(x, "x")
        if len(xm[0]) != self.in_features:
            raise LoRAError(f"x의 특징 수가 {self.in_features}여야 합니다 (받은 값: {len(xm[0])})")
        pre = self.layer1.forward(xm)
        h = [[math.tanh(v) for v in row] for row in pre]
        self._hidden_activation = h
        return self.layer2.forward(h)

    def backward(self, d_out: object) -> Matrix:
        if self._hidden_activation is None:
            raise LoRAError("backward 전에 forward를 먼저 호출해야 합니다")
        dh = self.layer2.backward(d_out)
        h = self._hidden_activation
        dpre = [
            [dh[i][j] * (1.0 - h[i][j] * h[i][j]) for j in range(len(dh[i]))]
            for i in range(len(dh))
        ]
        return self.layer1.backward(dpre)

    def zero_grad(self) -> None:
        self.layer1.zero_grad()
        self.layer2.zero_grad()

    def parameter_pairs(self) -> list[tuple[Matrix | Vector, Matrix | Vector]]:
        return self.layer1.parameter_pairs() + self.layer2.parameter_pairs()

    def num_trainable_parameters(self) -> int:
        return self.layer1.num_trainable_parameters() + self.layer2.num_trainable_parameters()

    def num_base_parameters(self) -> int:
        return self.layer1.num_base_parameters() + self.layer2.num_base_parameters()

    def predict(self, x: object) -> Matrix:
        """병합된 유효 가중치로 계산하는 추론(캐시를 건드리지 않는다)."""
        xm = check_matrix(x, "x")
        if len(xm[0]) != self.in_features:
            raise LoRAError(f"x의 특징 수가 {self.in_features}여야 합니다 (받은 값: {len(xm[0])})")
        pre = apply_linear(self.layer1, xm)
        h = [[math.tanh(v) for v in row] for row in pre]
        return apply_linear(self.layer2, h)

    def mse(self, x: object, y: object) -> float:
        xm = check_matrix(x, "x")
        ym = check_matrix(y, "y")
        pred = self.predict(xm)
        if len(pred) != len(ym) or len(pred[0]) != len(ym[0]):
            raise LoRAError("mse: 예측과 목표의 모양이 다릅니다")
        total = 0.0
        count = 0
        for i in range(len(pred)):
            for j in range(len(pred[0])):
                diff = pred[i][j] - ym[i][j]
                total += diff * diff
                count += 1
        return total / count

    def describe(self) -> dict[str, object]:
        return {
            "in_features": self.in_features,
            "hidden": self.hidden,
            "out_features": self.out_features,
            "layer1": self.layer1.describe(),
            "layer2": self.layer2.describe(),
            "base_parameters": self.num_base_parameters(),
            "trainable_parameters": self.num_trainable_parameters(),
            "trainable_fraction": (
                self.num_trainable_parameters() / self.num_base_parameters()
                if self.num_base_parameters()
                else 0.0
            ),
        }


def apply_linear(layer: LoRALinear, x: Sequence[Sequence[float]]) -> Matrix:
    """유효 가중치(병합된 W + ΔW)로 선형층 한 번 계산. 캐시·상태를 바꾸지 않는다."""
    xm = check_matrix(x, "x")
    if len(xm[0]) != layer.in_features:
        raise LoRAError(f"x의 특징 수가 {layer.in_features}여야 합니다 (받은 값: {len(xm[0])})")
    w = layer.effective_weight()
    out: Matrix = []
    for row in xm:
        y = [sum(a * b for a, b in zip(row, wj)) for wj in w]
        if layer.b is not None:
            y = [y[j] + layer.b[j] for j in range(layer.out_features)]
        out.append(y)
    return out


# ---------------------------------------------------------------------------
# 대칭 행렬 고유값(순환 Jacobi) · 특이값
# ---------------------------------------------------------------------------
def jacobi_eigenvalues_symmetric(
    matrix: Sequence[Sequence[float]],
    tol: float = 1e-12,
    max_sweeps: int = 100,
) -> Vector:
    """대칭 행렬의 고유값을 순환 Jacobi 회전으로 구한다(정렬하지 않음)."""
    a = check_matrix(matrix, "matrix")
    n = len(a)
    if len(a[0]) != n:
        raise LoRAError("jacobi_eigenvalues_symmetric: 정사각 행렬이어야 합니다")
    for i in range(n):
        for j in range(i + 1, n):
            if abs(a[i][j] - a[j][i]) > 1e-9 * max(1.0, abs(a[i][j]), abs(a[j][i])):
                raise LoRAError("jacobi_eigenvalues_symmetric: 대칭 행렬이어야 합니다")
    if n == 1:
        return [a[0][0]]
    m = [[0.5 * (a[i][j] + a[j][i]) for j in range(n)] for i in range(n)]

    for _ in range(max_sweeps):
        off = 0.0
        for i in range(n - 1):
            for j in range(i + 1, n):
                v = abs(m[i][j])
                if v > off:
                    off = v
        if off <= tol:
            break
        for p in range(n - 1):
            for q in range(p + 1, n):
                apq = m[p][q]
                if abs(apq) <= tol * 0.01:
                    continue
                app = m[p][p]
                aqq = m[q][q]
                tau = (aqq - app) / (2.0 * apq)
                t = (1.0 if tau >= 0.0 else -1.0) / (abs(tau) + math.sqrt(1.0 + tau * tau))
                c = 1.0 / math.sqrt(1.0 + t * t)
                s = t * c
                for k in range(n):
                    if k == p or k == q:
                        continue
                    mkp = m[k][p]
                    mkq = m[k][q]
                    new_p = c * mkp - s * mkq
                    new_q = s * mkp + c * mkq
                    m[k][p] = new_p
                    m[p][k] = new_p
                    m[k][q] = new_q
                    m[q][k] = new_q
                m[p][p] = c * c * app - 2.0 * s * c * apq + s * s * aqq
                m[q][q] = s * s * app + 2.0 * s * c * apq + c * c * aqq
                m[p][q] = 0.0
                m[q][p] = 0.0
    return [m[i][i] for i in range(n)]


def singular_values(matrix: Sequence[Sequence[float]], tol: float = 1e-12) -> Vector:
    """행렬의 특이값을 내림차순으로 반환한다(작은 쪽 Gram 행렬의 고유값 → √λ)."""
    a = check_matrix(matrix, "matrix")
    rows = len(a)
    cols = len(a[0])
    if rows <= cols:
        gram = matmul(a, transpose(a))
    else:
        gram = matmul(transpose(a), a)
    eig = jacobi_eigenvalues_symmetric(gram, tol=tol)
    values = sorted((math.sqrt(max(0.0, v)) for v in eig), reverse=True)
    # 수치 잡음으로 아주 작은 값이 남는 것은 그대로 둔다(호출자가 tol로 판단).
    return values


def energy_captured(values: Sequence[float], rank: int) -> float:
    """특이값 제곱합(프로베니우스 노름²) 중 상위 rank 개가 차지하는 비율."""
    if rank < 0:
        raise LoRAError("rank는 0 이상이어야 합니다")
    total = sum(v * v for v in values)
    if total <= 0.0:
        return 0.0
    return sum(v * v for v in values[:rank]) / total


def best_rank_r_relative_error(values: Sequence[float], rank: int) -> float:
    """Eckart–Young: 최적 rank-r 근사의 상대 프로베니우스 오차 √(Σ_{i>r} σ_i² / Σ σ_i²)."""
    if rank < 0:
        raise LoRAError("rank는 0 이상이어야 합니다")
    total = sum(v * v for v in values)
    if total <= 0.0:
        return 0.0
    tail = sum(v * v for v in values[rank:])
    return math.sqrt(max(0.0, tail) / total)


# ---------------------------------------------------------------------------
# 목표 행렬 · 직교화
# ---------------------------------------------------------------------------
def _gram_schmidt_rows(rows: Matrix) -> Matrix:
    """행 벡터들을 정규직교화(수정 Gram–Schmidt)."""
    out: Matrix = []
    for row in rows:
        v = list(row)
        for q in out:
            dot = sum(a * b for a, b in zip(v, q))
            v = [a - dot * b for a, b in zip(v, q)]
        norm = math.sqrt(sum(x * x for x in v))
        if norm <= 1e-12:
            raise LoRAError("Gram–Schmidt: 선형 종속인 행이 나왔습니다")
        out.append([x / norm for x in v])
    return out


def make_low_rank_matrix(
    rows: int,
    cols: int,
    rank: int,
    rng: random.Random,
    target_norm: float = 1.0,
) -> Matrix:
    """특이값이 모두 같은 완전 저랭크 행렬 U V (U: rows×rank, V: rank×cols 정규직교).

    ||U V||_F = √rank 이므로 target_norm으로 다시 맞춘다.
    최적 rank-r 근사의 상대 오차는 r < rank일 때 √((rank−r)/rank)로 알려져 있다.
    """
    rows = _check_positive_int(rows, "rows")
    cols = _check_positive_int(cols, "cols")
    rank = _check_positive_int(rank, "rank")
    if rank > min(rows, cols):
        raise LoRAError(f"rank는 min(rows, cols)={min(rows, cols)} 이하여야 합니다")
    target_norm = _check_finite_number(target_norm, "target_norm")
    if target_norm <= 0.0:
        raise LoRAError("target_norm은 0보다 커야 합니다")
    u_cols = [[rng.gauss(0.0, 1.0) for _ in range(rows)] for _ in range(rank)]  # rank×rows
    u_cols = _gram_schmidt_rows(u_cols)
    v_rows = [[rng.gauss(0.0, 1.0) for _ in range(cols)] for _ in range(rank)]
    v_rows = _gram_schmidt_rows(v_rows)
    u = [[u_cols[k][i] for k in range(rank)] for i in range(rows)]  # rows×rank
    delta = matmul(u, v_rows)  # rows×cols
    norm = frobenius_norm(delta)
    return scale_matrix(delta, target_norm / norm)


def random_matrix_with_norm(rows: int, cols: int, rng: random.Random, target_norm: float = 1.0) -> Matrix:
    """N(0,1) 행렬을 프로베니우스 노름 target_norm으로 맞춘 것(대조군)."""
    rows = _check_positive_int(rows, "rows")
    cols = _check_positive_int(cols, "cols")
    target_norm = _check_finite_number(target_norm, "target_norm")
    if target_norm <= 0.0:
        raise LoRAError("target_norm은 0보다 커야 합니다")
    m = [[rng.gauss(0.0, 1.0) for _ in range(cols)] for _ in range(rows)]
    norm = frobenius_norm(m)
    return scale_matrix(m, target_norm / norm)
