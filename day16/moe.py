"""Day 16 - Mixture of Experts (MoE): sparse top-k 라우팅 · load balancing · expert capacity.

표준 라이브러리만 사용한다(numpy 미사용).

핵심 아이디어:
- MoE 층은 FFN 하나를 E개의 expert FFN과 작은 gate(router) W_g (E×d)로 바꾼 것이다.
    logits z = W_g x,   p = softmax(z),   I(x) = top-k(p)
    y = Σ_{i∈I(x)} w_i · Expert_i(x)
  가중치 w_i 는 그대로 p_i 를 쓰거나(raw), top-k 안에서 합이 1이 되게 다시 나눈다(renormalize).
- 토큰 하나가 k개의 expert만 타므로 **활성(active) 파라미터/연산**은 expert 가중치의 k/E 이지만,
  **메모리에는 E개 expert 전부**가 올라가 있어야 한다(total 파라미터).
- top-1 Switch Transformer는 raw 확률 y = p_i · Expert_i(x)를 쓴다. 그래야 task 손실이 gate까지
  흐른다. renormalize=True인 top-1은 가중치가 항상 1이라 gate가 task 손실에서 완전히 끊긴다
  (보조 손실만 남는다) — 테스트로 이 성질을 확인한다.
- Load-balancing 보조 손실(Switch / GShard):
      aux = α · E · Σ_i f_i · P_i
  f_i = 전체 (토큰, 슬롯) 배정 중 expert i가 받은 비율, P_i = 토큰들의 expert i 평균 gate 확률.
  완전히 균일한 라우팅(모든 f_i = P_i = 1/E)에서 aux = 1 (최솟값), 모든 토큰이 한 expert로
  가면 aux = E. p_{t,i}에 대한 기울기는 α·E·f_i / N (f는 상수 취급)이라 과부하 expert의
  확률을 내리고 한가한 expert의 확률을 올린다.
- Capacity(GShard / Switch): expert 하나가 배치에서 처리할 수 있는 토큰 수
      C = ceil(capacity_factor · N·k / E)
  를 넘는 배정은 **버린다(drop)**. 버려진 슬롯은 이 층의 출력에 0을 더한다(더 큰 망에서는 잔차
  경로가 남는다). token-choice(capacity tie-break: 'first'/'highest_prob'/'random')와,
  각 expert가 gate 점수 상위 C개 토큰을 직접 고르는 expert-choice를 모두 구현한다.
"""

from __future__ import annotations

import math
import random
from typing import Sequence

Matrix = list[list[float]]
Vector = list[float]


class MoEError(ValueError):
    """입력이 약속한 형태(2차원 숫자 행렬, 양의 정수 차원 등)와 다를 때 발생한다."""


# ---------------------------------------------------------------------------
# 검증 · 기본 연산
# ---------------------------------------------------------------------------
def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _check_positive_int(value: object, name: str) -> int:
    if not _is_int(value) or value < 1:  # type: ignore[operator]
        raise MoEError(f"{name}은 1 이상의 정수여야 합니다 (받은 값: {value!r})")
    return int(value)  # type: ignore[arg-type]


def _check_finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MoEError(f"{name}은 숫자여야 합니다 (받은 값: {value!r})")
    result = float(value)
    if math.isnan(result) or math.isinf(result):
        raise MoEError(f"{name}은 유한한 수여야 합니다 (받은 값: {value!r})")
    return result


def _check_vector(values: object, name: str, length: int | None = None) -> Vector:
    if not isinstance(values, (list, tuple)):
        raise MoEError(f"{name}은 숫자 리스트여야 합니다")
    if length is not None and len(values) != length:
        raise MoEError(f"{name}의 길이가 {length}가 아닙니다 (받은 길이: {len(values)})")
    if len(values) == 0:
        raise MoEError(f"{name}은 비어 있을 수 없습니다")
    return [_check_finite(v, name) for v in values]


def _check_matrix(matrix: object, name: str, n_cols: int | None = None) -> Matrix:
    if not isinstance(matrix, (list, tuple)) or len(matrix) == 0:
        raise MoEError(f"{name}은 비어 있지 않은 2차원 리스트여야 합니다")
    rows: Matrix = []
    width: int | None = n_cols
    for r, row in enumerate(matrix):  # type: ignore[arg-type]
        if not isinstance(row, (list, tuple)) or len(row) == 0:
            raise MoEError(f"{name}[{r}]은 비어 있지 않은 리스트여야 합니다")
        if width is None:
            width = len(row)
        elif len(row) != width:
            raise MoEError(f"{name}의 모든 행 길이가 같아야 합니다 ({r}행 길이 {len(row)} ≠ {width})")
        rows.append([_check_finite(v, f"{name}[{r}]") for v in row])
    return rows


def _zeros(rows: int, cols: int) -> Matrix:
    return [[0.0] * cols for _ in range(rows)]


def _clone(matrix: Matrix) -> Matrix:
    return [row[:] for row in matrix]


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


# ---------------------------------------------------------------------------
# Softmax · top-k · 라우팅 지표
# ---------------------------------------------------------------------------
def softmax(logits: Sequence[float]) -> list[float]:
    """최댓값을 빼는 수치 안정 softmax."""
    values = _check_vector(logits, "logits")
    peak = max(values)
    exps = [math.exp(v - peak) for v in values]
    total = sum(exps)
    return [e / total for e in exps]


def softmax_rows(matrix: Matrix) -> Matrix:
    rows = _check_matrix(matrix, "logits")
    return [softmax(row) for row in rows]


def top_k_indices(scores: Sequence[float], k: int) -> list[int]:
    """점수 내림차순 상위 k개 인덱스. 동점이면 인덱스가 작은 쪽을 먼저 고른다."""
    values = _check_vector(scores, "scores")
    kk = _check_positive_int(k, "k")
    if kk > len(values):
        raise MoEError(f"k({kk})는 점수 개수({len(values)})보다 클 수 없습니다")
    return sorted(range(len(values)), key=lambda i: (-values[i], i))[:kk]


def select_top_k(
    probs: Matrix,
    k: int,
    renormalize: bool = False,
) -> tuple[list[list[int]], list[list[float]]]:
    """토큰별 top-k expert 인덱스와 가중치를 고른다.

    renormalize=False: w_j = p_{i_j} (Switch top-1이 쓰는 raw 확률)
    renormalize=True : w_j = p_{i_j} / Σ_{m∈I} p_{i_m} (GShard/Mixtral 방식)
    """
    matrix = _check_matrix(probs, "probs")
    kk = _check_positive_int(k, "k")
    if kk > len(matrix[0]):
        raise MoEError(f"k({kk})는 expert 수({len(matrix[0])})보다 클 수 없습니다")
    for r, row in enumerate(matrix):
        if any(p < 0.0 for p in row):
            raise MoEError(f"probs[{r}]에 음수가 있습니다")
    indices: list[list[int]] = []
    weights: list[list[float]] = []
    for row in matrix:
        idx = top_k_indices(row, kk)
        if renormalize:
            mass = sum(row[i] for i in idx)
            if mass <= 0.0:
                raise MoEError("top-k 확률의 합이 0이라 가중치를 정규화할 수 없습니다")
            w = [row[i] / mass for i in idx]
        else:
            w = [row[i] for i in idx]
        indices.append(idx)
        weights.append(w)
    return indices, weights


def load_counts(indices: Sequence[Sequence[int]], num_experts: int) -> list[int]:
    """토큰별로 고른 expert 인덱스 목록에서 expert별 배정 수를 센다(버리기 전)."""
    e = _check_positive_int(num_experts, "num_experts")
    counts = [0] * e
    for t, row in enumerate(indices):
        for idx in row:
            if not _is_int(idx) or idx < 0 or idx >= e:
                raise MoEError(f"indices[{t}]에 범위 밖 expert 인덱스가 있습니다: {idx!r}")
            counts[int(idx)] += 1
    return counts


def load_fractions(indices: Sequence[Sequence[int]], num_experts: int) -> list[float]:
    counts = load_counts(indices, num_experts)
    total = sum(counts)
    if total == 0:
        raise MoEError("배정이 하나도 없어 비율을 계산할 수 없습니다")
    return [c / total for c in counts]


def mean_gate_probs(probs: Matrix) -> list[float]:
    matrix = _check_matrix(probs, "probs")
    n = len(matrix)
    e = len(matrix[0])
    return [sum(row[i] for row in matrix) / n for i in range(e)]


def load_balancing_aux(probs: Matrix, indices: Sequence[Sequence[int]], alpha: float = 1.0) -> float:
    """Switch/GShard load-balancing 보조 손실 α·E·Σ f_i·P_i."""
    matrix = _check_matrix(probs, "probs")
    a = _check_finite(alpha, "alpha")
    if a < 0.0:
        raise MoEError("alpha는 0 이상이어야 합니다")
    e = len(matrix[0])
    if len(indices) != len(matrix):
        raise MoEError("probs의 토큰 수와 indices의 토큰 수가 다릅니다")
    f = load_fractions(indices, e)
    p_bar = mean_gate_probs(matrix)
    return a * e * sum(fi * pi for fi, pi in zip(f, p_bar))


def aux_grad_per_token(probs: Matrix, indices: Sequence[Sequence[int]], alpha: float = 1.0) -> Matrix:
    """d aux / d p_{t,i} = α·E·f_i / N. f_i는 상수 취급(표준 Switch 구현)."""
    matrix = _check_matrix(probs, "probs")
    a = _check_finite(alpha, "alpha")
    if a < 0.0:
        raise MoEError("alpha는 0 이상이어야 합니다")
    n = len(matrix)
    e = len(matrix[0])
    if len(indices) != n:
        raise MoEError("probs의 토큰 수와 indices의 토큰 수가 다릅니다")
    f = load_fractions(indices, e)
    return [[a * e * f[i] / n for i in range(e)] for _ in range(n)]


def gate_route(
    gate: Matrix,
    X: Matrix,
    top_k: int = 1,
    renormalize: bool = False,
) -> tuple[Matrix, list[list[int]], list[list[float]]]:
    """gate 가중치 W(E×d)로 logits = X·Wᵀ → probs → top-k 배정을 계산한다."""
    weights = _check_matrix(gate, "gate")
    xmat = _check_matrix(X, "X", len(weights[0]))
    probs = [softmax([_dot(row, gate_row) for gate_row in weights]) for row in xmat]
    indices, top_weights = select_top_k(probs, top_k, renormalize)
    return probs, indices, top_weights


def aux_gate_gradient(
    probs: Matrix,
    indices: Sequence[Sequence[int]],
    X: Matrix,
    alpha: float = 1.0,
) -> Matrix:
    """보조 손실만으로 본 gate 가중치 W(E×d)의 기울기. logits = X·Wᵀ 를 가정한다."""
    matrix = _check_matrix(probs, "probs")
    xmat = _check_matrix(X, "X")
    n = len(matrix)
    e = len(matrix[0])
    d = len(xmat[0])
    if len(xmat) != n:
        raise MoEError("probs의 토큰 수와 X의 토큰 수가 다릅니다")
    if len(indices) != n:
        raise MoEError("probs의 토큰 수와 indices의 토큰 수가 다릅니다")
    grad_p = aux_grad_per_token(matrix, indices, alpha)
    grad_w = _zeros(e, d)
    for t in range(n):
        p = matrix[t]
        gp = grad_p[t]
        dot_pg = sum(p[i] * gp[i] for i in range(e))
        xt = xmat[t]
        for i in range(e):
            gz = p[i] * (gp[i] - dot_pg)
            if gz == 0.0:
                continue
            row = grad_w[i]
            for j in range(d):
                row[j] += gz * xt[j]
    return grad_w


def load_metrics(
    counts: Sequence[int],
    probs: Matrix | None = None,
    indices: Sequence[Sequence[int]] | None = None,
) -> dict[str, object]:
    """expert 부하 분포 지표: share, CV, 엔트로피, 유효 expert 수, dead expert 수."""
    c = [_check_finite(v, "count") for v in counts]
    if any(v < 0 for v in c):
        raise MoEError("count는 음수일 수 없습니다")
    total = sum(c)
    if total <= 0:
        raise MoEError("배정 수의 합이 0입니다")
    e = len(c)
    fractions = [v / total for v in c]
    uniform = 1.0 / e
    entropy = -sum(fi * math.log(fi) for fi in fractions if fi > 0.0)
    norm_entropy = entropy / math.log(e) if e > 1 else 1.0
    mean_f = 1.0 / e
    std_f = math.sqrt(sum((fi - mean_f) ** 2 for fi in fractions) / e)
    result: dict[str, object] = {
        "counts": [int(v) if float(v).is_integer() else v for v in c],
        "shares": fractions,
        "max_share": max(fractions),
        "min_share": min(fractions),
        "cv": std_f / mean_f,
        "entropy": entropy,
        "normalized_entropy": norm_entropy,
        "effective_experts": math.exp(entropy),
        "dead_experts": sum(1 for fi in fractions if fi < 0.01),
        "uniform_share": uniform,
    }
    if probs is not None and indices is not None:
        result["aux"] = load_balancing_aux(probs, indices, 1.0)
        result["mean_gate_probs"] = mean_gate_probs(probs)
    return result


# ---------------------------------------------------------------------------
# Capacity · token dropping · expert-choice
# ---------------------------------------------------------------------------
def compute_capacity(
    num_tokens: int,
    num_experts: int,
    top_k: int,
    capacity_factor: float,
) -> int:
    """C = ceil(capacity_factor · N·k / E), 최소 1."""
    n = _check_positive_int(num_tokens, "num_tokens")
    e = _check_positive_int(num_experts, "num_experts")
    k = _check_positive_int(top_k, "top_k")
    cf = _check_finite(capacity_factor, "capacity_factor")
    if cf <= 0.0:
        raise MoEError("capacity_factor는 0보다 커야 합니다")
    return max(1, math.ceil(cf * n * k / e))


def token_choice_dispatch(
    indices: Sequence[Sequence[int]],
    probs: Matrix,
    capacity: int,
    policy: str = "first",
    rng: random.Random | None = None,
) -> dict[str, object]:
    """token-choice 라우팅에 expert별 capacity를 적용해 초과 배정을 버린다.

    policy:
      'first'        — 토큰 순서대로 먼저 온 배정을 남긴다 (FCFS)
      'highest_prob' — gate 확률이 큰 배정을 남긴다 (동점이면 토큰 인덱스 순)
      'random'       — expert마다 배정을 무작위 순서로 섞어 남긴다 (rng 필요)
    반환: kept[t][j] 불리언, 버린 슬롯 수, expert별 버림, 완전히 버려진 토큰 수 등.
    """
    cap = _check_positive_int(capacity, "capacity")
    matrix = _check_matrix(probs, "probs")
    n = len(matrix)
    e = len(matrix[0])
    if len(indices) != n:
        raise MoEError("probs의 토큰 수와 indices의 토큰 수가 다릅니다")
    if policy not in ("first", "highest_prob", "random"):
        raise MoEError(f"알 수 없는 policy: {policy!r}")
    if policy == "random" and rng is None:
        raise MoEError("policy='random'에는 rng가 필요합니다")

    per_expert: list[list[tuple[float, int, int]]] = [[] for _ in range(e)]
    kept = [[False] * len(row) for row in indices]
    for t, row in enumerate(indices):
        for j, expert in enumerate(row):
            if not _is_int(expert) or expert < 0 or expert >= e:
                raise MoEError(f"indices[{t}][{j}]가 범위 밖입니다: {expert!r}")
            if policy == "first":
                priority = float(t)
            elif policy == "highest_prob":
                priority = -matrix[t][int(expert)]
            else:
                priority = float(rng.random())  # type: ignore[union-attr]
            per_expert[int(expert)].append((priority, t, j))

    drops_per_expert = [0] * e
    for expert in range(e):
        entries = sorted(per_expert[expert], key=lambda item: (item[0], item[1], item[2]))
        for rank, (_priority, t, j) in enumerate(entries):
            if rank < cap:
                kept[t][j] = True
            else:
                drops_per_expert[expert] += 1

    kept_total = sum(sum(1 for flag in row if flag) for row in kept)
    assignments_total = sum(len(row) for row in indices)
    tokens_fully_dropped = sum(
        1 for t, row in enumerate(indices) if row and not any(kept[t])
    )
    return {
        "capacity": cap,
        "kept": kept,
        "assignments_total": assignments_total,
        "kept_total": kept_total,
        "drop_total": assignments_total - kept_total,
        "drop_rate": (assignments_total - kept_total) / assignments_total if assignments_total else 0.0,
        "drops_per_expert": drops_per_expert,
        "tokens_fully_dropped": tokens_fully_dropped,
        "tokens_fully_dropped_rate": tokens_fully_dropped / n if n else 0.0,
        "policy": policy,
    }


def expert_choice_route(probs: Matrix, capacity: int) -> dict[str, object]:
    """expert-choice 라우팅: 각 expert가 gate 점수 상위 capacity개 토큰을 직접 고른다.

    버리는 토큰이 없다(모든 expert가 정확히 min(capacity, N)개를 처리). 대신 토큰마다
    배정되는 expert 수가 달라진다(어떤 토큰은 하나도 못 받는다).
    """
    matrix = _check_matrix(probs, "probs")
    cap = _check_positive_int(capacity, "capacity")
    n = len(matrix)
    e = len(matrix[0])
    cap = min(cap, n)
    assignments: list[list[int]] = [[] for _ in range(n)]
    for expert in range(e):
        order = sorted(range(n), key=lambda t: (-matrix[t][expert], t))[:cap]
        for t in order:
            assignments[t].append(expert)
    for t in range(n):
        assignments[t].sort(key=lambda expert: (-matrix[t][expert], expert))
    per_token = [len(row) for row in assignments]
    return {
        "capacity": cap,
        "assignments": assignments,
        "counts": [cap] * e,
        "total_assignments": sum(per_token),
        "covered_tokens": sum(1 for c in per_token if c > 0),
        "coverage_rate": sum(1 for c in per_token if c > 0) / n,
        "mean_experts_per_token": sum(per_token) / n,
        "max_experts_per_token": max(per_token),
        "zero_expert_tokens": sum(1 for c in per_token if c == 0),
    }


def binomial_overflow_expectation(n: int, p: float, capacity: int) -> float:
    """X~Bin(n,p)일 때 E[max(X - capacity, 0)] (균일 독립 배정의 이론적 초과 배정 수)."""
    nn = _check_positive_int(n, "n")
    pp = _check_finite(p, "p")
    if not (0.0 < pp < 1.0):
        raise MoEError("p는 0과 1 사이여야 합니다")
    cap = _check_positive_int(capacity, "capacity")
    if cap >= nn:
        return 0.0
    log_p = math.log(pp)
    log_q = math.log1p(-pp)
    log_n_fact = math.lgamma(nn + 1)
    total = 0.0
    for x in range(cap + 1, nn + 1):
        log_prob = (
            log_n_fact
            - math.lgamma(x + 1)
            - math.lgamma(nn - x + 1)
            + x * log_p
            + (nn - x) * log_q
        )
        total += (x - cap) * math.exp(log_prob)
    return total


# ---------------------------------------------------------------------------
# Expert (2층 MLP) · MoE layer
# ---------------------------------------------------------------------------
class Expert:
    """tanh 은닉층 하나를 가진 2층 MLP expert: d_in → d_hidden → d_out."""

    def __init__(
        self,
        d_in: int,
        d_hidden: int,
        d_out: int | None = None,
        rng: random.Random | None = None,
    ) -> None:
        self.d_in = _check_positive_int(d_in, "d_in")
        self.d_hidden = _check_positive_int(d_hidden, "d_hidden")
        self.d_out = _check_positive_int(d_out if d_out is not None else d_in, "d_out")
        g = rng if rng is not None else random.Random(0)
        std1 = math.sqrt(2.0 / (self.d_in + self.d_hidden))
        std2 = math.sqrt(2.0 / (self.d_hidden + self.d_out))
        self.W1: Matrix = [
            [g.gauss(0.0, std1) for _ in range(self.d_in)] for _ in range(self.d_hidden)
        ]
        self.b1: Vector = [0.0] * self.d_hidden
        self.W2: Matrix = [
            [g.gauss(0.0, std2) for _ in range(self.d_hidden)] for _ in range(self.d_out)
        ]
        self.b2: Vector = [0.0] * self.d_out
        self.grad_W1: Matrix = _zeros(self.d_hidden, self.d_in)
        self.grad_b1: Vector = [0.0] * self.d_hidden
        self.grad_W2: Matrix = _zeros(self.d_out, self.d_hidden)
        self.grad_b2: Vector = [0.0] * self.d_out

    def forward(self, x: Sequence[float]) -> tuple[Vector, tuple[Vector, Vector]]:
        xv = _check_vector(x, "x", self.d_in)
        pre = [self.b1[j] + _dot(self.W1[j], xv) for j in range(self.d_hidden)]
        hidden = [math.tanh(z) for z in pre]
        out = [self.b2[k] + _dot(self.W2[k], hidden) for k in range(self.d_out)]
        cache = (xv, hidden)
        return out, cache

    def backward(self, grad_out: Sequence[float], cache: tuple[Vector, Vector]) -> Vector:
        go = _check_vector(grad_out, "grad_out", self.d_out)
        x, hidden = cache
        # y_k = b2_k + Σ_j W2[k][j]·a_j
        grad_a = [0.0] * self.d_hidden
        for k in range(self.d_out):
            gk = go[k]
            row_w2 = self.W2[k]
            row_g2 = self.grad_W2[k]
            for j in range(self.d_hidden):
                row_g2[j] += gk * hidden[j]
                grad_a[j] += gk * row_w2[j]
            self.grad_b2[k] += gk
        # a_j = tanh(z_j) → dz_j = grad_a_j · (1 − a_j²)
        grad_x = [0.0] * self.d_in
        for j in range(self.d_hidden):
            dz = grad_a[j] * (1.0 - hidden[j] * hidden[j])
            self.grad_b1[j] += dz
            row_w1 = self.W1[j]
            row_g1 = self.grad_W1[j]
            for i in range(self.d_in):
                row_g1[i] += dz * x[i]
                grad_x[i] += dz * row_w1[i]
        return grad_x

    def parameter_pairs(self) -> list[tuple[list[float] | Matrix, list[float] | Matrix]]:
        return [
            (self.W1, self.grad_W1),
            (self.b1, self.grad_b1),
            (self.W2, self.grad_W2),
            (self.b2, self.grad_b2),
        ]

    def num_parameters(self) -> int:
        return (
            self.d_in * self.d_hidden
            + self.d_hidden
            + self.d_hidden * self.d_out
            + self.d_out
        )

    def zero_grad(self) -> None:
        for row, grad in zip(self.W1, self.grad_W1):
            for i in range(len(row)):
                grad[i] = 0.0
        for i in range(self.d_hidden):
            self.grad_b1[i] = 0.0
        for row, grad in zip(self.W2, self.grad_W2):
            for i in range(len(row)):
                grad[i] = 0.0
        for i in range(self.d_out):
            self.grad_b2[i] = 0.0


class MoELayer:
    """E개 expert + top-k gate 한 층(수동 순전파/역전파).

    gate 가중치 self.gate (E×d)는 bias 없이 z = X·gateᵀ 로 계산한다.
    forward 반환은 y (N×d), 라우팅·버리기·보조 손실은 self.last에 남긴다.
    """

    def __init__(
        self,
        d_model: int,
        d_hidden: int,
        num_experts: int,
        top_k: int = 1,
        renormalize: bool = False,
        gate_init_std: float | None = None,
        aux_alpha: float = 0.0,
        seed: int = 0,
    ) -> None:
        self.d_model = _check_positive_int(d_model, "d_model")
        self.d_hidden = _check_positive_int(d_hidden, "d_hidden")
        self.num_experts = _check_positive_int(num_experts, "num_experts")
        self.top_k = _check_positive_int(top_k, "top_k")
        if self.top_k > self.num_experts:
            raise MoEError(f"top_k({self.top_k})는 num_experts({self.num_experts})보다 클 수 없습니다")
        self.renormalize = bool(renormalize)
        alpha = _check_finite(aux_alpha, "aux_alpha")
        if alpha < 0.0:
            raise MoEError("aux_alpha는 0 이상이어야 합니다")
        self.aux_alpha = alpha
        if gate_init_std is None:
            gate_init_std = 1.0 / math.sqrt(self.d_model)
        std = _check_finite(gate_init_std, "gate_init_std")
        if std < 0.0:
            raise MoEError("gate_init_std는 0 이상이어야 합니다")
        rng = random.Random(seed)
        self.gate: Matrix = [
            [rng.gauss(0.0, std) for _ in range(self.d_model)]
            for _ in range(self.num_experts)
        ]
        self.grad_gate: Matrix = _zeros(self.num_experts, self.d_model)
        self.experts: list[Expert] = [
            Expert(self.d_model, self.d_hidden, self.d_model, rng=rng)
            for _ in range(self.num_experts)
        ]
        self.last: dict[str, object] = {}
        self._cache: dict[str, object] | None = None

    # --- 파라미터 ---------------------------------------------------------
    def parameter_pairs(self) -> list[tuple[list[float] | Matrix, list[float] | Matrix]]:
        pairs: list[tuple[list[float] | Matrix, list[float] | Matrix]] = [
            (self.gate, self.grad_gate)
        ]
        for expert in self.experts:
            pairs.extend(expert.parameter_pairs())
        return pairs

    def expert_parameters(self) -> int:
        return self.experts[0].num_parameters()

    def num_parameters(self) -> int:
        return self.d_model * self.num_experts + sum(e.num_parameters() for e in self.experts)

    def active_parameters_per_token(self) -> int:
        """토큰 하나가 실제로 쓰는 파라미터: gate 전체 + top_k개 expert."""
        return self.d_model * self.num_experts + self.top_k * self.expert_parameters()

    def zero_grad(self) -> None:
        for row in self.grad_gate:
            for i in range(len(row)):
                row[i] = 0.0
        for expert in self.experts:
            expert.zero_grad()

    def gate_logits(self, X: Matrix) -> Matrix:
        matrix = _check_matrix(X, "X", self.d_model)
        return [[_dot(row, self.gate[e]) for e in range(self.num_experts)] for row in matrix]

    # --- 순전파 -----------------------------------------------------------
    def forward(
        self,
        X: Matrix,
        capacity_factor: float | None = None,
        drop_policy: str = "first",
        aux_alpha: float | None = None,
        dispatch_rng: random.Random | None = None,
    ) -> Matrix:
        matrix = _check_matrix(X, "X", self.d_model)
        n = len(matrix)
        alpha = self.aux_alpha if aux_alpha is None else _check_finite(aux_alpha, "aux_alpha")
        if alpha < 0.0:
            raise MoEError("aux_alpha는 0 이상이어야 합니다")

        logits = self.gate_logits(matrix)
        probs = [softmax(row) for row in logits]
        indices, weights = select_top_k(probs, self.top_k, self.renormalize)

        if capacity_factor is None:
            capacity = None
            kept = [[True] * len(row) for row in indices]
            dispatch: dict[str, object] | None = None
        else:
            capacity = compute_capacity(n, self.num_experts, self.top_k, capacity_factor)
            dispatch = token_choice_dispatch(
                indices, probs, capacity, policy=drop_policy, rng=dispatch_rng
            )
            kept = dispatch["kept"]  # type: ignore[assignment]

        out = _zeros(n, self.d_model)
        assignments: list[tuple[int, int, int, float, Vector, tuple[Vector, Vector]]] = []
        for t in range(n):
            for j, expert in enumerate(indices[t]):
                if not kept[t][j]:
                    continue
                expert_out, expert_cache = self.experts[expert].forward(matrix[t])
                w = weights[t][j]
                for k in range(self.d_model):
                    out[t][k] += w * expert_out[k]
                assignments.append((t, j, expert, w, expert_out, expert_cache))

        route_counts = load_counts(indices, self.num_experts)
        kept_indices = [
            [expert for j, expert in enumerate(indices[t]) if kept[t][j]] for t in range(n)
        ]
        kept_counts = load_counts(kept_indices, self.num_experts) if kept_indices else [0] * self.num_experts
        aux_loss = load_balancing_aux(probs, indices, alpha) if alpha > 0.0 else 0.0
        drop_total = sum(
            1
            for t in range(n)
            for j in range(len(indices[t]))
            if not kept[t][j]
        )
        tokens_fully_dropped = sum(
            1 for t in range(n) if indices[t] and not any(kept[t])
        )

        self.last = {
            "probs": probs,
            "indices": indices,
            "weights": weights,
            "kept": kept,
            "capacity": capacity,
            "route_counts": route_counts,
            "kept_counts": kept_counts,
            "assignments_total": sum(len(row) for row in indices),
            "kept_total": sum(kept_counts),
            "drop_total": drop_total,
            "drop_rate": drop_total / sum(len(row) for row in indices),
            "tokens_fully_dropped": tokens_fully_dropped,
            "aux_loss": aux_loss,
            "aux_alpha": alpha,
            "mean_gate_probs": mean_gate_probs(probs),
        }
        self._cache = {
            "X": matrix,
            "probs": probs,
            "indices": indices,
            "weights": weights,
            "kept": kept,
            "assignments": assignments,
            "alpha": alpha,
            "route_counts": route_counts,
        }
        return out

    # --- 역전파 -----------------------------------------------------------
    def backward(self, grad_y: Matrix) -> Matrix:
        if self._cache is None:
            raise MoEError("forward를 먼저 호출해야 합니다")
        gy = _check_matrix(grad_y, "grad_y", self.d_model)
        cache = self._cache
        X: Matrix = cache["X"]  # type: ignore[assignment]
        probs: Matrix = cache["probs"]  # type: ignore[assignment]
        indices: list[list[int]] = cache["indices"]  # type: ignore[assignment]
        weights: list[list[float]] = cache["weights"]  # type: ignore[assignment]
        kept: list[list[bool]] = cache["kept"]  # type: ignore[assignment]
        assignments = cache["assignments"]  # type: ignore[assignment]
        alpha = float(cache["alpha"])  # type: ignore[arg-type]
        route_counts: list[int] = cache["route_counts"]  # type: ignore[assignment]

        n = len(X)
        e = self.num_experts
        k = self.top_k
        if len(gy) != n:
            raise MoEError("grad_y의 토큰 수가 forward 때와 다릅니다")

        grad_X = _zeros(n, self.d_model)
        grad_w = [[0.0] * len(row) for row in indices]

        # expert 경로: y_t += w · Expert_e(x_t)
        for t, j, expert, w, expert_out, expert_cache in assignments:
            row_gy = gy[t]
            grad_w[t][j] = _dot(row_gy, expert_out)
            g_expert_out = [w * g for g in row_gy]
            gx = self.experts[expert].backward(g_expert_out, expert_cache)
            for i in range(self.d_model):
                grad_X[t][i] += gx[i]

        grad_p = _zeros(n, e)
        for t in range(n):
            idx = indices[t]
            if self.renormalize:
                mass = sum(probs[t][expert] for expert in idx)
                wsum = sum(grad_w[t][j] * weights[t][j] for j in range(len(idx)))
                for j, expert in enumerate(idx):
                    grad_p[t][expert] += (grad_w[t][j] - wsum) / mass
            else:
                for j, expert in enumerate(idx):
                    grad_p[t][expert] += grad_w[t][j]

        if alpha > 0.0:
            scale = alpha * e / (n * k)
            for t in range(n):
                row_gp = grad_p[t]
                for i in range(e):
                    row_gp[i] += scale * route_counts[i] / n

        # softmax 역전파 → gate 기울기와 X 기울기
        for t in range(n):
            p = probs[t]
            gp = grad_p[t]
            dot_pg = sum(p[i] * gp[i] for i in range(e))
            xt = X[t]
            for i in range(e):
                gz = p[i] * (gp[i] - dot_pg)
                if gz == 0.0:
                    continue
                grow = self.grad_gate[i]
                gate_row = self.gate[i]
                for j in range(self.d_model):
                    grow[j] += gz * xt[j]
                    grad_X[t][j] += gz * gate_row[j]
        return grad_X
