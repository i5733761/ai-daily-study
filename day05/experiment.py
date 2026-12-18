"""Day 05 실험 - Scaled Dot-Product Attention의 스케일과 Multi-Head Attention.

실험은 세 부분이다.

[1] 스케일 1/sqrt(d_k)가 왜 필요한가
    Q, K를 표준정규분포에서 뽑으면 q·k의 분산이 d_k만큼 커진다. 스케일을 쓰지 않으면
    (scale=1.0) d_k가 커질수록 logits가 커져 softmax가 한 키에 쏠리고(엔트로피 감소,
    최대 가중치 → 1), softmax 야코비안과 그를 지나는 기울기(dL/dS)가 0에 가까워진다.
    d_k = 4, 8, 16, 32, 64, 128에서 scaled(=1/sqrt(d_k))와 unscaled(=1.0)를 비교한다.

[2] Multi-Head Attention - head가 하나면 못 하는 일
    토큰 4개짜리 합성 과제를 만든다. 각 토큰은 내용(4차원) + 위치 one-hot(4차원)이고,
    목표는 각 위치 i에서 [이전 토큰(i-1)의 내용, 다음 토큰(i+1)의 내용]을 만드는 것이다.
    질의 위치 i는 가중치 분포를 하나만 가질 수 있으므로, 단일 head는 "이전"과 "다음"을
    한 분포로 섞어야 한다. 두 head면 하나는 이전, 하나는 다음을 맡고 출력 투영이 둘을
    분리해 낼 수 있다. h = 1, 2, 4와(각 d_k = 8, 4, 2) 시드 3개씩 Adam으로 학습해
    평가 MSE를 비교하고, h=2의 head별 어텐션 가중치가 실제로 갈라지는지 본다.

[3] 마스크와 순서
    - causal 마스크: i번째 질의는 0..i번째 키만 본다. 가중치 위쪽 삼각형이 0인지,
      미래 토큰을 흔들어도 과거 위치 출력이 변하지 않는지(누수 0), 역전파 기울기도
      미래로 흐르지 않는지 확인한다.
    - 마스크가 없으면 어텐션은 토큰 순서를 바꿔도 출력이 그대로 따라 바뀐다(순서
      등변성). 위치 인코딩을 더하면 이 성질이 깨지고 순서 정보가 들어온다.
    - head 수를 바꿔도 파라미터 수와 점수 계산량은 그대로라는 것도 확인한다.

실행:
    python3 day05/experiment.py
"""

from __future__ import annotations

import json
import math
import os
import random
from typing import Sequence

try:  # 패키지로 import 될 때
    from . import attention as at
    from .attention import AttentionError, Matrix, MultiHeadAttention, ScaledDotProductAttention
except ImportError:  # 스크립트로 단독 실행될 때
    import attention as at  # type: ignore[no-redef]
    from attention import (  # type: ignore[no-redef]
        AttentionError,
        Matrix,
        MultiHeadAttention,
        ScaledDotProductAttention,
    )

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULT_DIR = os.path.join(BASE_DIR, "results")
RESULT_PATH = os.path.join(RESULT_DIR, "day05_results.json")

# [1] 스케일 실험
SCALING_D_K = (4, 8, 16, 32, 64, 128)
SCALING_SEEDS = (0, 1, 2, 3, 4, 5, 6, 7)
SCALING_N = 8
SCALING_D_V = 8

# [2] Multi-Head 이중 조회 과제
LOOKUP_N = 4
LOOKUP_CONTENT = 4
LOOKUP_D_MODEL = LOOKUP_CONTENT + LOOKUP_N  # 내용 4 + 위치 one-hot 4 = 8
LOOKUP_HEAD_VALUES = (1, 2, 4)
LOOKUP_SEEDS = (0, 1, 2)
LOOKUP_STEPS = 400
LOOKUP_BATCH = 16
LOOKUP_LR = 0.02
LOOKUP_EVAL_EVERY = 50
LOOKUP_EVAL_N = 64
LOOKUP_EVAL_SEED = 2026
LOOKUP_TRAIN_SEED = 1000
LOOKUP_BETA1 = 0.9
LOOKUP_BETA2 = 0.999
LOOKUP_EPS = 1e-8

# [3] 마스크·순서 실험
MASK_SEQ_LEN = 6
MASK_D_MODEL = 8
MASK_HEADS = 2
MASK_SEED = 7
MASK_SEQUENCES = 32
MASK_HEAD_VALUES = (1, 2, 4)


# ---------------------------------------------------------------------------
# 요약 도우미
# ---------------------------------------------------------------------------
def mean(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("평균을 낼 값이 비어 있습니다")
    return sum(values) / len(values)


def std(values: Sequence[float]) -> float:
    """모집단 표준편차(ddof=0). 시드 사이의 흩어짐을 볼 때 쓴다."""
    if not values:
        raise ValueError("표준편차를 낼 값이 비어 있습니다")
    mu = mean(values)
    return math.sqrt(sum((value - mu) ** 2 for value in values) / len(values))


def variance(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("분산을 낼 값이 비어 있습니다")
    mu = mean(values)
    return sum((value - mu) ** 2 for value in values) / len(values)


def _random_matrix(rng: random.Random, rows: int, cols: int) -> Matrix:
    return [[rng.gauss(0.0, 1.0) for _ in range(cols)] for _ in range(rows)]


# ---------------------------------------------------------------------------
# 재귀 파라미터 도우미 (2차원 행렬과 1차원 bias 벡터를 모두 다룬다)
# ---------------------------------------------------------------------------
def _zeros_like(param: list[float] | Matrix) -> list[float] | Matrix:
    if param and isinstance(param[0], list):
        return [[0.0] * len(row) for row in param]  # type: ignore[union-attr]
    return [0.0] * len(param)


def _add_inplace(accumulator: list[float] | Matrix, source: list[float] | Matrix) -> None:
    if source and isinstance(source[0], list):
        for acc_row, src_row in zip(accumulator, source):  # type: ignore[arg-type]
            for i in range(len(acc_row)):
                acc_row[i] += src_row[i]
    else:
        for i in range(len(accumulator)):
            accumulator[i] += source[i]  # type: ignore[index, operator]


def _assign_like(target: list[float] | Matrix, source: list[float] | Matrix) -> None:
    if source and isinstance(source[0], list):
        for dst_row, src_row in zip(target, source):  # type: ignore[arg-type]
            for i in range(len(dst_row)):
                dst_row[i] = src_row[i]
    else:
        for i in range(len(target)):
            target[i] = source[i]  # type: ignore[index]


class Adam:
    """실험 학습용 작은 Adam. 모델의 (값, 기울기) 쌍을 재귀적으로 갱신한다."""

    def __init__(
        self,
        model: MultiHeadAttention,
        learning_rate: float = 0.02,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ) -> None:
        if not math.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate는 0보다 큰 유한한 값이어야 합니다")
        if not (0.0 <= beta1 < 1.0) or not (0.0 <= beta2 < 1.0):
            raise ValueError("beta1, beta2는 0 이상 1 미만이어야 합니다")
        if eps <= 0:
            raise ValueError("eps는 0보다 커야 합니다")
        self.model = model
        self.learning_rate = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.step_count = 0
        pairs = model.parameter_pairs()
        self.m = [_zeros_like(values) for values, _ in pairs]
        self.v = [_zeros_like(values) for values, _ in pairs]

    def step(self) -> None:
        self.step_count += 1
        bc1 = 1.0 - self.beta1**self.step_count
        bc2 = 1.0 - self.beta2**self.step_count
        for (values, grads), m, v in zip(self.model.parameter_pairs(), self.m, self.v):
            self._update(values, grads, m, v, self.learning_rate, bc1, bc2)

    def _update(
        self,
        values: list[float] | Matrix,
        grads: list[float] | Matrix,
        m: list[float] | Matrix,
        v: list[float] | Matrix,
        lr: float,
        bc1: float,
        bc2: float,
    ) -> None:
        if values and isinstance(values[0], list):
            for i in range(len(values)):
                self._update(values[i], grads[i], m[i], v[i], lr, bc1, bc2)  # type: ignore[arg-type]
            return
        for i in range(len(values)):
            g = grads[i]  # type: ignore[index]
            m[i] = self.beta1 * m[i] + (1.0 - self.beta1) * g  # type: ignore[index, operator]
            v[i] = self.beta2 * v[i] + (1.0 - self.beta2) * g * g  # type: ignore[index, operator]
            m_hat = m[i] / bc1  # type: ignore[index, operator]
            v_hat = v[i] / bc2  # type: ignore[index, operator]
            values[i] -= lr * m_hat / (math.sqrt(v_hat) + self.eps)  # type: ignore[index, operator]


# ---------------------------------------------------------------------------
# [1] 스케일 1/sqrt(d_k)
# ---------------------------------------------------------------------------
def _row_variance(values: Sequence[float]) -> float:
    """한 행(질의 하나가 모든 키에 준 점수)의 표본분산(n-1로 나눔)."""
    n = len(values)
    if n < 2:
        raise ValueError("표본분산은 값이 2개 이상이어야 합니다")
    mu = sum(values) / n
    return sum((value - mu) ** 2 for value in values) / (n - 1)


def _softmax_jacobian_norm(probs: Sequence[float]) -> float:
    """softmax 야코비안 J = diag(p) - p p^T 의 프로베니우스 노름.

    한 키에 쏠릴수록(one-hot) J → 0이 되어 softmax를 지나는 기울기가 사라진다.
    """
    sum_sq = sum(p * p for p in probs)
    sum_fourth = sum(p**4 for p in probs)
    diag_part = sum((p * (1.0 - p)) ** 2 for p in probs)
    off_diag = sum_sq * sum_sq - sum_fourth
    # one-hot에 가까우면 부동소수점 오차로 합이 아주 조금 음수가 될 수 있다.
    return math.sqrt(max(0.0, diag_part + off_diag))


def run_scaling_experiment(
    d_k_values: Sequence[int] = SCALING_D_K,
    seeds: Sequence[int] = SCALING_SEEDS,
    n_tokens: int = SCALING_N,
    d_v: int = SCALING_D_V,
) -> dict[str, object]:
    rows: list[dict[str, object]] = []
    example_rows: dict[str, dict[str, list[float]]] = {}

    for d_k in d_k_values:
        for scaled in (True, False):
            logit_vars: list[float] = []
            max_weights: list[float] = []
            entropies: list[float] = []
            effective_keys: list[float] = []
            jacobians: list[float] = []
            ds_rms_values: list[float] = []
            grad_rel_values: list[float] = []
            example: list[float] | None = None

            for index, seed in enumerate(seeds):
                rng = random.Random(seed * 1009 + d_k * 37)
                Q = _random_matrix(rng, n_tokens, d_k)
                K = _random_matrix(rng, n_tokens, d_k)
                V = _random_matrix(rng, n_tokens, d_v)
                dOut = _random_matrix(rng, n_tokens, d_v)

                layer = ScaledDotProductAttention(scale=None if scaled else 1.0)
                _, weights = layer.forward(Q, K, V)
                scale = layer.resolve_scale(d_k)

                row_vars: list[float] = []
                for i in range(n_tokens):
                    logits = [
                        scale * sum(Q[i][t] * K[j][t] for t in range(d_k))
                        for j in range(n_tokens)
                    ]
                    row_vars.append(_row_variance(logits))
                logit_vars.append(mean(row_vars))

                max_weights.append(mean([max(row) for row in weights]))
                row_entropies = [
                    -sum(p * math.log(p) for p in row if p > 0.0) for row in weights
                ]
                entropies.append(mean([h / math.log(n_tokens) for h in row_entropies]))
                effective_keys.append(mean([math.exp(h) for h in row_entropies]))
                jacobians.append(mean([_softmax_jacobian_norm(row) for row in weights]))

                # dL/dS: softmax를 지나 logits로 돌아간 기울기 (backward와 같은 식)
                dP = [
                    [
                        sum(dOut[i][t] * V[j][t] for t in range(d_v))
                        for j in range(n_tokens)
                    ]
                    for i in range(n_tokens)
                ]
                ds_rows: list[float] = []
                for i in range(n_tokens):
                    dot = sum(weights[i][j] * dP[i][j] for j in range(n_tokens))
                    ds = [weights[i][j] * (dP[i][j] - dot) for j in range(n_tokens)]
                    ds_rows.append(math.sqrt(sum(value * value for value in ds) / n_tokens))
                ds_rms_values.append(mean(ds_rows))

                dQ, _, _ = layer.backward(dOut)
                q_norm = math.sqrt(sum(x * x for row in Q for x in row))
                dq_norm = math.sqrt(sum(x * x for row in dQ for x in row))
                grad_rel_values.append(dq_norm / q_norm)

                if index == 0:
                    example = list(weights[0])

            scale_value = 1.0 / math.sqrt(d_k) if scaled else 1.0
            rows.append(
                {
                    "d_k": d_k,
                    "scaled": scaled,
                    "label": "scaled (1/√d_k)" if scaled else "unscaled (=1.0)",
                    "scale_value": scale_value,
                    "logit_var_mean": mean(logit_vars),
                    "logit_var_theory": d_k * scale_value * scale_value,
                    "max_weight_mean": mean(max_weights),
                    "entropy_normalized": mean(entropies),
                    "effective_keys_mean": mean(effective_keys),
                    "softmax_jacobian_norm": mean(jacobians),
                    "dS_rms_mean": mean(ds_rms_values),
                    "grad_relative_mean": mean(grad_rel_values),
                }
            )
            if example is not None:
                example_rows.setdefault(str(d_k), {})["scaled" if scaled else "unscaled"] = example

    return {
        "description": "scaled vs unscaled dot-product attention across d_k values",
        "problem": {
            "n_tokens": n_tokens,
            "d_v": d_v,
            "d_k_values": list(d_k_values),
            "seeds": list(seeds),
            "qk_distribution": "N(0, 1) independent entries",
            "logit_variance_note": "행 안 n개 logits의 표본분산(n-1). 이론값 = d_k * scale^2",
        },
        "rows": rows,
        "example_rows": example_rows,
    }


def format_scaling_table(experiment: dict) -> str:
    header = (
        f"{'d_k':>4} | {'방식':<18} | {'logit 분산':>11} | {'이론':>7} | "
        f"{'최대 가중치':>9} | {'정규화 엔트로피':>13} | {'유효 키 수':>9} | "
        f"{'softmax J':>9} | {'dS RMS':>8} | {'dQ/Q':>7}"
    )
    lines = [header, "-" * len(header)]
    for row in experiment["rows"]:
        lines.append(
            f"{row['d_k']:>4} | {row['label']:<18} | {row['logit_var_mean']:>11.3f} | "
            f"{row['logit_var_theory']:>7.1f} | {row['max_weight_mean']:>9.3f} | "
            f"{row['entropy_normalized']:>13.3f} | {row['effective_keys_mean']:>9.3f} | "
            f"{row['softmax_jacobian_norm']:>9.3f} | {row['dS_rms_mean']:>8.4f} | "
            f"{row['grad_relative_mean']:>7.4f}"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# [2] Multi-Head 이중 조회 과제
# ---------------------------------------------------------------------------
def make_lookup_sequence(rng: random.Random) -> tuple[Matrix, Matrix]:
    """토큰 4개짜리 이중 조회 과제 샘플 하나.

    X[i] = [내용 c_i (4차원), 위치 one-hot (4차원)]
    Y[i] = [c_{i-1} (앞 4차원), c_{i+1} (뒤 4차원)]  (위치는 4를 주기로 순환)
    """
    content = [[rng.gauss(0.0, 1.0) for _ in range(LOOKUP_CONTENT)] for _ in range(LOOKUP_N)]
    X = [
        content[i] + [1.0 if j == i else 0.0 for j in range(LOOKUP_N)]
        for i in range(LOOKUP_N)
    ]
    Y = [
        content[(i - 1) % LOOKUP_N] + content[(i + 1) % LOOKUP_N]
        for i in range(LOOKUP_N)
    ]
    return X, Y


def build_lookup_eval_set(n: int = LOOKUP_EVAL_N, seed: int = LOOKUP_EVAL_SEED) -> list[tuple[Matrix, Matrix]]:
    rng = random.Random(seed)
    return [make_lookup_sequence(rng) for _ in range(n)]


def mean_squared_error(model: MultiHeadAttention, sequences: Sequence[tuple[Matrix, Matrix]]) -> float:
    total = 0.0
    count = 0
    for X, Y in sequences:
        out, _ = model.forward(X)
        for pred_row, target_row in zip(out, Y):
            for a, b in zip(pred_row, target_row):
                total += (a - b) ** 2
                count += 1
    if count == 0:
        raise ValueError("평가할 시퀀스가 비어 있습니다")
    return total / count


def train_lookup_model(
    num_heads: int,
    seed: int,
    steps: int = LOOKUP_STEPS,
    batch_size: int = LOOKUP_BATCH,
    learning_rate: float = LOOKUP_LR,
    eval_every: int = LOOKUP_EVAL_EVERY,
    eval_sequences: Sequence[tuple[Matrix, Matrix]] | None = None,
) -> tuple[MultiHeadAttention, dict[str, object]]:
    """이중 조회 과제로 MultiHeadAttention 한 층을 Adam으로 학습한다."""
    if not isinstance(steps, int) or isinstance(steps, bool) or steps < 1:
        raise ValueError("steps는 1 이상의 정수여야 합니다")
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
        raise ValueError("batch_size는 1 이상의 정수여야 합니다")
    if eval_sequences is None:
        eval_sequences = build_lookup_eval_set()

    model = MultiHeadAttention(LOOKUP_D_MODEL, num_heads, bias=True, seed=seed)
    optimizer = Adam(
        model,
        learning_rate=learning_rate,
        beta1=LOOKUP_BETA1,
        beta2=LOOKUP_BETA2,
        eps=LOOKUP_EPS,
    )
    rng = random.Random(LOOKUP_TRAIN_SEED + seed)
    record_steps = [0]
    test_losses = [mean_squared_error(model, eval_sequences)]

    for step in range(1, steps + 1):
        accumulators = [_zeros_like(values) for values, _ in model.parameter_pairs()]
        for _ in range(batch_size):
            X, Y = make_lookup_sequence(rng)
            out, _ = model.forward(X)
            dY = [[0.0] * LOOKUP_D_MODEL for _ in range(LOOKUP_N)]
            for i in range(LOOKUP_N):
                for j in range(LOOKUP_D_MODEL):
                    diff = out[i][j] - Y[i][j]
                    # MSE의 기울기: 2*(pred-target) / (batch * 토큰 수 * 차원 수)
                    dY[i][j] = 2.0 * diff / (batch_size * LOOKUP_N * LOOKUP_D_MODEL)
            model.backward(dY)
            for (_, grads), acc in zip(model.parameter_pairs(), accumulators):
                _add_inplace(acc, grads)
        for (_, grads), acc in zip(model.parameter_pairs(), accumulators):
            _assign_like(grads, acc)
        optimizer.step()

        if step % eval_every == 0 or step == steps:
            record_steps.append(step)
            test_losses.append(mean_squared_error(model, eval_sequences))

    return model, {"record_steps": record_steps, "test_losses": test_losses}


def head_attention_summary(
    model: MultiHeadAttention,
    sequences: Sequence[tuple[Matrix, Matrix]],
) -> dict[str, object]:
    """헤드별 평균 어텐션 가중치와 prev/next 선택 비율.

    - prev_weight / next_weight: 각 행에서 '이전(i-1)' 키와 '다음(i+1)' 키에 준 가중치 평균
    - prev_match_rate / next_match_rate: 각 행의 최대 가중치 키가 prev / next인 비율
    """
    num_heads = model.num_heads
    n = LOOKUP_N
    weight_sum = [[[0.0] * n for _ in range(n)] for _ in range(num_heads)]
    prev_weight = [0.0] * num_heads
    next_weight = [0.0] * num_heads
    prev_match = [0] * num_heads
    next_match = [0] * num_heads
    rows = 0

    for X, _ in sequences:
        _, weights = model.forward(X)
        for h in range(num_heads):
            for i in range(n):
                row = weights[h][i]
                for j in range(n):
                    weight_sum[h][i][j] += row[j]
                prev_weight[h] += row[(i - 1) % n]
                next_weight[h] += row[(i + 1) % n]
                argmax = max(range(n), key=lambda j: row[j])
                if argmax == (i - 1) % n:
                    prev_match[h] += 1
                if argmax == (i + 1) % n:
                    next_match[h] += 1
        rows += n

    if rows == 0:
        raise ValueError("요약할 시퀀스가 비어 있습니다")
    sequence_count = rows // n
    return {
        "mean_weights": [
            [[weight_sum[h][i][j] / sequence_count for j in range(n)] for i in range(n)]
            for h in range(num_heads)
        ],
        "prev_weight": [value / rows for value in prev_weight],
        "next_weight": [value / rows for value in next_weight],
        "prev_match_rate": [value / rows for value in prev_match],
        "next_match_rate": [value / rows for value in next_match],
        "rows": rows,
    }


def single_head_ablation(
    model: MultiHeadAttention,
    sequences: Sequence[tuple[Matrix, Matrix]],
) -> dict[str, object]:
    """단일 head가 단순 혼합 하한(0.5)보다 낮게 나오는 이유를 확인하는 작은 진단.

    입력 X에는 내용 4차원 뒤에 위치 one-hot 4차원이 있다. 가중치가 내용에 따라 흔들리면
    위치 one-hot이 값(value) 채널을 통해 출력에 내용 의존 성분을 더한다. W_v에서 위치
    입력 행(4..7)을 0으로 지워 이 통로를 끊었을 때 MSE가 어떻게 변하는지 잰다.

    - weight_std_mean: 평가 시퀀스마다 어텐션 가중치가 흔들리는 정도(평균 표준편차)
    - no_position_value_mse: W_v의 위치 행을 0으로 지운 뒤의 MSE
    """
    original = mean_squared_error(model, sequences)
    samples: list[list[float]] = [[] for _ in range(LOOKUP_N * LOOKUP_N)]
    for X, _ in sequences:
        _, weights = model.forward(X)
        flat = [weights[0][i][j] for i in range(LOOKUP_N) for j in range(LOOKUP_N)]
        for index, value in enumerate(flat):
            samples[index].append(value)
    weight_std_mean = mean([std(sample) for sample in samples])

    saved_rows = [row[:] for row in model.W_v[LOOKUP_CONTENT:]]
    for row in model.W_v[LOOKUP_CONTENT:]:
        for j in range(len(row)):
            row[j] = 0.0
    try:
        ablated = mean_squared_error(model, sequences)
    finally:
        for row, saved in zip(model.W_v[LOOKUP_CONTENT:], saved_rows):
            row[:] = saved
    return {
        "original_mse": original,
        "no_position_value_mse": ablated,
        "weight_std_mean": weight_std_mean,
    }


def run_lookup_experiment(
    head_values: Sequence[int] = LOOKUP_HEAD_VALUES,
    seeds: Sequence[int] = LOOKUP_SEEDS,
    steps: int = LOOKUP_STEPS,
    eval_sequences: Sequence[tuple[Matrix, Matrix]] | None = None,
) -> dict[str, object]:
    if eval_sequences is None:
        eval_sequences = build_lookup_eval_set()
    baseline = mean([value * value for _, Y in eval_sequences for row in Y for value in row])

    rows: list[dict[str, object]] = []
    for num_heads in head_values:
        runs: list[dict[str, object]] = []
        models: list[MultiHeadAttention] = []
        for seed in seeds:
            model, history = train_lookup_model(
                num_heads,
                seed,
                steps=steps,
                eval_sequences=eval_sequences,
            )
            models.append(model)
            runs.append(
                {
                    "seed": seed,
                    "final_test_mse": history["test_losses"][-1],
                    "record_steps": history["record_steps"],
                    "test_losses": history["test_losses"],
                }
            )
        steps_common = runs[0]["record_steps"]
        curve_mean = [
            mean([run["test_losses"][i] for run in runs]) for i in range(len(steps_common))
        ]
        curve_std = [
            std([run["test_losses"][i] for run in runs]) for i in range(len(steps_common))
        ]
        head_summary = None
        if num_heads == 2:
            head_summary = head_attention_summary(models[0], eval_sequences)
            head_summary["seed"] = seeds[0]
        single_head = None
        if num_heads == 1:
            single_head = single_head_ablation(models[0], eval_sequences)
            single_head["seed"] = seeds[0]
        rows.append(
            {
                "num_heads": num_heads,
                "d_k": LOOKUP_D_MODEL // num_heads,
                "num_parameters": models[0].num_parameters(),
                "final_test_mse_mean": mean([run["final_test_mse"] for run in runs]),
                "final_test_mse_std": std([run["final_test_mse"] for run in runs]),
                "per_seed_final": [run["final_test_mse"] for run in runs],
                "record_steps": list(steps_common),
                "curve_test_mse_mean": curve_mean,
                "curve_test_mse_std": curve_std,
                "head_summary_2heads": head_summary,
                "single_head_ablation": single_head,
            }
        )

    return {
        "description": "dual lookup task: attend to previous and next token at once",
        "problem": {
            "n_tokens": LOOKUP_N,
            "content_dim": LOOKUP_CONTENT,
            "d_model": LOOKUP_D_MODEL,
            "steps": steps,
            "batch_size": LOOKUP_BATCH,
            "learning_rate": LOOKUP_LR,
            "eval_size": len(eval_sequences),
            "baseline_mse": baseline,
            "seeds": list(seeds),
            "optimizer": "Adam(beta1=0.9, beta2=0.999, eps=1e-8)",
            "target": "Y[i] = [content_{i-1}, content_{i+1}]",
        },
        "rows": rows,
    }


def format_lookup_table(experiment: dict) -> str:
    problem = experiment["problem"]
    header = (
        f"{'heads':>5} | {'d_k':>3} | {'파라미터':>7} | {'최종 평가 MSE':>19} | "
        f"{'시드별':<24} | {'head 상태':<32}"
    )
    lines = [
        f"  기준선(0 예측) MSE {problem['baseline_mse']:.3f}, "
        f"{problem['steps']}스텝, 배치 {problem['batch_size']}, lr {problem['learning_rate']}, "
        f"평가 {problem['eval_size']}시퀀스",
        header,
        "-" * len(header),
    ]
    for row in experiment["rows"]:
        seeds_text = ", ".join(f"{v:.5f}" for v in row["per_seed_final"])
        summary = ""
        if row["head_summary_2heads"] is not None:
            hs = row["head_summary_2heads"]
            parts = []
            for h in range(len(hs["prev_weight"])):
                parts.append(
                    f"h{h}: prev {hs['prev_weight'][h]:.2f}/next {hs['next_weight'][h]:.2f}"
                )
            summary = "; ".join(parts)
        lines.append(
            f"{row['num_heads']:>5} | {row['d_k']:>3} | {row['num_parameters']:>7} | "
            f"{row['final_test_mse_mean']:>8.5f} ± {row['final_test_mse_std']:<7.5f} | "
            f"{seeds_text:<24} | {summary:<32}"
        )
    for row in experiment["rows"]:
        single = row.get("single_head_ablation")
        if single is not None:
            lines.append(
                "  단일 head 진단(seed "
                f"{single['seed']}): 원래 MSE {single['original_mse']:.4f}, "
                f"W_v 위치 행을 0으로 지우면 {single['no_position_value_mse']:.4f} "
                f"(가중치 시퀀스 간 표준편차 평균 {single['weight_std_mean']:.4f})"
            )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# [3] 마스크와 순서
# ---------------------------------------------------------------------------
def run_mask_experiment(seed: int = MASK_SEED) -> dict[str, object]:
    n = MASK_SEQ_LEN
    d = MASK_D_MODEL
    num_heads = MASK_HEADS
    rng = random.Random(seed)
    X = _random_matrix(rng, n, d)

    full = MultiHeadAttention(d, num_heads, causal=False, bias=True, seed=seed)
    causal = MultiHeadAttention(d, num_heads, causal=True, bias=True, seed=seed)
    out_full, weights_full = full.forward(X)
    out_causal, weights_causal = causal.forward(X)

    # 1) causal 마스크: 위쪽 삼각형(미래 키)은 정확히 0, 각 행 합은 1
    upper_violation = max(
        abs(weights_causal[h][i][j])
        for h in range(num_heads)
        for i in range(n)
        for j in range(n)
        if j > i
    )
    row_sum_error = max(
        abs(sum(weights_causal[h][i]) - 1.0)
        for h in range(num_heads)
        for i in range(n)
    )

    # 2) 미래 토큰을 흔들었을 때 과거 위치의 출력이 변하는가 (누수)
    leakage_full: list[float] = []
    leakage_causal: list[float] = []
    for j in range(1, n):
        perturbed = [list(row) for row in X]
        perturbed[j] = [X[j][t] + 1.0 for t in range(d)]
        out_full_p, _ = full.forward(perturbed)
        out_causal_p, _ = causal.forward(perturbed)
        leakage_full.append(
            max(
                abs(out_full_p[i][t] - out_full[i][t])
                for i in range(j)
                for t in range(d)
            )
        )
        leakage_causal.append(
            max(
                abs(out_causal_p[i][t] - out_causal[i][t])
                for i in range(j)
                for t in range(d)
            )
        )

    # 3) 기울기도 미래로 흐르지 않는가: dOut을 0번 행에만 준다
    dOut = [[1.0 if i == 0 else 0.0 for _ in range(d)] for i in range(n)]
    causal.forward(X)
    dX_causal = causal.backward(dOut)
    full.forward(X)
    dX_full = full.backward(dOut)
    grad_leakage_causal = max(abs(dX_causal[i][t]) for i in range(1, n) for t in range(d))
    grad_leakage_full = max(abs(dX_full[i][t]) for i in range(1, n) for t in range(d))

    # 4) 순서 등변성: 토큰을 뒤섞으면 출력도 같은 순서로 뒤섞인다 (마스크 없음)
    perm = list(range(n))
    random.Random(seed + 1).shuffle(perm)
    X_perm = [list(X[perm[i]]) for i in range(n)]
    out_perm, weights_perm = full.forward(X_perm)
    permutation_output_error = max(
        abs(out_perm[i][t] - out_full[perm[i]][t]) for i in range(n) for t in range(d)
    )
    permutation_weight_error = max(
        abs(weights_perm[h][i][j] - weights_full[h][perm[i]][perm[j]])
        for h in range(num_heads)
        for i in range(n)
        for j in range(n)
    )

    # 5) 위치 인코딩을 더하면 순서를 구분하게 된다
    pe = at.sinusoidal_positional_encoding(n, d)
    X_pe = [[X[i][t] + pe[i][t] for t in range(d)] for i in range(n)]
    X_pe_perm = [[X[perm[i]][t] + pe[i][t] for t in range(d)] for i in range(n)]
    out_pe, _ = full.forward(X_pe)
    out_pe_perm, _ = full.forward(X_pe_perm)
    pe_permutation_error = max(
        abs(out_pe_perm[i][t] - out_pe[perm[i]][t]) for i in range(n) for t in range(d)
    )
    pe_effect = mean(
        [abs(out_pe[i][t] - out_full[i][t]) for i in range(n) for t in range(d)]
    )

    # 6) 평균 어텐션 가중치 (그림용): 임의 시퀀스 MASK_SEQUENCES개 평균
    avg_causal = [[[0.0] * n for _ in range(n)] for _ in range(num_heads)]
    avg_full = [[[0.0] * n for _ in range(n)] for _ in range(num_heads)]
    seq_rng = random.Random(seed + 2)
    for _ in range(MASK_SEQUENCES):
        Xs = _random_matrix(seq_rng, n, d)
        _, wc = causal.forward(Xs)
        _, wf = full.forward(Xs)
        for h in range(num_heads):
            for i in range(n):
                for j in range(n):
                    avg_causal[h][i][j] += wc[h][i][j] / MASK_SEQUENCES
                    avg_full[h][i][j] += wf[h][i][j] / MASK_SEQUENCES

    # 7) head 수와 파라미터 수·점수 계산량
    head_cost: list[dict[str, object]] = []
    for heads in MASK_HEAD_VALUES:
        if d % heads != 0:
            continue
        layer = MultiHeadAttention(d, heads, bias=True, seed=0)
        head_cost.append(
            {
                "num_heads": heads,
                "d_k": d // heads,
                "num_parameters": layer.num_parameters(),
                "score_multiplications": heads * n * n * (d // heads),
            }
        )

    return {
        "description": "causal mask leakage, permutation equivariance, positional encoding, head cost",
        "problem": {
            "seq_len": n,
            "d_model": d,
            "num_heads": num_heads,
            "seed": seed,
            "num_sequences_for_avg_weights": MASK_SEQUENCES,
        },
        "causal": {
            "upper_triangle_max_abs_weight": upper_violation,
            "row_sum_max_abs_error": row_sum_error,
            "leakage_no_mask_mean": mean(leakage_full),
            "leakage_causal_max": max(leakage_causal),
            "leakage_full_by_pos": leakage_full,
            "leakage_causal_by_pos": leakage_causal,
            "grad_leakage_no_mask": grad_leakage_full,
            "grad_leakage_causal": grad_leakage_causal,
        },
        "permutation": {
            "permutation": perm,
            "output_equivariance_error": permutation_output_error,
            "weight_equivariance_error": permutation_weight_error,
            "with_pe_permutation_error": pe_permutation_error,
            "with_pe_effect_mean_abs": pe_effect,
        },
        "head_cost": head_cost,
        "average_weights_causal": avg_causal,
        "average_weights_full": avg_full,
    }


def format_mask_table(experiment: dict) -> str:
    c = experiment["causal"]
    p = experiment["permutation"]
    lines = [
        "[3a] causal 마스크",
        f"  위쪽 삼각형(미래 키) 가중치 최대 절댓값 : {c['upper_triangle_max_abs_weight']:.6f}",
        f"  각 행 합의 1과의 최대 오차             : {c['row_sum_max_abs_error']:.2e}",
        f"  미래 토큰 섭동 시 과거 출력 누수(평균)  : 마스크 없음 {c['leakage_no_mask_mean']:.4f} / causal {c['leakage_causal_max']:.6f}",
        f"  역전파 기울기의 미래 누수               : 마스크 없음 {c['grad_leakage_no_mask']:.4f} / causal {c['grad_leakage_causal']:.6f}",
        "",
        "[3b] 순서 등변성과 위치 인코딩",
        f"  마스크 없음 · 토큰 뒤섞기 출력 오차     : {p['output_equivariance_error']:.2e}",
        f"  마스크 없음 · 가중치 뒤섞기 오차        : {p['weight_equivariance_error']:.2e}",
        f"  위치 인코딩 추가 · 뒤섞기 출력 오차     : {p['with_pe_permutation_error']:.4f}",
        f"  위치 인코딩 추가로 출력이 바뀐 정도(평균): {p['with_pe_effect_mean_abs']:.4f}",
        "",
        "[3c] head 수에 따른 비용 (d_model=8, 토큰 6개)",
    ]
    header = f"  {'heads':>5} | {'d_k':>3} | {'파라미터':>7} | {'점수 곱셈 수(head*n^2*d_k)':>24}"
    lines.append(header)
    lines.append("  " + "-" * (len(header) - 2))
    for row in experiment["head_cost"]:
        lines.append(
            f"  {row['num_heads']:>5} | {row['d_k']:>3} | {row['num_parameters']:>7} | "
            f"{row['score_multiplications']:>24}"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 저장
# ---------------------------------------------------------------------------
def _round(value: float, digits: int = 6) -> float | None:
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return round(value, digits)


def _clean(obj: object) -> object:
    """JSON에 넣을 수 있게 NaN/inf를 null로 바꾸고 실수를 반올림한다."""
    if isinstance(obj, dict):
        return {key: _clean(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [_clean(value) for value in obj]
    if isinstance(obj, (int, float)) and not isinstance(obj, bool):
        return _round(obj)
    return obj


def save_results(
    scaling_experiment: dict,
    lookup_experiment: dict,
    mask_experiment: dict,
    path: str = RESULT_PATH,
) -> str:
    payload = {
        "scaling_experiment": scaling_experiment,
        "lookup_experiment": lookup_experiment,
        "mask_experiment": mask_experiment,
    }
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(_clean(payload), fh, ensure_ascii=False, indent=2)
    return path


def main() -> None:
    print("[1] 스케일 1/sqrt(d_k): scaled vs unscaled")
    print(
        f"    Q, K ~ N(0,1), 토큰 {SCALING_N}개, d_v {SCALING_D_V}, "
        f"d_k {list(SCALING_D_K)}, 시드 {list(SCALING_SEEDS)}개 평균"
    )
    print()
    scaling_experiment = run_scaling_experiment()
    print(format_scaling_table(scaling_experiment))
    print()

    print("[2] Multi-Head 이중 조회 과제: h=1(하나의 분포) vs h=2,4(여러 분포)")
    print()
    lookup_experiment = run_lookup_experiment()
    print(format_lookup_table(lookup_experiment))
    print()

    print("[3] causal 마스크 · 순서 등변성 · head 비용")
    print()
    mask_experiment = run_mask_experiment()
    print(format_mask_table(mask_experiment))
    print()

    path = save_results(scaling_experiment, lookup_experiment, mask_experiment)
    print(f"결과 저장: {os.path.relpath(path, os.getcwd())}")


if __name__ == "__main__":
    main()
