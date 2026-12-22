"""Day 09 실험 3 - 위치 전용 attention head로 상대 오프셋 과제를 학습한다.

위치 인코딩(어떤 방식이든)이 "질의 위치 i가 몇 칸 앞의 키 j = i - offset을 봐야 한다"는
**상대 오프셋**을 표현할 수 있는지, 그리고 학습한 길이(L_train)보다 긴 시퀀스로 외삽할 수
있는지 직접 재는 작은 실험 장치다. 내용(content)은 넣지 않고 **위치만 가진 단일 head**로
점수

    score(i, j) = <query_i, key_j> / sqrt(d_model),    j <= i (causal)

를 만들고, 각 질의 i >= offset에 대해 정답 키 i - offset에 대한 교차 엔트로피를 최소화한다.
(내용이 빠진 통제된 탐침이라, 실제 Transformer처럼 내용과 위치가 상호작용하는 효과는
빼고 위치 인코딩 자체의 상대 위치 표현력만 본다.)

비교하는 인코딩 방식 다섯 가지:

    none               위치 정보 없음. 질의·키는 학습된 고정 벡터 하나 (점수가 모든 키에 동일)
    learned_absolute   위치마다 질의·키 벡터를 따로 학습하는 절대 위치 표 (길이 L_train개)
    sinusoidal         PE(i) (base=10000)를 d_model x d_model 선형 투영 W_q, W_k로 점수에 넣음
    sinusoidal_block   같은 PE(i)지만 주파수 쌍별 2x2 블록 변환만 허용(상대 위치 구조 보존)
    rope               학습된 두 벡터 u, v를 위치 i, j로 각각 회전한 것을 질의·키로 씀

역전파는 모두 손으로 구현했고, 테스트에서 수치 미분과 좌표별로 대조한다.

실행 예:
    python3 day09/probe.py
"""

from __future__ import annotations

import math
import os
import random
import sys
from typing import Iterable, Sequence

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:  # 스크립트로 단독 실행될 때 day09/positional을 찾기 위해
    sys.path.insert(0, _ROOT)

try:  # 패키지로 import 될 때
    from .positional import (
        DEFAULT_BASE,
        PositionalError,
        rotate_vector,
        rotate_vector_inverse,
        sinusoidal_encoding,
    )
except ImportError:  # 저장소 루트가 sys.path에 있을 때 (python3 -m pytest 등)
    from positional import (  # type: ignore[no-redef]
        DEFAULT_BASE,
        PositionalError,
        rotate_vector,
        rotate_vector_inverse,
        sinusoidal_encoding,
    )

SCHEMES = ("none", "learned_absolute", "sinusoidal", "sinusoidal_block", "rope")

SCHEME_LABELS = {
    "none": "위치 없음 (none)",
    "learned_absolute": "학습 절대 위치 (learned absolute)",
    "sinusoidal": "Sinusoidal (전차원 투영)",
    "sinusoidal_block": "Sinusoidal (쌍별 2x2 블록)",
    "rope": "RoPE (회전)",
}


class ProbeError(ValueError):
    """위치 전용 attention head의 인자나 입력이 약속과 다를 때 발생한다."""


# ---------------------------------------------------------------------------
# 입력 검증 / 작은 도우미
# ---------------------------------------------------------------------------
def _check_positive_int(value: object, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ProbeError(f"{name}는 1 이상의 정수여야 합니다 (받은 값: {value!r})")
    return value


def _check_offset(offset: object, length: int) -> int:
    if not isinstance(offset, int) or isinstance(offset, bool):
        raise ProbeError(f"offset은 정수여야 합니다 (받은 값: {offset!r})")
    if offset < 1 or offset >= length:
        raise ProbeError(
            f"offset은 1 이상 length({length}) 미만이어야 합니다 (받은 값: {offset})"
        )
    return offset


def _zeros_like(obj: object) -> object:
    if isinstance(obj, list):
        return [_zeros_like(value) for value in obj]
    return 0.0


def _count_values(obj: object) -> int:
    if isinstance(obj, list):
        return sum(_count_values(value) for value in obj)
    return 1


def _zero_in_place(obj: object) -> None:
    if isinstance(obj, list):
        if obj and isinstance(obj[0], list):
            for row in obj:
                _zero_in_place(row)
        else:
            for index in range(len(obj)):
                obj[index] = 0.0  # type: ignore[index]


def _sum_squares(obj: object) -> float:
    if isinstance(obj, list):
        return sum(_sum_squares(value) for value in obj)
    return float(obj) * float(obj)  # type: ignore[arg-type]


def _add_scaled(dst: list[float], src: Sequence[float], scale: float) -> None:
    for index, value in enumerate(src):
        dst[index] += scale * value


def _softmax_row(values: Sequence[float]) -> list[float]:
    top = max(values)
    exps = [math.exp(value - top) for value in values]
    total = sum(exps)
    return [value / total for value in exps]


def _mat_vec(W: Sequence[Sequence[float]], x: Sequence[float]) -> list[float]:
    return [sum(w * xi for w, xi in zip(row, x)) for row in W]


def _xavier_matrix(rng: random.Random, d_model: int, scale: float) -> list[list[float]]:
    return [[rng.gauss(0.0, scale) for _ in range(d_model)] for _ in range(d_model)]


# ---------------------------------------------------------------------------
# 위치 전용 attention head
# ---------------------------------------------------------------------------
class PositionOnlyHead:
    """위치만으로 causal attention 점수를 만드는 단일 head.

    파라미터는 scheme에 따라 다르다.
      - none: u, v (d_model) — 위치와 무관한 질의·키 벡터
      - learned_absolute: Q_table, K_table (train_length x d_model)
      - sinusoidal: W_q, W_k (d_model x d_model), 질의·키 = W PE(pos)
      - sinusoidal_block: W_q, W_k (d_model/2 x 4) — 주파수 쌍별 2x2 행렬 [w00,w01,w10,w11]
      - rope: u, v (d_model) — 위치 pos로 회전한 rotate(u, pos), rotate(v, pos)
    """

    def __init__(
        self,
        scheme: str,
        d_model: int,
        train_length: int,
        seed: int = 0,
        base: float = DEFAULT_BASE,
    ) -> None:
        if scheme not in SCHEMES:
            raise ProbeError(f"알 수 없는 scheme입니다: {scheme!r} (가능: {', '.join(SCHEMES)})")
        self.scheme = scheme
        self.d_model = _check_positive_int(d_model, "d_model")
        self.train_length = _check_positive_int(train_length, "train_length")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ProbeError(f"seed는 정수여야 합니다 (받은 값: {seed!r})")
        if isinstance(base, bool) or not isinstance(base, (int, float)) or not math.isfinite(float(base)) or float(base) <= 0.0:
            raise ProbeError(f"base는 0보다 큰 유한한 실수여야 합니다 (받은 값: {base!r})")
        self.base = float(base)
        self.seed = seed
        if scheme in ("sinusoidal", "sinusoidal_block", "rope") and self.d_model % 2 != 0:
            raise ProbeError(f"{scheme}는 짝수 d_model이 필요합니다 (받은 값: {self.d_model})")

        rng = random.Random(seed)
        d = self.d_model
        self._pe_cache: dict[int, list[list[float]]] = {}

        if scheme == "none":
            self.u = [rng.gauss(0.0, 0.5) for _ in range(d)]
            self.v = [rng.gauss(0.0, 0.5) for _ in range(d)]
            self.gu = [0.0] * d
            self.gv = [0.0] * d
        elif scheme == "learned_absolute":
            self.Q_table = [[rng.gauss(0.0, 0.5) for _ in range(d)] for _ in range(self.train_length)]
            self.K_table = [[rng.gauss(0.0, 0.5) for _ in range(d)] for _ in range(self.train_length)]
            self.gQ = [[0.0] * d for _ in range(self.train_length)]
            self.gK = [[0.0] * d for _ in range(self.train_length)]
        elif scheme == "sinusoidal":
            self.Wq = _xavier_matrix(rng, d, 0.5)
            self.Wk = _xavier_matrix(rng, d, 0.5)
            self.gWq = [[0.0] * d for _ in range(d)]
            self.gWk = [[0.0] * d for _ in range(d)]
        elif scheme == "sinusoidal_block":
            pairs = d // 2
            self.Wq = [[1.0, 0.0, 0.0, 1.0] for _ in range(pairs)]
            self.Wk = [[1.0, 0.0, 0.0, 1.0] for _ in range(pairs)]
            for block in (self.Wq, self.Wk):
                for p in range(pairs):
                    for index in range(4):
                        block[p][index] += rng.gauss(0.0, 0.1)
            self.gWq = [[0.0] * 4 for _ in range(pairs)]
            self.gWk = [[0.0] * 4 for _ in range(pairs)]
        else:  # rope
            self.u = [rng.gauss(0.0, 0.5) for _ in range(d)]
            self.v = [rng.gauss(0.0, 0.5) for _ in range(d)]
            self.gu = [0.0] * d
            self.gv = [0.0] * d

    # -- 파라미터 -----------------------------------------------------------
    def parameter_pairs(self) -> list[tuple[object, object]]:
        if self.scheme in ("none", "rope"):
            return [(self.u, self.gu), (self.v, self.gv)]
        if self.scheme == "learned_absolute":
            return [(self.Q_table, self.gQ), (self.K_table, self.gK)]
        if self.scheme in ("sinusoidal", "sinusoidal_block"):
            return [(self.Wq, self.gWq), (self.Wk, self.gWk)]
        raise ProbeError(f"알 수 없는 scheme입니다: {self.scheme!r}")

    def num_parameters(self) -> int:
        return sum(_count_values(values) for values, _ in self.parameter_pairs())

    def zero_grad(self) -> None:
        for _, grads in self.parameter_pairs():
            _zero_in_place(grads)

    def gradient_norm(self) -> float:
        return math.sqrt(sum(_sum_squares(grads) for _, grads in self.parameter_pairs()))

    # -- 순전파 -------------------------------------------------------------
    def _check_length(self, length: object) -> int:
        length = _check_positive_int(length, "length")
        if self.scheme == "learned_absolute" and length > self.train_length:
            raise ProbeError(
                f"learned_absolute는 학습한 위치 표 범위 밖(length={length} > "
                f"train_length={self.train_length})을 표현할 수 없습니다"
            )
        return length

    def _pe(self, length: int) -> list[list[float]]:
        if length not in self._pe_cache:
            self._pe_cache[length] = sinusoidal_encoding(length, self.d_model, self.base)
        return self._pe_cache[length]

    def _block_projection(self, pe_row: Sequence[float], block: Sequence[Sequence[float]]) -> list[float]:
        out = [0.0] * self.d_model
        for p in range(self.d_model // 2):
            w = block[p]
            s = pe_row[2 * p]
            c = pe_row[2 * p + 1]
            out[2 * p] = w[0] * s + w[1] * c
            out[2 * p + 1] = w[2] * s + w[3] * c
        return out

    def _qk(self, length: int) -> tuple[list[list[float]], list[list[float]]]:
        """질의 q_i (i=0..length-1)와 키 k_j 목록."""
        if self.scheme == "none":
            return [list(self.u) for _ in range(length)], [list(self.v) for _ in range(length)]
        if self.scheme == "learned_absolute":
            return [list(self.Q_table[i]) for i in range(length)], [list(self.K_table[j]) for j in range(length)]
        if self.scheme == "sinusoidal":
            pe = self._pe(length)
            q = [_mat_vec(self.Wq, pe[i]) for i in range(length)]
            k = [_mat_vec(self.Wk, pe[j]) for j in range(length)]
            return q, k
        if self.scheme == "sinusoidal_block":
            pe = self._pe(length)
            q = [self._block_projection(pe[i], self.Wq) for i in range(length)]
            k = [self._block_projection(pe[j], self.Wk) for j in range(length)]
            return q, k
        # rope
        q = [rotate_vector(self.u, i, self.base) for i in range(length)]
        k = [rotate_vector(self.v, j, self.base) for j in range(length)]
        return q, k

    def causal_scores(self, length: int) -> list[list[float]]:
        """causal 점수: 행 i는 j = 0..i에 대한 점수 (길이 i+1)만 담는다."""
        length = self._check_length(length)
        q, k = self._qk(length)
        inv_sqrt = 1.0 / math.sqrt(self.d_model)
        scores: list[list[float]] = []
        for i in range(length):
            qi = q[i]
            scores.append([
                sum(a * b for a, b in zip(qi, k[j])) * inv_sqrt for j in range(i + 1)
            ])
        return scores

    # -- 평가 -------------------------------------------------------------
    def evaluate(self, length: int, offset: int) -> dict[str, object]:
        """정답 키 i-offset 기준 교차 엔트로피·정확도·정답 키 가중치를 잰다."""
        length = self._check_length(length)
        offset = _check_offset(offset, length)
        scores = self.causal_scores(length)
        total_ce = 0.0
        correct = 0
        target_weight_sum = 0.0
        per_position: list[dict[str, object]] = []
        count = length - offset
        for i in range(offset, length):
            probs = _softmax_row(scores[i])
            target = i - offset
            total_ce += -math.log(max(probs[target], 1e-300))
            top_key = max(range(i + 1), key=lambda j: probs[j])
            hit = top_key == target
            correct += 1 if hit else 0
            target_weight_sum += probs[target]
            per_position.append(
                {
                    "query_position": i,
                    "target": target,
                    "top_key": top_key,
                    "weight_on_target": probs[target],
                    "correct": hit,
                }
            )
        return {
            "length": length,
            "offset": offset,
            "ce": total_ce / count,
            "accuracy": correct / count,
            "mean_target_weight": target_weight_sum / count,
            "per_position": per_position,
        }

    # -- 역전파 -------------------------------------------------------------
    def loss_and_backward(self, length: int, offset: int) -> dict[str, float]:
        """평균 교차 엔트로피를 계산하고 파라미터 기울기를 누적한다.

        손실 = (1/(L-offset)) sum_{i=offset}^{L-1} -log softmax(scores_i)[i-offset]
        """
        length = self._check_length(length)
        offset = _check_offset(offset, length)
        q, k = self._qk(length)
        d = self.d_model
        inv_sqrt = 1.0 / math.sqrt(d)
        count = length - offset
        total_ce = 0.0
        correct = 0
        target_weight_sum = 0.0

        pe = self._pe(length) if self.scheme in ("sinusoidal", "sinusoidal_block") else None

        for i in range(offset, length):
            qi = q[i]
            row_scores = [sum(a * b for a, b in zip(qi, k[j])) * inv_sqrt for j in range(i + 1)]
            probs = _softmax_row(row_scores)
            target = i - offset
            total_ce += -math.log(max(probs[target], 1e-300))
            top_key = max(range(i + 1), key=lambda j: probs[j])
            correct += 1 if top_key == target else 0
            target_weight_sum += probs[target]

            # dL/dscore(i, j) = (prob_j - onehot_j) / count
            ds_list = [(probs[j] - (1.0 if j == target else 0.0)) / count for j in range(i + 1)]
            # 스케일 1/sqrt(d)까지 접은 값: dL/d<q_i, k_j>
            coeff = [value * inv_sqrt for value in ds_list]

            if self.scheme == "none":
                for j in range(i + 1):
                    c = coeff[j]
                    _add_scaled(self.gu, k[j], c)
                    _add_scaled(self.gv, qi, c)
            elif self.scheme == "learned_absolute":
                for j in range(i + 1):
                    c = coeff[j]
                    _add_scaled(self.gQ[i], k[j], c)
                    _add_scaled(self.gK[j], qi, c)
            elif self.scheme == "sinusoidal":
                assert pe is not None
                dq = [0.0] * d
                for j in range(i + 1):
                    c = coeff[j]
                    _add_scaled(dq, k[j], c)
                    row_j = self.gWk
                    pe_j = pe[j]
                    q_i = qi
                    for r in range(d):
                        qr_c = q_i[r] * c
                        if qr_c == 0.0:
                            continue
                        grad_row = row_j[r]
                        for col in range(d):
                            grad_row[col] += qr_c * pe_j[col]
                pe_i = pe[i]
                for r in range(d):
                    dqr = dq[r]
                    grad_row = self.gWq[r]
                    for col in range(d):
                        grad_row[col] += dqr * pe_i[col]
            elif self.scheme == "sinusoidal_block":
                assert pe is not None
                pairs = d // 2
                dq = [0.0] * d
                for j in range(i + 1):
                    c = coeff[j]
                    _add_scaled(dq, k[j], c)
                    kj = k[j]
                    pej = pe[j]
                    for p in range(pairs):
                        dk0 = qi[2 * p] * c
                        dk1 = qi[2 * p + 1] * c
                        s_j = pej[2 * p]
                        c_j = pej[2 * p + 1]
                        gk = self.gWk[p]
                        gk[0] += dk0 * s_j
                        gk[1] += dk0 * c_j
                        gk[2] += dk1 * s_j
                        gk[3] += dk1 * c_j
                pei = pe[i]
                for p in range(pairs):
                    dq0 = dq[2 * p]
                    dq1 = dq[2 * p + 1]
                    s_i = pei[2 * p]
                    c_i = pei[2 * p + 1]
                    gq = self.gWq[p]
                    gq[0] += dq0 * s_i
                    gq[1] += dq0 * c_i
                    gq[2] += dq1 * s_i
                    gq[3] += dq1 * c_i
            else:  # rope
                dq = [0.0] * d
                for j in range(i + 1):
                    c = coeff[j]
                    _add_scaled(dq, k[j], c)
                    # dL/dk_j_rot = c * q_i_rot -> inverse rotate to get dL/dv
                    dk_rot = [c * value for value in qi]
                    dk = rotate_vector_inverse(dk_rot, j, self.base)
                    _add_scaled(self.gv, dk, 1.0)
                du = rotate_vector_inverse(dq, i, self.base)
                _add_scaled(self.gu, du, 1.0)

        return {
            "ce": total_ce / count,
            "accuracy": correct / count,
            "mean_target_weight": target_weight_sum / count,
        }


# ---------------------------------------------------------------------------
# Adam (재귀 중첩 리스트 공용)
# ---------------------------------------------------------------------------
def _adam_update_inplace(
    values: list[object],
    grads: list[object],
    m: list[object],
    v: list[object],
    lr: float,
    beta1: float,
    beta2: float,
    bc1: float,
    bc2: float,
    eps: float,
) -> None:
    for i in range(len(values)):
        if isinstance(values[i], list):
            _adam_update_inplace(
                values[i], grads[i], m[i], v[i], lr, beta1, beta2, bc1, bc2, eps  # type: ignore[arg-type]
            )
        else:
            g = float(grads[i])  # type: ignore[arg-type]
            m_i = beta1 * float(m[i]) + (1.0 - beta1) * g  # type: ignore[arg-type]
            v_i = beta2 * float(v[i]) + (1.0 - beta2) * g * g  # type: ignore[arg-type]
            m[i] = m_i
            v[i] = v_i
            m_hat = m_i / bc1
            v_hat = v_i / bc2
            values[i] = float(values[i]) - lr * m_hat / (math.sqrt(v_hat) + eps)  # type: ignore[arg-type]


class Adam:
    """실험 학습용 작은 Adam. 모델의 (값, 기울기) 쌍을 재귀적으로 갱신한다."""

    def __init__(
        self,
        model: PositionOnlyHead,
        learning_rate: float = 0.05,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ) -> None:
        if not math.isfinite(learning_rate) or learning_rate <= 0:
            raise ProbeError("learning_rate는 0보다 큰 유한한 값이어야 합니다")
        if not (0.0 <= beta1 < 1.0) or not (0.0 <= beta2 < 1.0):
            raise ProbeError("beta1, beta2는 0 이상 1 미만이어야 합니다")
        if eps <= 0:
            raise ProbeError("eps는 0보다 커야 합니다")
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
            _adam_update_inplace(
                values, grads, m, v, self.learning_rate, self.beta1, self.beta2, bc1, bc2, self.eps  # type: ignore[arg-type]
            )


# ---------------------------------------------------------------------------
# 학습 / 진단 도우미
# ---------------------------------------------------------------------------
def train_head(
    scheme: str,
    d_model: int,
    train_length: int,
    offset: int,
    seed: int,
    steps: int = 1000,
    learning_rate: float = 0.05,
    eval_every: int = 100,
    base: float = DEFAULT_BASE,
) -> dict[str, object]:
    """위치 전용 head 하나를 offset 과제로 학습하고 학습 곡선(길이 train_length)을 기록한다."""
    steps = _check_positive_int(steps, "steps")
    eval_every = _check_positive_int(eval_every, "eval_every")
    head = PositionOnlyHead(scheme, d_model, train_length, seed=seed, base=base)
    _check_offset(offset, train_length)
    optimizer = Adam(head, learning_rate=learning_rate)
    history: list[dict[str, float]] = []

    def record(step: int) -> None:
        result = head.evaluate(train_length, offset)
        history.append(
            {
                "step": step,
                "ce": result["ce"],  # type: ignore[dict-item]
                "accuracy": result["accuracy"],  # type: ignore[dict-item]
                "mean_target_weight": result["mean_target_weight"],  # type: ignore[dict-item]
            }
        )

    record(0)
    for step in range(1, steps + 1):
        head.zero_grad()
        head.loss_and_backward(train_length, offset)
        optimizer.step()
        if step % eval_every == 0 or step == steps:
            record(step)
    return {"head": head, "history": history, "parameter_count": head.num_parameters()}


def score_kernel(head: PositionOnlyHead, length: int, offset: int) -> list[dict[str, object]]:
    """같은 상대 오프셋 delta의 점수 score(i, i-delta)가 절대 위치 i에 따라 변하는지 잰다.

    RoPE는 정의상 모든 i에서 같은 값이어야 하고(이동 불변), sinusoidal은 절대 위치가
    바뀌면 점수가 흔들릴 수 있다. delta = 0..length-1에 대해 i >= max(delta, offset)인
    질의 위치의 평균·최솟값·최댓값·표준편차를 돌려준다.
    """
    length = head._check_length(length)
    offset = _check_offset(offset, length)
    scores = head.causal_scores(length)
    rows: list[dict[str, object]] = []
    for delta in range(length):
        values = [scores[i][i - delta] for i in range(max(delta, offset), length)]
        mean = sum(values) / len(values)
        variance = sum((value - mean) ** 2 for value in values) / len(values)
        rows.append(
            {
                "delta": delta,
                "count": len(values),
                "mean": mean,
                "min": min(values),
                "max": max(values),
                "std": math.sqrt(variance),
                "spread": max(values) - min(values),
            }
        )
    return rows


def main() -> None:
    """작은 예제로 head 하나를 학습해 확인한다."""
    result = train_head("rope", d_model=8, train_length=8, offset=2, seed=0, steps=200, eval_every=100)
    head = result["head"]
    assert isinstance(head, PositionOnlyHead)
    print(f"[RoPE head] 파라미터 {result['parameter_count']}개")
    for record in result["history"]:  # type: ignore[union-attr]
        print(f"  step {record['step']:3d}: CE {record['ce']:.4f}, 정확도 {record['accuracy']:.3f}")
    for length in (8, 16, 24):
        evaluation = head.evaluate(length, 2)
        print(f"  길이 {length:2d}: CE {evaluation['ce']:.4f}, 정확도 {evaluation['accuracy']:.3f}")


if __name__ == "__main__":
    main()
