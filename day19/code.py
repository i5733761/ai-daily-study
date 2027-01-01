"""Day 19 - DPO(Direct Preference Optimization) vs Bradley-Terry Reward Model.

Day 18까지는 모델 내부(어텐션·토크나이저·서빙·양자화)를 직접 구현했다. Day 19부터는
**선호 데이터로 모델을 정렬(alignment)하는 문제**로 넘어간다.

1. Bradley-Terry(BT) 선호 모델 — 보상 모델(reward model)을 따로 학습하는 표준 방식
       P(y_w ≻ y_l | x) = σ(r(x, y_w) − r(x, y_l))
   선호 쌍 (x, y_w, y_l)에 대해 보상 모델 r_φ는 쌍별 로지스틱 손실을 최소화한다.
       L_RM(φ) = −log σ(r_φ(x, y_w) − r_φ(x, y_l))
   보통은 이 보상 모델을 따로 학습한 뒤, 그 보상을 최대로 하는 정책을 RL(PPO 등)로
   다시 최적화하는 2단계 파이프라인을 쓴다.

2. DPO (Rafailov et al., 2023) — 보상 모델도 RL 루프도 없이 정책을 직접 최적화
   KL-정규화 목표
       max_π  E_{x, y~π(·|x)}[ r(x, y) ] − β · KL( π(·|x) || π_ref(·|x) )
   의 해는
       π*(y|x) = π_ref(y|x) · exp(r(x, y) / β) / Z(x),
       Z(x) = Σ_y π_ref(y|x) · exp(r(x, y) / β)
   이고, 이를 뒤집으면
       r(x, y) = β · log( π*(y|x) / π_ref(y|x) ) + β · log Z(x).
   선호 쌍의 보상 **차이** r_w − r_l 에서는 x만 의존하는 β log Z(x)가 상쇄된다.
   따라서 보상 모델 없이 정책만으로 "암묵적 보상(implicit reward)"
       r̂_θ(x, y) = β · log( π_θ(y|x) / π_ref(y|x) )
   을 정의하고
       L_DPO(θ) = − E[ log σ( r̂_θ(x, y_w) − r̂_θ(x, y_l) ) ]
   를 최소화한다. 미분하면 (m = r̂_w − r̂_l)
       ∇L_DPO(θ) = −β · E[ σ(−m) · ( ∇log π_θ(y_w|x) − ∇log π_θ(y_l|x) ) ]
   로, 이미 잘 분리된 쌍(마진 m이 큰 쌍)의 기울기 가중치 σ(−m)가 작아진다.
   참고로 BT 보상 모델의 손실도 −log σ(m) 꼴이라 **쌍 손실의 함수형은 같다**.
   다른 것은 m이 어디서 나오는가(자유로운 보상 함수 r_φ vs 정책과 참조 정책의 로그 비율)다.

3. 이 파일이 다루는 두 가지 장난감 모델 (표준 라이브러리만 사용, NumPy 미사용)
   - **Tabular contextual bandit**: 프롬프트 x마다 응답 y가 K개이고 로짓 θ[x][y]를 직접 둔다.
     softmax 정책이므로 log π(y|x)의 그래디언트가 (one-hot(y) − p)이고,
     DPO 그래디언트에서 chosen과 rejected의 −p가 서로 상쇄되어
     ∇logit[x] = −β·σ(−m)·(one-hot(y_w) − one-hot(y_l)) 이 된다.
     정규화 상수 Z(x)("모든 응답에 대한 합")를 계산할 필요가 없다는 DPO의 핵심이 그대로 보인다.
   - **작은 자기회귀 언어모델(MarkovLM)**: 어휘 V개, 길이 L인 응답을 상태(이전 토큰 또는 BOS)별
     softmax로 생성한다. 응답 수 V^L(5^3 = 125)이 작아 모든 응답의 확률을 완전 열거할 수 있으므로,
     DPO 해 π*(y|x) ∝ π_ref(y|x) exp(r*(x,y)/β)와 실제로 비교할 수 있다.

4. 지표
   - 쌍 선호 정확도(pairwise accuracy): 암묵적 보상 마진이 양수인 쌍의 비율.
   - 기대 보상 E_π[r*], 참조 정책과의 KL(π||π_ref), 목표값 J = E_π[r*] − β·KL.
   - 이론적 최적 J*(β) = β · log Σ_y π_ref(y|x) exp(r*(x,y)/β) (프롬프트 평균).
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from operator import mul
from typing import Callable, Iterable, Sequence

Vector = list[float]
Matrix = list[list[float]]
Sequence_ = tuple[int, ...]

if hasattr(math, "sumprod"):  # Python 3.12+
    def _dot(a: Sequence[float], b: Sequence[float]) -> float:
        return math.sumprod(a, b)
else:  # pragma: no cover - 구버전 대비
    def _dot(a: Sequence[float], b: Sequence[float]) -> float:
        return sum(map(mul, a, b))


class DPOError(ValueError):
    """인자나 자료 구조가 약속과 다를 때 발생한다."""


# ---------------------------------------------------------------------------
# 입력 검사
# ---------------------------------------------------------------------------
def _check_finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DPOError(f"{name}은(는) 실수여야 합니다 (받은 값: {value!r})")
    result = float(value)
    if math.isnan(result) or math.isinf(result):
        raise DPOError(f"{name}은(는) 유한한 실수여야 합니다 (받은 값: {value!r})")
    return result


def check_beta(beta: object) -> float:
    """β는 KL 정규화 강도로 양의 유한 실수여야 한다."""
    value = _check_finite(beta, "beta")
    if value <= 0.0:
        raise DPOError(f"beta는 0보다 커야 합니다 (받은 값: {beta!r})")
    return value


def check_positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise DPOError(f"{name}은(는) 양의 정수여야 합니다 (받은 값: {value!r})")
    return value


def check_vector(values: object, name: str, *, length: int | None = None, allow_empty: bool = False) -> list[float]:
    if not isinstance(values, (list, tuple)):
        raise DPOError(f"{name}은(는) 실수 목록이어야 합니다 (받은 값: {type(values).__name__})")
    if not allow_empty and len(values) == 0:
        raise DPOError(f"{name}은(는) 비어 있을 수 없습니다")
    if length is not None and len(values) != length:
        raise DPOError(f"{name}의 길이는 {length}이어야 합니다 (받은 값: {len(values)})")
    return [_check_finite(v, f"{name}[{i}]") for i, v in enumerate(values)]


def check_matrix(rows: object, name: str) -> list[list[float]]:
    if not isinstance(rows, (list, tuple)) or len(rows) == 0:
        raise DPOError(f"{name}은(는) 비어 있지 않은 2차원 목록이어야 합니다")
    out: list[list[float]] = []
    width: int | None = None
    for i, row in enumerate(rows):
        if not isinstance(row, (list, tuple)) or len(row) == 0:
            raise DPOError(f"{name}[{i}]은(는) 비어 있지 않은 행이어야 합니다")
        if width is None:
            width = len(row)
        elif len(row) != width:
            raise DPOError(f"{name}[{i}]의 길이가 다른 행과 다릅니다 ({len(row)} vs {width})")
        out.append([_check_finite(v, f"{name}[{i}][{j}]") for j, v in enumerate(row)])
    return out


# ---------------------------------------------------------------------------
# 수치 도우미
# ---------------------------------------------------------------------------
def sigmoid(z: float) -> float:
    """수치적으로 안정한 로지스틱 시그모이드."""
    z = _check_finite(z, "z")
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def log_sigmoid(z: float) -> float:
    """log σ(z) = −softplus(−z). 큰 |z|에서도 오버플로 없이 계산한다."""
    z = _check_finite(z, "z")
    if z >= 0.0:
        return -math.log1p(math.exp(-z))
    return z - math.log1p(math.exp(z))


def softplus(z: float) -> float:
    """log(1 + e^z)."""
    z = _check_finite(z, "z")
    if z > 0.0:
        return z + math.log1p(math.exp(-z))
    return math.log1p(math.exp(z))


def logsumexp(values: Sequence[float]) -> float:
    if len(values) == 0:
        raise DPOError("logsumexp는 비어 있지 않은 목록을 받아야 합니다")
    m = max(_check_finite(v, "value") for v in values)
    if math.isinf(m):
        return m
    return m + math.log(sum(math.exp(v - m) for v in values))


def log_softmax(logits: Sequence[float]) -> list[float]:
    if len(logits) == 0:
        raise DPOError("log_softmax는 비어 있지 않은 목록을 받아야 합니다")
    z = [_check_finite(v, "logit") for v in logits]
    lse = logsumexp(z)
    return [v - lse for v in z]


def softmax(logits: Sequence[float]) -> list[float]:
    return [math.exp(v) for v in log_softmax(logits)]


def kl_divergence(p: Sequence[float], q: Sequence[float], *, eps: float = 1e-300) -> float:
    """KL(p || q) = Σ p log(p/q). p=0인 항은 0으로 본다."""
    if len(p) != len(q) or len(p) == 0:
        raise DPOError("kl_divergence는 같은 길이의 비어 있지 않은 분포 두 개가 필요합니다")
    total = 0.0
    for pi, qi in zip(p, q):
        pi = _check_finite(pi, "p")
        qi = _check_finite(qi, "q")
        if pi < 0.0 or qi < 0.0:
            raise DPOError("확률은 음수일 수 없습니다")
        if pi == 0.0:
            continue
        if qi <= 0.0:
            raise DPOError("p>0인 위치에서 q가 0이면 KL은 무한대입니다")
        total += pi * (math.log(pi) - math.log(max(qi, eps)))
    return max(total, 0.0) if total > -1e-12 else total


def total_variation(p: Sequence[float], q: Sequence[float]) -> float:
    """TV(p, q) = ½ Σ |p − q|."""
    if len(p) != len(q) or len(p) == 0:
        raise DPOError("total_variation은 같은 길이의 비어 있지 않은 분포 두 개가 필요합니다")
    return 0.5 * sum(abs(_check_finite(a, "p") - _check_finite(b, "q")) for a, b in zip(p, q))


def entropy(p: Sequence[float]) -> float:
    total = 0.0
    for pi in p:
        pi = _check_finite(pi, "p")
        if pi < 0.0:
            raise DPOError("확률은 음수일 수 없습니다")
        if pi > 0.0:
            total -= pi * math.log(pi)
    return total


def brier_score(probabilities: Sequence[float], labels: Sequence[int]) -> float:
    """이진 예측의 Brier 점수 = 평균 (p − label)^2."""
    if len(probabilities) != len(labels) or len(probabilities) == 0:
        raise DPOError("brier_score는 같은 길이의 비어 있지 않은 목록이 필요합니다")
    total = 0.0
    for p, y in zip(probabilities, labels):
        p = _check_finite(p, "probability")
        if p < 0.0 or p > 1.0:
            raise DPOError("확률은 [0, 1] 안에 있어야 합니다")
        if y not in (0, 1):
            raise DPOError("label은 0 또는 1이어야 합니다")
        total += (p - y) ** 2
    return total / len(probabilities)


def binary_log_loss(probabilities: Sequence[float], labels: Sequence[int], *, eps: float = 1e-12) -> float:
    """−mean( y log p + (1−y) log(1−p) ), 확률은 [eps, 1−eps]로 자른다."""
    if len(probabilities) != len(labels) or len(probabilities) == 0:
        raise DPOError("binary_log_loss는 같은 길이의 비어 있지 않은 목록이 필요합니다")
    total = 0.0
    for p, y in zip(probabilities, labels):
        p = _check_finite(p, "probability")
        if p < 0.0 or p > 1.0:
            raise DPOError("확률은 [0, 1] 안에 있어야 합니다")
        if y not in (0, 1):
            raise DPOError("label은 0 또는 1이어야 합니다")
        pc = min(max(p, eps), 1.0 - eps)
        total -= math.log(pc) if y == 1 else math.log(1.0 - pc)
    return total / len(probabilities)


def mean(values: Sequence[float]) -> float:
    if len(values) == 0:
        raise ZeroDivisionError("mean of empty sequence")
    return sum(values) / len(values)


def pearson_correlation(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b) or len(a) < 2:
        raise DPOError("pearson_correlation은 같은 길이(≥2)의 수열 두 개가 필요합니다")
    ma = mean(a)
    mb = mean(b)
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    da = math.sqrt(sum((x - ma) ** 2 for x in a))
    db = math.sqrt(sum((y - mb) ** 2 for y in b))
    if da == 0.0 or db == 0.0:
        raise DPOError("분산이 0이면 상관계수를 정의할 수 없습니다")
    return num / (da * db)


# ---------------------------------------------------------------------------
# Adam (평탄한 실수 목록용)
# ---------------------------------------------------------------------------
class AdamOptimizer:
    """평탄한 파라미터 목록에 대한 Adam. Day 02에서 직접 구현한 것을 같은 꼴로 다시 쓴다."""

    def __init__(self, size: int, lr: float = 0.05, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8) -> None:
        self.size = check_positive_int(size, "size")
        self.lr = _check_finite(lr, "lr")
        if self.lr <= 0.0:
            raise DPOError("lr은 0보다 커야 합니다")
        self.beta1 = _check_finite(beta1, "beta1")
        self.beta2 = _check_finite(beta2, "beta2")
        self.eps = _check_finite(eps, "eps")
        if not (0.0 <= self.beta1 < 1.0) or not (0.0 <= self.beta2 < 1.0) or self.eps <= 0.0:
            raise DPOError("Adam 인자가 범위를 벗어났습니다")
        self.m = [0.0] * self.size
        self.v = [0.0] * self.size
        self.t = 0

    def step(self, params: Sequence[float], grad: Sequence[float]) -> list[float]:
        if len(params) != self.size or len(grad) != self.size:
            raise DPOError(f"Adam은 크기 {self.size}의 파라미터와 그래디언트가 필요합니다")
        self.t += 1
        b1t = 1.0 - self.beta1 ** self.t
        b2t = 1.0 - self.beta2 ** self.t
        out: list[float] = []
        for i in range(self.size):
            g = grad[i]
            m = self.beta1 * self.m[i] + (1.0 - self.beta1) * g
            v = self.beta2 * self.v[i] + (1.0 - self.beta2) * g * g
            self.m[i] = m
            self.v[i] = v
            m_hat = m / b1t
            v_hat = v / b2t
            out.append(params[i] - self.lr * m_hat / (math.sqrt(v_hat) + self.eps))
        return out


# ---------------------------------------------------------------------------
# Bradley-Terry 보상 모델
# ---------------------------------------------------------------------------
def bt_pair_prob(margin: float) -> float:
    """BT 선호 확률 P(y_w ≻ y_l) = σ(r_w − r_l)."""
    return sigmoid(margin)


def bt_pair_logprob(margin: float) -> float:
    return log_sigmoid(margin)


def bt_loss(margin: float) -> float:
    """BT 쌍 손실 −log σ(margin) = softplus(−margin). DPO 쌍 손실과 함수형이 같다."""
    return softplus(-margin)


def bt_loss_grad_margin(margin: float) -> float:
    """d/d(margin) [−log σ(margin)] = −σ(−margin) = σ(margin) − 1."""
    return -dpo_grad_weight(margin)


def check_pair_features(pairs: Sequence[tuple[Sequence[float], Sequence[float]]]) -> list[tuple[list[float], list[float]]]:
    if len(pairs) == 0:
        raise DPOError("선호 쌍이 비어 있습니다")
    out: list[tuple[list[float], list[float]]] = []
    dim: int | None = None
    for i, pair in enumerate(pairs):
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise DPOError(f"쌍 [{i}]은 (특징_w, 특징_l) 두 개여야 합니다")
        fw = check_vector(pair[0], f"pairs[{i}][0]")
        fl = check_vector(pair[1], f"pairs[{i}][1]")
        if len(fw) != len(fl):
            raise DPOError(f"쌍 [{i}]의 두 특징 벡터 길이가 다릅니다")
        if dim is None:
            dim = len(fw)
        elif len(fw) != dim:
            raise DPOError(f"쌍 [{i}]의 특징 차원이 앞선 쌍과 다릅니다 ({len(fw)} vs {dim})")
        out.append((fw, fl))
    return out


@dataclass
class LinearRewardModel:
    """특징 φ(x, y)에 선형인 보상 모델 r_φ = w · φ.

    쌍 손실 −log σ(w·(φ_w − φ_l))만 보므로 프롬프트별 절편은 상쇄되어 필요 없다.
    """

    weights: list[float]

    def __post_init__(self) -> None:
        self.weights = check_vector(self.weights, "weights")

    @property
    def dim(self) -> int:
        return len(self.weights)

    def score(self, features: Sequence[float]) -> float:
        f = check_vector(features, "features", length=self.dim)
        return _dot(self.weights, f)

    def diff_margin(self, diff: Sequence[float]) -> float:
        return _dot(self.weights, check_vector(diff, "diff", length=self.dim))

    def pair_probability(self, diff: Sequence[float]) -> float:
        return sigmoid(self.diff_margin(diff))

    def pair_loss(self, diff: Sequence[float]) -> float:
        return bt_loss(self.diff_margin(diff))

    def pair_gradient(self, diff: Sequence[float]) -> list[float]:
        """∇_w [−log σ(w·diff)] = −σ(−w·diff) · diff."""
        d = check_vector(diff, "diff", length=self.dim)
        g = bt_loss_grad_margin(_dot(self.weights, d))
        return [g * v for v in d]


def pair_differences(pairs: Sequence[tuple[Sequence[float], Sequence[float]]]) -> list[list[float]]:
    checked = check_pair_features(pairs)
    return [[a - b for a, b in zip(fw, fl)] for fw, fl in checked]


def mean_bt_loss(model: LinearRewardModel, diffs: Sequence[Sequence[float]]) -> float:
    if len(diffs) == 0:
        raise DPOError("손실을 계산할 쌍이 비어 있습니다")
    return sum(model.pair_loss(d) for d in diffs) / len(diffs)


def bt_reward_gradient(model: LinearRewardModel, diffs: Sequence[Sequence[float]], l2: float = 0.0) -> list[float]:
    if len(diffs) == 0:
        raise DPOError("그래디언트를 계산할 쌍이 비어 있습니다")
    l2 = _check_finite(l2, "l2")
    if l2 < 0.0:
        raise DPOError("l2는 음수일 수 없습니다")
    acc = [0.0] * model.dim
    for d in diffs:
        g = model.pair_gradient(d)
        for i in range(model.dim):
            acc[i] += g[i]
    n = len(diffs)
    return [acc[i] / n + l2 * model.weights[i] for i in range(model.dim)]


def train_bt_reward_model(
    diffs: Sequence[Sequence[float]],
    dim: int | None = None,
    steps: int = 300,
    lr: float = 0.1,
    l2: float = 0.0,
    init_weights: Sequence[float] | None = None,
    record_every: int = 0,
) -> tuple[LinearRewardModel, list[dict[str, float]]]:
    """쌍 특징 차이 목록에 대해 BT 보상 모델을 Adam으로 학습한다."""
    if len(diffs) == 0:
        raise DPOError("학습할 쌍이 비어 있습니다")
    steps = check_positive_int(steps, "steps")
    if init_weights is not None:
        w = check_vector(init_weights, "init_weights")
        if dim is not None and len(w) != dim:
            raise DPOError("init_weights의 길이가 dim과 다릅니다")
    else:
        if dim is None:
            dim = len(diffs[0])
        w = [0.0] * check_positive_int(dim, "dim")
    model = LinearRewardModel(list(w))
    diffs = [check_vector(d, "diff", length=model.dim) for d in diffs]
    opt = AdamOptimizer(model.dim, lr=lr)
    history: list[dict[str, float]] = []
    for t in range(steps):
        grad = bt_reward_gradient(model, diffs, l2=l2)
        model = LinearRewardModel(opt.step(model.weights, grad))
        if record_every and (t + 1) % record_every == 0:
            history.append({"step": float(t + 1), "loss": mean_bt_loss(model, diffs)})
    return model, history


def bt_accuracy(model: LinearRewardModel, diffs: Sequence[Sequence[float]]) -> float:
    if len(diffs) == 0:
        raise DPOError("정확도를 계산할 쌍이 비어 있습니다")
    correct = sum(1 for d in diffs if model.diff_margin(d) > 0.0)
    return correct / len(diffs)


# ---------------------------------------------------------------------------
# DPO 손실 (정책과 무관한 공통 부분)
# ---------------------------------------------------------------------------
def implicit_reward(beta: float, logp: float, ref_logp: float) -> float:
    """암묵적 보상 r̂(x, y) = β · log( π_θ(y|x) / π_ref(y|x) )."""
    beta = check_beta(beta)
    return beta * (_check_finite(logp, "logp") - _check_finite(ref_logp, "ref_logp"))


def dpo_margin(
    beta: float,
    logp_w: float,
    logp_l: float,
    ref_logp_w: float,
    ref_logp_l: float,
) -> float:
    """r̂(x, y_w) − r̂(x, y_l) = β [ log(π_w/π_ref,w) − log(π_l/π_ref,l) ]."""
    beta = check_beta(beta)
    rw = beta * (_check_finite(logp_w, "logp_w") - _check_finite(ref_logp_w, "ref_logp_w"))
    rl = beta * (_check_finite(logp_l, "logp_l") - _check_finite(ref_logp_l, "ref_logp_l"))
    return rw - rl


def dpo_loss_from_margin(margin: float) -> float:
    """DPO 쌍 손실 −log σ(r̂_w − r̂_l) = softplus(−margin)."""
    return softplus(-_check_finite(margin, "margin"))


def dpo_grad_weight(margin: float) -> float:
    """기울기 가중치 σ(−margin). 마진이 클수록(이미 잘 분리된 쌍) 작아진다."""
    return sigmoid(-_check_finite(margin, "margin"))


def dpo_pair_loss(
    beta: float,
    logp_w: float,
    logp_l: float,
    ref_logp_w: float,
    ref_logp_l: float,
) -> float:
    return dpo_loss_from_margin(dpo_margin(beta, logp_w, logp_l, ref_logp_w, ref_logp_l))


# ---------------------------------------------------------------------------
# Tabular contextual bandit 정책 (프롬프트 x마다 K개 응답의 로짓)
# ---------------------------------------------------------------------------
class TabularPolicy:
    """프롬프트별 범주형 softmax 정책. logits[x][y]를 직접 파라미터로 둔다."""

    def __init__(self, logits: Sequence[Sequence[float]]) -> None:
        self.logits = check_matrix(logits, "logits")

    @property
    def n_prompts(self) -> int:
        return len(self.logits)

    @property
    def n_responses(self) -> int:
        return len(self.logits[0])

    def log_probs(self) -> Matrix:
        return [log_softmax(row) for row in self.logits]

    def probs(self) -> Matrix:
        return [softmax(row) for row in self.logits]

    def log_prob(self, prompt: int, response: int) -> float:
        if not (0 <= prompt < self.n_prompts) or not (0 <= response < self.n_responses):
            raise DPOError("prompt/response 인덱스가 범위를 벗어났습니다")
        return self.log_probs()[prompt][response]

    def copy(self) -> "TabularPolicy":
        return TabularPolicy([row[:] for row in self.logits])

    def flatten(self) -> list[float]:
        return [v for row in self.logits for v in row]

    @staticmethod
    def from_flat(values: Sequence[float], n_prompts: int, n_responses: int) -> "TabularPolicy":
        flat = check_vector(values, "values", length=n_prompts * n_responses)
        return TabularPolicy([flat[x * n_responses:(x + 1) * n_responses] for x in range(n_prompts)])


def check_pairs(pairs: Sequence[tuple[int, int, int]], n_prompts: int, n_responses: int) -> list[tuple[int, int, int]]:
    """(prompt, chosen, rejected) 목록을 검사한다."""
    if len(pairs) == 0:
        raise DPOError("선호 쌍 목록이 비어 있습니다")
    out: list[tuple[int, int, int]] = []
    for i, item in enumerate(pairs):
        if not isinstance(item, (list, tuple)) or len(item) != 3:
            raise DPOError(f"쌍 [{i}]은 (prompt, chosen, rejected) 세 값이어야 합니다")
        p, w, l = item
        for name, idx, limit in (("prompt", p, n_prompts), ("chosen", w, n_responses), ("rejected", l, n_responses)):
            if isinstance(idx, bool) or not isinstance(idx, int) or not (0 <= idx < limit):
                raise DPOError(f"쌍 [{i}]의 {name} 인덱스가 범위를 벗어났습니다: {idx!r}")
        if w == l:
            raise DPOError(f"쌍 [{i}]의 chosen과 rejected가 같습니다: {w}")
        out.append((p, w, l))
    return out


def tabular_expected_reward(probs: Matrix, rewards: Sequence[Sequence[float]]) -> float:
    """프롬프트 평균 기대 보상 (1/P) Σ_x Σ_y π(y|x) r*(x,y)."""
    if len(probs) == 0:
        raise DPOError("분포가 비어 있습니다")
    total = 0.0
    for p_row, r_row in zip(probs, rewards):
        if len(p_row) != len(r_row):
            raise DPOError("분포와 보상의 길이가 다릅니다")
        total += _dot(p_row, r_row)
    return total / len(probs)


def mean_kl(p: Matrix, q: Matrix) -> float:
    """프롬프트 평균 KL(p(·|x) || q(·|x))."""
    if len(p) != len(q) or len(p) == 0:
        raise DPOError("두 분포의 프롬프트 수가 다릅니다")
    return sum(kl_divergence(a, b) for a, b in zip(p, q)) / len(p)


def mean_tv(p: Matrix, q: Matrix) -> float:
    if len(p) != len(q) or len(p) == 0:
        raise DPOError("두 분포의 프롬프트 수가 다릅니다")
    return sum(total_variation(a, b) for a, b in zip(p, q)) / len(p)


def tabular_objective(probs: Matrix, rewards: Sequence[Sequence[float]], ref_probs: Matrix, beta: float) -> float:
    """J(π) = E_π[r*] − β · KL(π || π_ref)."""
    beta = check_beta(beta)
    return tabular_expected_reward(probs, rewards) - beta * mean_kl(probs, ref_probs)


def optimal_policy_logits(ref_logits: Sequence[Sequence[float]], rewards: Sequence[Sequence[float]], beta: float) -> Matrix:
    """KL-정규화 목표의 해 π*(y|x) ∝ π_ref(y|x) exp(r(x,y)/β)의 로짓."""
    beta = check_beta(beta)
    ref = check_matrix(ref_logits, "ref_logits")
    if len(ref) != len(rewards):
        raise DPOError("ref_logits와 rewards의 프롬프트 수가 다릅니다")
    out: Matrix = []
    for ref_row, r_row in zip(ref, rewards):
        if len(ref_row) != len(r_row):
            raise DPOError("ref_logits와 rewards의 응답 수가 다릅니다")
        rv = check_vector(r_row, "rewards")
        out.append([v + rv[j] / beta for j, v in enumerate(ref_row)])
    return out


def optimal_policy(ref_logits: Sequence[Sequence[float]], rewards: Sequence[Sequence[float]], beta: float) -> TabularPolicy:
    return TabularPolicy(optimal_policy_logits(ref_logits, rewards, beta))


def optimal_objective(ref_logits: Sequence[Sequence[float]], rewards: Sequence[Sequence[float]], beta: float) -> float:
    """최적 목표값 J*(β) = (1/P) Σ_x β log Σ_y π_ref(y|x) exp(r(x,y)/β).

    log π_ref(y|x) = log_softmax(ref_logits[x])[y] 이므로
    β log Σ_y exp(log π_ref + r/β) 로 계산한다.
    """
    beta = check_beta(beta)
    ref = check_matrix(ref_logits, "ref_logits")
    if len(ref) == 0 or len(ref) != len(rewards):
        raise DPOError("ref_logits와 rewards의 프롬프트 수가 다르거나 비어 있습니다")
    total = 0.0
    for ref_row, r_row in zip(ref, rewards):
        if len(ref_row) != len(r_row):
            raise DPOError("ref_logits와 rewards의 응답 수가 다릅니다")
        log_ref = log_softmax(ref_row)
        rv = check_vector(r_row, "rewards")
        total += beta * logsumexp([log_ref[j] + rv[j] / beta for j in range(len(rv))])
    return total / len(ref)


def aggregate_counts(pairs: Sequence[tuple[int, int, int]], n_prompts: int, n_responses: int) -> list[list[list[int]]]:
    """(prompt, chosen, rejected) 쌍을 counts[x][w][l]로 묶는다. 전체 배치 그래디언트에 쓴다."""
    checked = check_pairs(pairs, n_prompts, n_responses)
    counts = [[[0] * n_responses for _ in range(n_responses)] for _ in range(n_prompts)]
    for p, w, l in checked:
        counts[p][w][l] += 1
    return counts


def total_pairs(counts: Sequence[Sequence[Sequence[int]]]) -> int:
    return sum(c for x in counts for row in x for c in row)


def dpo_tabular_grad(
    policy: TabularPolicy,
    ref: TabularPolicy,
    counts: Sequence[Sequence[Sequence[int]]],
    beta: float,
    weight_mode: str = "dpo",
) -> dict[str, object]:
    """counts로 묶인 쌍 전체에 대한 DPO 손실과 로짓 그래디언트.

    softmax 정책에서 ∇log π(y|x) = one-hot(y) − p 이므로 chosen과 rejected의 −p가 상쇄된다:
        ∂L/∂logit[x][k] = −β · σ(−m) · (1[k=y_w] − 1[k=y_l])   (쌍 평균)
    weight_mode="unweighted"이면 σ(−m) 대신 1을 쓴다(비교용 대조 손실).
    """
    beta = check_beta(beta)
    if weight_mode not in ("dpo", "unweighted"):
        raise DPOError(f"weight_mode는 'dpo' 또는 'unweighted'여야 합니다 (받은 값: {weight_mode!r})")
    if policy.n_prompts != ref.n_prompts or policy.n_responses != ref.n_responses:
        raise DPOError("policy와 ref의 모양이 다릅니다")
    n_prompts, n_responses = policy.n_prompts, policy.n_responses
    if len(counts) != n_prompts:
        raise DPOError("counts의 프롬프트 수가 정책과 다릅니다")
    logp = policy.log_probs()
    ref_logp = ref.log_probs()
    grad = [[0.0] * n_responses for _ in range(n_prompts)]
    total_loss = 0.0
    total_weight = 0.0
    total_margin = 0.0
    n = total_pairs(counts)
    if n == 0:
        raise DPOError("counts에 쌍이 하나도 없습니다")
    for x in range(n_prompts):
        row_counts = counts[x]
        if len(row_counts) != n_responses:
            raise DPOError("counts의 응답 수가 정책과 다릅니다")
        for w in range(n_responses):
            for l in range(n_responses):
                c = row_counts[w][l]
                if c == 0:
                    continue
                if w == l:
                    raise DPOError("chosen과 rejected가 같은 쌍은 넣을 수 없습니다")
                m = dpo_margin(beta, logp[x][w], logp[x][l], ref_logp[x][w], ref_logp[x][l])
                wgt = dpo_grad_weight(m) if weight_mode == "dpo" else 1.0
                total_loss += c * dpo_loss_from_margin(m)
                total_weight += c * wgt
                total_margin += c * m
                step = beta * wgt * c / n
                grad[x][w] -= step
                grad[x][l] += step
    return {
        "grad": grad,
        "loss": total_loss / n,
        "mean_weight": total_weight / n,
        "mean_margin": total_margin / n,
        "n_pairs": n,
    }


def accuracy_from_counts(
    policy: TabularPolicy,
    ref: TabularPolicy,
    counts: Sequence[Sequence[Sequence[int]]],
) -> float:
    """암묵적 보상 마진 > 0인 쌍의 비율(β>0이면 β와 무관)."""
    logp = policy.log_probs()
    ref_logp = ref.log_probs()
    correct = 0
    n = 0
    for x in range(policy.n_prompts):
        for w in range(policy.n_responses):
            for l in range(policy.n_responses):
                c = counts[x][w][l]
                if c == 0:
                    continue
                if w == l:
                    raise DPOError("chosen과 rejected가 같은 쌍은 넣을 수 없습니다")
                diff = (logp[x][w] - ref_logp[x][w]) - (logp[x][l] - ref_logp[x][l])
                correct += c if diff > 0.0 else 0
                n += c
    if n == 0:
        raise DPOError("counts에 쌍이 하나도 없습니다")
    return correct / n


def implicit_reward_matrix(policy: TabularPolicy, ref: TabularPolicy, beta: float) -> Matrix:
    """r̂(x, y) = β log(π_θ(y|x)/π_ref(y|x)) 를 표로 만든다."""
    beta = check_beta(beta)
    logp = policy.log_probs()
    ref_logp = ref.log_probs()
    return [[beta * (a - b) for a, b in zip(row, rrow)] for row, rrow in zip(logp, ref_logp)]


def implicit_reward_error(policy: TabularPolicy, ref: TabularPolicy, rewards: Sequence[Sequence[float]], beta: float) -> dict[str, float]:
    """암묵적 보상과 참 보상의 차이 비교. 프롬프트별 평균을 빼고 비교한다(BT는 차이만 식별)."""
    r_hat = implicit_reward_matrix(policy, ref, beta)
    xs: list[float] = []
    ys: list[float] = []
    errors: list[float] = []
    for x in range(policy.n_prompts):
        rv = rewards[x]
        r_centered = [v - mean(rv) for v in rv]
        h_centered = [v - mean(r_hat[x]) for v in r_hat[x]]
        xs.extend(r_centered)
        ys.extend(h_centered)
        errors.extend(abs(a - b) for a, b in zip(r_centered, h_centered))
    try:
        corr = pearson_correlation(xs, ys)
    except DPOError:
        corr = float("nan")  # 분산이 0(예: 정책이 참조와 같음)이면 상관계수 정의 불가
    return {"correlation": corr, "centered_mae": mean(errors)}


def train_tabular_dpo(
    ref: TabularPolicy,
    counts: Sequence[Sequence[Sequence[int]]],
    beta: float = 1.0,
    steps: int = 1000,
    lr: float = 0.05,
    weight_mode: str = "dpo",
    init_policy: TabularPolicy | None = None,
    record_every: int = 0,
    eval_fn: Callable[[TabularPolicy], dict[str, float]] | None = None,
) -> tuple[TabularPolicy, list[dict[str, float]]]:
    """tabular 정책을 DPO(또는 unweighted 대조)로 학습한다. 기본 초기화는 π_ref(로짓 복사)."""
    beta = check_beta(beta)
    steps = check_positive_int(steps, "steps")
    if init_policy is None:
        init_policy = ref.copy()
    if init_policy.n_prompts != ref.n_prompts or init_policy.n_responses != ref.n_responses:
        raise DPOError("init_policy와 ref의 모양이 다릅니다")
    n_prompts, n_responses = ref.n_prompts, ref.n_responses
    params = init_policy.flatten()
    opt = AdamOptimizer(len(params), lr=lr)
    history: list[dict[str, float]] = []
    policy = init_policy
    if record_every and eval_fn is not None:
        entry: dict[str, float] = {"step": 0.0}
        entry.update(eval_fn(policy))
        history.append(entry)
    for t in range(steps):
        res = dpo_tabular_grad(policy, ref, counts, beta, weight_mode=weight_mode)
        grad_flat = [v for row in res["grad"] for v in row]  # type: ignore[union-attr]
        params = opt.step(params, grad_flat)
        policy = TabularPolicy.from_flat(params, n_prompts, n_responses)
        if record_every and (t + 1) % record_every == 0:
            entry = {"step": float(t + 1), "loss": float(res["loss"]), "mean_weight": float(res["mean_weight"]), "mean_margin": float(res["mean_margin"])}
            if eval_fn is not None:
                entry.update(eval_fn(policy))
            history.append(entry)
    return policy, history


# ---------------------------------------------------------------------------
# 작은 자기회귀 언어모델 (MarkovLM): 상태 = 이전 토큰(또는 BOS)
# ---------------------------------------------------------------------------
def all_sequences(vocab: int, length: int) -> list[Sequence_]:
    vocab = check_positive_int(vocab, "vocab")
    length = check_positive_int(length, "length")
    return list(itertools.product(range(vocab), repeat=length))


class MarkovLM:
    """상태(이전 토큰 또는 BOS)별 softmax로 다음 토큰을 생성하는 작은 언어모델.

    파라미터 θ는 평탄한 목록이고 레이아웃은
        index(prompt, state, token) = (prompt * (V+1) + state) * V + token
    이다. state는 0..V−1이 이전 토큰, V가 BOS(시작 상태)다.
    """

    def __init__(self, theta: Sequence[float], vocab: int, length: int, prompts: int) -> None:
        self.vocab = check_positive_int(vocab, "vocab")
        self.length = check_positive_int(length, "length")
        self.prompts = check_positive_int(prompts, "prompts")
        expected = self.prompts * (self.vocab + 1) * self.vocab
        self.theta = check_vector(theta, "theta", length=expected)

    @property
    def n_states(self) -> int:
        return self.vocab + 1

    @property
    def n_params(self) -> int:
        return len(self.theta)

    def index(self, prompt: int, state: int, token: int) -> int:
        if not (0 <= prompt < self.prompts) or not (0 <= state < self.n_states) or not (0 <= token < self.vocab):
            raise DPOError("prompt/state/token 인덱스가 범위를 벗어났습니다")
        return (prompt * self.n_states + state) * self.vocab + token

    def logits(self, prompt: int, state: int) -> list[float]:
        base = self.index(prompt, state, 0)
        return self.theta[base:base + self.vocab]

    def state_probs(self, prompt: int, state: int) -> list[float]:
        return softmax(self.logits(prompt, state))

    def sequence_log_prob(self, prompt: int, seq: Sequence[int]) -> float:
        self._check_seq(seq)
        total = 0.0
        state = self.vocab
        for token in seq:
            total += log_softmax(self.logits(prompt, state))[token]
            state = token
        return total

    def sequence_prob(self, prompt: int, seq: Sequence[int]) -> float:
        return math.exp(self.sequence_log_prob(prompt, seq))

    def _check_seq(self, seq: Sequence[int]) -> None:
        if len(seq) != self.length:
            raise DPOError(f"응답 길이는 {self.length}이어야 합니다 (받은 값: {len(seq)})")
        for token in seq:
            if isinstance(token, bool) or not isinstance(token, int) or not (0 <= token < self.vocab):
                raise DPOError(f"토큰이 어휘 범위를 벗어났습니다: {token!r}")

    def copy(self) -> "MarkovLM":
        return MarkovLM(list(self.theta), self.vocab, self.length, self.prompts)


def markov_tables(theta: Sequence[float], prompts: int, vocab: int) -> tuple[list[list[list[float]]], list[list[list[float]]]]:
    """모든 (prompt, state) 행의 확률표와 로그확률표를 한 번에 만든다."""
    n_states = vocab + 1
    expected = prompts * n_states * vocab
    if len(theta) != expected:
        raise DPOError(f"theta 길이는 {expected}이어야 합니다 (받은 값: {len(theta)})")
    probs: list[list[list[float]]] = []
    logs: list[list[list[float]]] = []
    for p in range(prompts):
        p_rows: list[list[float]] = []
        l_rows: list[list[float]] = []
        for s in range(n_states):
            base = (p * n_states + s) * vocab
            row = [_check_finite(v, "theta") for v in theta[base:base + vocab]]
            lp = log_softmax(row)
            l_rows.append(lp)
            p_rows.append([math.exp(v) for v in lp])
        probs.append(p_rows)
        logs.append(l_rows)
    return probs, logs


def markov_sequence_log_prob_from_logs(logs: Sequence[Sequence[Sequence[float]]], prompt: int, seq: Sequence[int], vocab: int) -> float:
    """로그확률표에서 한 응답의 log π(y|x)를 읽는다(상태는 BOS=vocab으로 시작)."""
    total = 0.0
    state = vocab
    for token in seq:
        total += logs[prompt][state][token]
        state = token
    return total


def accumulate_markov_log_prob_grad(
    grad: list[float],
    probs: Sequence[Sequence[Sequence[float]]],
    prompt: int,
    seq: Sequence[int],
    scale: float,
    vocab: int,
) -> None:
    """grad += scale · ∇_θ log π(seq|prompt). softmax 그래디언트 (one-hot − p)를 위치마다 더한다."""
    n_states = vocab + 1
    state = vocab
    for token in seq:
        row = (prompt * n_states + state) * vocab
        p_row = probs[prompt][state]
        for v in range(vocab):
            grad[row + v] -= scale * p_row[v]
        grad[row + token] += scale
        state = token


def markov_logprob_matrix(theta: Sequence[float], prompts: int, vocab: int, sequences: Sequence[Sequence[int]]) -> Matrix:
    """θ가 주는 [prompt][seq_idx] 로그확률표."""
    _, logs = markov_tables(theta, prompts, vocab)
    return [[markov_sequence_log_prob_from_logs(logs, p, seq, vocab) for seq in sequences] for p in range(prompts)]


def markov_prob_matrix(theta: Sequence[float], prompts: int, vocab: int, sequences: Sequence[Sequence[int]]) -> Matrix:
    logs = markov_logprob_matrix(theta, prompts, vocab, sequences)
    return [[math.exp(v) for v in row] for row in logs]


def markov_expected_reward(prob_rows: Matrix, rewards: Sequence[Sequence[float]]) -> float:
    return tabular_expected_reward(prob_rows, rewards)


def markov_kl(prob_rows: Matrix, log_rows: Matrix, ref_log_rows: Matrix) -> float:
    """프롬프트 평균 KL(π_θ || π_ref), 완전 열거 분포에 대해."""
    if len(prob_rows) != len(log_rows) or len(prob_rows) != len(ref_log_rows):
        raise DPOError("행렬의 프롬프트 수가 다릅니다")
    total = 0.0
    for p, lp, lr in zip(prob_rows, log_rows, ref_log_rows):
        total += sum(pi * (a - b) for pi, a, b in zip(p, lp, lr) if pi > 0.0)
    return total / len(prob_rows)


def sequence_pair_accuracy(
    log_rows: Matrix,
    ref_log_rows: Matrix,
    pairs: Sequence[tuple[int, int, int]],
) -> float:
    """(prompt, w_idx, l_idx) 쌍에서 암묵적 보상 마진 > 0의 비율."""
    if len(pairs) == 0:
        raise DPOError("쌍 목록이 비어 있습니다")
    correct = 0
    for p, wi, li in pairs:
        diff = (log_rows[p][wi] - ref_log_rows[p][wi]) - (log_rows[p][li] - ref_log_rows[p][li])
        if diff > 0.0:
            correct += 1
    return correct / len(pairs)


def sequence_dpo_grad(
    theta: Sequence[float],
    ref_log_rows: Matrix,
    pairs: Sequence[tuple[int, int, int]],
    sequences: Sequence[Sequence[int]],
    prompts: int,
    vocab: int,
    beta: float,
    weight_mode: str = "dpo",
) -> dict[str, object]:
    """응답 쌍 (prompt, w_idx, l_idx) 전체에 대한 DPO 손실과 평탄한 그래디언트.

    ∇L = −β · mean[ σ(−m) · (∇log π(y_w|x) − ∇log π(y_l|x)) ].
    """
    beta = check_beta(beta)
    if weight_mode not in ("dpo", "unweighted"):
        raise DPOError(f"weight_mode는 'dpo' 또는 'unweighted'여야 합니다 (받은 값: {weight_mode!r})")
    if len(pairs) == 0:
        raise DPOError("쌍 목록이 비어 있습니다")
    probs, logs = markov_tables(theta, prompts, vocab)
    grad = [0.0] * len(theta)
    total_loss = 0.0
    total_weight = 0.0
    total_margin = 0.0
    n = len(pairs)
    for p, wi, li in pairs:
        if not (0 <= p < prompts) or not (0 <= wi < len(sequences)) or not (0 <= li < len(sequences)):
            raise DPOError("쌍 인덱스가 범위를 벗어났습니다")
        if wi == li:
            raise DPOError("chosen과 rejected 시퀀스가 같습니다")
        sw = sequences[wi]
        sl = sequences[li]
        lw = markov_sequence_log_prob_from_logs(logs, p, sw, vocab)
        ll = markov_sequence_log_prob_from_logs(logs, p, sl, vocab)
        m = beta * ((lw - ref_log_rows[p][wi]) - (ll - ref_log_rows[p][li]))
        wgt = dpo_grad_weight(m) if weight_mode == "dpo" else 1.0
        total_loss += dpo_loss_from_margin(m)
        total_weight += wgt
        total_margin += m
        scale = -beta * wgt / n
        accumulate_markov_log_prob_grad(grad, probs, p, sw, scale, vocab)
        accumulate_markov_log_prob_grad(grad, probs, p, sl, -scale, vocab)
    return {
        "grad": grad,
        "loss": total_loss / n,
        "mean_weight": total_weight / n,
        "mean_margin": total_margin / n,
        "n_pairs": n,
    }


def sequence_sft_grad(
    theta: Sequence[float],
    pairs: Sequence[tuple[int, int, int]],
    sequences: Sequence[Sequence[int]],
    prompts: int,
    vocab: int,
) -> dict[str, object]:
    """chosen 응답만 최대화하는 SFT 기준선: L = −mean log π_θ(y_w|x)."""
    if len(pairs) == 0:
        raise DPOError("쌍 목록이 비어 있습니다")
    probs, logs = markov_tables(theta, prompts, vocab)
    grad = [0.0] * len(theta)
    total_loss = 0.0
    n = len(pairs)
    for p, wi, _ in pairs:
        if not (0 <= p < prompts) or not (0 <= wi < len(sequences)):
            raise DPOError("쌍 인덱스가 범위를 벗어났습니다")
        sw = sequences[wi]
        lw = markov_sequence_log_prob_from_logs(logs, p, sw, vocab)
        total_loss -= lw
        accumulate_markov_log_prob_grad(grad, probs, p, sw, -1.0 / n, vocab)
    return {"grad": grad, "loss": total_loss / n, "n_pairs": n}


def sequence_objective(
    theta: Sequence[float],
    ref_log_rows: Matrix,
    rewards: Sequence[Sequence[float]],
    sequences: Sequence[Sequence[int]],
    prompts: int,
    vocab: int,
    beta: float,
) -> dict[str, float]:
    """E_π[r*], KL(π||π_ref), J = E_π[r*] − β KL을 완전 열거로 계산한다."""
    beta = check_beta(beta)
    log_rows = markov_logprob_matrix(theta, prompts, vocab, sequences)
    prob_rows = [[math.exp(v) for v in row] for row in log_rows]
    reward = markov_expected_reward(prob_rows, rewards)
    kl = markov_kl(prob_rows, log_rows, ref_log_rows)
    return {"expected_reward": reward, "kl": kl, "objective": reward - beta * kl}


def optimal_sequence_policy(ref_log_rows: Matrix, rewards: Sequence[Sequence[float]], beta: float) -> tuple[Matrix, Matrix]:
    """π*(y|x) ∝ π_ref(y|x) exp(r*(x,y)/β)의 (확률표, 로그확률표).

    log π* ∝ log π_ref + r*/β 이므로 log_softmax(log_ref + r/β)로 정확히 계산한다.
    """
    beta = check_beta(beta)
    prob_rows: Matrix = []
    log_rows: Matrix = []
    for lp, rv in zip(ref_log_rows, rewards):
        if len(lp) != len(rv):
            raise DPOError("ref_log_rows와 rewards의 응답 수가 다릅니다")
        new_log = log_softmax([lp[j] + rv[j] / beta for j in range(len(rv))])
        log_rows.append(new_log)
        prob_rows.append([math.exp(v) for v in new_log])
    return prob_rows, log_rows


def optimal_sequence_objective(ref_log_rows: Matrix, rewards: Sequence[Sequence[float]], beta: float) -> float:
    """J*(β) = (1/P) Σ_x β log Σ_y exp(log π_ref(y|x) + r*(x,y)/β)."""
    beta = check_beta(beta)
    total = 0.0
    for lp, rv in zip(ref_log_rows, rewards):
        if len(lp) != len(rv):
            raise DPOError("ref_log_rows와 rewards의 응답 수가 다릅니다")
        total += beta * logsumexp([lp[j] + rv[j] / beta for j in range(len(rv))])
    return total / len(ref_log_rows)


def matrix_tv(p: Matrix, q: Matrix) -> float:
    """프롬프트 평균 TV(π_θ, π*)."""
    return mean_tv(p, q)


def train_sequence_policy(
    ref_theta: Sequence[float],
    pairs: Sequence[tuple[int, int, int]],
    sequences: Sequence[Sequence[int]],
    prompts: int,
    vocab: int,
    mode: str = "dpo",
    beta: float = 1.0,
    steps: int = 250,
    lr: float = 0.05,
    weight_mode: str = "dpo",
    record_every: int = 0,
    eval_fn: Callable[[Sequence[float]], dict[str, float]] | None = None,
) -> tuple[list[float], list[dict[str, float]]]:
    """MarkovLM을 DPO(mode='dpo') 또는 SFT on chosen(mode='sft')으로 학습한다.

    반환: (최종 θ, 기록 목록). 기록에는 step·loss·mean_weight·mean_margin과 eval_fn 결과가 들어간다.
    """
    if mode not in ("dpo", "sft"):
        raise DPOError(f"mode는 'dpo' 또는 'sft'여야 합니다 (받은 값: {mode!r})")
    steps = check_positive_int(steps, "steps")
    prompts = check_positive_int(prompts, "prompts")
    vocab = check_positive_int(vocab, "vocab")
    expected = prompts * (vocab + 1) * vocab
    theta = check_vector(ref_theta, "ref_theta", length=expected)
    ref_log_rows = markov_logprob_matrix(ref_theta, prompts, vocab, sequences)
    opt = AdamOptimizer(len(theta), lr=lr)
    history: list[dict[str, float]] = []
    if record_every and eval_fn is not None:
        entry: dict[str, float] = {"step": 0.0}
        entry.update(eval_fn(theta))
        history.append(entry)
    for t in range(steps):
        if mode == "dpo":
            res = sequence_dpo_grad(theta, ref_log_rows, pairs, sequences, prompts, vocab, beta, weight_mode=weight_mode)
        else:
            res = sequence_sft_grad(theta, pairs, sequences, prompts, vocab)
        theta = opt.step(theta, res["grad"])  # type: ignore[arg-type]
        if record_every and (t + 1) % record_every == 0:
            entry = {
                "step": float(t + 1),
                "loss": float(res["loss"]),
                "mean_weight": float(res.get("mean_weight", 1.0)),
                "mean_margin": float(res.get("mean_margin", 0.0)),
            }
            if eval_fn is not None:
                entry.update(eval_fn(theta))
            history.append(entry)
    return theta, history
