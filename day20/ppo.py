"""Day 20 - PPO-Clip + GAE + KL penalty — 보상 모델을 받아 정책을 RL로 최적화하기.

Day 19에서는 선호 데이터로 정책을 직접 최적화하는 DPO와 Bradley-Terry 보상 모델을 다뤘다.
Day 19의 로드맵이 예고한 대로, Day 20은 **보상 모델(또는 참 보상)을 받아 정책을 RL로 최적화하는
2단계 파이프라인의 2단계** — PPO(Proximal Policy Optimization)를 직접 구현한다.

1. PPO-Clip 목적함수 (Schulman et al., 2017)
       ρ_t(θ) = π_θ(a_t|s_t) / π_old(a_t|s_t) = exp( log π_θ − log π_old )
       L^CLIP(θ) = E_t[ min( ρ_t Â_t , clip(ρ_t, 1−ε, 1+ε) Â_t ) ]
   - 비율 ρ가 신뢰 영역 [1−ε, 1+ε] 안에 있으면 보통의 정책 기울기 ρÂ를 쓰고,
     밖으로 나가면(개선 방향으로) clip된 값으로 바꿔 기울기를 0으로 만든다.
   - 손실 = −L^CLIP. log-확률에 대한 기울기 계수는
       unclipped: ∂(−f)/∂log π_θ(a|s) = −ρ Â,   clipped: 0.
   - tabular softmax 정책에서는 ∂log π(a|s)/∂z_k = 1[k=a] − p_k 이므로
       ∂L/∂z_{x,k} = (1/N) Σ_samples c_s · (1[k=a_s] − p_{x,k}),
     로 샘플별 계수 c_s = −ρ_s Â_s (unclipped) 또는 0 (clipped)을 한 번에 모은다.
   - k3 근사 KL: k3(ρ) = (ρ − 1) − log ρ (≥0) 가 KL(π_old || π_θ)의 비편향 추정임을 이용해
     학습 중 신뢰 영역 이탈을 진단한다.

2. GAE(λ, Generalized Advantage Estimation, Schulman et al., 2016)
       δ_t = r_t + γ V(s_{t+1}) − V(s_t)
       Â_t^{(λ)} = δ_t + γλ δ_{t+1} + ... = δ_t + γλ Â_{t+1}^{(λ)}
   - λ=0이면 1스텝 TD 잔차(분산 낮음, V가 틀리면 편향 큼),
     λ=1이면 몬테카를로 리턴 − V(편향 낮음, 분산 큼).
   - 유한 지평 MDP에서 V~가 참 Vπ와 다를 때의 **정확한 편향**은 후진 재귀로 계산된다:
       B_t(s,a) = γ Σ_{s'} P(s'|s,a) e(t+1,s') − e(t,s) + γλ Σ_{s'} P(s'|s,a) B̄_{t+1}(s'),
       e(t,s) = V~(t,s) − Vπ_t(s),  Â의 기댓값 = Aπ_t(s,a) + B_t(s,a).
     이 식을 수치 몬테카를로 편향과 비교해 검증한다.

3. RLHF에서의 KL 페널티
   - 보상에 페널티로 넣기(KL-in-reward, 고전 PPO-RLHF):
       r_t = r_RM(s_t, a_t) − β ( log π_θ(a_t|s_t) − log π_ref(a_t|s_t) )
     (보상은 상수로 취급하고, 샘플링 시점의 log π_old로 계산)
   - 손실에 직접 넣기(KL-in-loss):
       L = −L^CLIP + β · KL(π_θ || π_ref),  ∂KL/∂z_k = p_k (log p_k − log q_k − KL)
   - 두 방식 모두 최적점은 Day 19에서 유도한 KL-정규화 최적 정책
       π*_β(y|x) = π_ref(y|x) exp( r*(x,y) / β ) / Z(x)
     이다. PPO로 학습한 정책이 이 닫힌 해(π*_β)와 목표값 J*에 닿는지 확인한다.
   - β=0(페널티 없음)이면 보상 최대화에 몰려 KL이 폭주한다(reward hacking 대조군).

4. 장난감 모델 두 가지 (표준 라이브러리만 사용, NumPy 미사용)
   - tabular contextual bandit(프롬프트 x마다 K개 응답 로짓): PPO-Clip 다중 에폭(같은 배치를
     여러 번 재사용할 때 clip이 신뢰 영역을 지키는지), KL 페널티→닫힌 해 수렴.
   - 유한 지평 tabular MDP(2상태 × 2행동 × 지평 4): GAE(λ) 편향–분산.
"""

from __future__ import annotations

import math
from typing import Sequence

Vector = list[float]
Matrix = list[list[float]]

if hasattr(math, "sumprod"):  # Python 3.12+
    def _sumprod(a: Sequence[float], b: Sequence[float]) -> float:
        return math.sumprod(a, b)  # type: ignore[attr-defined]
else:
    def _sumprod(a: Sequence[float], b: Sequence[float]) -> float:
        return sum(map(lambda x, y: x * y, a, b))


# ---------------------------------------------------------------------------
# 오류 · 검증
# ---------------------------------------------------------------------------
class PPOError(ValueError):
    """PPO 구현의 잘못된 입력."""


def _check_finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PPOError(f"{name}은(는) 유한한 실수여야 합니다: {value!r}")
    v = float(value)
    if math.isnan(v) or math.isinf(v):
        raise PPOError(f"{name}은(는) 유한한 실수여야 합니다: {value!r}")
    return v


def check_clip_eps(eps: object) -> float | None:
    """clip 범위 ε. None이면 클립 없음(unclipped). 0 이상의 유한 실수만 허용."""
    if eps is None:
        return None
    v = _check_finite(eps, "clip_eps")
    if v < 0.0:
        raise PPOError("clip_eps는 0 이상이어야 합니다")
    return v


def check_positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise PPOError(f"{name}은(는) 양의 정수여야 합니다: {value!r}")
    return value


def check_nonnegative_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise PPOError(f"{name}은(는) 0 이상의 정수여야 합니다: {value!r}")
    return value


def check_vector(values: object, name: str, *, length: int | None = None, allow_empty: bool = False) -> list[float]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise PPOError(f"{name}은(는) 실수 목록이어야 합니다")
    out = [_check_finite(v, f"{name}[{i}]") for i, v in enumerate(values)]
    if not out and not allow_empty:
        raise PPOError(f"{name}이(가) 비어 있습니다")
    if length is not None and len(out) != length:
        raise PPOError(f"{name}의 길이가 {length}가 아닙니다: {len(out)}")
    return out


def check_matrix(rows: object, name: str) -> list[list[float]]:
    if isinstance(rows, (str, bytes)) or not isinstance(rows, Sequence) or len(rows) == 0:
        raise PPOError(f"{name}은(는) 비어 있지 않은 행렬이어야 합니다")
    out: list[list[float]] = []
    width: int | None = None
    for i, row in enumerate(rows):
        r = check_vector(row, f"{name}[{i}]")
        if width is None:
            width = len(r)
        elif len(r) != width:
            raise PPOError(f"{name}의 행 길이가 일정하지 않습니다")
        out.append(r)
    return out


def check_beta(beta: object, *, allow_zero: bool = False) -> float:
    v = _check_finite(beta, "beta")
    if v < 0.0 or (v == 0.0 and not allow_zero):
        raise PPOError("beta는 0보다 커야 합니다" + (" (0 허용)" if allow_zero else ""))
    return v


def check_gamma(gamma: object) -> float:
    v = _check_finite(gamma, "gamma")
    if not (0.0 < v <= 1.0):
        raise PPOError("gamma는 (0, 1] 범위여야 합니다")
    return v


def check_lam(lam: object) -> float:
    v = _check_finite(lam, "lam")
    if not (0.0 <= v <= 1.0):
        raise PPOError("lam은 [0, 1] 범위여야 합니다")
    return v


# ---------------------------------------------------------------------------
# 수학 도우미
# ---------------------------------------------------------------------------
def sigmoid(z: float) -> float:
    z = _check_finite(z, "z")
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def logsumexp(values: Sequence[float]) -> float:
    vals = check_vector(values, "values")
    m = max(vals)
    return m + math.log(sum(math.exp(v - m) for v in vals))


def log_softmax(logits: Sequence[float]) -> list[float]:
    vals = check_vector(logits, "logits")
    m = max(vals)
    lse = m + math.log(sum(math.exp(v - m) for v in vals))
    return [v - lse for v in vals]


def softmax(logits: Sequence[float]) -> list[float]:
    ls = log_softmax(logits)
    return [math.exp(v) for v in ls]


def kl_divergence(p: Sequence[float], q: Sequence[float], *, eps: float = 1e-300) -> float:
    """KL(p || q) = Σ p log(p/q). p=0인 항은 0으로 본다."""
    pv = check_vector(p, "p")
    qv = check_vector(q, "q", length=len(pv))
    if any(v < 0.0 for v in pv) or any(v < 0.0 for v in qv):
        raise PPOError("확률은 음수일 수 없습니다")
    total = 0.0
    for pi, qi in zip(pv, qv):
        if pi == 0.0:
            continue
        if qi <= 0.0:
            raise PPOError("q에 0인 항이 있으면 KL이 무한대입니다")
        total += pi * math.log(pi / max(qi, eps))
    return total


def total_variation(p: Sequence[float], q: Sequence[float]) -> float:
    pv = check_vector(p, "p")
    qv = check_vector(q, "q", length=len(pv))
    return 0.5 * sum(abs(a - b) for a, b in zip(pv, qv))


def entropy(p: Sequence[float]) -> float:
    """H(p) = −Σ p log p (0 log 0 = 0)."""
    pv = check_vector(p, "p")
    if any(v < 0.0 for v in pv):
        raise PPOError("확률은 음수일 수 없습니다")
    return -sum(v * math.log(v) for v in pv if v > 0.0)


def mean(values: Sequence[float]) -> float:
    vals = check_vector(values, "values")
    return sum(vals) / len(vals)


def stdev(values: Sequence[float]) -> float:
    """표본 표준편차(n−1). 값이 하나면 0."""
    vals = check_vector(values, "values")
    n = len(vals)
    if n < 2:
        return 0.0
    m = sum(vals) / n
    return math.sqrt(sum((v - m) ** 2 for v in vals) / (n - 1))


# ---------------------------------------------------------------------------
# PPO-Clip 핵심 함수들
# ---------------------------------------------------------------------------
def policy_ratio(logp: float, old_logp: float) -> float:
    """ρ = π_θ(a|s) / π_old(a|s) = exp(log π_θ − log π_old)."""
    return math.exp(_check_finite(logp, "logp") - _check_finite(old_logp, "old_logp"))


def clip_policy_ratio(ratio: float, clip_eps: float | None) -> float:
    """clip(ρ, 1−ε, 1+ε). clip_eps가 None이면 그대로."""
    r = _check_finite(ratio, "ratio")
    eps = check_clip_eps(clip_eps)
    if eps is None:
        return r
    lo = 1.0 - eps
    hi = 1.0 + eps
    if r < lo:
        return lo
    if r > hi:
        return hi
    return r


def clipped_surrogate(ratio: float, advantage: float, clip_eps: float | None) -> float:
    """f(ρ, Â) = min( ρÂ , clip(ρ, 1−ε, 1+ε)·Â ). clip_eps=None이면 ρÂ."""
    r = _check_finite(ratio, "ratio")
    a = _check_finite(advantage, "advantage")
    unclipped = r * a
    if clip_eps is None:
        return unclipped
    clipped = clip_policy_ratio(r, clip_eps) * a
    return unclipped if unclipped <= clipped else clipped


def is_clipped(ratio: float, advantage: float, clip_eps: float | None) -> bool:
    """min이 clip된 가지를 고르는가(= 기울기가 0이 되는가).

    Â>0이면 ρ > 1+ε, Â<0이면 ρ < 1−ε일 때 참. Â=0이거나 경계값이면 False.
    """
    r = _check_finite(ratio, "ratio")
    a = _check_finite(advantage, "advantage")
    eps = check_clip_eps(clip_eps)
    if eps is None or a == 0.0:
        return False
    return r * a > clip_policy_ratio(r, eps) * a


def ppo_logprob_coeff(ratio: float, advantage: float, clip_eps: float | None) -> float:
    """손실 L = −f(ρ, Â)의 log-확률에 대한 기울기 계수 ∂L/∂log π_θ(a|s).

    unclipped: −ρÂ,  clipped: 0.  (ρ = exp(log π_θ − log π_old)라 dρ/dlog π_θ = ρ)
    """
    r = _check_finite(ratio, "ratio")
    a = _check_finite(advantage, "advantage")
    if is_clipped(r, a, clip_eps):
        return 0.0
    return -r * a


def approx_kl_from_ratio(ratio: float) -> float:
    """Schulman의 k3 추정량: (ρ−1) − log ρ ≥ 0. ρ = π_θ/π_old이면 KL(π_old||π_θ) 추정."""
    r = _check_finite(ratio, "ratio")
    if r <= 0.0:
        raise PPOError("ratio는 0보다 커야 합니다")
    return (r - 1.0) - math.log(r)


def approx_kl(logp: float, old_logp: float) -> float:
    """k3 근사 KL(π_old || π_θ) = (ρ−1) − log ρ, ρ = exp(logp − old_logp)."""
    return approx_kl_from_ratio(policy_ratio(logp, old_logp))


def entropy_grad(probs_row: Sequence[float]) -> Vector:
    """softmax 로짓에 대한 엔트로피의 기울기: ∂H/∂z_k = −p_k (log p_k + H)."""
    p = check_vector(probs_row, "probs_row")
    if any(v < 0.0 for v in p):
        raise PPOError("확률은 음수일 수 없습니다")
    h = entropy(p)
    return [-pk * (math.log(pk) + h) if pk > 0.0 else 0.0 for pk in p]


def kl_to_ref_grad(probs_row: Sequence[float], ref_log_probs_row: Sequence[float]) -> Vector:
    """KL(π_θ || π_ref)의 로짓 기울기: ∂KL/∂z_k = p_k (log p_k − log q_k − KL)."""
    p = check_vector(probs_row, "probs_row")
    logq = check_vector(ref_log_probs_row, "ref_log_probs_row", length=len(p))
    if any(v < 0.0 for v in p):
        raise PPOError("확률은 음수일 수 없습니다")
    kl = 0.0
    for pi, lqi in zip(p, logq):
        if pi > 0.0:
            kl += pi * (math.log(pi) - lqi)
    return [pk * (math.log(pk) - lqk - kl) if pk > 0.0 else 0.0 for pk, lqk in zip(p, logq)]


Samples = Sequence[tuple[int, int, float]]


def _check_samples(samples: Samples, n_prompts: int, n_responses: int) -> list[tuple[int, int, float]]:
    if isinstance(samples, (str, bytes)) or not isinstance(samples, Sequence) or len(samples) == 0:
        raise PPOError("samples가 비어 있습니다")
    out: list[tuple[int, int, float]] = []
    for i, item in enumerate(samples):
        if not isinstance(item, (tuple, list)) or len(item) != 3:
            raise PPOError(f"samples[{i}]는 (prompt, action, advantage)여야 합니다")
        p, a, adv = item
        if isinstance(p, bool) or not isinstance(p, int) or not (0 <= p < n_prompts):
            raise PPOError(f"samples[{i}]의 prompt 인덱스가 범위를 벗어났습니다")
        if isinstance(a, bool) or not isinstance(a, int) or not (0 <= a < n_responses):
            raise PPOError(f"samples[{i}]의 action 인덱스가 범위를 벗어났습니다")
        out.append((p, a, _check_finite(adv, f"samples[{i}].advantage")))
    return out


def ppo_clip_loss(
    probs: Sequence[Sequence[float]],
    log_probs: Sequence[Sequence[float]],
    old_log_probs: Sequence[Sequence[float]],
    samples: Samples,
    clip_eps: float | None,
    *,
    entropy_coef: float = 0.0,
) -> float:
    """손실 = −(1/N) Σ_samples f(ρ_s, Â_s) − entropy_coef · mean_p H(π_p)."""
    eps = check_clip_eps(clip_eps)
    ent_coef = _check_finite(entropy_coef, "entropy_coef")
    if ent_coef < 0.0:
        raise PPOError("entropy_coef는 0 이상이어야 합니다")
    p_mat = check_matrix(probs, "probs")
    lp = check_matrix(log_probs, "log_probs")
    olp = check_matrix(old_log_probs, "old_log_probs")
    if not (len(p_mat) == len(lp) == len(olp)) or any(len(r) != len(p_mat[0]) for r in lp + olp):
        raise PPOError("probs/log_probs/old_log_probs의 모양이 다릅니다")
    n_prompts, n_responses = len(p_mat), len(p_mat[0])
    checked = _check_samples(samples, n_prompts, n_responses)
    total = 0.0
    for p, a, adv in checked:
        rho = policy_ratio(lp[p][a], olp[p][a])
        total += clipped_surrogate(rho, adv, eps)
    loss = -total / len(checked)
    if ent_coef:
        mean_h = sum(entropy(row) for row in p_mat) / n_prompts
        loss -= ent_coef * mean_h
    return loss


def ppo_batch_diagnostics(
    log_probs: Sequence[Sequence[float]],
    old_log_probs: Sequence[Sequence[float]],
    samples: Samples,
    clip_eps: float | None,
) -> dict[str, float]:
    """한 배치에 대한 클립 진단: 클립 비율, 평균 비율, k3 근사 KL, 최대 |log ρ|."""
    eps = check_clip_eps(clip_eps)
    lp = check_matrix(log_probs, "log_probs")
    olp = check_matrix(old_log_probs, "old_log_probs", )
    if len(lp) != len(olp) or len(lp[0]) != len(olp[0]):
        raise PPOError("log_probs/old_log_probs의 모양이 다릅니다")
    n_prompts, n_responses = len(lp), len(lp[0])
    checked = _check_samples(samples, n_prompts, n_responses)
    n = len(checked)
    clipped = 0
    clipped_pos = 0
    clipped_neg = 0
    sum_ratio = 0.0
    sum_k3 = 0.0
    max_abs_log_ratio = 0.0
    mean_adv_abs = 0.0
    for p, a, adv in checked:
        log_diff = lp[p][a] - olp[p][a]
        rho = math.exp(log_diff)
        sum_ratio += rho
        sum_k3 += (rho - 1.0) - log_diff
        max_abs_log_ratio = max(max_abs_log_ratio, abs(log_diff))
        mean_adv_abs += abs(adv)
        if is_clipped(rho, adv, eps):
            clipped += 1
            if adv > 0.0:
                clipped_pos += 1
            elif adv < 0.0:
                clipped_neg += 1
    return {
        "clip_fraction": clipped / n,
        "clipped_positive_fraction": clipped_pos / n,
        "clipped_negative_fraction": clipped_neg / n,
        "mean_ratio": sum_ratio / n,
        "mean_approx_kl": sum_k3 / n,
        "max_abs_log_ratio": max_abs_log_ratio,
        "mean_abs_advantage": mean_adv_abs / n,
    }


def ppo_clip_grad(
    probs: Sequence[Sequence[float]],
    log_probs: Sequence[Sequence[float]],
    old_log_probs: Sequence[Sequence[float]],
    samples: Samples,
    clip_eps: float | None,
    *,
    entropy_coef: float = 0.0,
) -> dict[str, object]:
    """tabular softmax 정책에서 PPO-Clip 손실의 로짓 기울기와 진단값.

    손실 L = −(1/N) Σ f(ρ_s, Â_s) − entropy_coef · mean_p H(π_p) 를 최소화하는 기울기.
    각 샘플의 log-확률 계수 c_s = −ρ_s Â_s (unclipped) 또는 0 (clipped).
    ∂L/∂z_{p,k} = (1/N)( w_{p,k} − p_{p,k} Σ_j w_{p,j} ) + (entropy_coef/P)·p_k(log p_k + H_p),
    w_{p,k} = Σ_{s: prompt=p, action=k} c_s.
    """
    eps = check_clip_eps(clip_eps)
    ent_coef = _check_finite(entropy_coef, "entropy_coef")
    if ent_coef < 0.0:
        raise PPOError("entropy_coef는 0 이상이어야 합니다")
    p_mat = check_matrix(probs, "probs")
    lp = check_matrix(log_probs, "log_probs")
    olp = check_matrix(old_log_probs, "old_log_probs")
    if len(p_mat) != len(lp) or len(p_mat) != len(olp):
        raise PPOError("probs/log_probs/old_log_probs의 행 수가 다릅니다")
    n_prompts, n_responses = len(p_mat), len(p_mat[0])
    if any(len(r) != n_responses for r in lp + olp):
        raise PPOError("probs/log_probs/old_log_probs의 열 수가 다릅니다")
    checked = _check_samples(samples, n_prompts, n_responses)
    n = len(checked)

    w = [[0.0] * n_responses for _ in range(n_prompts)]
    total_surrogate = 0.0
    for p, a, adv in checked:
        rho = policy_ratio(lp[p][a], olp[p][a])
        total_surrogate += clipped_surrogate(rho, adv, eps)
        w[p][a] += ppo_logprob_coeff(rho, adv, eps)
    loss = -total_surrogate / n

    grad: Matrix = []
    for p in range(n_prompts):
        row_w = w[p]
        sum_w = sum(row_w)
        row = [(row_w[k] - p_mat[p][k] * sum_w) / n for k in range(n_responses)]
        grad.append(row)
    if ent_coef:
        mean_h = sum(entropy(row) for row in p_mat) / n_prompts
        loss -= ent_coef * mean_h
        for p in range(n_prompts):
            eg = entropy_grad(p_mat[p])
            for k in range(n_responses):
                grad[p][k] += -ent_coef * eg[k] / n_prompts

    diag = ppo_batch_diagnostics(lp, olp, checked, eps)
    return {"loss": loss, "grad": grad, **diag}


# ---------------------------------------------------------------------------
# Adam (평탄한 실수 목록용) — Day 19와 같은 꼴
# ---------------------------------------------------------------------------
class AdamOptimizer:
    """평탄한 파라미터 목록에 대한 Adam."""

    def __init__(self, size: int, lr: float = 0.05, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8) -> None:
        self.size = check_positive_int(size, "size")
        self.lr = _check_finite(lr, "lr")
        if self.lr <= 0.0:
            raise PPOError("lr은 0보다 커야 합니다")
        self.beta1 = _check_finite(beta1, "beta1")
        self.beta2 = _check_finite(beta2, "beta2")
        self.eps = _check_finite(eps, "eps")
        if not (0.0 <= self.beta1 < 1.0) or not (0.0 <= self.beta2 < 1.0) or self.eps <= 0.0:
            raise PPOError("Adam 인자가 범위를 벗어났습니다")
        self.m = [0.0] * self.size
        self.v = [0.0] * self.size
        self.t = 0

    def step(self, params: Sequence[float], grad: Sequence[float]) -> list[float]:
        if len(params) != self.size or len(grad) != self.size:
            raise PPOError(f"Adam은 크기 {self.size}의 파라미터와 그래디언트가 필요합니다")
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
# Tabular 정책 · contextual bandit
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

    def entropy(self) -> float:
        return sum(entropy(row) for row in self.probs()) / self.n_prompts

    def copy(self) -> "TabularPolicy":
        return TabularPolicy([row[:] for row in self.logits])

    def flatten(self) -> list[float]:
        return [v for row in self.logits for v in row]

    @staticmethod
    def from_flat(values: Sequence[float], n_prompts: int, n_responses: int) -> "TabularPolicy":
        flat = check_vector(values, "values", length=n_prompts * n_responses)
        return TabularPolicy([flat[x * n_responses:(x + 1) * n_responses] for x in range(n_prompts)])


def sample_action(prob_row: Sequence[float], rng) -> int:
    """주어진 확률 행에서 하나의 행동을 샘플링(누적확률 방식, 경계는 마지막 행동으로)."""
    p = check_vector(prob_row, "prob_row")
    if any(v < 0.0 for v in p):
        raise PPOError("확률은 음수일 수 없습니다")
    total = sum(p)
    if total <= 0.0:
        raise PPOError("확률의 합이 0입니다")
    u = rng.random() * total
    acc = 0.0
    for i, pk in enumerate(p):
        acc += pk
        if u < acc:
            return i
    return len(p) - 1


def check_bandit_data(rewards: Sequence[Sequence[float]], ref_logits: Sequence[Sequence[float]]) -> tuple[Matrix, Matrix]:
    r = check_matrix(rewards, "rewards")
    ref = check_matrix(ref_logits, "ref_logits")
    if len(r) != len(ref) or len(r[0]) != len(ref[0]):
        raise PPOError("rewards와 ref_logits의 모양이 다릅니다")
    return r, ref


def bandit_expected_reward(probs: Sequence[Sequence[float]], rewards: Sequence[Sequence[float]]) -> float:
    """프롬프트 평균 기대 보상 E_π[r] = mean_p Σ_y π(y|x) r(x,y)."""
    p = check_matrix(probs, "probs")
    r = check_matrix(rewards, "rewards")
    if len(p) != len(r) or len(p[0]) != len(r[0]):
        raise PPOError("probs와 rewards의 모양이 다릅니다")
    return sum(_sumprod(pi, ri) for pi, ri in zip(p, r)) / len(p)


def bandit_kl(probs: Sequence[Sequence[float]], ref_probs: Sequence[Sequence[float]]) -> float:
    """프롬프트 평균 KL(π || π_ref)."""
    p = check_matrix(probs, "probs")
    q = check_matrix(ref_probs, "ref_probs")
    if len(p) != len(q) or len(p[0]) != len(q[0]):
        raise PPOError("probs와 ref_probs의 모양이 다릅니다")
    return sum(kl_divergence(pi, qi) for pi, qi in zip(p, q)) / len(p)


def bandit_tv(probs: Sequence[Sequence[float]], other: Sequence[Sequence[float]]) -> float:
    """프롬프트 평균 TV 거리."""
    p = check_matrix(probs, "probs")
    q = check_matrix(other, "other")
    if len(p) != len(q) or len(p[0]) != len(q[0]):
        raise PPOError("probs와 other의 모양이 다릅니다")
    return sum(total_variation(pi, qi) for pi, qi in zip(p, q)) / len(p)


def bandit_objective(
    probs: Sequence[Sequence[float]],
    rewards: Sequence[Sequence[float]],
    ref_probs: Sequence[Sequence[float]],
    beta: float,
) -> float:
    """KL-정규화 목표 J(π) = E_π[r] − β · KL(π || π_ref)."""
    b = _check_finite(beta, "beta")
    if b < 0.0:
        raise PPOError("beta는 0 이상이어야 합니다")
    return bandit_expected_reward(probs, rewards) - b * bandit_kl(probs, ref_probs)


def optimal_bandit_logits(ref_logits: Sequence[Sequence[float]], rewards: Sequence[Sequence[float]], beta: float) -> Matrix:
    """KL-정규화 최적 정책의 로짓: log π*_β ∝ ref_logits + r*/β (Day 19의 닫힌 해)."""
    r, ref = check_bandit_data(rewards, ref_logits)
    b = check_beta(beta)
    return [[ref[p][k] + r[p][k] / b for k in range(len(r[p]))] for p in range(len(r))]


def optimal_bandit_policy(ref_logits: Sequence[Sequence[float]], rewards: Sequence[Sequence[float]], beta: float) -> TabularPolicy:
    return TabularPolicy(optimal_bandit_logits(ref_logits, rewards, beta))


def optimal_bandit_objective(ref_logits: Sequence[Sequence[float]], rewards: Sequence[Sequence[float]], beta: float) -> float:
    """J*(β) = β · mean_p log Σ_y π_ref(y|x) exp(r*(x,y)/β)."""
    r, ref = check_bandit_data(rewards, ref_logits)
    b = check_beta(beta)
    total = 0.0
    for ref_row, r_row in zip(ref, r):
        lse_ref = logsumexp(ref_row)
        lse_tilt = logsumexp([ref_row[k] + r_row[k] / b for k in range(len(ref_row))])
        total += b * (lse_tilt - lse_ref)
    return total / len(ref)


def kl_penalized_reward(reward: float, logp: float, ref_logp: float, beta: float) -> float:
    """보상에 넣는 per-step KL 페널티: r − β (log π_θ(a|s) − log π_ref(a|s))."""
    rw = _check_finite(reward, "reward")
    b = _check_finite(beta, "beta")
    if b < 0.0:
        raise PPOError("beta는 0 이상이어야 합니다")
    return rw - b * (_check_finite(logp, "logp") - _check_finite(ref_logp, "ref_logp"))


def sample_bandit_batch(probs: Sequence[Sequence[float]], n_per_prompt: int, rng) -> list[tuple[int, int]]:
    """프롬프트마다 n_per_prompt개 행동을 샘플링해 (prompt, action) 목록으로 반환."""
    p = check_matrix(probs, "probs")
    n = check_positive_int(n_per_prompt, "n_per_prompt")
    out: list[tuple[int, int]] = []
    for x, row in enumerate(p):
        for _ in range(n):
            out.append((x, sample_action(row, rng)))
    return out


def train_bandit_ppo(
    rewards: Sequence[Sequence[float]],
    ref_logits: Sequence[Sequence[float]],
    beta: float,
    *,
    iterations: int = 200,
    batch_per_prompt: int = 64,
    epochs: int = 4,
    clip_eps: float | None = 0.2,
    lr: float = 0.05,
    seed: int = 0,
    kl_mode: str = "reward",
    init_logits: Sequence[Sequence[float]] | None = None,
    entropy_coef: float = 0.0,
    record_every: int = 1,
) -> tuple[TabularPolicy, list[dict[str, float]]]:
    """tabular contextual bandit에서 PPO-Clip 학습(단일 스텝 에피소드).

    kl_mode:
      "reward" — per-sample 보상 r − β (log π_old − log π_ref)로 KL 페널티(고전 PPO-RLHF)
      "loss"   — 보상은 r* 그대로, 손실에 + β·KL(π_θ || π_ref)를 직접 더함(exact KL)
      "none"   — KL 제어 없음(β는 목표값 평가에만 쓰임)
    """
    import random

    r_mat, ref_mat = check_bandit_data(rewards, ref_logits)
    b = check_beta(beta, allow_zero=True)
    if kl_mode not in ("reward", "loss", "none"):
        raise PPOError("kl_mode는 'reward', 'loss', 'none' 중 하나여야 합니다")
    iterations = check_positive_int(iterations, "iterations")
    batch_per_prompt = check_positive_int(batch_per_prompt, "batch_per_prompt")
    epochs = check_positive_int(epochs, "epochs")
    eps = check_clip_eps(clip_eps)
    record_every = check_nonnegative_int(record_every, "record_every")
    ent_coef = _check_finite(entropy_coef, "entropy_coef")
    if ent_coef < 0.0:
        raise PPOError("entropy_coef는 0 이상이어야 합니다")

    n_prompts, n_responses = len(r_mat), len(r_mat[0])
    ref_policy = TabularPolicy(ref_mat)
    ref_probs = ref_policy.probs()
    ref_log_probs = ref_policy.log_probs()
    policy = ref_policy.copy() if init_logits is None else TabularPolicy(init_logits)
    if policy.n_prompts != n_prompts or policy.n_responses != n_responses:
        raise PPOError("init_logits의 모양이 rewards와 다릅니다")
    has_opt = b > 0.0
    opt_probs = optimal_bandit_policy(ref_mat, r_mat, b).probs() if has_opt else None
    opt_obj = optimal_bandit_objective(ref_mat, r_mat, b) if has_opt else None

    rng = random.Random(seed)
    params = policy.flatten()
    opt = AdamOptimizer(len(params), lr=lr)
    history: list[dict[str, float]] = []

    def snapshot(iteration: int, extra: dict[str, float] | None = None) -> dict[str, float]:
        nonlocal policy
        probs_now = policy.probs()
        entry: dict[str, float] = {
            "iteration": float(iteration),
            "expected_reward": bandit_expected_reward(probs_now, r_mat),
            "kl_ref": bandit_kl(probs_now, ref_probs),
            "objective": bandit_objective(probs_now, r_mat, ref_probs, b),
            "entropy": sum(entropy(row) for row in probs_now) / n_prompts,
        }
        if has_opt and opt_probs is not None and opt_obj is not None:
            entry["objective_gap"] = opt_obj - entry["objective"]
            entry["tv_to_optimal"] = bandit_tv(probs_now, opt_probs)
        if extra:
            entry.update(extra)
        return entry

    if record_every:
        history.append(snapshot(0, {"clip_fraction": 0.0, "mean_ratio": 1.0, "mean_approx_kl": 0.0,
                                     "max_abs_log_ratio": 0.0, "step_kl": 0.0, "loss": 0.0}))

    for it in range(1, iterations + 1):
        old_probs = policy.probs()
        old_log_probs = policy.log_probs()

        if kl_mode == "reward":
            pen_rewards = [
                [kl_penalized_reward(r_mat[p][k], old_log_probs[p][k], ref_log_probs[p][k], b) for k in range(n_responses)]
                for p in range(n_prompts)
            ]
        else:
            pen_rewards = [row[:] for row in r_mat]

        # 프롬프트별 정확한 기대 보상(행동가치)을 baseline으로 쓴다 → 분산 0의 기준선
        baseline = [_sumprod(old_probs[p], pen_rewards[p]) for p in range(n_prompts)]
        batch = sample_bandit_batch(old_probs, batch_per_prompt, rng)
        samples = [(p, a, pen_rewards[p][a] - baseline[p]) for p, a in batch]

        last_loss = 0.0
        for _epoch in range(epochs):
            probs_now = policy.probs()
            log_probs_now = policy.log_probs()
            res = ppo_clip_grad(probs_now, log_probs_now, old_log_probs, samples, eps, entropy_coef=ent_coef)
            grad = res["grad"]
            assert isinstance(grad, list)
            last_loss = float(res["loss"])
            if kl_mode == "loss" and b > 0.0:
                for p in range(n_prompts):
                    kg = kl_to_ref_grad(probs_now[p], ref_log_probs[p])
                    for k in range(n_responses):
                        grad[p][k] += b * kg[k] / n_prompts
                    last_loss += b * kl_divergence(probs_now[p], ref_probs[p]) / n_prompts
            grad_flat = [v for row in grad for v in row]
            params = opt.step(params, grad_flat)
            policy = TabularPolicy.from_flat(params, n_prompts, n_responses)

        if record_every and it % record_every == 0:
            new_probs = policy.probs()
            new_log_probs = policy.log_probs()
            diag = ppo_batch_diagnostics(new_log_probs, old_log_probs, samples, eps)
            step_kl = sum(kl_divergence(np_, op_) for np_, op_ in zip(new_probs, old_probs)) / n_prompts
            history.append(snapshot(it, {
                "clip_fraction": diag["clip_fraction"],
                "clipped_positive_fraction": diag["clipped_positive_fraction"],
                "clipped_negative_fraction": diag["clipped_negative_fraction"],
                "mean_ratio": diag["mean_ratio"],
                "mean_approx_kl": diag["mean_approx_kl"],
                "max_abs_log_ratio": diag["max_abs_log_ratio"],
                "step_kl": step_kl,
                "loss": last_loss,
            }))

    return policy, history


# ---------------------------------------------------------------------------
# GAE(λ) · 유한 지평 MDP
# ---------------------------------------------------------------------------
def gae_advantages(
    rewards: Sequence[float],
    values: Sequence[float],
    gamma: float,
    lam: float,
    *,
    bootstrap: float = 0.0,
) -> list[float]:
    """GAE(λ): δ_t = r_t + γ V_{t+1} − V_t,  Â_t = δ_t + γλ Â_{t+1} (마지막 Â_{T−1}=δ_{T−1}).

    rewards 길이 T, values는 V(s_0)..V(s_{T−1}) 길이 T. V(s_T)는 bootstrap(기본 0).
    """
    rw = check_vector(rewards, "rewards")
    vv = check_vector(values, "values", length=len(rw))
    g = check_gamma(gamma)
    l = check_lam(lam)
    boot = _check_finite(bootstrap, "bootstrap")
    T = len(rw)
    adv = [0.0] * T
    adv_next = 0.0
    next_value = boot
    for t in range(T - 1, -1, -1):
        delta = rw[t] + g * next_value - vv[t]
        adv[t] = delta + g * l * adv_next
        next_value = vv[t]
        adv_next = adv[t]
    return adv


def gae_returns(
    rewards: Sequence[float],
    values: Sequence[float],
    gamma: float,
    lam: float,
    *,
    bootstrap: float = 0.0,
) -> list[float]:
    """TD(λ) 리턴 추정 Â_t + V(s_t) — 가치 함수 학습의 회귀 목표."""
    adv = gae_advantages(rewards, values, gamma, lam, bootstrap=bootstrap)
    vv = check_vector(values, "values", length=len(adv))
    return [a + v for a, v in zip(adv, vv)]


def discounted_returns(rewards: Sequence[float], gamma: float, *, bootstrap: float = 0.0) -> list[float]:
    """몬테카를로 리턴 G_t = Σ_{l≥t} γ^{l−t} r_l + γ^{T−t} bootstrap."""
    rw = check_vector(rewards, "rewards", allow_empty=True)
    g = check_gamma(gamma)
    boot = _check_finite(bootstrap, "bootstrap")
    T = len(rw)
    out = [0.0] * T
    nxt = boot
    for t in range(T - 1, -1, -1):
        out[t] = rw[t] + g * nxt
        nxt = out[t]
    return out


def check_mdp(
    pi: Sequence[Sequence[float]],
    rewards: Sequence[Sequence[float]],
    trans: Sequence[Sequence[Sequence[float]]],
    terminal_values: Sequence[float],
) -> tuple[Matrix, Matrix, list[list[Matrix]], Vector]:
    """유한 지평 tabular MDP 입력 검사.

    pi[s][a] 확률, rewards[s][a], trans[s][a][s'] 확률(각 s,a에서 합 1), terminal_values[s].
    """
    p = check_matrix(pi, "pi")
    r = check_matrix(rewards, "rewards")
    n_states, n_actions = len(p), len(p[0])
    if len(r) != n_states or any(len(row) != n_actions for row in r):
        raise PPOError("pi와 rewards의 모양이 다릅니다")
    for row in p:
        if any(v < 0.0 for v in row) or abs(sum(row) - 1.0) > 1e-9:
            raise PPOError("pi의 각 행은 합이 1인 확률이어야 합니다")
    if not isinstance(trans, Sequence) or len(trans) != n_states:
        raise PPOError("trans의 상태 수가 맞지 않습니다")
    t_out: list[list[Matrix]] = []
    for s in range(n_states):
        if not isinstance(trans[s], Sequence) or len(trans[s]) != n_actions:
            raise PPOError("trans의 행동 수가 맞지 않습니다")
        rows: Matrix = []
        for a in range(n_actions):
            row = check_vector(trans[s][a], f"trans[{s}][{a}]", length=n_states)
            if any(v < 0.0 for v in row) or abs(sum(row) - 1.0) > 1e-9:
                raise PPOError("전이 확률의 합은 1이어야 합니다")
            rows.append(row)
        t_out.append(rows)
    tv = check_vector(terminal_values, "terminal_values", length=n_states)
    return p, r, t_out, tv


def finite_horizon_values(
    pi: Sequence[Sequence[float]],
    rewards: Sequence[Sequence[float]],
    trans: Sequence[Sequence[Sequence[float]]],
    terminal_values: Sequence[float],
    gamma: float,
    horizon: int,
) -> dict[str, object]:
    """유한 지평 T=horizon에서 Vπ_t(s), Qπ_t(s,a), Aπ_t(s,a)를 후진 재귀로 정확히 계산."""
    p, r, t_out, tv = check_mdp(pi, rewards, trans, terminal_values)
    g = check_gamma(gamma)
    T = check_positive_int(horizon, "horizon")
    n_states, n_actions = len(p), len(p[0])

    values: list[Vector] = [[0.0] * n_states for _ in range(T + 1)]
    q_all: list[list[Vector]] = []
    a_all: list[list[Vector]] = []
    values[T] = tv[:]
    for t in range(T - 1, -1, -1):
        q_t: list[Vector] = []
        a_t: list[Vector] = []
        v_t: Vector = [0.0] * n_states
        v_next = values[t + 1]
        for s in range(n_states):
            q_row: Vector = []
            for a in range(n_actions):
                q_val = r[s][a] + g * _sumprod(t_out[s][a], v_next)
                q_row.append(q_val)
            v_val = _sumprod(p[s], q_row)
            v_t[s] = v_val
            q_t.append(q_row)
            a_t.append([q_val - v_val for q_val in q_row])
        values[t] = v_t
        q_all.append(q_t)
        a_all.append(a_t)
    q_all.reverse()
    a_all.reverse()
    return {"horizon": T, "values": values, "q": q_all, "advantages": a_all}


def expected_gae_bias(
    pi: Sequence[Sequence[float]],
    rewards: Sequence[Sequence[float]],
    trans: Sequence[Sequence[Sequence[float]]],
    v_true: Sequence[Sequence[float]],
    v_approx: Sequence[Sequence[float]],
    gamma: float,
    lam: float,
) -> Matrix:
    """GAE(λ)의 정확한 기대 편향 B_t(s,a) = E[Â_t^{(λ)} | s_t=s, a_t=a] − Aπ_t(s,a).

    후진 재귀:
        e(t,s) = V~(t,s) − Vπ_t(s)
        B_t(s,a) = γ Σ_{s'} P(s'|s,a) e(t+1,s') − e(t,s) + γλ Σ_{s'} P(s'|s,a) B̄_{t+1}(s'),
        B̄_t(s) = Σ_a π(a|s) B_t(s,a),   B_T(s,a) = 0.
    v_true/v_approx: (T+1) × S 행렬, t=0..T. 반환: T × S × A (t=0..T−1).
    """
    p = check_matrix(pi, "pi")
    n_states, n_actions = len(p), len(p[0])
    for row in p:
        if any(v < 0.0 for v in row) or abs(sum(row) - 1.0) > 1e-9:
            raise PPOError("pi의 각 행은 합이 1인 확률이어야 합니다")
    if not isinstance(trans, Sequence) or len(trans) != n_states:
        raise PPOError("trans의 상태 수가 맞지 않습니다")
    t_out: list[list[Matrix]] = []
    for s in range(n_states):
        if not isinstance(trans[s], Sequence) or len(trans[s]) != n_actions:
            raise PPOError("trans의 행동 수가 맞지 않습니다")
        rows: Matrix = []
        for a in range(n_actions):
            row = check_vector(trans[s][a], f"trans[{s}][{a}]", length=n_states)
            if any(v < 0.0 for v in row) or abs(sum(row) - 1.0) > 1e-9:
                raise PPOError("전이 확률의 합은 1이어야 합니다")
            rows.append(row)
        t_out.append(rows)
    g = check_gamma(gamma)
    l = check_lam(lam)
    vt = check_matrix(v_true, "v_true")
    va = check_matrix(v_approx, "v_approx")
    if len(vt) != len(va) or len(vt[0]) != len(va[0]):
        raise PPOError("v_true와 v_approx의 모양이 다릅니다")
    if len(vt[0]) != n_states:
        raise PPOError("v_true의 상태 수가 pi와 다릅니다")
    T = len(vt) - 1
    if T < 1:
        raise PPOError("v_true는 t=0..T (T≥1)를 포함해야 합니다")
    bias: list[Matrix] = [[[0.0] * n_actions for _ in range(n_states)] for _ in range(T)]
    # B̄_T(s) = 0 에서 시작해 t=T−1..0 후진
    bbar_next: Vector = [0.0] * n_states
    for t in range(T - 1, -1, -1):
        bbar_cur: Vector = [0.0] * n_states
        for s in range(n_states):
            e_t = va[t][s] - vt[t][s]
            for a in range(n_actions):
                e_next = _sumprod(t_out[s][a], [va[t + 1][sp] - vt[t + 1][sp] for sp in range(n_states)])
                b_sa = g * e_next - e_t + g * l * _sumprod(t_out[s][a], bbar_next)
                bias[t][s][a] = b_sa
            bbar_cur[s] = _sumprod(p[s], bias[t][s])
        bbar_next = bbar_cur
    return bias


def expected_gae_tables(
    pi: Sequence[Sequence[float]],
    rewards: Sequence[Sequence[float]],
    trans: Sequence[Sequence[Sequence[float]]],
    terminal_values: Sequence[float],
    v_true: Sequence[Sequence[float]],
    v_approx: Sequence[Sequence[float]],
    gamma: float,
    lam: float,
) -> dict[str, object]:
    """참 우위 Aπ_t(s,a)와 GAE(λ)의 정확한 기댓값 E[Â_λ|s,a] = Aπ + B 표를 함께 반환."""
    n_states = len(pi)
    a_tables = finite_horizon_values(pi, rewards, trans, terminal_values, gamma, len(v_true) - 1)
    adv_true = a_tables["advantages"]
    bias = expected_gae_bias(pi, rewards, trans, v_true, v_approx, gamma, lam)
    expected = [
        [[adv_true[t][s][a] + bias[t][s][a] for a in range(len(adv_true[t][s]))] for s in range(n_states)]
        for t in range(len(adv_true))
    ]
    return {"true_advantages": adv_true, "bias": bias, "expected_advantages": expected}
