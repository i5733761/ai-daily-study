"""Day 19 실험 — DPO(Direct Preference Optimization) vs Bradley-Terry 보상 모델.

[1] `bt_reward_model` — BT 보상 모델 vs DPO 데이터 스케일링
    - 프롬프트 4개 × 응답 6개, 특징 5차원. 참 보상 r*(x,y) = w*·φ(x,y).
    - 선호 쌍은 BT로 라벨링(σ(r*_a − r*_b)). 학습 쌍 수 N = 16..1024.
    - (a) BT 선형 보상 모델: 쌍 손실 −log σ(w·Δφ)를 Adam으로 최소화.
    - (b) DPO: 프롬프트별 tabular softmax 정책을 참조 정책에서 시작해 DPO 손실로 학습.
    - held-out 쌍 정확도(베이즈 상한 포함), BT RM의 보정(calibration)·가중치 복원.

[2] `dpo_bandit` — tabular contextual bandit에서 DPO 해와 KL-정규화 최적 정책의 일치
    - 프롬프트 3개 × 응답 4개, 참 보상 r*와 참조 로짓 π_ref 고정, 학습 쌍 3000.
    - β ∈ {0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0}로 DPO 학습.
    - 각 β에서 정책의 기대 보상·KL(π||π_ref)·목표 J를 이론적 최적 π*_β ∝ π_ref exp(r*/β)와 비교.
    - 보상–KL 프론티어(β 연속 스윕), 암묵적 보상 r̂ = β log(π/π_ref) vs 참 보상 차이.

[3] `dpo_sequences` — 작은 자기회귀 언어모델(MarkovLM)에서 DPO vs SFT-on-chosen
    - 프롬프트 2개, 어휘 5개, 길이 3 → 응답 125개(완전 열거 가능). 파라미터 60개.
    - 참 보상 r*(x, y): 토큰 개수 + 목표 bigram/위치 보너스로 정한 해석 가능한 점수.
    - β ∈ {0.25, 0.5, 1.0, 2.0} DPO vs SFT(chosen만 최대화) 기준선, 시드 2개.
    - 학습 중 held-out 선호 정확도·KL·목표 곡선, 최종 정책 vs π*_β, 마진 분포.

[4] `gradient_weighting` — DPO 기울기 가중치 σ(−m)의 역할
    - 마진 m에 따른 DPO 손실·기울기 가중치 곡선(해석식).
    - 같은 bandit에서 가중치를 1로 고정한 "unweighted contrastive" 변형과 비교:
      DPO는 마진이 커지면 기울기가 꺼져 KL-정규화 최적점에서 멈추지만,
      가중치를 1로 두면 목표 J가 무너질 때까지 밀어붙인다.

실행:
    python3 day19/experiment.py
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
import time

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:  # 스크립트로 단독 실행될 때 day19를 찾기 위해
    sys.path.insert(0, _ROOT)

try:  # 패키지로 import 될 때
    from . import code as dpo
except ImportError:  # 폴더 안에서 단독 실행될 때
    import code as dpo  # type: ignore[no-redef]

RESULT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "day19_results.json")

# ---------------------------------------------------------------------------
# 실험 설정
# ---------------------------------------------------------------------------
SEED = 2027

# [1] BT RM vs DPO 데이터 스케일링
E1_PROMPTS, E1_RESPONSES, E1_DIM = 4, 6, 5
E1_TRUE_WEIGHTS = [1.0, -0.8, 0.6, 0.5, -0.4]
E1_FEATURE_SEED = 1901
E1_REF_SEED = 1902
E1_DATA_SEED = 1903
E1_TEST_SEED = 1904
E1_TEST_PAIRS = 3000
E1_SIZES = (16, 32, 64, 128, 256, 512, 1024)
E1_SEEDS = (0, 1, 2)
E1_RM_STEPS, E1_RM_LR, E1_RM_L2 = 200, 0.1, 1e-3
E1_DPO_STEPS, E1_DPO_LR, E1_DPO_BETA = 200, 0.05, 1.0
E1_CALIBRATION_SIZE, E1_CALIBRATION_SEED = 1024, 0
CALIBRATION_BINS = 10

# [2] DPO bandit
E2_REWARDS = [
    [1.2, 0.2, -0.4, 0.7],
    [-0.6, 0.9, 0.1, 0.4],
    [0.3, -1.1, 0.8, 1.5],
]
E2_REF_LOGITS = [
    [0.4, -0.2, 0.0, 0.3],
    [-0.1, 0.2, 0.5, -0.3],
    [0.0, 0.1, -0.4, 0.2],
]
E2_PROMPTS = len(E2_REWARDS)
E2_RESPONSES = len(E2_REWARDS[0])
E2_TRAIN_PAIRS, E2_TEST_PAIRS = 3000, 2000
E2_DATA_SEED, E2_TEST_SEED = 2901, 2902
E2_BETAS = (0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0)
E2_STEPS, E2_LR = 1500, 0.05
E2_FRONTIER_BETAS = tuple(round(0.05 * (100.0 ** (i / 29.0)), 6) for i in range(30))  # 0.05 → 5.0 로그 등간격
E2_CURVE_BETA = 0.5
E2_CURVE_EVERY = 25
E2_UNWEIGHTED_BETAS = (0.5, 1.0)
E2_UNWEIGHTED_EVERY = 10

# [3] DPO sequences (MarkovLM)
E3_PROMPTS, E3_VOCAB, E3_LENGTH = 2, 5, 3
E3_REF_SEED = 3901
E3_REF_STD = 0.7
E3_DATA_SEED = 3902
E3_TEST_SEED = 3903
E3_TRAIN_PAIRS, E3_TEST_PAIRS = 400, 600
E3_REWARD_SCALE = 1.4
E3_BETAS = (0.25, 0.5, 1.0, 2.0)
E3_SEEDS = (0, 1)
E3_STEPS, E3_LR = 250, 0.05
E3_RECORD_EVERY = 25
E3_HIST_BINS = (-4.0, -2.0, 0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0)

# [4] 기울기 가중치
E4_MARGIN_MIN, E4_MARGIN_MAX, E4_MARGIN_STEP = -4.0, 4.0, 0.25
E4_STEPS = E2_STEPS
E4_LR = E2_LR


# ---------------------------------------------------------------------------
# 도우미
# ---------------------------------------------------------------------------
def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def stdev(values: list[float]) -> float:
    """표본 표준편차(n−1). 값이 하나면 0."""
    n = len(values)
    if n < 2:
        return 0.0
    m = mean(values)
    return math.sqrt(sum((v - m) ** 2 for v in values) / (n - 1))


def _round(value: float | None, sig: int = 6) -> float | None:
    if value is None:
        return None
    if math.isinf(value) or math.isnan(value):
        return None
    if value == 0.0:
        return 0.0
    return float(f"{value:.{sig}g}")


def _clean(obj: object, sig: int = 6) -> object:
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return obj
    if isinstance(obj, int):
        return obj
    if isinstance(obj, float):
        return _round(obj, sig)
    if isinstance(obj, dict):
        return {str(k): _clean(v, sig) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v, sig) for v in obj]
    return obj


def save_results(payload: dict[str, object], path: str = RESULT_PATH) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(_clean(payload), fh, ensure_ascii=False, indent=2)
    return path


def load_results(path: str = RESULT_PATH) -> dict[str, object]:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def sample_bt_pairs(
    rewards: list[list[float]],
    n_pairs: int,
    seed: int,
) -> tuple[list[tuple[int, int, int]], list[int]]:
    """프롬프트·비순서 쌍 {a<b}를 균등 추출하고 BT 확률로 결과를 샘플링한다.

    반환: ([(prompt, chosen, rejected)] × n_pairs, [outcome] × n_pairs).
    outcome=1이면 a가 이겼다는 뜻이고, 그때 chosen=a, rejected=b.
    """
    if len(rewards) == 0 or len(rewards[0]) < 2:
        raise ValueError("응답이 2개 이상인 프롬프트가 필요합니다")
    k = len(rewards[0])
    rng = random.Random(seed)
    pairs: list[tuple[int, int, int]] = []
    outcomes: list[int] = []
    while len(pairs) < n_pairs:
        x = rng.randrange(len(rewards))
        a = rng.randrange(k)
        b = rng.randrange(k)
        if a == b:
            continue
        if a > b:
            a, b = b, a
        p_a_wins = dpo.sigmoid(rewards[x][a] - rewards[x][b])
        outcome = 1 if rng.random() < p_a_wins else 0
        pairs.append((x, a, b) if outcome == 1 else (x, b, a))
        outcomes.append(outcome)
    return pairs, outcomes


def bayes_pair_ceiling(rewards: list[list[float]], pairs: list[tuple[int, int, int]]) -> float:
    """BT 라벨이 확률적일 때의 베이즈 정확도 상한 = 평균 σ(|Δr*|)."""
    return mean([dpo.sigmoid(abs(rewards[x][w] - rewards[x][l])) for x, w, l in pairs])


def sample_bt_ordered(
    rewards: list[list[float]],
    n_pairs: int,
    seed: int,
) -> list[tuple[int, int, int, int]]:
    """순서 있는 쌍 (a, b)를 균등 추출하고 결과 y~Bernoulli(σ(r_a − r_b))를 샘플링한다.

    반환 항목은 (prompt, a, b, y)이고 y=1이면 a가, y=0이면 b가 선호된다.
    특징 차이는 항상 φ(a) − φ(b), 라벨은 y로 두어 보정(calibration)을 잴 수 있다.
    """
    k = len(rewards[0])
    rng = random.Random(seed)
    out: list[tuple[int, int, int, int]] = []
    while len(out) < n_pairs:
        p = rng.randrange(len(rewards))
        a = rng.randrange(k)
        b = rng.randrange(k)
        if a == b:
            continue
        y = 1 if rng.random() < dpo.sigmoid(rewards[p][a] - rewards[p][b]) else 0
        out.append((p, a, b, y))
    return out


def _summary(values: list[float]) -> dict[str, float]:
    return {"mean": mean(values), "std": stdev(values), "values": values}


# ---------------------------------------------------------------------------
# [1] BT 보상 모델 vs DPO — 데이터 스케일링
# ---------------------------------------------------------------------------
def make_e1_features(
    prompts: int = E1_PROMPTS,
    responses: int = E1_RESPONSES,
    dim: int = E1_DIM,
    seed: int = E1_FEATURE_SEED,
) -> list[list[list[float]]]:
    rng = random.Random(seed)
    return [[[rng.gauss(0.0, 1.0) for _ in range(dim)] for _ in range(responses)] for _ in range(prompts)]


def e1_rewards(features: list[list[list[float]]], weights: list[float] = E1_TRUE_WEIGHTS) -> list[list[float]]:
    return [[sum(w * f for w, f in zip(weights, feat)) for feat in row] for row in features]


def e1_pair_diffs(
    features: list[list[list[float]]],
    pairs: list[tuple[int, int, int]],
) -> list[list[float]]:
    return [[a - b for a, b in zip(features[x][w], features[x][l])] for x, w, l in pairs]


def e1_ref_logits(
    prompts: int = E1_PROMPTS,
    responses: int = E1_RESPONSES,
    seed: int = E1_REF_SEED,
) -> list[list[float]]:
    rng = random.Random(seed)
    return [[rng.gauss(0.0, 0.5) for _ in range(responses)] for _ in range(prompts)]


def _calibration_bins(probs: list[float], labels: list[int], n_bins: int = CALIBRATION_BINS) -> list[dict[str, float]]:
    """예측 확률을 [0,1] 등폭 구간으로 나눠 구간별 예측 평균과 실제 빈도를 잰다."""
    bins: list[dict[str, float]] = []
    counts = [0] * n_bins
    sum_p = [0.0] * n_bins
    sum_y = [0] * n_bins
    for p, y in zip(probs, labels):
        idx = min(int(p * n_bins), n_bins - 1)
        counts[idx] += 1
        sum_p[idx] += p
        sum_y[idx] += y
    for i in range(n_bins):
        if counts[i] == 0:
            continue
        bins.append({
            "bin_low": i / n_bins,
            "bin_high": (i + 1) / n_bins,
            "count": counts[i],
            "pred_mean": sum_p[i] / counts[i],
            "empirical": sum_y[i] / counts[i],
        })
    return bins


def run_bt_reward_model() -> dict[str, object]:
    features = make_e1_features()
    rewards = e1_rewards(features)
    ref = dpo.TabularPolicy(e1_ref_logits())
    # 테스트 쌍: 순서 있는 (a, b)와 라벨 y(1이면 a 선호). 특징 차이는 φ(a) − φ(b).
    test_ordered = sample_bt_ordered(rewards, E1_TEST_PAIRS, E1_TEST_SEED)
    test_outcomes = [y for _, _, _, y in test_ordered]
    test_diffs = [
        [features[p][a][j] - features[p][b][j] for j in range(E1_DIM)]
        for p, a, b, _ in test_ordered
    ]
    test_oriented = [(p, a, b) if y else (p, b, a) for p, a, b, y in test_ordered]
    test_counts = dpo.aggregate_counts(test_oriented, E1_PROMPTS, E1_RESPONSES)
    ceiling = bayes_pair_ceiling(rewards, test_oriented)

    scaling: list[dict[str, object]] = []
    calibration: dict[str, object] = {}
    weight_recovery: dict[str, object] = {}

    for n_pairs in E1_SIZES:
        rm_acc: list[float] = []
        rm_ll: list[float] = []
        rm_brier: list[float] = []
        dpo_acc: list[float] = []
        for seed in E1_SEEDS:
            train_pairs, _ = sample_bt_pairs(rewards, n_pairs, E1_DATA_SEED + 1000 * seed + n_pairs)
            train_diffs = e1_pair_diffs(features, train_pairs)

            # (a) BT 선형 보상 모델
            model, _ = dpo.train_bt_reward_model(
                train_diffs, dim=E1_DIM, steps=E1_RM_STEPS, lr=E1_RM_LR, l2=E1_RM_L2
            )
            probs = [dpo.sigmoid(model.diff_margin(d)) for d in test_diffs]
            # 라벨 y=1이면 a 선호, 0이면 b 선호 — prob는 σ(w·(φ_a − φ_b)) = P(y=1)
            rm_acc.append(mean([1.0 if ((p >= 0.5) == (y == 1)) else 0.0 for p, y in zip(probs, test_outcomes)]))
            rm_ll.append(dpo.binary_log_loss(probs, test_outcomes))
            rm_brier.append(dpo.brier_score(probs, test_outcomes))

            # (b) 같은 데이터의 DPO(tabular, 프롬프트별 응답 로짓)
            counts = dpo.aggregate_counts(train_pairs, E1_PROMPTS, E1_RESPONSES)
            policy, _ = dpo.train_tabular_dpo(
                ref, counts, beta=E1_DPO_BETA, steps=E1_DPO_STEPS, lr=E1_DPO_LR
            )
            dpo_acc.append(dpo.accuracy_from_counts(policy, ref, test_counts))

            if n_pairs == E1_CALIBRATION_SIZE and seed == E1_CALIBRATION_SEED:
                calibration = {
                    "n_pairs": n_pairs,
                    "seed": seed,
                    "bins": _calibration_bins(probs, test_outcomes),
                    "log_loss": dpo.binary_log_loss(probs, test_outcomes),
                    "brier": dpo.brier_score(probs, test_outcomes),
                    "mean_predicted": mean(probs),
                    "positive_rate": mean([float(y) for y in test_outcomes]),
                }
                true_w = E1_TRUE_WEIGHTS
                learned = model.weights
                scale = sum(a * b for a, b in zip(learned, true_w)) / sum(b * b for b in true_w)
                scaled = [scale * b for b in true_w]
                dot = sum(a * b for a, b in zip(learned, true_w))
                na = math.sqrt(sum(a * a for a in learned))
                nb = math.sqrt(sum(b * b for b in true_w))
                weight_recovery = {
                    "n_pairs": n_pairs,
                    "seed": seed,
                    "true": true_w,
                    "learned": learned,
                    "cosine": dot / (na * nb),
                    "ls_scale": scale,
                    "mae_vs_scaled_true": mean([abs(a - b) for a, b in zip(learned, scaled)]),
                }

        scaling.append({
            "n_pairs": n_pairs,
            "rm_accuracy": _summary(rm_acc),
            "rm_log_loss": _summary(rm_ll),
            "rm_brier": _summary(rm_brier),
            "dpo_accuracy": _summary(dpo_acc),
            "dpo_gap_to_ceiling": ceiling - mean(dpo_acc),
            "rm_gap_to_ceiling": ceiling - mean(rm_acc),
        })

    return {
        "config": {
            "prompts": E1_PROMPTS,
            "responses": E1_RESPONSES,
            "feature_dim": E1_DIM,
            "true_weights": E1_TRUE_WEIGHTS,
            "sizes": list(E1_SIZES),
            "seeds": list(E1_SEEDS),
            "test_pairs": E1_TEST_PAIRS,
            "rm_steps": E1_RM_STEPS,
            "rm_lr": E1_RM_LR,
            "rm_l2": E1_RM_L2,
            "dpo_steps": E1_DPO_STEPS,
            "dpo_lr": E1_DPO_LR,
            "dpo_beta": E1_DPO_BETA,
            "test_positive_rate": mean([float(y) for y in test_outcomes]),
        },
        "rewards": rewards,
        "ref_logits": ref.logits,
        "bayes_ceiling": ceiling,
        "scaling": scaling,
        "calibration": calibration,
        "weight_recovery": weight_recovery,
    }


# ---------------------------------------------------------------------------
# [2] DPO bandit — KL-정규화 최적 정책과의 일치, β 스윕, 프론티어
# ---------------------------------------------------------------------------
def _bandit_eval_factory(
    ref: dpo.TabularPolicy,
    rewards: list[list[float]],
    test_counts: list[list[list[int]]],
    beta: float,
):
    def evaluate(policy: dpo.TabularPolicy) -> dict[str, float]:
        probs = policy.probs()
        ref_probs = ref.probs()
        rew = dpo.tabular_expected_reward(probs, rewards)
        kl = dpo.mean_kl(probs, ref_probs)
        return {
            "expected_reward": rew,
            "kl": kl,
            "objective": rew - beta * kl,
            "heldout_accuracy": dpo.accuracy_from_counts(policy, ref, test_counts),
        }

    return evaluate


def run_dpo_bandit() -> dict[str, object]:
    ref = dpo.TabularPolicy(E2_REF_LOGITS)
    rewards = E2_REWARDS
    train_pairs, _ = sample_bt_pairs(rewards, E2_TRAIN_PAIRS, E2_DATA_SEED)
    test_pairs, _ = sample_bt_pairs(rewards, E2_TEST_PAIRS, E2_TEST_SEED)
    train_counts = dpo.aggregate_counts(train_pairs, E2_PROMPTS, E2_RESPONSES)
    test_counts = dpo.aggregate_counts(test_pairs, E2_PROMPTS, E2_RESPONSES)
    ref_probs = ref.probs()
    ref_logits = ref.logits

    beta_results: list[dict[str, object]] = []
    curve_points: list[dict[str, float]] = []
    final_beta_one: dpo.TabularPolicy | None = None

    for beta in E2_BETAS:
        eval_fn = None
        record_every = 0
        if beta == E2_CURVE_BETA:
            eval_fn = _bandit_eval_factory(ref, rewards, test_counts, beta)
            record_every = E2_CURVE_EVERY
        policy, history = dpo.train_tabular_dpo(
            ref, train_counts, beta=beta, steps=E2_STEPS, lr=E2_LR,
            record_every=record_every, eval_fn=eval_fn,
        )
        if beta == E2_CURVE_BETA:
            curve_points = history
        if beta == 1.0:
            final_beta_one = policy

        probs = policy.probs()
        opt = dpo.optimal_policy(ref_logits, rewards, beta)
        opt_probs = opt.probs()
        rew = dpo.tabular_expected_reward(probs, rewards)
        kl = dpo.mean_kl(probs, ref_probs)
        objective = rew - beta * kl
        opt_rew = dpo.tabular_expected_reward(opt_probs, rewards)
        opt_kl = dpo.mean_kl(opt_probs, ref_probs)
        opt_obj = dpo.optimal_objective(ref_logits, rewards, beta)
        err = dpo.implicit_reward_error(policy, ref, rewards, beta)
        beta_results.append({
            "beta": beta,
            "expected_reward": rew,
            "kl": kl,
            "objective": objective,
            "optimal_expected_reward": opt_rew,
            "optimal_kl": opt_kl,
            "optimal_objective": opt_obj,
            "objective_gap": opt_obj - objective,
            "tv_to_optimal": dpo.mean_tv(probs, opt_probs),
            "heldout_accuracy": dpo.accuracy_from_counts(policy, ref, test_counts),
            "implicit_reward_correlation": err["correlation"],
            "implicit_reward_centered_mae": err["centered_mae"],
        })

    frontier: list[dict[str, float]] = []
    for beta in E2_FRONTIER_BETAS:
        opt = dpo.optimal_policy(ref_logits, rewards, beta)
        opt_probs = opt.probs()
        frontier.append({
            "beta": beta,
            "kl": dpo.mean_kl(opt_probs, ref_probs),
            "expected_reward": dpo.tabular_expected_reward(opt_probs, rewards),
            "objective": dpo.optimal_objective(ref_logits, rewards, beta),
        })

    # 암묵적 보상 vs 참 보상 (β=1.0 최종 정책, 응답 쌍 1<2마다)
    implicit_vs_true: list[dict[str, float]] = []
    if final_beta_one is not None:
        r_hat = dpo.implicit_reward_matrix(final_beta_one, ref, 1.0)
        for x in range(E2_PROMPTS):
            for a in range(E2_RESPONSES):
                for b in range(a + 1, E2_RESPONSES):
                    implicit_vs_true.append({
                        "prompt": x,
                        "a": a,
                        "b": b,
                        "true_diff": rewards[x][a] - rewards[x][b],
                        "implicit_diff": r_hat[x][a] - r_hat[x][b],
                    })

    # 참조 정책 요약
    ref_expected_reward = dpo.tabular_expected_reward(ref_probs, rewards)

    return {
        "config": {
            "prompts": E2_PROMPTS,
            "responses": E2_RESPONSES,
            "train_pairs": E2_TRAIN_PAIRS,
            "test_pairs": E2_TEST_PAIRS,
            "betas": list(E2_BETAS),
            "steps": E2_STEPS,
            "lr": E2_LR,
            "curve_beta": E2_CURVE_BETA,
            "curve_every": E2_CURVE_EVERY,
        },
        "rewards": rewards,
        "ref_logits": ref_logits,
        "ref_probs": ref_probs,
        "ref_expected_reward": ref_expected_reward,
        "bayes_ceiling": bayes_pair_ceiling(rewards, test_pairs),
        "beta_results": beta_results,
        "frontier": frontier,
        "training_curve": {"beta": E2_CURVE_BETA, "points": curve_points},
        "implicit_vs_true": implicit_vs_true,
    }


# ---------------------------------------------------------------------------
# [3] DPO sequences — MarkovLM, DPO vs SFT-on-chosen
# ---------------------------------------------------------------------------
def sequence_rewards_for(seq: tuple[int, ...], prompt: int) -> float:
    """해석 가능한 참 보상. 토큰 개수 + bigram/위치 보너스(프롬프트마다 다름)."""
    if prompt == 0:
        score = 1.0 * seq.count(1) - 1.2 * seq.count(4) + 0.8 * (1 if (2, 3) in tuple(zip(seq, seq[1:])) else 0) + 0.5 * (1 if seq[-1] == 0 else 0)
    else:
        score = 1.1 * seq.count(2) - 0.9 * seq.count(0) + 0.9 * (1 if (4, 1) in tuple(zip(seq, seq[1:])) else 0) + 0.6 * (1 if seq[0] == 3 else 0)
    return E3_REWARD_SCALE * score


def e3_rewards(sequences: list[tuple[int, ...]], prompts: int = E3_PROMPTS) -> list[list[float]]:
    return [[sequence_rewards_for(seq, p) for seq in sequences] for p in range(prompts)]


def e3_ref_theta(seed: int = E3_REF_SEED) -> list[float]:
    rng = random.Random(seed)
    n = E3_PROMPTS * (E3_VOCAB + 1) * E3_VOCAB
    return [rng.gauss(0.0, E3_REF_STD) for _ in range(n)]


def sample_bt_sequence_pairs(
    rewards: list[list[float]],
    n_pairs: int,
    seed: int,
) -> list[tuple[int, int, int]]:
    """(prompt, response_idx_a<response_idx_b)를 균등 추출하고 BT로 방향을 정한다."""
    n_resp = len(rewards[0])
    rng = random.Random(seed)
    pairs: list[tuple[int, int, int]] = []
    while len(pairs) < n_pairs:
        p = rng.randrange(len(rewards))
        a = rng.randrange(n_resp)
        b = rng.randrange(n_resp)
        if a == b:
            continue
        if a > b:
            a, b = b, a
        if rng.random() < dpo.sigmoid(rewards[p][a] - rewards[p][b]):
            pairs.append((p, a, b))
        else:
            pairs.append((p, b, a))
    return pairs


def _sequence_eval_factory(
    ref_log_rows: list[list[float]],
    rewards: list[list[float]],
    sequences: list[tuple[int, ...]],
    train_pairs: list[tuple[int, int, int]],
    test_pairs: list[tuple[int, int, int]],
    beta: float,
):
    prompts, vocab = E3_PROMPTS, E3_VOCAB

    def evaluate(theta: list[float]) -> dict[str, float]:
        log_rows = dpo.markov_logprob_matrix(theta, prompts, vocab, sequences)
        prob_rows = [[math.exp(v) for v in row] for row in log_rows]
        reward = dpo.markov_expected_reward(prob_rows, rewards)
        kl = dpo.markov_kl(prob_rows, log_rows, ref_log_rows)
        return {
            "expected_reward": reward,
            "kl": kl,
            "objective": reward - beta * kl,
            "train_accuracy": dpo.sequence_pair_accuracy(log_rows, ref_log_rows, train_pairs),
            "heldout_accuracy": dpo.sequence_pair_accuracy(log_rows, ref_log_rows, test_pairs),
        }

    return evaluate


def _sequence_final_metrics(
    theta: list[float],
    ref_log_rows: list[list[float]],
    rewards: list[list[float]],
    sequences: list[tuple[int, ...]],
    train_pairs: list[tuple[int, int, int]],
    test_pairs: list[tuple[int, int, int]],
    beta: float,
) -> dict[str, object]:
    prompts, vocab = E3_PROMPTS, E3_VOCAB
    log_rows = dpo.markov_logprob_matrix(theta, prompts, vocab, sequences)
    prob_rows = [[math.exp(v) for v in row] for row in log_rows]
    reward = dpo.markov_expected_reward(prob_rows, rewards)
    kl = dpo.markov_kl(prob_rows, log_rows, ref_log_rows)
    opt_probs, opt_logs = dpo.optimal_sequence_policy(ref_log_rows, rewards, beta)
    opt_reward = dpo.markov_expected_reward(opt_probs, rewards)
    opt_kl = dpo.markov_kl(opt_probs, opt_logs, ref_log_rows)
    opt_obj = dpo.optimal_sequence_objective(ref_log_rows, rewards, beta)
    return {
        "expected_reward": reward,
        "kl": kl,
        "objective": reward - beta * kl,
        "optimal_expected_reward": opt_reward,
        "optimal_kl": opt_kl,
        "optimal_objective": opt_obj,
        "objective_gap": opt_obj - (reward - beta * kl),
        "tv_to_optimal": dpo.matrix_tv(prob_rows, opt_probs),
        "train_accuracy": dpo.sequence_pair_accuracy(log_rows, ref_log_rows, train_pairs),
        "heldout_accuracy": dpo.sequence_pair_accuracy(log_rows, ref_log_rows, test_pairs),
    }


def run_dpo_sequences() -> dict[str, object]:
    sequences = dpo.all_sequences(E3_VOCAB, E3_LENGTH)
    rewards = e3_rewards(sequences)
    ref_theta = e3_ref_theta()
    ref_log_rows = dpo.markov_logprob_matrix(ref_theta, E3_PROMPTS, E3_VOCAB, sequences)
    ref_probs = [[math.exp(v) for v in row] for row in ref_log_rows]
    ref_logits_summary = {
        "ref_expected_reward": dpo.markov_expected_reward(ref_probs, rewards),
        "reward_min": min(min(row) for row in rewards),
        "reward_max": max(max(row) for row in rewards),
        "n_sequences": len(sequences),
        "n_params": len(ref_theta),
    }

    beta_results: list[dict[str, object]] = []
    sft_results: list[dict[str, object]] = []
    curves: dict[str, object] = {"steps": [], "dpo": {}, "sft": {}}
    margin_histogram: dict[str, list[int]] = {}

    test_pairs_by_seed: list[list[tuple[int, int, int]]] = []
    train_pairs_by_seed: list[list[tuple[int, int, int]]] = []
    for seed in E3_SEEDS:
        train_pairs = sample_bt_sequence_pairs(rewards, E3_TRAIN_PAIRS, E3_DATA_SEED + 1000 * seed)
        test_pairs = sample_bt_sequence_pairs(rewards, E3_TEST_PAIRS, E3_TEST_SEED + 1000 * seed)
        train_pairs_by_seed.append(train_pairs)
        test_pairs_by_seed.append(test_pairs)

    # 베이즈 상한(테스트 시드 평균)
    ceils = [bayes_pair_ceiling(rewards, tp) for tp in test_pairs_by_seed]
    bayes_ceiling = mean(ceils)

    for beta in E3_BETAS:
        per_seed: list[dict[str, object]] = []
        curve_runs: list[list[dict[str, float]]] = []
        for idx, seed in enumerate(E3_SEEDS):
            train_pairs = train_pairs_by_seed[idx]
            test_pairs = test_pairs_by_seed[idx]
            eval_fn = _sequence_eval_factory(ref_log_rows, rewards, sequences, train_pairs, test_pairs, beta)
            theta, history = dpo.train_sequence_policy(
                ref_theta, train_pairs, sequences, E3_PROMPTS, E3_VOCAB,
                mode="dpo", beta=beta, steps=E3_STEPS, lr=E3_LR,
                record_every=E3_RECORD_EVERY, eval_fn=eval_fn,
            )
            metrics = _sequence_final_metrics(theta, ref_log_rows, rewards, sequences, train_pairs, test_pairs, beta)
            metrics["final_mean_weight"] = history[-1]["mean_weight"] if history else None
            metrics["seed"] = seed
            per_seed.append(metrics)
            curve_runs.append(history)

            if beta == 1.0 and seed == E3_SEEDS[0]:
                # 마진 분포: 학습 시작(θ=ref, m=0)과 최종
                init_margins = [0.0 for _ in train_pairs]
                final_margins = _pair_margins(theta, ref_log_rows, train_pairs, sequences, beta)
                margin_histogram = {
                    "bins": list(E3_HIST_BINS),
                    "init": _histogram(init_margins, E3_HIST_BINS),
                    "final": _histogram(final_margins, E3_HIST_BINS),
                    "final_mean": mean(final_margins),
                }

        # 시드 평균
        agg: dict[str, object] = {"beta": beta, "seeds": list(E3_SEEDS)}
        for key in (
            "expected_reward", "kl", "objective", "optimal_expected_reward", "optimal_kl",
            "optimal_objective", "objective_gap", "tv_to_optimal", "train_accuracy",
            "heldout_accuracy", "final_mean_weight",
        ):
            vals = [float(m[key]) for m in per_seed if m[key] is not None]
            if vals:
                agg[key] = mean(vals)
                agg[f"{key}_std"] = stdev(vals)
        beta_results.append(agg)
        curves["dpo"][str(beta)] = _average_histories(curve_runs)

    # SFT on chosen 기준선
    for idx, seed in enumerate(E3_SEEDS):
        train_pairs = train_pairs_by_seed[idx]
        test_pairs = test_pairs_by_seed[idx]
        eval_fn = _sequence_eval_factory(ref_log_rows, rewards, sequences, train_pairs, test_pairs, 1.0)
        theta, history = dpo.train_sequence_policy(
            ref_theta, train_pairs, sequences, E3_PROMPTS, E3_VOCAB,
            mode="sft", steps=E3_STEPS, lr=E3_LR,
            record_every=E3_RECORD_EVERY, eval_fn=eval_fn,
        )
        metrics = _sequence_final_metrics(theta, ref_log_rows, rewards, sequences, train_pairs, test_pairs, 1.0)
        metrics["seed"] = seed
        metrics["final_mean_weight"] = 1.0
        sft_results.append(metrics)
        curves["sft"].setdefault("_runs", []).append(history)

    sft_agg: dict[str, object] = {"method": "sft", "seeds": list(E3_SEEDS)}
    for key in ("expected_reward", "kl", "objective", "objective_gap", "tv_to_optimal", "train_accuracy", "heldout_accuracy"):
        vals = [float(m[key]) for m in sft_results]
        sft_agg[key] = mean(vals)
        sft_agg[f"{key}_std"] = stdev(vals)
    curves["sft"] = _average_histories(curves["sft"]["_runs"])  # type: ignore[index]

    # 곡선의 x축(step) 목록
    if curves["dpo"]:
        first_key = next(iter(curves["dpo"]))  # type: ignore[arg-type]
        curves["steps"] = [p["step"] for p in curves["dpo"][first_key]]  # type: ignore[index]

    return {
        "config": {
            "prompts": E3_PROMPTS,
            "vocab": E3_VOCAB,
            "length": E3_LENGTH,
            "n_sequences": len(sequences),
            "n_params": len(ref_theta),
            "train_pairs": E3_TRAIN_PAIRS,
            "test_pairs": E3_TEST_PAIRS,
            "reward_scale": E3_REWARD_SCALE,
            "betas": list(E3_BETAS),
            "seeds": list(E3_SEEDS),
            "steps": E3_STEPS,
            "lr": E3_LR,
            "record_every": E3_RECORD_EVERY,
            "hist_bins": list(E3_HIST_BINS),
        },
        "ref_summary": ref_logits_summary,
        "rewards": rewards,
        "ref_log_rows": ref_log_rows,
        "bayes_ceiling": bayes_ceiling,
        "beta_results": beta_results,
        "sft_baseline": sft_agg,
        "sft_per_seed": sft_results,
        "curves": curves,
        "margin_histogram": margin_histogram,
    }


def _pair_margins(
    theta: list[float],
    ref_log_rows: list[list[float]],
    pairs: list[tuple[int, int, int]],
    sequences: list[tuple[int, ...]],
    beta: float,
) -> list[float]:
    log_rows = dpo.markov_logprob_matrix(theta, E3_PROMPTS, E3_VOCAB, sequences)
    out: list[float] = []
    for p, wi, li in pairs:
        m = beta * ((log_rows[p][wi] - ref_log_rows[p][wi]) - (log_rows[p][li] - ref_log_rows[p][li]))
        out.append(m)
    return out


def _histogram(values: list[float], edges: tuple[float, ...] | list[float]) -> list[int]:
    """edges의 구간별 개수 + 범위 밖(edges[0] 미만 또는 edges[-1] 이상)을 마지막 칸에 모은다.

    반환 길이 = len(edges) (구간 len(edges)−1개 + 범위 밖 1개).
    """
    counts = [0] * len(edges)  # 마지막 칸은 edges[-1] 이상 또는 edges[0] 미만
    for v in values:
        placed = False
        for i in range(len(edges) - 1):
            if edges[i] <= v < edges[i + 1]:
                counts[i] += 1
                placed = True
                break
        if not placed:
            counts[-1] += 1
    return counts


def _average_histories(runs: list[list[dict[str, float]]]) -> list[dict[str, float]]:
    """여러 시드의 기록을 step 기준으로 평균낸다."""
    if len(runs) == 0:
        return []
    base = runs[0]
    keys = [k for k in base[0].keys() if k != "step"]
    out: list[dict[str, float]] = []
    for i in range(len(base)):
        entry: dict[str, float] = {"step": base[i]["step"]}
        for k in keys:
            vals = [run[i][k] for run in runs if k in run[i]]
            entry[k] = mean(vals)
        out.append(entry)
    return out


# ---------------------------------------------------------------------------
# [4] 기울기 가중치 σ(−m) — 해석 곡선과 unweighted 대조
# ---------------------------------------------------------------------------
def compute_margin_grid(
    m_min: float = E4_MARGIN_MIN,
    m_max: float = E4_MARGIN_MAX,
    step: float = E4_MARGIN_STEP,
) -> dict[str, list[float]]:
    n = int(round((m_max - m_min) / step)) + 1
    margins = [round(m_min + i * step, 10) for i in range(n)]
    return {
        "margins": margins,
        "dpo_loss": [dpo.dpo_loss_from_margin(m) for m in margins],
        "grad_weight": [dpo.dpo_grad_weight(m) for m in margins],
        "constant_weight": [1.0 for _ in margins],
    }


def run_gradient_weighting(bandit: dict[str, object]) -> dict[str, object]:
    ref = dpo.TabularPolicy(E2_REF_LOGITS)
    rewards = E2_REWARDS
    train_pairs, _ = sample_bt_pairs(rewards, E2_TRAIN_PAIRS, E2_DATA_SEED)
    test_pairs, _ = sample_bt_pairs(rewards, E2_TEST_PAIRS, E2_TEST_SEED)
    train_counts = dpo.aggregate_counts(train_pairs, E2_PROMPTS, E2_RESPONSES)
    test_counts = dpo.aggregate_counts(test_pairs, E2_PROMPTS, E2_RESPONSES)
    ref_probs = ref.probs()
    ref_logits = ref.logits

    variants: list[dict[str, object]] = []
    for beta in E2_UNWEIGHTED_BETAS:
        for mode in ("dpo", "unweighted"):
            curve: list[dict[str, float]] = []
            opt = dpo.optimal_policy(ref_logits, rewards, beta)
            opt_obj = dpo.optimal_objective(ref_logits, rewards, beta)
            eval_fn = _bandit_eval_factory(ref, rewards, test_counts, beta)

            def recorded_eval(policy: dpo.TabularPolicy, _eval=eval_fn, _opt_obj=opt_obj) -> dict[str, float]:
                d = _eval(policy)
                d["objective_gap"] = _opt_obj - d["objective"]
                return d

            policy, history = dpo.train_tabular_dpo(
                ref, train_counts, beta=beta, steps=E4_STEPS, lr=E4_LR,
                weight_mode=mode, record_every=E2_UNWEIGHTED_EVERY, eval_fn=recorded_eval,
            )
            curve = history
            probs = policy.probs()
            opt_probs = opt.probs()
            rew = dpo.tabular_expected_reward(probs, rewards)
            kl = dpo.mean_kl(probs, ref_probs)
            objective = rew - beta * kl
            last = curve[-1] if curve else {}
            variants.append({
                "beta": beta,
                "mode": mode,
                "final": {
                    "expected_reward": rew,
                    "kl": kl,
                    "objective": objective,
                    "objective_gap": opt_obj - objective,
                    "tv_to_optimal": dpo.mean_tv(probs, opt_probs),
                    "heldout_accuracy": dpo.accuracy_from_counts(policy, ref, test_counts),
                    "mean_weight": last.get("mean_weight"),
                    "mean_margin": last.get("mean_margin"),
                },
                "curve": curve,
            })

    return {
        "config": {
            "margin_min": E4_MARGIN_MIN,
            "margin_max": E4_MARGIN_MAX,
            "margin_step": E4_MARGIN_STEP,
            "steps": E4_STEPS,
            "lr": E4_LR,
            "betas": list(E2_UNWEIGHTED_BETAS),
            "record_every": E2_UNWEIGHTED_EVERY,
        },
        "margin_grid": compute_margin_grid(),
        "variants": variants,
    }


# ---------------------------------------------------------------------------
# 전체 실행
# ---------------------------------------------------------------------------
def run_all() -> dict[str, object]:
    t0 = time.time()
    e1 = run_bt_reward_model()
    e2 = run_dpo_bandit()
    e3 = run_dpo_sequences()
    e4 = run_gradient_weighting(e2)
    elapsed = time.time() - t0
    return {
        "meta": {
            "day": 19,
            "title": "DPO vs Bradley-Terry Reward Model",
            "seed": SEED,
            "elapsed_s": elapsed,
            "python": sys.version.split()[0],
            "stdlib_only": True,
        },
        "bt_reward_model": e1,
        "dpo_bandit": e2,
        "dpo_sequences": e3,
        "gradient_weighting": e4,
    }


def main() -> None:
    payload = run_all()
    path = save_results(payload)
    print(f"saved: {path} ({os.path.getsize(path):,} bytes, {payload['meta']['elapsed_s']:.1f}s)")


if __name__ == "__main__":
    main()
