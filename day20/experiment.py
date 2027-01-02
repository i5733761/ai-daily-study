"""Day 20 실험 — PPO-Clip + GAE + KL penalty.

[1] `ppo_clip_epochs` — 고정 배치 다중 에폭에서 PPO-Clip의 신뢰 영역
    - 프롬프트 4개 × 응답 5개 tabular bandit, 균일 정책에서 프롬프트마다 10개 샘플(총 40개)을 뽑고
      관측 보상에 잡음 N(0, 0.8²)을 섞는다. 이 배치 하나를 40에폭 동안 재사용(PPO 다중 에폭)한다.
    - clip ε ∈ {0.1, 0.2, 0.5} vs unclipped(클립 없음), Adam lr 0.1, 시드 5개.
    - 궤적: 참 기대 보상 E_π[r*], 중요도 가중 배치 추정 (1/N)Σ ρ_s r_obs,s, 과적합 격차(배치 추정 − 참 보상),
      KL(π_epoch || π_old), 엔트로피, 클립 비율, 최대 |log ρ|, 최적 행동 확률.
    - 해석식: 클립된 surrogate f(ρ, Â)와 log-확률 기울기 계수 −ρÂ / 0 곡선(Â=±1, ε=0.2).

[2] `gae_bias_variance` — GAE(λ)의 편향–분산
    - 유한 지평 T=4, 상태 2개(L/H), 행동 2개(safe/explore), γ=0.9, 종료 보상 H=1.5·L=0.
    - 정책 π 고정, Vπ·Qπ·Aπ를 후진 재귀로 정확히 계산.
    - V~ 세 가지(exact, half, zero) + 잡음 섞인 critic(noisy, σ=0.4)에서 λ ∈ {0, 0.25, …, 1}로
      GAE를 계산. 8,000 궤적 몬테카를로로 편향·분산·MSE를 측정하고,
      해석적 편향 B_t(s,a) 재귀(정확식)와 비교한다.

[3] `ppo_kl_optimum` — PPO-Clip + KL 페널티가 KL-정규화 최적 정책에 닿는가
    - Day 19와 같은 bandit(프롬프트 3개 × 응답 4개, 같은 r*·ref_logits).
    - kl_mode="reward": 보상 r − β(log π_old − log π_ref) (고전 PPO-RLHF).
    - β ∈ {0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0}, 200 iteration × 4 에폭, 배치 64/프롬프트,
      ε=0.2, lr=0.05, 시드 2개.
    - 각 β에서 닫힌 해 π*_β ∝ π_ref exp(r*/β)와 목표값 J* 비교(목표 갭, TV, KL, 기대 보상).
    - 대조군: KL 페널티 없음(no_kl, β=0.5로 평가), 손실에 KL 직접(kl_in_loss, β=0.5).
    - 보상–KL 프론티어(β 0.05→5.0, 30점)와 β=0.5 학습 곡선.

실행:
    python3 day20/experiment.py
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
import time

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:  # 스크립트로 단독 실행될 때 day20을 찾기 위해
    sys.path.insert(0, _ROOT)

try:  # 패키지로 import 될 때
    from . import ppo
except ImportError:  # 폴더 안에서 단독 실행될 때
    import ppo  # type: ignore[no-redef]

RESULT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "day20_results.json")

# ---------------------------------------------------------------------------
# 실험 설정
# ---------------------------------------------------------------------------
SEED = 2027

# [1] PPO-Clip 다중 에폭
E1_REWARDS = [
    [1.00, 0.35, 0.10, 0.60, -0.30],
    [0.20, 0.95, 0.50, 0.05, -0.40],
    [-0.25, 0.40, 1.05, 0.70, 0.15],
    [0.55, 0.10, 0.30, 0.90, -0.10],
]
E1_NOISE_STD = 0.8
E1_SAMPLES_PER_PROMPT = 10
E1_EPOCHS = 40
E1_LR = 0.1
E1_SEEDS = (0, 1, 2, 3, 4)
E1_BATCH_SEED_BASE = 1000
E1_VARIANTS = (("eps_0.1", 0.1), ("eps_0.2", 0.2), ("eps_0.5", 0.5), ("unclipped", None))
E1_SURROGATE_EPS = 0.2
E1_SURROGATE_RHOS = tuple(round(0.02 * i, 6) for i in range(101))  # 0.00 → 2.00

# [2] GAE
E2_HORIZON = 4
E2_GAMMA = 0.9
E2_POLICY_LOGITS = [[0.5, 0.0], [0.0, 0.5]]  # 상태 0=L, 1=H; 행동 0=safe, 1=explore
E2_REWARDS = [[0.2, 0.05], [0.5, 0.15]]
E2_TRANSITIONS = [
    [[1.0, 0.0], [0.4, 0.6]],
    [[0.0, 1.0], [0.65, 0.35]],
]
E2_TERMINAL_VALUES = [0.0, 1.5]
E2_START_DISTRIBUTION = [0.5, 0.5]
E2_LAMBDAS = (0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 1.0)
E2_TRAJECTORIES = 8000
E2_SAMPLE_SEED = 2027
E2_NOISY_STD = 0.4
E2_NOISY_SEED = 2028

# [3] PPO + KL 페널티 (Day 19와 같은 bandit)
E3_REWARDS = [
    [1.2, 0.2, -0.4, 0.7],
    [-0.6, 0.9, 0.1, 0.4],
    [0.3, -1.1, 0.8, 1.5],
]
E3_REF_LOGITS = [
    [0.4, -0.2, 0.0, 0.3],
    [-0.1, 0.2, 0.5, -0.3],
    [0.0, 0.1, -0.4, 0.2],
]
E3_BETAS = (0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0)
E3_ITERATIONS = 200
E3_BATCH_PER_PROMPT = 64
E3_EPOCHS = 4
E3_CLIP_EPS = 0.2
E3_LR = 0.05
E3_SEEDS = (0, 1)
E3_RECORD_EVERY = 5
E3_CONTROL_BETA = 0.5
E3_CURVE_BETA = 0.5
E3_FRONTIER_BETAS = tuple(round(0.05 * (100.0 ** (i / 29.0)), 6) for i in range(30))  # 0.05 → 5.0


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


def _summary(values: list[float]) -> dict[str, object]:
    return {"mean": mean(values), "std": stdev(values), "values": list(values)}


def _optimal_actions(rewards: list[list[float]]) -> list[int]:
    return [max(range(len(row)), key=lambda k: row[k]) for row in rewards]


# ---------------------------------------------------------------------------
# [1] PPO-Clip 다중 에폭
# ---------------------------------------------------------------------------
def sample_clip_batch(
    rewards: list[list[float]],
    n_per_prompt: int,
    noise_std: float,
    seed: int,
) -> tuple[list[tuple[int, int, float]], list[tuple[int, int, float]]]:
    """균일 정책에서 배치를 뽑고 잡음 섞인 관측 보상으로 advantage를 만든다.

    반환: (samples [(prompt, action, advantage)], observed [(prompt, action, obs_reward)]).
    advantage = obs_reward − 그 프롬프트 배치 평균(기준선).
    """
    r_mat = ppo.check_matrix(rewards, "rewards")
    n = ppo.check_positive_int(n_per_prompt, "n_per_prompt")
    noise = ppo._check_finite(noise_std, "noise_std")
    if noise < 0.0:
        raise ppo.PPOError("noise_std는 0 이상이어야 합니다")
    rng = random.Random(seed)
    n_prompts, n_responses = len(r_mat), len(r_mat[0])
    uniform = [1.0 / n_responses] * n_responses
    observed: list[tuple[int, int, float]] = []
    for p in range(n_prompts):
        for _ in range(n):
            a = ppo.sample_action(uniform, rng)
            observed.append((p, a, r_mat[p][a] + rng.gauss(0.0, noise)))
    baseline = [sum(r for pp, _, r in observed if pp == p) / n for p in range(n_prompts)]
    samples = [(p, a, r - baseline[p]) for p, a, r in observed]
    return samples, observed


def train_clip_epochs_run(
    rewards: list[list[float]],
    samples: list[tuple[int, int, float]],
    observed: list[tuple[int, int, float]],
    clip_eps: float | None,
    epochs: int,
    lr: float,
) -> list[dict[str, float]]:
    """고정 배치 하나를 epochs번 재사용(PPO 다중 에폭)하며 epoch별 궤적을 기록한다."""
    r_mat = ppo.check_matrix(rewards, "rewards")
    n_prompts, n_responses = len(r_mat), len(r_mat[0])
    epochs = ppo.check_positive_int(epochs, "epochs")
    policy = ppo.TabularPolicy([[0.0] * n_responses for _ in range(n_prompts)])
    old_log_probs = policy.log_probs()
    old_probs = policy.probs()
    opt_idx = _optimal_actions(r_mat)
    params = policy.flatten()
    opt = ppo.AdamOptimizer(len(params), lr=lr)
    n_obs = len(observed)
    history: list[dict[str, float]] = []

    def record(epoch: int) -> None:
        probs = policy.probs()
        log_probs = policy.log_probs()
        ratios = [math.exp(log_probs[p][a] - old_log_probs[p][a]) for p, a, _ in observed]
        is_est = sum(rho * r for rho, (_, _, r) in zip(ratios, observed)) / n_obs
        diag = ppo.ppo_batch_diagnostics(log_probs, old_log_probs, samples, clip_eps)
        true_reward = ppo.bandit_expected_reward(probs, r_mat)
        history.append({
            "epoch": float(epoch),
            "expected_reward": true_reward,
            "batch_is_estimate": is_est,
            "overfit_gap": is_est - true_reward,
            "kl_to_old": ppo.bandit_kl(probs, old_probs),
            "entropy": sum(ppo.entropy(row) for row in probs) / n_prompts,
            "clip_fraction": diag["clip_fraction"],
            "clipped_positive_fraction": diag["clipped_positive_fraction"],
            "clipped_negative_fraction": diag["clipped_negative_fraction"],
            "mean_ratio": diag["mean_ratio"],
            "mean_approx_kl": diag["mean_approx_kl"],
            "max_abs_log_ratio": diag["max_abs_log_ratio"],
            "prob_on_optimal": sum(probs[p][opt_idx[p]] for p in range(n_prompts)) / n_prompts,
        })

    record(0)
    for epoch in range(1, epochs + 1):
        probs = policy.probs()
        log_probs = policy.log_probs()
        res = ppo.ppo_clip_grad(probs, log_probs, old_log_probs, samples, clip_eps)
        grad = res["grad"]
        assert isinstance(grad, list)
        params = opt.step(params, [v for row in grad for v in row])
        policy = ppo.TabularPolicy.from_flat(params, n_prompts, n_responses)
        record(epoch)
    return history


CURVE_KEYS = (
    "expected_reward",
    "batch_is_estimate",
    "overfit_gap",
    "kl_to_old",
    "entropy",
    "clip_fraction",
    "max_abs_log_ratio",
    "mean_ratio",
    "prob_on_optimal",
    "mean_approx_kl",
)
FINAL_KEYS = (
    "expected_reward",
    "batch_is_estimate",
    "overfit_gap",
    "kl_to_old",
    "entropy",
    "clip_fraction",
    "clipped_positive_fraction",
    "clipped_negative_fraction",
    "mean_ratio",
    "mean_approx_kl",
    "max_abs_log_ratio",
    "prob_on_optimal",
)


def aggregate_clip_curves(runs: list[list[dict[str, float]]]) -> dict[str, object]:
    """시드별 궤적 목록을 평균±표준편차 곡선으로 묶는다."""
    if not runs:
        raise ppo.PPOError("runs가 비어 있습니다")
    n_epochs = len(runs[0])
    out: dict[str, object] = {"epochs": [h["epoch"] for h in runs[0]]}
    for key in CURVE_KEYS:
        vals = [[h[key] for h in run] for run in runs]
        out[key] = {
            "mean": [sum(vals[s][e] for s in range(len(runs))) / len(runs) for e in range(n_epochs)],
            "std": [stdev([vals[s][e] for s in range(len(runs))]) for e in range(n_epochs)],
        }
    return out


def clip_surrogate_curve(clip_eps: float = E1_SURROGATE_EPS, rhos: tuple[float, ...] = E1_SURROGATE_RHOS) -> dict[str, object]:
    """해석식: 클립된 surrogate f(ρ, Â)와 log-확률 기울기 계수 곡선(Â=+1, −1)."""
    eps = ppo.check_clip_eps(clip_eps)
    r_list = [float(r) for r in rhos]
    out: dict[str, object] = {"clip_eps": eps, "rho": r_list}
    for name, adv in (("adv_pos", 1.0), ("adv_neg", -1.0)):
        out[name] = {
            "surrogate": [ppo.clipped_surrogate(r, adv, eps) for r in r_list],
            "surrogate_unclipped": [r * adv for r in r_list],
            "grad_coeff": [ppo.ppo_logprob_coeff(r, adv, eps) for r in r_list],
            "clipped": [1.0 if ppo.is_clipped(r, adv, eps) else 0.0 for r in r_list],
        }
    return out


def run_clip_epochs() -> dict[str, object]:
    r_mat = ppo.check_matrix(E1_REWARDS, "E1_REWARDS")
    n_prompts, n_responses = len(r_mat), len(r_mat[0])
    init_expected = sum(sum(row) for row in r_mat) / (n_prompts * n_responses)
    optimal_expected = sum(max(row) for row in r_mat) / n_prompts
    opt_idx = _optimal_actions(r_mat)

    variants_out: dict[str, object] = {}
    batch_true: list[float] = []
    batch_obs: list[float] = []

    for name, eps in E1_VARIANTS:
        runs: list[list[dict[str, float]]] = []
        for seed in E1_SEEDS:
            samples, observed = sample_clip_batch(r_mat, E1_SAMPLES_PER_PROMPT, E1_NOISE_STD, E1_BATCH_SEED_BASE + seed)
            if name == E1_VARIANTS[0][0]:
                batch_true.append(mean([r_mat[p][a] for p, a, _ in observed]))
                batch_obs.append(mean([r for _, _, r in observed]))
            hist = train_clip_epochs_run(r_mat, samples, observed, eps, E1_EPOCHS, E1_LR)
            runs.append(hist)
        finals = {key: [run[-1][key] for run in runs] for key in FINAL_KEYS}
        final_summary = {key: _summary(vals) for key, vals in finals.items()}
        below = sum(1 for v in finals["expected_reward"] if v < init_expected)
        variants_out[name] = {
            "clip_eps": eps,
            "final": final_summary,
            "seeds_below_initial": below,
            "per_seed_final_expected_reward": finals["expected_reward"],
            "per_seed_final_kl_to_old": finals["kl_to_old"],
            "curves": aggregate_clip_curves(runs),
        }

    return {
        "config": {
            "prompts": n_prompts,
            "responses": n_responses,
            "samples_per_prompt": E1_SAMPLES_PER_PROMPT,
            "noise_std": E1_NOISE_STD,
            "epochs": E1_EPOCHS,
            "lr": E1_LR,
            "seeds": list(E1_SEEDS),
            "batch_seed_base": E1_BATCH_SEED_BASE,
            "init_policy": "uniform (all logits 0)",
        },
        "rewards": r_mat,
        "optimal_actions": opt_idx,
        "init_expected_reward": init_expected,
        "optimal_expected_reward": optimal_expected,
        "batch": {
            "true_reward_mean": mean(batch_true),
            "true_reward_values": batch_true,
            "observed_reward_mean": mean(batch_obs),
            "observed_reward_values": batch_obs,
        },
        "variants": variants_out,
        "surrogate_curve": clip_surrogate_curve(),
    }


# ---------------------------------------------------------------------------
# [2] GAE(λ) 편향–분산
# ---------------------------------------------------------------------------
def sample_mdp_trajectories(
    pi: list[list[float]],
    rewards: list[list[float]],
    transitions: list[list[list[float]]],
    horizon: int,
    n: int,
    start_distribution: list[float],
    seed: int,
) -> list[tuple[list[int], list[int], list[float]]]:
    """유한 지평 MDP에서 궤적 (states 길이 T+1, actions 길이 T, rewards 길이 T)을 샘플링."""
    rng = random.Random(seed)
    n_states = len(pi)
    out: list[tuple[list[int], list[int], list[float]]] = []
    for _ in range(n):
        s = ppo.sample_action(start_distribution, rng)
        states = [s]
        actions: list[int] = []
        rews: list[float] = []
        for _t in range(horizon):
            a = ppo.sample_action(pi[s], rng)
            actions.append(a)
            rews.append(rewards[s][a])
            s = ppo.sample_action(transitions[s][a], rng)
            states.append(s)
        out.append((states, actions, rews))
    return out


def critic_tables(
    v_true: list[list[float]],
    horizon: int,
    noisy_std: float,
    noisy_seed: int,
) -> dict[str, list[list[float]]]:
    """세 가지 결정론적 critic + 잡음 critic. 종료 시점 V_T는 모두 정확(보상 정의)으로 둔다."""
    n_states = len(v_true[0])
    exact = [row[:] for row in v_true]
    half = [[0.5 * v for v in row] for row in v_true[:horizon]] + [v_true[horizon][:]]
    zero = [[0.0] * n_states for _ in range(horizon)] + [v_true[horizon][:]]
    rng = random.Random(noisy_seed)
    noisy = [[v_true[t][s] + rng.gauss(0.0, noisy_std) for s in range(n_states)] for t in range(horizon)] + [v_true[horizon][:]]
    return {"exact": exact, "half": half, "zero": zero, "noisy": noisy}


def value_mae(v_approx: list[list[float]], v_true: list[list[float]], horizon: int) -> float:
    """t=0..T−1의 critic 절대 오차 평균."""
    errs = [abs(v_approx[t][s] - v_true[t][s]) for t in range(horizon) for s in range(len(v_true[0]))]
    return sum(errs) / len(errs)


def evaluate_gae_critic(
    pi: list[list[float]],
    rewards: list[list[float]],
    transitions: list[list[list[float]]],
    v_true: list[list[float]],
    v_approx: list[list[float]],
    trajs: list[tuple[list[int], list[int], list[float]]],
    true_advantages: list[list[list[float]]],
    gamma: float,
    lambdas: tuple[float, ...],
    horizon: int,
) -> list[dict[str, float]]:
    """한 critic에 대해 λ별 편향·분산·MSE를 측정하고 해석적 편향과 나란히 둔다."""
    rows: list[dict[str, float]] = []
    n_states, n_actions = len(pi), len(pi[0])
    for lam in lambdas:
        errs: list[float] = []
        for states, actions, rews in trajs:
            vals = [v_approx[t][states[t]] for t in range(horizon)]
            boot = v_approx[horizon][states[horizon]]
            adv = ppo.gae_advantages(rews, vals, gamma, lam, bootstrap=boot)
            for t in range(horizon):
                errs.append(adv[t] - true_advantages[t][states[t]][actions[t]])
        n = len(errs)
        bias = sum(errs) / n
        mse = sum(e * e for e in errs) / n
        variance = mse - bias * bias
        # 해석적 편향 B_t(s,a)를 샘플 점유 빈도로 가중 평균
        bias_table = ppo.expected_gae_bias(pi, rewards, transitions, v_true, v_approx, gamma, lam)
        counts = [[[0] * n_actions for _ in range(n_states)] for _ in range(horizon)]
        for states, actions, _rews in trajs:
            for t in range(horizon):
                counts[t][states[t]][actions[t]] += 1
        total = sum(counts[t][s][a] for t in range(horizon) for s in range(n_states) for a in range(n_actions))
        analytic = sum(
            counts[t][s][a] * bias_table[t][s][a]
            for t in range(horizon) for s in range(n_states) for a in range(n_actions)
        ) / total
        rows.append({
            "lam": float(lam),
            "bias": bias,
            "analytic_bias": analytic,
            "variance": variance,
            "mse": mse,
            "bias_sq": bias * bias,
            "rmse": math.sqrt(mse),
        })
    return rows


def run_gae() -> dict[str, object]:
    pi_logits = ppo.check_matrix(E2_POLICY_LOGITS, "E2_POLICY_LOGITS")
    rewards = ppo.check_matrix(E2_REWARDS, "E2_REWARDS")
    trans = E2_TRANSITIONS
    terminal = E2_TERMINAL_VALUES
    pi = [ppo.softmax(row) for row in pi_logits]
    dp = ppo.finite_horizon_values(pi, rewards, trans, terminal, E2_GAMMA, E2_HORIZON)
    v_true = dp["values"]
    true_adv = dp["advantages"]
    assert isinstance(v_true, list) and isinstance(true_adv, list)

    trajs = sample_mdp_trajectories(pi, rewards, trans, E2_HORIZON, E2_TRAJECTORIES, E2_START_DISTRIBUTION, E2_SAMPLE_SEED)
    critics = critic_tables(v_true, E2_HORIZON, E2_NOISY_STD, E2_NOISY_SEED)

    critics_out: dict[str, object] = {}
    for name, v_tab in critics.items():
        rows = evaluate_gae_critic(pi, rewards, trans, v_true, v_tab, trajs, true_adv, E2_GAMMA, E2_LAMBDAS, E2_HORIZON)
        critics_out[name] = {
            "value_mae": value_mae(v_tab, v_true, E2_HORIZON),
            "value_table": v_tab,
            "rows": rows,
        }

    return {
        "config": {
            "horizon": E2_HORIZON,
            "gamma": E2_GAMMA,
            "states": ["L", "H"],
            "actions": ["safe", "explore"],
            "n_trajectories": E2_TRAJECTORIES,
            "lambdas": [float(l) for l in E2_LAMBDAS],
            "start_distribution": E2_START_DISTRIBUTION,
            "sample_seed": E2_SAMPLE_SEED,
            "noisy_critic_std": E2_NOISY_STD,
            "noisy_critic_seed": E2_NOISY_SEED,
            "policy_logits": pi_logits,
        },
        "policy_probs": pi,
        "rewards": rewards,
        "transitions": trans,
        "terminal_values": terminal,
        "true_values": v_true,
        "true_q": dp["q"],
        "true_advantages": true_adv,
        "critics": critics_out,
    }


# ---------------------------------------------------------------------------
# [3] PPO + KL 페널티 → KL-정규화 최적 정책
# ---------------------------------------------------------------------------
def bandit_reference_summary(rewards: list[list[float]], ref_logits: list[list[float]]) -> dict[str, float]:
    ref_probs = [ppo.softmax(row) for row in ref_logits]
    return {
        "ref_expected_reward": ppo.bandit_expected_reward(ref_probs, rewards),
        "ref_kl": 0.0,
        "ref_entropy": sum(ppo.entropy(row) for row in ref_probs) / len(ref_probs),
        "max_expected_reward": sum(max(row) for row in rewards) / len(rewards),
    }


def _aggregate_history_curves(runs: list[list[dict[str, float]]], keys: tuple[str, ...]) -> dict[str, object]:
    n_steps = len(runs[0])
    out: dict[str, object] = {"iterations": [h["iteration"] for h in runs[0]]}
    for key in keys:
        vals = [[h.get(key, 0.0) for h in run] for run in runs]
        out[key] = {
            "mean": [sum(vals[s][e] for s in range(len(runs))) / len(runs) for e in range(n_steps)],
            "std": [stdev([vals[s][e] for s in range(len(runs))]) for e in range(n_steps)],
        }
    return out


def run_ppo_kl() -> dict[str, object]:
    rewards = ppo.check_matrix(E3_REWARDS, "E3_REWARDS")
    ref_logits = ppo.check_matrix(E3_REF_LOGITS, "E3_REF_LOGITS")
    ref_probs = [ppo.softmax(row) for row in ref_logits]
    n_prompts = len(rewards)

    beta_results: list[dict[str, object]] = []
    curve_runs_reward: list[list[dict[str, float]]] = []

    for beta in E3_BETAS:
        opt_policy = ppo.optimal_bandit_policy(ref_logits, rewards, beta)
        opt_probs = opt_policy.probs()
        opt_obj = ppo.optimal_bandit_objective(ref_logits, rewards, beta)
        opt_reward = ppo.bandit_expected_reward(opt_probs, rewards)
        opt_kl = ppo.bandit_kl(opt_probs, ref_probs)

        runs: list[list[dict[str, float]]] = []
        per_seed: list[dict[str, float]] = []
        for seed in E3_SEEDS:
            _policy, hist = ppo.train_bandit_ppo(
                rewards, ref_logits, beta,
                iterations=E3_ITERATIONS, batch_per_prompt=E3_BATCH_PER_PROMPT, epochs=E3_EPOCHS,
                clip_eps=E3_CLIP_EPS, lr=E3_LR, seed=seed, kl_mode="reward",
                record_every=E3_RECORD_EVERY,
            )
            runs.append(hist)
            final = hist[-1]
            clip_mean = sum(h["clip_fraction"] for h in hist[1:]) / len(hist[1:])
            step_kl_mean = sum(h["step_kl"] for h in hist[1:]) / len(hist[1:])
            per_seed.append({
                "seed": float(seed),
                "expected_reward": final["expected_reward"],
                "kl_ref": final["kl_ref"],
                "objective": final["objective"],
                "objective_gap": final["objective_gap"],
                "tv_to_optimal": final["tv_to_optimal"],
                "entropy": final["entropy"],
                "final_clip_fraction": final["clip_fraction"],
                "mean_clip_fraction": clip_mean,
                "mean_step_kl": step_kl_mean,
            })
        keys = ("expected_reward", "kl_ref", "objective", "objective_gap", "tv_to_optimal", "entropy",
                "final_clip_fraction", "mean_clip_fraction", "mean_step_kl")
        summary = {k: _summary([row[k] for row in per_seed]) for k in keys}
        beta_results.append({
            "beta": float(beta),
            "optimal_objective": opt_obj,
            "optimal_expected_reward": opt_reward,
            "optimal_kl": opt_kl,
            **summary,
            "per_seed": per_seed,
        })
        if abs(beta - E3_CURVE_BETA) < 1e-12:
            curve_runs_reward = runs

    # 대조군: KL 페널티 없음(none) · 손실에 KL 직접(loss) — 모두 β=0.5 목표로 평가
    opt_policy_c = ppo.optimal_bandit_policy(ref_logits, rewards, E3_CONTROL_BETA)
    opt_probs_c = opt_policy_c.probs()
    opt_obj_c = ppo.optimal_bandit_objective(ref_logits, rewards, E3_CONTROL_BETA)
    opt_kl_c = ppo.bandit_kl(opt_probs_c, ref_probs)

    controls: list[dict[str, object]] = []
    curve_runs_no_kl: list[list[dict[str, float]]] = []
    for mode, name in (("none", "no_kl"), ("loss", "kl_in_loss")):
        per_seed = []
        runs = []
        for seed in E3_SEEDS:
            _policy, hist = ppo.train_bandit_ppo(
                rewards, ref_logits, E3_CONTROL_BETA,
                iterations=E3_ITERATIONS, batch_per_prompt=E3_BATCH_PER_PROMPT, epochs=E3_EPOCHS,
                clip_eps=E3_CLIP_EPS, lr=E3_LR, seed=seed, kl_mode=mode,
                record_every=E3_RECORD_EVERY,
            )
            runs.append(hist)
            final = hist[-1]
            clip_mean = sum(h["clip_fraction"] for h in hist[1:]) / len(hist[1:])
            step_kl_mean = sum(h["step_kl"] for h in hist[1:]) / len(hist[1:])
            per_seed.append({
                "seed": float(seed),
                "expected_reward": final["expected_reward"],
                "kl_ref": final["kl_ref"],
                "objective": final["objective"],
                "objective_gap": final["objective_gap"],
                "tv_to_optimal": final["tv_to_optimal"],
                "entropy": final["entropy"],
                "final_clip_fraction": final["clip_fraction"],
                "mean_clip_fraction": clip_mean,
                "mean_step_kl": step_kl_mean,
            })
        if mode == "none":
            curve_runs_no_kl = runs
        keys = ("expected_reward", "kl_ref", "objective", "objective_gap", "tv_to_optimal", "entropy",
                "final_clip_fraction", "mean_clip_fraction", "mean_step_kl")
        controls.append({
            "name": name,
            "kl_mode": mode,
            "beta_eval": E3_CONTROL_BETA,
            "optimal_objective": opt_obj_c,
            "optimal_kl": opt_kl_c,
            **{k: _summary([row[k] for row in per_seed]) for k in keys},
            "per_seed": per_seed,
        })

    def _curve(runs: list[list[dict[str, float]]]) -> dict[str, object]:
        keys = ("expected_reward", "kl_ref", "objective", "objective_gap", "tv_to_optimal",
                "entropy", "clip_fraction", "mean_approx_kl", "step_kl")
        return _aggregate_history_curves(runs, keys)

    frontier = []
    for b in E3_FRONTIER_BETAS:
        opt_probs = ppo.optimal_bandit_policy(ref_logits, rewards, b).probs()
        frontier.append({
            "beta": float(b),
            "kl": ppo.bandit_kl(opt_probs, ref_probs),
            "expected_reward": ppo.bandit_expected_reward(opt_probs, rewards),
            "objective": ppo.bandit_objective(opt_probs, rewards, ref_probs, b),
        })

    return {
        "config": {
            "prompts": n_prompts,
            "responses": len(rewards[0]),
            "betas": [float(b) for b in E3_BETAS],
            "iterations": E3_ITERATIONS,
            "batch_per_prompt": E3_BATCH_PER_PROMPT,
            "epochs": E3_EPOCHS,
            "clip_eps": E3_CLIP_EPS,
            "lr": E3_LR,
            "seeds": list(E3_SEEDS),
            "record_every": E3_RECORD_EVERY,
            "curve_beta": E3_CURVE_BETA,
            "control_beta": E3_CONTROL_BETA,
            "kl_mode_primary": "reward",
        },
        "bandit": {
            "rewards": rewards,
            "ref_logits": ref_logits,
            "ref_probs": ref_probs,
            **bandit_reference_summary(rewards, ref_logits),
        },
        "beta_results": beta_results,
        "controls": controls,
        "frontier": frontier,
        "curves": {
            "kl_reward": _curve(curve_runs_reward),
            "no_kl": _curve(curve_runs_no_kl),
            "optimal": {
                "objective": opt_obj_c,
                "kl": opt_kl_c,
                "expected_reward": ppo.bandit_expected_reward(opt_probs_c, rewards),
            },
        },
    }


# ---------------------------------------------------------------------------
def run_all() -> dict[str, object]:
    t0 = time.time()
    e1 = run_clip_epochs()
    e2 = run_gae()
    e3 = run_ppo_kl()
    elapsed = time.time() - t0
    return {
        "meta": {
            "day": 20,
            "title": "PPO-Clip + GAE + KL penalty",
            "seed": SEED,
            "elapsed_s": elapsed,
            "python": sys.version.split()[0],
            "stdlib_only": True,
        },
        "ppo_clip_epochs": e1,
        "gae_bias_variance": e2,
        "ppo_kl_optimum": e3,
    }


def main() -> None:
    payload = run_all()
    path = save_results(payload)
    print(f"saved: {path} ({os.path.getsize(path):,} bytes, {payload['meta']['elapsed_s']:.1f}s)")  # type: ignore[index]


if __name__ == "__main__":
    main()
