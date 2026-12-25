"""Day 12 실험 - Speculative Decoding: lossless rejection sampling, 수락률과 속도, MiniGPT 검증.

실험은 네 부분이다.

[1] 거절 샘플링의 무손실성 (rejection_experiment)
    임의의 (p, q) 쌍 120개에서 "q에서 뽑고 p로 검사, 거절하면 residual(max(0, p-q))에서
    재추출" 규칙이 내놓는 정확한 토큰 분포를 계산해 p와의 최대 오차를 잰다(수학적으로 0).
    수락 확률 a = Σ min(p, q) = 1 - TV(p, q) 항등식도 확인한다.
    예시 쌍 하나로는 200,000번 몬테카를로 샘플링해
      - 출력 분포 ≈ p (TV ~ 표본 잡음 수준)
      - "수락된 토큰만 모은 분포" ≠ p (거절 후 residual 보정이 왜 필요한지)
    를 보여 준다. 예시 쌍의 p, q, min(p,q), residual, 정확 분포를 함께 저장한다.

[2] 초안 품질과 수락률 · 속도 산술 (acceptance_experiment)
    어휘 32, 40쌍의 무작위 target logits에서 draft logits에 잡음 σ를 더해 가며
    수락률 a, TV, KL(p||q), Pinsker 하한 1-√(KL/2)을 잰다(a = 1 - TV 항등식 확인).
    draft 온도를 target과 다르게 했을 때(0.5..2.0)의 수락률도 잰다.
    끝으로 지연 시간 모델 speedup(γ) = E[N]/(1 + γ·r)의 표(수락률 × 비용 비율 r)와
    최적 γ, 손익분기 r을 계산한다.

[3] MiniGPT 위의 end-to-end speculative decoding (specdec_experiment)
    Day 07의 미니 GPT를 교대 증분 mod 8 문법(길이 16, 16개 시퀀스)으로 학습해 target으로 쓰고
    (d_model 8 · heads 2 · d_ff 16 · depth 2), 작은 모델(d_model 4 · heads 2 · d_ff 16 · depth 1,
    324 파라미터)을 target 분포에 KL 증류해 draft로 쓴다.
      (a) 탐욕 검증: 프롬프트 24개(길이 1·2) × γ 4종(1,2,4,8)에서 target 탐욕 디코딩과 토큰열 완전 일치
      (b) 샘플링 무손실성: 프롬프트 [0] 뒤 첫 토큰 분포를 1,000번 몬테카를로로 target p_0과 비교
      (c) γ 격자(1,2,3,4,6,8): 수락률, 자리별 수락률, 반복당 토큰 수 E[N](측정 vs 공식),
          target 위치 수/호출 수 배수, 벽시계 시간(순수 Python, KV Cache)
      (d) 온도 격자(0.5..2.0, γ=4): 수락률과 E[N]
      (e) draft 비교(γ=4): 증류한 작은 draft / 학습 안 한 무작위 draft / target을 그대로 draft로
          (수락률 100%지만 비용 비율 r≈1이라 속도비 1.00)
      (f) 비용 측정: target·draft의 forward_step 한 스텝 시간(중앙값) → r

[4] (별도 실험 없음) 모든 수치는 저장 JSON의 elapsed_seconds와 함께 기록.

실행:
    python3 day12/experiment.py
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from collections import Counter
from typing import Sequence

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:  # 스크립트로 단독 실행될 때 day05/day07/day12를 찾기 위해
    sys.path.insert(0, _ROOT)

from day05.experiment import Adam  # noqa: E402
from day07.decoder import KVCache, MiniGPT, argmax_row  # noqa: E402
from day07.experiment import (  # noqa: E402
    _add_inplace,
    _assign_like,
    _zeros_like,
    build_grammar,
    evaluate_grammar,
)
from day07.sampling import softmax_with_temperature  # noqa: E402

try:  # 패키지로 import 될 때
    from . import engine as eng
    from . import specdec as sd
except ImportError:  # 폴더 안에서 단독 실행될 때
    import engine as eng  # type: ignore[no-redef]
    import specdec as sd  # type: ignore[no-redef]

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULT_DIR = os.path.join(BASE_DIR, "results")
RESULT_PATH = os.path.join(RESULT_DIR, "day12_results.json")

# ---------------------------------------------------------------------------
# 실험 설정
# ---------------------------------------------------------------------------
# [0] 문법 · 모델
VOCAB_SIZE = 8
GRAMMAR_LEN = 16
TARGET_CFG = {"d_model": 8, "num_heads": 2, "d_ff": 16, "depth": 2}
DRAFT_CFG = {"d_model": 4, "num_heads": 2, "d_ff": 16, "depth": 1}
TARGET_STEPS = 300
TARGET_LR = 0.02
DRAFT_STEPS = 1000
DRAFT_LR = 0.05
TRAIN_BATCH = 8
TRAIN_DATA_SEED = 1000
HORIZON = GRAMMAR_LEN - 2  # 프롬프트 2토큰 뒤 생성하는 토큰 수 = 14

# [1] 거절 샘플링
EXACT_VOCABS = (8, 32, 128)
EXACT_SIGMAS = (0.25, 0.5, 1.0, 2.0)
EXACT_TRIALS = 10
EXACT_LOGIT_SCALE = 1.5
EXAMPLE_P = (2.0, 1.5, 1.0, 0.5, 0.0, -0.5, -1.0, -1.5)
EXAMPLE_Q = (1.0, 1.9, 0.6, 1.0, 0.2, -0.1, -0.7, -1.6)
MC_SAMPLES = 200_000
MC_SEED = 2026

# [2] 수락률 · 속도 모델
QUALITY_VOCAB = 32
QUALITY_TRIALS = 40
QUALITY_SIGMAS = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
QUALITY_DRAFT_TEMPERATURES = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0)
QUALITY_SEED = 4242
SPEED_ACCEPT_GRID = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99)
SPEED_RATIO_GRID = (0.05, 0.1, 0.2, 0.3, 0.5, 1.0)
SPEED_GAMMA_MAX = 32
SPEED_CURVE_GAMMAS = tuple(range(1, 13))

# [3] MiniGPT end-to-end
MODEL_SEED = 0
GAMMA_GRID = (1, 2, 3, 4, 6, 8)
EVAL_SEEDS = (0, 1, 2)
TEMPERATURE_GRID = (0.5, 0.7, 1.0, 1.3, 1.6, 2.0)
TEMPERATURE_SEEDS = (0, 1)
TEMPERATURE_GAMMA = 4
DRAFT_COMPARE_GAMMA = 4
LOSSLESS_N = 4000
LOSSLESS_PROMPT = (0,)
LOSSLESS_GAMMA = 2
TIMING_REPEATS = 7
TIMING_CONTEXT = 8  # 실험의 평균 컨텍스트 길이대(프롬프트 2 + 생성 14)에서 잰다
TIMING_STEPS = HORIZON


# ---------------------------------------------------------------------------
# 요약 도우미
# ---------------------------------------------------------------------------
def mean(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("빈 목록의 평균은 없습니다")
    return sum(values) / len(values)


def std(values: Sequence[float]) -> float:
    """모집단 표준편차(분모 n)."""
    if not values:
        raise ValueError("빈 목록의 표준편차는 없습니다")
    m = mean(values)
    return math.sqrt(sum((value - m) ** 2 for value in values) / len(values))


def median(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("빈 목록의 중앙값은 없습니다")
    ordered = sorted(values)
    n = len(ordered)
    mid = n // 2
    if n % 2 == 1:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def _round(value: float, sig: int = 6) -> float | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if not math.isfinite(value):
        return None
    if value == 0.0:
        return 0.0
    return float(f"{value:.{sig}g}")


def _clean(obj: object) -> object:
    if isinstance(obj, dict):
        return {str(key): _clean(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(value) for value in obj]
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, int):
        return obj
    if isinstance(obj, float):
        return _round(obj)
    return obj


def save_results(payload: dict, path: str = RESULT_PATH) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(_clean(payload), fh, ensure_ascii=False, indent=2)
    return path


def _softmax(logits: Sequence[float]) -> list[float]:
    return softmax_with_temperature(logits, 1.0)


# ---------------------------------------------------------------------------
# [1] 거절 샘플링 무손실성
# ---------------------------------------------------------------------------
def run_rejection_experiment() -> dict[str, object]:
    """정확 분포 항등식 + 예시 쌍 몬테카를로."""
    rng = random.Random(MC_SEED)
    rows: list[dict[str, object]] = []
    max_error_all = 0.0
    max_identity_error_all = 0.0
    total_trials = 0
    for vocab in EXACT_VOCABS:
        for sigma in EXACT_SIGMAS:
            errors: list[float] = []
            identity_errors: list[float] = []
            acceptances: list[float] = []
            for _ in range(EXACT_TRIALS):
                p_logits = [rng.gauss(0.0, EXACT_LOGIT_SCALE) for _ in range(vocab)]
                q_logits = [z + sigma * rng.gauss(0.0, 1.0) for z in p_logits]
                p = _softmax(p_logits)
                q = _softmax(q_logits)
                exact = sd.exact_output_distribution(p, q)
                error = max(abs(a - b) for a, b in zip(exact, p))
                a = sd.acceptance_probability(p, q)
                tv = sd.total_variation(p, q)
                identity_errors.append(abs(a - (1.0 - tv)))
                acceptances.append(a)
                errors.append(error)
                total_trials += 1
            max_error_all = max(max_error_all, max(errors))
            max_identity_error_all = max(max_identity_error_all, max(identity_errors))
            rows.append({
                "vocab": vocab,
                "sigma": sigma,
                "trials": EXACT_TRIALS,
                "max_abs_output_error": max(errors),
                "mean_acceptance": mean(acceptances),
            })

    # 예시 쌍
    p = _softmax(EXAMPLE_P)
    q = _softmax(EXAMPLE_Q)
    a = sd.acceptance_probability(p, q)
    tv = sd.total_variation(p, q)
    residual = sd.residual_distribution(p, q)
    accepted_dist = sd.accepted_distribution(p, q)
    exact_output = sd.exact_output_distribution(p, q)
    example_error = max(abs(x - y) for x, y in zip(exact_output, p))

    # 몬테카를로: q에서 뽑아 p/q로 수락, 거절 시 residual에서 재추출
    out_counts = Counter()
    accepted_counts = Counter()
    accepted_total = 0
    mc_rng = random.Random(MC_SEED + 1)
    for _ in range(MC_SAMPLES):
        # 수락된 토큰(거절 시 residual 표본)을 따로 세기 위해 여기서 규칙을 풀어 쓴다.
        draft = sd.sample_from_probs(q, mc_rng)
        if mc_rng.random() < min(1.0, p[draft] / q[draft]):
            token = draft
            accepted_counts[draft] += 1
            accepted_total += 1
        else:
            token = sd.sample_from_probs(residual, mc_rng)
        out_counts[token] += 1
    empirical = [out_counts[i] / MC_SAMPLES for i in range(len(p))]
    accepted_only = [
        (accepted_counts[i] / accepted_total if accepted_total else 0.0) for i in range(len(p))
    ]
    mc_result = {
        "samples": MC_SAMPLES,
        "theory_acceptance": a,
        "empirical_acceptance": accepted_total / MC_SAMPLES,
        "tv_output_vs_p": sd.total_variation(empirical, p),
        "tv_accepted_only_vs_p": sd.total_variation(accepted_only, p),
        "tv_accepted_only_vs_accepted_distribution": sd.total_variation(accepted_only, accepted_dist),
        "max_abs_output_vs_p": max(abs(x - y) for x, y in zip(empirical, p)),
        "empirical_output": empirical,
        "empirical_accepted_only": accepted_only,
    }

    return {
        "description": "Lossless rejection sampling: exact output distribution == p, a = sum min(p,q) = 1 - TV",
        "exact_identity": {
            "trials": total_trials,
            "max_abs_output_distribution_error": max_error_all,
            "max_abs_acceptance_vs_one_minus_tv": max_identity_error_all,
            "rows": rows,
        },
        "example": {
            "p": p,
            "q": q,
            "min_p_q": [min(x, y) for x, y in zip(p, q)],
            "residual": residual,
            "accepted_distribution": accepted_dist,
            "exact_output_distribution": exact_output,
            "acceptance_probability": a,
            "one_minus_tv": 1.0 - tv,
            "total_variation": tv,
            "kl_p_q": sd.kl_divergence(p, q),
            "exact_output_max_abs_error_vs_p": example_error,
        },
        "monte_carlo": mc_result,
    }


# ---------------------------------------------------------------------------
# [2] 초안 품질과 수락률 · 속도 모델
# ---------------------------------------------------------------------------
def run_acceptance_experiment() -> dict[str, object]:
    """draft 잡음 σ, draft 온도, 속도 모델 표."""
    base_rng = random.Random(QUALITY_SEED)
    target_logit_rows = [
        [base_rng.gauss(0.0, EXACT_LOGIT_SCALE) for _ in range(QUALITY_VOCAB)]
        for _ in range(QUALITY_TRIALS)
    ]
    target_probs = [_softmax(row) for row in target_logit_rows]

    sigma_rows: list[dict[str, object]] = []
    max_identity_error = 0.0
    for sigma in QUALITY_SIGMAS:
        rng = random.Random(QUALITY_SEED + 10_000 + int(round(sigma * 1000)))
        acceptances: list[float] = []
        tvs: list[float] = []
        kls: list[float] = []
        pinsker: list[float] = []
        for p, z in zip(target_probs, target_logit_rows):
            q_logits = [zi + sigma * rng.gauss(0.0, 1.0) for zi in z]
            q = _softmax(q_logits)
            a = sd.acceptance_probability(p, q)
            tv = sd.total_variation(p, q)
            kl = sd.kl_divergence(p, q)
            max_identity_error = max(max_identity_error, abs(a - (1.0 - tv)))
            acceptances.append(a)
            tvs.append(tv)
            kls.append(kl)
            pinsker.append(1.0 - math.sqrt(kl / 2.0) if kl > 0.0 else 1.0)
        sigma_rows.append({
            "sigma": sigma,
            "acceptance_mean": mean(acceptances),
            "acceptance_min": min(acceptances),
            "acceptance_max": max(acceptances),
            "tv_mean": mean(tvs),
            "kl_mean": mean(kls),
            "pinsker_lower_bound_mean": mean(pinsker),
        })

    temp_rows: list[dict[str, object]] = []
    for draft_t in QUALITY_DRAFT_TEMPERATURES:
        acceptances = []
        kls = []
        for p, z in zip(target_probs, target_logit_rows):
            q = _softmax([zi / draft_t for zi in z])
            acceptances.append(sd.acceptance_probability(p, q))
            kls.append(sd.kl_divergence(p, q))
        temp_rows.append({
            "draft_temperature": draft_t,
            "acceptance_mean": mean(acceptances),
            "acceptance_min": min(acceptances),
            "acceptance_max": max(acceptances),
            "kl_mean": mean(kls),
        })

    # 속도 모델 표: 최적 γ와 speedup
    speed_rows: list[dict[str, object]] = []
    for a in SPEED_ACCEPT_GRID:
        row: dict[str, object] = {"accept_prob": a, "breakeven_r_gamma4": sd.breakeven_draft_cost(a, 4)}
        for r in SPEED_RATIO_GRID:
            g_star, s_star = sd.optimal_gamma(a, r, gamma_max=SPEED_GAMMA_MAX)
            row[f"r={r}"] = {"optimal_gamma": g_star, "speedup": s_star}
        speed_rows.append(row)

    curves: list[dict[str, object]] = []
    for a in (0.6, 0.8, 0.9):
        for r in (0.1, 0.3, 1.0):
            curves.append({
                "accept_prob": a,
                "draft_cost_ratio": r,
                "gammas": list(SPEED_CURVE_GAMMAS),
                "speedup": [sd.speedup(a, g, r) for g in SPEED_CURVE_GAMMAS],
                "expected_tokens": [sd.expected_tokens(a, g) for g in SPEED_CURVE_GAMMAS],
            })

    return {
        "description": "Acceptance a = sum min(p,q) vs draft noise / temperature; latency model speedup = E[N]/(1 + gamma*r)",
        "sigma_rows": sigma_rows,
        "max_abs_identity_error": max_identity_error,
        "temperature_rows": temp_rows,
        "speed_rows": speed_rows,
        "curves": curves,
        "curves_note": "speedup(gamma) = E[N]/(1 + gamma*r), r = draft token cost / target verification call cost",
    }


# ---------------------------------------------------------------------------
# [3] MiniGPT 학습 · 측정 도우미
# ---------------------------------------------------------------------------
def train_language_model(
    cfg: dict[str, int],
    seed: int,
    steps: int,
    learning_rate: float,
    grammar: Sequence[Sequence[int]],
    batch: int = TRAIN_BATCH,
    target: MiniGPT | None = None,
) -> MiniGPT:
    """MiniGPT를 Adam으로 학습한다. target을 주면 KL 증류(soft label)로 학습한다."""
    model = MiniGPT(
        VOCAB_SIZE,
        cfg["d_model"],
        cfg["num_heads"],
        cfg["d_ff"],
        cfg["depth"],
        activation="gelu",
        seed=seed,
    )
    optimizer = Adam(model, learning_rate=learning_rate, beta1=0.9, beta2=0.999, eps=1e-8)
    rng = random.Random(TRAIN_DATA_SEED + seed)
    soft = None
    if target is not None:
        soft = [
            [_softmax(row) for row in target.forward(sequence[:-1])]
            for sequence in grammar
        ]
    for _ in range(steps):
        accumulators = [_zeros_like(values) for values, _ in model.parameter_pairs()]
        for _ in range(batch):
            index = rng.randrange(len(grammar))
            sequence = grammar[index]
            if soft is None:
                model.forward_loss(sequence[:-1], sequence[1:])
            else:
                logits = model.forward(sequence[:-1])
                n = len(logits)
                d_logits = [
                    [(qj - pj) / n for qj, pj in zip(_softmax(row), p_row)]
                    for row, p_row in zip(logits, soft[index])
                ]
                model.backward(d_logits)
            for (_, grads), accumulator in zip(model.parameter_pairs(), accumulators):
                _add_inplace(accumulator, grads)
        for (_, grads), accumulator in zip(model.parameter_pairs(), accumulators):
            _assign_like(grads, accumulator)
        optimizer.step()
    return model


def benchmark_step_ms(
    model: MiniGPT,
    repeats: int = TIMING_REPEATS,
    steps: int = TIMING_STEPS,
    context_len: int = TIMING_CONTEXT,
) -> float:
    """forward_step 한 번의 벽시계 시간(중앙값, ms). KV Cache에 새 토큰 하나를 먹이는 비용.

    실험과 같은 길이대(컨텍스트 context_len에서 steps번 더 굴리기)에서 잰다 —
    이 구현의 어텐션은 캐시 길이에 선형이라 긴 캐시에서 재면 모델 크기 비율이 달라진다.
    """
    samples: list[float] = []
    for repeat in range(repeats):
        cache = KVCache(model.depth, model.num_heads)
        for i in range(context_len):
            model.forward_step((i + repeat) % model.vocab_size, cache)
        start = time.perf_counter()
        for i in range(steps):
            model.forward_step((i + repeat) % model.vocab_size, cache)
        samples.append((time.perf_counter() - start) / steps * 1000.0)
    return median(samples)


def _merge_stats(total: eng.GenerationStats, part: eng.GenerationStats) -> None:
    total.iterations += part.iterations
    total.emitted += part.emitted
    total.drafted += part.drafted
    total.accepted += part.accepted
    total.target_positions += part.target_positions
    total.target_maintenance_steps += part.target_maintenance_steps
    while len(total.per_position_drafted) < len(part.per_position_drafted):
        total.per_position_drafted.append(0)
        total.per_position_accepted.append(0)
    for i, (acc, drafted) in enumerate(zip(part.per_position_accepted, part.per_position_drafted)):
        total.per_position_accepted[i] += acc
        total.per_position_drafted[i] += drafted
    total.per_iteration_emitted.extend(part.per_iteration_emitted)


def _run_gamma_sweep(
    target: MiniGPT,
    draft: MiniGPT,
    grammar: Sequence[Sequence[int]],
    gamma: int,
    seeds: Sequence[int],
    horizon: int = HORIZON,
    temperature: float = 1.0,
) -> tuple[eng.GenerationStats, float]:
    """프롬프트 seq[:2]에서 horizon개를 생성하며 통계와 벽시계 시간(초)을 모은다."""
    total = eng.GenerationStats()
    started = time.perf_counter()
    for seed in seeds:
        rng = random.Random(3000 + seed)
        for sequence in grammar:
            _, part = eng.speculative_generate(
                target, draft, list(sequence[:2]), horizon, gamma, rng, temperature=temperature
            )
            _merge_stats(total, part)
    elapsed = time.perf_counter() - started
    return total, elapsed


def _run_baseline_sweep(
    target: MiniGPT,
    grammar: Sequence[Sequence[int]],
    seeds: Sequence[int],
    horizon: int = HORIZON,
    temperature: float = 1.0,
) -> tuple[int, float]:
    """기준선(샘플링만) 토큰 수와 벽시계 시간(초)."""
    tokens = 0
    started = time.perf_counter()
    for seed in seeds:
        rng = random.Random(3000 + seed)
        for sequence in grammar:
            eng.sample_generate(target, list(sequence[:2]), horizon, rng, temperature=temperature)
            tokens += horizon
    return tokens, time.perf_counter() - started


def _stats_summary(stats: eng.GenerationStats, r: float) -> dict[str, object]:
    a = stats.acceptance_rate
    measured_en = stats.tokens_per_iteration
    # 공식 E[N]은 초안 자리마다 같은 수락률 a를 가정한다.
    gamma_bar = stats.drafted / stats.iterations if stats.iterations else 1.0
    theory_uniform = sd.expected_tokens(a, max(1, int(round(gamma_bar))))
    # 자리별 수락률을 독립으로 본 곱: 1 + a0 + a0 a1 + ...
    positional = stats.position_acceptance
    product_sum = 1.0
    running = 1.0
    for rate in positional:
        running *= rate
        product_sum += running
    sequential_target_steps = stats.target_positions + stats.target_maintenance_steps
    return {
        "iterations": stats.iterations,
        "emitted": stats.emitted,
        "drafted": stats.drafted,
        "accepted": stats.accepted,
        "acceptance_rate": a,
        "tokens_per_iteration": measured_en,
        "expected_tokens_uniform_formula": theory_uniform,
        "expected_tokens_positional_product": product_sum,
        "position_acceptance": positional,
        "per_position_accepted": list(stats.per_position_accepted),
        "per_position_drafted": list(stats.per_position_drafted),
        "target_steps_per_token_sequential": sequential_target_steps / stats.emitted if stats.emitted else 0.0,
        "target_verification_calls_per_token": stats.iterations / stats.emitted if stats.emitted else 0.0,
        "draft_cost_ratio_measured": r,
        "speedup_latency_model": (measured_en / (1.0 + gamma_bar * r)) if stats.iterations else 0.0,
    }


def run_specdec_experiment() -> dict[str, object]:
    """MiniGPT target + 증류 draft로 탐욕 일치·무손실성·γ/온도 격자·draft 비교."""
    grammar = build_grammar(VOCAB_SIZE, GRAMMAR_LEN)

    # --- 학습 ---------------------------------------------------------------
    started = time.perf_counter()
    target = train_language_model(TARGET_CFG, MODEL_SEED, TARGET_STEPS, TARGET_LR, grammar)
    target_train_seconds = time.perf_counter() - started
    started = time.perf_counter()
    draft = train_language_model(
        DRAFT_CFG, MODEL_SEED, DRAFT_STEPS, DRAFT_LR, grammar, target=target
    )
    draft_train_seconds = time.perf_counter() - started

    target_eval = evaluate_grammar(target, grammar)
    draft_eval = evaluate_grammar(draft, grammar)
    model_info = {
        "vocab_size": VOCAB_SIZE,
        "grammar_length": GRAMMAR_LEN,
        "num_sequences": len(grammar),
        "horizon": HORIZON,
        "target": {
            "config": dict(TARGET_CFG),
            "seed": MODEL_SEED,
            "steps": TARGET_STEPS,
            "learning_rate": TARGET_LR,
            "num_parameters": target.num_parameters(),
            "train_seconds": target_train_seconds,
            "eval": target_eval,
        },
        "draft": {
            "config": dict(DRAFT_CFG),
            "seed": MODEL_SEED,
            "steps": DRAFT_STEPS,
            "learning_rate": DRAFT_LR,
            "method": "KL distillation to target (soft labels)",
            "num_parameters": draft.num_parameters(),
            "train_seconds": draft_train_seconds,
            "eval": draft_eval,
        },
    }

    # --- 비용 측정 -----------------------------------------------------------
    target_ms = benchmark_step_ms(target)
    draft_ms = benchmark_step_ms(draft)
    r_measured = draft_ms / target_ms
    timing = {
        "target_step_ms_median": target_ms,
        "draft_step_ms_median": draft_ms,
        "draft_cost_ratio_r": r_measured,
        "repeats": TIMING_REPEATS,
        "steps_per_repeat": TIMING_STEPS,
        "context_len": TIMING_CONTEXT,
        "note": "forward_step 1회 벽시계(중앙값, ms), 컨텍스트 8에서 14스텝 — 실험 길이대",
    }

    # --- (a) 탐욕 검증 완전 일치 ---------------------------------------------
    prompts = [list(sequence[:2]) for sequence in grammar] + [[i] for i in range(VOCAB_SIZE)]
    greedy_checks: list[dict[str, object]] = []
    for gamma in (1, 2, 4, 8):
        rng = random.Random(500 + gamma)
        matches = 0
        for prompt in prompts:
            reference = eng.greedy_generate(target, prompt, HORIZON)
            speculative, _ = eng.speculative_generate(
                target, draft, prompt, HORIZON, gamma, rng, mode="greedy"
            )
            matches += int(reference == speculative)
        greedy_checks.append({
            "gamma": gamma,
            "prompts": len(prompts),
            "exact_matches": matches,
            "all_match": matches == len(prompts),
        })

    # --- (b) 샘플링 무손실성 (첫 토큰 분포) -----------------------------------
    cache = KVCache(target.depth, target.num_heads)
    logits = None
    for token in LOSSLESS_PROMPT:
        logits = target.forward_step(token, cache)
    assert logits is not None
    p0 = _softmax(logits)
    spec_counts = Counter()
    base_counts = Counter()
    rng = random.Random(777)
    for _ in range(LOSSLESS_N):
        tokens, _ = eng.speculative_generate(
            target, draft, list(LOSSLESS_PROMPT), 1, LOSSLESS_GAMMA, rng, temperature=1.0
        )
        spec_counts[tokens[0]] += 1
    for _ in range(LOSSLESS_N):
        tokens = eng.sample_generate(target, list(LOSSLESS_PROMPT), 1, rng, temperature=1.0)
        base_counts[tokens[0]] += 1
    spec_emp = [spec_counts[i] / LOSSLESS_N for i in range(VOCAB_SIZE)]
    base_emp = [base_counts[i] / LOSSLESS_N for i in range(VOCAB_SIZE)]
    lossless = {
        "prompt": list(LOSSLESS_PROMPT),
        "samples": LOSSLESS_N,
        "gamma": LOSSLESS_GAMMA,
        "target_p0": p0,
        "speculative_empirical": spec_emp,
        "baseline_empirical": base_emp,
        "tv_speculative_vs_p0": sd.total_variation(spec_emp, p0),
        "tv_baseline_vs_p0": sd.total_variation(base_emp, p0),
        "tv_speculative_vs_baseline": sd.total_variation(spec_emp, base_emp),
        "max_abs_speculative_vs_p0": max(abs(a - b) for a, b in zip(spec_emp, p0)),
    }

    # --- (c) γ 격자 -----------------------------------------------------------
    gamma_rows: list[dict[str, object]] = []
    base_tokens, base_seconds = _run_baseline_sweep(target, grammar, EVAL_SEEDS)
    baseline_ms_per_token = base_seconds / base_tokens * 1000.0
    for gamma in GAMMA_GRID:
        stats, elapsed = _run_gamma_sweep(target, draft, grammar, gamma, EVAL_SEEDS)
        row = _stats_summary(stats, r_measured)
        row.update({
            "gamma": gamma,
            "wall_seconds": elapsed,
            "wall_ms_per_token": elapsed / stats.emitted * 1000.0,
            "wall_speedup_sequential": (base_seconds / base_tokens) / (elapsed / stats.emitted),
        })
        gamma_rows.append(row)

    # --- (d) 온도 격자 (γ=4) ---------------------------------------------------
    temperature_rows: list[dict[str, object]] = []
    for temperature in TEMPERATURE_GRID:
        stats, elapsed = _run_gamma_sweep(
            target, draft, grammar, TEMPERATURE_GAMMA, TEMPERATURE_SEEDS, temperature=temperature
        )
        temperature_rows.append({
            "temperature": temperature,
            "acceptance_rate": stats.acceptance_rate,
            "tokens_per_iteration": stats.tokens_per_iteration,
            "iterations": stats.iterations,
            "emitted": stats.emitted,
            "position_acceptance": stats.position_acceptance,
            "speedup_latency_model": stats.tokens_per_iteration
            / (1.0 + TEMPERATURE_GAMMA * r_measured),
            "wall_seconds": elapsed,
        })

    # --- (e) draft 비교 (γ=4) ---------------------------------------------------
    random_draft = MiniGPT(
        VOCAB_SIZE,
        DRAFT_CFG["d_model"],
        DRAFT_CFG["num_heads"],
        DRAFT_CFG["d_ff"],
        DRAFT_CFG["depth"],
        activation="gelu",
        seed=MODEL_SEED + 99,
    )
    draft_candidates = [
        ("distilled_small", "증류한 작은 draft (324 파라미터)", draft, r_measured),
        ("untrained_small", "학습 전 무작위 draft (같은 구조)", random_draft, r_measured),
        ("target_as_draft", "target 자체를 draft로", target, 1.0),
    ]
    draft_rows: list[dict[str, object]] = []
    for name, label, candidate, ratio in draft_candidates:
        stats, elapsed = _run_gamma_sweep(target, candidate, grammar, DRAFT_COMPARE_GAMMA, EVAL_SEEDS)
        row = _stats_summary(stats, ratio)
        row.update({
            "name": name,
            "label": label,
            "num_parameters": candidate.num_parameters(),
            "gamma": DRAFT_COMPARE_GAMMA,
            "wall_seconds": elapsed,
            "wall_ms_per_token": elapsed / stats.emitted * 1000.0,
        })
        draft_rows.append(row)

    # 최적 γ: (i) 측정 γ 격자에서 지연 모델 값이 가장 높은 γ, (ii) 공식으로는 γ=4 수락률 하나만 써서
    distilled_row = next(row for row in draft_rows if row["name"] == "distilled_small")
    a_star = float(distilled_row["acceptance_rate"])  # type: ignore[arg-type]
    gamma_star, speedup_star = sd.optimal_gamma(a_star, r_measured, gamma_max=8)
    best_row = max(gamma_rows, key=lambda row: float(row["speedup_latency_model"]))  # type: ignore[arg-type]

    return {
        "description": "End-to-end speculative decoding on Day 07 MiniGPT (grammar length 16); pure Python, KV cache",
        "model_info": model_info,
        "timing": timing,
        "greedy_verification": greedy_checks,
        "losslessness": lossless,
        "baseline": {
            "tokens": base_tokens,
            "wall_seconds": base_seconds,
            "wall_ms_per_token": baseline_ms_per_token,
        },
        "gamma_sweep": gamma_rows,
        "temperature_sweep": temperature_rows,
        "draft_comparison": draft_rows,
        "best_gamma_from_measured": {
            "gamma": best_row["gamma"],
            "acceptance_rate": best_row["acceptance_rate"],
            "tokens_per_iteration": best_row["tokens_per_iteration"],
            "target_steps_per_token_sequential": best_row["target_steps_per_token_sequential"],
            "draft_cost_ratio": r_measured,
            "speedup_latency_model": best_row["speedup_latency_model"],
            "formula_from_gamma4_acceptance": {
                "acceptance_rate": a_star,
                "optimal_gamma": gamma_star,
                "speedup_latency_model": speedup_star,
            },
        },
    }


# ---------------------------------------------------------------------------
# 전체 실행
# ---------------------------------------------------------------------------
def run_all() -> dict[str, object]:
    started = time.perf_counter()
    payload: dict[str, object] = {
        "title": "Day 12 — Speculative Decoding: draft + target verification, lossless rejection sampling, speedup model",
        "rejection_experiment": run_rejection_experiment(),
        "acceptance_experiment": run_acceptance_experiment(),
        "specdec_experiment": run_specdec_experiment(),
    }
    payload["elapsed_seconds"] = time.perf_counter() - started
    return payload


def main() -> None:
    payload = run_all()
    path = save_results(payload)
    print(f"저장: {path} ({payload['elapsed_seconds']:.1f}초)")

    rej = payload["rejection_experiment"]  # type: ignore[index]
    identity = rej["exact_identity"]
    print("\n[1] 거절 샘플링 무손실성")
    print(f"  정확 분포 항등식 {identity['trials']}쌍: 최대 오차 {identity['max_abs_output_distribution_error']:.3e}"
          f"  a-(1-TV) 최대 오차 {identity['max_abs_acceptance_vs_one_minus_tv']:.3e}")
    mc = rej["monte_carlo"]
    print(f"  몬테카를로 {mc['samples']:,}회: 수락률 측정 {mc['empirical_acceptance']:.4f} (이론 {mc['theory_acceptance']:.4f})"
          f"  출력 TV {mc['tv_output_vs_p']:.4f}  수락만 모은 분포 TV {mc['tv_accepted_only_vs_p']:.4f}")

    acc = payload["acceptance_experiment"]  # type: ignore[index]
    print("\n[2] 초안 잡음 σ에 따른 수락률 (어휘 32, 40쌍)")
    for row in acc["sigma_rows"]:
        print(f"  σ={row['sigma']:<5} a={row['acceptance_mean']:.4f}  TV={row['tv_mean']:.4f}"
              f"  KL={row['kl_mean']:.4f}  Pinsker 하한 {row['pinsker_lower_bound_mean']:.4f}")
    print(f"  a = 1 - TV 최대 오차 {acc['max_abs_identity_error']:.3e}")
    print("  draft 온도:")
    for row in acc["temperature_rows"]:
        print(f"    T_d={row['draft_temperature']:<5} a={row['acceptance_mean']:.4f}  KL={row['kl_mean']:.4f}")

    spec = payload["specdec_experiment"]  # type: ignore[index]
    info = spec["model_info"]
    print("\n[3] MiniGPT end-to-end")
    print(f"  target {info['target']['num_parameters']}p loss={info['target']['eval']['loss']:.4f}"
          f" det_acc={info['target']['eval']['accuracy_deterministic']:.3f}"
          f"  draft {info['draft']['num_parameters']}p loss={info['draft']['eval']['loss']:.4f}")
    timing = spec["timing"]
    print(f"  target step {timing['target_step_ms_median']:.3f} ms, draft step {timing['draft_step_ms_median']:.3f} ms"
          f" → r={timing['draft_cost_ratio_r']:.3f}")
    for row in spec["greedy_verification"]:
        print(f"  탐욕 검증 γ={row['gamma']}: {row['exact_matches']}/{row['prompts']} 일치 (all={row['all_match']})")
    loss = spec["losslessness"]
    print(f"  무손실성 MC {loss['samples']}회: TV(spec, p0)={loss['tv_speculative_vs_p0']:.4f}"
          f"  TV(base, p0)={loss['tv_baseline_vs_p0']:.4f}")
    print(f"  기준선 {spec['baseline']['wall_ms_per_token']:.3f} ms/token")
    print("  γ 격자:")
    for row in spec["gamma_sweep"]:
        print(f"    γ={row['gamma']}  a={row['acceptance_rate']:.3f}  E[N]={row['tokens_per_iteration']:.3f}"
              f" (공식 {row['expected_tokens_uniform_formula']:.3f})  target스텝/토큰={row['target_steps_per_token_sequential']:.3f}"
              f"  지연모델 {row['speedup_latency_model']:.3f}×  벽시계 {row['wall_speedup_sequential']:.3f}×")
    print("  온도 격자 (γ=4):")
    for row in spec["temperature_sweep"]:
        print(f"    T={row['temperature']:<4} a={row['acceptance_rate']:.3f}  E[N]={row['tokens_per_iteration']:.3f}")
    print("  draft 비교 (γ=4):")
    for row in spec["draft_comparison"]:
        print(f"    {row['name']:<16} a={row['acceptance_rate']:.3f}  E[N]={row['tokens_per_iteration']:.3f}"
              f"  r={row['draft_cost_ratio_measured']:.3f}  지연모델 {row['speedup_latency_model']:.3f}×")
    best = spec["best_gamma_from_measured"]
    print(f"  측정 γ 격자 최고: γ={best['gamma']} → 지연모델 {best['speedup_latency_model']:.3f}×"
          f"  (γ=4 수락률 하나로 공식 최적 γ={best['formula_from_gamma4_acceptance']['optimal_gamma']},"
          f" {best['formula_from_gamma4_acceptance']['speedup_latency_model']:.3f}×)")


if __name__ == "__main__":
    main()
