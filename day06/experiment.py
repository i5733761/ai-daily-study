"""Day 06 실험 - Transformer Block의 잔차 연결, Pre-LN vs Post-LN, FFN 활성화.

실험은 세 부분이다.

[1] 잔차 연결과 깊이별 기울기
    Pre-LN 블록을 depth = 1, 2, 4, 8, 16, 32개 쌓았을 때, 잔차 연결이 있는 경우
    (residual=True)와 없는 경우(residual=False)를 비교한다. 입력에 도달하는 기울기
    ||dL/dX||가 출력 기울기 ||dL/dY||에 비해 얼마나 남는지(비율)와, 마지막 블록
    출력(잔차 스트림)의 RMS를 잰다. Pre-LN은 잔차 스트림에 분산이 쌓이므로 마지막
    LayerNorm을 끄고(final_norm=False) 스트림 자체의 크기를 본다.

[2] Pre-LN vs Post-LN
    (a) 초기화에서의 층별 기울기: depth = 2, 4, 8, 16 스택을 초기화 그대로 두고
        역전파해 블록별 파라미터 기울기 노름, 맨 위/맨 아래 블록 비율, 전체 기울기
        노름, 입력 기울기 비율을 잰다(시드 8개 평균).
    (b) 학습 비교: 토큰 4개짜리 이중 조회 과제(Day 05와 같은 과제)를 depth 3 블록
        스택으로 학습한다. Pre-LN / Post-LN, warmup 있음/없음, 잔차 있음/없음,
        활성화 GELU / ReLU를 비교한다. lr = 0.05, Adam, 250스텝, 배치 8, 시드 2개.

[3] FFN 활성화 함수 - ReLU vs GELU
    (a) 표준정규분포 입력에서 각 활성화의 통계(평균, 2차 모멘트, 활성값/기울기가
        정확히 0이 되는 비율, 기울기가 아주 작은 비율, 기울기 최솟값)와
        GELU(exact) vs GELU(tanh 근사)의 최대 오차.
    (b) FFN 한 층(8 -> 32 -> 8)에 표준정규분포 입력을 통과시켜 은닉 활성값과
        역전파 기울기에서 정확히 0인 원소의 비율을 잰다.
    (c) FFN 단독 회귀 학습: 입력 8차원을 고정 랜덤 투영 후 tanh를 씌운 매끄러운
        비선형 목표를 ReLU / GELU / GELU(tanh 근사) / tanh FFN으로 학습한다.

실행:
    python3 day06/experiment.py
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
from typing import Sequence

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:  # 스크립트로 단독 실행될 때 day04/day05/day06을 찾기 위해
    sys.path.insert(0, _ROOT)

try:  # 패키지로 import 될 때
    from . import transformer as tr
    from .transformer import (
        FeedForward,
        Matrix,
        TransformerStack,
        activate,
        activation_grad,
        frobenius_norm,
        rms,
    )
except ImportError:  # 폴더 안에서 단독 실행될 때
    import transformer as tr  # type: ignore[no-redef]
    from transformer import (  # type: ignore[no-redef]
        FeedForward,
        Matrix,
        TransformerStack,
        activate,
        activation_grad,
        frobenius_norm,
        rms,
    )

from day05.experiment import Adam  # type: ignore[import-not-found]  # Day 05의 Adam을 그대로 재사용

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULT_DIR = os.path.join(BASE_DIR, "results")
RESULT_PATH = os.path.join(RESULT_DIR, "day06_results.json")

# 공통 모델 크기
D_MODEL = 8
NUM_HEADS = 2
D_FF = 16
N_TOKENS = 4
CONTENT_DIM = 4  # 내용 4차원 + 위치 one-hot 4차원 = d_model 8

# [실험 1] 잔차 연결
RESIDUAL_DEPTHS = (1, 2, 4, 8, 16, 32)
RESIDUAL_SEEDS = tuple(range(8))

# [실험 2a] Pre-LN vs Post-LN 초기화 기울기
NORM_DEPTHS = (2, 4, 8, 16)
NORM_SEEDS = tuple(range(8))

# [실험 2b] 학습 비교
TRAIN_DEPTH = 3
TRAIN_STEPS = 250
TRAIN_BATCH = 8
TRAIN_LR = 0.05
TRAIN_WARMUP = 100
TRAIN_SEEDS = (0, 1)
TRAIN_EVAL_EVERY = 50
TRAIN_EVAL_N = 64
TRAIN_EVAL_SEED = 2026
TRAIN_DATA_SEED = 1000
TRAIN_VARIANTS = (
    {"name": "pre_gelu", "label": "Pre-LN · GELU", "norm": "pre", "activation": "gelu", "residual": True, "warmup_steps": 0},
    {"name": "post_gelu", "label": "Post-LN · GELU", "norm": "post", "activation": "gelu", "residual": True, "warmup_steps": 0},
    {"name": "post_gelu_warmup", "label": "Post-LN · GELU · warmup 100", "norm": "post", "activation": "gelu", "residual": True, "warmup_steps": TRAIN_WARMUP},
    {"name": "pre_gelu_warmup", "label": "Pre-LN · GELU · warmup 100", "norm": "pre", "activation": "gelu", "residual": True, "warmup_steps": TRAIN_WARMUP},
    {"name": "pre_gelu_no_residual", "label": "Pre-LN · GELU · 잔차 없음", "norm": "pre", "activation": "gelu", "residual": False, "warmup_steps": 0},
    {"name": "pre_relu", "label": "Pre-LN · ReLU", "norm": "pre", "activation": "relu", "residual": True, "warmup_steps": 0},
)

# [실험 3] FFN 활성화
FFN_ACTIVATIONS = ("relu", "gelu", "gelu_tanh", "tanh")
FFN_D_MODEL = 8
FFN_D_FF = 32
FFN_TOKENS = 256
FFN_LAYER_SEEDS = (0, 1, 2)
FFN_LAYER_DATA_SEED = 700
REG_ACTIVATIONS = ("relu", "gelu", "gelu_tanh", "tanh")
REG_SEEDS = (0, 1, 2)
REG_STEPS = 300
REG_BATCH = 8
REG_LR = 0.01
REG_EVAL_EVERY = 50
REG_EVAL_N = 64
REG_EVAL_SEED = 2026
REG_DATA_SEED = 500
REG_PROJ_SEED = 77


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


def median(values: Sequence[float]) -> float:
    """표본 중앙값. 기울기 비율처럼 한 시드가 크게 튀는 값에 쓴다."""
    if not values:
        raise ValueError("중앙값을 낼 값이 비어 있습니다")
    ordered = sorted(values)
    n = len(ordered)
    if n % 2 == 1:
        return ordered[n // 2]
    return 0.5 * (ordered[n // 2 - 1] + ordered[n // 2])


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


def _probe_matrices(seed: int, n_tokens: int = N_TOKENS, d_model: int = D_MODEL) -> tuple[Matrix, Matrix]:
    """초기화 기울기 실험용 입력 X와 출력 기울기 dOut(둘 다 N(0,1) 난수)."""
    rng = random.Random(seed)
    X = [[rng.gauss(0.0, 1.0) for _ in range(d_model)] for _ in range(n_tokens)]
    dOut = [[rng.gauss(0.0, 1.0) for _ in range(d_model)] for _ in range(n_tokens)]
    return X, dOut


# ---------------------------------------------------------------------------
# [실험 1] 잔차 연결과 깊이별 기울기
# ---------------------------------------------------------------------------
def run_residual_experiment(
    depths: Sequence[int] = RESIDUAL_DEPTHS,
    seeds: Sequence[int] = RESIDUAL_SEEDS,
    d_model: int = D_MODEL,
    num_heads: int = NUM_HEADS,
    d_ff: int = D_FF,
    n_tokens: int = N_TOKENS,
    activation: str = "gelu",
) -> dict[str, object]:
    rows: list[dict[str, object]] = []
    for depth in depths:
        for residual in (True, False):
            ratios: list[float] = []
            out_rms_values: list[float] = []
            for seed in seeds:
                X, dOut = _probe_matrices(100 + seed, n_tokens, d_model)
                stack = TransformerStack(
                    depth,
                    d_model,
                    num_heads,
                    d_ff,
                    activation=activation,
                    norm="pre",
                    causal=False,
                    residual=residual,
                    seed=seed,
                    final_norm=False,
                )
                out = stack.forward(X)
                dX = stack.backward(dOut)
                ratios.append(frobenius_norm(dX) / frobenius_norm(dOut))
                out_rms_values.append(rms(out))
            rows.append(
                {
                    "depth": depth,
                    "residual": residual,
                    "label": "residual" if residual else "no residual",
                    "grad_ratio_mean": mean(ratios),
                    "grad_ratio_median": median(ratios),
                    "grad_ratio_min": min(ratios),
                    "grad_ratio_max": max(ratios),
                    "grad_ratio_values": ratios,
                    "output_rms_mean": mean(out_rms_values),
                    "output_rms_std": std(out_rms_values),
                }
            )
    return {
        "description": "residual vs no residual: gradient reaching the input and residual-stream RMS across depth (Pre-LN, final_norm=False)",
        "problem": {
            "depths": list(depths),
            "seeds": list(seeds),
            "d_model": d_model,
            "num_heads": num_heads,
            "d_ff": d_ff,
            "n_tokens": n_tokens,
            "activation": activation,
            "norm": "pre",
            "causal": False,
            "final_norm": False,
            "probe": "X, dOut ~ N(0,1) (같은 시드·같은 입력을 residual 두 경우에 그대로 사용)",
            "grad_ratio_note": "||dL/dX||_F / ||dL/dOut||_F. 1보다 작으면 기울기가 입력까지 오며 줄어든 것",
        },
        "rows": rows,
    }


def format_residual_table(experiment: dict) -> str:
    header = (
        f"{'depth':>5} | {'방식':<12} | {'기울기 비율 평균':>13} | {'중앙값':>10} | "
        f"{'최소':>9} | {'최대':>9} | {'출력 RMS':>8}"
    )
    lines = [header, "-" * len(header)]
    for row in experiment["rows"]:
        lines.append(
            f"{row['depth']:>5} | {row['label']:<12} | {row['grad_ratio_mean']:>13.3e} | "
            f"{row['grad_ratio_median']:>10.3e} | {row['grad_ratio_min']:>9.2e} | "
            f"{row['grad_ratio_max']:>9.2e} | {row['output_rms_mean']:>8.3f}"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# [실험 2a] Pre-LN vs Post-LN - 초기화에서의 층별 기울기
# ---------------------------------------------------------------------------
def run_norm_init_experiment(
    depths: Sequence[int] = NORM_DEPTHS,
    seeds: Sequence[int] = NORM_SEEDS,
    d_model: int = D_MODEL,
    num_heads: int = NUM_HEADS,
    d_ff: int = D_FF,
    n_tokens: int = N_TOKENS,
    activation: str = "gelu",
) -> dict[str, object]:
    rows: list[dict[str, object]] = []
    for depth in depths:
        for norm in ("pre", "post"):
            total_grads: list[float] = []
            top_grads: list[float] = []
            bottom_grads: list[float] = []
            top_bottom: list[float] = []
            input_ratios: list[float] = []
            output_rms_values: list[float] = []
            profiles: list[list[float]] = []
            for seed in seeds:
                X, dOut = _probe_matrices(300 + seed, n_tokens, d_model)
                stack = TransformerStack(
                    depth,
                    d_model,
                    num_heads,
                    d_ff,
                    activation=activation,
                    norm=norm,
                    causal=True,
                    residual=True,
                    seed=seed,
                )
                out = stack.forward(X)
                dX = stack.backward(dOut)
                block_param_grads = stack.last_block_parameter_grad_norms()
                total_grads.append(stack.gradient_norm())
                top_grads.append(block_param_grads[-1])
                bottom_grads.append(block_param_grads[0])
                top_bottom.append(block_param_grads[-1] / block_param_grads[0])
                input_ratios.append(frobenius_norm(dX) / frobenius_norm(dOut))
                output_rms_values.append(rms(out))
                profiles.append(block_param_grads)
            rows.append(
                {
                    "depth": depth,
                    "norm": norm,
                    "total_param_grad_mean": mean(total_grads),
                    "total_param_grad_std": std(total_grads),
                    "top_block_param_grad_mean": mean(top_grads),
                    "bottom_block_param_grad_mean": mean(bottom_grads),
                    "top_bottom_ratio_mean": mean(top_bottom),
                    "top_bottom_ratio_median": median(top_bottom),
                    "input_grad_ratio_mean": mean(input_ratios),
                    "output_rms_mean": mean(output_rms_values),
                    "block_param_grad_profile_mean": [
                        mean([profile[i] for profile in profiles]) for i in range(depth)
                    ],
                    "block_param_grad_profile_std": [
                        std([profile[i] for profile in profiles]) for i in range(depth)
                    ],
                }
            )
    return {
        "description": "Pre-LN vs Post-LN gradient flow at initialization across depth",
        "problem": {
            "depths": list(depths),
            "seeds": list(seeds),
            "d_model": d_model,
            "num_heads": num_heads,
            "d_ff": d_ff,
            "n_tokens": n_tokens,
            "activation": activation,
            "causal": True,
            "residual": True,
            "final_norm": "pre-LN은 True, Post-LN은 False (TransformerStack 기본값)",
            "probe": "X, dOut ~ N(0,1). 기울기 노름은 블록 파라미터 전체(grad)의 L2 노름",
        },
        "rows": rows,
    }


def format_norm_init_table(experiment: dict) -> str:
    header = (
        f"{'depth':>5} | {'norm':<4} | {'전체 기울기':>10} | {'맨 위 블록':>10} | {'맨 아래 블록':>11} | "
        f"{'위/아래':>8} | {'||dX||/||dY||':>13}"
    )
    lines = [header, "-" * len(header)]
    for row in experiment["rows"]:
        lines.append(
            f"{row['depth']:>5} | {row['norm']:<4} | {row['total_param_grad_mean']:>10.2f} | "
            f"{row['top_block_param_grad_mean']:>10.2f} | {row['bottom_block_param_grad_mean']:>11.2f} | "
            f"{row['top_bottom_ratio_mean']:>8.2f} | {row['input_grad_ratio_mean']:>13.3f}"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# [실험 2b] 학습 비교 (이중 조회 과제)
# ---------------------------------------------------------------------------
def _make_lookup_sequence(rng: random.Random) -> tuple[Matrix, Matrix]:
    """Day 05 실험 2와 같은 이중 조회 과제 샘플 하나.

    X[i] = [내용 c_i (4차원), 위치 one-hot (4차원)]
    Y[i] = [c_{i-1}, c_{i+1}]  (위치는 4를 주기로 순환)
    """
    content = [[rng.gauss(0.0, 1.0) for _ in range(CONTENT_DIM)] for _ in range(N_TOKENS)]
    X = [
        content[i] + [1.0 if j == i else 0.0 for j in range(N_TOKENS)]
        for i in range(N_TOKENS)
    ]
    Y = [
        content[(i - 1) % N_TOKENS] + content[(i + 1) % N_TOKENS]
        for i in range(N_TOKENS)
    ]
    return X, Y


def build_lookup_eval_set(
    n: int = TRAIN_EVAL_N, seed: int = TRAIN_EVAL_SEED
) -> list[tuple[Matrix, Matrix]]:
    rng = random.Random(seed)
    return [_make_lookup_sequence(rng) for _ in range(n)]


def mean_squared_error(model: TransformerStack, sequences: Sequence[tuple[Matrix, Matrix]]) -> float:
    total = 0.0
    count = 0
    for X, Y in sequences:
        out = model.forward(X)
        for pred_row, target_row in zip(out, Y):
            for a, b in zip(pred_row, target_row):
                total += (a - b) ** 2
                count += 1
    if count == 0:
        raise ValueError("평가할 시퀀스가 비어 있습니다")
    return total / count


def train_variant(
    variant: dict,
    seed: int,
    eval_sequences: Sequence[tuple[Matrix, Matrix]],
    steps: int = TRAIN_STEPS,
    batch_size: int = TRAIN_BATCH,
    learning_rate: float = TRAIN_LR,
    eval_every: int = TRAIN_EVAL_EVERY,
    depth: int = TRAIN_DEPTH,
) -> tuple[TransformerStack, dict[str, object]]:
    """블록 스택 하나를 Adam으로 학습하고 평가 MSE 곡선을 기록한다.

    warmup_steps > 0이면 optimizer의 학습률을 step/warmup_steps로 선형으로 올린다.
    기울기 노름은 매 스텝(업데이트 직전)의 전체 파라미터 기울기 L2 노름을 기록한다.
    """
    if not isinstance(steps, int) or isinstance(steps, bool) or steps < 1:
        raise ValueError("steps는 1 이상의 정수여야 합니다")
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
        raise ValueError("batch_size는 1 이상의 정수여야 합니다")

    model = TransformerStack(
        depth,
        D_MODEL,
        NUM_HEADS,
        D_FF,
        activation=variant["activation"],
        norm=variant["norm"],
        causal=False,
        residual=variant["residual"],
        seed=seed,
    )
    optimizer = Adam(model, learning_rate=learning_rate, beta1=0.9, beta2=0.999, eps=1e-8)
    rng = random.Random(TRAIN_DATA_SEED + seed)
    warmup_steps = int(variant["warmup_steps"])

    record_steps = [0]
    eval_mse = [mean_squared_error(model, eval_sequences)]
    grad_norms: list[float] = []

    for step in range(1, steps + 1):
        accumulators = [_zeros_like(values) for values, _ in model.parameter_pairs()]
        for _ in range(batch_size):
            X, Y = _make_lookup_sequence(rng)
            out = model.forward(X)
            dY = [
                [2.0 * (out[i][j] - Y[i][j]) / (batch_size * N_TOKENS * D_MODEL) for j in range(D_MODEL)]
                for i in range(N_TOKENS)
            ]
            model.backward(dY)
            for (_, grads), acc in zip(model.parameter_pairs(), accumulators):
                _add_inplace(acc, grads)
        for (_, grads), acc in zip(model.parameter_pairs(), accumulators):
            _assign_like(grads, acc)
        grad_norms.append(model.gradient_norm())

        if warmup_steps > 0:
            optimizer.learning_rate = learning_rate * min(1.0, step / warmup_steps)
        else:
            optimizer.learning_rate = learning_rate
        optimizer.step()

        if step % eval_every == 0 or step == steps:
            record_steps.append(step)
            eval_mse.append(mean_squared_error(model, eval_sequences))

    history = {
        "record_steps": record_steps,
        "eval_mse": eval_mse,
        "initial_grad_norm": grad_norms[0],
        "max_grad_norm": max(grad_norms),
        "final_grad_norm": grad_norms[-1],
        "num_parameters": model.num_parameters(),
    }
    return model, history


def run_norm_training_experiment(
    variants: Sequence[dict] = TRAIN_VARIANTS,
    seeds: Sequence[int] = TRAIN_SEEDS,
    steps: int = TRAIN_STEPS,
    batch_size: int = TRAIN_BATCH,
    learning_rate: float = TRAIN_LR,
    eval_sequences: Sequence[tuple[Matrix, Matrix]] | None = None,
) -> dict[str, object]:
    if eval_sequences is None:
        eval_sequences = build_lookup_eval_set()
    baseline = mean([value * value for _, Y in eval_sequences for row in Y for value in row])

    rows: list[dict[str, object]] = []
    for variant in variants:
        runs: list[dict[str, object]] = []
        for seed in seeds:
            _, history = train_variant(
                variant,
                seed,
                eval_sequences,
                steps=steps,
                batch_size=batch_size,
                learning_rate=learning_rate,
            )
            runs.append({"seed": seed, **history})
        record_steps = runs[0]["record_steps"]
        curve_mean = [mean([run["eval_mse"][i] for run in runs]) for i in range(len(record_steps))]
        curve_std = [std([run["eval_mse"][i] for run in runs]) for i in range(len(record_steps))]
        rows.append(
            {
                "name": variant["name"],
                "label": variant["label"],
                "norm": variant["norm"],
                "activation": variant["activation"],
                "residual": variant["residual"],
                "warmup_steps": variant["warmup_steps"],
                "num_parameters": runs[0]["num_parameters"],
                "seeds": list(seeds),
                "record_steps": list(record_steps),
                "curve_eval_mse_mean": curve_mean,
                "curve_eval_mse_std": curve_std,
                "per_seed_curve": [run["eval_mse"] for run in runs],
                "final_eval_mse_mean": mean([run["eval_mse"][-1] for run in runs]),
                "final_eval_mse_std": std([run["eval_mse"][-1] for run in runs]),
                "per_seed_final": [run["eval_mse"][-1] for run in runs],
                "initial_grad_norm_mean": mean([run["initial_grad_norm"] for run in runs]),
                "max_grad_norm_mean": mean([run["max_grad_norm"] for run in runs]),
            }
        )
    return {
        "description": "training transformer blocks (Pre-LN vs Post-LN, warmup, residual, activation) on the dual-lookup task",
        "problem": {
            "depth": TRAIN_DEPTH,
            "d_model": D_MODEL,
            "num_heads": NUM_HEADS,
            "d_ff": D_FF,
            "n_tokens": N_TOKENS,
            "steps": steps,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "seeds": list(seeds),
            "eval_size": len(eval_sequences),
            "baseline_mse": baseline,
            "optimizer": "Adam(beta1=0.9, beta2=0.999, eps=1e-8), lr 0.05 (warmup는 step/warmup로 선형 증가)",
            "task": "Y[i] = [content_{i-1}, content_{i+1}] (Day 05 실험 2와 같은 과제, causal=False)",
        },
        "rows": rows,
    }


def format_norm_training_table(experiment: dict) -> str:
    problem = experiment["problem"]
    header = (
        f"{'변형':<28} | {'파라미터':>7} | {'최종 평가 MSE (시드 평균)':>22} | "
        f"{'시드별':<18} | {'g1':>5} | {'gmax':>5}"
    )
    lines = [
        f"  기준선(0 예측) MSE {problem['baseline_mse']:.3f}, depth {problem['depth']}, "
        f"{problem['steps']}스텝, 배치 {problem['batch_size']}, lr {problem['learning_rate']}, "
        f"평가 {problem['eval_size']}시퀀스",
        header,
        "-" * len(header),
    ]
    for row in experiment["rows"]:
        seeds_text = ", ".join(f"{v:.3f}" for v in row["per_seed_final"])
        lines.append(
            f"{row['label']:<28} | {row['num_parameters']:>7} | "
            f"{row['final_eval_mse_mean']:>9.4f} ± {row['final_eval_mse_std']:<9.4f} | "
            f"{seeds_text:<18} | {row['initial_grad_norm_mean']:>5.1f} | {row['max_grad_norm_mean']:>5.1f}"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# [실험 3] FFN 활성화 - ReLU vs GELU
# ---------------------------------------------------------------------------
def activation_normal_stats(
    activation_name: str, x_max: float = 8.0, step: float = 0.002
) -> dict[str, object]:
    """x ~ N(0,1)에서 활성화 f와 그 미분 g의 통계 (중점 구적법).

    x=0을 격자점으로 잡지 않도록 칸의 중점을 쓴다(ReLU의 x=0 경계 처리 때문에).
    """
    if x_max <= 0 or step <= 0:
        raise ValueError("x_max와 step은 0보다 커야 합니다")
    count = int(round(2.0 * x_max / step))
    weights: list[float] = []
    outputs: list[float] = []
    grads: list[float] = []
    normalizer = 1.0 / math.sqrt(2.0 * math.pi)
    for index in range(count):
        x = -x_max + (index + 0.5) * step
        weights.append(normalizer * math.exp(-0.5 * x * x) * step)
        outputs.append(activate(activation_name, x))
        grads.append(activation_grad(activation_name, x))
    total = sum(weights)
    weights = [w / total for w in weights]
    first = sum(w * f for w, f in zip(weights, outputs))
    second = sum(w * f * f for w, f in zip(weights, outputs))
    return {
        "activation": activation_name,
        "mean": first,
        "second_moment": second,
        "variance": second - first * first,
        "zero_output_fraction": sum(w for w, f in zip(weights, outputs) if f == 0.0),
        "zero_grad_fraction": sum(w for w, g in zip(weights, grads) if g == 0.0),
        "small_grad_fraction": sum(w for w, g in zip(weights, grads) if abs(g) < 0.01),
        "negative_grad_fraction": sum(w for w, g in zip(weights, grads) if g < 0.0),
        "min_grad": min(grads),
        "max_grad": max(grads),
    }


def gelu_approx_error(x_max: float = 6.0, step: float = 0.001) -> dict[str, object]:
    """정확한 GELU(erf)와 tanh 근사 GELU의 최대 절댓값 오차."""
    if x_max <= 0 or step <= 0:
        raise ValueError("x_max와 step은 0보다 커야 합니다")
    max_abs = 0.0
    x_at_max = 0.0
    square_sum = 0.0
    count = 0
    x = -x_max
    while x <= x_max + 1e-12:
        diff = activate("gelu", x) - activate("gelu_tanh", x)
        if abs(diff) > max_abs:
            max_abs = abs(diff)
            x_at_max = x
        square_sum += diff * diff
        count += 1
        x += step
    return {
        "max_abs_diff": max_abs,
        "x_at_max": x_at_max,
        "rms_diff": math.sqrt(square_sum / count),
        "range": [-x_max, x_max],
        "step": step,
    }


def run_activation_stats(activations: Sequence[str] = FFN_ACTIVATIONS) -> dict[str, object]:
    return {
        "description": "activation statistics under x ~ N(0,1) (midpoint integration) and GELU tanh-approx error",
        "gelu_approx_error": gelu_approx_error(),
        "normal_stats": [activation_normal_stats(name) for name in activations],
    }


def format_activation_table(stats: dict) -> str:
    err = stats["gelu_approx_error"]
    lines = [
        f"  GELU(exact) vs GELU(tanh 근사): 최대 오차 {err['max_abs_diff']:.6f} (x={err['x_at_max']:.3f}), "
        f"RMS 오차 {err['rms_diff']:.6f}",
        f"  {'activation':<10} | {'평균':>7} | {'2차 모멘트':>9} | {'분산':>7} | {'활성=0':>7} | "
        f"{'기울기=0':>7} | {'|기울기|<0.01':>11} | {'기울기<0':>7} | {'최소 기울기':>9}",
        "  " + "-" * 108,
    ]
    for row in stats["normal_stats"]:
        lines.append(
            f"  {row['activation']:<10} | {row['mean']:>7.4f} | {row['second_moment']:>9.4f} | "
            f"{row['variance']:>7.4f} | {row['zero_output_fraction']:>7.3f} | "
            f"{row['zero_grad_fraction']:>7.3f} | {row['small_grad_fraction']:>11.4f} | "
            f"{row['negative_grad_fraction']:>7.3f} | {row['min_grad']:>9.4f}"
        )
    return "\n".join(lines)


def run_ffn_layer_stats(
    activations: Sequence[str] = FFN_ACTIVATIONS,
    seeds: Sequence[int] = FFN_LAYER_SEEDS,
    d_model: int = FFN_D_MODEL,
    d_ff: int = FFN_D_FF,
    n_tokens: int = FFN_TOKENS,
) -> dict[str, object]:
    """FFN 한 층에 N(0,1) 입력을 넣고 은닉 활성값·역전파 기울기의 0 비율을 잰다."""
    rows: list[dict[str, object]] = []
    for activation in activations:
        hidden_zero: list[float] = []
        grad_zero: list[float] = []
        output_rms_values: list[float] = []
        dx_rms_values: list[float] = []
        for seed in seeds:
            ffn = FeedForward(d_model, d_ff, activation=activation, seed=seed)
            rng = random.Random(FFN_LAYER_DATA_SEED + seed)
            X = [[rng.gauss(0.0, 1.0) for _ in range(d_model)] for _ in range(n_tokens)]
            dOut = [[rng.gauss(0.0, 1.0) for _ in range(d_model)] for _ in range(n_tokens)]
            out = ffn.forward(X)
            hidden = ffn.last_hidden
            hidden_pre = ffn.last_hidden_pre
            if hidden is None or hidden_pre is None:
                raise RuntimeError("FFN의 은닉 활성값이 기록되지 않았습니다")
            dX = ffn.backward(dOut)
            hidden_zero.append(
                mean([1.0 if value == 0.0 else 0.0 for row in hidden for value in row])
            )
            grad_zero.append(
                mean(
                    [
                        1.0 if activation_grad(activation, value) == 0.0 else 0.0
                        for row in hidden_pre
                        for value in row
                    ]
                )
            )
            output_rms_values.append(rms(out))
            dx_rms_values.append(rms(dX))
        rows.append(
            {
                "activation": activation,
                "hidden_zero_fraction_mean": mean(hidden_zero),
                "grad_zero_fraction_mean": mean(grad_zero),
                "output_rms_mean": mean(output_rms_values),
                "dx_rms_mean": mean(dx_rms_values),
            }
        )
    return {
        "description": "zero fraction of hidden activations and their gradients in one FFN layer (8 -> 32 -> 8)",
        "problem": {
            "d_model": d_model,
            "d_ff": d_ff,
            "n_tokens": n_tokens,
            "seeds": list(seeds),
            "inputs": "X, dOut ~ N(0,1)",
        },
        "rows": rows,
    }


def format_ffn_layer_table(stats: dict) -> str:
    header = (
        f"  {'activation':<10} | {'은닉 활성=0 비율':>16} | {'은닉 기울기=0 비율':>18} | "
        f"{'출력 RMS':>8} | {'dX RMS':>7}"
    )
    lines = [header, "  " + "-" * (len(header) - 2)]
    for row in stats["rows"]:
        lines.append(
            f"  {row['activation']:<10} | {row['hidden_zero_fraction_mean']:>16.3f} | "
            f"{row['grad_zero_fraction_mean']:>18.3f} | {row['output_rms_mean']:>8.4f} | "
            f"{row['dx_rms_mean']:>7.4f}"
        )
    return "\n".join(lines)


# --- FFN 단독 회귀 학습 ----------------------------------------------------
def _regression_projection(d_model: int = FFN_D_MODEL, seed: int = REG_PROJ_SEED) -> Matrix:
    rng = random.Random(seed)
    scale = 1.0 / math.sqrt(d_model)
    return [[rng.gauss(0.0, 1.0) * scale for _ in range(d_model)] for _ in range(d_model)]


def _regression_target(X: Matrix, projection: Matrix) -> Matrix:
    """고정 랜덤 투영 Z = X A 뒤 tanh를 씌운 매끄러운 비선형 목표."""
    d_model = len(projection)
    d_out = len(projection[0])
    target: Matrix = []
    for row in X:
        z = [sum(row[t] * projection[t][j] for t in range(d_model)) for j in range(d_out)]
        target.append([math.tanh(value) for value in z])
    return target


def _random_tokens(rng: random.Random, n_tokens: int = N_TOKENS, d_model: int = FFN_D_MODEL) -> Matrix:
    return [[rng.gauss(0.0, 1.0) for _ in range(d_model)] for _ in range(n_tokens)]


def eval_ffn_mse(ffn: FeedForward, inputs: Sequence[Matrix], projection: Matrix) -> float:
    total = 0.0
    count = 0
    for X in inputs:
        out = ffn.forward(X)
        Y = _regression_target(X, projection)
        for pred_row, target_row in zip(out, Y):
            for a, b in zip(pred_row, target_row):
                total += (a - b) ** 2
                count += 1
    if count == 0:
        raise ValueError("평가할 입력이 비어 있습니다")
    return total / count


def train_ffn_regression(
    activation: str,
    seed: int,
    eval_inputs: Sequence[Matrix],
    projection: Matrix,
    steps: int = REG_STEPS,
    batch_size: int = REG_BATCH,
    learning_rate: float = REG_LR,
    eval_every: int = REG_EVAL_EVERY,
    d_model: int = FFN_D_MODEL,
    d_ff: int = FFN_D_FF,
) -> tuple[FeedForward, dict[str, object]]:
    if not isinstance(steps, int) or isinstance(steps, bool) or steps < 1:
        raise ValueError("steps는 1 이상의 정수여야 합니다")
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
        raise ValueError("batch_size는 1 이상의 정수여야 합니다")

    ffn = FeedForward(d_model, d_ff, activation=activation, seed=seed)
    optimizer = Adam(ffn, learning_rate=learning_rate, beta1=0.9, beta2=0.999, eps=1e-8)
    rng = random.Random(REG_DATA_SEED + seed)
    record_steps = [0]
    eval_mse = [eval_ffn_mse(ffn, eval_inputs, projection)]

    for step in range(1, steps + 1):
        accumulators = [_zeros_like(values) for values, _ in ffn.parameter_pairs()]
        for _ in range(batch_size):
            X = _random_tokens(rng, N_TOKENS, d_model)
            Y = _regression_target(X, projection)
            out = ffn.forward(X)
            dY = [
                [2.0 * (out[i][j] - Y[i][j]) / (batch_size * N_TOKENS * d_model) for j in range(d_model)]
                for i in range(N_TOKENS)
            ]
            ffn.backward(dY)
            for (_, grads), acc in zip(ffn.parameter_pairs(), accumulators):
                _add_inplace(acc, grads)
        for (_, grads), acc in zip(ffn.parameter_pairs(), accumulators):
            _assign_like(grads, acc)
        optimizer.step()
        if step % eval_every == 0 or step == steps:
            record_steps.append(step)
            eval_mse.append(eval_ffn_mse(ffn, eval_inputs, projection))

    # 학습 후 평가 입력에서 은닉 활성값이 정확히 0인 비율
    zero_fraction_values: list[float] = []
    for X in eval_inputs[:16]:
        ffn.forward(X)
        hidden = ffn.last_hidden
        if hidden is None:
            raise RuntimeError("FFN의 은닉 활성값이 기록되지 않았습니다")
        zero_fraction_values.append(mean([1.0 if value == 0.0 else 0.0 for row in hidden for value in row]))

    history = {
        "record_steps": record_steps,
        "eval_mse": eval_mse,
        "hidden_zero_fraction": mean(zero_fraction_values),
        "num_parameters": ffn.num_parameters(),
    }
    return ffn, history


def run_ffn_regression_experiment(
    activations: Sequence[str] = REG_ACTIVATIONS,
    seeds: Sequence[int] = REG_SEEDS,
    steps: int = REG_STEPS,
    batch_size: int = REG_BATCH,
    learning_rate: float = REG_LR,
    eval_inputs: Sequence[Matrix] | None = None,
    projection: Matrix | None = None,
) -> dict[str, object]:
    if projection is None:
        projection = _regression_projection()
    if eval_inputs is None:
        eval_rng = random.Random(REG_EVAL_SEED)
        eval_inputs = [_random_tokens(eval_rng) for _ in range(REG_EVAL_N)]
    baseline = mean(
        [value * value for X in eval_inputs for row in _regression_target(X, projection) for value in row]
    )

    rows: list[dict[str, object]] = []
    for activation in activations:
        runs: list[dict[str, object]] = []
        for seed in seeds:
            _, history = train_ffn_regression(
                activation,
                seed,
                eval_inputs,
                projection,
                steps=steps,
                batch_size=batch_size,
                learning_rate=learning_rate,
            )
            runs.append({"seed": seed, **history})
        record_steps = runs[0]["record_steps"]
        curve_mean = [mean([run["eval_mse"][i] for run in runs]) for i in range(len(record_steps))]
        curve_std = [std([run["eval_mse"][i] for run in runs]) for i in range(len(record_steps))]
        rows.append(
            {
                "activation": activation,
                "num_parameters": runs[0]["num_parameters"],
                "seeds": list(seeds),
                "record_steps": list(record_steps),
                "curve_eval_mse_mean": curve_mean,
                "curve_eval_mse_std": curve_std,
                "per_seed_curve": [run["eval_mse"] for run in runs],
                "final_eval_mse_mean": mean([run["eval_mse"][-1] for run in runs]),
                "final_eval_mse_std": std([run["eval_mse"][-1] for run in runs]),
                "per_seed_final": [run["eval_mse"][-1] for run in runs],
                "hidden_zero_fraction_mean": mean([run["hidden_zero_fraction"] for run in runs]),
            }
        )
    return {
        "description": "FFN-only regression training (8 -> 32 -> 8) with different activations",
        "problem": {
            "d_model": FFN_D_MODEL,
            "d_ff": FFN_D_FF,
            "n_tokens": N_TOKENS,
            "steps": steps,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "seeds": list(seeds),
            "eval_size": len(eval_inputs),
            "baseline_mse": baseline,
            "optimizer": "Adam(beta1=0.9, beta2=0.999, eps=1e-8)",
            "target": "Y = tanh(X A), A는 8x8 고정 랜덤 투영(scale 1/sqrt(8))",
        },
        "rows": rows,
    }


def format_ffn_regression_table(experiment: dict) -> str:
    problem = experiment["problem"]
    header = (
        f"  {'activation':<10} | {'최종 평가 MSE (시드 평균)':>22} | {'시드별':<22} | "
        f"{'학습 후 은닉 활성=0':>17}"
    )
    lines = [
        f"  기준선(목표 분산) MSE {problem['baseline_mse']:.4f}, {problem['steps']}스텝, "
        f"배치 {problem['batch_size']}, lr {problem['learning_rate']}, 평가 {problem['eval_size']}입력",
        header,
        "  " + "-" * (len(header) - 2),
    ]
    for row in experiment["rows"]:
        seeds_text = ", ".join(f"{v:.4f}" for v in row["per_seed_final"])
        lines.append(
            f"  {row['activation']:<10} | {row['final_eval_mse_mean']:>11.4f} ± {row['final_eval_mse_std']:<9.4f} | "
            f"{seeds_text:<22} | {row['hidden_zero_fraction_mean']:>17.3f}"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 저장
# ---------------------------------------------------------------------------
def _round(value: float, sig: int = 6) -> float | None:
    """유효숫자 sig자리로 반올림한다(작은 기울기 비율 1e-5도 0이 되지 않게)."""
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    if value == 0.0:
        return 0.0
    exponent = math.floor(math.log10(abs(value)))
    decimals = max(sig - 1 - exponent, 0)
    return round(value, min(decimals, 15))


def _clean(obj: object) -> object:
    """JSON에 넣을 수 있게 NaN/inf를 null로 바꾸고 실수를 유효숫자 6자리로 줄인다."""
    if isinstance(obj, dict):
        return {key: _clean(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [_clean(value) for value in obj]
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, int):
        return obj
    if isinstance(obj, float):
        return _round(obj)
    return obj


def save_results(
    residual_experiment: dict,
    norm_init_experiment: dict,
    norm_training_experiment: dict,
    activation_stats: dict,
    ffn_layer_stats: dict,
    ffn_regression_experiment: dict,
    path: str = RESULT_PATH,
) -> str:
    payload = {
        "residual_experiment": residual_experiment,
        "norm_init_experiment": norm_init_experiment,
        "norm_training_experiment": norm_training_experiment,
        "activation_stats": activation_stats,
        "ffn_layer_stats": ffn_layer_stats,
        "ffn_regression_experiment": ffn_regression_experiment,
    }
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(_clean(payload), fh, ensure_ascii=False, indent=2)
    return path


def main() -> None:
    print("[1] 잔차 연결과 깊이별 기울기 (Pre-LN, final_norm=False)")
    print(
        f"    depth {list(RESIDUAL_DEPTHS)}, 시드 {len(RESIDUAL_SEEDS)}개, d_model {D_MODEL}, "
        f"heads {NUM_HEADS}, d_ff {D_FF}, 토큰 {N_TOKENS}"
    )
    print()
    residual_experiment = run_residual_experiment()
    print(format_residual_table(residual_experiment))
    print()

    print("[2a] Pre-LN vs Post-LN — 초기화에서의 층별 기울기")
    print(
        f"    depth {list(NORM_DEPTHS)}, 시드 {len(NORM_SEEDS)}개, causal=True, residual=True"
    )
    print()
    norm_init_experiment = run_norm_init_experiment()
    print(format_norm_init_table(norm_init_experiment))
    print()

    print("[2b] 학습 비교 — 이중 조회 과제, depth 3 블록 스택")
    print()
    norm_training_experiment = run_norm_training_experiment()
    print(format_norm_training_table(norm_training_experiment))
    print()

    print("[3a] FFN 활성화 통계 (x ~ N(0,1))와 GELU tanh 근사 오차")
    print()
    activation_stats = run_activation_stats()
    print(format_activation_table(activation_stats))
    print()

    print("[3b] FFN 한 층(8 -> 32 -> 8)의 은닉 활성값·기울기 0 비율")
    print()
    ffn_layer_stats = run_ffn_layer_stats()
    print(format_ffn_layer_table(ffn_layer_stats))
    print()

    print("[3c] FFN 단독 회귀 학습 — ReLU vs GELU vs tanh")
    print()
    ffn_regression_experiment = run_ffn_regression_experiment()
    print(format_ffn_regression_table(ffn_regression_experiment))
    print()

    path = save_results(
        residual_experiment,
        norm_init_experiment,
        norm_training_experiment,
        activation_stats,
        ffn_layer_stats,
        ffn_regression_experiment,
    )
    print(f"결과 저장: {os.path.relpath(path, os.getcwd())}")


if __name__ == "__main__":
    main()
