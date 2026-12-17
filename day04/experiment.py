"""Day 04 실험 - BatchNorm vs LayerNorm, 그리고 Inverted Dropout.

실험은 세 부분이다.

[1] 정규화 방식 × 피처 스케일 (NoNorm / BatchNorm / LayerNorm)
    같은 목표 함수를 세 가지 입력 스케일로 학습한다.
      - 균일: 모든 특징 ×1 (대조군)
      - 피처별 불균형: 앞 3개 특징 ×10, 나머지 ×1
      - 샘플별 차이: 샘플마다 모든 특징에 ×0.1~×10 (로그 균등)
    정규화 층을 첫 Linear 뒤에 두고, 수렴 속도·최종 추론 손실·학습/추론 모드
    예측 격차를 잰다. BatchNorm은 추론 모드에서 running 통계를 쓰므로 학습
    모드와 출력이 다를 수 있고, LayerNorm은 두 모드가 같다.

[2] 배치 크기 (BatchNorm vs LayerNorm)
    균일 스케일 데이터에서 배치 크기만 1, 4, 8, 16, 32, 64로 바꾼다.
    BatchNorm의 배치 통계는 배치가 작을수록 시끄럽고, 배치가 1이면 분산이 0이라
    정규화가 정보를 지운다. LayerNorm은 배치를 보지 않으므로 같은 문제가 없다.
    배치 평균의 흔들림이 이론값 sigma/sqrt(B)를 따르는지도 함께 잰다.

[3] 드롭아웃 (Inverted vs Classic)
    (a) 기댓값 보존: 같은 입력을 수만 번 통과시켜 학습 모드 출력의 평균이
        입력과 같은지(inverted) 또는 (1-p)배인지(classic) 확인한다.
    (b) 과적합 억제: 작은 학습셋(64개)에 잡음이 큰 비선형 목표를 학습시켜
        p에 따른 학습/평가 손실과 그 격차를 잰다.

실행:
    python3 day04/experiment.py
"""

from __future__ import annotations

import json
import math
import os
import random
from typing import Sequence

try:  # 패키지로 import 될 때
    from . import dropout as dr
    from .mlp import MLP, prediction_gap, train_regression
except ImportError:  # 스크립트로 단독 실행될 때
    import dropout as dr  # type: ignore[no-redef]
    from mlp import MLP, prediction_gap, train_regression  # type: ignore[no-redef]

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULT_DIR = os.path.join(BASE_DIR, "results")
RESULT_PATH = os.path.join(RESULT_DIR, "day04_results.json")

IN_DIM = 6
HIDDEN = 8
TRAIN_N = 256
TEST_N = 256
NOISE_STD = 0.5
TARGET_SEED = 2026

# [1] 정규화 × 스케일
NORM_METHODS = (("none", "NoNorm"), ("batch", "BatchNorm"), ("layer", "LayerNorm"))
NORM_SETTINGS = (
    ("uniform", "균일 (모두 ×1)", {"kind": "feature", "scale": [1.0] * IN_DIM}),
    ("feature", "피처별 불균형 (앞 3개 ×10)", {"kind": "feature", "scale": [10.0, 10.0, 10.0, 1.0, 1.0, 1.0]}),
    ("sample", "샘플별 차이 (×0.1~×10)", {"kind": "sample", "low": 0.1, "high": 10.0}),
)
NORM_STEPS = 400
NORM_LR = 0.05
NORM_BATCH = 32
NORM_EVAL_EVERY = 20
NORM_SEEDS = (0, 1, 2)

# [2] 배치 크기
BATCH_SIZES = (1, 4, 8, 16, 32, 64)
BATCH_METHODS = (("batch", "BatchNorm"), ("layer", "LayerNorm"))
BATCH_STEPS = 300
BATCH_LR = 0.05
BATCH_SEEDS = (0, 1)

# [3] 드롭아웃
DROPOUT_INPUT = [1.0, -2.0, 0.5, 3.0, -0.25, 1.5]
DROPOUT_P_VALUES = (0.1, 0.3, 0.5, 0.8)
DROPOUT_TRIALS = 40000
OVERFIT_TRAIN_N = 64
OVERFIT_TEST_N = 512
OVERFIT_HIDDEN = 16
OVERFIT_NOISE = 0.8
OVERFIT_STEPS = 800
OVERFIT_LR = 0.05
OVERFIT_BATCH = 16
OVERFIT_P_VALUES = (0.0, 0.1, 0.3, 0.5, 0.7)
OVERFIT_SEEDS = (0, 1, 2)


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
    return math.sqrt(sum((v - mu) ** 2 for v in values) / len(values))


def variance(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("분산을 낼 값이 비어 있습니다")
    mu = mean(values)
    return sum((v - mu) ** 2 for v in values) / len(values)


def skill_score(loss: float, baseline: float) -> float:
    """기준선(목표값 분산) 대비 설명한 비율: 1 - loss/baseline."""
    if baseline <= 0:
        raise ValueError("baseline은 0보다 커야 합니다")
    return 1.0 - loss / baseline


# ---------------------------------------------------------------------------
# 데이터
# ---------------------------------------------------------------------------
def true_weights(in_dim: int = IN_DIM, seed: int = TARGET_SEED) -> list[float]:
    """모든 데이터셋이 함께 쓰는 목표 함수의 계수(고정)."""
    rng = random.Random(seed)
    return [rng.uniform(-1.0, 1.0) for _ in range(in_dim)]


def make_feature_scaled_data(
    n: int,
    scale: Sequence[float] | None = None,
    seed: int = 0,
    noise: float = NOISE_STD,
) -> tuple[list[list[float]], list[float]]:
    """특징마다 다른 배율을 곱한 입력으로 선형 목표를 만든다.

    목표값은 배율을 곱하기 전의 표준화된 값(z)으로 계산하므로, 모델은 큰 배율이
    걸린 특징에 아주 작은 가중치를 주어야 같은 함수를 맞힐 수 있다.
    """
    scale = list(scale or [1.0] * IN_DIM)
    if len(scale) != IN_DIM:
        raise ValueError(f"scale의 길이가 {IN_DIM}이어야 합니다")
    rng = random.Random(seed)
    weights = true_weights()
    X: list[list[float]] = []
    y: list[float] = []
    for _ in range(n):
        z = [rng.gauss(0.0, 1.0) for _ in range(IN_DIM)]
        X.append([z[i] * scale[i] for i in range(IN_DIM)])
        y.append(sum(w * value for w, value in zip(weights, z)) + noise * rng.gauss(0.0, 1.0))
    return X, y


def make_sample_scaled_data(
    n: int,
    low: float = 0.1,
    high: float = 10.0,
    seed: int = 0,
    noise: float = NOISE_STD,
) -> tuple[list[list[float]], list[float]]:
    """샘플마다 모든 특징에 같은 배율(로그 균등 low~high)을 곱한 입력."""
    if not (0 < low <= high):
        raise ValueError("0 < low <= high 여야 합니다")
    rng = random.Random(seed)
    weights = true_weights()
    log_low, log_high = math.log(low), math.log(high)
    X: list[list[float]] = []
    y: list[float] = []
    for _ in range(n):
        z = [rng.gauss(0.0, 1.0) for _ in range(IN_DIM)]
        factor = math.exp(rng.uniform(log_low, log_high))
        X.append([value * factor for value in z])
        y.append(sum(w * value for w, value in zip(weights, z)) + noise * rng.gauss(0.0, 1.0))
    return X, y


def make_nonlinear_data(
    n: int,
    seed: int = 0,
    noise: float = OVERFIT_NOISE,
) -> tuple[list[list[float]], list[float]]:
    """tanh·sin·곱셈 항이 섞인 비선형 목표. 작은 학습셋에서 외우기 쉬운 문제."""
    rng = random.Random(seed)
    weights = true_weights()
    X: list[list[float]] = []
    y: list[float] = []
    for _ in range(n):
        z = [rng.gauss(0.0, 1.0) for _ in range(IN_DIM)]
        base = 0.8 * sum(w * value for w, value in zip(weights, z))
        base += 1.5 * math.tanh(z[0]) * math.sin(z[1]) + 0.6 * z[2] * z[3]
        X.append(list(z))
        y.append(base + noise * rng.gauss(0.0, 1.0))
    return X, y


def build_setting_data(setting: dict, n: int, seed: int) -> tuple[list[list[float]], list[float]]:
    if setting["kind"] == "feature":
        return make_feature_scaled_data(n, scale=setting["scale"], seed=seed)
    if setting["kind"] == "sample":
        return make_sample_scaled_data(n, low=setting["low"], high=setting["high"], seed=seed)
    raise ValueError(f"알 수 없는 데이터 종류: {setting['kind']!r}")


# ---------------------------------------------------------------------------
# [1] 정규화 방식 × 피처 스케일
# ---------------------------------------------------------------------------
def run_one_norm(
    norm: str,
    X_train: Sequence[Sequence[float]],
    y_train: Sequence[float],
    X_test: Sequence[Sequence[float]],
    y_test: Sequence[float],
    seed: int,
) -> dict[str, object]:
    model = MLP(IN_DIM, hidden=HIDDEN, norm=norm, seed=seed)
    log = train_regression(
        model,
        X_train,
        y_train,
        steps=NORM_STEPS,
        learning_rate=NORM_LR,
        batch_size=NORM_BATCH,
        seed=seed + 1,
        eval_every=NORM_EVAL_EVERY,
        X_eval=X_test,
        y_eval=y_test,
    )
    return {
        "seed": seed,
        "first_step_grad_norm": log.first_step_gradient_norm,
        "train_loss": model.loss(X_train, y_train),
        "test_loss": model.loss(X_test, y_test),
        "prediction_gap": prediction_gap(model, X_test),
        "record_steps": list(log.record_steps),
        "curve_train_loss": list(log.train_losses),
        "curve_test_loss": list(log.eval_losses),
    }


def run_norm_experiment(seeds: Sequence[int] = NORM_SEEDS) -> dict[str, object]:
    settings_out: list[dict[str, object]] = []
    for key, label, setting in NORM_SETTINGS:
        X_train, y_train = build_setting_data(setting, TRAIN_N, seed=11)
        X_test, y_test = build_setting_data(setting, TEST_N, seed=99)
        baseline = variance(y_test)
        methods_out: list[dict[str, object]] = []
        for norm, name in NORM_METHODS:
            runs = [run_one_norm(norm, X_train, y_train, X_test, y_test, seed) for seed in seeds]
            steps = runs[0]["record_steps"]
            curve_train = [mean([run["curve_train_loss"][i] for run in runs]) for i in range(len(steps))]
            curve_test = [mean([run["curve_test_loss"][i] for run in runs]) for i in range(len(steps))]
            methods_out.append(
                {
                    "norm": norm,
                    "name": name,
                    "test_loss_mean": mean([run["test_loss"] for run in runs]),
                    "test_loss_std": std([run["test_loss"] for run in runs]),
                    "train_loss_mean": mean([run["train_loss"] for run in runs]),
                    "grad_norm_mean": mean([run["first_step_grad_norm"] for run in runs]),
                    "prediction_gap_mean": mean([run["prediction_gap"] for run in runs]),
                    "skill_mean": mean([skill_score(run["test_loss"], baseline) for run in runs]),
                    "record_steps": list(steps),
                    "curve_train_loss": curve_train,
                    "curve_test_loss": curve_test,
                }
            )
        settings_out.append(
            {
                "key": key,
                "label": label,
                "setting": setting,
                "baseline_variance": baseline,
                "noise_floor": NOISE_STD**2,
                "methods": methods_out,
            }
        )
    return {
        "description": "normalization x input scale, MLP(6-8-1, tanh), mini-batch SGD",
        "problem": {
            "in_dim": IN_DIM,
            "hidden": HIDDEN,
            "train_size": TRAIN_N,
            "test_size": TEST_N,
            "noise_std": NOISE_STD,
            "target_weights": true_weights(),
            "steps": NORM_STEPS,
            "learning_rate": NORM_LR,
            "batch_size": NORM_BATCH,
            "seeds": list(seeds),
        },
        "settings": settings_out,
    }


def format_norm_table(experiment: dict) -> str:
    lines = []
    for setting in experiment["settings"]:
        lines.append(
            f"[{setting['key']}] {setting['label']}  "
            f"(기준선 분산 {setting['baseline_variance']:.3f}, 잡음 바닥 {setting['noise_floor']:.3f})"
        )
        header = (
            f"  {'method':<10} | {'test loss':>17} | {'train loss':>10} | "
            f"{'설명률':>7} | {'grad norm':>9} | {'mode gap':>8}"
        )
        lines.append(header)
        lines.append("  " + "-" * (len(header) - 2))
        for method in setting["methods"]:
            lines.append(
                f"  {method['name']:<10} | "
                f"{method['test_loss_mean']:>8.3f} ± {method['test_loss_std']:<6.3f} | "
                f"{method['train_loss_mean']:>10.3f} | "
                f"{method['skill_mean'] * 100:>6.1f}% | "
                f"{method['grad_norm_mean']:>9.2f} | "
                f"{method['prediction_gap_mean']:>8.4f}"
            )
        lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# [2] 배치 크기
# ---------------------------------------------------------------------------
def hidden_batch_mean_noise(
    model: MLP,
    X: Sequence[Sequence[float]],
    batch_size: int,
) -> tuple[float, float]:
    """은닉층(pre-activation)의 배치 평균이 배치마다 얼마나 흔들리는지.

    측정값: 배치 평균들의 표준편차를 특징별로 내고 평균
    이론값: 특징별 표준편차 / sqrt(B)
    """
    hidden = model.layers[0].forward([list(row) for row in X], training=True)
    n = len(hidden)
    width = len(hidden[0])
    size = max(1, min(batch_size, n))
    batch_means: list[list[float]] = []
    for start in range(0, n, size):
        chunk = hidden[start : start + size]
        batch_means.append([sum(row[i] for row in chunk) / len(chunk) for i in range(width)])
    if len(batch_means) < 2:
        return float("nan"), float("nan")
    measured = mean([std([row[i] for row in batch_means]) for i in range(width)])
    feature_std = mean([std([row[i] for row in hidden]) for i in range(width)])
    return measured, feature_std / math.sqrt(size)


def run_batch_experiment(seeds: Sequence[int] = BATCH_SEEDS) -> dict[str, object]:
    X_train, y_train = make_feature_scaled_data(TRAIN_N, seed=11)
    X_test, y_test = make_feature_scaled_data(TEST_N, seed=99)
    rows: list[dict[str, object]] = []
    for norm, name in BATCH_METHODS:
        for batch_size in BATCH_SIZES:
            runs = []
            for seed in seeds:
                model = MLP(IN_DIM, hidden=HIDDEN, norm=norm, seed=seed)
                log = train_regression(
                    model,
                    X_train,
                    y_train,
                    steps=BATCH_STEPS,
                    learning_rate=BATCH_LR,
                    batch_size=batch_size,
                    seed=seed + 1,
                    eval_every=BATCH_STEPS,
                    X_eval=X_test,
                    y_eval=y_test,
                )
                noise_measured, noise_theory = hidden_batch_mean_noise(model, X_train, batch_size)
                runs.append(
                    {
                        "test_loss": log.eval_losses[-1],
                        "train_loss": model.loss(X_train, y_train),
                        "prediction_gap": prediction_gap(model, X_test),
                        "batch_mean_noise": noise_measured,
                        "batch_mean_noise_theory": noise_theory,
                        "grad_norm": log.first_step_gradient_norm,
                    }
                )
            rows.append(
                {
                    "norm": norm,
                    "name": name,
                    "batch_size": batch_size,
                    "test_loss": mean([run["test_loss"] for run in runs]),
                    "test_loss_std": std([run["test_loss"] for run in runs]),
                    "train_loss": mean([run["train_loss"] for run in runs]),
                    "prediction_gap": mean([run["prediction_gap"] for run in runs]),
                    "batch_mean_noise": mean([run["batch_mean_noise"] for run in runs]),
                    "batch_mean_noise_theory": mean([run["batch_mean_noise_theory"] for run in runs]),
                }
            )
    return {
        "description": "batch size sweep, BatchNorm vs LayerNorm, uniform-scale data",
        "problem": {
            "in_dim": IN_DIM,
            "hidden": HIDDEN,
            "train_size": TRAIN_N,
            "test_size": TEST_N,
            "steps": BATCH_STEPS,
            "learning_rate": BATCH_LR,
            "seeds": list(seeds),
            "baseline_variance": variance(y_test),
        },
        "rows": rows,
    }


def format_batch_table(experiment: dict) -> str:
    header = (
        f"{'method':<10} | {'batch':>5} | {'test loss':>15} | {'train loss':>10} | "
        f"{'mode gap':>8} | {'배치평균 흔들림':>14} | {'이론 σ/√B':>9}"
    )
    lines = [header, "-" * len(header)]
    for row in experiment["rows"]:
        lines.append(
            f"{row['name']:<10} | {row['batch_size']:>5} | "
            f"{row['test_loss']:>7.3f} ± {row['test_loss_std']:<5.3f} | "
            f"{row['train_loss']:>10.3f} | {row['prediction_gap']:>8.4f} | "
            f"{row['batch_mean_noise']:>14.4f} | {row['batch_mean_noise_theory']:>9.4f}"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# [3] 드롭아웃
# ---------------------------------------------------------------------------
def run_dropout_expectation(
    trials: int = DROPOUT_TRIALS,
    input_vector: Sequence[float] = tuple(DROPOUT_INPUT),
) -> dict[str, object]:
    """같은 입력을 trials번 통과시켜 학습 모드 출력의 평균·분산을 잰다."""
    rows: list[dict[str, object]] = []
    batch = [list(input_vector) for _ in range(trials)]
    for p in DROPOUT_P_VALUES:
        for inverted in (True, False):
            layer = dr.Dropout(p, seed=int(p * 1000) + (0 if inverted else 7), inverted=inverted)
            out = layer.forward(batch, training=True)
            width = len(input_vector)
            measured_mean = [mean([row[i] for row in out]) for i in range(width)]
            measured_var = [variance([row[i] for row in out]) for i in range(width)]
            mean_ratio = mean(
                [measured_mean[i] / input_vector[i] for i in range(width)]
            )
            var_theory = [
                input_vector[i] ** 2 * (p / (1 - p) if inverted else p * (1 - p))
                for i in range(width)
            ]
            var_ratio = mean(
                [measured_var[i] / var_theory[i] for i in range(width) if var_theory[i] > 0]
            )
            rows.append(
                {
                    "p": p,
                    "inverted": inverted,
                    "label": "Inverted" if inverted else "Classic",
                    "mean_ratio": mean_ratio,
                    "mean_ratio_theory": 1.0 if inverted else 1.0 - p,
                    "var_ratio": var_ratio,
                    "eval_scale": layer.eval_scale,
                    "measured_mean": measured_mean,
                    "measured_var": measured_var,
                    "var_theory": var_theory,
                }
            )
    return {
        "description": "dropout expectation preservation on one fixed input",
        "input": list(input_vector),
        "trials": trials,
        "rows": rows,
    }


def run_dropout_overfit(seeds: Sequence[int] = OVERFIT_SEEDS) -> dict[str, object]:
    X_train, y_train = make_nonlinear_data(OVERFIT_TRAIN_N, seed=5)
    X_test, y_test = make_nonlinear_data(OVERFIT_TEST_N, seed=77)
    rows: list[dict[str, object]] = []
    for p in OVERFIT_P_VALUES:
        runs = []
        for seed in seeds:
            model = MLP(IN_DIM, hidden=OVERFIT_HIDDEN, norm="none", dropout=p, seed=seed)
            log = train_regression(
                model,
                X_train,
                y_train,
                steps=OVERFIT_STEPS,
                learning_rate=OVERFIT_LR,
                batch_size=OVERFIT_BATCH,
                seed=seed + 1,
                eval_every=OVERFIT_STEPS,
                X_eval=X_test,
                y_eval=y_test,
            )
            train_loss = model.loss(X_train, y_train)
            test_loss = log.eval_losses[-1]
            runs.append(
                {
                    "train_loss": train_loss,
                    "test_loss": test_loss,
                    "gap": test_loss - train_loss,
                }
            )
        rows.append(
            {
                "p": p,
                "train_loss": mean([run["train_loss"] for run in runs]),
                "train_loss_std": std([run["train_loss"] for run in runs]),
                "test_loss": mean([run["test_loss"] for run in runs]),
                "test_loss_std": std([run["test_loss"] for run in runs]),
                "gap": mean([run["gap"] for run in runs]),
            }
        )
    return {
        "description": "dropout overfitting test on a small noisy nonlinear dataset",
        "problem": {
            "in_dim": IN_DIM,
            "hidden": OVERFIT_HIDDEN,
            "train_size": OVERFIT_TRAIN_N,
            "test_size": OVERFIT_TEST_N,
            "noise_std": OVERFIT_NOISE,
            "steps": OVERFIT_STEPS,
            "learning_rate": OVERFIT_LR,
            "batch_size": OVERFIT_BATCH,
            "seeds": list(seeds),
            "norm": "none",
            "test_baseline_variance": variance(y_test),
        },
        "rows": rows,
    }


def format_dropout_tables(expectation: dict, overfit: dict) -> str:
    lines = ["[3a] 기댓값 보존 (입력 " + str(expectation["input"]) + f", {expectation['trials']}회)"]
    header = f"  {'p':>4} | {'방식':<9} | {'평균/입력':>9} | {'이론':>6} | {'분산/이론':>9} | {'추론 배율':>8}"
    lines.append(header)
    lines.append("  " + "-" * (len(header) - 2))
    for row in expectation["rows"]:
        lines.append(
            f"  {row['p']:>4.1f} | {row['label']:<9} | {row['mean_ratio']:>9.4f} | "
            f"{row['mean_ratio_theory']:>6.3f} | {row['var_ratio']:>9.3f} | {row['eval_scale']:>8.3f}"
        )
    lines.append("")

    problem = overfit["problem"]
    lines.append(
        f"[3b] 과적합 억제 (학습 {problem['train_size']}개 / 평가 {problem['test_size']}개, "
        f"잡음 σ={problem['noise_std']}, {problem['steps']}스텝, "
        f"기준선 분산 {problem['test_baseline_variance']:.3f})"
    )
    header = f"  {'p':>4} | {'train loss':>15} | {'test loss':>15} | {'격차(test-train)':>16}"
    lines.append(header)
    lines.append("  " + "-" * (len(header) - 2))
    for row in overfit["rows"]:
        lines.append(
            f"  {row['p']:>4.1f} | {row['train_loss']:>7.3f} ± {row['train_loss_std']:<5.3f} | "
            f"{row['test_loss']:>7.3f} ± {row['test_loss_std']:<5.3f} | {row['gap']:>16.3f}"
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
    norm_experiment: dict,
    batch_experiment: dict,
    dropout_experiment: dict,
    path: str = RESULT_PATH,
) -> str:
    payload = {
        "norm_experiment": norm_experiment,
        "batch_size_experiment": batch_experiment,
        "dropout_experiment": dropout_experiment,
    }
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(_clean(payload), fh, ensure_ascii=False, indent=2)
    return path


def main() -> None:
    print("[1] 정규화 방식 × 피처 스케일 (NoNorm / BatchNorm / LayerNorm)")
    print(
        f"    MLP 6-8-1(tanh), 학습 {TRAIN_N}개 / 평가 {TEST_N}개, 잡음 σ={NOISE_STD}, "
        f"{NORM_STEPS}스텝, lr={NORM_LR}, 배치 {NORM_BATCH}, 시드 {list(NORM_SEEDS)}"
    )
    print("    'mode gap' = 같은 데이터에서 학습 모드 예측과 추론 모드 예측의 평균 차이")
    print()
    norm_experiment = run_norm_experiment()
    print(format_norm_table(norm_experiment))

    print("[2] 배치 크기 (균일 스케일 데이터, 300스텝 고정)")
    print("    '배치평균 흔들림' = 은닉 pre-activation의 배치 평균 표준편차(특징 평균)")
    print()
    batch_experiment = run_batch_experiment()
    print(format_batch_table(batch_experiment))
    print()

    print("[3] 드롭아웃 (Inverted vs Classic)")
    overfit = run_dropout_overfit()
    expectation = run_dropout_expectation()
    print(format_dropout_tables(expectation, overfit))
    print()

    dropout_experiment = {"expectation": expectation, "overfit": overfit}
    path = save_results(norm_experiment, batch_experiment, dropout_experiment)
    print(f"결과 저장: {os.path.relpath(path, os.getcwd())}")


if __name__ == "__main__":
    main()
