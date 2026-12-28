"""Day 15 실험 — LoRA: 병합 등가성 · 목표 랭크 적합 · 파인튜닝(망각·스펙트럼) · 파라미터/메모리 산술.

[1] 병합 등가성과 초기화 (`merge_equivalence`)
    - B=0 초기화에서 ΔW=0 → 어댑터 모델과 기저 모델이 정확히 같다.
    - A·B를 채운 뒤 (a) 어댑터 경로 y = xWᵀ + (α/r)(xAᵀ)Bᵀ 와
      (b) 병합 가중치 W_eff = W + (α/r)BA 로 계산한 y = xW_effᵀ 가 같은지 확인.
    - merge()/unmerge(), W 불변, 병합 상태 역전파 오류 확인.
    - 수치 미분으로 A·B·X 기울기 확인, LoRA 모드에서 W·b 기울기 0 확인.
    - 첫 스텝: B=0이라 ∂L/∂A = 0, ∂L/∂B ≠ 0 (첫 스텝에서 B만 움직인다).
    - 스케일 (α/r) 선형성과 A→3A, B→B/3 불변성.

[2] 목표 랭크 적합 (`target_rank_fit`)
    - 16×16 선형층의 기저 W0 에 목표 업데이트 ΔW를 더한 W* = W0 + ΔW를 목표로
      LoRA rank r ∈ {1,2,3,4,6,8} 로 학습(x ~ N(0,I) 새 표본, Adam).
    - 목표 ΔW 두 종류: 완전 저랭크(rank 3, 특이값 모두 1) / 무작위 full-rank(가우시안, 같은 노름 1).
    - 비교: 최종 평가 MSE, 가중치 상대 오차 ||W_eff − W*||_F / ||ΔW||_F,
      그리고 Eckart–Young 이론 하한(최적 rank-r 근사의 오차 √(Σ_{i>r} σ_i² / Σσ_i²)).
    - 전체 파인튜닝(W,b 학습) 기준선.

[3] 파인튜닝: 과제 A 사전학습 → 과제 B 적응 (`finetune`)
    - 16 → 32(tanh) → 6 MLP. 과제 A 교사로 기저 학생을 학습.
    - 과제 B 교사 = 기저 학생의 가중치에 저랭크(rank 2, 노름 50%) 섭동을 더한 것.
    - 적응 설정: frozen(적응 없음) / full / LoRA both r=1,2,4 / LoRA layer1만 r=2 / LoRA layer2만 r=2.
    - 지표: 과제 B 평가 MSE, 과제 A 평가 MSE 변화(=망각), 학습 파라미터 수, 학습 곡선.

[4] 스펙트럼 (`spectrum` — `finetune` 결과에 포함)
    - 과제 B에 적응한 전체 파인튜닝의 ΔW1(32×16), ΔW2(6×32)의 특이값 분포와
      상위 k 특이값 에너지 비율. 같은 모양·같은 노름의 무작위 행렬(대조군)과 비교.

[5] 파라미터 · 메모리 · 추론 산술 (`efficiency`)
    - 4096×4096 선형층의 rank별 LoRA 파라미터 비율.
    - GPT-2 small(124.4M) / 7B급 Llama(6.74B) 규격의 전체 파인튜닝 vs LoRA 파라미터·Adam 상태 메모리.
    - 병합 전 어댑터의 토큰당 추가 곱셈 수 vs 병합 후 0.

실행:
    python3 day15/experiment.py
"""

from __future__ import annotations

import json
import math
import os
import random
import statistics
import sys
import time
from typing import Callable, Sequence

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:  # 스크립트로 단독 실행될 때 day05/day15를 찾기 위해
    sys.path.insert(0, _ROOT)

try:  # 패키지로 import 될 때
    from . import lora as lr
except ImportError:  # 폴더 안에서 단독 실행될 때
    import lora as lr  # type: ignore[no-redef]

from day05.experiment import Adam  # type: ignore[import-not-found]  # Day 05의 Adam을 그대로 재사용

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULT_DIR = os.path.join(BASE_DIR, "results")
RESULT_PATH = os.path.join(RESULT_DIR, "day15_results.json")

# ---------------------------------------------------------------------------
# 실험 설정
# ---------------------------------------------------------------------------
# [1] 병합 등가성
MERGE_IN = 24
MERGE_OUT = 16
MERGE_RANK = 4
MERGE_ALPHA = 8.0
MERGE_BATCH = 6
MERGE_SEED = 2026
GRAD_CHECK_EPS = 1e-6

# [2] 목표 랭크 적합
FIT_DIM = 16
FIT_TARGET_RANK = 3
FIT_RANKS_LOWRANK = (1, 2, 3, 4, 6, 8)
FIT_RANKS_FULL = (1, 2, 4, 8)
FIT_BATCH = 12
FIT_STEPS = 160
FIT_LR = 0.02
FIT_SEEDS = (0, 1)
FIT_EVAL_SAMPLES = 256
FIT_TARGET_NORM = 1.0
FIT_BASE_SEED = 2026

# [3] 파인튜닝
FT_IN = 16
FT_HIDDEN = 32
FT_OUT = 6
FT_PRETRAIN_STEPS = 300
FT_ADAPT_STEPS = 240
FT_BATCH = 10
FT_LR = 0.01
FT_SEEDS = (0, 1, 2)
FT_TRAIN_SAMPLES = 512
FT_TEST_SAMPLES = 256
FT_CURVE_SAMPLES = 128
FT_CURVE_EVERY = 60
FT_NOISE = 0.05
FT_SHIFT_RANK = 2
FT_SHIFT_SCALE = 0.5

FT_CONFIGS = (
    ("frozen", {"layer1": "frozen", "layer2": "frozen"}),
    ("full", {"layer1": "full", "layer2": "full"}),
    ("lora_both_r1", {"layer1": "lora", "layer2": "lora", "rank1": 1, "rank2": 1}),
    ("lora_both_r2", {"layer1": "lora", "layer2": "lora", "rank1": 2, "rank2": 2}),
    ("lora_both_r4", {"layer1": "lora", "layer2": "lora", "rank1": 4, "rank2": 4}),
    ("lora_layer1_r2", {"layer1": "lora", "layer2": "frozen", "rank1": 2, "rank2": 2}),
    ("lora_layer2_r2", {"layer1": "frozen", "layer2": "lora", "rank1": 2, "rank2": 2}),
)

# [5] 산술
EFF_LAYER_DIM = 4096
EFF_RANKS = (1, 2, 4, 8, 16, 32, 64, 128)
EFF_ADAM_STATE_BYTES = 8       # Adam m, v 각 fp32 (4 B)
EFF_TRAINABLE_BYTES = 16       # fp32 파라미터 + 기울기 + Adam m + v
EFF_BASE_FROZEN_BYTES = 2      # LoRA에서 동결 기저 가중치(fp16)
ARCHITECTURES = (
    {
        "key": "gpt2_small",
        "name": "GPT-2 small 규격 (d=768, 12층, d_ff=3072, 어휘 50257, 위치 1024, 가중치 공유)",
        "d_model": 768,
        "n_layers": 12,
        "d_ff": 3072,
        "vocab": 50257,
        "max_pos": 1024,
        "ffn_mats": 2,
        "tied": True,
        "bias": True,
    },
    {
        "key": "llama_7b",
        "name": "7B급 Llama 규격 (d=4096, 32층, d_ff=11008, 어휘 32000, SwiGLU 3행렬, bias 없음, head 별도)",
        "d_model": 4096,
        "n_layers": 32,
        "d_ff": 11008,
        "vocab": 32000,
        "max_pos": 0,
        "ffn_mats": 3,
        "tied": False,
        "bias": False,
    },
)


# ---------------------------------------------------------------------------
# 도우미
# ---------------------------------------------------------------------------
def _round(value: float, sig: int = 6) -> float:
    if value == 0:
        return 0.0
    if math.isnan(value) or math.isinf(value):
        return float(value)
    return float(f"{value:.{sig}g}")


def _clean(obj: object) -> object:
    if isinstance(obj, dict):
        return {str(key): _clean(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(value) for value in obj]
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return obj
    if isinstance(obj, int):
        return obj
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        if obj == 0.0:
            return 0.0
        return _round(obj)
    return obj


def save_results(data: dict, path: str = RESULT_PATH) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(_clean(data), handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    return path


def load_results(path: str = RESULT_PATH) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def mean(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("mean: 비어 있는 수열입니다")
    return sum(values) / len(values)


def std(values: Sequence[float]) -> float:
    """모집단 표준편차(ddof=0)."""
    if not values:
        raise ValueError("std: 비어 있는 수열입니다")
    mu = mean(values)
    return math.sqrt(sum((value - mu) ** 2 for value in values) / len(values))


def randn_matrix(rows: int, cols: int, rng: random.Random, scale: float = 1.0) -> list[list[float]]:
    return [[rng.gauss(0.0, 1.0) * scale for _ in range(cols)] for _ in range(rows)]


def _matmul_nt(x: Sequence[Sequence[float]], w: Sequence[Sequence[float]]) -> list[list[float]]:
    """x (n×in) @ wᵀ (in×out)."""
    return [[sum(a * b for a, b in zip(row, wj)) for wj in w] for row in x]


def _mse(pred: Sequence[Sequence[float]], target: Sequence[Sequence[float]]) -> float:
    total = 0.0
    count = 0
    for i in range(len(pred)):
        for j in range(len(pred[0])):
            diff = pred[i][j] - target[i][j]
            total += diff * diff
            count += 1
    return total / count


def _sample_batch(
    xs: Sequence[list[float]], ys: Sequence[list[float]], batch: int, rng: random.Random
) -> tuple[list[list[float]], list[list[float]]]:
    idx = [rng.randrange(len(xs)) for _ in range(batch)]
    return [xs[i] for i in idx], [ys[i] for i in idx]


def _ridge_noise_shapes_check(layer: "lr.LoRALinear") -> None:  # pragma: no cover - 타입 도우미
    pass


# ---------------------------------------------------------------------------
# [1] 병합 등가성 · 초기화 · 기울기 검사
# ---------------------------------------------------------------------------
def _randomize_adapter(layer: "lr.LoRALinear", rng: random.Random, scale: float = 0.4) -> None:
    assert layer.A is not None and layer.B is not None
    for i in range(len(layer.A)):
        for j in range(len(layer.A[0])):
            layer.A[i][j] = rng.gauss(0.0, scale)
    for i in range(len(layer.B)):
        for j in range(len(layer.B[0])):
            layer.B[i][j] = rng.gauss(0.0, scale)


def merge_equivalence_experiment(
    in_features: int = MERGE_IN,
    out_features: int = MERGE_OUT,
    rank: int = MERGE_RANK,
    alpha: float = MERGE_ALPHA,
    batch: int = MERGE_BATCH,
    seed: int = MERGE_SEED,
    eps: float = GRAD_CHECK_EPS,
) -> dict[str, object]:
    rng = random.Random(seed)
    layer = lr.LoRALinear(in_features, out_features, rank=rank, alpha=alpha, seed=seed)
    x = randn_matrix(batch, in_features, rng)

    # (a) B=0 초기화: ΔW = 0, 어댑터 경로 = 병합 경로 = 기저 모델
    assert layer.A is not None and layer.B is not None
    b_all_zero = all(v == 0.0 for row in layer.B for v in row)
    init_delta_norm = lr.frobenius_norm(layer.delta_weight())
    base_only = lr.LoRALinear(
        in_features, out_features, rank=None, frozen=True,
        base_weight=layer.W, base_bias=layer.b, seed=seed,
    )
    init_out = layer.forward(x)
    init_merged_out = layer.forward_merged(x)
    init_base_out = base_only.forward(x)
    init = {
        "b_all_zero": b_all_zero,
        "delta_norm": init_delta_norm,
        "forward_diff_vs_merged": lr.max_abs_difference(init_out, init_merged_out),
        "forward_diff_vs_base": lr.max_abs_difference(init_out, init_base_out),
    }

    # (b) A·B를 채운 뒤 어댑터 경로 vs 병합 경로
    _randomize_adapter(layer, rng)
    w_before = lr.copy_matrix(layer.W)
    delta = layer.delta_weight()
    adapter_delta_norm = lr.frobenius_norm(delta)
    unmerged = layer.forward(x)
    merged_ref = layer.forward_merged(x)
    merge_diff = lr.max_abs_difference(merged_ref, unmerged)
    merge_rel = lr.relative_l2_difference(merged_ref, unmerged)

    layer.merge()
    merged_state_out = layer.forward(x)
    merged_state_diff = lr.max_abs_difference(merged_state_out, unmerged)
    weight_unchanged = layer.W == w_before
    backward_while_merged_raises = False
    try:
        layer.backward([[1.0] * out_features for _ in range(batch)])
    except lr.LoRAError:
        backward_while_merged_raises = True
    layer.unmerge()
    after_unmerge = layer.forward(x)
    unmerge_diff = lr.max_abs_difference(after_unmerge, unmerged)
    is_merged_after = layer.is_merged

    merge = {
        "adapter_delta_norm": adapter_delta_norm,
        "max_abs_diff": merge_diff,
        "relative_l2_diff": merge_rel,
        "merged_state_max_abs_diff": merged_state_diff,
        "unmerged_after_roundtrip_max_abs_diff": unmerge_diff,
        "base_weight_unchanged": weight_unchanged,
        "backward_while_merged_raises": backward_while_merged_raises,
        "is_merged_after_unmerge": is_merged_after,
    }

    # (c) 수치 미분 기울기 검사: L = Σ C ⊙ Y (선형 손실)
    c = randn_matrix(batch, out_features, rng)
    layer.zero_grad()
    _ = layer.forward(x)
    dx = layer.backward(c)
    analytic_a = [row[:] for row in layer.grad_A]  # type: ignore[index]
    analytic_b = [row[:] for row in layer.grad_B]  # type: ignore[index]

    def loss_fn() -> float:
        y = layer.forward(x)
        return sum(c[i][j] * y[i][j] for i in range(batch) for j in range(out_features))

    def numerical_grad(params: list[list[float]]) -> list[list[float]]:
        grads = [[0.0] * len(params[0]) for _ in range(len(params))]
        for i in range(len(params)):
            for j in range(len(params[0])):
                old = params[i][j]
                params[i][j] = old + eps
                plus = loss_fn()
                params[i][j] = old - eps
                minus = loss_fn()
                params[i][j] = old
                grads[i][j] = (plus - minus) / (2.0 * eps)
        return grads

    num_a = numerical_grad(layer.A)  # type: ignore[arg-type]
    num_b = numerical_grad(layer.B)  # type: ignore[arg-type]
    num_x = numerical_grad(x)

    def _rel(a: list[list[float]], b: list[list[float]]) -> float:
        best = 0.0
        for i in range(len(a)):
            for j in range(len(a[0])):
                denom = max(1e-12, abs(a[i][j]), abs(b[i][j]))
                best = max(best, abs(a[i][j] - b[i][j]) / denom)
        return best

    grad_check = {
        "eps": eps,
        "max_abs_error_A": lr.max_abs_difference(num_a, analytic_a),
        "max_abs_error_B": lr.max_abs_difference(num_b, analytic_b),
        "max_abs_error_X": lr.max_abs_difference(num_x, dx),
        "max_rel_error_A": _rel(num_a, analytic_a),
        "max_rel_error_B": _rel(num_b, analytic_b),
        "max_rel_error_X": _rel(num_x, dx),
    }

    frozen_base = {
        "max_abs_grad_W": max(abs(v) for row in layer.grad_W for v in row),
        "max_abs_grad_b": max(abs(v) for v in layer.grad_b) if layer.grad_b else 0.0,
    }

    # (d) 첫 스텝: B=0 → ∂L/∂A = 0, ∂L/∂B ≠ 0. SGD 한 스텝 뒤에는 A도 움직인다.
    step_layer = lr.LoRALinear(in_features, out_features, rank=rank, alpha=alpha, seed=seed)
    step_c = randn_matrix(batch, out_features, rng)
    step_layer.zero_grad()
    _ = step_layer.forward(x)
    _ = step_layer.backward(step_c)
    g_a1 = lr.frobenius_norm(step_layer.grad_A)  # type: ignore[arg-type]
    g_b1 = lr.frobenius_norm(step_layer.grad_B)  # type: ignore[arg-type]
    a_before = lr.copy_matrix(step_layer.A)  # type: ignore[arg-type]
    b_before = lr.copy_matrix(step_layer.B)  # type: ignore[arg-type]
    sgd_lr = 0.1
    assert step_layer.A is not None and step_layer.B is not None
    assert step_layer.grad_A is not None and step_layer.grad_B is not None
    for i in range(len(step_layer.A)):
        for j in range(len(step_layer.A[0])):
            step_layer.A[i][j] -= sgd_lr * step_layer.grad_A[i][j]
    for i in range(len(step_layer.B)):
        for j in range(len(step_layer.B[0])):
            step_layer.B[i][j] -= sgd_lr * step_layer.grad_B[i][j]
    a_change = lr.max_abs_difference(step_layer.A, a_before)
    b_change = lr.max_abs_difference(step_layer.B, b_before)
    step_layer.zero_grad()
    _ = step_layer.forward(x)
    _ = step_layer.backward(step_c)
    g_a2 = lr.frobenius_norm(step_layer.grad_A)
    g_b2 = lr.frobenius_norm(step_layer.grad_B)
    first_step = {
        "step1_grad_A_norm": g_a1,
        "step1_grad_B_norm": g_b1,
        "step1_A_max_change": a_change,
        "step1_B_max_change": b_change,
        "step2_grad_A_norm": g_a2,
        "step2_grad_B_norm": g_b2,
    }

    # (e) 스케일 α/r 선형성과 A↔B 재조정 불변성
    scale_rows: list[dict[str, float]] = []
    base_w = layer.W
    base_b = layer.b
    for alpha_value in (0.0, 2.0, 4.0, 8.0, 16.0, 32.0):
        scaled = lr.LoRALinear(
            in_features, out_features, rank=rank, alpha=alpha_value,
            base_weight=base_w, base_bias=base_b, seed=seed,
        )
        assert scaled.A is not None and scaled.B is not None
        for i in range(len(scaled.A)):
            for j in range(len(scaled.A[0])):
                scaled.A[i][j] = layer.A[i][j]
        for i in range(len(scaled.B)):
            for j in range(len(scaled.B[0])):
                scaled.B[i][j] = layer.B[i][j]
        d_norm = lr.frobenius_norm(scaled.delta_weight())
        scale_rows.append(
            {
                "alpha": alpha_value,
                "scaling": scaled.scaling,
                "delta_norm": d_norm,
                "delta_over_scaling": (d_norm / scaled.scaling) if scaled.scaling > 0 else 0.0,
            }
        )
    positive_ratios = [row["delta_over_scaling"] for row in scale_rows if row["scaling"] > 0]
    mean_ratio = mean(positive_ratios)
    max_dev = max(abs(v - mean_ratio) / mean_ratio for v in positive_ratios) if mean_ratio > 0 else 0.0

    rescaled = lr.LoRALinear(
        in_features, out_features, rank=rank, alpha=alpha,
        base_weight=base_w, base_bias=base_b, seed=seed,
    )
    assert rescaled.A is not None and rescaled.B is not None
    for i in range(len(rescaled.A)):
        for j in range(len(rescaled.A[0])):
            rescaled.A[i][j] = layer.A[i][j] * 3.0
    for i in range(len(rescaled.B)):
        for j in range(len(rescaled.B[0])):
            rescaled.B[i][j] = layer.B[i][j] / 3.0
    rescale_diff = lr.max_abs_difference(rescaled.delta_weight(), delta)

    scaling = {
        "rows": scale_rows,
        "alpha_zero_delta_norm": scale_rows[0]["delta_norm"],
        "delta_minus_scaling_times_BA_max_deviation": max_dev,
        "rescaling_invariance_max_abs_diff": rescale_diff,
    }

    parameters = {
        "base_parameters": layer.num_base_parameters(),
        "adapter_parameters": layer.num_adapter_parameters(),
        "adapter_fraction": layer.num_adapter_parameters() / layer.num_base_parameters(),
    }

    return {
        "config": {
            "in_features": in_features,
            "out_features": out_features,
            "rank": rank,
            "alpha": alpha,
            "scaling": alpha / rank,
            "batch": batch,
            "seed": seed,
        },
        "init": init,
        "merge": merge,
        "grad_check": grad_check,
        "frozen_base": frozen_base,
        "first_step": first_step,
        "scaling": scaling,
        "parameters": parameters,
    }


# ---------------------------------------------------------------------------
# [2] 목표 랭크 적합
# ---------------------------------------------------------------------------
def _train_linear_fit(
    layer: "lr.LoRALinear",
    w_target: list[list[float]],
    target_delta_norm: float,
    *,
    steps: int,
    batch: int,
    lr_value: float,
    seed: int,
    eval_x: list[list[float]],
    eval_y: list[list[float]],
) -> dict[str, float]:
    """y = x W_targetᵀ 를 향해 layer를 Adam으로 학습하고 평가 결과를 돌려준다(bias 없음)."""
    dim = len(w_target)
    optimizer = Adam(layer, learning_rate=lr_value)
    rng = random.Random(seed)
    last_train = 0.0
    for _ in range(steps):
        x = randn_matrix(batch, dim, rng)
        y = _matmul_nt(x, w_target)
        pred = layer.forward(x)
        total = 0.0
        d_pred = [[0.0] * dim for _ in range(batch)]
        for i in range(batch):
            for j in range(dim):
                diff = pred[i][j] - y[i][j]
                total += diff * diff
                d_pred[i][j] = 2.0 * diff / (batch * dim)
        layer.zero_grad()
        layer.backward(d_pred)
        optimizer.step()
        last_train = total / (batch * dim)
    pred_eval = layer.predict(eval_x)
    test_mse = _mse(pred_eval, eval_y)
    w_eff = layer.effective_weight()
    weight_error = lr.frobenius_norm(lr.sub_matrices(w_eff, w_target))
    return {
        "test_mse": test_mse,
        "weight_frobenius_error": weight_error,
        "weight_relative_error": weight_error / target_delta_norm if target_delta_norm > 0 else weight_error,
        "final_train_mse": last_train,
    }


def target_rank_fit_experiment(
    dim: int = FIT_DIM,
    target_rank: int = FIT_TARGET_RANK,
    ranks_lowrank: Sequence[int] = FIT_RANKS_LOWRANK,
    ranks_full: Sequence[int] = FIT_RANKS_FULL,
    batch: int = FIT_BATCH,
    steps: int = FIT_STEPS,
    lr_value: float = FIT_LR,
    seeds: Sequence[int] = FIT_SEEDS,
    eval_samples: int = FIT_EVAL_SAMPLES,
    target_norm: float = FIT_TARGET_NORM,
    base_seed: int = FIT_BASE_SEED,
) -> dict[str, object]:
    rng_base = random.Random(base_seed)
    # 기저 W0 (Xavier 균등) — 모든 목표·rank가 같은 W0에서 시작
    limit = math.sqrt(6.0 / (2 * dim))
    base_w = [[rng_base.uniform(-limit, limit) for _ in range(dim)] for _ in range(dim)]

    rng_target = random.Random(base_seed + 1)
    lowrank_delta = lr.make_low_rank_matrix(dim, dim, target_rank, rng_target, target_norm)
    gaussian_delta = lr.random_matrix_with_norm(dim, dim, rng_target, target_norm)
    targets = {
        "rankk": {
            "name": f"완전 저랭크 목표 (rank {target_rank}, 특이값 모두 같음, ||ΔW||_F={target_norm})",
            "delta": lowrank_delta,
            "ranks": list(ranks_lowrank),
        },
        "gaussian": {
            "name": f"무작위 full-rank 목표 (가우시안, ||ΔW||_F={target_norm})",
            "delta": gaussian_delta,
            "ranks": list(ranks_full),
        },
    }

    rng_eval = random.Random(base_seed + 2)
    eval_x = randn_matrix(eval_samples, dim, rng_eval)

    results: dict[str, object] = {}
    target_info: dict[str, object] = {}
    full_baselines: dict[str, object] = {}

    for key, tinfo in targets.items():
        delta = tinfo["delta"]
        w_target = lr.add_matrices(base_w, delta)
        eval_y = _matmul_nt(eval_x, w_target)
        sigmas = lr.singular_values(delta)
        energy = sum(v * v for v in sigmas)
        target_info[key] = {
            "name": tinfo["name"],
            "singular_values": sigmas[:min(dim, 8)],
            "frobenius_norm": lr.frobenius_norm(delta),
            "sum_squared_singular_values": energy,
        }

        rows: list[dict[str, object]] = []
        for rank in tinfo["ranks"]:
            seed_rows = []
            for seed in seeds:
                layer = lr.LoRALinear(
                    dim, dim, rank=rank, alpha=float(rank), bias=False,
                    seed=seed * 1000 + rank, base_weight=base_w,
                )
                out = _train_linear_fit(
                    layer, w_target, target_norm,
                    steps=steps, batch=batch, lr_value=lr_value,
                    seed=seed * 7919 + 17, eval_x=eval_x, eval_y=eval_y,
                )
                seed_rows.append(out)
            theory_rel = lr.best_rank_r_relative_error(sigmas, rank)
            taus = sum(v * v for v in sigmas[rank:])  # Σ_{i>r} σ_i²
            # x ~ N(0, I_dim)일 때 E[MSE] = ||ΔW − ΔW_r||_F² / dim
            theory_best_mse = taus / dim
            rows.append(
                {
                    "rank": rank,
                    "trainable_params": rank * (dim + dim),
                    "param_percent_of_full": 100.0 * rank * (2 * dim) / (dim * dim),
                    "test_mse_mean": mean([r["test_mse"] for r in seed_rows]),
                    "test_mse_std": std([r["test_mse"] for r in seed_rows]),
                    "final_train_mse_mean": mean([r["final_train_mse"] for r in seed_rows]),
                    "weight_relative_error_mean": mean([r["weight_relative_error"] for r in seed_rows]),
                    "weight_relative_error_std": std([r["weight_relative_error"] for r in seed_rows]),
                    "theory_relative_error": theory_rel,
                    "theory_best_mse": theory_best_mse,
                }
            )
        results[key] = rows

        # 전체 파인튜닝 기준선
        full_rows = []
        for seed in seeds:
            layer = lr.LoRALinear(
                dim, dim, rank=None, bias=False,
                seed=seed * 1000 + 999, base_weight=base_w,
            )
            full_rows.append(
                _train_linear_fit(
                    layer, w_target, target_norm,
                    steps=steps, batch=batch, lr_value=lr_value,
                    seed=seed * 7919 + 17, eval_x=eval_x, eval_y=eval_y,
                )
            )
        full_baselines[key] = {
            "trainable_params": dim * dim,
            "test_mse_mean": mean([r["test_mse"] for r in full_rows]),
            "test_mse_std": std([r["test_mse"] for r in full_rows]),
            "weight_relative_error_mean": mean([r["weight_relative_error"] for r in full_rows]),
            "final_train_mse_mean": mean([r["final_train_mse"] for r in full_rows]),
        }

    return {
        "config": {
            "dim": dim,
            "target_rank": target_rank,
            "batch": batch,
            "steps": steps,
            "lr": lr_value,
            "seeds": list(seeds),
            "eval_samples": eval_samples,
            "target_norm": target_norm,
            "optimizer": "Adam(beta1=0.9, beta2=0.999, eps=1e-8), LoRA alpha=r (scaling 1)",
            "note": "bias 없는 선형층, 매 스텝 x~N(0,I) 새 표본. theory_best_mse = Σ_{i>r} σ_i² / dim (Eckart–Young).",
        },
        "targets": target_info,
        "results": results,
        "full_finetune": full_baselines,
    }


# ---------------------------------------------------------------------------
# [3] 파인튜닝 + 망각  /  [4] 스펙트럼
# ---------------------------------------------------------------------------
def _make_teacher_data(
    teacher_state: dict[str, object],
    n_samples: int,
    in_features: int,
    out_features: int,
    rng: random.Random,
    noise: float,
) -> tuple[list[list[float]], list[list[float]]]:
    teacher = lr.LoRAMLP(
        in_features, len(teacher_state["b1"]), out_features,  # type: ignore[arg-type]
        layer1="full", layer2="full", base_state=teacher_state,
    )
    x = randn_matrix(n_samples, in_features, rng)
    clean = teacher.predict(x)
    if noise <= 0.0:
        return x, clean
    noisy = [[clean[i][j] + rng.gauss(0.0, noise) for j in range(out_features)] for i in range(n_samples)]
    return x, noisy


def _perturb_state_with_low_rank(
    state: dict[str, object],
    rank: int,
    scale: float,
    rng: random.Random,
) -> dict[str, object]:
    w1 = state["W1"]
    w2 = state["W2"]
    assert isinstance(w1, list) and isinstance(w2, list)
    rows1, cols1 = len(w1), len(w1[0])
    rows2, cols2 = len(w2), len(w2[0])
    d1 = lr.make_low_rank_matrix(rows1, cols1, rank, rng, scale * lr.frobenius_norm(w1))
    d2 = lr.make_low_rank_matrix(rows2, cols2, rank, rng, scale * lr.frobenius_norm(w2))
    return {
        "W1": lr.add_matrices(w1, d1),
        "b1": list(state["b1"]),  # type: ignore[arg-type]
        "W2": lr.add_matrices(w2, d2),
        "b2": list(state["b2"]),  # type: ignore[arg-type]
    }


def _train_mlp_batches(
    model: "lr.LoRAMLP",
    xs: Sequence[list[float]],
    ys: Sequence[list[float]],
    *,
    steps: int,
    batch: int,
    lr_value: float,
    seed: int,
    eval_callback: Callable[[int, "lr.LoRAMLP"], None] | None = None,
    eval_every: int = 0,
) -> list[float]:
    if model.num_trainable_parameters() <= 0 or steps <= 0:
        if eval_callback is not None:
            eval_callback(0, model)
        return []
    optimizer = Adam(model, learning_rate=lr_value)
    rng = random.Random(seed)
    d_out = len(ys[0])
    losses: list[float] = []
    if eval_callback is not None and eval_every > 0:
        eval_callback(0, model)
    for step in range(1, steps + 1):
        x_b, y_b = _sample_batch(xs, ys, batch, rng)
        pred = model.forward(x_b)
        n = len(x_b)
        total = 0.0
        d_pred = [[0.0] * d_out for _ in range(n)]
        for i in range(n):
            for j in range(d_out):
                diff = pred[i][j] - y_b[i][j]
                total += diff * diff
                d_pred[i][j] = 2.0 * diff / (n * d_out)
        model.zero_grad()
        model.backward(d_pred)
        optimizer.step()
        losses.append(total / (n * d_out))
        if eval_callback is not None and eval_every > 0 and step % eval_every == 0:
            eval_callback(step, model)
    return losses


def finetune_experiment(
    in_features: int = FT_IN,
    hidden: int = FT_HIDDEN,
    out_features: int = FT_OUT,
    pretrain_steps: int = FT_PRETRAIN_STEPS,
    adapt_steps: int = FT_ADAPT_STEPS,
    batch: int = FT_BATCH,
    lr_value: float = FT_LR,
    seeds: Sequence[int] = FT_SEEDS,
    train_samples: int = FT_TRAIN_SAMPLES,
    test_samples: int = FT_TEST_SAMPLES,
    curve_samples: int = FT_CURVE_SAMPLES,
    curve_every: int = FT_CURVE_EVERY,
    noise: float = FT_NOISE,
    shift_rank: int = FT_SHIFT_RANK,
    shift_scale: float = FT_SHIFT_SCALE,
    configs: Sequence[tuple[str, dict[str, object]]] = FT_CONFIGS,
) -> dict[str, object]:
    seed_records: list[dict[str, object]] = []
    full_deltas: list[tuple[list[list[float]], list[list[float]]]] = []
    base_task_a_mses: list[float] = []
    base_task_b_mses: list[float] = []
    teacher_vars: list[float] = []

    for seed in seeds:
        rng_a = random.Random(seed * 101 + 1)
        rng_b = random.Random(seed * 101 + 2)
        rng_shift = random.Random(seed * 101 + 3)
        rng_eval = random.Random(seed * 101 + 4)

        # 교사 A (무작위 초기 MLP)
        teacher_a = lr.LoRAMLP(
            in_features, hidden, out_features, layer1="full", layer2="full", seed=seed * 13 + 7
        )
        teacher_a_state = teacher_a.state_dict()

        xa_train, ya_train = _make_teacher_data(teacher_a_state, train_samples, in_features, out_features, rng_a, noise)
        xa_test = randn_matrix(test_samples, in_features, rng_eval)
        ya_test = teacher_a.predict(xa_test)

        # 기저 학생: 과제 A 학습
        student = lr.LoRAMLP(
            in_features, hidden, out_features, layer1="full", layer2="full", seed=seed * 13 + 100
        )
        _train_mlp_batches(
            student, xa_train, ya_train, steps=pretrain_steps, batch=batch, lr_value=lr_value,
            seed=seed * 7919 + 3,
        )
        base_state = student.state_dict()
        base_task_a_mse = student.mse(xa_test, ya_test)

        # 과제 B 교사: 기저 학생의 가중치에 rank-2 저랭크 섭동을 더한 것
        teacher_b_state = _perturb_state_with_low_rank(base_state, shift_rank, shift_scale, rng_shift)
        teacher_b = lr.LoRAMLP(
            in_features, hidden, out_features, layer1="full", layer2="full", base_state=teacher_b_state
        )
        xb_train, yb_train = _make_teacher_data(teacher_b_state, train_samples, in_features, out_features, rng_b, noise)
        xb_test = xa_test  # 같은 입력 분포에서 두 과제를 평가(과제 B 교사만 다름)
        yb_test = teacher_b.predict(xb_test)
        xb_curve = xb_test[:curve_samples]
        yb_curve = yb_test[:curve_samples]

        base_task_b_mse = student.mse(xb_test, yb_test)
        flat_a = [v for row in ya_test for v in row]
        mu_a = sum(flat_a) / len(flat_a)
        teacher_var = sum((v - mu_a) ** 2 for v in flat_a) / len(flat_a)
        base_task_a_mses.append(base_task_a_mse)
        base_task_b_mses.append(base_task_b_mse)
        teacher_vars.append(teacher_var)

        for name, cfg in configs:
            model = lr.LoRAMLP(
                in_features, hidden, out_features,
                layer1=str(cfg["layer1"]), layer2=str(cfg["layer2"]),
                rank1=int(cfg.get("rank1", 2)), rank2=int(cfg.get("rank2", 2)),  # type: ignore[arg-type]
                seed=seed * 31 + 55, base_state=base_state,
            )
            state_before = model.state_dict()
            curve_points: list[tuple[int, float]] = []

            def record(step: int, m: "lr.LoRAMLP") -> None:
                curve_points.append((step, m.mse(xb_curve, yb_curve)))

            _train_mlp_batches(
                model, xb_train, yb_train, steps=adapt_steps, batch=batch, lr_value=lr_value,
                seed=seed * 7919 + 5, eval_callback=record if name != "frozen" else None,
                eval_every=curve_every,
            )
            if name == "frozen":
                curve_points.append((0, model.mse(xb_curve, yb_curve)))

            task_b_mse = model.mse(xb_test, yb_test)
            task_a_mse = model.mse(xa_test, ya_test)
            # 유효 가중치(전체: W, LoRA: W + ΔW, 동결: W)의 기저 대비 변화
            eff_w1 = model.layer1.effective_weight()
            eff_w2 = model.layer2.effective_weight()
            delta_w1 = lr.sub_matrices(eff_w1, state_before["W1"])  # type: ignore[arg-type]
            delta_w2 = lr.sub_matrices(eff_w2, state_before["W2"])  # type: ignore[arg-type]
            record_item = {
                "seed": seed,
                "name": name,
                "task_b_mse": task_b_mse,
                "task_a_mse_before": base_task_a_mse,
                "task_a_mse_after": task_a_mse,
                "forgetting": task_a_mse - base_task_a_mse,
                "trainable_params": model.num_trainable_parameters(),
                "delta_w1_norm": lr.frobenius_norm(delta_w1),
                "delta_w2_norm": lr.frobenius_norm(delta_w2),
                "curve": curve_points,
            }
            seed_records.append(record_item)
            if name == "full":
                full_deltas.append((delta_w1, delta_w2))

    # 설정별 집계
    summary: list[dict[str, object]] = []
    total_base_params = in_features * hidden + hidden + hidden * out_features + out_features
    for name, cfg in configs:
        recs = [r for r in seed_records if r["name"] == name]
        if not recs:
            continue
        # 학습 곡선 (시드 평균) — 설정마다 같은 스텝 목록
        steps_list = sorted({s for r in recs for s, _ in r["curve"]})  # type: ignore[index]
        curve = []
        for s in steps_list:
            vals = [dict(r["curve"])[s] for r in recs if s in dict(r["curve"])]  # type: ignore[index]
            curve.append({"step": s, "task_b_mse_mean": mean(vals), "task_b_mse_std": std(vals)})
        summary.append(
            {
                "name": name,
                "layers": cfg,
                "trainable_params": recs[0]["trainable_params"],
                "trainable_fraction": recs[0]["trainable_params"] / total_base_params,
                "task_b_mse_mean": mean([r["task_b_mse"] for r in recs]),
                "task_b_mse_std": std([r["task_b_mse"] for r in recs]),
                "task_a_mse_before_mean": mean([r["task_a_mse_before"] for r in recs]),
                "task_a_mse_after_mean": mean([r["task_a_mse_after"] for r in recs]),
                "task_a_mse_after_std": std([r["task_a_mse_after"] for r in recs]),
                "forgetting_mean": mean([r["forgetting"] for r in recs]),
                "forgetting_std": std([r["forgetting"] for r in recs]),
                "delta_w1_norm_mean": mean([r["delta_w1_norm"] for r in recs]),
                "delta_w2_norm_mean": mean([r["delta_w2_norm"] for r in recs]),
                "curve": curve,
            }
        )

    # 시드별 기록(곡선 제외)
    seed_summary = [
        {k: v for k, v in r.items() if k != "curve"} for r in seed_records
    ]

    finetune = {
        "config": {
            "in_features": in_features,
            "hidden": hidden,
            "out_features": out_features,
            "pretrain_steps": pretrain_steps,
            "adapt_steps": adapt_steps,
            "batch": batch,
            "lr": lr_value,
            "seeds": list(seeds),
            "train_samples": train_samples,
            "test_samples": test_samples,
            "noise": noise,
            "shift_rank": shift_rank,
            "shift_scale": shift_scale,
            "optimizer": "Adam(beta1=0.9, beta2=0.999, eps=1e-8)",
            "task": (
                "과제 A: 무작위 16→32(tanh)→6 MLP 교사 A로 기저 학생을 학습. "
                "과제 B: 기저 학생의 W1, W2 각각에 rank-2·노름 50% 저랭크 섭동을 더한 교사 B. "
                "학습·평가 입력은 둘 다 x~N(0,I) (같은 입력 분포)."
            ),
        },
        "base_parameters": total_base_params,
        "base_task_a_mse_mean": mean(base_task_a_mses),
        "base_task_b_mse_mean": mean(base_task_b_mses),
        "teacher_a_output_variance_mean": mean(teacher_vars),
        "base_task_a_r2_mean": mean(
            [1.0 - mse_a / var if var > 0 else 0.0 for mse_a, var in zip(base_task_a_mses, teacher_vars)]
        ),
        "summary": summary,
        "seeds": seed_summary,
    }

    # [4] 스펙트럼: 전체 파인튜닝의 ΔW1(32×16), ΔW2(6×32) vs 같은 노름 무작위 행렬
    spectrum: dict[str, object] = {
        "note": "ΔW의 특이값을 프로베니우스 노름으로 나눈 분포(내림차순)와 상위 k 에너지 비율. 대조군은 같은 모양·같은 노름의 가우시안 행렬(시드마다 5개).",
        "layers": {},
    }
    if full_deltas:
        for layer_name, index in (("layer1", 0), ("layer2", 1)):
            shapes = [d[index] for d in full_deltas]
            rows = len(shapes[0])
            cols = len(shapes[0][0])
            max_k = min(rows, cols)
            ft_norm_specs: list[list[float]] = []
            ft_energies: list[list[float]] = []
            ft_norms: list[float] = []
            rand_specs: list[list[float]] = []
            rand_energies: list[list[float]] = []
            for d in shapes:
                norm = lr.frobenius_norm(d)
                ft_norms.append(norm)
                sigmas = lr.singular_values(d)
                ft_norm_specs.append([s / norm if norm > 0 else 0.0 for s in sigmas])
                ft_energies.append([lr.energy_captured(sigmas, k) for k in range(1, max_k + 1)])
            rng_rand = random.Random(FT_SEEDS[0] * 977 + index + 5)
            for _ in range(5):
                for d in shapes:
                    norm = lr.frobenius_norm(d)
                    ctrl = lr.random_matrix_with_norm(rows, cols, rng_rand, norm if norm > 0 else 1.0)
                    sigmas = lr.singular_values(ctrl)
                    rand_specs.append([s / norm if norm > 0 else 0.0 for s in sigmas])
                    rand_energies.append([lr.energy_captured(sigmas, k) for k in range(1, max_k + 1)])
            ft_spec_mean = [mean([s[i] for s in ft_norm_specs]) for i in range(max_k)]
            rand_spec_mean = [mean([s[i] for s in rand_specs]) for i in range(max_k)]
            ks = [k for k in (1, 2, 4, 8) if k <= max_k]
            spectrum["layers"][layer_name] = {  # type: ignore[index]
                "shape": [rows, cols],
                "max_rank": max_k,
                "delta_norm_mean": mean(ft_norms),
                "full_ft_spectrum_normalized_mean": ft_spec_mean,
                "random_spectrum_normalized_mean": rand_spec_mean,
                "full_ft_top_energy_mean": {
                    str(k): mean([e[k - 1] for e in ft_energies]) for k in ks
                },
                "random_top_energy_mean": {
                    str(k): mean([e[k - 1] for e in rand_energies]) for k in ks
                },
            }

    return {"finetune": finetune, "spectrum": spectrum}


# ---------------------------------------------------------------------------
# [5] 파라미터 · 메모리 · 추론 산술
# ---------------------------------------------------------------------------
def layer_param_table(in_features: int = EFF_LAYER_DIM, out_features: int = EFF_LAYER_DIM, ranks: Sequence[int] = EFF_RANKS) -> dict[str, object]:
    full = in_features * out_features
    rows = []
    for rank in ranks:
        lora_params = rank * (in_features + out_features)
        rows.append(
            {
                "rank": rank,
                "full_params": full,
                "lora_params": lora_params,
                "percent_of_full": 100.0 * lora_params / full,
                "reduction_factor": full / lora_params,
            }
        )
    return {
        "in_features": in_features,
        "out_features": out_features,
        "full_params": full,
        "rows": rows,
    }


def architecture_param_count(spec: dict[str, object]) -> dict[str, int]:
    d = int(spec["d_model"])  # type: ignore[arg-type]
    layers = int(spec["n_layers"])  # type: ignore[arg-type]
    d_ff = int(spec["d_ff"])  # type: ignore[arg-type]
    vocab = int(spec["vocab"])  # type: ignore[arg-type]
    max_pos = int(spec["max_pos"])  # type: ignore[arg-type]
    ffn_mats = int(spec["ffn_mats"])  # type: ignore[arg-type]
    bias = bool(spec["bias"])
    tied = bool(spec["tied"])
    embed = vocab * d + max_pos * d
    attn = 4 * d * d + (4 * d if bias else 0)
    if ffn_mats == 2:
        ffn = 2 * d * d_ff + ((d_ff + d) if bias else 0)
    else:  # SwiGLU: gate, up (d→d_ff), down (d_ff→d)
        ffn = 3 * d * d_ff + ((2 * d_ff + d) if bias else 0)
    ln = 2 * 2 * d  # LayerNorm 2개 × (weight + beta)
    per_layer = attn + ffn + ln
    head = 0 if tied else vocab * d
    final_ln = 2 * d
    total = embed + per_layer * layers + head + final_ln
    return {
        "embed": embed,
        "attn_per_layer": attn,
        "ffn_per_layer": ffn,
        "per_layer": per_layer,
        "layers_total": per_layer * layers,
        "head": head,
        "final_ln": final_ln,
        "total": total,
        "linear_mult_adds_per_token": layers * (4 * d * d + ffn_mats * d * d_ff),
    }


def lora_params_for_architecture(spec: dict[str, object], rank: int, which: str) -> int:
    """which: 'q_v' (쿼리·값), 'attn' (Q,K,V,O 4개), 'all' (어텐션 + FFN 선형 전부)."""
    d = int(spec["d_model"])  # type: ignore[arg-type]
    layers = int(spec["n_layers"])  # type: ignore[arg-type]
    d_ff = int(spec["d_ff"])  # type: ignore[arg-type]
    ffn_mats = int(spec["ffn_mats"])  # type: ignore[arg-type]
    if which == "q_v":
        per_layer = 2 * rank * (d + d)
    elif which == "attn":
        per_layer = 4 * rank * (d + d)
    elif which == "all":
        per_layer = 4 * rank * (d + d) + ffn_mats * rank * (d + d_ff)
    else:
        raise ValueError(f"알 수 없는 which: {which!r}")
    return layers * per_layer


def efficiency_experiment() -> dict[str, object]:
    layer_table = layer_param_table()

    architectures: list[dict[str, object]] = []
    for spec in ARCHITECTURES:
        counts = architecture_param_count(spec)
        full = counts["total"]
        full_opt_mb = full * EFF_ADAM_STATE_BYTES / (1024.0 ** 2)
        full_train_mb = full * EFF_TRAINABLE_BYTES / (1024.0 ** 2)
        base_fp16_mb = full * EFF_BASE_FROZEN_BYTES / (1024.0 ** 2)
        configs: list[dict[str, object]] = [
            {
                "name": "전체 파인튜닝",
                "kind": "full",
                "which": "all",
                "rank": None,
                "trainable_params": full,
                "percent_trainable": 100.0,
                "optimizer_state_mb": full_opt_mb,
                "trainable_memory_mb": full_train_mb,
                "base_fp16_mb": 0.0,
                "total_training_memory_mb": full_train_mb,
                "optimizer_reduction_factor": 1.0,
                "trainable_reduction_factor": 1.0,
            }
        ]
        for which in ("q_v", "attn", "all"):
            for rank in (8, 16, 32) if which == "all" else (8, 16):
                params = lora_params_for_architecture(spec, rank, which)
                opt_mb = params * EFF_ADAM_STATE_BYTES / (1024.0 ** 2)
                train_mb = params * EFF_TRAINABLE_BYTES / (1024.0 ** 2)
                total_mb = train_mb + base_fp16_mb
                configs.append(
                    {
                        "name": f"LoRA {'쿼리·값(q,v)' if which == 'q_v' else ('어텐션 4행렬' if which == 'attn' else '전체 선형층')} r={rank}",
                        "kind": "lora",
                        "which": which,
                        "rank": rank,
                        "trainable_params": params,
                        "percent_trainable": 100.0 * params / full,
                        "optimizer_state_mb": opt_mb,
                        "trainable_memory_mb": train_mb,
                        "base_fp16_mb": base_fp16_mb,
                        "total_training_memory_mb": total_mb,
                        "optimizer_reduction_factor": full_opt_mb / opt_mb if opt_mb > 0 else 0.0,
                        "trainable_reduction_factor": full / params if params > 0 else 0.0,
                    }
                )
        architectures.append(
            {
                "key": spec["key"],
                "name": spec["name"],
                "counts": counts,
                "full_params": full,
                "full_optimizer_state_mb": full_opt_mb,
                "full_trainable_memory_mb": full_train_mb,
                "base_fp16_mb": base_fp16_mb,
                "configs": configs,
            }
        )

    # 추론 오버헤드: 병합 전 vs 병합 후 (토큰당 추가 곱셈-덧셈 수)
    inference: list[dict[str, object]] = []
    for spec in ARCHITECTURES:
        counts = architecture_param_count(spec)
        base_mults = counts["linear_mult_adds_per_token"]
        for rank in (8, 16):
            extra = lora_params_for_architecture(spec, rank, "all")
            inference.append(
                {
                    "architecture": spec["key"],
                    "scope": "전체 선형층",
                    "rank": rank,
                    "base_mults_per_token": base_mults,
                    "unmerged_extra_mults_per_token": extra,
                    "unmerged_overhead_percent": 100.0 * extra / base_mults,
                    "merged_extra_mults_per_token": 0,
                }
            )

    return {
        "bytes_assumptions": {
            "adam_state_per_trainable_param": EFF_ADAM_STATE_BYTES,
            "trainable_per_param": EFF_TRAINABLE_BYTES,
            "frozen_base_per_param_fp16": EFF_BASE_FROZEN_BYTES,
        },
        "layer_4096": layer_table,
        "architectures": architectures,
        "inference_overhead": inference,
    }


# ---------------------------------------------------------------------------
# 전체 실행
# ---------------------------------------------------------------------------
def run_all() -> dict[str, object]:
    started = time.perf_counter()
    data: dict[str, object] = {
        "meta": {
            "day": 15,
            "date": "2026-12-28",
            "topic": "LoRA — low-rank adaptation, merge equivalence, rank fit, forgetting and spectrum",
        }
    }
    t0 = time.perf_counter()
    data["merge_equivalence"] = merge_equivalence_experiment()
    print(f"[1] merge_equivalence: {time.perf_counter() - t0:.1f}s")
    t0 = time.perf_counter()
    data["target_rank_fit"] = target_rank_fit_experiment()
    print(f"[2] target_rank_fit: {time.perf_counter() - t0:.1f}s")
    t0 = time.perf_counter()
    ft = finetune_experiment()
    data["finetune"] = ft["finetune"]
    data["spectrum"] = ft["spectrum"]
    print(f"[3-4] finetune + spectrum: {time.perf_counter() - t0:.1f}s")
    t0 = time.perf_counter()
    data["efficiency"] = efficiency_experiment()
    print(f"[5] efficiency: {time.perf_counter() - t0:.1f}s")
    data["meta"]["elapsed_seconds"] = time.perf_counter() - started  # type: ignore[index]
    return data


def main() -> None:
    data = run_all()
    path = save_results(data)
    print(f"saved: {path}")

    me = data["merge_equivalence"]
    print("--- [1] merge equivalence ---")
    print("init: delta_norm", me["init"]["delta_norm"], "diff_vs_base", me["init"]["forward_diff_vs_base"])  # type: ignore[index]
    print("merge: max_abs_diff", me["merge"]["max_abs_diff"], "rel_l2", me["merge"]["relative_l2_diff"])  # type: ignore[index]
    print("grad check max abs A/B/X:", me["grad_check"]["max_abs_error_A"], me["grad_check"]["max_abs_error_B"], me["grad_check"]["max_abs_error_X"])  # type: ignore[index]
    print("first step: grad_A", me["first_step"]["step1_grad_A_norm"], "grad_B", me["first_step"]["step1_grad_B_norm"], "step2 grad_A", me["first_step"]["step2_grad_A_norm"])  # type: ignore[index]

    fit = data["target_rank_fit"]
    print("--- [2] target rank fit ---")
    for key in ("rankk", "gaussian"):
        print(f"target={key}")
        for row in fit["results"][key]:  # type: ignore[index]
            print(
                f"  r={row['rank']:>2}: test MSE={row['test_mse_mean']:.4e} (theory {row['theory_best_mse']:.4e}) "
                f"weight rel err={row['weight_relative_error_mean']:.4f} (theory {row['theory_relative_error']:.4f}) "
                f"params={row['trainable_params']} ({row['param_percent_of_full']:.1f}%)"
            )
        fb = fit["full_finetune"][key]  # type: ignore[index]
        print(f"  full FT: test MSE={fb['test_mse_mean']:.4e} weight rel err={fb['weight_relative_error_mean']:.4f} params={fb['trainable_params']}")

    ftin = data["finetune"]
    print("--- [3] finetune ---")
    print(
        "base params:", ftin["base_parameters"],
        "base task A MSE:", ftin["base_task_a_mse_mean"], f"(R2 {ftin['base_task_a_r2_mean']:.3f})",
        "base task B MSE:", ftin["base_task_b_mse_mean"],
    )
    for row in ftin["summary"]:
        print(
            f"{row['name']:>16}: params={row['trainable_params']:>4} ({100*row['trainable_fraction']:5.1f}%) "
            f"taskB={row['task_b_mse_mean']:.4e}±{row['task_b_mse_std']:.1e} "
            f"taskA {row['task_a_mse_before_mean']:.4e}->{row['task_a_mse_after_mean']:.4e} "
            f"forgetting={row['forgetting_mean']:+.4e}"
        )

    spec = data["spectrum"]
    print("--- [4] spectrum (full FT ΔW) ---")
    for layer_name, linfo in spec["layers"].items():  # type: ignore[union-attr]
        print(
            layer_name, linfo["shape"],
            "FT top energy", linfo["full_ft_top_energy_mean"],
            "| random", linfo["random_top_energy_mean"],
        )

    eff = data["efficiency"]
    print("--- [5] efficiency ---")
    for row in eff["layer_4096"]["rows"]:  # type: ignore[index]
        print(f"4096x4096 r={row['rank']:>3}: {row['lora_params']:>10} params ({row['percent_of_full']:.4f}% of full)")
    for arch in eff["architectures"]:  # type: ignore[index]
        print(f"{arch['key']}: full={arch['full_params']:,} ({arch['full_optimizer_state_mb']:.1f} MB Adam state)")
        for cfg in arch["configs"]:
            print(
                f"  {cfg['name']}: {cfg['trainable_params']:,} ({cfg['percent_trainable']:.3f}%) "
                f"opt={cfg['optimizer_state_mb']:.2f} MB total_train={cfg['total_training_memory_mb']:.1f} MB "
                f"opt_reduction={cfg['optimizer_reduction_factor']:.1f}x"
            )
    for row in eff["inference_overhead"]:  # type: ignore[index]
        print(
            f"inference {row['architecture']} r={row['rank']}: extra mults/token {row['unmerged_extra_mults_per_token']:,} "
            f"({row['unmerged_overhead_percent']:.3f}% of base) -> merged {row['merged_extra_mults_per_token']}"
        )


if __name__ == "__main__":
    main()
