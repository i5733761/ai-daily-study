"""Day 09 실험 - 위치 인코딩: Sinusoidal PE vs RoPE의 구조·성질·상대 오프셋 학습.

실험은 세 부분이다.

[1] Sinusoidal PE의 구조 (sinusoidal_experiment)
    d_model = 64, base = 10000에서 차원 쌍 32개의 각속도 theta_i와 주기(파장) 2π/theta_i를
    잰다. 가장 빠른 쌍은 2π ≈ 6.28칸마다, 가장 느린 쌍은 약 4.7만 칸마다 한 바퀴 돈다.
    위치 0..2047 벡터를 만들어 (a) PE(p)·PE(p+delta) = sum_i cos(delta*theta_i) 항등식을
    수치로 확인하고, (b) 위치 0..255 서로 다른 위치 쌍의 최대 코사인 유사도·최소 유클리드
    거리를 잰다.

[2] RoPE의 성질 (rope_experiment)
    - 회전이 노름을 보존하고 역회전으로 되돌아오는지.
    - 회전 내적 <RoPE(q, m), RoPE(k, n)>이 닫힌 공식(q · R(delta) k)과 같은지.
    - 이동 불변성: 같은 상대 오프셋 delta = 4를 절대 위치 (m, n) = (s+4, s)로 옮겨도
      RoPE 점수는 그대로인데, sinusoidal PE를 입력에 더하는 방식은 절대 위치에 따라
      흔들린다(PE·PE 항은 delta만의 함수지만 내용 q·PE(n) + PE(m)·k 교차항이 남는다).
    - 장기 감쇠: q와 delta칸 회전한 q의 코사인 유사도 평균이 base = 500 / 10000 / 100000에
      따라 어떻게 식는지. 이 곡선이 sinusoidal PE의 위치 간 코사인 유사도와 같은 함수임도
      확인한다.

[3] 상대 오프셋 attention 학습 (offset_attention_experiment)
    내용 없이 위치만 가진 단일 attention head (day09/probe.py)를 길이 L_train = 8로 학습해
    질의 i가 키 i-offset (offset = 2)을 보도록 학습하고, 길이 8 / 16 / 24 / 32에서
    교차 엔트로피와 정확도를 잰다. 방식 다섯: none, learned_absolute, sinusoidal,
    sinusoidal_block, rope. 시드 3개 평균. 길이 32에서 학습된 점수 커널이 절대 위치에 따라
    흔들리는지(이동 불변성)도 진단한다.

실행:
    python3 day09/experiment.py
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
from typing import Sequence

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:  # 스크립트로 단독 실행될 때 day09를 찾기 위해
    sys.path.insert(0, _ROOT)

try:  # 패키지로 import 될 때
    from . import positional as pos
    from . import probe as pb
    from .positional import (
        DEFAULT_BASE,
        PositionalError,
        add_positional_encoding,
        rope_dot,
        rope_relative_score,
        rope_self_similarity,
        rotate_vector,
        rotate_vector_inverse,
        sinusoidal_angles,
        sinusoidal_dot,
        sinusoidal_encoding,
        sinusoidal_similarity,
        sinusoidal_wavelengths,
    )
    from .probe import SCHEMES, SCHEME_LABELS, PositionOnlyHead, score_kernel, train_head
except ImportError:  # 저장소 루트가 sys.path에 있을 때 (python3 -m pytest 등)
    import positional as pos  # type: ignore[no-redef]
    import probe as pb  # type: ignore[no-redef]
    from positional import (  # type: ignore[no-redef]
        DEFAULT_BASE,
        PositionalError,
        add_positional_encoding,
        rope_dot,
        rope_relative_score,
        rope_self_similarity,
        rotate_vector,
        rotate_vector_inverse,
        sinusoidal_angles,
        sinusoidal_dot,
        sinusoidal_encoding,
        sinusoidal_similarity,
        sinusoidal_wavelengths,
    )
    from probe import (  # type: ignore[no-redef]
        SCHEMES,
        SCHEME_LABELS,
        PositionOnlyHead,
        score_kernel,
        train_head,
    )

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULT_DIR = os.path.join(BASE_DIR, "results")
RESULT_PATH = os.path.join(RESULT_DIR, "day09_results.json")

# [1] Sinusoidal 구조 실험
PROPS_D_MODEL = 64
PROPS_BASE = DEFAULT_BASE
MAX_POSITIONS = 2048
DOT_DELTAS = (1, 2, 4, 8, 16, 32, 64, 128, 256)
UNIQUENESS_POSITIONS = 256
WAVELENGTH_THRESHOLDS = (8, 32, 128, 256, 512, 2048)

# [2] RoPE 성질 실험
ROPE_SEED = 2026
ROPE_SAMPLES = 64
ROPE_FORMULA_TRIALS = 64
SHIFT_DELTA = 4
SHIFT_POSITIONS = (0, 7, 50, 300, 1500)
DECAY_BASES = (500.0, DEFAULT_BASE, 100000.0)
DECAY_DELTAS = (0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256)
DECAY_Q_COUNT = 128

# [3] 상대 오프셋 attention 학습
PROBE_D_MODEL = 16
TRAIN_LENGTH = 8
OFFSET = 2
EVAL_LENGTHS = (8, 16, 24, 32)
PROBE_SEEDS = (0, 1, 2)
PROBE_STEPS = 1000
PROBE_LR = 0.05
PROBE_EVAL_EVERY = 100
KERNEL_SEED = 0
KERNEL_SCHEMES = ("sinusoidal", "sinusoidal_block", "rope")


# ---------------------------------------------------------------------------
# 요약 / JSON 도우미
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


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _round(value: float, sig: int = 6) -> float | None:
    """유효숫자 sig자리로 반올림한다(1e-15 같은 작은 값도 살린다)."""
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    if value == 0.0:
        return 0.0
    exponent = math.floor(math.log10(abs(value)))
    decimals = max(sig - 1 - exponent, 0)
    return round(value, min(decimals, 15))


def _clean(obj: object) -> object:
    if isinstance(obj, dict):
        return {key: _clean(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [_clean(value) for value in obj]
    if isinstance(obj, (str, bool)):
        return obj
    if isinstance(obj, int):
        return obj
    if isinstance(obj, float):
        return _round(obj)
    return obj


def save_results(payload: dict[str, object], path: str = RESULT_PATH) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(_clean(payload), fh, ensure_ascii=False, indent=2)
    return path


# ---------------------------------------------------------------------------
# [1] Sinusoidal PE 구조
# ---------------------------------------------------------------------------
def run_sinusoidal_experiment(
    d_model: int = PROPS_D_MODEL,
    base: float = PROPS_BASE,
    max_positions: int = MAX_POSITIONS,
    dot_deltas: Sequence[int] = DOT_DELTAS,
    uniqueness_positions: int = UNIQUENESS_POSITIONS,
    thresholds: Sequence[int] = WAVELENGTH_THRESHOLDS,
) -> dict[str, object]:
    """주파수 스펙트럼·상대 내적 항등식·위치 벡터 구별 가능성을 잰다."""
    angles = sinusoidal_angles(d_model, base)
    wavelengths = sinusoidal_wavelengths(d_model, base)
    pe = sinusoidal_encoding(max_positions, d_model, base)

    spectrum = {
        "pair_index": list(range(len(angles))),
        "theta": angles,
        "wavelength": wavelengths,
        "min_wavelength": min(wavelengths),
        "max_wavelength": max(wavelengths),
        "wavelength_counts_le": {
            str(threshold): sum(1 for w in wavelengths if w <= threshold) for threshold in thresholds
        },
        "pair_indices_le": {
            str(threshold): [i for i, w in enumerate(wavelengths) if w <= threshold]
            for threshold in thresholds
        },
    }

    identity_rows: list[dict[str, object]] = []
    for delta in dot_deltas:
        theory = sinusoidal_dot(d_model, delta, base)
        max_error = 0.0
        first_measured = None
        for p in range(0, max_positions - delta):
            measured = _dot(pe[p], pe[p + delta])
            if first_measured is None:
                first_measured = measured
            max_error = max(max_error, abs(measured - theory))
        identity_rows.append(
            {
                "delta": delta,
                "theory_dot": theory,
                "theory_similarity": theory / (d_model // 2),
                "measured_first": first_measured,
                "max_abs_error": max_error,
                "positions_checked": max_positions - delta,
            }
        )

    # 위치 0..uniqueness_positions-1 서로 다른 쌍의 최대 코사인 유사도와 최소 유클리드 거리
    norms = [math.sqrt(_dot(row, row)) for row in pe[:uniqueness_positions]]
    max_cos = -2.0
    max_cos_pair = (0, 1)
    min_dist = float("inf")
    min_dist_pair = (0, 1)
    for i in range(uniqueness_positions):
        row_i = pe[i]
        norm_i = norms[i]
        for j in range(i + 1, uniqueness_positions):
            row_j = pe[j]
            dot_ij = _dot(row_i, row_j)
            cos_ij = dot_ij / (norm_i * norms[j])
            if cos_ij > max_cos:
                max_cos = cos_ij
                max_cos_pair = (i, j)
            dist = math.sqrt(max(0.0, 2.0 * (d_model // 2) - 2.0 * dot_ij))
            if dist < min_dist:
                min_dist = dist
                min_dist_pair = (i, j)

    pairwise = {
        "positions_checked": uniqueness_positions,
        "max_cosine_between_distinct": max_cos,
        "max_cosine_pair": list(max_cos_pair),
        "max_cosine_delta": max_cos_pair[1] - max_cos_pair[0],
        "min_euclidean_distance": min_dist,
        "min_distance_pair": list(min_dist_pair),
        "position_norm": math.sqrt(d_model // 2),
    }

    return {
        "description": "Sinusoidal positional encoding: wavelength spectrum, relative-dot identity, position uniqueness",
        "config": {
            "d_model": d_model,
            "base": base,
            "max_positions": max_positions,
            "dot_deltas": list(dot_deltas),
            "uniqueness_positions": uniqueness_positions,
        },
        "spectrum": spectrum,
        "relative_dot_identity": identity_rows,
        "pairwise": pairwise,
    }


# ---------------------------------------------------------------------------
# [2] RoPE 성질
# ---------------------------------------------------------------------------
def run_rope_experiment(
    d_model: int = PROPS_D_MODEL,
    base: float = PROPS_BASE,
    seed: int = ROPE_SEED,
    samples: int = ROPE_SAMPLES,
    formula_trials: int = ROPE_FORMULA_TRIALS,
    shift_delta: int = SHIFT_DELTA,
    shift_positions: Sequence[int] = SHIFT_POSITIONS,
    decay_bases: Sequence[float] = DECAY_BASES,
    decay_deltas: Sequence[int] = DECAY_DELTAS,
    decay_q_count: int = DECAY_Q_COUNT,
) -> dict[str, object]:
    """RoPE의 노름 보존·역회전·닫힌 공식·이동 불변성·장기 감쇠를 잰다."""
    rng = random.Random(seed)

    def random_vector() -> list[float]:
        return [rng.gauss(0.0, 1.0) for _ in range(d_model)]

    # (a) 노름 보존과 역회전
    max_norm_error = 0.0
    max_inverse_error = 0.0
    for _ in range(samples):
        x = random_vector()
        position = rng.randrange(0, 2048)
        rotated = rotate_vector(x, position, base)
        max_norm_error = max(max_norm_error, abs(_dot(rotated, rotated) - _dot(x, x)))
        restored = rotate_vector_inverse(rotated, position, base)
        max_inverse_error = max(max_inverse_error, max(abs(a - b) for a, b in zip(restored, x)))
    norm_and_inverse = {
        "samples": samples,
        "max_squared_norm_error": max_norm_error,
        "max_inverse_component_error": max_inverse_error,
    }

    # (b) 회전 내적 vs 닫힌 공식 q · R(m-n) k
    formula_max_error = 0.0
    formula_example = None
    for _ in range(formula_trials):
        q = random_vector()
        k = random_vector()
        pos_q = rng.randrange(0, 1024)
        pos_k = rng.randrange(0, 1024)
        direct = rope_dot(q, k, pos_q, pos_k, base)
        closed = rope_relative_score(q, k, pos_q - pos_k, base)
        formula_max_error = max(formula_max_error, abs(direct - closed))
        if formula_example is None:
            formula_example = {
                "pos_q": pos_q,
                "pos_k": pos_k,
                "delta": pos_q - pos_k,
                "direct_dot": direct,
                "closed_form": closed,
                "abs_error": abs(direct - closed),
            }
    formula = {
        "trials": formula_trials,
        "max_abs_error": formula_max_error,
        "example": formula_example,
    }

    # (c) 이동 불변성: 같은 delta = 4, 절대 위치만 s만큼 민다
    q = random_vector()
    k = random_vector()
    max_shift = max(shift_positions) + shift_delta
    pe = sinusoidal_encoding(max_shift + 1, d_model, base)
    shift_rows: list[dict[str, object]] = []
    for s in shift_positions:
        m = s + shift_delta
        n = s
        rope_score = rope_dot(q, k, m, n, base)
        additive_score = _dot([a + b for a, b in zip(q, pe[m])], [a + b for a, b in zip(k, pe[n])])
        shift_rows.append(
            {
                "shift": s,
                "pos_q": m,
                "pos_k": n,
                "rope_score": rope_score,
                "sinusoidal_additive_score": additive_score,
                "sinusoidal_pe_dot": _dot(pe[m], pe[n]),
            }
        )
    rope_scores = [row["rope_score"] for row in shift_rows]
    additive_scores = [row["sinusoidal_additive_score"] for row in shift_rows]
    pe_dots = [row["sinusoidal_pe_dot"] for row in shift_rows]
    shift_invariance = {
        "delta": shift_delta,
        "shifts": list(shift_positions),
        "closed_form_score": rope_relative_score(q, k, shift_delta, base),
        "rows": shift_rows,
        "rope_range": max(rope_scores) - min(rope_scores),
        "rope_std": std(rope_scores),
        "additive_range": max(additive_scores) - min(additive_scores),
        "additive_std": std(additive_scores),
        "sinusoidal_pe_dot_range": max(pe_dots) - min(pe_dots),
        "sinusoidal_pe_dot_std": std(pe_dots),
        "additive_shift_delta": shift_delta,
    }

    # (d) 장기 감쇠: q와 delta칸 회전한 q의 코사인 유사도 (base별)
    qs = [random_vector() for _ in range(decay_q_count)]
    decay_series: dict[str, dict[str, object]] = {}
    for decay_base in decay_bases:
        angles = sinusoidal_angles(d_model, decay_base)
        theory: list[float] = []
        measured: list[float] = []
        identity_error = 0.0
        for delta in decay_deltas:
            t_val = sum(math.cos(delta * angle) for angle in angles) / (d_model // 2)
            theory.append(t_val)
            measured.append(mean([rope_self_similarity(vec, delta, decay_base) for vec in qs]))
            # q · R(delta) q == sum_i (q_{2i}^2 + q_{2i+1}^2) cos(delta * theta_i) 항등식
            for vec in qs[:16]:
                lhs = _dot(vec, rotate_vector(vec, delta, decay_base))
                rhs = sum(
                    (vec[2 * i] ** 2 + vec[2 * i + 1] ** 2) * math.cos(delta * angles[i])
                    for i in range(d_model // 2)
                )
                identity_error = max(identity_error, abs(lhs - rhs))

        def first_below(threshold: float) -> int | None:
            for delta, value in zip(decay_deltas, theory):
                if abs(value) < threshold:
                    return delta
            return None

        key = ("base_" + str(int(decay_base))) if float(decay_base).is_integer() else f"base_{decay_base}"
        decay_series[key] = {
            "base": decay_base,
            "deltas": list(decay_deltas),
            "theory_similarity": theory,
            "measured_similarity": measured,
            "max_abs_theory_vs_measured": max(abs(a - b) for a, b in zip(theory, measured)),
            "identity_max_abs_error": identity_error,
            "first_delta_abs_below_0.5": first_below(0.5),
            "first_delta_abs_below_0.1": first_below(0.1),
            "similarity_at": {
                str(delta): theory[decay_deltas.index(delta)]
                for delta in decay_deltas
                if delta in (1, 16, 64, 128, 256)
            },
        }

    # (e) sinusoidal PE의 위치 간 코사인 유사도 == RoPE 자기 유사도 이론 곡선
    default_angles = sinusoidal_angles(d_model, base)
    sinus_vs_rope_error = 0.0
    for delta in decay_deltas:
        sinusoidal_curve = sinusoidal_similarity(d_model, delta, base)
        rope_theory = sum(math.cos(delta * angle) for angle in default_angles) / (d_model // 2)
        sinus_vs_rope_error = max(sinus_vs_rope_error, abs(sinusoidal_curve - rope_theory))
    measured_sinusoidal_curve = []
    sampled_pe = pe[0]
    for delta in decay_deltas:
        if delta == 0:
            measured_sinusoidal_curve.append(1.0)
        else:
            # PE(p)·PE(p+delta) = 이론값, p=0과 p=17 둘 다 확인
            measured_sinusoidal_curve.append(_dot(sampled_pe, pe[delta]) / (d_model // 2))
    sinusoidal_rope_kernel = {
        "max_abs_error_analytic": sinus_vs_rope_error,
        "theory_similarity": [sinusoidal_similarity(d_model, delta, base) for delta in decay_deltas],
        "measured_pe_cosine": measured_sinusoidal_curve,
        "max_abs_error_measured_vs_theory": max(
            abs(a - b)
            for a, b in zip(
                measured_sinusoidal_curve,
                [sinusoidal_similarity(d_model, delta, base) for delta in decay_deltas],
            )
        ),
    }

    return {
        "description": "Rotary Position Embedding (RoPE): norm/inverse, closed-form relative score, shift invariance, long-term decay",
        "config": {
            "d_model": d_model,
            "base": base,
            "seed": seed,
            "samples": samples,
            "formula_trials": formula_trials,
            "shift_delta": shift_delta,
            "shift_positions": list(shift_positions),
            "decay_bases": list(decay_bases),
            "decay_deltas": list(decay_deltas),
            "decay_q_count": decay_q_count,
        },
        "norm_and_inverse": norm_and_inverse,
        "formula_equivalence": formula,
        "shift_invariance": shift_invariance,
        "long_term_decay": decay_series,
        "sinusoidal_vs_rope_kernel": sinusoidal_rope_kernel,
    }


# ---------------------------------------------------------------------------
# [3] 상대 오프셋 attention 학습
# ---------------------------------------------------------------------------
def uniform_ce(length: int, offset: int) -> float:
    """점수가 모두 같을 때(균일 attention)의 평균 교차 엔트로피."""
    if offset < 1 or offset >= length:
        raise ValueError("offset은 1 이상 length 미만이어야 합니다")
    return mean([math.log(i + 1) for i in range(offset, length)])


def run_offset_attention_experiment(
    d_model: int = PROBE_D_MODEL,
    train_length: int = TRAIN_LENGTH,
    offset: int = OFFSET,
    eval_lengths: Sequence[int] = EVAL_LENGTHS,
    seeds: Sequence[int] = PROBE_SEEDS,
    steps: int = PROBE_STEPS,
    learning_rate: float = PROBE_LR,
    eval_every: int = PROBE_EVAL_EVERY,
    base: float = PROPS_BASE,
    kernel_seed: int = KERNEL_SEED,
    kernel_schemes: Sequence[str] = KERNEL_SCHEMES,
) -> dict[str, object]:
    """다섯 인코딩 방식으로 위치 전용 head를 학습하고 길이별 평가를 집계한다."""
    kernel_heads: dict[str, PositionOnlyHead] = {}
    scheme_output: dict[str, object] = {}

    for scheme in SCHEMES:
        runs: list[dict[str, object]] = []
        for seed in seeds:
            trained = train_head(
                scheme,
                d_model,
                train_length,
                offset,
                seed,
                steps=steps,
                learning_rate=learning_rate,
                eval_every=eval_every,
                base=base,
            )
            head = trained["head"]
            assert isinstance(head, PositionOnlyHead)
            if seed == kernel_seed and scheme in kernel_schemes:
                kernel_heads[scheme] = head
            eval_by_length: dict[int, dict[str, float]] = {}
            for length in eval_lengths:
                if scheme == "learned_absolute" and length > train_length:
                    continue
                evaluation = head.evaluate(length, offset)
                eval_by_length[length] = {
                    "ce": evaluation["ce"],  # type: ignore[dict-item]
                    "accuracy": evaluation["accuracy"],  # type: ignore[dict-item]
                    "mean_target_weight": evaluation["mean_target_weight"],  # type: ignore[dict-item]
                }
            runs.append(
                {
                    "seed": seed,
                    "parameter_count": trained["parameter_count"],
                    "history": trained["history"],
                    "eval": eval_by_length,
                }
            )

        # 학습 곡선 집계
        history_steps = [row["step"] for row in runs[0]["history"]]  # type: ignore[index]
        curve: dict[str, list[float]] = {
            "ce_mean": [],
            "ce_std": [],
            "accuracy_mean": [],
            "accuracy_std": [],
            "mean_target_weight_mean": [],
        }
        for idx in range(len(history_steps)):
            ce_values = [run["history"][idx]["ce"] for run in runs]  # type: ignore[index]
            acc_values = [run["history"][idx]["accuracy"] for run in runs]  # type: ignore[index]
            tw_values = [run["history"][idx]["mean_target_weight"] for run in runs]  # type: ignore[index]
            curve["ce_mean"].append(mean(ce_values))
            curve["ce_std"].append(std(ce_values))
            curve["accuracy_mean"].append(mean(acc_values))
            curve["accuracy_std"].append(std(acc_values))
            curve["mean_target_weight_mean"].append(mean(tw_values))

        eval_agg: dict[str, object] = {}
        available_lengths = sorted({length for run in runs for length in run["eval"]})  # type: ignore[union-attr]
        for length in available_lengths:
            subset = [run for run in runs if length in run["eval"]]  # type: ignore[operator]
            entry: dict[str, object] = {}
            for metric in ("ce", "accuracy", "mean_target_weight"):
                values = [run["eval"][length][metric] for run in subset]  # type: ignore[index]
                entry[f"{metric}_mean"] = mean(values)
                entry[f"{metric}_std"] = std(values)
            entry["seeds"] = [
                {
                    "seed": run["seed"],
                    **run["eval"][length],  # type: ignore[index]
                }
                for run in subset
            ]
            eval_agg[str(length)] = entry

        scheme_output[scheme] = {
            "label": SCHEME_LABELS[scheme],
            "parameter_count": runs[0]["parameter_count"],
            "extrapolation_supported": scheme != "learned_absolute",
            "history": {"steps": history_steps, **curve},
            "eval": eval_agg,
        }

    # 진단: 길이 32에서 학습된 점수 커널이 절대 위치에 따라 흔들리는지
    diag_length = max(eval_lengths)
    kernel_diagnostic: dict[str, object] = {
        "seed": kernel_seed,
        "length": diag_length,
        "offset": offset,
        "schemes": {},
    }
    for scheme, head in kernel_heads.items():
        evaluation = head.evaluate(diag_length, offset)
        kernel_diagnostic["schemes"][scheme] = {  # type: ignore[index]
            "kernel": score_kernel(head, diag_length, offset),
            "accuracy_by_position": [
                {
                    "query_position": row["query_position"],
                    "correct": row["correct"],
                    "weight_on_target": row["weight_on_target"],
                }
                for row in evaluation["per_position"]  # type: ignore[union-attr]
            ],
            "accuracy": evaluation["accuracy"],
            "ce": evaluation["ce"],
        }

    return {
        "description": "Relative-offset attention probe (position-only head): train length 8, evaluate 8/16/24/32",
        "config": {
            "d_model": d_model,
            "train_length": train_length,
            "offset": offset,
            "eval_lengths": list(eval_lengths),
            "seeds": list(seeds),
            "steps": steps,
            "learning_rate": learning_rate,
            "eval_every": eval_every,
            "base": base,
            "optimizer": "Adam(beta1=0.9, beta2=0.999, eps=1e-8)",
            "uniform_ce_reference": {str(length): uniform_ce(length, offset) for length in eval_lengths},
        },
        "schemes": scheme_output,
        "kernel_diagnostic": kernel_diagnostic,
    }


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main() -> None:
    print("[1] Sinusoidal PE 구조 실험 ...")
    sinusoidal_result = run_sinusoidal_experiment()
    spectrum = sinusoidal_result["spectrum"]
    print(
        f"    d_model {PROPS_D_MODEL}, base {PROPS_BASE:g}: "
        f"파장 최소 {spectrum['min_wavelength']:.2f} / 최대 {spectrum['max_wavelength']:.1f}, "
        f"파장 ≤ 256인 쌍 {spectrum['wavelength_counts_le']['256']}/{PROPS_D_MODEL // 2}"
    )
    identity = sinusoidal_result["relative_dot_identity"]
    print(f"    상대 내적 항등식 최대 오차 {max(row['max_abs_error'] for row in identity):.3e}")
    pairwise = sinusoidal_result["pairwise"]
    print(
        f"    위치 0..255 최대 코사인 유사도 {pairwise['max_cosine_between_distinct']:.4f}"
        f" (delta {pairwise['max_cosine_delta']}), 최소 거리 {pairwise['min_euclidean_distance']:.4f}"
    )

    print("[2] RoPE 성질 실험 ...")
    rope_result = run_rope_experiment()
    print(
        f"    닫힌 공식 최대 오차 {rope_result['formula_equivalence']['max_abs_error']:.3e}, "
        f"역회전 최대 오차 {rope_result['norm_and_inverse']['max_inverse_component_error']:.3e}"
    )
    shift = rope_result["shift_invariance"]
    print(
        f"    이동 불변성: RoPE 범위 {shift['rope_range']:.3e}, "
        f"sinusoidal 덧셈 점수 범위 {shift['additive_range']:.3f} (PE·PE 항 범위 {shift['sinusoidal_pe_dot_range']:.3e})"
    )
    for key, series in rope_result["long_term_decay"].items():
        print(
            f"    장기 감쇠 {key}: S(1)={series['similarity_at']['1']:.4f}, "
            f"S(64)={series['similarity_at']['64']:.4f}, S(256)={series['similarity_at']['256']:.4f}, "
            f"|S|<0.1 첫 delta {series['first_delta_abs_below_0.1']}"
        )

    print("[3] 상대 오프셋 attention 학습 (길이 8 → 16/24/32) ...")
    probe_result = run_offset_attention_experiment()
    for scheme, info in probe_result["schemes"].items():
        parts = []
        for length in EVAL_LENGTHS:
            entry = info["eval"].get(str(length))
            if entry is None:
                parts.append(f"L{length}: —")
            else:
                parts.append(
                    f"L{length}: CE {entry['ce_mean']:.3f}, acc {entry['accuracy_mean']:.3f}"
                )
        print(f"    {scheme:17s} P={info['parameter_count']:5d} | " + " | ".join(parts))

    payload = {
        "sinusoidal_experiment": sinusoidal_result,
        "rope_experiment": rope_result,
        "offset_attention_experiment": probe_result,
    }
    saved = save_results(payload)
    print(f"저장: {os.path.relpath(saved, os.getcwd())}")


if __name__ == "__main__":
    main()
