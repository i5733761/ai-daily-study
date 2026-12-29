"""Day 16 실험 — Mixture of Experts (MoE): top-k 라우팅 · load balancing · capacity · 특화 학습 · 파라미터 산술.

[1] 라우팅 기초 (`routing_basics`)
    - N=1024 토큰, d=16, E=8, gate W ~ N(0, 1/d). 로짓·확률·top-k(k=1,2,4) 배정.
    - 토큰별 부하 분포: 최대 점유율, 유효 expert 수 exp(H), 정규화 엔트로피, CV, aux.
    - 한 expert에 bias b를 더해(b=0..8) 점유율이 1/E → 1로 쏠리는 동안 aux가 1 → E로 커지는지.
    - gate가 정확히 0이면(모든 로짓 0) 동점 tie-break로 전부 expert 0에 간다 — 그런데
      gate 확률은 균일해서 aux는 1.0 그대로다(aux가 못 잡는 붕괴).

[2] Load-balancing 보조 손실 (`aux_loss`)
    - aux = α·E·Σ f_i·P_i: 균일 라우팅 1.0(최소), 한 곳에 몰리면 E(=8).
      단, f(배정 비율)와 P(평균 확률)가 따로 움직인다는 점을 합성 패턴으로 확인.
    - aux만으로 gate를 학습: 상수 특징을 bias로 써서 expert 0에 70% 쏠린 gate에서 출발,
      60스텝 동안 aux 2.2 → 1.0, 점유율 균일화. 초기 로짓 기울기 부호 확인.

[3] Capacity와 token dropping (`capacity`)
    - C = ceil(cf · N·k / E). 토큰 순서 배정(균일하게 만든 직교 gate)에서 cf=1.0이면
      N=256/1024/4096/16384에서 버림률이 이항분포 꼬리 이론값과 맞고 ~1/√N으로 줄어든다.
    - 무작위 gate(약간 불균형), bias로 쏠린 gate: cf 1.0에서 버림률이 얼마나 커지는지,
      "필요한 capacity factor ≈ E·max_share"가 맞는지.
    - 버리는 정책(first / highest_prob / random) — 버리는 수는 같고 남는 토큰의 확신도가 다르다.
    - expert-choice 라우팅: 각 expert가 상위 C개를 고르면 버림 0, 대신 토큰 커버리지가 줄고
      토큰당 expert 수가 달라진다.

[4] 특화 학습 (`training`)
    - 8차원 입력, 4개 군집(중심 = 1.5·e_c, 잡음 σ=0.3), 군집마다 다른 목표 y = tanh(W_c x + b_c).
    - 비교: dense 8→16→8(280p), dense 8→32→8(552p), MoE E=4(d_h=12, 총 880p / 활성 244p)
      top-1 α ∈ {0, 0.01, 0.05, 0.2}, top-2 α=0.05. 300스텝, 배치 32, Adam lr 0.01, 시드 3개.
    - 지표: 평가 MSE, 라우팅 순도(다수 expert 점유율), 1:1 순열 정확도, NMI, expert 점유율.
    - 붕괴 초기화: expert 0의 gate 행을 크게(4/√d) 두어 처음에 ~92%가 expert 0로 쏠린 상태에서
      α=0은 그대로 붕괴 유지(≈97%, dead expert), α>0은 균형을 회복하는지.

[5] 파라미터 · 메모리 · 통신 산술 (`efficiency`)
    - 7B급 dense(Llama 규격) vs Mixtral 8×7B 규격(E=8, top-2, GQA): 총 파라미터 / 활성 파라미터,
      fp16 메모리, expert 비중, 토큰당 all-to-all dispatch 바이트.
    - E ∈ {2..128}, top-k ∈ {1,2,4}에서 총 파라미터 vs 활성 파라미터(활성 비율, 희소성 배수).
    - Mixtral 규격 capacity 표(N=1024/8192, cf=1.0/1.25).

실행:
    python3 day16/experiment.py
"""

from __future__ import annotations

import itertools
import json
import math
import os
import random
import statistics
import sys
import time

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:  # 스크립트로 단독 실행될 때 day05/day16을 찾기 위해
    sys.path.insert(0, _ROOT)

try:  # 패키지로 import 될 때
    from . import moe
except ImportError:  # 폴더 안에서 단독 실행될 때
    import moe  # type: ignore[no-redef]

from day05.experiment import Adam  # type: ignore[import-not-found]  # Day 05의 Adam 재사용

RESULT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "day16_results.json")

# ---------------------------------------------------------------------------
# 실험 기본 설정
# ---------------------------------------------------------------------------
ROUTING_TOKENS = 1024
ROUTING_DMODEL = 16
NUM_EXPERTS = 8
ROUTING_TOP_K = (1, 2, 4)
ROUTING_SKEW = (0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0)
ROUTING_SEED = 2026

AUX_TOKENS = 512
AUX_DMODEL = 8
AUX_STEPS = 60
AUX_LR = 0.5
AUX_SEED = 7
AUX_BIAS = (1.5, 0.3)  # 상수 특징(마지막 열)에 대한 expert 0, 1 bias

CAP_TOKENS = (256, 1024, 4096, 16384)
CAP_FACTORS = (1.0, 1.1, 1.25, 1.5, 2.0, 3.0)
CAP_DMODEL = 16
CAP_SEED = 2026
CAP_SKEW_BIAS = (1.5, 0.7, 0.2, -0.1, -0.4, -0.6, -0.7, -0.9)

TRAIN_DMODEL = 8
TRAIN_CLUSTERS = 4
TRAIN_NOISE = 0.30
TRAIN_CENTER_SCALE = 1.5
TRAIN_TASK_SEED = 2026
TRAIN_STEPS = 300
TRAIN_BATCH = 32
TRAIN_LR = 0.01
TRAIN_EVAL_EVERY = 50
TRAIN_SEEDS = (0, 1, 2)
TRAIN_PER_CLUSTER = 150
TEST_PER_CLUSTER = 100
TRAIN_MOE_HIDDEN = 12
TRAIN_DENSE_HIDDEN = (16, 32)
COLLAPSED_GATE_SCALE = 4.0

DEFAULT_CONFIGS = (
    {"name": "dense_h16", "kind": "dense", "hidden": 16},
    {"name": "dense_h32", "kind": "dense", "hidden": 32},
    {"name": "moe_top1_a0", "kind": "moe", "alpha": 0.0, "top_k": 1, "renormalize": False},
    {"name": "moe_top1_a0.01", "kind": "moe", "alpha": 0.01, "top_k": 1, "renormalize": False},
    {"name": "moe_top1_a0.05", "kind": "moe", "alpha": 0.05, "top_k": 1, "renormalize": False},
    {"name": "moe_top1_a0.2", "kind": "moe", "alpha": 0.2, "top_k": 1, "renormalize": False},
    {"name": "moe_top2_a0.05", "kind": "moe", "alpha": 0.05, "top_k": 2, "renormalize": True},
)
COLLAPSED_CONFIGS = (
    {"name": "collapsed_a0", "alpha": 0.0},
    {"name": "collapsed_a0.01", "alpha": 0.01},
    {"name": "collapsed_a0.05", "alpha": 0.05},
    {"name": "collapsed_a0.2", "alpha": 0.2},
)
HEATMAP_CONFIG = "moe_top1_a0.05"

EFF_ARCHS = (
    {
        "key": "llama_7b_dense",
        "name": "7B급 Llama 규격 (d=4096, 32층, d_ff=11008, MHA 32헤드, 어휘 32000, SwiGLU, E=1)",
        "d_model": 4096,
        "n_layers": 32,
        "d_ff": 11008,
        "vocab": 32000,
        "n_heads": 32,
        "n_kv_heads": 32,
        "num_experts": 1,
        "top_k": 1,
    },
    {
        "key": "switch_7b_e8_top1",
        "name": "Switch 7B급 (d=4096, 32층, d_ff=11008, GQA 32헤드/8 KV, 어휘 32000, E=8, top-1)",
        "d_model": 4096,
        "n_layers": 32,
        "d_ff": 11008,
        "vocab": 32000,
        "n_heads": 32,
        "n_kv_heads": 8,
        "num_experts": 8,
        "top_k": 1,
    },
    {
        "key": "mixtral_8x7b",
        "name": "Mixtral 8×7B 규격 (d=4096, 32층, d_ff=14336, GQA 32헤드/8 KV, 어휘 32000, E=8, top-2)",
        "d_model": 4096,
        "n_layers": 32,
        "d_ff": 14336,
        "vocab": 32000,
        "n_heads": 32,
        "n_kv_heads": 8,
        "num_experts": 8,
        "top_k": 2,
    },
)
EFF_SWEEP_BASE = {
    "d_model": 4096,
    "n_layers": 32,
    "d_ff": 11008,
    "vocab": 32000,
    "n_heads": 32,
    "n_kv_heads": 8,
}
EFF_SWEEP_EXPERTS = (2, 4, 8, 16, 32, 64, 128)
EFF_SWEEP_TOP_K = (1, 2, 4)
EFF_ELEM_BYTES = 2  # fp16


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


def save_results(payload: dict, path: str = RESULT_PATH) -> str:
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(_clean(payload), handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    return path


def load_results(path: str = RESULT_PATH) -> dict:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def mean(values: list[float]) -> float:
    if not values:
        raise ValueError("빈 리스트의 평균은 없습니다")
    return sum(values) / len(values)


def std(values: list[float]) -> float:
    if not values:
        raise ValueError("빈 리스트의 표준편차는 없습니다")
    if len(values) == 1:
        return 0.0
    mu = mean(values)
    return math.sqrt(sum((v - mu) ** 2 for v in values) / len(values))


def randn_matrix(rows: int, cols: int, rng: random.Random, std_dev: float = 1.0) -> list[list[float]]:
    return [[rng.gauss(0.0, std_dev) for _ in range(cols)] for _ in range(rows)]


def gram_schmidt(rows: list[list[float]]) -> list[list[float]]:
    """행들을 정규직교화한다(직교 gate: 모든 expert 로짓이 같은 분포)."""
    out: list[list[float]] = []
    for row in rows:
        v = row[:]
        for u in out:
            dot = sum(a * b for a, b in zip(v, u))
            v = [a - dot * b for a, b in zip(v, u)]
        norm = math.sqrt(sum(a * a for a in v))
        if norm == 0.0:
            raise ValueError("영벡터는 정규직교화할 수 없습니다")
        out.append([a / norm for a in v])
    return out


def mutual_information_nmi(
    cluster_labels: list[int],
    expert_labels: list[int],
    num_clusters: int,
    num_experts: int,
) -> float:
    """군집 ↔ expert 배정의 정규화 상호정보량 NMI = I(C;E) / sqrt(H(C)·H(E))."""
    n = len(cluster_labels)
    if n != len(expert_labels) or n == 0:
        raise ValueError("두 라벨 벡터의 길이가 같고 0보다 커야 합니다")
    joint = [[0] * num_experts for _ in range(num_clusters)]
    for c, e in zip(cluster_labels, expert_labels):
        joint[c][e] += 1
    p_c = [sum(row) / n for row in joint]
    p_e = [sum(joint[c][e] for c in range(num_clusters)) / n for e in range(num_experts)]
    h_c = -sum(p * math.log(p) for p in p_c if p > 0)
    h_e = -sum(p * math.log(p) for p in p_e if p > 0)
    if h_c <= 0 or h_e <= 0:
        return 0.0
    mi = 0.0
    for c in range(num_clusters):
        for e in range(num_experts):
            if joint[c][e] == 0:
                continue
            p_ce = joint[c][e] / n
            mi += p_ce * math.log(p_ce / (p_c[c] * p_e[e]))
    return max(0.0, mi) / math.sqrt(h_c * h_e)


def best_permutation_accuracy(confusion: list[list[int]]) -> float:
    """행=군집, 열=expert인 혼동행렬에서 1:1 순열 매칭 최대 정확도(군집 수 ≤ 8)."""
    num_clusters = len(confusion)
    num_experts = len(confusion[0])
    if num_clusters > num_experts:
        raise ValueError("군집 수가 expert 수보다 많습니다")
    total = sum(sum(row) for row in confusion)
    if total == 0:
        return 0.0
    best = 0
    for perm in itertools.permutations(range(num_experts), num_clusters):
        correct = sum(confusion[c][perm[c]] for c in range(num_clusters))
        if correct > best:
            best = correct
    return best / total


# ---------------------------------------------------------------------------
# [1] 라우팅 기초
# ---------------------------------------------------------------------------
def routing_basics_experiment(
    num_tokens: int = ROUTING_TOKENS,
    d_model: int = ROUTING_DMODEL,
    num_experts: int = NUM_EXPERTS,
    top_k_values: tuple[int, ...] = ROUTING_TOP_K,
    skew_values: tuple[float, ...] = ROUTING_SKEW,
    seed: int = ROUTING_SEED,
) -> dict[str, object]:
    rng = random.Random(seed)
    X = randn_matrix(num_tokens, d_model, rng)
    gate = randn_matrix(num_experts, d_model, rng, 1.0 / math.sqrt(d_model))
    probs, _indices0, _ = moe.gate_route(gate, X, top_k=1, renormalize=False)
    logits = [[sum(x * w for x, w in zip(row, gate[e])) for e in range(num_experts)] for row in X]

    by_top_k: list[dict[str, object]] = []
    for k in top_k_values:
        indices, weights = moe.select_top_k(probs, k, renormalize=True)
        counts = moe.load_counts(indices, num_experts)
        metrics = moe.load_metrics(counts, probs, indices)
        selected_mass = sum(
            sum(probs[t][e] for e in indices[t]) for t in range(num_tokens)
        ) / num_tokens
        if k > 1:
            weight_entropy = mean([
                -sum(w * math.log(w) for w in row if w > 0) / math.log(k) for row in weights
            ])
        else:
            weight_entropy = 1.0
        by_top_k.append(
            {
                "top_k": k,
                "assignments": num_tokens * k,
                "mean_top1_prob": mean([max(row) for row in probs]),
                "mean_selected_mass": selected_mass,
                "weight_sum_mean": mean([sum(row) for row in weights]),
                "weight_norm_entropy": weight_entropy,
                "counts": metrics["counts"],
                "shares": metrics["shares"],
                "max_share": metrics["max_share"],
                "effective_experts": metrics["effective_experts"],
                "normalized_entropy": metrics["normalized_entropy"],
                "cv": metrics["cv"],
                "aux": metrics["aux"],
            }
        )

    skew_sweep: list[dict[str, object]] = []
    for bias in skew_values:
        biased_logits = [[row[0] + bias] + row[1:] for row in logits]
        biased_probs = [moe.softmax(row) for row in biased_logits]
        indices, _ = moe.select_top_k(biased_probs, 1, renormalize=False)
        metrics = moe.load_metrics(moe.load_counts(indices, num_experts), biased_probs, indices)
        skew_sweep.append(
            {
                "bias": bias,
                "expert0_share": metrics["shares"][0],
                "max_share": metrics["max_share"],
                "effective_experts": metrics["effective_experts"],
                "aux": metrics["aux"],
                "shares": metrics["shares"],
                "counts": metrics["counts"],
            }
        )

    zero_probs = [[1.0 / num_experts] * num_experts for _ in range(num_tokens)]
    zero_indices, _ = moe.select_top_k(zero_probs, 1, renormalize=False)
    zero_metrics = moe.load_metrics(
        moe.load_counts(zero_indices, num_experts), zero_probs, zero_indices
    )
    zero_gate = {
        "counts": zero_metrics["counts"],
        "shares": zero_metrics["shares"],
        "max_share": zero_metrics["max_share"],
        "effective_experts": zero_metrics["effective_experts"],
        "aux": zero_metrics["aux"],
    }

    return {
        "setup": {
            "num_tokens": num_tokens,
            "d_model": d_model,
            "num_experts": num_experts,
            "gate_init": "N(0, 1/d)",
            "seed": seed,
            "mean_logit_std": mean([std(row) for row in logits]),
        },
        "by_top_k": by_top_k,
        "skew_sweep": skew_sweep,
        "zero_gate": zero_gate,
    }


# ---------------------------------------------------------------------------
# [2] Load-balancing 보조 손실
# ---------------------------------------------------------------------------
def _aux_pattern_examples(num_experts: int, examples: int = 64) -> list[dict[str, object]]:
    """합성 패턴으로 aux의 정의역을 확인: f(배정 비율)와 P(평균 확률)."""
    e = num_experts
    patterns: list[tuple[str, list[list[float]], list[list[int]]]] = []
    # (1) 완전 균일: f_i = P_i = 1/E → aux = 1
    uniform_probs = [[1.0 / e] * e for _ in range(examples)]
    balanced_indices = [[t % e] for t in range(examples)]
    patterns.append(("uniform_balanced", uniform_probs, balanced_indices))
    # (2) 확률은 균일한데 배정은 전부 expert 0 (동점 tie-break 붕괴) → f_0=1, P_i=1/E → aux = 1
    collapsed_indices = [[0] for _ in range(examples)]
    patterns.append(("uniform_probs_collapsed_assign", uniform_probs, collapsed_indices))
    # (3) 확률도 배정도 expert 0에 몰림 → f_0=P_0=1 → aux = E
    onehot_probs = [[1.0] + [0.0] * (e - 1) for _ in range(examples)]
    patterns.append(("collapsed_both", onehot_probs, collapsed_indices))
    # (4) 배정은 expert 0에 몰렸는데 gate는 반반(0.5, 0.5) → f_0=1, P_0=0.5 → aux = E/2
    half_probs = [[0.5, 0.5] + [0.0] * (e - 2) for _ in range(examples)]
    patterns.append(("concentrated_assign_split_prob", half_probs, collapsed_indices))
    out: list[dict[str, object]] = []
    for name, probs, indices in patterns:
        metrics = moe.load_metrics(moe.load_counts(indices, e), probs, indices)
        out.append(
            {
                "name": name,
                "aux": metrics["aux"],
                "max_share": metrics["max_share"],
                "effective_experts": metrics["effective_experts"],
                "mean_gate_prob_expert0": metrics["mean_gate_probs"][0],
            }
        )
    return out


def aux_loss_experiment(
    num_tokens: int = AUX_TOKENS,
    d_model: int = AUX_DMODEL,
    num_experts: int = NUM_EXPERTS,
    steps: int = AUX_STEPS,
    lr: float = AUX_LR,
    seed: int = AUX_SEED,
) -> dict[str, object]:
    rng = random.Random(seed)
    X_base = randn_matrix(num_tokens, d_model, rng)
    X = [row + [1.0] for row in X_base]  # 마지막 열 = 상수 1 (gate bias 역할)
    d_aug = d_model + 1
    gate = [
        [rng.gauss(0.0, 1.0 / math.sqrt(d_model)) for _ in range(d_model)] + [0.0]
        for _ in range(num_experts)
    ]
    gate[0][-1] = AUX_BIAS[0]
    if num_experts > 1 and len(AUX_BIAS) > 1:
        gate[1][-1] = AUX_BIAS[1]

    trajectory: list[dict[str, object]] = []
    initial_logit_grad: list[float] = []
    for step in range(steps + 1):
        probs, indices, _ = moe.gate_route(gate, X, top_k=1, renormalize=False)
        counts = moe.load_counts(indices, num_experts)
        metrics = moe.load_metrics(counts, probs, indices)
        if step == 0:
            grad_p = moe.aux_grad_per_token(probs, indices, 1.0)
            gz_sum = [0.0] * num_experts
            for t in range(num_tokens):
                p = probs[t]
                gp = grad_p[t]
                dot_pg = sum(p[i] * gp[i] for i in range(num_experts))
                for i in range(num_experts):
                    gz_sum[i] += p[i] * (gp[i] - dot_pg)
            initial_logit_grad = [g / num_tokens for g in gz_sum]
        if step % max(1, steps // 12) == 0 or step == steps:
            trajectory.append(
                {
                    "step": step,
                    "aux": metrics["aux"],
                    "share0": metrics["shares"][0],
                    "max_share": metrics["max_share"],
                    "effective_experts": metrics["effective_experts"],
                    "normalized_entropy": metrics["normalized_entropy"],
                    "shares": metrics["shares"],
                }
            )
        if step == steps:
            break
        grad_gate = moe.aux_gate_gradient(probs, indices, X, alpha=1.0)
        for i in range(num_experts):
            row = gate[i]
            grow = grad_gate[i]
            for j in range(d_aug):
                row[j] -= lr * grow[j]

    return {
        "setup": {
            "num_tokens": num_tokens,
            "d_model": d_model,
            "num_experts": num_experts,
            "steps": steps,
            "lr": lr,
            "seed": seed,
            "bias": list(AUX_BIAS),
            "note": "상수 특징 1을 마지막 열에 붙여 expert 0,1에 bias를 준 것과 같게 함",
        },
        "patterns": _aux_pattern_examples(num_experts),
        "trajectory": trajectory,
        "initial_logit_grad": initial_logit_grad,
        "final_aux": trajectory[-1]["aux"],
        "final_share0": trajectory[-1]["share0"],
    }


# ---------------------------------------------------------------------------
# [3] Capacity · token dropping · expert-choice
# ---------------------------------------------------------------------------
def _make_gate_probs(
    kind: str,
    num_tokens: int,
    d_model: int,
    num_experts: int,
    rng: random.Random,
    bias: tuple[float, ...] | None = None,
) -> list[list[float]]:
    rows = [[rng.gauss(0.0, 1.0) for _ in range(d_model)] for _ in range(num_experts)]
    if kind == "orthogonal":
        gate = gram_schmidt(rows)
    else:
        scale = 1.0 / math.sqrt(d_model)
        gate = [[v * scale for v in row] for row in rows]
    X = randn_matrix(num_tokens, d_model, rng)
    probs: list[list[float]] = []
    for x in X:
        logits = [sum(x[j] * gate[e][j] for j in range(d_model)) for e in range(num_experts)]
        if bias is not None:
            logits = [z + b for z, b in zip(logits, bias)]
        probs.append(moe.softmax(logits))
    return probs


def capacity_experiment(
    num_tokens_list: tuple[int, ...] = CAP_TOKENS,
    num_experts: int = NUM_EXPERTS,
    d_model: int = CAP_DMODEL,
    cap_factors: tuple[float, ...] = CAP_FACTORS,
    seed: int = CAP_SEED,
) -> dict[str, object]:
    gate_types = (
        ("orthogonal", None),
        ("random", None),
        ("skew", CAP_SKEW_BIAS),
    )
    gates: dict[str, list[dict[str, object]]] = {name: [] for name, _ in gate_types}
    for name, bias in gate_types:
        for n in num_tokens_list:
            rng = random.Random(seed)
            probs = _make_gate_probs(name, n, d_model, num_experts, rng, bias)
            indices, _ = moe.select_top_k(probs, 1, renormalize=False)
            counts = moe.load_counts(indices, num_experts)
            metrics = moe.load_metrics(counts, probs, indices)
            needed_factor = max(counts) / (n / num_experts)
            drops: list[dict[str, object]] = []
            for cf in cap_factors:
                capacity = moe.compute_capacity(n, num_experts, 1, cf)
                dispatch = moe.token_choice_dispatch(indices, probs, capacity, "first")
                row = {
                    "capacity_factor": cf,
                    "capacity": capacity,
                    "drop_rate": dispatch["drop_rate"],
                    "drop_total": dispatch["drop_total"],
                    "tokens_fully_dropped_rate": dispatch["tokens_fully_dropped_rate"],
                }
                if name == "orthogonal":
                    overflow = moe.binomial_overflow_expectation(n, 1.0 / num_experts, capacity)
                    row["theory_drop_rate"] = num_experts * overflow / n
                drops.append(row)
            gates[name].append(
                {
                    "num_tokens": n,
                    "counts": metrics["counts"],
                    "shares": metrics["shares"],
                    "max_share": metrics["max_share"],
                    "effective_experts": metrics["effective_experts"],
                    "normalized_entropy": metrics["normalized_entropy"],
                    "aux": metrics["aux"],
                    "needed_capacity_factor": needed_factor,
                    "e_times_max_share": num_experts * metrics["max_share"],
                    "drops": drops,
                }
            )

    # 버리기 정책 비교 — skew gate, N=1024, cf=1.0
    policy_tokens = min(1024, max(num_tokens_list))
    rng = random.Random(seed)
    probs = _make_gate_probs("skew", policy_tokens, d_model, num_experts, rng, CAP_SKEW_BIAS)
    indices, _ = moe.select_top_k(probs, 1, renormalize=False)
    cap1 = moe.compute_capacity(policy_tokens, num_experts, 1, 1.0)
    policy_rows: list[dict[str, object]] = []
    for policy in ("first", "highest_prob", "random"):
        dispatch = moe.token_choice_dispatch(
            indices, probs, cap1, policy, rng=random.Random(seed + 1)
        )
        kept = dispatch["kept"]
        kept_p = [probs[t][indices[t][j]] for t in range(policy_tokens) for j in range(1) if kept[t][j]]
        dropped_p = [
            probs[t][indices[t][j]]
            for t in range(policy_tokens)
            for j in range(1)
            if not kept[t][j]
        ]
        policy_rows.append(
            {
                "policy": policy,
                "capacity": cap1,
                "drop_total": dispatch["drop_total"],
                "drop_rate": dispatch["drop_rate"],
                "tokens_fully_dropped_rate": dispatch["tokens_fully_dropped_rate"],
                "kept_mean_prob": mean(kept_p) if kept_p else 0.0,
                "dropped_mean_prob": mean(dropped_p) if dropped_p else 0.0,
            }
        )

    # expert-choice vs token-choice — orthogonal gate, N=1024
    expert_choice_rows: list[dict[str, object]] = []
    rng = random.Random(seed)
    probs_orth = _make_gate_probs("orthogonal", policy_tokens, d_model, num_experts, rng)
    indices_orth, _ = moe.select_top_k(probs_orth, 1, renormalize=False)
    for cf in (0.5, 1.0, 1.25):
        capacity = moe.compute_capacity(policy_tokens, num_experts, 1, cf)
        ec = moe.expert_choice_route(probs_orth, capacity)
        tc = moe.token_choice_dispatch(indices_orth, probs_orth, capacity, "first")
        expert_choice_rows.append(
            {
                "capacity_factor": cf,
                "capacity": capacity,
                "total_assignments": ec["total_assignments"],
                "coverage_rate": ec["coverage_rate"],
                "mean_experts_per_token": ec["mean_experts_per_token"],
                "max_experts_per_token": ec["max_experts_per_token"],
                "zero_expert_tokens": ec["zero_expert_tokens"],
                "token_choice_drop_rate": tc["drop_rate"],
            }
        )

    return {
        "setup": {
            "num_experts": num_experts,
            "d_model": d_model,
            "top_k": 1,
            "num_tokens_list": list(num_tokens_list),
            "cap_factors": list(cap_factors),
            "seed": seed,
            "skew_bias": list(CAP_SKEW_BIAS),
        },
        "gates": gates,
        "policies": policy_rows,
        "expert_choice": expert_choice_rows,
    }


# ---------------------------------------------------------------------------
# [4] 특화 학습: 군집별 함수 + MoE vs dense
# ---------------------------------------------------------------------------
def make_cluster_task(
    train_per_cluster: int = TRAIN_PER_CLUSTER,
    test_per_cluster: int = TEST_PER_CLUSTER,
    d_model: int = TRAIN_DMODEL,
    num_clusters: int = TRAIN_CLUSTERS,
    noise: float = TRAIN_NOISE,
    center_scale: float = TRAIN_CENTER_SCALE,
    seed: int = TRAIN_TASK_SEED,
) -> dict[str, object]:
    task_rng = random.Random(seed)
    centers = [[center_scale if j == c else 0.0 for j in range(d_model)] for c in range(num_clusters)]
    Wc = [
        randn_matrix(d_model, d_model, task_rng, 1.0 / math.sqrt(d_model))
        for _ in range(num_clusters)
    ]
    bc = [[task_rng.gauss(0.0, 0.2) for _ in range(d_model)] for _ in range(num_clusters)]

    def sample(per_cluster: int, sample_seed: int) -> tuple[list[list[float]], list[list[float]], list[int]]:
        rng = random.Random(sample_seed)
        X: list[list[float]] = []
        Y: list[list[float]] = []
        labels: list[int] = []
        for c in range(num_clusters):
            for _ in range(per_cluster):
                x = [centers[c][j] + rng.gauss(0.0, noise) for j in range(d_model)]
                z = [
                    bc[c][k] + sum(Wc[c][k][j] * x[j] for j in range(d_model))
                    for k in range(d_model)
                ]
                X.append(x)
                Y.append([math.tanh(v) for v in z])
                labels.append(c)
        return X, Y, labels

    X_train, Y_train, cluster_train = sample(train_per_cluster, seed + 1)
    X_test, Y_test, cluster_test = sample(test_per_cluster, seed + 2)
    target_variance = sum(v * v for row in Y_test for v in row) / (len(Y_test) * d_model)
    nearest_center = sum(
        1
        for x, c in zip(X_test, cluster_test)
        if max(range(num_clusters), key=lambda k: sum(centers[k][j] * x[j] for j in range(d_model))) == c
    ) / len(X_test)
    return {
        "X_train": X_train,
        "Y_train": Y_train,
        "cluster_train": cluster_train,
        "X_test": X_test,
        "Y_test": Y_test,
        "cluster_test": cluster_test,
        "target_variance": target_variance,
        "nearest_center_accuracy": nearest_center,
        "setup": {
            "d_model": d_model,
            "num_clusters": num_clusters,
            "noise": noise,
            "center_scale": center_scale,
            "seed": seed,
            "train_size": len(X_train),
            "test_size": len(X_test),
        },
    }


def _eval_dense(model: moe.Expert, X: list[list[float]], Y: list[list[float]]) -> float:
    total = 0.0
    for x, y in zip(X, Y):
        out, _ = model.forward(x)
        total += sum((a - b) ** 2 for a, b in zip(out, y))
    return total / (len(X) * len(X[0]))


def _eval_moe(layer: moe.MoELayer, X: list[list[float]], Y: list[list[float]]) -> float:
    out = layer.forward(X, aux_alpha=0.0)
    return sum((a - b) ** 2 for ro, ry in zip(out, Y) for a, b in zip(ro, ry)) / (
        len(X) * len(X[0])
    )


def _routing_report(
    last: dict[str, object],
    clusters_test: list[int],
    num_clusters: int,
    num_experts: int,
) -> dict[str, object]:
    probs: list[list[float]] = last["probs"]  # type: ignore[assignment]
    indices: list[list[int]] = last["indices"]  # type: ignore[assignment]
    counts = moe.load_counts(indices, num_experts)
    total = sum(counts)
    shares = [c / total for c in counts]
    metrics = moe.load_metrics(counts, probs, indices)
    top1 = [row[0] for row in indices]
    confusion = [[0] * num_experts for _ in range(num_clusters)]
    for c, e in zip(clusters_test, top1):
        confusion[c][e] += 1
    purity = mean([max(row) / sum(row) for row in confusion])
    nmi = mutual_information_nmi(clusters_test, top1, num_clusters, num_experts)
    perm_acc = best_permutation_accuracy(confusion)
    fractions = [[value / sum(row) for value in row] for row in confusion]
    return {
        "counts": counts,
        "shares": shares,
        "max_share": metrics["max_share"],
        "effective_experts": metrics["effective_experts"],
        "normalized_entropy": metrics["normalized_entropy"],
        "aux": moe.load_balancing_aux(probs, indices, 1.0),
        "purity": purity,
        "nmi": nmi,
        "perm_accuracy": perm_acc,
        "dead_experts": sum(1 for s in shares if s < 0.05),
        "mean_top1_prob": mean([max(row) for row in probs]),
        "confusion": confusion,
        "confusion_fractions": fractions,
    }


def _eval_steps_grid(steps: int, eval_every: int) -> list[int]:
    grid = list(range(0, steps + 1, eval_every))
    if grid[-1] != steps:
        grid.append(steps)
    return grid


def _train_dense_run(
    hidden: int,
    task: dict[str, object],
    steps: int,
    batch: int,
    lr: float,
    eval_every: int,
    seed: int,
) -> dict[str, object]:
    d_model = int(task["setup"]["d_model"])  # type: ignore[index]
    Xtr: list[list[float]] = task["X_train"]  # type: ignore[assignment]
    Ytr: list[list[float]] = task["Y_train"]  # type: ignore[assignment]
    Xte: list[list[float]] = task["X_test"]  # type: ignore[assignment]
    Yte: list[list[float]] = task["Y_test"]  # type: ignore[assignment]
    model = moe.Expert(d_model, hidden, d_model, rng=random.Random(seed))
    optimizer = Adam(model, lr)
    rng = random.Random(1000 + seed)
    grid = _eval_steps_grid(steps, eval_every)
    curve: list[float] = []
    for step in range(steps + 1):
        if step in grid:
            curve.append(_eval_dense(model, Xte, Yte))
        if step == steps:
            break
        idx = rng.sample(range(len(Xtr)), min(batch, len(Xtr)))
        b = len(idx)
        model.zero_grad()
        for i in idx:
            out, cache = model.forward(Xtr[i])
            grad = [2.0 * (o - t) / (b * d_model) for o, t in zip(out, Ytr[i])]
            model.backward(grad, cache)
        optimizer.step()
    return {
        "curve": curve,
        "mse": curve[-1],
        "total_params": model.num_parameters(),
        "active_params": model.num_parameters(),
    }


def _train_moe_run(
    alpha: float,
    top_k: int,
    renormalize: bool,
    collapsed_init: bool,
    task: dict[str, object],
    d_hidden: int,
    steps: int,
    batch: int,
    lr: float,
    eval_every: int,
    seed: int,
) -> dict[str, object]:
    d_model = int(task["setup"]["d_model"])  # type: ignore[index]
    num_clusters = int(task["setup"]["num_clusters"])  # type: ignore[index]
    Xtr: list[list[float]] = task["X_train"]  # type: ignore[assignment]
    Ytr: list[list[float]] = task["Y_train"]  # type: ignore[assignment]
    Xte: list[list[float]] = task["X_test"]  # type: ignore[assignment]
    Yte: list[list[float]] = task["Y_test"]  # type: ignore[assignment]
    clusters_test: list[int] = task["cluster_test"]  # type: ignore[assignment]

    layer = moe.MoELayer(
        d_model,
        d_hidden,
        num_clusters,
        top_k=top_k,
        renormalize=renormalize,
        aux_alpha=alpha,
        seed=500 + seed,
    )
    if collapsed_init:
        layer.gate[0] = [COLLAPSED_GATE_SCALE / math.sqrt(d_model)] * d_model
    init_mse = _eval_moe(layer, Xte, Yte)
    init_report = _routing_report(layer.last, clusters_test, num_clusters, num_clusters)

    optimizer = Adam(layer, lr)
    rng = random.Random(2000 + seed)
    grid = _eval_steps_grid(steps, eval_every)
    curve: list[float] = []
    for step in range(steps + 1):
        if step in grid:
            curve.append(_eval_moe(layer, Xte, Yte))
        if step == steps:
            break
        idx = rng.sample(range(len(Xtr)), min(batch, len(Xtr)))
        b = len(idx)
        Xb = [Xtr[i] for i in idx]
        Yb = [Ytr[i] for i in idx]
        layer.zero_grad()
        out = layer.forward(Xb)
        grad_y = [
            [2.0 * (o - t) / (b * d_model) for o, t in zip(row_o, row_t)]
            for row_o, row_t in zip(out, Yb)
        ]
        layer.backward(grad_y)
        optimizer.step()

    final_mse = _eval_moe(layer, Xte, Yte)
    report = _routing_report(layer.last, clusters_test, num_clusters, num_clusters)
    return {
        "curve": curve,
        "mse": final_mse,
        "init_mse": init_mse,
        "init_report": init_report,
        "report": report,
        "total_params": layer.num_parameters(),
        "active_params": layer.active_parameters_per_token(),
    }


def training_experiment(
    steps: int = TRAIN_STEPS,
    seeds: tuple[int, ...] = TRAIN_SEEDS,
    train_per_cluster: int = TRAIN_PER_CLUSTER,
    test_per_cluster: int = TEST_PER_CLUSTER,
    batch: int = TRAIN_BATCH,
    lr: float = TRAIN_LR,
    eval_every: int = TRAIN_EVAL_EVERY,
    d_hidden_moe: int = TRAIN_MOE_HIDDEN,
    configs: tuple[dict[str, object], ...] = DEFAULT_CONFIGS,
    collapsed_configs: tuple[dict[str, object], ...] = COLLAPSED_CONFIGS,
    task_seed: int = TRAIN_TASK_SEED,
) -> dict[str, object]:
    task = make_cluster_task(
        train_per_cluster=train_per_cluster,
        test_per_cluster=test_per_cluster,
        seed=task_seed,
    )
    grid = _eval_steps_grid(steps, eval_every)

    def summarize_moe(name: str, cfg: dict[str, object], collapsed: bool) -> dict[str, object]:
        runs: list[dict[str, object]] = []
        for seed in seeds:
            runs.append(
                _train_moe_run(
                    alpha=float(cfg["alpha"]),
                    top_k=int(cfg.get("top_k", 1)),
                    renormalize=bool(cfg.get("renormalize", False)),
                    collapsed_init=collapsed,
                    task=task,
                    d_hidden=d_hidden_moe,
                    steps=steps,
                    batch=batch,
                    lr=lr,
                    eval_every=eval_every,
                    seed=seed,
                )
            )
        curves = [run["curve"] for run in runs]
        curve_mean = [mean([curve[i] for curve in curves]) for i in range(len(grid))]
        curve_std = [std([curve[i] for curve in curves]) for i in range(len(grid))]
        reports = [run["report"] for run in runs]
        init_reports = [run["init_report"] for run in runs]
        entry: dict[str, object] = {
            "name": name,
            "kind": "moe",
            "alpha": float(cfg["alpha"]),
            "top_k": int(cfg.get("top_k", 1)),
            "renormalize": bool(cfg.get("renormalize", False)),
            "collapsed_init": collapsed,
            "total_params": runs[0]["total_params"],
            "active_params": runs[0]["active_params"],
            "eval_steps": grid,
            "seeds": list(seeds),
            "seed_mse": [run["mse"] for run in runs],
            "mse_mean": mean([run["mse"] for run in runs]),
            "mse_std": std([run["mse"] for run in runs]),
            "curve_mean": curve_mean,
            "curve_std": curve_std,
            "init_mse_mean": mean([run["init_mse"] for run in runs]),
            "purity_mean": mean([r["purity"] for r in reports]),
            "nmi_mean": mean([r["nmi"] for r in reports]),
            "perm_accuracy_mean": mean([r["perm_accuracy"] for r in reports]),
            "aux_mean": mean([r["aux"] for r in reports]),
            "max_share_mean": mean([r["max_share"] for r in reports]),
            "effective_experts_mean": mean([r["effective_experts"] for r in reports]),
            "dead_experts_mean": mean([float(r["dead_experts"]) for r in reports]),
            "mean_top1_prob_mean": mean([r["mean_top1_prob"] for r in reports]),
            "shares_mean": [
                mean([r["shares"][e] for r in reports]) for e in range(TRAIN_CLUSTERS)
            ],
            "init_shares_mean": [
                mean([r["shares"][e] for r in init_reports]) for e in range(TRAIN_CLUSTERS)
            ],
            "init_aux_mean": mean([r["aux"] for r in init_reports]),
            "init_max_share_mean": mean([r["max_share"] for r in init_reports]),
            "confusion_seed0": reports[0]["confusion"],
            "confusion_fractions_seed0": reports[0]["confusion_fractions"],
        }
        return entry

    config_results: list[dict[str, object]] = []
    for cfg in configs:
        name = str(cfg["name"])
        if cfg["kind"] == "dense":
            runs = [
                _train_dense_run(
                    hidden=int(cfg["hidden"]),  # type: ignore[arg-type]
                    task=task,
                    steps=steps,
                    batch=batch,
                    lr=lr,
                    eval_every=eval_every,
                    seed=seed,
                )
                for seed in seeds
            ]
            curves = [run["curve"] for run in runs]
            config_results.append(
                {
                    "name": name,
                    "kind": "dense",
                    "hidden": int(cfg["hidden"]),  # type: ignore[arg-type]
                    "total_params": runs[0]["total_params"],
                    "active_params": runs[0]["active_params"],
                    "eval_steps": grid,
                    "seeds": list(seeds),
                    "seed_mse": [run["mse"] for run in runs],
                    "mse_mean": mean([run["mse"] for run in runs]),
                    "mse_std": std([run["mse"] for run in runs]),
                    "curve_mean": [mean([curve[i] for curve in curves]) for i in range(len(grid))],
                    "curve_std": [std([curve[i] for curve in curves]) for i in range(len(grid))],
                }
            )
        else:
            config_results.append(summarize_moe(name, cfg, collapsed=False))

    collapsed_results = [
        summarize_moe(str(cfg["name"]), cfg, collapsed=True) for cfg in collapsed_configs
    ]

    heatmap_entry = next((c for c in config_results if c["name"] == HEATMAP_CONFIG), None)
    return {
        "setup": {
            "d_model": TRAIN_DMODEL,
            "num_clusters": TRAIN_CLUSTERS,
            "noise": TRAIN_NOISE,
            "center_scale": TRAIN_CENTER_SCALE,
            "train_size": len(task["X_train"]),
            "test_size": len(task["X_test"]),
            "target_variance": task["target_variance"],
            "nearest_center_accuracy": task["nearest_center_accuracy"],
            "steps": steps,
            "batch": batch,
            "lr": lr,
            "eval_every": eval_every,
            "seeds": list(seeds),
            "moe_d_hidden": d_hidden_moe,
            "moe_num_experts": TRAIN_CLUSTERS,
            "collapsed_gate_scale": COLLAPSED_GATE_SCALE,
        },
        "configs": config_results,
        "collapsed_configs": collapsed_results,
        "heatmap_config": HEATMAP_CONFIG if heatmap_entry is not None else None,
        "heatmap_confusion_fractions": (
            heatmap_entry["confusion_fractions_seed0"] if heatmap_entry is not None else None
        ),
        "heatmap_confusion": heatmap_entry["confusion_seed0"] if heatmap_entry is not None else None,
    }


# ---------------------------------------------------------------------------
# [5] 파라미터 · 메모리 · 통신 산술
# ---------------------------------------------------------------------------
def architecture_params(spec: dict[str, object]) -> dict[str, object]:
    d = int(spec["d_model"])  # type: ignore[arg-type]
    layers = int(spec["n_layers"])  # type: ignore[arg-type]
    d_ff = int(spec["d_ff"])  # type: ignore[arg-type]
    vocab = int(spec["vocab"])  # type: ignore[arg-type]
    heads = int(spec["n_heads"])  # type: ignore[arg-type]
    kv_heads = int(spec["n_kv_heads"])  # type: ignore[arg-type]
    experts = int(spec["num_experts"])  # type: ignore[arg-type]
    top_k = int(spec["top_k"])  # type: ignore[arg-type]
    if not (1 <= top_k <= experts):
        raise ValueError("top_k는 1 이상 num_experts 이하여야 합니다")
    if heads % kv_heads != 0:
        raise ValueError("n_heads는 n_kv_heads의 배수여야 합니다")

    d_kv = d * kv_heads // heads
    embed = vocab * d
    head = vocab * d  # 비공유 출력 헤드
    attn_per_layer = d * d + 2 * d * d_kv + d * d  # q, k, v, o (bias 없음)
    ln_per_layer = 4 * d  # LayerNorm/RMSNorm 2개 × (weight+beta) — Day 15 규약
    gate_per_layer = experts * d if experts > 1 else 0  # E=1(dense)에는 gate가 없다
    ffn_expert = 3 * d * d_ff  # SwiGLU: gate, up, down
    per_layer = attn_per_layer + ln_per_layer + gate_per_layer + experts * ffn_expert
    layers_total = per_layer * layers
    final_ln = 2 * d
    total = embed + layers_total + head + final_ln
    expert_total = layers * experts * ffn_expert
    shared_total = total - expert_total
    active = shared_total + layers * top_k * ffn_expert

    bytes_per_elem = EFF_ELEM_BYTES
    gib = 1024.0 ** 3
    dispatch_bytes_per_layer_one_way = top_k * d * bytes_per_elem
    dispatch_bytes_all_layers_one_way = dispatch_bytes_per_layer_one_way * layers
    linear_mult_adds_per_token = layers * (attn_per_layer + top_k * ffn_expert) + vocab * d

    return {
        "d_model": d,
        "n_layers": layers,
        "d_ff": d_ff,
        "vocab": vocab,
        "n_heads": heads,
        "n_kv_heads": kv_heads,
        "num_experts": experts,
        "top_k": top_k,
        "embed_params": embed,
        "head_params": head,
        "attn_per_layer": attn_per_layer,
        "ln_per_layer": ln_per_layer,
        "gate_per_layer": gate_per_layer,
        "ffn_expert_params": ffn_expert,
        "expert_total_params": expert_total,
        "shared_total_params": shared_total,
        "total_params": total,
        "active_params": active,
        "active_fraction": active / total,
        "sparsity_ratio": total / active,
        "expert_share_of_total": expert_total / total,
        "fp16_total_gib": total * bytes_per_elem / gib,
        "fp16_active_gib": active * bytes_per_elem / gib,
        "dispatch_bytes_per_token_per_layer_one_way": dispatch_bytes_per_layer_one_way,
        "dispatch_bytes_per_token_one_way": dispatch_bytes_all_layers_one_way,
        "dispatch_bytes_per_token_roundtrip": 2 * dispatch_bytes_all_layers_one_way,
        "hidden_bytes_per_token_per_layer": d * bytes_per_elem,
        "linear_mult_adds_per_token": linear_mult_adds_per_token,
    }


def efficiency_experiment() -> dict[str, object]:
    architectures: list[dict[str, object]] = []
    for spec in EFF_ARCHS:
        counts = architecture_params(spec)
        architectures.append({"key": spec["key"], "name": spec["name"], **counts})

    sweep: list[dict[str, object]] = []
    for experts in EFF_SWEEP_EXPERTS:
        for top_k in EFF_SWEEP_TOP_K:
            if top_k > experts:
                continue
            spec = dict(EFF_SWEEP_BASE)
            spec["num_experts"] = experts
            spec["top_k"] = top_k
            counts = architecture_params(spec)
            sweep.append(
                {
                    "num_experts": experts,
                    "top_k": top_k,
                    "total_params": counts["total_params"],
                    "active_params": counts["active_params"],
                    "active_fraction": counts["active_fraction"],
                    "sparsity_ratio": counts["sparsity_ratio"],
                    "fp16_total_gib": counts["fp16_total_gib"],
                    "fp16_active_gib": counts["fp16_active_gib"],
                    "dispatch_bytes_per_token_one_way": counts["dispatch_bytes_per_token_one_way"],
                    "linear_mult_adds_per_token": counts["linear_mult_adds_per_token"],
                }
            )

    capacity_table: list[dict[str, object]] = []
    for n in (1024, 8192):
        for cf in (1.0, 1.25):
            cap = moe.compute_capacity(n, 8, 2, cf)
            capacity_table.append(
                {
                    "num_tokens": n,
                    "num_experts": 8,
                    "top_k": 2,
                    "capacity_factor": cf,
                    "capacity": cap,
                    "slots_per_token_avg": n * 2 / 8,
                    "fill_ratio": n * 2 / (8 * cap),
                }
            )

    mixtral = next(a for a in architectures if a["key"] == "mixtral_8x7b")
    return {
        "architectures": architectures,
        "expert_sweep": sweep,
        "capacity_table": capacity_table,
        "mixtral_dispatch": {
            "dispatch_kib_per_token_per_layer_one_way": mixtral["dispatch_bytes_per_token_per_layer_one_way"] / 1024.0,
            "dispatch_kib_per_token_one_way": mixtral["dispatch_bytes_per_token_one_way"] / 1024.0,
            "dispatch_kib_per_token_roundtrip": mixtral["dispatch_bytes_per_token_roundtrip"] / 1024.0,
            "hidden_kib_per_token_per_layer": mixtral["hidden_bytes_per_token_per_layer"] / 1024.0,
            "batch_1024_one_way_mib": mixtral["dispatch_bytes_per_token_one_way"] * 1024 / (1024.0 ** 2),
        },
    }


# ---------------------------------------------------------------------------
# 실행 · 요약 출력
# ---------------------------------------------------------------------------
def main() -> dict[str, object]:
    t0 = time.perf_counter()
    data: dict[str, object] = {
        "meta": {
            "day": 16,
            "title": "Mixture of Experts (MoE) — sparse top-k routing, load balancing, capacity",
            "date": "2026-12-29",
        }
    }

    t = time.perf_counter()
    data["routing_basics"] = routing_basics_experiment()
    print(f"[1] routing_basics: {time.perf_counter() - t:.1f}s")

    t = time.perf_counter()
    data["aux_loss"] = aux_loss_experiment()
    print(f"[2] aux_loss: {time.perf_counter() - t:.1f}s")

    t = time.perf_counter()
    data["capacity"] = capacity_experiment()
    print(f"[3] capacity: {time.perf_counter() - t:.1f}s")

    t = time.perf_counter()
    data["training"] = training_experiment()
    print(f"[4] training: {time.perf_counter() - t:.1f}s")

    t = time.perf_counter()
    data["efficiency"] = efficiency_experiment()
    print(f"[5] efficiency: {time.perf_counter() - t:.1f}s")

    save_results(data)
    print(f"saved: {RESULT_PATH} (total {time.perf_counter() - t0:.1f}s)")
    _print_summary(data)
    return data


def _print_summary(data: dict[str, object]) -> None:
    rb = data["routing_basics"]
    print("\n--- [1] routing_basics ---")
    for row in rb["by_top_k"]:  # type: ignore[index]
        print(
            f"k={row['top_k']}: max_share={row['max_share']:.3f} eff={row['effective_experts']:.2f} "
            f"normH={row['normalized_entropy']:.3f} aux={row['aux']:.3f} "
            f"sel_mass={row['mean_selected_mass']:.3f}"
        )
    zg = rb["zero_gate"]
    print(f"zero gate: shares={zg['shares']} eff={zg['effective_experts']:.2f} aux={zg['aux']:.3f}")

    aux = data["aux_loss"]
    print("\n--- [2] aux_loss ---")
    for row in aux["patterns"]:  # type: ignore[index]
        print(f"pattern {row['name']}: aux={row['aux']:.3f} max_share={row['max_share']:.3f}")
    print("trajectory:")
    for row in aux["trajectory"]:  # type: ignore[index]
        print(
            f"  step {row['step']:3d}: aux={row['aux']:.3f} share0={row['share0']:.3f} "
            f"eff={row['effective_experts']:.2f}"
        )
    print(f"initial logit grad: {[round(g, 4) for g in aux['initial_logit_grad']]}")

    cap = data["capacity"]
    print("\n--- [3] capacity ---")
    for gate_name, rows in cap["gates"].items():  # type: ignore[union-attr]
        for row in rows:
            if row["num_tokens"] in (1024, 16384):
                drops = {d["capacity_factor"]: round(d["drop_rate"] * 100, 2) for d in row["drops"]}
                print(
                    f"{gate_name} N={row['num_tokens']}: max_share={row['max_share']:.3f} "
                    f"aux={row['aux']:.3f} needed_cf={row['needed_capacity_factor']:.2f} "
                    f"drops%={drops}"
                )
    for row in cap["policies"]:  # type: ignore[index]
        print(
            f"policy {row['policy']}: drop={row['drop_rate'] * 100:.2f}% "
            f"kept_p={row['kept_mean_prob']:.4f} dropped_p={row['dropped_mean_prob']:.4f}"
        )
    for row in cap["expert_choice"]:  # type: ignore[index]
        print(
            f"expert-choice cf={row['capacity_factor']}: coverage={row['coverage_rate']:.3f} "
            f"mean_exp={row['mean_experts_per_token']:.3f} max_exp={row['max_experts_per_token']} "
            f"zero={row['zero_expert_tokens']} (token-choice drop {row['token_choice_drop_rate'] * 100:.2f}%)"
        )

    tr = data["training"]
    print("\n--- [4] training ---")
    for row in tr["configs"]:  # type: ignore[index]
        extra = ""
        if row["kind"] == "moe":
            extra = (
                f" purity={row['purity_mean']:.3f} nmi={row['nmi_mean']:.3f} "
                f"perm={row['perm_accuracy_mean']:.3f} aux={row['aux_mean']:.3f} "
                f"shares={[round(s, 2) for s in row['shares_mean']]}"
            )
        print(
            f"{row['name']}: mse={row['mse_mean']:.4f}±{row['mse_std']:.4f} "
            f"(active {row['active_params']}/{row['total_params']}){extra}"
        )
    print("collapsed init:")
    for row in tr["collapsed_configs"]:  # type: ignore[index]
        print(
            f"{row['name']}: mse={row['mse_mean']:.4f} purity={row['purity_mean']:.3f} "
            f"nmi={row['nmi_mean']:.3f} perm={row['perm_accuracy_mean']:.3f} "
            f"aux={row['aux_mean']:.3f} shares={[round(s, 2) for s in row['shares_mean']]}"
        )

    eff = data["efficiency"]
    print("\n--- [5] efficiency ---")
    for row in eff["architectures"]:  # type: ignore[index]
        print(
            f"{row['key']}: total={row['total_params']:,} active={row['active_params']:,} "
            f"({row['active_fraction'] * 100:.2f}%) ratio={row['sparsity_ratio']:.2f}x "
            f"fp16 {row['fp16_total_gib']:.1f}/{row['fp16_active_gib']:.1f} GiB"
        )
    print(f"mixtral dispatch: {eff['mixtral_dispatch']}")


if __name__ == "__main__":
    main()
