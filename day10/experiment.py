"""Day 10 실험 - GQA/MQA: 파라미터·KV 캐시·디코딩 비용·품질과 uptraining.

실험은 네 부분이다.

[1] 구조와 동치성 (structure_experiment)
    d_model=32, num_heads=8 (d_k=4)에서 num_kv_heads = 8(MHA), 4, 2, 1(MQA)의
    파라미터 수(전체·KV 투영)를 센다. 그리고 "같은 함수의 MHA" — 각 KV 헤드를 그룹 크기만큼
    복제한 MHA — 와 출력·어텐션 가중치·입력 기울기·KV 기울기가 정확히 같은지 수치로 확인한다.
    GQA의 공유 KV head 기울기는 그룹의 질의 헤드 H/G개 기울기의 합이다.

[2] KV Cache 메모리 (cache_experiment)
    실제 `GQAKVCache`에 토큰을 쌓아 공식 2*L*G*T*d_k 와 개수가 맞는지 확인하고,
    LLM급 설정(32층·head_dim 128·fp16 등)에서 토큰당·컨텍스트 전체 캐시 크기를 계산한다.
    컨텍스트 길이 512..16384 × KV 헤드 32/16/8/4/1 격자도 저장한다.
    ※ 이 값들은 구현 공식의 산술이며 GPU에서 실측한 값이 아니다(문서에 명시).

[3] 디코딩 비용 (decode_cost_experiment)
    (a) 산술: d=4096, H=32, d_k=128, ctx=4096에서 토큰 하나당 한 층의 곱셈 수.
        - KV 읽기 2*G*T*d_k 는 GQA/MQA에서 비례해서 줄어든다.
        - QK^T + AV 점수 계산 2*H*T*d_k 는 H에만 비례해 **그대로**다.
        - K/V 투영 2*d*G*d_k 도 줄어든다.
    (b) Python 구현 시간: d_model=64, H=8, d_k=8, ctx=128, 32토큰 디코딩을 3회 중앙값으로
        G=8/4/1을 비교한다. 이 구현은 순수 Python 점수 루프가 지배적이라 시간 차이는
        메모리 절감(8배)보다 작게 나온다 — 정직한 한계로 기록.

[4] 품질과 uptraining (quality_experiment)
    Day 05의 이중 조회 과제(토큰 4, 내용 4 + 위치 one-hot 4, Y[i] = [c_{i-1}, c_{i+1}])로
    단일 GQA 층을 Adam으로 400스텝 학습한다(배치 16, lr 0.02, 시드 0,1,2).
        - MHA (H=4, KV=4)
        - GQA (H=4, KV=2)
        - MQA (H=4, KV=1, d_k=2 → 값 공간 차원 G*d_k = 2)
        - MQA (H=2, KV=1, d_k=4 → 값 공간 차원 4)
    "MQA(H=4)가 실패하는 이유"가 어텐션 공유 자체가 아니라 **값 공간 차원 G*d_k=2**라는
    가설을 확인한다: 단일 층 출력 Y_hat의 행 공간은 값 공간(G*d_k차원) 안에 있으므로
    랭크 2 최선 근사의 MSE 하한(0.1760) 아래로 내려갈 수 없다. MQA(H=2)는 값 공간이
    4차원이라 과제를 풀 수 있어야 한다.
    그리고 표준 uptraining: 학습된 MHA(H=4)의 KV 헤드를 그룹 평균(mean_pool_kv_to_gqa)해
    GQA-2 / MQA-1 초기값으로 만들고, 풀링 직후 MSE와 400(또는 200)스텝 파인튜닝 후
    MSE 회복 곡선을 잰다.

실행:
    python3 day10/experiment.py
"""

from __future__ import annotations

import json
import math
import os
import random
import statistics
import sys
import time
from typing import Sequence

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:  # 스크립트로 단독 실행될 때 day05/day10을 찾기 위해
    sys.path.insert(0, _ROOT)

try:  # 패키지로 import 될 때
    from . import gqa as gq
    from .gqa import (
        GQAError,
        GQAKVCache,
        GroupedQueryAttention,
        build_replicated_mha,
        kv_cache_bytes,
        kv_cache_scalars,
        kv_projection_scalars,
        kv_read_scalars,
        mean_pool_kv_to_gqa,
        score_scalars,
    )
except ImportError:  # 폴더 안에서 단독 실행될 때
    import gqa as gq  # type: ignore[no-redef]
    from gqa import (  # type: ignore[no-redef]
        GQAError,
        GQAKVCache,
        GroupedQueryAttention,
        build_replicated_mha,
        kv_cache_bytes,
        kv_cache_scalars,
        kv_projection_scalars,
        kv_read_scalars,
        mean_pool_kv_to_gqa,
        score_scalars,
    )

# Day 05의 이중 조회 과제·Adam을 그대로 재사용한다.
from day05.experiment import (  # type: ignore[import-not-found]
    Adam,
    build_lookup_eval_set,
    make_lookup_sequence,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULT_DIR = os.path.join(BASE_DIR, "results")
RESULT_PATH = os.path.join(RESULT_DIR, "day10_results.json")

# 공통 과제 설정 (Day 05 실험 2와 같은 과제)
LOOKUP_N = 4
LOOKUP_CONTENT = 4
LOOKUP_D_MODEL = 8
LOOKUP_HEADS = 4
LOOKUP_STEPS = 400
LOOKUP_BATCH = 16
LOOKUP_LR = 0.02
LOOKUP_EVAL_EVERY = 50
LOOKUP_EVAL_N = 64
LOOKUP_EVAL_SEED = 2026
LOOKUP_TRAIN_SEED = 1000
LOOKUP_SEEDS = (0, 1, 2)

# [1] 구조
STRUCTURE_D_MODEL = 32
STRUCTURE_HEADS = 8
STRUCTURE_KV_VALUES = (8, 4, 2, 1)
STRUCTURE_TOKENS = 5
STRUCTURE_SEED = 11

# [2] KV 캐시
LLM_HEAD_DIM = 128
LLM_DTYPE_BYTES = 2  # fp16
LLM_CONFIGS = (
    {"name": "7B급 MHA (H=32, KV=32)", "num_heads": 32, "num_kv_heads": 32, "num_layers": 32, "seq_len": 4096},
    {"name": "7B급 GQA (H=32, KV=8)", "num_heads": 32, "num_kv_heads": 8, "num_layers": 32, "seq_len": 4096},
    {"name": "7B급 MQA (H=32, KV=1)", "num_heads": 32, "num_kv_heads": 1, "num_layers": 32, "seq_len": 4096},
    {"name": "8B급 GQA (H=32, KV=8, ctx 8192)", "num_heads": 32, "num_kv_heads": 8, "num_layers": 32, "seq_len": 8192},
    {"name": "70B급 GQA (H=64, KV=8, 80층, ctx 4096)", "num_heads": 64, "num_kv_heads": 8, "num_layers": 80, "seq_len": 4096},
)
CONTEXT_GRID_SEQ_LENS = (512, 1024, 2048, 4096, 8192, 16384)
CONTEXT_GRID_KV_HEADS = (32, 16, 8, 4, 1)
CONTEXT_GRID_LAYERS = 32

# [3] 디코딩 비용
COST_D_MODEL = 4096
COST_HEADS = 32
COST_CTX = 4096
COST_KV_VALUES = (32, 8, 4, 1)
TIMING_D_MODEL = 64
TIMING_HEADS = 8
TIMING_KV_VALUES = (8, 4, 1)
TIMING_CTX = 128
TIMING_STEPS = 32
TIMING_REPEATS = 3
TIMING_SEED = 0

# [4] 품질
QUALITY_VARIANTS = (
    {"name": "mha_h4", "label": "MHA (H=4, KV=4)", "num_heads": 4, "num_kv_heads": 4},
    {"name": "gqa_h4_g2", "label": "GQA (H=4, KV=2)", "num_heads": 4, "num_kv_heads": 2},
    {"name": "mqa_h4_g1", "label": "MQA (H=4, KV=1, d_k=2)", "num_heads": 4, "num_kv_heads": 1},
    {"name": "mqa_h2_g1", "label": "MQA (H=2, KV=1, d_k=4)", "num_heads": 2, "num_kv_heads": 1},
)
UPTRAIN_TARGETS = (
    {"name": "gqa_h4_g2", "label": "MHA → GQA (KV=2)", "num_kv_heads": 2, "steps": 400,
     "checkpoints": (0, 10, 25, 50, 100, 150, 200, 300, 400)},
    {"name": "mqa_h4_g1", "label": "MHA → MQA (KV=1)", "num_kv_heads": 1, "steps": 200,
     "checkpoints": (0, 10, 25, 50, 100, 150, 200)},
)


# ---------------------------------------------------------------------------
# 요약·저장 도우미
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


def _round(value: float, sig: int = 6) -> float | None:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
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


def _random_matrix(rng: random.Random, rows: int, cols: int) -> list[list[float]]:
    return [[rng.gauss(0.0, 1.0) for _ in range(cols)] for _ in range(rows)]


def _max_abs_diff(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> float:
    return max(abs(x - y) for ra, rb in zip(a, b) for x, y in zip(ra, rb))


# ---------------------------------------------------------------------------
# [1] 구조와 동치성
# ---------------------------------------------------------------------------
def run_structure_experiment(
    d_model: int = STRUCTURE_D_MODEL,
    num_heads: int = STRUCTURE_HEADS,
    kv_values: Sequence[int] = STRUCTURE_KV_VALUES,
    n_tokens: int = STRUCTURE_TOKENS,
    seed: int = STRUCTURE_SEED,
) -> dict[str, object]:
    """파라미터 수와 "복제 MHA = GQA" 동치성을 확인한다."""
    rows: list[dict[str, object]] = []
    mha_total: int | None = None
    mha_kv: int | None = None

    for kv in kv_values:
        model = GroupedQueryAttention(d_model, num_heads, kv, bias=True, seed=seed)
        total = model.num_parameters()
        kv_params = model.num_kv_parameters()
        if mha_total is None:
            mha_total = total
            mha_kv = kv_params
        rows.append(
            {
                "kind": model.kind,
                "num_kv_heads": kv,
                "group_size": model.group_size,
                "d_k": model.d_k,
                "d_model": d_model,
                "num_heads": num_heads,
                "num_parameters": total,
                "q_projection_parameters": gq._count_values(model.W_q) + gq._count_values(model.b_q),
                "k_projection_parameters": gq._count_values(model.W_k) + gq._count_values(model.b_k),
                "v_projection_parameters": gq._count_values(model.W_v) + gq._count_values(model.b_v),
                "o_projection_parameters": gq._count_values(model.W_o) + gq._count_values(model.b_o),
                "num_kv_parameters": kv_params,
                "param_ratio_vs_mha": total / mha_total,
                "kv_param_ratio_vs_mha": kv_params / mha_kv,
                "kv_cache_ratio_vs_mha": kv / num_heads,
                "theoretical_param_ratio": (num_heads + kv) / (2.0 * num_heads),
            }
        )

    equivalence: list[dict[str, object]] = []
    rng = random.Random(seed * 7919 + 13)
    X = _random_matrix(rng, n_tokens, d_model)
    dOut = _random_matrix(rng, n_tokens, d_model)

    for kv in kv_values:
        if kv == num_heads:
            continue
        gqa = GroupedQueryAttention(d_model, num_heads, kv, bias=True, seed=seed)
        mha = build_replicated_mha(gqa)
        out_g, weights_g = gqa.forward(X)
        out_m, weights_m = mha.forward(X)
        dX_g = gqa.backward(dOut)
        dX_m = mha.backward(dOut)

        # GQA의 공유 KV head 기울기 = 복제 MHA의 그룹 안 헤드 기울기 합
        d_k = gqa.d_k
        group_size = gqa.group_size
        grad_k_max = 0.0
        grad_v_max = 0.0
        for t in range(d_model):
            for g in range(kv):
                for o in range(d_k):
                    sum_k = sum(
                        mha.grad_W_k[t][h * d_k + o]
                        for h in range(g * group_size, (g + 1) * group_size)
                    )
                    sum_v = sum(
                        mha.grad_W_v[t][h * d_k + o]
                        for h in range(g * group_size, (g + 1) * group_size)
                    )
                    grad_k_max = max(grad_k_max, abs(gqa.grad_W_k[t][g * d_k + o] - sum_k))
                    grad_v_max = max(grad_v_max, abs(gqa.grad_W_v[t][g * d_k + o] - sum_v))

        weight_diff = max(
            _max_abs_diff(weights_g[h], weights_m[h]) for h in range(num_heads)
        )
        equivalence.append(
            {
                "num_kv_heads": kv,
                "group_size": group_size,
                "output_max_diff": _max_abs_diff(out_g, out_m),
                "weights_max_diff": weight_diff,
                "dX_max_diff": _max_abs_diff(dX_g, dX_m),
                "grad_W_k_vs_group_sum_max_diff": grad_k_max,
                "grad_W_v_vs_group_sum_max_diff": grad_v_max,
            }
        )

    return {
        "description": "MHA/GQA/MQA parameter counts and exact equivalence to a replicated-KV MHA",
        "config": {
            "d_model": d_model,
            "num_heads": num_heads,
            "d_k": d_model // num_heads,
            "kv_values": list(kv_values),
            "bias": True,
            "n_tokens": n_tokens,
            "seed": seed,
        },
        "rows": rows,
        "equivalence": equivalence,
    }


# ---------------------------------------------------------------------------
# [2] KV Cache 메모리
# ---------------------------------------------------------------------------
def run_cache_experiment(
    llm_configs: Sequence[dict[str, object]] = LLM_CONFIGS,
    head_dim: int = LLM_HEAD_DIM,
    dtype_bytes: int = LLM_DTYPE_BYTES,
    seq_lens: Sequence[int] = CONTEXT_GRID_SEQ_LENS,
    grid_kv_heads: Sequence[int] = CONTEXT_GRID_KV_HEADS,
    grid_layers: int = CONTEXT_GRID_LAYERS,
) -> dict[str, object]:
    """LLM급 산술 표 + 컨텍스트 격자 + 실제 GQAKVCache로 공식 검증."""
    llm_rows: list[dict[str, object]] = []
    for cfg in llm_configs:
        num_heads = int(cfg["num_heads"])
        num_kv_heads = int(cfg["num_kv_heads"])
        num_layers = int(cfg["num_layers"])
        seq_len = int(cfg["seq_len"])
        per_token_bytes = (
            2 * num_layers * num_kv_heads * head_dim * dtype_bytes
        )  # K와 V
        total_bytes = per_token_bytes * seq_len
        read_per_token_all_layers = 2 * num_layers * num_kv_heads * head_dim * dtype_bytes
        llm_rows.append(
            {
                "name": cfg["name"],
                "num_heads": num_heads,
                "num_kv_heads": num_kv_heads,
                "head_dim": head_dim,
                "num_layers": num_layers,
                "seq_len": seq_len,
                "dtype_bytes": dtype_bytes,
                "batch_size": 1,
                "kv_cache_bytes_per_token": per_token_bytes,
                "kv_cache_kib_per_token": per_token_bytes / 1024.0,
                "kv_cache_bytes_total": total_bytes,
                "kv_cache_gib_total": total_bytes / (1024.0 ** 3),
                "kv_read_bytes_per_token_all_layers": read_per_token_all_layers,
                "kv_read_ratio_vs_same_kind_mha": num_kv_heads / num_heads,
                "formula_check_scalars": kv_cache_scalars(
                    seq_len, num_layers, num_kv_heads, head_dim, batch_size=1
                ),
                "formula_check_bytes": kv_cache_bytes(
                    seq_len, num_layers, num_kv_heads, head_dim, dtype_bytes, batch_size=1
                ),
            }
        )

    grid: dict[str, list[float]] = {}
    for kv in grid_kv_heads:
        grid[str(kv)] = [
            kv_cache_bytes(seq_len, grid_layers, kv, head_dim, dtype_bytes) / (1024.0 ** 3)
            for seq_len in seq_lens
        ]

    # 실제 캐시 객체로 공식 검증 (토이 설정)
    toy_d_model, toy_heads = 32, 8
    toy_seq_len = 8
    toy_rng = random.Random(1010)
    toy_X = _random_matrix(toy_rng, toy_seq_len, toy_d_model)
    verification: list[dict[str, object]] = []
    for kv in (8, 4, 2, 1):
        attn = GroupedQueryAttention(toy_d_model, toy_heads, kv, seed=0)
        cache = GQAKVCache(1, kv, attn.d_k)
        for row in toy_X:
            attn.decode_step(row, cache)
        expected = kv_cache_scalars(toy_seq_len, 1, kv, attn.d_k)
        verification.append(
            {
                "num_kv_heads": kv,
                "kind": attn.kind,
                "cache_scalars": cache.num_scalars(),
                "expected_scalars": expected,
                "cache_bytes_fp16": cache.num_bytes(2),
                "expected_bytes_fp16": kv_cache_bytes(toy_seq_len, 1, kv, attn.d_k, 2),
                "matches_formula": cache.num_scalars() == expected,
                "ratio_vs_mha": cache.num_scalars()
                / kv_cache_scalars(toy_seq_len, 1, toy_heads, attn.d_k),
            }
        )

    return {
        "description": "KV cache size arithmetic for GQA/MQA (formula-based, not GPU-measured)",
        "config": {
            "head_dim": head_dim,
            "dtype_bytes": dtype_bytes,
            "grid_layers": grid_layers,
            "note": "산술 계산이다. 실제 런타임 오버헤드·할당자 단편화는 포함하지 않는다.",
        },
        "llm_configs": llm_rows,
        "context_grid": {
            "seq_lens": list(seq_lens),
            "kv_heads": list(grid_kv_heads),
            "num_layers": grid_layers,
            "head_dim": head_dim,
            "dtype_bytes": dtype_bytes,
            "gib": grid,
        },
        "toy_cache_verification": verification,
    }


# ---------------------------------------------------------------------------
# [3] 디코딩 비용
# ---------------------------------------------------------------------------
def _decode_benchmark(
    d_model: int,
    num_heads: int,
    num_kv_heads: int,
    context_len: int,
    steps: int,
    repeats: int,
    seed: int,
) -> dict[str, object]:
    """프롬프트(context_len) + steps 토큰을 decode_step으로 처리하는 시간(중앙값)."""
    attn = GroupedQueryAttention(d_model, num_heads, num_kv_heads, seed=seed)
    rng = random.Random(seed + 77)
    prompt = _random_matrix(rng, context_len, d_model)
    next_tokens = _random_matrix(rng, steps, d_model)
    times_ms: list[float] = []
    cache_scalars = 0
    for _ in range(repeats):
        cache = GQAKVCache(1, num_kv_heads, attn.d_k)
        start = time.perf_counter()
        for row in prompt:
            attn.decode_step(row, cache)
        for row in next_tokens:
            attn.decode_step(row, cache)
        elapsed = (time.perf_counter() - start) * 1000.0
        times_ms.append(elapsed)
        cache_scalars = cache.num_scalars()
    return {
        "num_kv_heads": num_kv_heads,
        "kind": attn.kind,
        "median_ms": statistics.median(times_ms),
        "min_ms": min(times_ms),
        "max_ms": max(times_ms),
        "runs_ms": times_ms,
        "total_tokens": context_len + steps,
        "ms_per_token": statistics.median(times_ms) / (context_len + steps),
        "cache_scalars_end": cache_scalars,
    }


def run_decode_cost_experiment(
    d_model: int = COST_D_MODEL,
    num_heads: int = COST_HEADS,
    head_dim: int = LLM_HEAD_DIM,
    ctx: int = COST_CTX,
    kv_values: Sequence[int] = COST_KV_VALUES,
    timing_d_model: int = TIMING_D_MODEL,
    timing_heads: int = TIMING_HEADS,
    timing_kv_values: Sequence[int] = TIMING_KV_VALUES,
    timing_ctx: int = TIMING_CTX,
    timing_steps: int = TIMING_STEPS,
    timing_repeats: int = TIMING_REPEATS,
    timing_seed: int = TIMING_SEED,
    run_timing: bool = True,
) -> dict[str, object]:
    """토큰당 산술 곱셈 수와 실제 Python 디코딩 시간."""
    arithmetic_rows: list[dict[str, object]] = []
    mha_total: float | None = None
    for kv in kv_values:
        q_proj = 2 * d_model * d_model
        kv_proj = kv_projection_scalars(d_model, kv, head_dim)
        o_proj = 2 * d_model * d_model
        scores = score_scalars(ctx, num_heads, head_dim)  # QK^T + AV
        total = q_proj + kv_proj + o_proj + scores
        if mha_total is None:
            mha_total = float(total)
        arithmetic_rows.append(
            {
                "num_kv_heads": kv,
                "kind": "MHA" if kv == num_heads else ("MQA" if kv == 1 else "GQA"),
                "kv_read_scalars_per_token_per_layer": kv_read_scalars(ctx, kv, head_dim),
                "kv_read_ratio_vs_mha": kv / num_heads,
                "score_scalars_per_token_per_layer": scores,
                "score_ratio_vs_mha": 1.0,  # H는 그대로
                "q_projection_scalars": q_proj,
                "kv_projection_scalars": kv_proj,
                "o_projection_scalars": o_proj,
                "total_scalars_per_token_per_layer": total,
                "total_ratio_vs_mha": total / mha_total,
                "savings_vs_mha_pct": 100.0 * (1.0 - total / mha_total),
            }
        )

    timing_rows: list[dict[str, object]] = []
    if run_timing:
        for kv in timing_kv_values:
            timing_rows.append(
                _decode_benchmark(
                    timing_d_model,
                    timing_heads,
                    kv,
                    timing_ctx,
                    timing_steps,
                    timing_repeats,
                    timing_seed,
                )
            )
        baseline = timing_rows[0]["median_ms"]
        for row in timing_rows:
            row["speedup_vs_mha"] = baseline / row["median_ms"]

    return {
        "description": "Per-token decode arithmetic (unchanged score work, reduced KV reads) and Python timing",
        "config": {
            "arithmetic": {
                "d_model": d_model,
                "num_heads": num_heads,
                "head_dim": head_dim,
                "ctx": ctx,
                "kv_values": list(kv_values),
            },
            "timing": {
                "d_model": timing_d_model,
                "num_heads": timing_heads,
                "kv_values": list(timing_kv_values),
                "ctx": timing_ctx,
                "steps": timing_steps,
                "repeats": timing_repeats,
                "seed": timing_seed,
            },
        },
        "arithmetic_rows": arithmetic_rows,
        "timing_rows": timing_rows,
    }


# ---------------------------------------------------------------------------
# [4] 품질과 uptraining
# ---------------------------------------------------------------------------
def _zeros_like(param: list[float] | list[list[float]]) -> list[float] | list[list[float]]:
    if param and isinstance(param[0], list):
        return [[0.0] * len(row) for row in param]  # type: ignore[union-attr]
    return [0.0] * len(param)


def _add_inplace(accumulator: object, source: object) -> None:
    if source and isinstance(source[0], list):  # type: ignore[index]
        for acc_row, src_row in zip(accumulator, source):  # type: ignore[arg-type]
            for i in range(len(acc_row)):
                acc_row[i] += src_row[i]
    else:
        for i in range(len(accumulator)):  # type: ignore[arg-type]
            accumulator[i] += source[i]  # type: ignore[index]


def _assign_like(target: object, source: object) -> None:
    if source and isinstance(source[0], list):  # type: ignore[index]
        for dst_row, src_row in zip(target, source):  # type: ignore[arg-type]
            for i in range(len(dst_row)):
                dst_row[i] = src_row[i]
    else:
        for i in range(len(target)):  # type: ignore[arg-type]
            target[i] = source[i]  # type: ignore[index]


def lookup_mse(model: GroupedQueryAttention, sequences: Sequence[tuple[list[list[float]], list[list[float]]]]) -> float:
    """이중 조회 과제의 평가 MSE (Day 05의 mean_squared_error와 같은 정의)."""
    total = 0.0
    count = 0
    for X, Y in sequences:
        out, _ = model.forward(X)
        for pred_row, target_row in zip(out, Y):
            for a, b in zip(pred_row, target_row):
                total += (a - b) ** 2
                count += 1
    if count == 0:
        raise ValueError("평가할 시퀀스가 비어 있습니다")
    return total / count


def train_lookup_model(
    model: GroupedQueryAttention,
    seed: int,
    steps: int,
    eval_sequences: Sequence[tuple[list[list[float]], list[list[float]]]],
    batch_size: int = LOOKUP_BATCH,
    learning_rate: float = LOOKUP_LR,
    eval_every: int = LOOKUP_EVAL_EVERY,
    checkpoints: Sequence[int] | None = None,
) -> tuple[GroupedQueryAttention, dict[str, object]]:
    """GQA 층 하나를 이중 조회 과제로 Adam 학습한다.

    checkpoints가 주어지면 그 스텝들에서도(0 포함) 평가한다. 아니면 eval_every마다.
    """
    if steps < 1:
        raise ValueError("steps는 1 이상이어야 합니다")
    if batch_size < 1:
        raise ValueError("batch_size는 1 이상이어야 합니다")
    optimizer = Adam(model, learning_rate=learning_rate)
    rng = random.Random(LOOKUP_TRAIN_SEED + seed)
    checkpoint_set = set(checkpoints) if checkpoints is not None else None

    eval_mse: dict[int, float] = {0: lookup_mse(model, eval_sequences)}

    for step in range(1, steps + 1):
        accumulators = [_zeros_like(values) for values, _ in model.parameter_pairs()]
        for _ in range(batch_size):
            X, Y = make_lookup_sequence(rng)
            out, _ = model.forward(X)
            dY = [
                [
                    2.0 * (out[i][j] - Y[i][j]) / (batch_size * LOOKUP_N * LOOKUP_D_MODEL)
                    for j in range(LOOKUP_D_MODEL)
                ]
                for i in range(LOOKUP_N)
            ]
            model.backward(dY)
            for (_, grads), acc in zip(model.parameter_pairs(), accumulators):
                _add_inplace(acc, grads)
        for (_, grads), acc in zip(model.parameter_pairs(), accumulators):
            _assign_like(grads, acc)
        optimizer.step()

        if checkpoint_set is not None:
            if step in checkpoint_set:
                eval_mse[step] = lookup_mse(model, eval_sequences)
        elif step % eval_every == 0 or step == steps:
            eval_mse[step] = lookup_mse(model, eval_sequences)

    record_steps = sorted(eval_mse)
    return model, {
        "record_steps": record_steps,
        "eval_mse": [eval_mse[step] for step in record_steps],
    }


def head_attention_summary(
    model: GroupedQueryAttention,
    sequences: Sequence[tuple[list[list[float]], list[list[float]]]],
) -> dict[str, object]:
    """질의 head별 평균 어텐션 가중치와 prev/next 선택 비율."""
    num_heads = model.num_heads
    n = LOOKUP_N
    weight_sum = [[[0.0] * n for _ in range(n)] for _ in range(num_heads)]
    prev_weight = [0.0] * num_heads
    next_weight = [0.0] * num_heads
    prev_match = [0] * num_heads
    next_match = [0] * num_heads
    rows = 0

    for X, _ in sequences:
        _, weights = model.forward(X)
        for h in range(num_heads):
            for i in range(n):
                row = weights[h][i]
                for j in range(n):
                    weight_sum[h][i][j] += row[j]
                prev_weight[h] += row[(i - 1) % n]
                next_weight[h] += row[(i + 1) % n]
                argmax = max(range(n), key=lambda j: row[j])
                if argmax == (i - 1) % n:
                    prev_match[h] += 1
                if argmax == (i + 1) % n:
                    next_match[h] += 1
        rows += n

    if rows == 0:
        raise ValueError("요약할 시퀀스가 비어 있습니다")
    sequence_count = rows // n
    return {
        "num_heads": num_heads,
        "num_kv_heads": model.num_kv_heads,
        "kv_group_of_head": [model.kv_head_of(h) for h in range(num_heads)],
        "mean_weights": [
            [[weight_sum[h][i][j] / sequence_count for j in range(n)] for i in range(n)]
            for h in range(num_heads)
        ],
        "prev_weight": [value / rows for value in prev_weight],
        "next_weight": [value / rows for value in next_weight],
        "prev_match_rate": [value / rows for value in prev_match],
        "next_match_rate": [value / rows for value in next_match],
        "rows": rows,
    }


def symmetric_eigenvalues(matrix: Sequence[Sequence[float]]) -> list[float]:
    """대칭 행렬의 고윳값(Jacobi 회전). 작은 행렬(4x4)용 순수 Python 구현."""
    n = len(matrix)
    if n == 0:
        raise ValueError("빈 행렬입니다")
    a = [[float(value) for value in row] for row in matrix]
    for i in range(n):
        if len(a[i]) != n:
            raise ValueError("정사각 행렬이어야 합니다")
    for _ in range(100):
        off = math.sqrt(sum(a[i][j] ** 2 for i in range(n) for j in range(n) if i != j))
        if off < 1e-14:
            break
        for p in range(n - 1):
            for q in range(p + 1, n):
                if abs(a[p][q]) < 1e-18:
                    continue
                theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q])
                t = math.copysign(1.0, theta) / (abs(theta) + math.sqrt(theta * theta + 1.0))
                c = 1.0 / math.sqrt(t * t + 1.0)
                s = t * c
                app, aqq, apq = a[p][p], a[q][q], a[p][q]
                for k in range(n):
                    if k != p and k != q:
                        akp, akq = a[k][p], a[k][q]
                        a[k][p] = a[p][k] = c * akp - s * akq
                        a[k][q] = a[q][k] = s * akp + c * akq
                a[p][p] = app - t * apq
                a[q][q] = aqq + t * apq
                a[p][q] = a[q][p] = 0.0
    return [a[i][i] for i in range(n)]


def best_rank_r_mse(Y: Sequence[Sequence[float]], rank: int) -> float:
    """행렬 Y(n x m)의 최선 랭크-r 근사 MSE = (Frobenius 잔차)^2 / (n*m).

    Y Y^T (n x n)의 고윳값 = 특잇값^2. 상위 r개를 남기고 버린 고윳값 합 / (n*m).
    """
    n = len(Y)
    if n == 0 or not Y[0]:
        raise ValueError("빈 행렬입니다")
    m = len(Y[0])
    if rank < 0:
        raise ValueError("rank는 0 이상이어야 합니다")
    gram = [
        [sum(Y[i][t] * Y[j][t] for t in range(m)) for j in range(n)]
        for i in range(n)
    ]
    eigs = sorted((max(0.0, value) for value in symmetric_eigenvalues(gram)), reverse=True)
    residual = sum(eigs[rank:])
    return residual / (n * m)


def value_dimension_floor(
    sequences: Sequence[tuple[list[list[float]], list[list[float]]]],
    ranks: Sequence[int] = (1, 2, 3, 4),
) -> dict[str, object]:
    """이중 조회 목표를 랭크 r로 근사할 때의 최소 MSE (시퀀스 평균)."""
    floors = {}
    for rank in ranks:
        floors[str(rank)] = mean([best_rank_r_mse(Y, rank) for _, Y in sequences])
    ranks_observed = []
    for _, Y in sequences:
        n = len(Y)
        m = len(Y[0])
        gram = [
            [sum(Y[i][t] * Y[j][t] for t in range(m)) for j in range(n)]
            for i in range(n)
        ]
        eigs = symmetric_eigenvalues(gram)
        ranks_observed.append(sum(1 for value in eigs if value > 1e-9))
    return {
        "definition": "단일 attention 층 출력 Y_hat의 행 공간은 KV 값 공간(G*d_k 차원) 안에 있다",
        "rank_floors_mse": floors,
        "target_rank_min": min(ranks_observed),
        "target_rank_max": max(ranks_observed),
    }


def run_quality_experiment(
    steps: int = LOOKUP_STEPS,
    seeds: Sequence[int] = LOOKUP_SEEDS,
    eval_n: int = LOOKUP_EVAL_N,
    eval_seed: int = LOOKUP_EVAL_SEED,
    batch_size: int = LOOKUP_BATCH,
    learning_rate: float = LOOKUP_LR,
    eval_every: int = LOOKUP_EVAL_EVERY,
    variants: Sequence[dict[str, object]] = QUALITY_VARIANTS,
    uptrain_targets: Sequence[dict[str, object]] = UPTRAIN_TARGETS,
    run_uptraining: bool = True,
) -> dict[str, object]:
    """단일 GQA 층의 이중 조회 학습: MHA/GQA/MQA 품질과 MHA→GQA/MQA uptraining."""
    eval_sequences = build_lookup_eval_set(eval_n, eval_seed)
    baseline = mean([value * value for _, Y in eval_sequences for row in Y for value in row])
    floor = value_dimension_floor(eval_sequences)

    from_scratch: list[dict[str, object]] = []
    trained_models: dict[tuple[str, int], GroupedQueryAttention] = {}

    for variant in variants:
        name = str(variant["name"])
        num_heads = int(variant["num_heads"])
        num_kv_heads = int(variant["num_kv_heads"])
        runs: list[dict[str, object]] = []
        for seed in seeds:
            model = GroupedQueryAttention(LOOKUP_D_MODEL, num_heads, num_kv_heads, seed=seed)
            model, history = train_lookup_model(
                model,
                seed,
                steps,
                eval_sequences,
                batch_size=batch_size,
                learning_rate=learning_rate,
                eval_every=eval_every,
            )
            trained_models[(name, seed)] = model
            runs.append({"seed": seed, **history})
        record_steps = runs[0]["record_steps"]
        finals = [run["eval_mse"][-1] for run in runs]
        mean_curve = [
            mean([run["eval_mse"][index] for run in runs]) for index in range(len(record_steps))
        ]
        std_curve = [
            std([run["eval_mse"][index] for run in runs]) for index in range(len(record_steps))
        ]
        sample = GroupedQueryAttention(LOOKUP_D_MODEL, num_heads, num_kv_heads, seed=0)
        from_scratch.append(
            {
                "name": name,
                "label": variant["label"],
                "num_heads": num_heads,
                "num_kv_heads": num_kv_heads,
                "d_k": sample.d_k,
                "group_size": sample.group_size,
                "value_dim": num_kv_heads * sample.d_k,
                "num_parameters": sample.num_parameters(),
                "final_mse_mean": mean(finals),
                "final_mse_std": std(finals),
                "seed_final_mse": finals,
                "record_steps": record_steps,
                "mean_curve": mean_curve,
                "std_curve": std_curve,
                "runs": runs,
            }
        )

    uptraining: list[dict[str, object]] = []
    if run_uptraining:
        source_name = "mha_h4"
        for target in uptrain_targets:
            t_name = str(target["name"])
            t_kv = int(target["num_kv_heads"])
            t_steps = int(target["steps"])
            t_checkpoints = tuple(int(x) for x in target["checkpoints"])
            runs = []
            for seed in seeds:
                source = trained_models.get((source_name, seed))
                if source is None:
                    raise ValueError("uptraining 원본 MHA 모델이 없습니다")
                mha_mse = lookup_mse(source, eval_sequences)
                pooled = mean_pool_kv_to_gqa(source, t_kv)
                pooled_mse = lookup_mse(pooled, eval_sequences)
                fine, history = train_lookup_model(
                    pooled,
                    seed,
                    t_steps,
                    eval_sequences,
                    batch_size=batch_size,
                    learning_rate=learning_rate,
                    checkpoints=t_checkpoints,
                )
                runs.append(
                    {
                        "seed": seed,
                        "mha_mse": mha_mse,
                        "pooled_mse": pooled_mse,
                        **history,
                    }
                )
            record_steps = runs[0]["record_steps"]
            mean_curve = [
                mean([run["eval_mse"][index] for run in runs]) for index in range(len(record_steps))
            ]
            uptraining.append(
                {
                    "name": t_name,
                    "label": target["label"],
                    "target_num_kv_heads": t_kv,
                    "steps": t_steps,
                    "mha_mse_mean": mean([run["mha_mse"] for run in runs]),
                    "pooled_mse_mean": mean([run["pooled_mse"] for run in runs]),
                    "pooled_mse_std": std([run["pooled_mse"] for run in runs]),
                    "final_mse_mean": mean([run["eval_mse"][-1] for run in runs]),
                    "final_mse_std": std([run["eval_mse"][-1] for run in runs]),
                    "record_steps": record_steps,
                    "mean_curve": mean_curve,
                    "runs": runs,
                }
            )

    attention_summaries: dict[str, object] = {}
    for variant in variants:
        name = str(variant["name"])
        model = trained_models.get((name, seeds[0]))
        if model is not None:
            attention_summaries[name] = head_attention_summary(model, eval_sequences)

    return {
        "description": "Dual lookup task: MHA vs GQA vs MQA from scratch, and MHA->GQA/MQA mean-pool uptraining",
        "config": {
            "lookup_n": LOOKUP_N,
            "lookup_content": LOOKUP_CONTENT,
            "d_model": LOOKUP_D_MODEL,
            "steps": steps,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "eval_every": eval_every,
            "eval_n": eval_n,
            "eval_seed": eval_seed,
            "seeds": list(seeds),
            "baseline_mse": baseline,
        },
        "value_dimension_floor": floor,
        "from_scratch": from_scratch,
        "uptraining": uptraining,
        "attention_summaries": attention_summaries,
    }


# ---------------------------------------------------------------------------
# 전체 실행
# ---------------------------------------------------------------------------
def run_all(run_timing: bool = True) -> dict[str, object]:
    started = time.perf_counter()
    payload: dict[str, object] = {
        "title": "Day 10 — Grouped-Query Attention (GQA) & Multi-Query Attention (MQA)",
        "structure_experiment": run_structure_experiment(),
        "cache_experiment": run_cache_experiment(),
        "decode_cost_experiment": run_decode_cost_experiment(run_timing=run_timing),
        "quality_experiment": run_quality_experiment(),
    }
    payload["elapsed_seconds"] = time.perf_counter() - started
    return payload


def main() -> None:
    payload = run_all()
    path = save_results(payload)
    print(f"저장: {path} ({payload['elapsed_seconds']:.1f}초)")
    print("\n[1] 파라미터 수 (d_model=32, H=8)")
    for row in payload["structure_experiment"]["rows"]:
        print(
            f"  {row['kind']:>3} KV={row['num_kv_heads']} group={row['group_size']} "
            f"params={row['num_parameters']} ({row['param_ratio_vs_mha']:.3f}x) "
            f"KV cache={row['kv_cache_ratio_vs_mha']:.3f}x"
        )
    print("\n[2] KV 캐시 (LLM급 산술)")
    for row in payload["cache_experiment"]["llm_configs"]:
        print(
            f"  {row['name']:<38} 토큰당 {row['kv_cache_kib_per_token']:>7.1f} KiB "
            f"전체 {row['kv_cache_gib_total']:>6.2f} GiB"
        )
    print("\n[3] 토큰당 디코딩 산술 (d=4096, H=32, ctx=4096)")
    for row in payload["decode_cost_experiment"]["arithmetic_rows"]:
        print(
            f"  KV={row['num_kv_heads']:>2}: KV읽기 {row['kv_read_ratio_vs_mha']:.3f}x, "
            f"점수 {row['score_ratio_vs_mha']:.3f}x, 총 {row['total_ratio_vs_mha']:.3f}x"
        )
    for row in payload["decode_cost_experiment"]["timing_rows"]:
        print(f"  타이밍 KV={row['num_kv_heads']}: {row['median_ms']:.1f} ms")
    print("\n[4] 이중 조회 MSE (기준선 {:.4f})".format(payload["quality_experiment"]["config"]["baseline_mse"]))
    for row in payload["quality_experiment"]["from_scratch"]:
        print(
            f"  {row['label']:<28} value_dim={row['value_dim']} params={row['num_parameters']} "
            f"MSE={row['final_mse_mean']:.6g} ± {row['final_mse_std']:.2g}"
        )
    for row in payload["quality_experiment"]["uptraining"]:
        print(
            f"  {row['label']:<18} MHA {row['mha_mse_mean']:.4g} → 풀링 직후 "
            f"{row['pooled_mse_mean']:.4g} → {row['steps']}스텝 후 {row['final_mse_mean']:.4g}"
        )


if __name__ == "__main__":
    main()
