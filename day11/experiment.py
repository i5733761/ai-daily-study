"""Day 11 실험 - KV Cache Quantization(INT8/INT4): 양자화 오차·어텐션 오차·품질·메모리.

실험은 네 부분이다.

[1] 양자화 오차 (quantization_error_experiment)
    K는 채널 방향 이상치(4개 채널에 ±6 offset), V는 토큰 방향 이상치(10% 토큰이 5배)를 가진
    128 x 64 행렬을 만든다. 12가지 배치(bits × per-tensor/token/channel/group, 대칭·비대칭)로
    양자화해 SQNR(dB)·상대 오차·최대 절대 오차를 잰다.
    채널별/토큰별 오차 프로필도 저장해 per-token이 채널 이상치에, per-channel이 토큰 이상치에
    약한 이유를 본다.

[2] 어텐션 출력 오차 (attention_error_experiment)
    토큰 256, head_dim 64, 질의 32개. fp16 어텐션과 양자화 캐시 어텐션을 비교해
    출력 상대 오차·최대 오차, 어텐션 가중치 TV 거리, argmax 일치율을 잰다.
    K만 양자화 / V만 양자화 / 둘 다를 나눠 **K 양자화가 softmax를 통해 더 민감한지**를 본다.
    INT4 key의 group 크기 스윕(16/32/64/128, per-token, per-channel)도 저장한다.

[3] 품질 (quality_experiment)
    Day 10의 GQA 층(H=2, KV=2, d_k=4, d_model=8)을 Day 05 이중 조회 과제로 400스텝 학습한 뒤
    (시드 0·1·2), 학습된 가중치는 그대로 두고 KV 캐시만 양자화(post-training)해 평가 MSE를 잰다.
    fp16 기준선과 INT8/INT4·토큰/채널/혼합(K INT4 채널 + V INT8 토큰)을 비교하고,
    학습된 모델의 캐시 SQNR도 함께 기록한다.

[4] 메모리 (memory_experiment)
    Day 10의 LLM급 설정(7B/8B/70B, head_dim 128)에서 fp16 대비 INT8·INT4·혼합 캐시 크기를
    스케일·offset 보조 바이트까지 포함해 계산한다(GiB, MHA 대비 비율, 토큰당 바이트).
    컨텍스트 512..16384 격자와 실제 QuantizedKVCache와 공식의 일치 확인(검증)도 저장한다.
    ※ 전부 구현 공식의 산술이며 GPU 실측이 아니다.

실행:
    python3 day11/experiment.py
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from typing import Sequence

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:  # 스크립트로 단독 실행될 때 day05/day10/day11을 찾기 위해
    sys.path.insert(0, _ROOT)

try:  # 패키지로 import 될 때
    from . import kvquant as kq
    from .kvquant import (
        QuantError,
        QuantizedKVCache,
        attention_metrics,
        check_matrix,
        error_summary,
        kv_cache_fp16_bytes,
        kv_cache_quant_bytes,
        mixed_cache_bytes,
        quantize,
        quantize_dequantize,
        softmax,
        sqnr_db,
        storage_bytes,
    )
except ImportError:  # 폴더 안에서 단독 실행될 때
    import kvquant as kq  # type: ignore[no-redef]
    from kvquant import (  # type: ignore[no-redef]
        QuantError,
        QuantizedKVCache,
        attention_metrics,
        check_matrix,
        error_summary,
        kv_cache_fp16_bytes,
        kv_cache_quant_bytes,
        mixed_cache_bytes,
        quantize,
        quantize_dequantize,
        softmax,
        sqnr_db,
        storage_bytes,
    )

from day10.experiment import (  # type: ignore[import-not-found]
    lookup_mse,
    train_lookup_model,
)
from day10.gqa import GroupedQueryAttention  # type: ignore[import-not-found]
from day05.experiment import build_lookup_eval_set  # type: ignore[import-not-found]

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULT_DIR = os.path.join(BASE_DIR, "results")
RESULT_PATH = os.path.join(RESULT_DIR, "day11_results.json")

# ---------------------------------------------------------------------------
# 공통 설정
# ---------------------------------------------------------------------------
# [1] 양자화 오차용 K/V 행렬
KV_ROWS = 128
KV_COLS = 64
KV_SEED = 11
KEY_OUTLIER_CHANNELS = 4
KEY_OUTLIER_OFFSET = 6.0
VALUE_OUTLIER_FRACTION = 0.1
VALUE_OUTLIER_SCALE = 5.0
BASE_STD = 1.0

# [2] 어텐션 오차
ATTN_SEQ_LEN = 256
ATTN_HEAD_DIM = 64
ATTN_QUERIES = 32
ATTN_SEED = 21
GROUP_SWEEP_SIZES = (16, 32, 64, 128)

# [3] 품질 — Day 10 이중 조회 과제(H=2, KV=2 → d_k=4)
LOOKUP_D_MODEL = 8
LOOKUP_HEADS = 2
LOOKUP_KV_HEADS = 2
LOOKUP_STEPS = 400
LOOKUP_BATCH = 16
LOOKUP_LR = 0.02
LOOKUP_EVAL_EVERY = 50
LOOKUP_EVAL_N = 64
LOOKUP_EVAL_SEED = 2026
LOOKUP_SEEDS = (0, 1, 2)

# [4] 메모리 — Day 10과 같은 LLM급 산술
LLM_HEAD_DIM = 128
LLM_FP16_BYTES = 2
CONTEXT_GRID_SEQ_LENS = (512, 1024, 2048, 4096, 8192, 16384)
CONTEXT_GRID_LAYERS = 32
CONTEXT_GRID_KV_HEADS = 32
LLM_CONFIGS = (
    {"name": "7B급 MHA (H=32, KV=32)", "num_heads": 32, "num_kv_heads": 32, "num_layers": 32, "seq_len": 4096},
    {"name": "7B급 GQA (H=32, KV=8)", "num_heads": 32, "num_kv_heads": 8, "num_layers": 32, "seq_len": 4096},
    {"name": "7B급 MQA (H=32, KV=1)", "num_heads": 32, "num_kv_heads": 1, "num_layers": 32, "seq_len": 4096},
    {"name": "8B급 GQA (H=32, KV=8, ctx 8192)", "num_heads": 32, "num_kv_heads": 8, "num_layers": 32, "seq_len": 8192},
    {"name": "70B급 GQA (H=64, KV=8, 80층, ctx 4096)", "num_heads": 64, "num_kv_heads": 8, "num_layers": 80, "seq_len": 4096},
)


def spec(bits: int, mode: str = "per_token", group_size: int | None = None, symmetric: bool = True) -> dict[str, object]:
    return {"bits": bits, "mode": mode, "group_size": group_size, "symmetric": symmetric}


def _spec_kwargs(s: dict[str, object]) -> dict[str, object]:
    return {
        "bits": s["bits"],
        "mode": s.get("mode", "per_token"),
        "group_size": s.get("group_size"),
        "symmetric": s.get("symmetric", True),
    }


# 자주 쓰는 스펙
S8_T = spec(8, "per_token")
S8_C = spec(8, "per_channel")
S8_TA = spec(8, "per_token", symmetric=False)
S4_T = spec(4, "per_token")
S4_C = spec(4, "per_channel")
S4_TA = spec(4, "per_token", symmetric=False)
S4_CA = spec(4, "per_channel", symmetric=False)
S4_G32 = spec(4, "per_group_rows", 32)

# [1] 양자화 배치 12종
QUANT_SCHEMES = (
    {"name": "int8_tensor", "label": "INT8 per-tensor", "spec": spec(8, "per_tensor")},
    {"name": "int8_token", "label": "INT8 per-token", "spec": S8_T},
    {"name": "int8_channel", "label": "INT8 per-channel", "spec": S8_C},
    {"name": "int8_group_t32", "label": "INT8 group(t,32)", "spec": spec(8, "per_group_rows", 32)},
    {"name": "int8_token_asym", "label": "INT8 per-token 비대칭", "spec": S8_TA},
    {"name": "int4_tensor", "label": "INT4 per-tensor", "spec": spec(4, "per_tensor")},
    {"name": "int4_token", "label": "INT4 per-token", "spec": S4_T},
    {"name": "int4_channel", "label": "INT4 per-channel", "spec": S4_C},
    {"name": "int4_group_t32", "label": "INT4 group(t,32)", "spec": S4_G32},
    {"name": "int4_group_c32", "label": "INT4 group(c,32)", "spec": spec(4, "per_group_cols", 32)},
    {"name": "int4_token_asym", "label": "INT4 per-token 비대칭", "spec": S4_TA},
    {"name": "int4_channel_asym", "label": "INT4 per-channel 비대칭", "spec": S4_CA},
)

# [2] 어텐션 오차 비교 설정: (K 스펙, V 스펙)
ATTENTION_CONFIGS = (
    {"name": "fp16", "label": "fp16 (기준)", "k": None, "v": None},
    {"name": "k_int8_token", "label": "K INT8·토큰", "k": S8_T, "v": None},
    {"name": "k_int4_channel", "label": "K INT4·채널", "k": S4_C, "v": None},
    {"name": "k_int4_token", "label": "K INT4·토큰", "k": S4_T, "v": None},
    {"name": "v_int8_token", "label": "V INT8·토큰", "k": None, "v": S8_T},
    {"name": "v_int4_token", "label": "V INT4·토큰", "k": None, "v": S4_T},
    {"name": "v_int4_channel", "label": "V INT4·채널", "k": None, "v": S4_C},
    {"name": "both_int8_token", "label": "둘 다 INT8·토큰", "k": S8_T, "v": S8_T},
    {"name": "both_int4_token", "label": "둘 다 INT4·토큰 (naive)", "k": S4_T, "v": S4_T},
    {"name": "k4c_v8t", "label": "K INT4·채널 + V INT8·토큰", "k": S4_C, "v": S8_T},
    {"name": "k4c_v4t", "label": "K INT4·채널 + V INT4·토큰", "k": S4_C, "v": S4_T},
)

# [3] 품질 비교 설정
QUALITY_CONFIGS = (
    {"name": "fp16", "label": "fp16 (기준)", "k": None, "v": None},
    {"name": "both_int8_token", "label": "둘 다 INT8·토큰", "k": S8_T, "v": S8_T},
    {"name": "both_int8_channel", "label": "둘 다 INT8·채널", "k": S8_C, "v": S8_C},
    {"name": "both_int4_token", "label": "둘 다 INT4·토큰", "k": S4_T, "v": S4_T},
    {"name": "both_int4_channel", "label": "둘 다 INT4·채널", "k": S4_C, "v": S4_C},
    {"name": "k4c_v4t", "label": "K INT4·채널 + V INT4·토큰", "k": S4_C, "v": S4_T},
    {"name": "k4c_v8t", "label": "K INT4·채널 + V INT8·토큰", "k": S4_C, "v": S8_T},
    {"name": "k_int4_channel_only", "label": "K INT4·채널만 (V fp16)", "k": S4_C, "v": None},
    {"name": "v_int4_token_only", "label": "V INT4·토큰만 (K fp16)", "k": None, "v": S4_T},
)

# [4] 메모리 정밀도 비교
PRECISIONS = (
    {"name": "fp16", "label": "fp16", "k": None, "v": None},
    {"name": "int8_token", "label": "INT8 per-token", "k": S8_T, "v": S8_T},
    {"name": "int4_group32", "label": "INT4 group(t,32)", "k": S4_G32, "v": S4_G32},
    {"name": "int4_token", "label": "INT4 per-token", "k": S4_T, "v": S4_T},
    {"name": "mixed_k4c_v8t", "label": "K INT4 채널 + V INT8 토큰", "k": S4_C, "v": S8_T},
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


# ---------------------------------------------------------------------------
# 데이터 생성
# ---------------------------------------------------------------------------
def make_key_matrix(
    rows: int,
    cols: int,
    seed: int,
    outlier_channels: int = KEY_OUTLIER_CHANNELS,
    outlier_offset: float = KEY_OUTLIER_OFFSET,
    base_std: float = BASE_STD,
) -> tuple[list[list[float]], list[int]]:
    """채널 방향 이상치가 있는 Key 행렬.

    모든 토큰에 걸쳐 특정 채널 몇 개에 큰 offset(부호 번갈아)이 더해진다.
    실제 LLM의 Key에서 반복 관찰되는 채널 이상치를 흉내 낸 것이다.
    """
    if rows < 1 or cols < 1:
        raise ValueError("rows, cols는 1 이상이어야 합니다")
    if not (0 <= outlier_channels <= cols):
        raise ValueError("outlier_channels는 0..cols 범위여야 합니다")
    rng = random.Random(seed)
    matrix = [[rng.gauss(0.0, base_std) for _ in range(cols)] for _ in range(rows)]
    channels = sorted(rng.sample(range(cols), outlier_channels))
    for idx, channel in enumerate(channels):
        offset = outlier_offset if idx % 2 == 0 else -outlier_offset
        for i in range(rows):
            matrix[i][channel] += offset
    return matrix, channels


def make_value_matrix(
    rows: int,
    cols: int,
    seed: int,
    outlier_fraction: float = VALUE_OUTLIER_FRACTION,
    outlier_scale: float = VALUE_OUTLIER_SCALE,
    base_std: float = BASE_STD,
) -> tuple[list[list[float]], list[int]]:
    """토큰 방향 이상치가 있는 Value 행렬: 일부 토큰만 전체 채널이 outlier_scale배 크다."""
    if rows < 1 or cols < 1:
        raise ValueError("rows, cols는 1 이상이어야 합니다")
    if not (0.0 <= outlier_fraction <= 1.0):
        raise ValueError("outlier_fraction은 0..1 범위여야 합니다")
    rng = random.Random(seed)
    matrix = [[rng.gauss(0.0, base_std) for _ in range(cols)] for _ in range(rows)]
    count = int(round(rows * outlier_fraction))
    if outlier_fraction > 0.0:
        count = max(1, count)
    tokens = sorted(rng.sample(range(rows), count))
    for token in tokens:
        for j in range(cols):
            matrix[token][j] *= outlier_scale
    return matrix, tokens


# ---------------------------------------------------------------------------
# [1] 양자화 오차
# ---------------------------------------------------------------------------
def _channel_max_abs(matrix: Sequence[Sequence[float]]) -> list[float]:
    cols = len(matrix[0])
    return [max(abs(row[j]) for row in matrix) for j in range(cols)]


def _token_max_abs(matrix: Sequence[Sequence[float]]) -> list[float]:
    return [max(abs(value) for value in row) for row in matrix]


def _channel_max_abs_error(
    ref: Sequence[Sequence[float]], approx: Sequence[Sequence[float]]
) -> list[float]:
    cols = len(ref[0])
    return [max(abs(ref[i][j] - approx[i][j]) for i in range(len(ref))) for j in range(cols)]


def _token_rms_error(ref: Sequence[Sequence[float]], approx: Sequence[Sequence[float]]) -> list[float]:
    cols = len(ref[0])
    return [
        math.sqrt(sum((a - b) ** 2 for a, b in zip(r, q)) / cols)
        for r, q in zip(ref, approx)
    ]


def run_quantization_error_experiment(
    rows: int = KV_ROWS,
    cols: int = KV_COLS,
    seed: int = KV_SEED,
    schemes: Sequence[dict[str, object]] = QUANT_SCHEMES,
) -> dict[str, object]:
    """K(채널 이상치)와 V(토큰 이상치)의 양자화 오차를 배치 12종으로 비교한다."""
    keys, key_channels = make_key_matrix(rows, cols, seed)
    values, value_tokens = make_value_matrix(rows, cols, seed + 1)

    table: list[dict[str, object]] = []
    key_reconstructed: dict[str, list[list[float]]] = {}
    value_reconstructed: dict[str, list[list[float]]] = {}

    for scheme in schemes:
        name = str(scheme["name"])
        s = scheme["spec"]
        kwargs = _spec_kwargs(s)  # type: ignore[arg-type]
        k_hat = quantize_dequantize(keys, **kwargs)  # type: ignore[arg-type]
        v_hat = quantize_dequantize(values, **kwargs)  # type: ignore[arg-type]
        key_reconstructed[name] = k_hat
        value_reconstructed[name] = v_hat
        k_err = error_summary(keys, k_hat)
        v_err = error_summary(values, v_hat)
        k_bytes = storage_bytes(rows, cols, s["bits"], s["mode"], s.get("group_size"), s.get("symmetric", True))  # type: ignore[arg-type]
        v_bytes = storage_bytes(rows, cols, s["bits"], s["mode"], s.get("group_size"), s.get("symmetric", True))  # type: ignore[arg-type]
        table.append(
            {
                "name": name,
                "label": scheme["label"],
                "bits": s["bits"],
                "mode": s["mode"],
                "group_size": s.get("group_size"),
                "symmetric": s.get("symmetric", True),
                "k_sqnr_db": k_err["sqnr_db"],
                "k_relative_error": k_err["relative_error"],
                "k_max_abs_error": k_err["max_abs_error"],
                "v_sqnr_db": v_err["sqnr_db"],
                "v_relative_error": v_err["relative_error"],
                "v_max_abs_error": v_err["max_abs_error"],
                "k_total_bytes": k_bytes["total_bytes"],
                "v_total_bytes": v_bytes["total_bytes"],
            }
        )

    # 채널별 프로필 (어떤 채널이 오차를 지배하는지)
    outlier_set = set(key_channels)
    normal_channels = [j for j in range(cols) if j not in outlier_set]
    channel_max = _channel_max_abs(keys)
    err_token = _channel_max_abs_error(keys, key_reconstructed["int4_token"])
    err_channel = _channel_max_abs_error(keys, key_reconstructed["int4_channel"])
    key_profile = {
        "outlier_channels": key_channels,
        "channel_max_abs": channel_max,
        "int4_token_max_abs_error": err_token,
        "int4_channel_max_abs_error": err_channel,
        "normal_channel_mean_max_abs": mean([channel_max[j] for j in normal_channels]),
        "outlier_channel_mean_max_abs": mean([channel_max[j] for j in key_channels]) if key_channels else 0.0,
        "normal_channel_mean_error_int4_token": mean([err_token[j] for j in normal_channels]),
        "outlier_channel_mean_error_int4_token": mean([err_token[j] for j in key_channels]) if key_channels else 0.0,
        "normal_channel_mean_error_int4_channel": mean([err_channel[j] for j in normal_channels]),
        "outlier_channel_mean_error_int4_channel": mean([err_channel[j] for j in key_channels]) if key_channels else 0.0,
    }

    # 토큰별 프로필
    outlier_tokens = set(value_tokens)
    normal_tokens = [i for i in range(rows) if i not in outlier_tokens]
    token_max = _token_max_abs(values)
    v_err_token = _token_rms_error(values, value_reconstructed["int4_token"])
    v_err_channel = _token_rms_error(values, value_reconstructed["int4_channel"])
    value_profile = {
        "outlier_tokens": value_tokens,
        "token_max_abs": token_max,
        "int4_token_rms_error": v_err_token,
        "int4_channel_rms_error": v_err_channel,
        "normal_token_mean_max_abs": mean([token_max[i] for i in normal_tokens]),
        "outlier_token_mean_max_abs": mean([token_max[i] for i in value_tokens]) if value_tokens else 0.0,
        "normal_token_mean_rms_error_int4_token": mean([v_err_token[i] for i in normal_tokens]),
        "outlier_token_mean_rms_error_int4_token": mean([v_err_token[i] for i in value_tokens]) if value_tokens else 0.0,
        "normal_token_mean_rms_error_int4_channel": mean([v_err_channel[i] for i in normal_tokens]),
        "outlier_token_mean_rms_error_int4_channel": mean([v_err_channel[i] for i in value_tokens]) if value_tokens else 0.0,
    }

    return {
        "description": "K channel-outlier / V token-outlier matrices, 12 quantization layouts",
        "config": {
            "rows": rows,
            "cols": cols,
            "seed": seed,
            "value_seed": seed + 1,
            "key_outlier_channels": KEY_OUTLIER_CHANNELS,
            "key_outlier_offset": KEY_OUTLIER_OFFSET,
            "value_outlier_fraction": VALUE_OUTLIER_FRACTION,
            "value_outlier_scale": VALUE_OUTLIER_SCALE,
            "base_std": BASE_STD,
        },
        "rows": table,
        "key_channel_profile": key_profile,
        "value_token_profile": value_profile,
    }


# ---------------------------------------------------------------------------
# [2] 어텐션 출력 오차
# ---------------------------------------------------------------------------
def _transform_kv(
    matrix: list[list[float]], s: dict[str, object] | None
) -> tuple[list[list[float]], float | None]:
    if s is None:
        return matrix, None
    recon = quantize_dequantize(matrix, **_spec_kwargs(s))  # type: ignore[arg-type]
    return recon, sqnr_db(matrix, recon)


def run_attention_error_experiment(
    seq_len: int = ATTN_SEQ_LEN,
    head_dim: int = ATTN_HEAD_DIM,
    num_queries: int = ATTN_QUERIES,
    seed: int = ATTN_SEED,
    configs: Sequence[dict[str, object]] = ATTENTION_CONFIGS,
    group_sizes: Sequence[int] = GROUP_SWEEP_SIZES,
) -> dict[str, object]:
    """fp16 어텐션과 양자화 KV 캐시 어텐션의 출력·가중치 오차를 비교한다."""
    keys, key_channels = make_key_matrix(seq_len, head_dim, seed)
    values, value_tokens = make_value_matrix(seq_len, head_dim, seed + 1)
    rng = random.Random(seed + 2)
    queries = [[rng.gauss(0.0, 1.0) for _ in range(head_dim)] for _ in range(num_queries)]

    table: list[dict[str, object]] = []
    for cfg in configs:
        name = str(cfg["name"])
        k_spec = cfg["k"]
        v_spec = cfg["v"]
        k_hat, k_sqnr = _transform_kv(keys, k_spec)  # type: ignore[arg-type]
        v_hat, v_sqnr = _transform_kv(values, v_spec)  # type: ignore[arg-type]
        metrics = attention_metrics(queries, keys, values, k_hat, v_hat)
        table.append(
            {
                "name": name,
                "label": cfg["label"],
                "k_label": k_spec["mode"] + f"·INT{k_spec['bits']}" if k_spec is not None else "fp16",
                "v_label": v_spec["mode"] + f"·INT{v_spec['bits']}" if v_spec is not None else "fp16",
                "k_sqnr_db": k_sqnr,
                "v_sqnr_db": v_sqnr,
                **metrics,
            }
        )

    # INT4 key group sweep (V는 fp16)
    sweep_rows: list[dict[str, object]] = []
    for g in group_sizes:
        s = spec(4, "per_group_rows", int(g))
        k_hat, k_sqnr = _transform_kv(keys, s)
        metrics = attention_metrics(queries, keys, values, k_hat, values)
        sweep_rows.append(
            {
                "name": f"int4_group_t{g}",
                "group_size": int(g),
                "k_sqnr_db": k_sqnr,
                **metrics,
            }
        )
    for name, s in (("int4_token", S4_T), ("int4_channel", S4_C)):
        k_hat, k_sqnr = _transform_kv(keys, s)
        metrics = attention_metrics(queries, keys, values, k_hat, values)
        sweep_rows.append(
            {
                "name": name,
                "group_size": None,
                "k_sqnr_db": k_sqnr,
                **metrics,
            }
        )

    return {
        "description": "fp16 vs quantized KV-cache attention: output error, weight TV, argmax match",
        "config": {
            "seq_len": seq_len,
            "head_dim": head_dim,
            "num_queries": num_queries,
            "seed": seed,
            "key_outlier_channels": key_channels,
            "value_outlier_tokens": value_tokens,
        },
        "rows": table,
        "group_sweep": {
            "description": "INT4 key quantization; per_group_rows groups tokens per channel, V stays fp16",
            "rows": sweep_rows,
        },
    }


# ---------------------------------------------------------------------------
# [3] 품질 — 학습된 GQA 층의 KV 캐시를 양자화
# ---------------------------------------------------------------------------
def quantized_cache_forward(
    model: GroupedQueryAttention,
    X: Sequence[Sequence[float]],
    k_spec: dict[str, object] | None = None,
    v_spec: dict[str, object] | None = None,
) -> list[list[float]]:
    """GroupedQueryAttention.forward와 같은 계산이되, KV head별 (T x d_k) 행렬을 양자화·복원해 쓴다.

    가중치는 그대로 두고 KV 캐시만 양자화하는 post-training 설정이다.
    k_spec/v_spec이 None이면 그쪽은 fp16으로 둔다.
    """
    x = check_matrix(X, "X", num_features=model.d_model)
    n = len(x)
    d_k = model.d_k
    scale = model.resolve_scale()

    Q = model._project(x, model.W_q, model.b_q)
    K = model._project(x, model.W_k, model.b_k)
    V = model._project(x, model.W_v, model.b_v)

    K_hat = [row[:] for row in K]
    V_hat = [row[:] for row in V]
    for g in range(model.num_kv_heads):
        lo = g * d_k
        hi = lo + d_k
        if k_spec is not None:
            k_g = [row[lo:hi] for row in K]
            k_q = quantize_dequantize(k_g, **_spec_kwargs(k_spec))  # type: ignore[arg-type]
            for i in range(n):
                K_hat[i][lo:hi] = k_q[i]
        if v_spec is not None:
            v_g = [row[lo:hi] for row in V]
            v_q = quantize_dequantize(v_g, **_spec_kwargs(v_spec))  # type: ignore[arg-type]
            for i in range(n):
                V_hat[i][lo:hi] = v_q[i]

    head_outs: list[list[list[float]]] = []
    for h in range(model.num_heads):
        g = h // model.group_size
        q_lo = h * d_k
        kv_lo = g * d_k
        Q_h = [row[q_lo : q_lo + d_k] for row in Q]
        K_g = [row[kv_lo : kv_lo + d_k] for row in K_hat]
        V_g = [row[kv_lo : kv_lo + d_k] for row in V_hat]
        P_h = []
        for i in range(n):
            scores = [
                scale * sum(Q_h[i][t] * K_g[j][t] for t in range(d_k)) for j in range(n)
            ]
            P_h.append(softmax(scores))
        O_h = [
            [sum(P_h[i][j] * V_g[j][t] for j in range(n)) for t in range(d_k)]
            for i in range(n)
        ]
        head_outs.append(O_h)

    concat: list[list[float]] = []
    for i in range(n):
        row_out: list[float] = []
        for h in range(model.num_heads):
            row_out.extend(head_outs[h][i])
        concat.append(row_out)
    return model._project(concat, model.W_o, model.b_o)


def quantized_cache_mse(
    model: GroupedQueryAttention,
    sequences: Sequence[tuple[list[list[float]], list[list[float]]]],
    k_spec: dict[str, object] | None = None,
    v_spec: dict[str, object] | None = None,
) -> float:
    total = 0.0
    count = 0
    for X, Y in sequences:
        out = quantized_cache_forward(model, X, k_spec, v_spec)
        for pred_row, target_row in zip(out, Y):
            for a, b in zip(pred_row, target_row):
                total += (a - b) ** 2
                count += 1
    if count == 0:
        raise ValueError("평가할 시퀀스가 비어 있습니다")
    return total / count


def quantized_cache_sqnr(
    model: GroupedQueryAttention,
    sequences: Sequence[tuple[list[list[float]], list[list[float]]]],
    k_spec: dict[str, object] | None = None,
    v_spec: dict[str, object] | None = None,
) -> tuple[float | None, float | None]:
    """학습된 모델이 만든 KV 캐시에 대한 SQNR(dB) 평균(시퀀스·KV 헤드 평균)."""
    k_scores: list[float] = []
    v_scores: list[float] = []
    d_k = model.d_k
    for X, _ in sequences:
        x = check_matrix(X, "X", num_features=model.d_model)
        K = model._project(x, model.W_k, model.b_k)
        V = model._project(x, model.W_v, model.b_v)
        for g in range(model.num_kv_heads):
            lo = g * d_k
            hi = lo + d_k
            if k_spec is not None:
                k_g = [row[lo:hi] for row in K]
                k_q = quantize_dequantize(k_g, **_spec_kwargs(k_spec))  # type: ignore[arg-type]
                k_scores.append(sqnr_db(k_g, k_q))
            if v_spec is not None:
                v_g = [row[lo:hi] for row in V]
                v_q = quantize_dequantize(v_g, **_spec_kwargs(v_spec))  # type: ignore[arg-type]
                v_scores.append(sqnr_db(v_g, v_q))
    return (mean(k_scores) if k_scores else None, mean(v_scores) if v_scores else None)


def run_quality_experiment(
    steps: int = LOOKUP_STEPS,
    seeds: Sequence[int] = LOOKUP_SEEDS,
    eval_n: int = LOOKUP_EVAL_N,
    eval_seed: int = LOOKUP_EVAL_SEED,
    batch_size: int = LOOKUP_BATCH,
    learning_rate: float = LOOKUP_LR,
    eval_every: int = LOOKUP_EVAL_EVERY,
    configs: Sequence[dict[str, object]] = QUALITY_CONFIGS,
) -> dict[str, object]:
    """이중 조회 과제로 학습한 GQA(H=2, KV=2)의 KV 캐시를 양자화한 뒤 평가 MSE를 잰다."""
    eval_sequences = build_lookup_eval_set(eval_n, eval_seed)
    baseline = mean([value * value for _, Y in eval_sequences for row in Y for value in row])

    trained: list[dict[str, object]] = []
    models: list[tuple[int, GroupedQueryAttention]] = []
    for seed in seeds:
        model = GroupedQueryAttention(
            LOOKUP_D_MODEL, LOOKUP_HEADS, LOOKUP_KV_HEADS, seed=seed
        )
        model, history = train_lookup_model(
            model,
            seed,
            steps,
            eval_sequences,
            batch_size=batch_size,
            learning_rate=learning_rate,
            eval_every=eval_every,
        )
        fp16_mse = lookup_mse(model, eval_sequences)
        trained.append(
            {"seed": seed, "fp16_mse": fp16_mse, "history_final_mse": history["eval_mse"][-1]}
        )
        models.append((seed, model))

    sample = models[0][1]
    rows_out: list[dict[str, object]] = []
    for cfg in configs:
        name = str(cfg["name"])
        k_spec = cfg["k"]
        v_spec = cfg["v"]
        seed_mses: list[float] = []
        k_sqnrs: list[float] = []
        v_sqnrs: list[float] = []
        for seed, model in models:
            if k_spec is None and v_spec is None:
                mse = lookup_mse(model, eval_sequences)
            else:
                mse = quantized_cache_mse(model, eval_sequences, k_spec, v_spec)  # type: ignore[arg-type]
            seed_mses.append(mse)
            k_val, v_val = quantized_cache_sqnr(
                model, eval_sequences, k_spec, v_spec  # type: ignore[arg-type]
            )
            if k_val is not None:
                k_sqnrs.append(k_val)
            if v_val is not None:
                v_sqnrs.append(v_val)
        rows_out.append(
            {
                "name": name,
                "label": cfg["label"],
                "k_bits": k_spec["bits"] if k_spec is not None else None,
                "k_mode": k_spec["mode"] if k_spec is not None else None,
                "v_bits": v_spec["bits"] if v_spec is not None else None,
                "v_mode": v_spec["mode"] if v_spec is not None else None,
                "mse_mean": mean(seed_mses),
                "mse_std": std(seed_mses),
                "seed_mse": seed_mses,
                "k_sqnr_db_mean": mean(k_sqnrs) if k_sqnrs else None,
                "v_sqnr_db_mean": mean(v_sqnrs) if v_sqnrs else None,
            }
        )

    return {
        "description": "Post-training KV cache quantization on a GQA(H=2, KV=2) trained on the dual lookup task",
        "config": {
            "task": "dual lookup (Day 05)",
            "lookup_n": 4,
            "d_model": LOOKUP_D_MODEL,
            "num_heads": LOOKUP_HEADS,
            "num_kv_heads": LOOKUP_KV_HEADS,
            "d_k": sample.d_k,
            "num_parameters": sample.num_parameters(),
            "steps": steps,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "eval_every": eval_every,
            "eval_n": eval_n,
            "eval_seed": eval_seed,
            "seeds": list(seeds),
            "baseline_mse": baseline,
        },
        "trained": trained,
        "rows": rows_out,
    }


# ---------------------------------------------------------------------------
# [4] 메모리 — LLM급 산술
# ---------------------------------------------------------------------------
def _precision_bytes(
    seq_len: int,
    num_kv_heads: int,
    head_dim: int,
    num_layers: int,
    precision: dict[str, object],
    batch_size: int = 1,
    aux_bytes: int = 2,
) -> dict[str, int]:
    k_spec = precision["k"]
    v_spec = precision["v"]
    if k_spec is None and v_spec is None:
        fp16 = kv_cache_fp16_bytes(seq_len, num_kv_heads, head_dim, num_layers, batch_size, LLM_FP16_BYTES)
        return {
            "blocks": 0,
            "code_bytes": fp16,
            "scale_bytes": 0,
            "offset_bytes": 0,
            "total_bytes": fp16,
            "bytes_per_token": fp16 // (batch_size * seq_len),
        }
    return mixed_cache_bytes(
        seq_len,
        num_kv_heads,
        head_dim,
        num_layers,
        k_spec,  # type: ignore[arg-type]
        v_spec,  # type: ignore[arg-type]
        batch_size=batch_size,
        aux_bytes=aux_bytes,
    )


def run_memory_experiment(
    configs: Sequence[dict[str, object]] = LLM_CONFIGS,
    precisions: Sequence[dict[str, object]] = PRECISIONS,
    context_seq_lens: Sequence[int] = CONTEXT_GRID_SEQ_LENS,
) -> dict[str, object]:
    """LLM급 설정에서 fp16 대비 양자화 KV 캐시 저장량을 계산한다(공식 산술)."""
    llm_rows: list[dict[str, object]] = []
    for cfg in configs:
        seq_len = int(cfg["seq_len"])
        kv = int(cfg["num_kv_heads"])
        layers = int(cfg["num_layers"])
        fp16_bytes = kv_cache_fp16_bytes(seq_len, kv, LLM_HEAD_DIM, layers, 1, LLM_FP16_BYTES)
        per_precision: dict[str, object] = {}
        for precision in precisions:
            p_name = str(precision["name"])
            stats = _precision_bytes(seq_len, kv, LLM_HEAD_DIM, layers, precision)
            per_precision[p_name] = {
                "total_bytes": stats["total_bytes"],
                "gib": stats["total_bytes"] / (1024**3),
                "bytes_per_token": stats["bytes_per_token"],
                "ratio_vs_fp16": stats["total_bytes"] / fp16_bytes,
                "scale_bytes": stats["scale_bytes"],
                "offset_bytes": stats["offset_bytes"],
            }
        llm_rows.append(
            {
                "name": cfg["name"],
                "num_layers": layers,
                "num_kv_heads": kv,
                "seq_len": seq_len,
                "head_dim": LLM_HEAD_DIM,
                "fp16_bytes": fp16_bytes,
                "fp16_gib": fp16_bytes / (1024**3),
                "precisions": per_precision,
            }
        )

    # 컨텍스트 길이 격자 (32층, KV 32)
    grid_gib: dict[str, list[float]] = {}
    for precision in precisions:
        p_name = str(precision["name"])
        gibs: list[float] = []
        for seq_len in context_seq_lens:
            stats = _precision_bytes(
                int(seq_len), CONTEXT_GRID_KV_HEADS, LLM_HEAD_DIM, CONTEXT_GRID_LAYERS, precision
            )
            gibs.append(stats["total_bytes"] / (1024**3))
        grid_gib[p_name] = gibs

    # 실제 QuantizedKVCache와 공식의 일치 확인 (작은 설정)
    ver_layers, ver_kv, ver_dk, ver_seq = 2, 2, 4, 8
    rng = random.Random(31)
    keys = [
        [
            [[rng.gauss(0.0, 1.0) for _ in range(ver_dk)] for _ in range(ver_seq)]
            for _ in range(ver_kv)
        ]
        for _ in range(ver_layers)
    ]
    values = [
        [
            [[rng.gauss(0.0, 1.0) for _ in range(ver_dk)] for _ in range(ver_seq)]
            for _ in range(ver_kv)
        ]
        for _ in range(ver_layers)
    ]
    cache = QuantizedKVCache(ver_layers, ver_kv, ver_dk, S4_C, S8_T)
    cache.quantize_from(keys, values)
    actual_bytes = cache.num_bytes()
    formula_bytes = mixed_cache_bytes(ver_seq, ver_kv, ver_dk, ver_layers, S4_C, S8_T)["total_bytes"]
    deq_keys, deq_values = cache.dequantized()
    max_k_err = max(
        abs(keys[l][g][i][j] - deq_keys[l][g][i][j])
        for l in range(ver_layers)
        for g in range(ver_kv)
        for i in range(ver_seq)
        for j in range(ver_dk)
    )
    verification = {
        "layers": ver_layers,
        "num_kv_heads": ver_kv,
        "head_dim": ver_dk,
        "seq_len": ver_seq,
        "k_spec": S4_C,
        "v_spec": S8_T,
        "actual_bytes": actual_bytes,
        "formula_bytes": formula_bytes,
        "match": actual_bytes == formula_bytes,
        "fp16_bytes": kv_cache_fp16_bytes(ver_seq, ver_kv, ver_dk, ver_layers),
        "max_dequant_abs_error_k": max_k_err,
        "cache_describe": cache.describe(),
    }

    return {
        "description": "KV cache storage arithmetic: fp16 vs INT8/INT4/mixed (head_dim 128; formula, not GPU-measured)",
        "config": {
            "head_dim": LLM_HEAD_DIM,
            "fp16_bytes_per_scalar": LLM_FP16_BYTES,
            "aux_bytes_per_block": 2,
            "batch_size": 1,
            "note": "scale/offset stored in fp16 (2 bytes per block); INT4 packs 2 codes per byte",
        },
        "llm_configs": llm_rows,
        "context_grid": {
            "seq_lens": list(context_seq_lens),
            "num_layers": CONTEXT_GRID_LAYERS,
            "num_kv_heads": CONTEXT_GRID_KV_HEADS,
            "head_dim": LLM_HEAD_DIM,
            "gib": grid_gib,
        },
        "verification": verification,
    }


# ---------------------------------------------------------------------------
# 전체 실행
# ---------------------------------------------------------------------------
def run_all() -> dict[str, object]:
    started = time.perf_counter()
    payload: dict[str, object] = {
        "title": "Day 11 — KV Cache Quantization (INT8 / INT4): per-token, per-channel, group-wise",
        "quantization_error_experiment": run_quantization_error_experiment(),
        "attention_error_experiment": run_attention_error_experiment(),
        "quality_experiment": run_quality_experiment(),
        "memory_experiment": run_memory_experiment(),
    }
    payload["elapsed_seconds"] = time.perf_counter() - started
    return payload


def main() -> None:
    payload = run_all()
    path = save_results(payload)
    print(f"저장: {path} ({payload['elapsed_seconds']:.1f}초)")

    print("\n[1] 양자화 오차 (K 채널 이상치 / V 토큰 이상치)")
    for row in payload["quantization_error_experiment"]["rows"]:  # type: ignore[index]
        print(
            f"  {row['label']:<24} K SQNR {row['k_sqnr_db']:>7.2f} dB  V SQNR {row['v_sqnr_db']:>7.2f} dB"
            if row["k_sqnr_db"] is not None and row["v_sqnr_db"] is not None
            else f"  {row['label']:<24} K SQNR {row['k_sqnr_db']}  V SQNR {row['v_sqnr_db']}"
        )

    print("\n[2] 어텐션 출력 오차")
    for row in payload["attention_error_experiment"]["rows"]:  # type: ignore[index]
        print(
            f"  {row['label']:<30} out_rel={row['output_relative_error']:.4g} "
            f"TV={row['weight_tv_distance']:.4g} argmax={row['argmax_match_rate']:.3f}"
        )
    print("  group sweep (INT4 key):")
    for row in payload["attention_error_experiment"]["group_sweep"]["rows"]:  # type: ignore[index]
        print(
            f"    {row['name']:<16} K SQNR {row['k_sqnr_db']:.2f} dB  out_rel={row['output_relative_error']:.4g} "
            f"TV={row['weight_tv_distance']:.4g}"
        )

    quality = payload["quality_experiment"]  # type: ignore[index]
    print("\n[3] 품질 (이중 조회, 기준선 {:.4f})".format(quality["config"]["baseline_mse"]))
    for row in quality["rows"]:
        print(
            f"  {row['label']:<30} MSE {row['mse_mean']:.5g} ± {row['mse_std']:.2g}  "
            f"K SQNR {row['k_sqnr_db_mean']}  V SQNR {row['v_sqnr_db_mean']}"
        )

    memory = payload["memory_experiment"]  # type: ignore[index]
    print("\n[4] KV 캐시 메모리 (GiB, 공식 산술)")
    for row in memory["llm_configs"]:
        parts = "  ".join(
            f"{p}: {row['precisions'][p]['gib']:.4g}" for p in ("fp16", "int8_token", "int4_group32", "int4_token", "mixed_k4c_v8t")
        )
        print(f"  {row['name']:<40} {parts}")
    print("  verification match:", memory["verification"]["match"],
          memory["verification"]["actual_bytes"], memory["verification"]["formula_bytes"])


if __name__ == "__main__":
    main()
