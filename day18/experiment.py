"""Day 18 실험 — LLM Weight Quantization(PTQ): 스케일 배치 · 활성화 이상치/SmoothQuant/AWQ · GPTQ · 메모리/대역폭 산술.

[1] 가중치 양자화 오차 (`weight_quant_error`)
    - 합성 가중치 256x512, 입력 채널 8개(1.56%)에 이상치 배율 16을 곱한 열.
    - INT8/INT4 대칭·비대칭 × per_tensor / per_channel / per_group(128, 64, 32)의 SQNR.
    - 비트 스윕(8,6,5,4,3,2), 이상치 배율 스윕(1..64), 그룹 크기 스윕(16..256).
    - 핵심: 이상치가 있으면 per_tensor가 무너지고 per_channel/group이 살린다. g=128 그룹 하나로
      per_channel에 거의 붙는다. 비대칭은 레벨이 하나 더 많아 소폭 낫다.

[2] 활성화 이상치와 PTQ 방법들 (`outlier_ptq`)
    - 활성화 64x512: 입력 채널 6개가 +20 근처의 상시 이상치 채널(LLM의 outlier feature).
    - 출력 Y = X W^T(64x256)에서 W-only INT8/INT4, W8A8 per-tensor, per-token,
      SmoothQuant α 스윕(0..1), AWQ α 스윕(가중치 전용 INT4 g128)의 출력 상대 오차·SQNR.
    - 핵심: W8A8에서 활성화를 per-tensor로 양자화하면 이상치 하나가 스케일을 지배해 무너지고,
      SmoothQuant가 활성화 쪽 난이도를 가중치로 넘겨 오차를 크게 줄인다.

[3] GPTQ 오차 보상 (`gptq_compensation`)
    - 상관된 보정 표본 X(AR(1) ρ=0.9, 이상치 열 4개 ×6배), W 64x128.
    - RTN vs GPTQ: 비트(4,3) × 그룹(None=per_channel, 32), damp 스윕, act_order,
      대칭/비대칭. 가중치 오차와 **출력 오차**를 함께 잰다 — GPTQ는 출력 오차를 줄인다.

[4] 메모리 · 대역폭 산술 (`memory_bandwidth`)
    - 7B(6,738,681,856p)·70B(68,977,967,104p) × fp16 / INT8 pc·g128 / INT4 g128 대칭·비대칭 /
      INT4 g64 / INT3 g128.
    - H100 SXM(3.35 TB/s, 80 GB): GPU 수 = ceil(가중치/80GB), 배치 1 디코드 지연 = 가중치/(GPU수·BW).
    - 70B는 INT8에서 2장→1장이 되어 토큰/초 이득이 0, INT4에서야 2배가 된다.
    - KV 캐시가 가중치 바이트와 같아지는 컨텍스트 길이도 함께 계산.

실행:
    python3 day18/experiment.py
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
import time

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:  # 스크립트로 단독 실행될 때 day18을 찾기 위해
    sys.path.insert(0, _ROOT)

try:  # 패키지로 import 될 때
    from . import quantptq as qp
except ImportError:  # 폴더 안에서 단독 실행될 때
    import quantptq as qp  # type: ignore[no-redef]

RESULT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "day18_results.json")

# ---------------------------------------------------------------------------
# 실험 설정
# ---------------------------------------------------------------------------
SEED = 2026
OUTLIER_SEED = 1818

# [1]
W_ROWS, W_COLS = 256, 512
W_OUTLIER_CHANNELS = 8
W_OUTLIER_STRENGTH = 16.0
W_CHANNEL_SPREAD = 0.35
BITS_SWEEP = (8, 6, 5, 4, 3, 2)
OUTLIER_STRENGTH_SWEEP = (1, 2, 4, 8, 16, 32, 64)
GROUP_SIZE_SWEEP = (16, 32, 64, 128, 256)

# [2]
X_TOKENS, X_IN, Y_OUT = 64, 512, 256
X_OUTLIER_CHANNELS = 6
X_OUTLIER_MAG = 20.0
ALPHAS = tuple(round(0.1 * i, 1) for i in range(11))

# [3]
G_OUT, G_IN = 64, 128
G_CAL_TOKENS, G_TEST_TOKENS = 128, 64
G_RHO = 0.9
G_OUTLIER_COLS = (7, 41, 89, 113)
G_OUTLIER_MULT = 6.0

# [4]
H100_BW = 3.35e12        # bytes/s
H100_CAPACITY = 80e9     # bytes (80 GB)
MODELS = {
    "7B": {"params": 6_738_681_856, "kv_bytes_per_token": 512 * 1024},
    "70B": {"params": 68_977_967_104, "kv_bytes_per_token": 320 * 1024},
}
OUT_CHANNELS = 4096
FORMATS = (
    {"name": "fp16", "bits": 16, "symmetric": True, "gran": "per_group", "group_size": 128},
    {"name": "int8_per_channel_sym", "bits": 8, "symmetric": True, "gran": "per_channel", "group_size": None},
    {"name": "int8_g128_sym", "bits": 8, "symmetric": True, "gran": "per_group", "group_size": 128},
    {"name": "int4_g128_sym", "bits": 4, "symmetric": True, "gran": "per_group", "group_size": 128},
    {"name": "int4_g128_asym", "bits": 4, "symmetric": False, "gran": "per_group", "group_size": 128},
    {"name": "int4_g64_asym", "bits": 4, "symmetric": False, "gran": "per_group", "group_size": 64},
    {"name": "int3_g128_asym", "bits": 3, "symmetric": False, "gran": "per_group", "group_size": 128},
)


# ---------------------------------------------------------------------------
# 도우미
# ---------------------------------------------------------------------------
def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def _round(value: float, sig: int = 6) -> float | None:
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


# ---------------------------------------------------------------------------
# [1] 가중치 양자화 오차
# ---------------------------------------------------------------------------
def make_weight_matrix(
    rows: int = W_ROWS,
    cols: int = W_COLS,
    seed: int = OUTLIER_SEED,
    outlier_channels: int = W_OUTLIER_CHANNELS,
    outlier_strength: float = W_OUTLIER_STRENGTH,
    channel_spread: float = W_CHANNEL_SPREAD,
) -> tuple[list[list[float]], list[int]]:
    """기본 N(0, 1/√cols) 가중치 + 채널별 이득(로그정규) + 몇 개 입력 채널에 큰 이상치 배율."""
    rng = random.Random(seed)
    base = [[rng.gauss(0.0, 1.0 / math.sqrt(cols)) for _ in range(cols)] for _ in range(rows)]
    gains = [math.exp(rng.gauss(0.0, channel_spread)) for _ in range(cols)]
    outliers = sorted(rng.sample(range(cols), outlier_channels))
    for j in outliers:
        gains[j] *= outlier_strength
    w = [[row[j] * gains[j] for j in range(cols)] for row in base]
    return w, outliers


def make_weight_with_strength(strength: float, w_base: list[list[float]], outliers: list[int]) -> list[list[float]]:
    """기본 행렬에서 이상치 열만 배율을 바꾼 가중치(스윕용)."""
    ratio = strength / W_OUTLIER_STRENGTH
    out_set = set(outliers)
    return [[v * ratio if j in out_set else v for j, v in enumerate(row)] for row in w_base]


def _quant_metrics(w: list[list[float]], qw: qp.QuantizedWeight) -> dict[str, float]:
    w_hat = qp.dequantize(qw)
    return {
        "sqnr_db": qp.sqnr_db(w, w_hat),
        "rel_error": qp.relative_frobenius_error(w, w_hat),
        "max_abs_error": qp.max_abs_error(w, w_hat),
        "bits_per_param": qw.storage_bytes()["bits_per_param"],
    }


def run_weight_quant_error() -> dict[str, object]:
    w, outliers = make_weight_matrix()
    schemes: list[dict[str, object]] = []
    specs: list[tuple[int, bool, str, int | None]] = []
    for bits in (8, 4):
        for sym in (True, False):
            for gran, g in (("per_tensor", None), ("per_channel", None), ("per_group", 128), ("per_group", 64), ("per_group", 32)):
                specs.append((bits, sym, gran, g))
    for bits, sym, gran, g in specs:
        qw = qp.quantize(w, bits, symmetric=sym, gran=gran, group_size=g)
        entry: dict[str, object] = {
            "bits": bits,
            "symmetric": sym,
            "gran": gran,
            "group_size": g,
            "level_count": (qp.symmetric_qmax(bits) * 2 + 1) if sym else qp.asymmetric_levels(bits) + 1,
        }
        entry.update({k: _round(v) for k, v in _quant_metrics(w, qw).items()})
        schemes.append(entry)

    # 비트 스윕 (대칭)
    bits_sweep: list[dict[str, object]] = []
    for bits in BITS_SWEEP:
        row: dict[str, object] = {"bits": bits}
        for gran, g in (("per_tensor", None), ("per_channel", None), ("per_group", 128), ("per_group", 32)):
            key = "per_tensor" if gran == "per_tensor" else ("per_channel" if gran == "per_channel" else f"g{g}")
            qw = qp.quantize(w, bits, symmetric=True, gran=gran, group_size=g)
            row[key] = _round(qp.sqnr_db(w, qp.dequantize(qw)))
        bits_sweep.append(row)

    # 이상치 배율 스윕 (INT4 대칭)
    outlier_sweep: list[dict[str, object]] = []
    for strength in OUTLIER_STRENGTH_SWEEP:
        w_s = make_weight_with_strength(float(strength), w, outliers)
        row = {"strength": strength}
        for gran, g in (("per_tensor", None), ("per_channel", None), ("per_group", 128), ("per_group", 32)):
            key = "per_tensor" if gran == "per_tensor" else ("per_channel" if gran == "per_channel" else f"g{g}")
            qw = qp.quantize(w_s, 4, symmetric=True, gran=gran, group_size=g)
            row[key] = _round(qp.sqnr_db(w_s, qp.dequantize(qw)))
        outlier_sweep.append(row)

    # 그룹 크기 스윕 (INT4)
    group_sweep: list[dict[str, object]] = []
    for g in GROUP_SIZE_SWEEP:
        row = {"group_size": g}
        for sym in (True, False):
            qw = qp.quantize(w, 4, symmetric=sym, gran="per_group", group_size=g)
            row["sym" if sym else "asym"] = _round(qp.sqnr_db(w, qp.dequantize(qw)))
        group_sweep.append(row)

    return {
        "config": {
            "rows": W_ROWS,
            "cols": W_COLS,
            "outlier_channels": W_OUTLIER_CHANNELS,
            "outlier_positions": outliers,
            "outlier_strength": W_OUTLIER_STRENGTH,
            "channel_spread": W_CHANNEL_SPREAD,
            "seed": OUTLIER_SEED,
        },
        "schemes": schemes,
        "bits_sweep": bits_sweep,
        "outlier_sweep": outlier_sweep,
        "group_sweep": group_sweep,
    }


# ---------------------------------------------------------------------------
# [2] 활성화 이상치 · SmoothQuant · AWQ
# ---------------------------------------------------------------------------
def make_activation_and_weight(
    tokens: int = X_TOKENS,
    in_dim: int = X_IN,
    out_dim: int = Y_OUT,
    outlier_channels: int = X_OUTLIER_CHANNELS,
    outlier_mag: float = X_OUTLIER_MAG,
    seed: int = OUTLIER_SEED,
) -> tuple[list[list[float]], list[list[float]], list[int]]:
    rng = random.Random(seed + 1)
    base = [[rng.gauss(0.0, 1.0) for _ in range(in_dim)] for _ in range(tokens)]
    outliers = sorted(rng.sample(range(in_dim), outlier_channels))
    out_set = set(outliers)
    x = []
    for t in range(tokens):
        row = base[t]
        for j in range(in_dim):
            if j in out_set:
                row[j] = outlier_mag + rng.gauss(0.0, 0.2 * outlier_mag)
        x.append(row)
    w_rng = random.Random(seed + 2)
    std = 1.0 / math.sqrt(in_dim)
    w = [[w_rng.gauss(0.0, std) for _ in range(in_dim)] for _ in range(out_dim)]
    return x, w, outliers


def _output_metrics(y_ref: list[list[float]], y_hat: list[list[float]], weight_rel: float | None = None) -> dict[str, object]:
    out: dict[str, object] = {
        "output_rel_error": _round(qp.relative_frobenius_error(y_ref, y_hat)),
        "output_sqnr_db": _round(qp.sqnr_db(y_ref, y_hat)),
        "output_max_abs_error": _round(qp.max_abs_error(y_ref, y_hat)),
    }
    if weight_rel is not None:
        out["weight_rel_error"] = _round(weight_rel)
    return out


def run_outlier_ptq() -> dict[str, object]:
    x, w, outliers = make_activation_and_weight()
    y_ref = qp.linear_forward(x, w)

    # 활성화 채널 통계
    ch_max = qp.activation_channel_max(x)
    ch_mean = qp.activation_channel_mean(x)
    sorted_max = sorted(ch_max)
    median_max = sorted_max[len(sorted_max) // 2]
    top_order = sorted(range(len(ch_max)), key=lambda j: -ch_max[j])
    act_stats = {
        "channel_max_abs": [_round(v) for v in ch_max],
        "channel_mean_abs": [_round(v) for v in ch_mean],
        "top_channels": [
            {"channel": j, "max_abs": _round(ch_max[j]), "mean_abs": _round(ch_mean[j]), "is_outlier": j in outliers}
            for j in top_order[:10]
        ],
        "median_channel_max": _round(median_max),
        "max_to_median_ratio": _round(sorted_max[-1] / median_max),
        "channels_over_5x_median": sum(1 for v in ch_max if v > 5.0 * median_max),
        "non_outlier_max_median": _round(
            sorted(ch_max[j] for j in range(len(ch_max)) if j not in outliers)[len(ch_max) // 2]
        ),
    }

    methods: list[dict[str, object]] = []

    def add(name: str, y_hat: list[list[float]], **extra: object) -> None:
        entry: dict[str, object] = {"name": name}
        weight_rel = extra.pop("weight_rel", None)
        entry.update(_output_metrics(y_ref, y_hat, weight_rel=weight_rel))  # type: ignore[arg-type]
        entry.update(extra)
        methods.append(entry)

    # (1) 가중치 전용 (활성화 fp)
    for label, bits, sym, gran, g in (
        ("w_only_int8_per_channel_sym", 8, True, "per_channel", None),
        ("w_only_int8_per_channel_asym", 8, False, "per_channel", None),
        ("w_only_int4_g128_sym", 4, True, "per_group", 128),
        ("w_only_int4_g128_asym", 4, False, "per_group", 128),
    ):
        w_hat = qp.fake_quantize(w, bits, symmetric=sym, gran=gran, group_size=g)
        add(label, qp.linear_forward(x, w_hat), weight_rel=qp.relative_frobenius_error(w, w_hat))

    # (2) W8A8 기본형
    def w8a8(w_bits: int, w_sym: bool, w_gran: str, w_g: int | None, a_bits: int, a_sym: bool, per_token: bool) -> tuple[list[list[float]], float]:
        w_hat = qp.fake_quantize(w, w_bits, symmetric=w_sym, gran=w_gran, group_size=w_g)
        x_hat = qp.quantize_activation(x, a_bits, per_token=per_token, symmetric=a_sym)
        return qp.linear_forward(x_hat, w_hat), qp.relative_frobenius_error(w, w_hat)

    for label, w_gran, per_token in (
        ("w8a8_per_tensor_per_tensor", "per_tensor", False),
        ("w8a8_per_channel_per_tensor", "per_channel", False),
        ("w8a8_per_tensor_per_token", "per_tensor", True),
        ("w8a8_per_channel_per_token", "per_channel", True),
    ):
        y_hat, wrel = w8a8(8, True, w_gran, None, 8, True, per_token)
        add(label, y_hat, weight_rel=wrel)

    # (3) SmoothQuant α 스윕 — W per-tensor, X per-tensor (논문의 W8A8 기본형)
    sq_curves: dict[str, list[dict[str, object]]] = {
        "wt_pertensor_act_pertensor": [],
        "wt_perchannel_act_pertoken": [],
    }
    for alpha in ALPHAS:
        for key, w_gran, act_per_token in (
            ("wt_pertensor_act_pertensor", "per_tensor", False),
            ("wt_perchannel_act_pertoken", "per_channel", True),
        ):
            w_hat, x_hat = qp.smoothquant_quantize(
                w, x, alpha, bits=8, weight_gran=w_gran, act_per_token=act_per_token
            )
            y_hat = qp.linear_forward(x_hat, w_hat)
            sq_curves[key].append({
                "alpha": alpha,
                "output_rel_error": _round(qp.relative_frobenius_error(y_ref, y_hat)),
                "output_sqnr_db": _round(qp.sqnr_db(y_ref, y_hat)),
            })
    sq_best: dict[str, dict[str, object]] = {}
    for key, curve in sq_curves.items():
        best = min(curve, key=lambda r: float(r["output_rel_error"]))  # type: ignore[arg-type]
        sq_best[key] = dict(best)
    for key, label in (
        ("wt_pertensor_act_pertensor", "w8a8_smoothquant_pertensor"),
        ("wt_perchannel_act_pertoken", "w8a8_smoothquant_perchannel_pertoken"),
    ):
        alpha = float(sq_best[key]["alpha"])
        w_gran = "per_tensor" if key == "wt_pertensor_act_pertensor" else "per_channel"
        act_per_token = key != "wt_pertensor_act_pertensor"
        w_hat, x_hat = qp.smoothquant_quantize(w, x, alpha, bits=8, weight_gran=w_gran, act_per_token=act_per_token)
        add(label, qp.linear_forward(x_hat, w_hat), alpha=alpha)

    # (4) AWQ α 스윕 — 가중치 전용 INT4 g128 (대칭/비대칭)
    awq_curves: dict[str, list[dict[str, object]]] = {"sym": [], "asym": []}
    for alpha in ALPHAS:
        for key, sym in (("sym", True), ("asym", False)):
            w_eff = qp.awq_quantize(w, x, alpha, bits=4, gran="per_group", group_size=128, symmetric=sym)
            y_hat = qp.linear_forward(x, w_eff)
            awq_curves[key].append({
                "alpha": alpha,
                "output_rel_error": _round(qp.relative_frobenius_error(y_ref, y_hat)),
                "output_sqnr_db": _round(qp.sqnr_db(y_ref, y_hat)),
            })
    awq_best: dict[str, dict[str, object]] = {}
    for key, curve in awq_curves.items():
        awq_best[key] = dict(min(curve, key=lambda r: float(r["output_rel_error"])))  # type: ignore[arg-type]
    for key, sym, label in (
        ("sym", True, "w4a16_awq_g128_sym"),
        ("asym", False, "w4a16_awq_g128_asym"),
    ):
        alpha = float(awq_best[key]["alpha"])
        w_eff = qp.awq_quantize(w, x, alpha, bits=4, gran="per_group", group_size=128, symmetric=sym)
        add(label, qp.linear_forward(x, w_eff), alpha=alpha, weight_rel=qp.relative_frobenius_error(w, w_eff))
    # AWQ 스케일의 효과 확인: α=0(스케일 없음과 같음) vs 최적 α
    w_eff_alpha0 = qp.awq_quantize(w, x, 0.0, bits=4, gran="per_group", group_size=128, symmetric=True)
    awq_alpha0 = {
        "alpha": 0.0,
        "output_rel_error": _round(qp.relative_frobenius_error(y_ref, qp.linear_forward(x, w_eff_alpha0))),
    }

    # SmoothQuant 스케일 통계 (최적 α)
    best_alpha_sq = float(sq_best["wt_pertensor_act_pertensor"]["alpha"])
    sq_scales = qp.smoothquant_scales(w, x, best_alpha_sq)

    return {
        "config": {
            "tokens": X_TOKENS,
            "in_dim": X_IN,
            "out_dim": Y_OUT,
            "outlier_channels": outliers,
            "outlier_mag": X_OUTLIER_MAG,
            "seed": OUTLIER_SEED,
        },
        "activation_stats": act_stats,
        "methods": methods,
        "smoothquant": {
            "alphas": list(ALPHAS),
            "curves": sq_curves,
            "best": sq_best,
            "best_alpha_scales": [_round(s) for s in sq_scales],
        },
        "awq": {
            "alphas": list(ALPHAS),
            "curves": awq_curves,
            "best": awq_best,
            "alpha0_sym_output_rel_error": awq_alpha0["output_rel_error"],
        },
    }


# ---------------------------------------------------------------------------
# [3] GPTQ 오차 보상
# ---------------------------------------------------------------------------
def make_correlated_activation(
    tokens: int,
    cols: int,
    rho: float = G_RHO,
    outlier_cols: tuple[int, ...] = G_OUTLIER_COLS,
    outlier_mult: float = G_OUTLIER_MULT,
    seed: int = OUTLIER_SEED + 10,
) -> list[list[float]]:
    """AR(1) 상관 가우시안 입력(열 간 상관 ρ) + 몇 열을 outlier_mult배 키운 이상치 열."""
    rng = random.Random(seed)
    out_set = set(outlier_cols)
    tail = math.sqrt(max(0.0, 1.0 - rho * rho))
    rows: list[list[float]] = []
    for _ in range(tokens):
        z = [rng.gauss(0.0, 1.0) for _ in range(cols)]
        row = [0.0] * cols
        row[0] = z[0]
        for j in range(1, cols):
            row[j] = rho * row[j - 1] + tail * z[j]
        for j in out_set:
            row[j] *= outlier_mult
        rows.append(row)
    return rows


def make_gptq_weight(out_dim: int = G_OUT, in_dim: int = G_IN, seed: int = OUTLIER_SEED + 11) -> list[list[float]]:
    rng = random.Random(seed)
    std = 1.0 / math.sqrt(in_dim)
    return [[rng.gauss(0.0, std) for _ in range(in_dim)] for _ in range(out_dim)]


def run_gptq_compensation() -> dict[str, object]:
    x_cal = make_correlated_activation(G_CAL_TOKENS, G_IN, seed=OUTLIER_SEED + 10)
    x_test = make_correlated_activation(G_TEST_TOKENS, G_IN, seed=OUTLIER_SEED + 20)
    w = make_gptq_weight()
    y_ref = qp.linear_forward(x_test, w)

    prep_cache: dict[float, dict[str, object]] = {}

    def prepared(damp: float) -> dict[str, object]:
        if damp not in prep_cache:
            prep_cache[damp] = qp.gptq_prepare(x_cal, damp)
        return prep_cache[damp]

    entries: list[dict[str, object]] = []

    def record(method: str, bits: int, group_size: int | None, symmetric: bool, damp: float | None, act_order: bool, w_hat: list[list[float]]) -> None:
        entries.append({
            "method": method,
            "bits": bits,
            "group_size": group_size,
            "symmetric": symmetric,
            "damp": damp,
            "act_order": act_order,
            "weight_rel_error": _round(qp.relative_frobenius_error(w, w_hat)),
            "weight_sqnr_db": _round(qp.sqnr_db(w, w_hat)),
            "output_rel_error": _round(qp.relative_frobenius_error(y_ref, qp.linear_forward(x_test, w_hat))),
            "output_sqnr_db": _round(qp.sqnr_db(y_ref, qp.linear_forward(x_test, w_hat))),
        })

    # RTN vs GPTQ: 비트 × 그룹 (비대칭, damp 0.01)
    base_grid = [(4, None), (4, 32), (3, None), (3, 32)]
    for bits, g in base_grid:
        w_rtn = qp.fake_quantize(w, bits, symmetric=False, gran="per_channel" if g is None else "per_group", group_size=g)
        record("rtn", bits, g, False, None, False, w_rtn)
        qw = qp.gptq_quantize(w, x_cal, bits=bits, group_size=g, symmetric=False, damp=0.01, act_order=False, prepared=prepared(0.01))
        record("gptq", bits, g, False, 0.01, False, qp.dequantize(qw))

    # damp 스윕 (bits 4, g32, 비대칭)
    for damp in (0.001, 0.01, 0.1):
        qw = qp.gptq_quantize(w, x_cal, bits=4, group_size=32, symmetric=False, damp=damp, act_order=False, prepared=prepared(damp))
        record("gptq", 4, 32, False, damp, False, qp.dequantize(qw))

    # 대칭 vs 비대칭 (bits 4, g32, damp 0.01)
    w_rtn_sym = qp.fake_quantize(w, 4, symmetric=True, gran="per_group", group_size=32)
    record("rtn", 4, 32, True, None, False, w_rtn_sym)
    qw_sym = qp.gptq_quantize(w, x_cal, bits=4, group_size=32, symmetric=True, damp=0.01, act_order=False, prepared=prepared(0.01))
    record("gptq", 4, 32, True, 0.01, False, qp.dequantize(qw_sym))

    # act_order (bits 4, per_channel, 비대칭)
    for act_order in (False, True):
        qw = qp.gptq_quantize(w, x_cal, bits=4, group_size=None, symmetric=False, damp=0.01, act_order=act_order, prepared=prepared(0.01))
        record("gptq", 4, None, False, 0.01, act_order, qp.dequantize(qw))

    # Hessian 진단
    prep = prepared(0.01)
    diag = prep["diag"]
    assert isinstance(diag, list)
    sorted_diag = sorted(diag)
    hessian_stats = {
        "diag_min": _round(sorted_diag[0]),
        "diag_median": _round(sorted_diag[len(sorted_diag) // 2]),
        "diag_max": _round(sorted_diag[-1]),
        "diag_max_to_min": _round(sorted_diag[-1] / sorted_diag[0]),
        "mean_diag": _round(float(prep["mean_diag"])),
        "condition_proxy": _round(
            (sorted_diag[-1] + 0.01 * float(prep["mean_diag"]))
            / (sorted_diag[0] + 0.01 * float(prep["mean_diag"]))
        ),
        "damp": 0.01,
    }

    return {
        "config": {
            "out_dim": G_OUT,
            "in_dim": G_IN,
            "cal_tokens": G_CAL_TOKENS,
            "test_tokens": G_TEST_TOKENS,
            "rho": G_RHO,
            "outlier_cols": list(G_OUTLIER_COLS),
            "outlier_mult": G_OUTLIER_MULT,
            "seed": SEED,
        },
        "hessian": hessian_stats,
        "entries": entries,
    }


# ---------------------------------------------------------------------------
# [4] 메모리 · 대역폭 산술
# ---------------------------------------------------------------------------
def run_memory_bandwidth() -> dict[str, object]:
    models_out: dict[str, object] = {}
    for model_name, spec in MODELS.items():
        params = int(spec["params"])
        kv_per_token = int(spec["kv_bytes_per_token"])
        rows: list[dict[str, object]] = []
        fp16_tok_s: float | None = None
        for fmt in FORMATS:
            bits = int(fmt["bits"])
            mem = qp.model_weight_bytes(
                params,
                bits,
                symmetric=bool(fmt["symmetric"]),
                gran=str(fmt["gran"]),
                group_size=fmt["group_size"],  # type: ignore[arg-type]
                out_channels=OUT_CHANNELS,
            )
            total = mem["total_bytes"]
            n_gpu = qp.gpus_needed(total, H100_CAPACITY)
            ms = qp.decode_time_ms(total, H100_BW, n_gpu)
            tok_s = qp.tokens_per_second(total, H100_BW, n_gpu)
            if fmt["name"] == "fp16":
                fp16_tok_s = tok_s
            rows.append({
                "name": fmt["name"],
                "bits": bits,
                "symmetric": bool(fmt["symmetric"]),
                "gran": fmt["gran"],
                "group_size": fmt["group_size"],
                "bits_per_param": _round(mem["bits_per_param"]),
                "total_bytes": _round(total),
                "total_gb": _round(total / 1e9),
                "aux_gb": _round(mem["aux_bytes"] / 1e9),
                "gpus": n_gpu,
                "decode_ms": _round(ms),
                "tokens_per_s": _round(tok_s),
                "speedup_vs_fp16": _round(tok_s / fp16_tok_s) if fp16_tok_s else None,
                "kv_equal_context_tokens": _round(qp.context_tokens_to_match_weights(total, kv_per_token)),
            })
        # fp16 기준선을 먼저 모른 채 speedup을 계산했으므로 다시 채운다
        fp16_row = next(r for r in rows if r["name"] == "fp16")
        base_tok = float(fp16_row["tokens_per_s"])  # type: ignore[arg-type]
        for r in rows:
            r["speedup_vs_fp16"] = _round(float(r["tokens_per_s"]) / base_tok)  # type: ignore[arg-type]
        models_out[model_name] = {
            "params": params,
            "kv_bytes_per_token": kv_per_token,
            "formats": rows,
        }
    return {
        "hardware": {
            "name": "H100 SXM 80GB",
            "bandwidth_tb_s": 3.35,
            "capacity_gb": 80.0,
            "peak_tflops": 989.4,
            "out_channels_assumed": OUT_CHANNELS,
            "scale_bytes": 2,
            "zero_bytes": 2,
        },
        "models": models_out,
    }


# ---------------------------------------------------------------------------
def run_all() -> dict[str, object]:
    t0 = time.time()
    payload: dict[str, object] = {
        "meta": {"day": 18, "date": "2026-12-31", "seed": SEED},
        "weight_quant_error": run_weight_quant_error(),
        "outlier_ptq": run_outlier_ptq(),
        "gptq_compensation": run_gptq_compensation(),
        "memory_bandwidth": run_memory_bandwidth(),
    }
    payload["meta"]["elapsed_s"] = round(time.time() - t0, 3)  # type: ignore[index]
    return payload


def main() -> None:
    payload = run_all()
    path = save_results(payload)
    print(f"results saved: {path}")
    print(f"elapsed: {payload['meta']['elapsed_s']}s")  # type: ignore[index]

    wq = payload["weight_quant_error"]  # type: ignore[index]
    print("\n[1] weight_quant_error (INT4/INT8 schemes, SQNR dB)")
    for s in wq["schemes"]:
        g = f"g{s['group_size']}" if s["gran"] == "per_group" else ""
        print(
            f"  bits={s['bits']} {'sym ' if s['symmetric'] else 'asym'} {s['gran']}{g:<3} "
            f"levels={s['level_count']:<2} SQNR={s['sqnr_db']} dB rel={s['rel_error']}"
        )
    print("  bits sweep:", wq["bits_sweep"])
    print("  outlier sweep:", wq["outlier_sweep"])
    print("  group sweep:", wq["group_sweep"])

    op = payload["outlier_ptq"]  # type: ignore[index]
    print("\n[2] outlier_ptq (output relative error)")
    for m in op["methods"]:
        print(f"  {m['name']:<38} rel={m['output_rel_error']} SQNR={m['output_sqnr_db']} dB")
    print("  smoothquant best:", op["smoothquant"]["best"])
    print("  awq best:", op["awq"]["best"])

    gp = payload["gptq_compensation"]  # type: ignore[index]
    print("\n[3] gptq_compensation")
    print("  hessian:", gp["hessian"])
    for e in gp["entries"]:
        print(
            f"  {e['method']:<5} bits={e['bits']} g={e['group_size']} sym={e['symmetric']} "
            f"damp={e['damp']} act={e['act_order']} w_rel={e['weight_rel_error']} "
            f"y_rel={e['output_rel_error']} y_SQNR={e['output_sqnr_db']}"
        )

    mb = payload["memory_bandwidth"]  # type: ignore[index]
    print("\n[4] memory_bandwidth")
    for model_name, m in mb["models"].items():
        print(f"  {model_name}: params={m['params']}")
        for f in m["formats"]:
            print(
                f"    {f['name']:<22} bpp={f['bits_per_param']:<6} {f['total_gb']:<8} GB "
                f"GPU={f['gpus']} {f['decode_ms']:<7} ms {f['tokens_per_s']:<8} tok/s "
                f"x{f['speedup_vs_fp16']} kv_eq_ctx={f['kv_equal_context_tokens']}"
            )


if __name__ == "__main__":
    main()
