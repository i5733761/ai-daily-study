"""Day 14 실험 - FlashAttention: 타일 어텐션 + online softmax, causal 타일 건너뛰기, IO 산술.

실험은 여섯 부분이다.

[1] 타일 어텐션 등가성 (exactness)
    무작위 Q, K, V에서 tiled_attention(block_q=block_k=B)이 dense_attention과 같은가.
    N ∈ {16, 64, 256}, d=16, B ∈ {1, 4, 16, 64}, causal 유/무 — 최대 절대 오차.
    online softmax의 최종 (m, l)이 정확한 두-패스 값과 같은지도 확인한다.

[2] Online softmax의 재척도(rescaling) (rescaling)
    N=512, d=8, B ∈ {1..512}: 행마다 재척도가 몇 번 일어나는지 측정 → 기대값 H_M − 1
    (M = 키 타일 수, 첫 타일은 '설정'이지 재척도가 아님)과 비교한다.
    키를 노름 오름차순으로 정렬한 최악 순서(매 타일이 새 최댓값)와 내림차순(거의 없음)도 잰다.
    rescale=False 버그 재현: m만 올리고 이전 누적을 다시 맞추지 않으면 오차가 얼마나 커지는가.

[3] 수치 안정성: exp 오버플로 (stability)
    Q를 q_scale 배로 키워 점수를 크게 만든다. 최댓값을 빼지 않는 naive_unstable_attention은
    점수가 log(DBL_MAX) ≈ 709.78을 넘으면 NaN을 내고, online tiled / 안정 dense는 버틴다.

[4] Causal 타일 건너뛰기 (causal)
    (a) N × B 격자에서 계산한 타일 비율·마스크 낭비·유효 원소 비율 (tile_schedule 산술)
    (b) 실제 tiled causal == dense causal (오차), 미래 토큰 섭동이 과거 출력에 새지 않음(누수 0)

[5] HBM IO 트래픽과 작업 공간 산술 (io)
    SRAM 예산 100 KiB, fp16. d=64 → 타일 128×128, d=128 → 타일 64×64.
    N ∈ {512..32768}에서 표준 어텐션(HBM에 S·P 물질화) vs FlashAttention 타일 루프의
    HBM 바이트, S·P 작업 공간 vs SRAM 타일 크기, 7B/70B급 멀티헤드 예시.

[6] 순수 Python 벽시계 (timing) — 솔직한 확인
    Python에는 SRAM/HBM 계층이 없고 타일 루프는 재척도 연산만 더하므로 tiled가 더 느리다.
    "이득은 GPU 커널의 메모리 계층에서 나온다"는 것을 직접 보여 주는 대조 실험.

실행:
    python3 day14/experiment.py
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

try:  # 패키지로 import 될 때
    from . import flashatt as fa
    from . import io_model as io
except ImportError:  # 폴더 안에서 단독 실행될 때
    import flashatt as fa  # type: ignore[no-redef]
    import io_model as io  # type: ignore[no-redef]

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULT_DIR = os.path.join(BASE_DIR, "results")
RESULT_PATH = os.path.join(RESULT_DIR, "day14_results.json")

# ---------------------------------------------------------------------------
# 실험 설정
# ---------------------------------------------------------------------------
# [1] 등가성
EXACT_N_LIST = (16, 64, 256)
EXACT_D = 16
EXACT_BLOCK_LIST = (1, 4, 16, 64)
EXACT_SEED = 2026

# [2] 재척도
RESCALE_N = 512
RESCALE_D = 8
RESCALE_BLOCK_LIST = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)
RESCALE_ORDER_BLOCK = 16
RESCALE_ABLATION_BLOCKS = (4, 16, 64, 256, 512)
RESCALE_SEED = 2026

# [3] 안정성
STAB_N = 64
STAB_D = 32
STAB_Q_SCALES = (
    0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 160.0, 192.0, 224.0, 256.0, 384.0, 512.0,
)
STAB_BLOCK = 16
STAB_SEED = 2026

# [4] causal
CAUSAL_N_LIST = (64, 256, 1024, 4096, 8192)
CAUSAL_BLOCKS = (16, 32, 64, 128)
CAUSAL_VERIFY_N = 128
CAUSAL_VERIFY_D = 8
CAUSAL_VERIFY_BLOCKS = (16, 32, 64)
CAUSAL_SEED = 2026

# [5] IO 산술
IO_D_LIST = (64, 128)
IO_N_LIST = (512, 1024, 2048, 4096, 8192, 16384, 32768)
IO_BLOCK_SWEEP = (16, 32, 64, 128, 256)
IO_BLOCK_SWEEP_N = 16384
IO_BLOCK_SWEEP_D = 128
IO_SRAM_BUDGET = io.SRAM_BUDGET_BYTES
IO_ELEM_BYTES = io.FP16_BYTES
IO_LLM_EXAMPLES = (
    {"name": "7B급 (32헤드·d=128·N=4096)", "heads": 32, "d": 128, "n": 4096},
    {"name": "7B급 (32헤드·d=128·N=16384)", "heads": 32, "d": 128, "n": 16384},
    {"name": "7B급 (32헤드·d=128·N=32768)", "heads": 32, "d": 128, "n": 32768},
    {"name": "70B급 (64헤드·d=128·N=16384)", "heads": 64, "d": 128, "n": 16384},
)

# [6] 벽시계
TIMING_N_LIST = (64, 128, 256)
TIMING_D = 16
TIMING_BLOCK = 16
TIMING_REPEATS = 3
TIMING_SEED = 2026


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


def randn_matrix(rows: int, cols: int, rng: random.Random, scale: float = 1.0) -> list[list[float]]:
    return [[rng.gauss(0.0, 1.0) * scale for _ in range(cols)] for _ in range(rows)]


def make_inputs(n: int, d: int, seed: int) -> tuple[list[list[float]], list[list[float]], list[list[float]]]:
    rng = random.Random(seed)
    return randn_matrix(n, d, rng), randn_matrix(n, d, rng), randn_matrix(n, d, rng)


def _row_scores(q_row: Sequence[float], K: Sequence[Sequence[float]], scale: float) -> list[float]:
    out = []
    for k_row in K:
        total = 0.0
        for a, b in zip(q_row, k_row):
            total += a * b
        out.append(scale * total)
    return out


# ---------------------------------------------------------------------------
# [1] 타일 어텐션 등가성
# ---------------------------------------------------------------------------
def exactness_experiment(
    n_list: Sequence[int] = EXACT_N_LIST,
    d: int = EXACT_D,
    blocks: Sequence[int] = EXACT_BLOCK_LIST,
    seed: int = EXACT_SEED,
) -> dict[str, object]:
    rows: list[dict[str, object]] = []
    overall_max_abs = 0.0
    overall_max_rel = 0.0
    stats_check: list[dict[str, object]] = []

    for n in n_list:
        Q, K, V = make_inputs(n, d, seed + n)
        for causal in (False, True):
            ref = fa.dense_attention(Q, K, V, causal=causal)
            for b in blocks:
                out, stats = fa.tiled_attention(Q, K, V, b, b, causal=causal)
                err = fa.attention_error(ref, out)
                overall_max_abs = max(overall_max_abs, err["max_abs_error"])
                overall_max_rel = max(overall_max_rel, err["relative_l2_error"])
                rows.append(
                    {
                        "n": n,
                        "causal": causal,
                        "block": b,
                        "max_abs_error": err["max_abs_error"],
                        "mean_abs_error": err["mean_abs_error"],
                        "relative_l2_error": err["relative_l2_error"],
                        "nan_count": int(err["nan_count"]),
                        "tiles_computed": stats.tiles_computed,
                        "tiles_skipped": stats.tiles_skipped,
                        "rescale_events_mean": stats.rescale_events_total / n,
                    }
                )

    # online softmax 통계 (m, l) 자체를 정확한 두-패스 값과 비교 (첫 질의 행)
    n0 = max(n_list)
    Q, K, _ = make_inputs(n0, d, seed + n0)
    scale = 1.0 / math.sqrt(d)
    scores0 = _row_scores(Q[0], K, scale)
    for b in blocks:
        summary = fa.streaming_softmax_summary(scores0, b)
        stats_check.append(
            {
                "block": b,
                "rescale_events": int(summary["rescale_events"]),
                "l_rel_error": summary["l_rel_error"],
                "m_abs_error": abs(summary["m"] - summary["exact_m"]),
            }
        )

    return {
        "config": {
            "n_list": list(n_list),
            "d": d,
            "blocks": list(blocks),
            "seed": seed,
        },
        "rows": rows,
        "overall_max_abs_error": overall_max_abs,
        "overall_max_relative_l2_error": overall_max_rel,
        "cases": len(rows),
        "softmax_stats_check": stats_check,
    }


# ---------------------------------------------------------------------------
# [2] Online softmax 재척도
# ---------------------------------------------------------------------------
def rescaling_experiment(
    n: int = RESCALE_N,
    d: int = RESCALE_D,
    blocks: Sequence[int] = RESCALE_BLOCK_LIST,
    order_block: int = RESCALE_ORDER_BLOCK,
    ablation_blocks: Sequence[int] = RESCALE_ABLATION_BLOCKS,
    seed: int = RESCALE_SEED,
) -> dict[str, object]:
    Q, K, V = make_inputs(n, d, seed)
    ref = fa.dense_attention(Q, K, V)

    rows: list[dict[str, object]] = []
    for b in blocks:
        out, stats = fa.tiled_attention(Q, K, V, b, b)
        err = fa.attention_error(ref, out)
        m_blocks = io.ceil_div(n, b)
        rows.append(
            {
                "block_k": b,
                "key_blocks": m_blocks,
                "mean_rescale_events": stats.rescale_events_total / n,
                "harmonic_prediction": io.harmonic(m_blocks) - 1.0,
                "rescale_delta_mean": stats.rescale_delta_mean,
                "rescale_delta_max": stats.rescale_delta_max,
                "max_abs_error": err["max_abs_error"],
                "relative_l2_error": err["relative_l2_error"],
            }
        )

    # 키 순서(노름 정렬)에 따른 재척도 횟수 + 구성한 최악 순서
    order_asc = sorted(range(n), key=lambda j: sum(x * x for x in K[j]))
    order_desc = list(reversed(order_asc))
    scenarios: list[tuple[str, list[list[float]], list[list[float]], list[list[float]]]] = [
        ("random", Q, K, V),
        ("norm_ascending", Q, [K[j] for j in order_asc], [V[j] for j in order_asc]),
        ("norm_descending", Q, [K[j] for j in order_desc], [V[j] for j in order_desc]),
    ]
    # 구성한 최악 순서: 키를 e0 방향으로 노름이 커지게, 질의를 +e0 방향으로 두면
    # 타일마다 최댓값이 반드시 갱신된다 → 재척도 M−1회.
    rng_w = random.Random(seed + 1)
    K_worst: list[list[float]] = []
    for j in range(n):
        row = [rng_w.gauss(0.0, 0.01) for _ in range(d)]
        row[0] = (j + 1) * (51.2 / n)
        K_worst.append(row)
    V_worst = randn_matrix(n, d, rng_w)
    Q_worst: list[list[float]] = []
    for _ in range(n):
        row = [rng_w.gauss(0.0, 0.02) for _ in range(d)]
        row[0] = 1.0 + rng_w.gauss(0.0, 0.05)
        Q_worst.append(row)
    scenarios.append(("aligned_ascending", Q_worst, K_worst, V_worst))

    order_scenarios: list[dict[str, object]] = []
    for name, Qs, Ks, Vs in scenarios:
        ref_o = fa.dense_attention(Qs, Ks, Vs)
        out_o, stats_o = fa.tiled_attention(Qs, Ks, Vs, order_block, order_block)
        err_o = fa.attention_error(ref_o, out_o)
        m_blocks = io.ceil_div(n, order_block)
        order_scenarios.append(
            {
                "order": name,
                "block_k": order_block,
                "key_blocks": m_blocks,
                "mean_rescale_events": stats_o.rescale_events_total / n,
                "harmonic_prediction": io.harmonic(m_blocks) - 1.0,
                "max_possible": m_blocks - 1,
                "rescale_delta_mean": stats_o.rescale_delta_mean,
                "rescale_delta_max": stats_o.rescale_delta_max,
                "max_abs_error": err_o["max_abs_error"],
            }
        )

    # rescale=False 버그 재현: m만 올리고 이전 누적을 다시 맞추지 않으면?
    ablation: list[dict[str, object]] = []
    for b in ablation_blocks:
        out_bad, stats_bad = fa.tiled_attention(Q, K, V, b, b, rescale=False)
        err_bad = fa.attention_error(ref, out_bad)
        ablation.append(
            {
                "block_k": b,
                "rescale_events_mean": stats_bad.rescale_events_total / n,
                "max_abs_error": err_bad["max_abs_error"],
                "relative_l2_error": err_bad["relative_l2_error"],
                "nan_count": int(err_bad["nan_count"]),
            }
        )

    return {
        "config": {
            "n": n,
            "d": d,
            "blocks": list(blocks),
            "order_block": order_block,
            "ablation_blocks": list(ablation_blocks),
            "seed": seed,
        },
        "rows": rows,
        "order_scenarios": order_scenarios,
        "ablation_no_rescale": ablation,
    }


# ---------------------------------------------------------------------------
# [3] 수치 안정성: exp 오버플로
# ---------------------------------------------------------------------------
def stability_experiment(
    n: int = STAB_N,
    d: int = STAB_D,
    q_scales: Sequence[float] = STAB_Q_SCALES,
    block: int = STAB_BLOCK,
    seed: int = STAB_SEED,
) -> dict[str, object]:
    rng = random.Random(seed)
    K = randn_matrix(n, d, rng)
    V = randn_matrix(n, d, rng)
    Q0 = randn_matrix(n, d, rng)

    rows: list[dict[str, object]] = []
    for qs in q_scales:
        Q = [[x * qs for x in row] for row in Q0]
        out_ref = fa.dense_attention(Q, K, V)
        out_tiled, stats = fa.tiled_attention(Q, K, V, block, block)
        out_unstable, info = fa.naive_unstable_attention(Q, K, V)
        err_tiled = fa.attention_error(out_ref, out_tiled)
        err_unstable = fa.attention_error(out_ref, out_unstable)
        max_abs_out = max(abs(x) for row in out_ref for x in row)
        rows.append(
            {
                "q_scale": qs,
                "max_logit": stats.max_logit,
                "min_logit": stats.min_logit,
                "rescale_events_mean": stats.rescale_events_total / n,
                "unstable_failed_rows": int(info["failed_rows"]),
                "unstable_overflow_rows": len(info["overflow_rows"]),  # type: ignore[arg-type]
                "unstable_zero_sum_rows": len(info["zero_sum_rows"]),  # type: ignore[arg-type]
                "unstable_failed_fraction": float(info["failed_rows"]) / n,  # type: ignore[arg-type]
                "unstable_nan_count": int(err_unstable["nan_count"]),
                "unstable_finite_fraction": err_unstable["finite_fraction"],
                "tiled_max_abs_error": err_tiled["max_abs_error"],
                "tiled_relative_l2_error": err_tiled["relative_l2_error"],
                "tiled_nan_count": int(err_tiled["nan_count"]),
                "max_abs_output": max_abs_out,
            }
        )

    return {
        "config": {
            "n": n,
            "d": d,
            "q_scales": list(q_scales),
            "block": block,
            "seed": seed,
            "overflow_threshold": fa.LOG_DOUBLE_MAX,
        },
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# [4] Causal 타일 건너뛰기
# ---------------------------------------------------------------------------
def causal_experiment(
    n_list: Sequence[int] = CAUSAL_N_LIST,
    blocks: Sequence[int] = CAUSAL_BLOCKS,
    verify_n: int = CAUSAL_VERIFY_N,
    verify_d: int = CAUSAL_VERIFY_D,
    verify_blocks: Sequence[int] = CAUSAL_VERIFY_BLOCKS,
    seed: int = CAUSAL_SEED,
) -> dict[str, object]:
    sweep: list[dict[str, object]] = []
    for n in n_list:
        for b in blocks:
            sched = io.tile_schedule(n, n, b, b, causal=True)
            full_attention = n * n
            sweep.append(
                {
                    "n": n,
                    "block": b,
                    "tiles_grid": sched["tiles_grid"],
                    "tiles_computed": sched["tiles_computed"],
                    "tiles_skipped": sched["tiles_skipped"],
                    "tiles_partial": sched["tiles_partial"],
                    "computed_tile_fraction": sched["tiles_computed"] / sched["tiles_grid"],
                    "computed_elements": sched["computed_elements"],
                    "valid_elements": sched["valid_elements"],
                    "computed_fraction_of_full": sched["computed_elements"] / full_attention,
                    "masked_waste_fraction": 1.0 - sched["valid_elements"] / sched["computed_elements"],
                    "valid_fraction_of_full": sched["valid_elements"] / full_attention,
                }
            )

    # 검증: tiled causal == dense causal, 미래 토큰 섭동 누수 0
    rng = random.Random(seed)
    Q = randn_matrix(verify_n, verify_d, rng)
    K = randn_matrix(verify_n, verify_d, rng)
    V = randn_matrix(verify_n, verify_d, rng)
    ref = fa.dense_attention(Q, K, V, causal=True)

    half = verify_n // 2
    K2 = [[x * 3.0 + 1.0 for x in row] if idx >= half else list(row) for idx, row in enumerate(K)]
    V2 = [[x * -2.0 + 0.5 for x in row] if idx >= half else list(row) for idx, row in enumerate(V)]
    ref2 = fa.dense_attention(Q, K2, V2, causal=True)
    past_leak_ref = max(
        abs(ref[i][t] - ref2[i][t]) for i in range(half) for t in range(verify_d)
    )

    verify: list[dict[str, object]] = []
    for b in verify_blocks:
        out, stats = fa.tiled_attention(Q, K, V, b, b, causal=True)
        err = fa.attention_error(ref, out)
        out2, _ = fa.tiled_attention(Q, K2, V2, b, b, causal=True)
        past_leak = max(abs(out[i][t] - out2[i][t]) for i in range(half) for t in range(verify_d))
        future_change = max(abs(out[i][t] - out2[i][t]) for i in range(half, verify_n) for t in range(verify_d))
        verify.append(
            {
                "block": b,
                "max_abs_error": err["max_abs_error"],
                "relative_l2_error": err["relative_l2_error"],
                "nan_count": int(err["nan_count"]),
                "tiles_computed": stats.tiles_computed,
                "tiles_skipped": stats.tiles_skipped,
                "computed_elements": stats.computed_elements,
                "valid_elements": stats.valid_elements,
                "past_leak_max_abs": past_leak,
                "future_rows_change_max_abs": future_change,
            }
        )

    return {
        "config": {
            "n_list": list(n_list),
            "blocks": list(blocks),
            "verify_n": verify_n,
            "verify_d": verify_d,
            "verify_blocks": list(verify_blocks),
            "seed": seed,
        },
        "sweep": sweep,
        "verify": verify,
        "reference_past_leak_max_abs": past_leak_ref,
    }


# ---------------------------------------------------------------------------
# [5] HBM IO 트래픽 · 작업 공간 산술
# ---------------------------------------------------------------------------
def io_experiment(
    d_list: Sequence[int] = IO_D_LIST,
    n_list: Sequence[int] = IO_N_LIST,
    budget: int = IO_SRAM_BUDGET,
    elem_bytes: int = IO_ELEM_BYTES,
    block_sweep: Sequence[int] = IO_BLOCK_SWEEP,
    sweep_n: int = IO_BLOCK_SWEEP_N,
    sweep_d: int = IO_BLOCK_SWEEP_D,
    llm_examples: Sequence[dict[str, object]] = IO_LLM_EXAMPLES,
) -> dict[str, object]:
    tiles: list[dict[str, object]] = []
    tile_for_d: dict[int, int] = {}
    for d in d_list:
        b = io.max_square_tile(d, budget, elem_bytes)
        tile_for_d[d] = b
        nxt = b * 2
        tiles.append(
            {
                "head_dim": d,
                "block": b,
                "sram_tile_bytes": io.sram_tile_bytes(b, b, d, elem_bytes),
                "sram_tile_kib": io.sram_tile_bytes(b, b, d, elem_bytes) / 1024.0,
                "budget_bytes": budget,
                "next_block": nxt,
                "next_block_fits": io.tile_fits_sram(nxt, nxt, d, budget, elem_bytes),
                "asymptotic_ratio": io.asymptotic_ratio(d, b),
            }
        )

    table: list[dict[str, object]] = []
    for d in d_list:
        b = tile_for_d[d]
        for n in n_list:
            std = io.standard_io_bytes(n, n, d, elem_bytes)
            fl = io.flash_io_bytes(n, n, d, b, b, causal=False, elem_bytes=elem_bytes)
            flc = io.flash_io_bytes(n, n, d, b, b, causal=True, elem_bytes=elem_bytes)
            std_ws = io.standard_workspace_bytes(n, n, elem_bytes)
            fl_ws = io.flash_tile_workspace_bytes(b, b, elem_bytes)
            table.append(
                {
                    "head_dim": d,
                    "n": n,
                    "block": b,
                    "standard_total_bytes": std["total_bytes"],
                    "flash_total_bytes": fl["total_bytes"],
                    "flash_causal_total_bytes": flc["total_bytes"],
                    "ratio_flash_over_standard": fl["total_bytes"] / std["total_bytes"],
                    "ratio_flash_causal_over_standard": flc["total_bytes"] / std["total_bytes"],
                    "standard_score_matrix_bytes": std["score_matrix_read_bytes"] + std["score_matrix_write_bytes"],
                    "standard_workspace_bytes": std_ws,
                    "standard_workspace_mib": io.mib(std_ws),
                    "flash_tile_workspace_bytes": fl_ws,
                    "flash_tile_workspace_kib": fl_ws / 1024.0,
                    "workspace_ratio": fl_ws / std_ws,
                    "kv_block_loads": fl["kv_block_loads"],
                }
            )

    sweep: list[dict[str, object]] = []
    std_sweep = io.standard_io_bytes(sweep_n, sweep_n, sweep_d, elem_bytes)
    for b in block_sweep:
        fl = io.flash_io_bytes(sweep_n, sweep_n, sweep_d, b, b, causal=False, elem_bytes=elem_bytes)
        sweep.append(
            {
                "block": b,
                "flash_total_bytes": fl["total_bytes"],
                "ratio_flash_over_standard": fl["total_bytes"] / std_sweep["total_bytes"],
                "fits_sram": io.tile_fits_sram(b, b, sweep_d, budget, elem_bytes),
                "sram_tile_bytes": io.sram_tile_bytes(b, b, sweep_d, elem_bytes),
                "kv_block_loads": fl["kv_block_loads"],
            }
        )

    llm: list[dict[str, object]] = []
    for ex in llm_examples:
        d = int(ex["d"])  # type: ignore[arg-type]
        n = int(ex["n"])  # type: ignore[arg-type]
        heads = int(ex["heads"])  # type: ignore[arg-type]
        b = io.max_square_tile(d, budget, elem_bytes)
        per_head_std = io.standard_workspace_bytes(n, n, elem_bytes)
        llm.append(
            {
                "name": ex["name"],
                "heads": heads,
                "head_dim": d,
                "n": n,
                "block": b,
                "standard_per_head_workspace_mib": io.mib(per_head_std),
                "standard_per_head_score_matrix_mib": io.mib(per_head_std / 2),
                "standard_workspace_gib": io.gib(heads * per_head_std),
                "flash_tile_workspace_kib": (heads * io.flash_tile_workspace_bytes(b, b, elem_bytes)) / 1024.0,
                "output_workspace_mib": io.mib(heads * n * d * elem_bytes),
            }
        )

    return {
        "config": {
            "d_list": list(d_list),
            "n_list": list(n_list),
            "sram_budget_bytes": budget,
            "elem_bytes": elem_bytes,
            "block_sweep": list(block_sweep),
            "block_sweep_n": sweep_n,
            "block_sweep_d": sweep_d,
        },
        "tiles": tiles,
        "table": table,
        "block_sweep": sweep,
        "llm_workspace": llm,
    }


# ---------------------------------------------------------------------------
# [6] 순수 Python 벽시계 (대조 실험)
# ---------------------------------------------------------------------------
def timing_experiment(
    n_list: Sequence[int] = TIMING_N_LIST,
    d: int = TIMING_D,
    block: int = TIMING_BLOCK,
    repeats: int = TIMING_REPEATS,
    seed: int = TIMING_SEED,
) -> dict[str, object]:
    if repeats < 1:
        raise ValueError("repeats는 1 이상이어야 합니다")
    rows: list[dict[str, object]] = []
    for n in n_list:
        Q, K, V = make_inputs(n, d, seed + n)
        samples: dict[str, list[float]] = {
            "dense": [],
            "tiled": [],
            "dense_causal": [],
            "tiled_causal": [],
        }
        for _ in range(repeats):
            t0 = time.perf_counter()
            fa.dense_attention(Q, K, V)
            samples["dense"].append(time.perf_counter() - t0)

            t0 = time.perf_counter()
            fa.tiled_attention(Q, K, V, block, block)
            samples["tiled"].append(time.perf_counter() - t0)

            t0 = time.perf_counter()
            fa.dense_attention(Q, K, V, causal=True)
            samples["dense_causal"].append(time.perf_counter() - t0)

            t0 = time.perf_counter()
            fa.tiled_attention(Q, K, V, block, block, causal=True)
            samples["tiled_causal"].append(time.perf_counter() - t0)
        med = {key: statistics.median(values) * 1000.0 for key, values in samples.items()}
        rows.append(
            {
                "n": n,
                "d": d,
                "block": block,
                "repeats": repeats,
                "dense_ms": med["dense"],
                "tiled_ms": med["tiled"],
                "tiled_over_dense": med["tiled"] / med["dense"],
                "dense_causal_ms": med["dense_causal"],
                "tiled_causal_ms": med["tiled_causal"],
                "tiled_causal_over_dense_causal": med["tiled_causal"] / med["dense_causal"],
            }
        )
    return {
        "config": {
            "n_list": list(n_list),
            "d": d,
            "block": block,
            "repeats": repeats,
            "seed": seed,
            "note": "순수 Python(CPython) 리스트 루프 벽시계. GPU 커널 실측 아님.",
        },
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# 전체 실행
# ---------------------------------------------------------------------------
def run_all() -> dict[str, object]:
    started = time.perf_counter()
    data: dict[str, object] = {
        "meta": {
            "day": 14,
            "date": "2026-12-27",
            "topic": "FlashAttention — tiled attention with online softmax, causal tile skipping, IO-aware HBM traffic",
        }
    }
    t0 = time.perf_counter()
    data["exactness"] = exactness_experiment()
    print(f"[1] exactness: {time.perf_counter() - t0:.1f}s")
    t0 = time.perf_counter()
    data["rescaling"] = rescaling_experiment()
    print(f"[2] rescaling: {time.perf_counter() - t0:.1f}s")
    t0 = time.perf_counter()
    data["stability"] = stability_experiment()
    print(f"[3] stability: {time.perf_counter() - t0:.1f}s")
    t0 = time.perf_counter()
    data["causal"] = causal_experiment()
    print(f"[4] causal: {time.perf_counter() - t0:.1f}s")
    t0 = time.perf_counter()
    data["io"] = io_experiment()
    print(f"[5] io: {time.perf_counter() - t0:.1f}s")
    t0 = time.perf_counter()
    data["timing"] = timing_experiment()
    print(f"[6] timing: {time.perf_counter() - t0:.1f}s")
    data["meta"]["elapsed_seconds"] = time.perf_counter() - started  # type: ignore[index]
    return data


def main() -> None:
    data = run_all()
    path = save_results(data)
    print(f"saved: {path}")
    ex = data["exactness"]
    print("--- [1] exactness ---")
    print("cases:", ex["cases"], "max abs error:", ex["overall_max_abs_error"], "max rel L2:", ex["overall_max_relative_l2_error"])  # type: ignore[index]
    print("--- [2] rescaling ---")
    for row in data["rescaling"]["rows"]:  # type: ignore[index]
        print(
            f"B={row['block_k']:>3} M={row['key_blocks']:>3}: rescale/row={row['mean_rescale_events']:.3f} "
            f"H_M-1={row['harmonic_prediction']:.3f} delta_max={row['rescale_delta_max']:.2f}"
        )
    print("--- [2] order scenarios ---")
    for row in data["rescaling"]["order_scenarios"]:  # type: ignore[index]
        print(f"{row['order']:>15}: rescale/row={row['mean_rescale_events']:.2f} (max {row['max_possible']})")
    print("--- [2] no-rescale ablation ---")
    for row in data["rescaling"]["ablation_no_rescale"]:  # type: ignore[index]
        print(f"B={row['block_k']:>3}: rel L2 error={row['relative_l2_error']:.4f} max abs={row['max_abs_error']:.4f}")
    print("--- [3] stability ---")
    for row in data["stability"]["rows"]:  # type: ignore[index]
        print(
            f"q_scale={row['q_scale']:>5}: max_logit={row['max_logit']:>9.1f} failed={row['unstable_failed_rows']:>2}/{STAB_N} "
            f"tiled_err={row['tiled_max_abs_error']:.2e}"
        )
    print("--- [4] causal verify ---")
    for row in data["causal"]["verify"]:  # type: ignore[index]
        print(
            f"B={row['block']:>2}: err={row['max_abs_error']:.2e} past_leak={row['past_leak_max_abs']:.2e} "
            f"tiles={row['tiles_computed']}/{row['tiles_computed'] + row['tiles_skipped']} "
            f"waste={1 - row['valid_elements'] / row['computed_elements']:.3f}"
        )
    print("--- [5] io tiles ---")
    for row in data["io"]["tiles"]:  # type: ignore[index]
        print(
            f"d={row['head_dim']:>3}: B={row['block']:>3} sram={row['sram_tile_kib']:.0f}KiB "
            f"next_fits={row['next_block_fits']} asym_ratio={row['asymptotic_ratio']:.2f}"
        )
    print("--- [5] io table ---")
    for row in data["io"]["table"]:  # type: ignore[index]
        print(
            f"d={row['head_dim']:>3} N={row['n']:>5}: std={row['standard_total_bytes'] / 2**20:9.2f}MiB "
            f"flash={row['flash_total_bytes'] / 2**20:9.2f}MiB ratio={row['ratio_flash_over_standard']:.3f} "
            f"ws={row['standard_workspace_mib']:8.1f}MiB vs {row['flash_tile_workspace_kib']:.0f}KiB"
        )
    print("--- [5] llm workspace ---")
    for row in data["io"]["llm_workspace"]:  # type: ignore[index]
        print(
            f"{row['name']}: std S+P={row['standard_workspace_gib']:.1f}GiB "
            f"(per head {row['standard_per_head_workspace_mib']:.0f}MiB) vs tile {row['flash_tile_workspace_kib']:.0f}KiB"
        )
    print("--- [6] timing (pure Python) ---")
    for row in data["timing"]["rows"]:  # type: ignore[index]
        print(
            f"N={row['n']:>3}: dense={row['dense_ms']:.1f}ms tiled={row['tiled_ms']:.1f}ms "
            f"({row['tiled_over_dense']:.2f}x) causal: {row['dense_causal_ms']:.1f} -> {row['tiled_causal_ms']:.1f}ms"
        )


if __name__ == "__main__":
    main()
