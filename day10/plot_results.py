"""Day 10 시각화 - 실험 결과(JSON)를 그림 두 장으로 그린다.

    figures/day10_gqa_mqa_structure.png
        (a) KV 헤드 수에 따른 파라미터 수(전체 / KV 투영)와 비율
        (b) 컨텍스트 길이에 따른 KV Cache 크기 (KV 헤드 32/16/8/4/1, 32층·fp16 산술)
        (c) KV 읽기(kv_read)와 점수 계산(score)의 MHA 대비 비율 — 무엇이 줄고 무엇이 그대로인가
        (d) 토큰 하나당 한 층의 디코딩 곱셈 수 구성 (Q/KV/O 투영 + QK^T·AV 점수)

    figures/day10_gqa_quality.png
        (a) 이중 조회 과제 학습 곡선 (MHA·GQA-2·MQA(d_k=2)·MQA(d_k=4), 로그 MSE)
        (b) 최종 평가 MSE 막대 + 값 공간 차원(G*d_k)별 랭크 근사 하한
        (c) MHA → GQA-2 / MQA uptraining 회복 곡선 (mean-pool 직후부터)
        (d) 질의 헤드별 prev/next 가중치 — 같은 KV 그룹의 헤드가 다른 위치를 보는지

이 스크립트만 matplotlib(와 numpy)를 쓴다. 다른 파일은 표준 라이브러리만 사용한다.

    python3 -m pip install matplotlib
    python3 day10/plot_results.py
"""

from __future__ import annotations

import json
import os

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
RESULT_PATH = os.path.join(HERE, "results", "day10_results.json")
FIGURE_DIR = os.path.join(HERE, "figures")

COLORS = {
    "mha_h4": "#1f6feb",
    "gqa_h4_g2": "#2a9d5c",
    "mqa_h4_g1": "#d1495b",
    "mqa_h2_g1": "#e08b00",
    "gray": "#666666",
    "accent": "#7e57c2",
    "light": "#b8c4d6",
}

VARIANT_ORDER = ("mha_h4", "gqa_h4_g2", "mqa_h4_g1", "mqa_h2_g1")
VARIANT_SHORT = {
    "mha_h4": "MHA\n(H4·KV4)",
    "gqa_h4_g2": "GQA\n(H4·KV2)",
    "mqa_h4_g1": "MQA\n(H4·KV1, d_k=2)",
    "mqa_h2_g1": "MQA\n(H2·KV1, d_k=4)",
}


def _set_korean_font() -> None:
    for name in ("Noto Sans CJK KR", "NanumGothic", "Malgun Gothic", "AppleGothic"):
        if any(name in f.name for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = name
            break
    plt.rcParams["axes.unicode_minus"] = False


def _load(path: str = RESULT_PATH) -> dict:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _style(ax, title: str) -> None:
    ax.set_title(title, fontsize=12.5, pad=8)
    ax.grid(alpha=0.25, linestyle="--", linewidth=0.7)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------------------
# 그림 1: 구조·캐시·비용
# ---------------------------------------------------------------------------
def plot_structure(data: dict, path: str) -> str:
    structure = data["structure_experiment"]
    cache = data["cache_experiment"]
    cost = data["decode_cost_experiment"]

    fig, axes = plt.subplots(2, 2, figsize=(16.0, 11.2))

    # (a) 파라미터 수
    ax = axes[0][0]
    rows = structure["rows"]
    x = np.arange(len(rows))
    totals = [row["num_parameters"] for row in rows]
    kv_params = [row["num_kv_parameters"] for row in rows]
    other = [t - k for t, k in zip(totals, kv_params)]
    width = 0.62
    bars_other = ax.bar(x, other, width, color=COLORS["light"], label="KV 투영 제외")
    bars_kv = ax.bar(x, kv_params, width, bottom=other, color=COLORS["accent"], label="KV 투영 (W_k, W_v + bias)")
    for i, row in enumerate(rows):
        ax.text(
            x[i],
            totals[i] + 70,
            f"{totals[i]:,}\n({row['param_ratio_vs_mha'] * 100:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9.5,
        )
    labels = [
        f"{row['kind']}\nKV={row['num_kv_heads']} · group {row['group_size']}" for row in rows
    ]
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylim(0, max(totals) * 1.25)
    ax.set_ylabel("파라미터 수")
    ax.set_title("(a) KV 헤드 수에 따른 파라미터 수 (d_model=32, H=8)", fontsize=12.5, pad=8)
    ax.legend(loc="upper right", fontsize=8.5, frameon=True)
    ax.grid(axis="y", alpha=0.25, linestyle="--", linewidth=0.7)
    ax.set_axisbelow(True)

    # (b) 컨텍스트 길이에 따른 KV Cache
    ax = axes[0][1]
    grid = cache["context_grid"]
    seq_lens = np.array(grid["seq_lens"])
    palette = ["#1f6feb", "#2a9d5c", "#e08b00", "#d1495b", "#7e57c2"]
    for color, kv in zip(palette, grid["kv_heads"]):
        gib = np.array(grid["gib"][str(kv)])
        ax.plot(seq_lens, gib, marker="o", markersize=4.5, linewidth=1.8, color=color, label=f"KV={kv}")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(seq_lens)
    ax.set_xticklabels([f"{int(s):,}" for s in seq_lens], fontsize=8.5)
    ax.set_xlabel("컨텍스트 길이 (토큰)")
    ax.set_ylabel("KV Cache 크기 (GiB, 배치 1)")
    _style(ax, "(b) KV Cache vs 컨텍스트 — 32층 · head_dim 128 · fp16 (산술)")
    ax.annotate(
        "컨텍스트 4096:\nMHA 32KV 2.00 GiB\nGQA 8KV 0.50 GiB\nMQA 1KV 0.0625 GiB",
        xy=(4096, grid["gib"]["32"][3]),
        xytext=(0.98, 0.05),
        textcoords="axes fraction",
        ha="right",
        va="bottom",
        fontsize=8.8,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#999999", alpha=0.95),
        arrowprops=dict(arrowstyle="->", color="#666666", lw=1.0, connectionstyle="arc3,rad=0.25"),
    )
    ax.legend(fontsize=8.5, loc="upper left", frameon=True)

    # (c) KV 읽기 vs 점수 계산 비율
    ax = axes[1][0]
    arith = cost["arithmetic_rows"]
    x = np.arange(len(arith))
    kv_ratio = [row["kv_read_ratio_vs_mha"] for row in arith]
    score_ratio = [row["score_ratio_vs_mha"] for row in arith]
    width = 0.36
    ax.bar(x - width / 2, kv_ratio, width, color="#1f6feb", label="KV 읽기 2·G·T·d_k")
    ax.bar(x + width / 2, score_ratio, width, color="#d1495b", label="점수(QK^T+AV) 2·H·T·d_k")
    for i, value in enumerate(kv_ratio):
        ax.text(i - width / 2, value + 0.02, f"{value:.3f}×", ha="center", va="bottom", fontsize=8.5)
    ax.text(len(arith) - 1 + width / 2, 1.02, "1.000×\n(그대로)", ha="center", va="bottom", fontsize=8.5)
    labels = [
        f"KV={row['num_kv_heads']}\n({row['kind']})" for row in arith
    ]
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylim(0, 1.45)
    ax.set_ylabel("MHA 대비 비율")
    _style(ax, "(c) 디코딩 한 토큰: KV 읽기는 줄고, 점수 계산은 그대로")
    ax.legend(fontsize=8.5, loc="upper right", frameon=True)

    # (d) 토큰당 한 층 디코딩 곱셈 수 구성
    ax = axes[1][1]
    x = np.arange(len(arith))
    q_proj = np.array([row["q_projection_scalars"] for row in arith]) / 1e6
    kv_proj = np.array([row["kv_projection_scalars"] for row in arith]) / 1e6
    o_proj = np.array([row["o_projection_scalars"] for row in arith]) / 1e6
    scores = np.array([row["score_scalars_per_token_per_layer"] for row in arith]) / 1e6
    ax.bar(x, q_proj, 0.6, color="#8fb3e8", label="Q 투영 2d²")
    ax.bar(x, kv_proj, 0.6, bottom=q_proj, color=COLORS["accent"], label="K/V 투영 2·d·G·d_k")
    ax.bar(x, o_proj, 0.6, bottom=q_proj + kv_proj, color="#c9d6e8", label="O 투영 2d²")
    ax.bar(x, scores, 0.6, bottom=q_proj + kv_proj + o_proj, color="#f2a9b4", label="점수 QK^T+AV 2·H·T·d_k")
    totals = q_proj + kv_proj + o_proj + scores
    for i, row in enumerate(arith):
        ax.text(
            x[i],
            totals[i] + 2.0,
            f"{totals[i]:.1f}M\n({row['total_ratio_vs_mha'] * 100:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8.8,
        )
    ax.set_xticks(x)
    ax.set_xticklabels([f"KV={row['num_kv_heads']}\n({row['kind']})" for row in arith], fontsize=9.5)
    ax.set_ylim(0, max(totals) * 1.24)
    ax.set_ylabel("토큰 하나당 한 층 곱셈 수 (백만)")
    _style(ax, "(d) 토큰당 한 층 곱셈 수 구성 (d=4096, H=32, ctx=4096)")
    ax.legend(fontsize=7.8, loc="upper right", frameon=True, ncol=2)

    fig.tight_layout(pad=1.4, h_pad=2.8, w_pad=2.6)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# 그림 2: 품질·uptraining
# ---------------------------------------------------------------------------
def plot_quality(data: dict, path: str) -> str:
    quality = data["quality_experiment"]
    config = quality["config"]
    baseline = config["baseline_mse"]
    from_scratch = {row["name"]: row for row in quality["from_scratch"]}

    fig, axes = plt.subplots(2, 2, figsize=(16.0, 11.2))

    # (a) 학습 곡선
    ax = axes[0][0]
    for name in VARIANT_ORDER:
        row = from_scratch.get(name)
        if row is None:
            continue
        steps = np.array(row["record_steps"])
        mean_curve = np.array(row["mean_curve"])
        std_curve = np.array(row["std_curve"])
        color = COLORS[name]
        ax.plot(steps, mean_curve, marker="o", markersize=3.5, linewidth=2.0, color=color,
                label=f"{row['label']} (값 차원 {row['value_dim']})")
        ax.fill_between(steps, np.maximum(mean_curve - std_curve, 1e-6), mean_curve + std_curve,
                        color=color, alpha=0.16, linewidth=0)
    ax.axhline(baseline, color=COLORS["gray"], linestyle=":", linewidth=1.2)
    ax.text(
        config["steps"] * 0.98, baseline * 1.08, f"기준선(0 예측) {baseline:.3f}",
        fontsize=8.5, color=COLORS["gray"], ha="right", va="bottom",
    )
    ax.set_yscale("log")
    ax.set_xlabel("학습 스텝")
    ax.set_ylabel("평가 MSE (로그)")
    _style(ax, "(a) 이중 조회 과제 학습 곡선 (시드 3개 평균 ± 표준편차)")
    ax.legend(fontsize=8.0, loc="lower left", frameon=True)

    # (b) 최종 MSE 막대 + 랭크 하한
    ax = axes[0][1]
    names = [name for name in VARIANT_ORDER if name in from_scratch]
    x = np.arange(len(names))
    finals = [from_scratch[name]["final_mse_mean"] for name in names]
    stds = [from_scratch[name]["final_mse_std"] for name in names]
    colors = [COLORS[name] for name in names]
    ax.bar(x, finals, 0.6, yerr=stds, color=colors, capsize=4)
    for i, name in enumerate(names):
        row = from_scratch[name]
        value = row["final_mse_mean"]
        label = f"{value:.5g}\n값차원 {row['value_dim']}"
        if value > 0.05:
            # 큰 막대는 옆에 적어 기준선·하한선 글자와 겹치지 않게 한다
            ax.text(x[i] + 0.34, value, label, ha="left", va="center", fontsize=8.2)
        else:
            ax.text(x[i], max(value, stds[i]) * 2.2, label, ha="center", va="bottom", fontsize=8.2)
    floors = quality["value_dimension_floor"]["rank_floors_mse"]
    ax.axhline(float(floors["2"]), color=COLORS["mqa_h4_g1"], linestyle="--", linewidth=1.3)
    ax.text(x[0] - 0.45, float(floors["2"]) * 1.18,
            f"랭크 2 근사 하한 {float(floors['2']):.4f}", ha="left", va="bottom",
            fontsize=8.3, color=COLORS["mqa_h4_g1"])
    ax.axhline(baseline, color=COLORS["gray"], linestyle=":", linewidth=1.2)
    ax.text(x[0] - 0.45, baseline * 1.18, f"기준선 {baseline:.3f}", ha="left", va="bottom",
            fontsize=8.3, color=COLORS["gray"])
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([VARIANT_SHORT[name] for name in names], fontsize=8.8)
    ax.set_ylabel("최종 평가 MSE (로그)")
    _style(ax, "(b) 최종 평가 MSE — 값 공간 차원 G·d_k와 랭크 하한")
    ax.set_ylim(bottom=4e-5, top=30.0)

    # (c) uptraining
    ax = axes[1][0]
    colors_up = {"gqa_h4_g2": COLORS["gqa_h4_g2"], "mqa_h4_g1": COLORS["mqa_h4_g1"]}
    mha_mse = None
    label_y = 2.6
    for row in quality["uptraining"]:
        steps = np.array(row["record_steps"])
        curve = np.array(row["mean_curve"])
        color = colors_up.get(row["name"], COLORS["accent"])
        ax.plot(steps, curve, marker="o", markersize=3.5, linewidth=2.0, color=color,
                label=f"{row['label']} (시드 3 평균)")
        ax.scatter([0], [row["pooled_mse_mean"]], color=color, s=46, zorder=5)
        ax.text(
            1.5, label_y,
            f"{row['label']}: 풀링 직후 {row['pooled_mse_mean']:.3f} → {row['steps']}스텝 {row['final_mse_mean']:.5g}",
            fontsize=8.3, va="center", ha="left", color=color,
        )
        label_y *= 1.55
        mha_mse = row["mha_mse_mean"]
    if mha_mse is not None:
        ax.axhline(mha_mse, color=COLORS["mha_h4"], linestyle="--", linewidth=1.3)
        ax.text(max(steps) * 0.98, mha_mse * 1.30,
                f"원본 MHA {mha_mse:.5g}", ha="right", va="bottom", fontsize=8.3, color=COLORS["mha_h4"])
    ax.set_yscale("log")
    ax.set_xlabel("파인튜닝 스텝 (0 = KV 헤드 평균 풀링 직후)")
    ax.set_ylabel("평가 MSE (로그)")
    _style(ax, "(c) MHA → GQA/MQA uptraining: 평균 풀링 직후와 회복")
    ax.legend(fontsize=8.0, loc="lower left", frameon=True)
    ax.set_ylim(1e-4, 8.0)

    # (d) 헤드별 prev/next 가중치
    ax = axes[1][1]
    summaries = quality["attention_summaries"]
    display = ("mha_h4", "gqa_h4_g2", "mqa_h2_g1")
    tick_positions = []
    tick_labels = []
    cursor = 0.0
    bar_width = 0.36
    for name in display:
        summary = summaries.get(name)
        if summary is None:
            continue
        prev = summary["prev_weight"]
        nxt = summary["next_weight"]
        groups = summary["kv_group_of_head"]
        xs = np.arange(len(prev)) + cursor
        ax.bar(xs - bar_width / 2, prev, bar_width, color="#1f6feb", alpha=0.85,
               label="prev(i−1) 가중치" if name == display[0] else None)
        ax.bar(xs + bar_width / 2, nxt, bar_width, color="#e08b00", alpha=0.85,
               label="next(i+1) 가중치" if name == display[0] else None)
        for i, g in enumerate(groups):
            ax.text(xs[i], max(prev[i], nxt[i]) + 0.04, f"g{g}", ha="center", va="bottom", fontsize=7.8)
        tick_positions.extend(xs.tolist())
        tick_labels.extend([f"{name.split('_')[0].upper()}\nh{i}" for i in range(len(prev))])
        cursor += len(prev) + 1.0
    ax.set_xticks(tick_positions)
    ax.set_xticklabels(tick_labels, fontsize=7.2)
    ax.set_ylim(0, 1.22)
    ax.set_ylabel("평균 어텐션 가중치")
    _style(ax, "(d) 헤드별 prev/next 가중치 — 같은 KV 그룹(g)의 헤드가 다른 위치를 본다")
    ax.legend(fontsize=8.0, loc="upper right", frameon=True)

    fig.tight_layout(pad=1.4, h_pad=2.8, w_pad=2.6)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def main() -> None:
    _set_korean_font()
    os.makedirs(FIGURE_DIR, exist_ok=True)
    data = _load()
    p1 = plot_structure(data, os.path.join(FIGURE_DIR, "day10_gqa_mqa_structure.png"))
    p2 = plot_quality(data, os.path.join(FIGURE_DIR, "day10_gqa_quality.png"))
    print("저장:", p1)
    print("저장:", p2)


if __name__ == "__main__":
    main()
