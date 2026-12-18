"""Day 05 시각화 - 실험 결과(JSON)를 그림 두 장으로 그린다.

    figures/day05_scaled_dot_product.png
        (a) d_k에 따른 logit 분산 (측정 vs 이론 d_k / 1)
        (b) 정규화 엔트로피와 최대 가중치
        (c) softmax 야코비안 노름과 dL/dS RMS (softmax를 지나는 기울기)
        (d) d_k=128 한 질의 행의 어텐션 분포: scaled vs unscaled

    figures/day05_multihead_attention.png
        (a) 이중 조회 과제 학습 곡선 (h=1, 2, 4)
        (b) 최종 평가 MSE (로그 스케일)
        (c) 학습된 2-head 어텐션 가중치 (head 0: 이전 토큰, head 1: 다음 토큰)
        (d) causal 마스크 평균 가중치와 누수 0

이 스크립트만 matplotlib(와 numpy)를 쓴다. 다른 파일은 표준 라이브러리만
사용하므로, 그림만 다시 그리고 싶을 때 설치하면 된다.

    python3 -m pip install matplotlib
    python3 day05/plot_results.py
"""

from __future__ import annotations

import json
import os

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
RESULT_PATH = os.path.join(HERE, "results", "day05_results.json")
FIGURE_DIR = os.path.join(HERE, "figures")

COLORS = {
    "scaled": "#1f6feb",
    "unscaled": "#d1495b",
    "h1": "#8c8c8c",
    "h2": "#1f6feb",
    "h4": "#d1495b",
}


def _set_korean_font() -> None:
    """설치된 한글 폰트를 찾아 쓰고, 없으면 기본 폰트로 둔다(글자만 깨짐)."""
    for name in ("Noto Sans CJK KR", "NanumGothic", "Malgun Gothic", "AppleGothic"):
        if any(name in f.name for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = name
            break
    plt.rcParams["axes.unicode_minus"] = False


def _load(path: str = RESULT_PATH) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _row(data: dict, d_k: int, scaled: bool) -> dict:
    for row in data["scaling_experiment"]["rows"]:
        if row["d_k"] == d_k and row["scaled"] == scaled:
            return row
    raise KeyError(f"행을 찾을 수 없습니다: d_k={d_k}, scaled={scaled}")


def _lookup_row(data: dict, num_heads: int) -> dict:
    for row in data["lookup_experiment"]["rows"]:
        if row["num_heads"] == num_heads:
            return row
    raise KeyError(f"lookup 행을 찾을 수 없습니다: h={num_heads}")


# ---------------------------------------------------------------------------
# 그림 1: 스케일 1/sqrt(d_k)
# ---------------------------------------------------------------------------
def plot_scaling(data: dict, path: str) -> str:
    scaling = data["scaling_experiment"]
    dks = sorted({row["d_k"] for row in scaling["rows"]})
    scaled_rows = [_row(data, d_k, True) for d_k in dks]
    unscaled_rows = [_row(data, d_k, False) for d_k in dks]

    fig, axes = plt.subplots(2, 2, figsize=(13.4, 9.4))
    ax_var, ax_ent = axes[0]
    ax_grad, ax_example = axes[1]

    # --- (a) logit 분산: 측정 vs 이론 ---
    ax_var.plot(
        dks,
        [row["logit_var_mean"] for row in scaled_rows],
        "o",
        color=COLORS["scaled"],
        markersize=7,
        label="scaled 측정 (1/√d_k)",
        zorder=4,
    )
    ax_var.plot(
        dks,
        [row["logit_var_mean"] for row in unscaled_rows],
        "s",
        color=COLORS["unscaled"],
        markersize=7,
        label="unscaled 측정 (=1.0)",
        zorder=4,
    )
    ax_var.plot(
        dks,
        [row["logit_var_theory"] for row in scaled_rows],
        "--",
        color=COLORS["scaled"],
        linewidth=1.5,
        label="scaled 이론: 1",
    )
    ax_var.plot(
        dks,
        [row["logit_var_theory"] for row in unscaled_rows],
        "--",
        color=COLORS["unscaled"],
        linewidth=1.5,
        label="unscaled 이론: d_k",
    )
    ax_var.set_xscale("log", base=2)
    ax_var.set_yscale("log")
    ax_var.set_xticks(dks)
    ax_var.set_xticklabels([str(d_k) for d_k in dks])
    ax_var.set_xlabel("키 차원 d_k")
    ax_var.set_ylabel("한 행 logits의 표본분산 (log)")
    ax_var.set_title("(a) q·k의 분산은 d_k에 비례 — 스케일이 이를 1로 되돌린다", fontsize=10.5)
    ax_var.grid(alpha=0.25, which="both")
    ax_var.legend(loc="upper left", fontsize=8, framealpha=0.95)

    # --- (b) 정규화 엔트로피(왼쪽 축)와 최대 가중치(오른쪽 축) ---
    ax_ent.plot(
        dks,
        [row["entropy_normalized"] for row in scaled_rows],
        "-o",
        color=COLORS["scaled"],
        linewidth=1.9,
        markersize=5,
        label="정규화 엔트로피 (scaled)",
    )
    ax_ent.plot(
        dks,
        [row["entropy_normalized"] for row in unscaled_rows],
        "-s",
        color=COLORS["unscaled"],
        linewidth=1.9,
        markersize=5,
        label="정규화 엔트로피 (unscaled)",
    )
    ax_ent.set_xscale("log", base=2)
    ax_ent.set_xticks(dks)
    ax_ent.set_xticklabels([str(d_k) for d_k in dks])
    ax_ent.set_xlabel("키 차원 d_k")
    ax_ent.set_ylabel("정규화 엔트로피 H / log n  (1 = 균등)")
    ax_ent.set_ylim(-0.03, 1.05)
    ax_ent.grid(alpha=0.25, which="both")

    ax_ent_right = ax_ent.twinx()
    ax_ent_right.plot(
        dks,
        [row["max_weight_mean"] for row in scaled_rows],
        "--o",
        color=COLORS["scaled"],
        linewidth=1.3,
        markersize=4,
        alpha=0.85,
        label="최대 가중치 (scaled)",
    )
    ax_ent_right.plot(
        dks,
        [row["max_weight_mean"] for row in unscaled_rows],
        "--s",
        color=COLORS["unscaled"],
        linewidth=1.3,
        markersize=4,
        alpha=0.85,
        label="최대 가중치 (unscaled)",
    )
    ax_ent_right.set_ylabel("한 행의 최대 어텐션 가중치 (점선)")
    ax_ent_right.set_ylim(0.0, 1.05)

    handles_left, labels_left = ax_ent.get_legend_handles_labels()
    handles_right, labels_right = ax_ent_right.get_legend_handles_labels()
    ax_ent.legend(
        handles_left + handles_right,
        labels_left + labels_right,
        loc="center left",
        fontsize=7.6,
        framealpha=0.95,
    )
    ax_ent.set_title("(b) unscaled는 d_k가 커질수록 한 키에 쏠린다 (엔트로피 ↓, 최대 가중치 ↑)", fontsize=10.5)

    # --- (c) softmax 야코비안 노름과 dL/dS RMS ---
    ax_grad.plot(
        dks,
        [row["softmax_jacobian_norm"] for row in scaled_rows],
        "-o",
        color=COLORS["scaled"],
        linewidth=1.9,
        markersize=5,
        label="softmax J 노름 (scaled)",
    )
    ax_grad.plot(
        dks,
        [row["softmax_jacobian_norm"] for row in unscaled_rows],
        "-s",
        color=COLORS["unscaled"],
        linewidth=1.9,
        markersize=5,
        label="softmax J 노름 (unscaled)",
    )
    ax_grad.plot(
        dks,
        [row["dS_rms_mean"] for row in scaled_rows],
        "--^",
        color=COLORS["scaled"],
        linewidth=1.4,
        markersize=5,
        label="dL/dS RMS (scaled)",
    )
    ax_grad.plot(
        dks,
        [row["dS_rms_mean"] for row in unscaled_rows],
        "--v",
        color=COLORS["unscaled"],
        linewidth=1.4,
        markersize=5,
        label="dL/dS RMS (unscaled)",
    )
    ax_grad.set_xscale("log", base=2)
    ax_grad.set_yscale("log")
    ax_grad.set_xticks(dks)
    ax_grad.set_xticklabels([str(d_k) for d_k in dks])
    ax_grad.set_xlabel("키 차원 d_k")
    ax_grad.set_ylabel("softmax를 지나는 기울기 크기 (log)")
    ax_grad.set_title("(c) unscaled는 softmax가 포화되어 기울기가 함께 사라진다", fontsize=10.5)
    ax_grad.grid(alpha=0.25, which="both")
    ax_grad.legend(loc="lower left", fontsize=7.8, framealpha=0.95)

    # --- (d) d_k=128 한 행의 어텐션 분포 ---
    example = scaling["example_rows"]["128"]
    keys = np.arange(len(example["scaled"]))
    width = 0.38
    bars_scaled = ax_example.bar(
        keys - width / 2,
        example["scaled"],
        width=width,
        color=COLORS["scaled"],
        label="scaled (1/√d_k)",
        zorder=3,
    )
    bars_unscaled = ax_example.bar(
        keys + width / 2,
        example["unscaled"],
        width=width,
        color=COLORS["unscaled"],
        label="unscaled (=1.0)",
        zorder=3,
    )
    for bars, color in ((bars_scaled, COLORS["scaled"]), (bars_unscaled, COLORS["unscaled"])):
        top = max(bar.get_height() for bar in bars)
        for bar in bars:
            if bar.get_height() == top:
                ax_example.annotate(
                    f"{top:.3f}",
                    xy=(bar.get_x() + bar.get_width() / 2, top),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    color=color,
                )
    ax_example.set_xticks(keys)
    ax_example.set_xticklabels([f"키 {k}" for k in keys], fontsize=8)
    ax_example.set_xlabel("키 위치 j (질의 행 하나)")
    ax_example.set_ylabel("어텐션 가중치")
    ax_example.set_ylim(0.0, 1.08)
    ax_example.set_title("(d) d_k=128 한 질의 행의 가중치 — unscaled는 거의 one-hot", fontsize=10.5)
    ax_example.grid(alpha=0.25, axis="y", zorder=0)
    ax_example.legend(loc="upper right", fontsize=8.3, framealpha=0.95)

    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# 그림 2: Multi-Head Attention
# ---------------------------------------------------------------------------
def plot_multihead(data: dict, path: str) -> str:
    lookup = data["lookup_experiment"]
    mask = data["mask_experiment"]
    problem = lookup["problem"]

    fig = plt.figure(figsize=(13.6, 10.4))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.05], hspace=0.42, wspace=0.26)
    ax_curve = fig.add_subplot(grid[0, 0])
    ax_bars = fig.add_subplot(grid[0, 1])
    head_grid = grid[1, 0].subgridspec(1, 2, wspace=0.32)
    ax_h0 = fig.add_subplot(head_grid[0, 0])
    ax_h1 = fig.add_subplot(head_grid[0, 1])
    ax_mask = fig.add_subplot(grid[1, 1])

    # --- (a) 이중 조회 과제 학습 곡선 ---
    for num_heads, color in ((1, COLORS["h1"]), (2, COLORS["h2"]), (4, COLORS["h4"])):
        row = _lookup_row(data, num_heads)
        steps = np.array(row["record_steps"])
        mean_curve = np.array(row["curve_test_mse_mean"])
        std_curve = np.array(row["curve_test_mse_std"])
        ax_curve.plot(
            steps,
            mean_curve,
            "-o",
            color=color,
            linewidth=1.9,
            markersize=4.2,
            label=f"h={num_heads} (d_k={row['d_k']}) 최종 {row['final_test_mse_mean']:.4g}",
        )
        lower = np.maximum(mean_curve - std_curve, 2e-5)
        upper = mean_curve + std_curve
        ax_curve.fill_between(steps, lower, upper, color=color, alpha=0.15, linewidth=0)
    ax_curve.axhline(problem["baseline_mse"], color="#555555", linestyle=":", linewidth=1.2)
    ax_curve.annotate(
        f"기준선(0 예측) {problem['baseline_mse']:.2f}",
        xy=(problem["steps"] * 0.99, problem["baseline_mse"]),
        xytext=(0, 6),
        textcoords="offset points",
        ha="right",
        va="bottom",
        fontsize=8,
        color="#444444",
    )
    ax_curve.set_yscale("log")
    ax_curve.set_ylim(2e-5, 3.0)
    ax_curve.set_xlim(-5, problem["steps"] + 5)
    ax_curve.set_xlabel("학습 스텝")
    ax_curve.set_ylabel("평가 MSE (log, 64 시퀀스 · 3시드 평균)")
    ax_curve.set_title("(a) 이중 조회 과제: 이전·다음 토큰 내용을 동시에 맞히기", fontsize=10.5)
    ax_curve.grid(alpha=0.25, which="both")
    ax_curve.legend(loc="lower left", fontsize=8.0, framealpha=0.95)

    # --- (b) 최종 평가 MSE 막대 ---
    head_list = [row["num_heads"] for row in lookup["rows"]]
    positions = np.arange(len(head_list))
    means = [row["final_test_mse_mean"] for row in lookup["rows"]]
    stds = [row["final_test_mse_std"] for row in lookup["rows"]]
    colors = [COLORS[f"h{h}"] for h in head_list]
    bars = ax_bars.bar(
        positions, means, yerr=stds, capsize=4, width=0.55, color=colors, zorder=3
    )
    for bar, value, h, row in zip(bars, means, head_list, lookup["rows"]):
        ax_bars.annotate(
            f"{value:.5f}\n(d_k={row['d_k']})",
            xy=(bar.get_x() + bar.get_width() / 2, value),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.2,
            color="#222222",
        )
    ax_bars.axhline(problem["baseline_mse"], color="#555555", linestyle=":", linewidth=1.1)
    ax_bars.set_yscale("log")
    ax_bars.set_ylim(5e-5, 4.0)
    ax_bars.set_xticks(positions)
    ax_bars.set_xticklabels([f"h={h}" for h in head_list])
    ax_bars.set_ylabel("최종 평가 MSE (log)")
    ax_bars.set_title("(b) head 2개면 1000배 이상 낮다 — 단일 head는 섞을 수밖에 없다", fontsize=10.5)
    ax_bars.grid(alpha=0.25, axis="y", zorder=0)

    # --- (c) 학습된 2-head 어텐션 가중치 ---
    summary = _lookup_row(data, 2)["head_summary_2heads"]
    weights = np.array(summary["mean_weights"])
    n = weights.shape[1]
    for ax_head, head_index, label in (
        (ax_h0, 0, "head 0"),
        (ax_h1, 1, "head 1"),
    ):
        matrix = weights[head_index]
        image = ax_head.imshow(matrix, cmap="Blues", vmin=0.0, vmax=1.0)
        for i in range(n):
            for j in range(n):
                value = matrix[i][j]
                ax_head.text(
                    j,
                    i,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    fontsize=8.6,
                    color="white" if value > 0.52 else "#222222",
                )
        ax_head.set_xticks(range(n))
        ax_head.set_yticks(range(n))
        ax_head.set_xticklabels([f"k{j}" for j in range(n)], fontsize=7.5)
        ax_head.set_yticklabels([f"i{j}" for j in range(n)], fontsize=7.5)
        ax_head.set_xlabel("키 위치 j", fontsize=8)
        ax_head.set_ylabel("질의 위치 i", fontsize=8)
        ax_head.set_title(
            f"{label}: prev {summary['prev_weight'][head_index]:.2f} / next {summary['next_weight'][head_index]:.2f}",
            fontsize=9.2,
        )

    # --- (d) causal 마스크 평균 가중치 ---
    causal_weights = np.array(mask["average_weights_causal"]).mean(axis=0)
    ax_mask.imshow(causal_weights, cmap="Blues", vmin=0.0, vmax=1.0)
    for i in range(causal_weights.shape[0]):
        for j in range(causal_weights.shape[1]):
            value = causal_weights[i][j]
            ax_mask.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=8.2,
                color="white" if value > 0.52 else ("#999999" if value == 0.0 else "#222222"),
            )
    seq_len = causal_weights.shape[0]
    ax_mask.set_xticks(range(seq_len))
    ax_mask.set_yticks(range(seq_len))
    ax_mask.set_xticklabels([f"k{j}" for j in range(seq_len)], fontsize=7.8)
    ax_mask.set_yticklabels([f"i{j}" for j in range(seq_len)], fontsize=7.8)
    ax_mask.set_xlabel("키 위치 j")
    ax_mask.set_ylabel("질의 위치 i")
    causal = mask["causal"]
    permutation = mask["permutation"]
    ax_mask.set_title("(d) causal 마스크 — 미래(위쪽 삼각형) 가중치는 정확히 0", fontsize=10.5)
    ax_mask.text(
        0.0,
        -0.26,
        f"미래 토큰 섭동 누수: 마스크 없음 {causal['leakage_no_mask_mean']:.4f} → causal {causal['leakage_causal_max']:.6f}\n"
        f"기울기 누수: 마스크 없음 {causal['grad_leakage_no_mask']:.4f} → causal {causal['grad_leakage_causal']:.6f}\n"
        f"순서 뒤섞기 출력 오차: 마스크 없음 {permutation['output_equivariance_error']:.2e} (등변) → 위치 인코딩 추가 {permutation['with_pe_permutation_error']:.3f}",
        transform=ax_mask.transAxes,
        fontsize=7.8,
        color="#333333",
        va="top",
        clip_on=False,
    )

    fig.subplots_adjust(left=0.07, right=0.97, top=0.95, bottom=0.20)
    pos_h0 = ax_h0.get_position()
    pos_h1 = ax_h1.get_position()
    fig.text(
        (pos_h0.x0 + pos_h1.x1) / 2,
        max(pos_h0.y1, pos_h1.y1) + 0.075,
        "(c) 학습된 2-head 어텐션 가중치 (평균) — 한 head는 이전, 다른 head는 다음 토큰",
        ha="center",
        va="bottom",
        fontsize=10.5,
    )
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def main() -> None:
    _set_korean_font()
    data = _load()
    os.makedirs(FIGURE_DIR, exist_ok=True)
    first = plot_scaling(data, os.path.join(FIGURE_DIR, "day05_scaled_dot_product.png"))
    second = plot_multihead(data, os.path.join(FIGURE_DIR, "day05_multihead_attention.png"))
    for path in (first, second):
        print(f"저장: {os.path.relpath(path, os.getcwd())}")


if __name__ == "__main__":
    main()
