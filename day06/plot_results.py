"""Day 06 시각화 - 실험 결과(JSON)를 그림 두 장으로 그린다.

    figures/day06_residual_preln_postln.png
        (a) 잔차 연결 유무에 따른 입력 기울기 비율 ||dX||/||dOut|| vs 깊이
        (b) 잔차 스트림의 출력 RMS vs 깊이 (마지막 LayerNorm 끈 상태)
        (c) 초기화에서의 블록별 파라미터 기울기 프로필 (depth 16)
        (d) 이중 조회 과제 학습 곡선 (Pre-LN / Post-LN / warmup / 잔차 없음 / ReLU)

    figures/day06_ffn_activations.png
        (a) 활성화 함수(실선)와 미분(점선)
        (b) tanh 근사 GELU vs 정확한 GELU의 절대 오차
        (c) x ~ N(0,1)에서 활성값·기울기가 0이 되는 비율 (막대)
        (d) FFN 단독 회귀 학습 곡선 (ReLU / GELU / GELU_tanh / tanh)

이 스크립트만 matplotlib(와 numpy)를 쓴다. 다른 파일은 표준 라이브러리만
사용하므로, 그림만 다시 그리고 싶을 때 설치하면 된다.

    python3 -m pip install matplotlib
    python3 day06/plot_results.py
"""

from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

try:  # 활성화 함수 곡선은 구현 코드(transformer.py)를 그대로 불러 그린다
    import transformer as tr  # type: ignore[import-not-found]
except ImportError:  # 패키지로 import 될 때
    from . import transformer as tr  # type: ignore[no-redef]

RESULT_PATH = os.path.join(HERE, "results", "day06_results.json")
FIGURE_DIR = os.path.join(HERE, "figures")

COLORS = {
    "residual": "#1f6feb",
    "no_residual": "#d1495b",
    "pre": "#1f6feb",
    "post": "#d1495b",
    "relu": "#8c8c8c",
    "gelu": "#1f6feb",
    "gelu_tanh": "#e08b00",
    "tanh": "#2a9d5c",
    "pre_gelu_warmup": "#6fb3f2",
    "post_gelu_warmup": "#e08b00",
    "pre_gelu_no_residual": "#7e57c2",
    "pre_relu": "#2a9d5c",
}

TRAIN_STYLES = {
    "pre_gelu": ("-", "o", COLORS["pre"]),
    "post_gelu": ("-", "s", COLORS["post"]),
    "post_gelu_warmup": ("--", "^", COLORS["post_gelu_warmup"]),
    "pre_gelu_warmup": (":", "v", COLORS["pre_gelu_warmup"]),
    "pre_gelu_no_residual": ("-.", "D", COLORS["pre_gelu_no_residual"]),
    "pre_relu": ("-", "P", COLORS["pre_relu"]),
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


def _residual_row(data: dict, depth: int, residual: bool) -> dict:
    for row in data["residual_experiment"]["rows"]:
        if row["depth"] == depth and row["residual"] == residual:
            return row
    raise KeyError(f"잔차 실험 행을 찾을 수 없습니다: depth={depth}, residual={residual}")


def _norm_init_row(data: dict, depth: int, norm: str) -> dict:
    for row in data["norm_init_experiment"]["rows"]:
        if row["depth"] == depth and row["norm"] == norm:
            return row
    raise KeyError(f"초기화 기울기 행을 찾을 수 없습니다: depth={depth}, norm={norm}")


def _activation_stats_row(data: dict, activation: str) -> dict:
    for row in data["activation_stats"]["normal_stats"]:
        if row["activation"] == activation:
            return row
    raise KeyError(f"활성화 통계 행을 찾을 수 없습니다: {activation}")


def _ffn_layer_row(data: dict, activation: str) -> dict:
    for row in data["ffn_layer_stats"]["rows"]:
        if row["activation"] == activation:
            return row
    raise KeyError(f"FFN 층 통계 행을 찾을 수 없습니다: {activation}")


def _ffn_reg_row(data: dict, activation: str) -> dict:
    for row in data["ffn_regression_experiment"]["rows"]:
        if row["activation"] == activation:
            return row
    raise KeyError(f"FFN 회귀 행을 찾을 수 없습니다: {activation}")


# ---------------------------------------------------------------------------
# 그림 1: 잔차 연결과 Pre-LN vs Post-LN
# ---------------------------------------------------------------------------
def plot_residual_and_norm(data: dict, path: str) -> str:
    residual_rows = data["residual_experiment"]["rows"]
    depths = sorted({row["depth"] for row in residual_rows})

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 10.0))
    ax_a, ax_b = axes[0]
    ax_c, ax_d = axes[1]

    # --- (a) 잔차 유무 × 깊이: 입력 기울기 비율 ---
    for residual, color, marker, label in (
        (True, COLORS["residual"], "o", "잔차 있음"),
        (False, COLORS["no_residual"], "s", "잔차 없음"),
    ):
        medians = []
        for depth in depths:
            row = _residual_row(data, depth, residual)
            medians.append(row["grad_ratio_median"])
            # 시드별 값 (같은 시드의 입력을 두 경우에 그대로 쓴 값)
            ax_a.scatter(
                [depth] * len(row["grad_ratio_values"]),
                row["grad_ratio_values"],
                s=14,
                color=color,
                alpha=0.28,
                linewidths=0,
                zorder=2,
            )
        ax_a.plot(
            depths,
            medians,
            marker=marker,
            color=color,
            linewidth=2.0,
            markersize=6,
            label=f"{label} (중앙값)",
            zorder=4,
        )
    top_true = _residual_row(data, depths[-1], True)["grad_ratio_median"]
    top_false = _residual_row(data, depths[-1], False)["grad_ratio_median"]
    ax_a.annotate(
        f"{top_true:.2f}",
        xy=(depths[-1], top_true),
        xytext=(10, -4),
        textcoords="offset points",
        fontsize=8.5,
        color=COLORS["residual"],
        ha="left",
        va="center",
    )
    ax_a.annotate(
        f"{top_false:.2e}",
        xy=(depths[-1], top_false),
        xytext=(10, 2),
        textcoords="offset points",
        fontsize=8.5,
        color=COLORS["no_residual"],
        ha="left",
        va="center",
    )
    ax_a.axhline(1.0, color="#555555", linestyle=":", linewidth=1.1)
    ax_a.set_xscale("log", base=2)
    ax_a.set_yscale("log")
    ax_a.set_xticks(depths)
    ax_a.set_xticklabels([str(d) for d in depths])
    ax_a.set_xlim(depths[0] * 0.62, depths[-1] * 2.6)
    ax_a.set_xlabel("블록 깊이 (depth)")
    ax_a.set_ylabel("||dL/dX|| / ||dOut||  (log, 입력에 남는 기울기)")
    ax_a.set_title("(a) 잔차가 없으면 깊은 스택에서 기울기가 입력까지 사라진다", fontsize=10.5)
    ax_a.grid(alpha=0.25, which="both")
    ax_a.legend(loc="lower left", fontsize=8.2, framealpha=0.95)
    ax_a.text(
        0.98,
        0.60,
        "점: 시드 8개 각각\n선: 중앙값\nPre-LN · GELU · 마지막 LN 끔",
        transform=ax_a.transAxes,
        ha="right",
        va="top",
        fontsize=7.8,
        color="#333333",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": "#cccccc", "alpha": 0.9},
    )

    # --- (b) 잔차 스트림 출력 RMS ---
    for residual, color, marker, label in (
        (True, COLORS["residual"], "o", "잔차 있음"),
        (False, COLORS["no_residual"], "s", "잔차 없음"),
    ):
        mean_rms = [_residual_row(data, d, residual)["output_rms_mean"] for d in depths]
        std_rms = [_residual_row(data, d, residual)["output_rms_std"] for d in depths]
        ax_b.errorbar(
            depths,
            mean_rms,
            yerr=std_rms,
            marker=marker,
            color=color,
            linewidth=1.9,
            markersize=5.5,
            capsize=3,
            label=f"{label} (8시드 평균 ± 표준편차)",
        )
        ax_b.annotate(
            f"{mean_rms[-1]:.2f}",
            xy=(depths[-1], mean_rms[-1]),
            xytext=(8, 0),
            textcoords="offset points",
            fontsize=8.5,
            color=color,
            va="center",
        )
    ax_b.set_xscale("log", base=2)
    ax_b.set_xticks(depths)
    ax_b.set_xticklabels([str(d) for d in depths])
    ax_b.set_xlim(depths[0] * 0.75, depths[-1] * 1.6)
    ax_b.set_ylim(0.0, 7.0)
    ax_b.set_xlabel("블록 깊이 (depth)")
    ax_b.set_ylabel("마지막 블록 출력의 RMS (마지막 LN 끔)")
    ax_b.set_title("(b) 잔차 연결이 분산을 쌓는다 — 깊이 32에서 RMS 5.58", fontsize=10.5)
    ax_b.grid(alpha=0.25, which="both")
    ax_b.legend(loc="upper left", fontsize=7.9, framealpha=0.95)

    # --- (c) 초기화에서의 블록별 파라미터 기울기 프로필 (depth 16) ---
    profile_depth = 16
    block_index = np.arange(profile_depth)
    for norm, color, marker, label in (
        ("pre", COLORS["pre"], "o", "Pre-LN"),
        ("post", COLORS["post"], "s", "Post-LN"),
    ):
        row = _norm_init_row(data, profile_depth, norm)
        ax_c.errorbar(
            block_index,
            row["block_param_grad_profile_mean"],
            yerr=row["block_param_grad_profile_std"],
            marker=marker,
            color=color,
            linewidth=1.8,
            markersize=4.5,
            capsize=2.5,
            label=f"{norm}-LN (8시드 평균 ± 표준편차)",
        )
        ax_c.annotate(
            f"{row['block_param_grad_profile_mean'][-1]:.1f}",
            xy=(block_index[-1], row["block_param_grad_profile_mean"][-1]),
            xytext=(-8, 12),
            textcoords="offset points",
            fontsize=8.2,
            color=color,
            ha="right",
        )
    ax_c.set_xticks(block_index)
    ax_c.set_xticklabels([str(i) for i in block_index], fontsize=7.5)
    ax_c.set_ylim(-1.0, 62.0)
    ax_c.set_xlabel("블록 번호 (0 = 입력에 가장 가까운 아래 블록, 15 = 맨 위)")
    ax_c.set_ylabel("블록 파라미터 기울기의 L2 노름")
    ax_c.set_title("(c) 초기화 기울기 (depth 16): Post-LN은 맨 위 블록에 몰린다", fontsize=10.5)
    ax_c.grid(alpha=0.25)
    ax_c.legend(loc="upper center", fontsize=8.0, framealpha=0.95)
    pre16 = _norm_init_row(data, profile_depth, "pre")
    post16 = _norm_init_row(data, profile_depth, "post")
    ax_c.text(
        0.98,
        0.04,
        f"맨 위/맨 아래 블록 기울기 비율\n"
        f"Pre-LN  {pre16['top_bottom_ratio_mean']:.2f}   Post-LN  {post16['top_bottom_ratio_mean']:.2f}",
        transform=ax_c.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.9,
        color="#333333",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": "#cccccc", "alpha": 0.9},
    )

    # --- (d) 학습 곡선 ---
    training = data["norm_training_experiment"]
    problem = training["problem"]
    for row in training["rows"]:
        linestyle, marker, color = TRAIN_STYLES[row["name"]]
        steps = np.array(row["record_steps"])
        curve = np.array(row["curve_eval_mse_mean"])
        ax_d.plot(
            steps,
            curve,
            linestyle=linestyle,
            marker=marker,
            color=color,
            linewidth=1.8,
            markersize=4.2,
            label=f"{row['label']} → {row['final_eval_mse_mean']:.3f}",
        )
    ax_d.axhline(problem["baseline_mse"], color="#555555", linestyle=":", linewidth=1.2)
    ax_d.annotate(
        f"기준선(0 예측) {problem['baseline_mse']:.3f}",
        xy=(problem["steps"], problem["baseline_mse"]),
        xytext=(0, 6),
        textcoords="offset points",
        ha="right",
        va="bottom",
        fontsize=7.8,
        color="#444444",
    )
    ax_d.set_yscale("log")
    ax_d.set_ylim(0.18, 3.2)
    ax_d.set_xlim(-6, problem["steps"] + 8)
    ax_d.set_xlabel("학습 스텝")
    ax_d.set_ylabel("평가 MSE (log, 64 시퀀스 · 2시드 평균)")
    ax_d.set_title("(d) 학습 곡선 (depth 3, lr 0.05): Pre-LN은 warmup 없이 수렴", fontsize=10.5)
    ax_d.grid(alpha=0.25, which="both")
    ax_d.legend(loc="lower left", fontsize=7.6, framealpha=0.95)

    fig.tight_layout(pad=1.4, h_pad=2.6, w_pad=2.6)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# 그림 2: FFN 활성화 함수 (ReLU vs GELU)
# ---------------------------------------------------------------------------
def plot_ffn_activations(data: dict, path: str) -> str:
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.8))
    ax_a, ax_b = axes[0]
    ax_c, ax_d = axes[1]

    # --- (a) 활성화 함수(실선)와 미분(점선) ---
    xs = np.linspace(-4.0, 4.0, 801)
    for name, color, label in (
        ("relu", COLORS["relu"], "ReLU"),
        ("gelu", COLORS["gelu"], "GELU (erf)"),
        ("tanh", COLORS["tanh"], "tanh"),
    ):
        ys = [tr.activate(name, float(x)) for x in xs]
        gs = [tr.activation_grad(name, float(x)) for x in xs]
        ax_a.plot(xs, ys, color=color, linewidth=2.0, label=f"{label} f(x)")
        ax_a.plot(xs, gs, color=color, linewidth=1.3, linestyle="--", alpha=0.8, label=f"{label} f'(x)")
    ax_a.axhline(0.0, color="#555555", linewidth=0.9)
    ax_a.set_xlim(-4.0, 4.0)
    ax_a.set_ylim(-0.45, 4.0)
    ax_a.set_xlabel("x")
    ax_a.set_ylabel("f(x) (실선) · f'(x) (점선)")
    ax_a.set_title("(a) 활성화 함수와 미분 — ReLU는 꺾이고 GELU는 매끄럽다", fontsize=10.5)
    ax_a.grid(alpha=0.25)
    ax_a.legend(loc="upper left", fontsize=7.2, ncol=2, framealpha=0.95)
    ax_a.text(
        0.98,
        0.03,
        "GELU_tanh는 GELU(erf)와 거의 겹쳐 생략\nGELU f'(x) 최솟값 ≈ -0.129 (x ≈ -0.75)",
        transform=ax_a.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.6,
        color="#333333",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": "#cccccc", "alpha": 0.9},
    )

    # --- (b) tanh 근사 GELU의 오차 ---
    x_err = np.linspace(-6.0, 6.0, 2401)
    errors = np.array([abs(tr.gelu(float(x)) - tr.gelu_tanh(float(x))) for x in x_err])
    ax_b.plot(x_err, errors * 1e4, color=COLORS["gelu"], linewidth=1.9)
    ax_b.fill_between(x_err, 0.0, errors * 1e4, color=COLORS["gelu"], alpha=0.12, linewidth=0)
    err = data["activation_stats"]["gelu_approx_error"]
    peak_index = int(np.argmax(errors))
    ax_b.scatter([x_err[peak_index]], [errors[peak_index] * 1e4], color=COLORS["post"], zorder=4, s=28)
    ax_b.annotate(
        f"최대 {err['max_abs_diff']:.6f}\n(x = {err['x_at_max']:.2f})",
        xy=(x_err[peak_index], errors[peak_index] * 1e4),
        xytext=(18, -6),
        textcoords="offset points",
        fontsize=8.4,
        color=COLORS["post"],
    )
    ax_b.set_xlim(-6.0, 6.0)
    ax_b.set_ylim(0.0, 5.6)
    ax_b.set_xlabel("x")
    ax_b.set_ylabel("|GELU(x) − GELU_tanh(x)|  (× 1e-4)")
    ax_b.set_title("(b) tanh 근사 GELU의 오차 — 최대 4.7e-4, RMS 2.0e-4", fontsize=10.5)
    ax_b.grid(alpha=0.25)
    ax_b.text(
        0.02,
        0.95,
        f"RMS 오차 {err['rms_diff']:.6f} · 비교 구간 [{err['range'][0]:.0f}, {err['range'][1]:.0f}]",
        transform=ax_b.transAxes,
        va="top",
        fontsize=7.9,
        color="#333333",
    )

    # --- (c) 표준정규분포 입력에서 0이 되는 비율 ---
    activations = ["relu", "gelu", "gelu_tanh", "tanh"]
    categories = [
        ("활성값 = 0", "zero_output_fraction"),
        ("기울기 = 0", "zero_grad_fraction"),
        ("|기울기| < 0.01", "small_grad_fraction"),
        ("기울기 < 0", "negative_grad_fraction"),
    ]
    positions = np.arange(len(categories))
    bar_width = 0.19
    offsets = np.linspace(-1.5, 1.5, len(activations)) * bar_width
    for offset, activation in zip(offsets, activations):
        stats_row = _activation_stats_row(data, activation)
        values = [stats_row[key] for _, key in categories]
        bars = ax_c.bar(
            positions + offset,
            values,
            width=bar_width,
            color=COLORS[activation],
            label=activation,
            zorder=3,
        )
        for bar, value in zip(bars, values):
            if value >= 0.004:
                ax_c.annotate(
                    f"{value:.3f}",
                    xy=(bar.get_x() + bar.get_width() / 2, value),
                    xytext=(0, 2),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=6.4,
                    rotation=90,
                    color="#222222",
                )
    ax_c.set_xticks(positions)
    ax_c.set_xticklabels([label for label, _ in categories], fontsize=8.2)
    ax_c.set_ylim(0.0, 0.72)
    ax_c.set_ylabel("확률 (x ~ N(0,1) 적분)")
    ax_c.set_title("(c) ReLU는 신호 절반을 정확히 0으로 지우고, GELU는 0이 되는 곳이 없다", fontsize=10.5)
    ax_c.grid(alpha=0.25, axis="y", zorder=0)
    ax_c.legend(loc="upper right", fontsize=7.8, ncol=2, framealpha=0.95)
    relu_layer = _ffn_layer_row(data, "relu")
    gelu_layer = _ffn_layer_row(data, "gelu")
    ax_c.text(
        0.02,
        0.97,
        f"FFN 한 층(8→32→8)에서도 같은 비율\n"
        f"ReLU: 은닉 활성 {relu_layer['hidden_zero_fraction_mean']*100:.1f}% · 기울기 {relu_layer['grad_zero_fraction_mean']*100:.1f}%가 정확히 0\n"
        f"GELU: 활성 {gelu_layer['hidden_zero_fraction_mean']*100:.1f}% · 기울기 {gelu_layer['grad_zero_fraction_mean']*100:.1f}%",
        transform=ax_c.transAxes,
        va="top",
        fontsize=7.4,
        color="#333333",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": "#cccccc", "alpha": 0.9},
    )

    # --- (d) FFN 회귀 학습 곡선 ---
    regression = data["ffn_regression_experiment"]
    reg_problem = regression["problem"]
    for activation, marker in (("relu", "o"), ("gelu", "s"), ("gelu_tanh", "^"), ("tanh", "D")):
        row = _ffn_reg_row(data, activation)
        steps = np.array(row["record_steps"])
        curve = np.array(row["curve_eval_mse_mean"])
        std_curve = np.array(row["curve_eval_mse_std"])
        color = COLORS[activation]
        ax_d.plot(
            steps,
            curve,
            marker=marker,
            color=color,
            linewidth=1.8,
            markersize=4.0,
            label=f"{activation} → {row['final_eval_mse_mean']:.4f}",
        )
        lower = np.maximum(curve - std_curve, 1e-4)
        ax_d.fill_between(steps, lower, curve + std_curve, color=color, alpha=0.12, linewidth=0)
    ax_d.axhline(reg_problem["baseline_mse"], color="#555555", linestyle=":", linewidth=1.2)
    ax_d.annotate(
        f"기준선(목표 분산) {reg_problem['baseline_mse']:.3f}",
        xy=(reg_problem["steps"], reg_problem["baseline_mse"]),
        xytext=(0, 6),
        textcoords="offset points",
        ha="right",
        va="bottom",
        fontsize=7.8,
        color="#444444",
    )
    ax_d.set_yscale("log")
    ax_d.set_ylim(0.003, 2.5)
    ax_d.set_xlim(-6, reg_problem["steps"] + 8)
    ax_d.set_xlabel("학습 스텝")
    ax_d.set_ylabel("평가 MSE (log, 64 입력 · 3시드 평균)")
    ax_d.set_title("(d) FFN 단독 회귀 학습 (8→32→8): 활성화별 수렴", fontsize=10.5)
    ax_d.grid(alpha=0.25, which="both")
    ax_d.legend(loc="lower left", fontsize=7.8, framealpha=0.95)

    fig.tight_layout(pad=1.4, h_pad=2.8, w_pad=2.6)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def main() -> None:
    _set_korean_font()
    data = _load()
    os.makedirs(FIGURE_DIR, exist_ok=True)
    first = plot_residual_and_norm(data, os.path.join(FIGURE_DIR, "day06_residual_preln_postln.png"))
    second = plot_ffn_activations(data, os.path.join(FIGURE_DIR, "day06_ffn_activations.png"))
    for path in (first, second):
        print(f"저장: {os.path.relpath(path, os.getcwd())}")


if __name__ == "__main__":
    main()
