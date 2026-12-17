"""Day 04 시각화 - 실험 결과(JSON)를 그림 두 장으로 그린다.

    figures/day04_norm_batchnorm_vs_layernorm.png
        (a) 피처별 스케일 불균형에서 세 방법의 추론 손실 곡선
        (b) 세 가지 스케일 설정의 최종 추론 손실
        (c) 배치 크기에 따른 추론 손실 (BatchNorm vs LayerNorm)
        (d) BatchNorm의 학습/추론 예측 격차와 배치 평균의 흔들림

    figures/day04_inverted_dropout.png
        (a) p에 따른 학습/평가 손실과 과적합 격차
        (b) 기댓값 보존: Inverted는 평균 비율 1, Classic은 1-p

이 스크립트만 matplotlib(와 numpy)를 쓴다. 다른 파일은 표준 라이브러리만
사용하므로, 그림만 다시 그리고 싶을 때 설치하면 된다.

    python3 -m pip install matplotlib
    python3 day04/plot_results.py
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
RESULT_PATH = os.path.join(HERE, "results", "day04_results.json")
FIGURE_DIR = os.path.join(HERE, "figures")

COLORS = {
    "NoNorm": "#8c8c8c",
    "BatchNorm": "#1f6feb",
    "LayerNorm": "#d1495b",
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


def _setting(data: dict, key: str) -> dict:
    for setting in data["norm_experiment"]["settings"]:
        if setting["key"] == key:
            return setting
    raise KeyError(f"설정을 찾을 수 없습니다: {key}")


def _batch_rows(data: dict, name: str) -> list[dict]:
    return [row for row in data["batch_size_experiment"]["rows"] if row["name"] == name]


# ---------------------------------------------------------------------------
# 그림 1: BatchNorm vs LayerNorm
# ---------------------------------------------------------------------------
def plot_norm(data: dict, path: str) -> str:
    norm_exp = data["norm_experiment"]

    fig, axes = plt.subplots(2, 2, figsize=(13.4, 9.4))
    ax_curve, ax_bars = axes[0]
    ax_batch, ax_noise = axes[1]

    # --- (a) 피처별 불균형에서의 추론 손실 곡선 ---
    feature = _setting(data, "feature")
    for method in feature["methods"]:
        steps = np.array(method["record_steps"])
        losses = np.array(method["curve_test_loss"])
        ax_curve.semilogy(
            steps,
            losses,
            color=COLORS.get(method["name"], "black"),
            linewidth=1.9,
            marker="o",
            markersize=3.2,
            label=f"{method['name']} (최종 {method['test_loss_mean']:.3f})",
        )
    ax_curve.axhline(
        feature["noise_floor"], color="#7a6528", linestyle=":", linewidth=1.2
    )
    ax_curve.annotate(
        f"잡음 바닥 σ²={feature['noise_floor']:g}",
        xy=(norm_exp["problem"]["steps"] * 0.52, feature["noise_floor"]),
        xytext=(0, 5),
        textcoords="offset points",
        fontsize=8,
        color="#7a6528",
    )
    ax_curve.set_xlim(0, norm_exp["problem"]["steps"])
    ax_curve.set_xlabel("스텝(파라미터 갱신 횟수)")
    ax_curve.set_ylabel("추론 모드 손실 (log scale)")
    ax_curve.set_title(
        "(a) 피처별 스케일 불균형(앞 3개 ×10)에서의 수렴 — 3시드 평균", fontsize=10.5
    )
    ax_curve.grid(alpha=0.25, which="both")
    ax_curve.legend(loc="lower left", fontsize=8, framealpha=0.95)

    # --- (b) 세 스케일 설정의 최종 추론 손실 ---
    settings = norm_exp["settings"]
    methods = [m["name"] for m in settings[0]["methods"]]
    x = np.arange(len(settings))
    width = 0.26
    for idx, name in enumerate(methods):
        values = []
        for setting in settings:
            method = next(m for m in setting["methods"] if m["name"] == name)
            values.append(method["test_loss_mean"])
        offset = (idx - (len(methods) - 1) / 2) * width
        bars = ax_bars.bar(
            x + offset, values, width=width, color=COLORS[name], label=name, zorder=3
        )
        for bar, value in zip(bars, values):
            ax_bars.annotate(
                f"{value:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, value),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.4,
                color="#333333",
            )
    ax_bars.axhline(settings[0]["noise_floor"], color="#7a6528", linestyle=":", linewidth=1.1)
    ax_bars.set_xticks(x)
    ax_bars.set_xticklabels([s["label"] for s in settings], fontsize=8.4)
    ax_bars.set_ylim(0, 1.18)
    ax_bars.set_ylabel("최종 추론 모드 손실")
    ax_bars.set_title(
        "(b) 스케일 설정별 최종 손실 — 특징별은 BatchNorm, 샘플별은 LayerNorm이 우세",
        fontsize=10.5,
    )
    ax_bars.grid(alpha=0.25, axis="y", zorder=0)
    ax_bars.legend(loc="upper left", fontsize=8, framealpha=0.95)

    # --- (c) 배치 크기에 따른 추론 손실 ---
    batch_exp = data["batch_size_experiment"]
    sizes = sorted({row["batch_size"] for row in batch_exp["rows"]})
    positions = np.arange(len(sizes))
    for name, style in (("BatchNorm", "-o"), ("LayerNorm", "--s")):
        rows = _batch_rows(data, name)
        values = [row["test_loss"] for row in rows]
        ax_batch.plot(
            positions,
            values,
            style,
            color=COLORS[name],
            linewidth=1.9,
            markersize=5,
            label=name,
        )
    ax_batch.axhline(batch_exp["problem"]["baseline_variance"], color="#555555", linestyle=":", linewidth=1.1)
    ax_batch.annotate(
        f"기준선(목표값 분산) {batch_exp['problem']['baseline_variance']:.2f}",
        xy=(0.985, batch_exp["problem"]["baseline_variance"]),
        xycoords=ax_batch.get_yaxis_transform(),
        xytext=(0, 7),
        textcoords="offset points",
        ha="right",
        va="bottom",
        fontsize=8,
        color="#444444",
    )
    ax_batch.annotate(
        "배치 1: 배치 분산 0 →\n정규화가 정보를 지움",
        xy=(0.06, _batch_rows(data, "BatchNorm")[0]["test_loss"]),
        xytext=(46, -46),
        textcoords="offset points",
        fontsize=8,
        color=COLORS["BatchNorm"],
        arrowprops=dict(arrowstyle="->", color=COLORS["BatchNorm"], lw=1.0),
    )
    ax_batch.set_xticks(positions)
    ax_batch.set_xticklabels([str(size) for size in sizes])
    ax_batch.set_xlabel("배치 크기 B")
    ax_batch.set_ylabel("최종 추론 모드 손실")
    ax_batch.set_title(
        f"(c) 배치 크기 — {batch_exp['problem']['steps']}스텝 고정, 균일 스케일 데이터",
        fontsize=10.5,
    )
    ax_batch.grid(alpha=0.25)
    ax_batch.legend(loc="center right", fontsize=8.5, framealpha=0.95)

    # --- (d) BatchNorm의 모드 격차와 배치 평균 흔들림 ---
    bn_rows = _batch_rows(data, "BatchNorm")
    gaps = [row["prediction_gap"] for row in bn_rows]
    measured = [row["batch_mean_noise"] for row in bn_rows]
    theory = [row["batch_mean_noise_theory"] for row in bn_rows]
    ax_noise.plot(
        positions,
        gaps,
        "-o",
        color="#d1495b",
        linewidth=1.9,
        markersize=5,
        label="학습/추론 예측 격차 (BatchNorm)",
    )
    ax_noise.plot(
        positions,
        measured,
        "--^",
        color="#1f6feb",
        linewidth=1.5,
        markersize=5,
        label="배치 평균 흔들림 (측정)",
    )
    ax_noise.plot(
        positions,
        theory,
        ":",
        color="#1f6feb",
        linewidth=1.4,
        label="이론 σ/√B",
    )
    ax_noise.set_xticks(positions)
    ax_noise.set_xticklabels([str(size) for size in sizes])
    ax_noise.set_xlabel("배치 크기 B")
    ax_noise.set_ylabel("예측 격차 / 배치 평균 흔들림")
    ax_noise.set_title(
        "(d) 배치가 작을수록 커지는 학습/추론 격차와 배치 통계 잡음", fontsize=10.5
    )
    ax_noise.grid(alpha=0.25)
    ax_noise.legend(loc="upper right", fontsize=8, framealpha=0.95)

    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# 그림 2: Inverted Dropout
# ---------------------------------------------------------------------------
def plot_dropout(data: dict, path: str) -> str:
    dropout_exp = data["dropout_experiment"]
    overfit = dropout_exp["overfit"]
    expectation = dropout_exp["expectation"]

    fig, (ax_loss, ax_expect) = plt.subplots(1, 2, figsize=(13.0, 5.0))

    # --- (a) p에 따른 학습/평가 손실 ---
    p_values = [row["p"] for row in overfit["rows"]]
    train_losses = [row["train_loss"] for row in overfit["rows"]]
    test_losses = [row["test_loss"] for row in overfit["rows"]]
    ax_loss.fill_between(
        p_values,
        train_losses,
        test_losses,
        color="#f0e4c2",
        alpha=0.55,
        lw=0,
        label="과적합 격차(test - train)",
    )
    ax_loss.plot(
        p_values, test_losses, "-o", color="#d1495b", linewidth=2.0, markersize=5.5, label="평가 손실(test)"
    )
    ax_loss.plot(
        p_values, train_losses, "-s", color="#1f6feb", linewidth=2.0, markersize=5.0, label="학습 손실(train)"
    )
    for row in overfit["rows"]:
        ax_loss.annotate(
            f"격차 {row['gap']:.2f}",
            xy=(row["p"], (row["train_loss"] + row["test_loss"]) / 2),
            xytext=(9, 0),
            textcoords="offset points",
            fontsize=7.8,
            color="#7a6528",
            va="center",
        )
    ax_loss.set_xlabel("드롭아웃 확률 p (학습 시)")
    ax_loss.set_ylabel("평균제곱오차 (추론 모드)")
    ax_loss.set_title(
        f"(a) 작은 학습셋({overfit['problem']['train_size']}개)에서의 과적합 — p가 커질수록 격차 축소",
        fontsize=10.5,
    )
    ax_loss.set_xlim(-0.04, 0.82)
    ax_loss.set_ylim(0, max(test_losses) * 1.12)
    ax_loss.grid(alpha=0.25)
    ax_loss.legend(loc="upper right", fontsize=8.5, framealpha=0.95)

    # --- (b) 기댓값 보존 ---
    rows = expectation["rows"]
    p_list = sorted({row["p"] for row in rows})
    for label, color, marker in (("Inverted", "#1f6feb", "o"), ("Classic", "#d1495b", "s")):
        selected = sorted([row for row in rows if row["label"] == label], key=lambda r: r["p"])
        ax_expect.plot(
            [row["p"] for row in selected],
            [row["mean_ratio"] for row in selected],
            linestyle="none",
            marker=marker,
            markersize=8,
            color=color,
            label=f"{label} 학습 출력 평균 / 입력 (측정)",
        )
    p_line = np.linspace(min(p_list), max(p_list), 100)
    ax_expect.plot(p_line, np.ones_like(p_line), color="#1f6feb", linestyle="--", linewidth=1.4, label="Inverted 이론: 1")
    ax_expect.plot(p_line, 1.0 - p_line, color="#d1495b", linestyle="--", linewidth=1.4, label="Classic 이론: 1-p")
    ax_expect.set_xlabel("드롭아웃 확률 p")
    ax_expect.set_ylabel("학습 모드 출력의 평균 / 입력")
    ax_expect.set_title(
        f"(b) 기댓값 보존 — {expectation['trials']:,}회 통과, 입력 6개 특징 평균", fontsize=10.5
    )
    ax_expect.set_ylim(0.05, 1.18)
    ax_expect.grid(alpha=0.25)
    ax_expect.legend(loc="lower left", fontsize=8, framealpha=0.95)

    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def main() -> None:
    _set_korean_font()
    data = _load()
    os.makedirs(FIGURE_DIR, exist_ok=True)
    first = plot_norm(data, os.path.join(FIGURE_DIR, "day04_norm_batchnorm_vs_layernorm.png"))
    second = plot_dropout(data, os.path.join(FIGURE_DIR, "day04_inverted_dropout.png"))
    for path in (first, second):
        print(f"저장: {os.path.relpath(path, os.getcwd())}")


if __name__ == "__main__":
    main()
