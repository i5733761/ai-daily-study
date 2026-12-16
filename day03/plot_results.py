"""Day 03 시각화 - 실험 결과(JSON)를 그림 두 장으로 그린다.

    figures/day03_lr_schedules.png  : (왼쪽) 네 스케줄의 학습률 모양
                                      (오른쪽) 잡음 있는 2차 함수에서의 손실 곡선
    figures/day03_adam_vs_adamw.png : (왼쪽) Adam+L2와 AdamW의 가중치 궤적
                                      (오른쪽) 좌표별 최종 상대 감소량 막대그래프

이 스크립트만 matplotlib(와 numpy)를 쓴다. 다른 파일은 표준 라이브러리만
사용하므로, 그림만 다시 그리고 싶을 때 설치하면 된다.

    python3 -m pip install matplotlib
    python3 day03/plot_results.py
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
RESULT_PATH = os.path.join(HERE, "results", "day03_results.json")
FIGURE_DIR = os.path.join(HERE, "figures")

COLORS = {
    "Constant": "#5a5a5a",
    "StepLR": "#d1495b",
    "Cosine": "#1f6feb",
    "WarmupCosine": "#2a9d5c",
    "Adam (wd=0)": "#9a9a9a",
    "Adam+L2": "#d1495b",
    "AdamW": "#1f6feb",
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


def plot_schedules(data: dict, path: str) -> str:
    exp = data["schedule_experiment"]
    prob = exp["problem"]
    runs = exp["runs"]

    fig, (ax_lr, ax_loss) = plt.subplots(1, 2, figsize=(12.6, 4.9))

    # --- 왼쪽: 학습률 스케줄 모양 ---
    for run in runs:
        lrs = run["lr_schedule"]
        steps = np.arange(1, len(lrs) + 1)
        ax_lr.plot(
            steps,
            lrs,
            color=COLORS.get(run["name"], "black"),
            linewidth=1.9,
            label=run["name"],
        )
    warmup = prob["warmup_steps"]
    ax_lr.axvline(warmup, color="#777777", linestyle=":", linewidth=1.1)
    ax_lr.annotate(
        f"warmup {warmup}스텝",
        xy=(warmup, prob["peak_learning_rate"] * 0.55),
        xytext=(warmup + 18, prob["peak_learning_rate"] * 0.62),
        fontsize=8,
        color="#555555",
        arrowprops=dict(arrowstyle="->", color="#777777", lw=0.9),
    )
    ax_lr.set_xlim(1, prob["steps"])
    ax_lr.set_ylim(-0.004, prob["peak_learning_rate"] * 1.12)
    ax_lr.set_xlabel("스텝(파라미터 갱신 횟수)")
    ax_lr.set_ylabel("학습률")
    ax_lr.set_title(
        f"학습률 스케줄 모양 — peak lr={prob['peak_learning_rate']:g}, {prob['steps']}스텝",
        fontsize=11,
    )
    ax_lr.grid(alpha=0.25)
    ax_lr.legend(loc="upper right", fontsize=8, framealpha=0.95)

    # --- 오른쪽: 잡음 있는 2차 함수에서의 손실 곡선 ---
    for run in runs:
        losses = [np.nan if v is None else v for v in run["losses"]]
        ax_loss.semilogy(
            range(len(losses)),
            losses,
            color=COLORS.get(run["name"], "black"),
            linewidth=1.25,
            label=f"{run['name']} (꼬리 평균 {run['tail_mean_loss']:.2e})",
        )
    start_step = prob["steps"] - prob["tail_window"] + 1
    ax_loss.axvspan(start_step, prob["steps"], color="#f0e4c2", alpha=0.45, lw=0)
    ax_loss.annotate(
        f"마지막 {prob['tail_window']}스텝\n(꼬리 평균 구간)",
        xy=(start_step + prob["tail_window"] * 0.45, 3.0e-4),
        ha="center",
        fontsize=8,
        color="#7a6528",
    )
    ax_loss.set_xlim(0, prob["steps"])
    ax_loss.set_xlabel("스텝(파라미터 갱신 횟수)")
    ax_loss.set_ylabel("손실 (log scale)")
    ax_loss.set_title(
        f"잡음 있는 기울기에서의 손실 — SGD, 시작점 ({prob['start'][0]:g}, {prob['start'][1]:g}), "
        f"잡음 σ={prob['noise_std']:g}",
        fontsize=11,
    )
    ax_loss.grid(alpha=0.25, which="both")
    ax_loss.legend(loc="lower left", fontsize=7.8, framealpha=0.95)

    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def plot_weight_decay(data: dict, path: str) -> str:
    exp = data["weight_decay_experiment"]
    prob = exp["problem"]
    runs = {r["name"]: r for r in exp["runs"]}
    w_opt = prob["l2_regularized_optimum"]

    fig, (ax_traj, ax_bar) = plt.subplots(1, 2, figsize=(12.6, 4.9))

    # --- 왼쪽: 가중치 궤적 (곡률 k=100인 w1, k=1인 w2) ---
    for name in ("Adam+L2", "AdamW"):
        points = np.array(runs[name]["points"])
        coords = np.arange(len(points))
        color = COLORS[name]
        ax_traj.plot(coords, points[:, 0], color=color, linestyle="-", linewidth=1.9, label=f"{name} — w1 (k=100)")
        ax_traj.plot(coords, points[:, 1], color=color, linestyle="--", linewidth=1.9, label=f"{name} — w2 (k=1)")
    for value, label in ((w_opt[0], "L2 최적 w1 = 0.9990"), (w_opt[1], "L2 최적 w2 = 0.9091")):
        ax_traj.axhline(value, color="#555555", linestyle=":", linewidth=1.15)
        ax_traj.annotate(
            label,
            xy=(prob["steps"], value),
            xytext=(-4, 5),
            textcoords="offset points",
            ha="right",
            fontsize=8,
            color="#444444",
        )
    ax_traj.set_xlim(0, prob["steps"])
    ax_traj.set_ylim(-0.02, 1.18)
    ax_traj.set_xlabel("스텝(파라미터 갱신 횟수)")
    ax_traj.set_ylabel("가중치 값")
    ax_traj.set_title(
        f"가중치 궤적 — lr={prob['learning_rate']:g}, wd={prob['weight_decay']:g}, {prob['steps']}스텝",
        fontsize=11,
    )
    ax_traj.grid(alpha=0.25)
    ax_traj.legend(loc="upper right", fontsize=7.6, framealpha=0.95, ncol=2)

    # --- 오른쪽: 좌표별 최종 상대 감소량 (중심 대비 %) ---
    methods = [r["name"] for r in exp["runs"]]
    coord_labels = ["w1  (곡률 k=100)", "w2  (곡률 k=1)"]
    x = np.arange(len(coord_labels))
    width = 0.26
    for idx, name in enumerate(methods):
        shrink = [v * 100 for v in runs[name]["relative_shrink"]]
        offset = (idx - (len(methods) - 1) / 2) * width
        bars = ax_bar.bar(
            x + offset,
            shrink,
            width=width,
            color=COLORS.get(name, "black"),
            label=name,
            zorder=3,
        )
        for bar, value in zip(bars, shrink):
            ax_bar.annotate(
                f"{value:.3f}%",
                xy=(bar.get_x() + bar.get_width() / 2, value),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.8,
                color="#333333",
            )
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(coord_labels, fontsize=9)
    ax_bar.set_ylim(0, 10.8)
    ax_bar.set_ylabel("상대 감소량 (중심 대비, %)")
    ax_bar.set_title(
        f"최종 상대 감소량 (중심 − w) / 중심, {prob['steps']}스텝 — Adam+L2는 좌표마다 크게 다름",
        fontsize=10.5,
    )
    ax_bar.grid(alpha=0.25, axis="y", zorder=0)
    ax_bar.legend(loc="upper right", fontsize=8, framealpha=0.95)

    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def main() -> None:
    _set_korean_font()
    data = _load()
    os.makedirs(FIGURE_DIR, exist_ok=True)
    first = plot_schedules(data, os.path.join(FIGURE_DIR, "day03_lr_schedules.png"))
    second = plot_weight_decay(data, os.path.join(FIGURE_DIR, "day03_adam_vs_adamw.png"))
    for path in (first, second):
        print(f"저장: {os.path.relpath(path, os.getcwd())}")


if __name__ == "__main__":
    main()
