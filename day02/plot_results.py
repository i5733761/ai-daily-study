"""Day 02 시각화 - 실험 결과(JSON)를 그림 두 장으로 그린다.

    figures/day02_trajectory.png  : 손실 등고선 위에 네 알고리즘의 수렴 궤적
    figures/day02_loss_curves.png : 스텝별 손실 감소 곡선(로그 스케일)

이 스크립트만 matplotlib(와 numpy)를 쓴다. 다른 파일은 표준 라이브러리만
사용하므로, 그림만 다시 그리고 싶을 때 설치하면 된다.

    python3 -m pip install matplotlib
    python3 day02/plot_results.py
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
RESULT_PATH = os.path.join(HERE, "results", "day02_results.json")
FIGURE_DIR = os.path.join(HERE, "figures")

COLORS = {
    "SGD": "#5a5a5a",
    "Momentum": "#1f6feb",
    "RMSProp": "#d1495b",
    "Adam": "#2a9d5c",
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


def plot_trajectories(data: dict, path: str) -> str:
    k = data["problem"]["curvature"]
    start = data["problem"]["start"]
    runs = data["runs"]

    xs = np.linspace(-0.4, 10.6, 661)
    ys = np.linspace(-2.4, 2.4, 481)
    X, Y = np.meshgrid(xs, ys)
    Z = 0.5 * (k[0] * X**2 + k[1] * Y**2)

    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    ax.contour(X, Y, Z, levels=[0.5, 2, 8, 32, 128], colors="#8aa1b8", linewidths=0.8, alpha=0.9, zorder=1)

    for run in runs:
        points = np.array(run["points"])
        color = COLORS.get(run["name"], "black")
        reached = run["steps_to_target"]
        label = f"{run['name']} (lr={run['config']['learning_rate']:g}"
        label += f", {reached}스텝)" if reached is not None else ", 목표 미달)"
        ax.plot(points[:, 0], points[:, 1], color=color, linewidth=1.5, zorder=3, label=label)
        ax.plot(points[-1, 0], points[-1, 1], marker="s", markersize=5, color=color, zorder=4)
        for i in (1, 20, 80):
            if i + 1 < len(points):
                ax.annotate(
                    "",
                    xy=(points[i + 1, 0], points[i + 1, 1]),
                    xytext=(points[i - 1, 0], points[i - 1, 1]),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=1.2, shrinkA=0, shrinkB=0),
                    zorder=4,
                )

    ax.plot(*start, "k*", markersize=14, zorder=5)
    ax.annotate(
        f"시작 ({start[0]:g}, {start[1]:g})",
        xy=start,
        xytext=(-52, 4),
        textcoords="offset points",
        fontsize=8,
        zorder=5,
    )
    ax.plot(0, 0, marker="+", color="black", markersize=12, markeredgewidth=1.6, zorder=5)
    ax.annotate("최적점 (0, 0)", xy=(0, 0), xytext=(6, -14), textcoords="offset points", fontsize=8, zorder=5)

    ax.set_xlim(xs[0], xs[-1])
    ax.set_ylim(ys[0], ys[-1])
    ax.set_xlabel("x  (곡률 1 → 기울기가 완만한 축)")
    ax.set_ylabel("y  (곡률 100 → 기울기가 급한 축)")
    ax.set_title(
        "비등방성 손실 곡면에서의 수렴 궤적 (500스텝)\n"
        r"$f(x,y)=\frac{1}{2}(x^{2}+100\,y^{2})$,  등고선 간격은 로그, 화살표는 진행 방향",
        fontsize=11,
    )
    ax.legend(loc="lower left", fontsize=8, framealpha=0.95)
    ax.grid(alpha=0.1)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def plot_loss_curves(data: dict, path: str) -> str:
    target = data["problem"]["target_loss"]
    fig, ax = plt.subplots(figsize=(8.4, 5.2))

    for run in data["runs"]:
        losses = [np.nan if v is None else v for v in run["losses"]]
        ax.semilogy(
            range(len(losses)),
            losses,
            color=COLORS.get(run["name"], "black"),
            linewidth=1.8,
            label=f"{run['name']} (lr={run['config']['learning_rate']:g})",
        )
        reached = run["steps_to_target"]
        if reached is not None:
            ax.plot(reached, target, "o", color=COLORS.get(run["name"], "black"), markersize=5)
            offset = -32 if run["name"] == "Adam" else -15
            ax.annotate(
                f"{run['name']} {reached}스텝",
                xy=(reached, target),
                xytext=(4, offset),
                textcoords="offset points",
                fontsize=7.5,
                color=COLORS.get(run["name"], "black"),
            )

    ax.axhline(target, color="#444444", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.text(
        0.012,
        target * 2.2,
        f"목표 손실 {target:.0e}",
        transform=ax.get_yaxis_transform(),
        ha="left",
        fontsize=8.5,
        color="#444444",
    )

    ax.set_xlabel("스텝(파라미터 갱신 횟수)")
    ax.set_ylabel("손실 (log scale)")
    start = data["problem"]["start"]
    steps = data["problem"]["steps"]
    ax.set_title(
        f"스텝별 손실 감소 비교 — 시작점 ({start[0]:g}, {start[1]:g}), {steps}스텝", fontsize=12
    )
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(alpha=0.25, which="both")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def main() -> None:
    _set_korean_font()
    data = _load()
    os.makedirs(FIGURE_DIR, exist_ok=True)
    first = plot_trajectories(data, os.path.join(FIGURE_DIR, "day02_trajectory.png"))
    second = plot_loss_curves(data, os.path.join(FIGURE_DIR, "day02_loss_curves.png"))
    for path in (first, second):
        print(f"저장: {os.path.relpath(path, os.getcwd())}")


if __name__ == "__main__":
    main()
