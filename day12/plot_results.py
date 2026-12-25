"""Day 12 시각화 - 실험 결과(JSON)를 그림 두 장으로 그린다.

    figures/day12_rejection_sampling.png
        (a) 예시 쌍의 target p 와 draft q (수락 질량 min(p,q), a = 1 - TV)
        (b) 수락 질량 + 거절 후 보정 (1-a)·residual = 정확히 p (분해 막대)
        (c) draft 잡음 σ ↑ 에 따른 수락률 a (min~max 띠, Pinsker 하한, KL)
        (d) 200,000 몬테카를로: 출력 분포 ≈ p vs "수락된 토큰만 모은 분포" ≠ p

    figures/day12_specdec_speedup.png
        (a) 반복당 기대 토큰 E[N] vs 수락률 a (γ별 이론 곡선 + MiniGPT 측정 점)
        (b) 지연 모델 속도비 speedup = E[N]/(1 + γ·r) — γ 곡선과 측정 점, draft 비교
        (c) γ 격자: 반복당 토큰 E[N]과 target 스텝/토큰(기준선 1.0)
        (d) draft 선택 (γ=4): 증류한 작은 draft / 학습 전 무작위 / target 그대로

이 스크립트만 matplotlib(와 numpy)를 쓴다. 다른 파일은 표준 라이브러리만 사용한다.

    python3 -m pip install matplotlib
    python3 day12/plot_results.py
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
RESULT_PATH = os.path.join(HERE, "results", "day12_results.json")
FIGURE_DIR = os.path.join(HERE, "figures")

COLORS = {
    "p": "#1f6feb",
    "q": "#e08b00",
    "accept": "#2a9d5c",
    "residual": "#7e57c2",
    "emp": "#0f8b8d",
    "accepted_only": "#d1495b",
    "gray": "#666666",
    "light": "#b8c4d6",
    "grid": "#cccccc",
    "gamma": ("#1f6feb", "#2a9d5c", "#e08b00", "#d1495b"),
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
    ax.set_title(title, fontsize=12.2, pad=8)
    ax.grid(alpha=0.25, linestyle="--", linewidth=0.7)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------------------
# 그림 1: 거절 샘플링의 무손실성
# ---------------------------------------------------------------------------
def plot_rejection_sampling(data: dict, path: str) -> str:
    rej = data["rejection_experiment"]
    example = rej["example"]
    mc = rej["monte_carlo"]
    p = np.array(example["p"])
    q = np.array(example["q"])
    accepted_mass = np.array(example["min_p_q"])
    correction = np.array(example["exact_output_distribution"]) - accepted_mass
    vocab = np.arange(len(p))

    fig, axes = plt.subplots(2, 2, figsize=(16.0, 11.6))

    # (a) p vs q
    ax = axes[0][0]
    width = 0.38
    ax.bar(vocab - width / 2, p, width, color=COLORS["p"], label="target  p")
    ax.bar(vocab + width / 2, q, width, color=COLORS["q"], label="draft  q")
    for i in vocab:
        ax.plot([i - width / 2 - 0.2, i + width / 2 + 0.2], [accepted_mass[i], accepted_mass[i]],
                color=COLORS["accept"], linewidth=2.2, linestyle="--")
    ax.plot([], [], color=COLORS["accept"], linewidth=2.2, linestyle="--", label="min(p, q) 수락 질량")
    ax.set_xticks(vocab)
    ax.set_xlabel("토큰")
    ax.set_ylabel("확률")
    ax.text(
        0.97, 0.95,
        f"a = Σ min(p,q) = {example['acceptance_probability']:.4f}\n"
        f"TV(p,q) = {example['total_variation']:.4f}\n"
        f"a = 1 − TV (오차 1.1e-16)",
        transform=ax.transAxes, ha="right", va="top", fontsize=8.6,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#999999", alpha=0.95),
    )
    _style(ax, "(a) target p vs draft q — 수락 질량은 토큰별 min(p, q)")
    ax.legend(fontsize=8.0, loc="upper right", frameon=True, bbox_to_anchor=(0.97, 0.72))

    # (b) 분해: 수락 질량 + 거절 보정 = p
    ax = axes[0][1]
    ax.bar(vocab, accepted_mass, 0.62, color=COLORS["accept"], label="수락 질량  min(p, q)")
    ax.bar(vocab, correction, 0.62, bottom=accepted_mass, color=COLORS["residual"],
           label="거절 후 보정  (1−a)·residual")
    ax.plot(vocab, p, "o", markersize=7.0, markerfacecolor="white", markeredgecolor="black",
            markeredgewidth=1.6, label="target  p", zorder=5)
    ax.set_xticks(vocab)
    ax.set_xlabel("토큰")
    ax.set_ylabel("확률")
    total_correction = float(correction.sum())
    ax.text(
        0.97, 0.95,
        f"보정 질량 1−a = {1 - example['acceptance_probability']:.4f}\n"
        f"Σ(수락+보정) = p  (최대 오차 {example['exact_output_max_abs_error_vs_p']:.1e})\n"
        f"보정은 residual = normalize(max(0, p−q))에서",
        transform=ax.transAxes, ha="right", va="top", fontsize=8.4,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#999999", alpha=0.95),
    )
    _style(ax, "(b) 수락 질량 + 거절 보정 (1−a)·residual = 정확히 p")
    ax.legend(fontsize=8.0, loc="upper right", frameon=True, bbox_to_anchor=(0.97, 0.68))

    # (c) 잡음 σ 스윕: 수락률 vs Pinsker 하한, KL
    ax = axes[1][0]
    rows = data["acceptance_experiment"]["sigma_rows"]
    sigmas = np.array([row["sigma"] for row in rows])
    acc_mean = np.array([row["acceptance_mean"] for row in rows])
    acc_min = np.array([row["acceptance_min"] for row in rows])
    acc_max = np.array([row["acceptance_max"] for row in rows])
    pinsker = np.array([row["pinsker_lower_bound_mean"] for row in rows])
    kl = np.array([row["kl_mean"] for row in rows])
    ax.fill_between(sigmas, acc_min, acc_max, color=COLORS["p"], alpha=0.13, label="수락률 min~max (40쌍)")
    ax.plot(sigmas, acc_mean, "-o", color=COLORS["p"], markersize=5.4, linewidth=2.0, label="평균 수락률  a = 1 − TV")
    ax.plot(sigmas, pinsker, "--^", color=COLORS["q"], markersize=5.0, linewidth=1.8,
            label="Pinsker 하한  1 − √(KL/2)")
    ax.set_xlabel("draft logits 잡음  σ  (target logits + σ·N(0,1))")
    ax.set_ylabel("수락률  a")
    ax.set_ylim(0.0, 1.05)
    ax2 = ax.twinx()
    ax2.plot(sigmas, kl, ":s", color=COLORS["gray"], markersize=4.2, linewidth=1.5, label="KL(p‖q) (오른쪽)")
    ax2.set_ylabel("KL(p‖q)  (nats)", color=COLORS["gray"])
    ax2.tick_params(axis="y", colors=COLORS["gray"])
    ax2.set_ylim(0.0, max(kl) * 1.15)
    ax2.grid(False)
    ax.text(
        0.03, 0.30,
        "a = 1 − TV  항등식 최대 오차 1.1e-16\nσ=1.0: a=0.65, σ=3.0: a=0.30",
        transform=ax.transAxes, ha="left", va="bottom", fontsize=8.3,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#999999", alpha=0.95),
    )
    _style(ax, "(c) draft 잡음 σ ↑ → 수락률 ↓ (Pinsker 하한과 KL)")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.8, loc="upper right", frameon=True)

    # (d) 몬테카를로: 출력 vs 수락만 모은 분포
    ax = axes[1][1]
    emp = np.array(mc["empirical_output"])
    acc_only = np.array(mc["empirical_accepted_only"])
    width = 0.27
    ax.bar(vocab - width, p, width, color=COLORS["p"], label="target  p")
    ax.bar(vocab, emp, width, color=COLORS["emp"], label=f"출력 분포 ({mc['samples']:,}회)")
    ax.bar(vocab + width, acc_only, width, color=COLORS["accepted_only"],
           label="수락된 토큰만 모은 분포")
    ax.set_xticks(vocab)
    ax.set_xlabel("토큰")
    ax.set_ylabel("확률")
    ax.text(
        0.97, 0.95,
        f"수락률: 측정 {mc['empirical_acceptance']:.4f} / 이론 {mc['theory_acceptance']:.4f}\n"
        f"TV(출력, p) = {mc['tv_output_vs_p']:.4f}\n"
        f"TV(수락만, p) = {mc['tv_accepted_only_vs_p']:.4f}",
        transform=ax.transAxes, ha="right", va="top", fontsize=8.6,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#999999", alpha=0.95),
    )
    _style(ax, "(d) 출력 분포는 p와 같고, 수락된 토큰만 모으면 p가 아니다")
    ax.legend(fontsize=8.0, loc="upper right", frameon=True, bbox_to_anchor=(0.97, 0.70))

    fig.tight_layout(pad=1.4, h_pad=2.9, w_pad=2.6)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# 그림 2: 속도 모델과 MiniGPT 측정
# ---------------------------------------------------------------------------
def plot_specdec_speedup(data: dict, path: str) -> str:
    spec = data["specdec_experiment"]
    acc = data["acceptance_experiment"]
    gamma_rows = spec["gamma_sweep"]
    r_measured = spec["timing"]["draft_cost_ratio_r"]

    fig, axes = plt.subplots(2, 2, figsize=(16.0, 11.6))

    # (a) E[N] vs a: 이론 곡선 + 측정 점
    ax = axes[0][0]
    a_grid = np.linspace(0.005, 0.995, 200)
    for color, gamma in zip(COLORS["gamma"], (1, 2, 4, 8)):
        en = (1.0 - a_grid ** (gamma + 1)) / (1.0 - a_grid)
        ax.plot(a_grid, en, color=color, linewidth=1.9, label=f"γ = {gamma}  이론")
    for color, row in zip(COLORS["gamma"], gamma_rows):
        if row["gamma"] in (1, 2, 4, 8):
            ax.plot(row["acceptance_rate"], row["tokens_per_iteration"], "o", color=color,
                    markersize=8.0, markeredgecolor="black", markeredgewidth=0.9, zorder=5)
            offset = (8, -22) if row["gamma"] == 1 else (6, 8)
            ax.annotate(
                f"γ={row['gamma']} 측정\n({row['acceptance_rate']:.2f}, {row['tokens_per_iteration']:.2f})",
                xy=(row["acceptance_rate"], row["tokens_per_iteration"]),
                xytext=offset, textcoords="offset points", fontsize=7.6, color="#333333",
            )
    ax.set_xlabel("수락률  a")
    ax.set_ylabel("반복당 기대 토큰 수  E[N] = Σ a^i  (i = 0..γ)")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.8, max(row["gamma"] + 1 for row in gamma_rows) + 0.8)
    ax.text(
        0.03, 0.96,
        "측정 점(검은 테두리)이 같은 a의 곡선보다 위:\n자리별 수락률이 균일하지 않아(첫 자리 ↑)\n"
        "평균 a만 넣은 공식은 E[N]을 낮게 본다",
        transform=ax.transAxes, ha="left", va="top", fontsize=8.2,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#999999", alpha=0.95),
    )
    _style(ax, "(a) 반복당 기대 토큰 E[N] vs 수락률 a — 이론 곡선과 MiniGPT 측정")
    ax.legend(fontsize=8.0, loc="upper left", frameon=True, bbox_to_anchor=(0.01, 0.79))

    # (b) speedup vs γ: a=0.8 곡선 + 측정 점 + draft 비교
    ax = axes[0][1]
    gammas = np.array(sorted(set(acc["curves"][0]["gammas"])))
    for r, color in zip((0.1, 0.3, 1.0), (COLORS["p"], COLORS["accept"], COLORS["gray"])):
        curve = next(c for c in acc["curves"] if c["accept_prob"] == 0.8 and c["draft_cost_ratio"] == r)
        ax.plot(gammas, curve["speedup"], color=color, linewidth=2.0,
                label=f"a=0.8, r={r}  이론")
    ax.plot([row["gamma"] for row in gamma_rows], [row["speedup_latency_model"] for row in gamma_rows],
            "o-", color=COLORS["residual"], markersize=7.2, linewidth=1.6,
            markeredgecolor="black", markeredgewidth=0.9, label="측정 (증류 draft, 각 γ의 측정값)")
    by_name = {row["name"]: row for row in spec["draft_comparison"]}
    ax.plot(by_name["target_as_draft"]["gamma"], by_name["target_as_draft"]["speedup_latency_model"], "D",
            color=COLORS["accepted_only"], markersize=8.5, markeredgecolor="black", markeredgewidth=0.9)
    ax.annotate("target을 그대로 draft로\n(a=1.00, r=1.00 → 1.00×)",
                xy=(by_name["target_as_draft"]["gamma"], by_name["target_as_draft"]["speedup_latency_model"]),
                xytext=(-10, 12), textcoords="offset points", fontsize=7.6, ha="right", color="#333333")
    ax.plot(by_name["untrained_small"]["gamma"], by_name["untrained_small"]["speedup_latency_model"], "s",
            color=COLORS["q"], markersize=8.0, markeredgecolor="black", markeredgewidth=0.9)
    ax.annotate("학습 전 무작위 draft\n(a=0.03 → 0.48×)",
                xy=(by_name["untrained_small"]["gamma"], by_name["untrained_small"]["speedup_latency_model"]),
                xytext=(-8, -28), textcoords="offset points", fontsize=7.6, ha="right", color="#333333")
    ax.axhline(1.0, color="#444444", linestyle=":", linewidth=1.2)
    ax.text(0.02, 1.02, "1.0× (이득 없음)", transform=ax.get_yaxis_transform(),
            fontsize=7.8, color="#444444", va="bottom")
    ax.set_xlabel("초안 개수  γ")
    ax.set_ylabel("지연 모델 속도비  E[N] / (1 + γ·r)")
    ax.set_xticks(gammas)
    ax.set_ylim(0.3, 3.4)
    best = spec["best_gamma_from_measured"]
    ax.text(
        0.98, 0.95,
        f"측정 r = {r_measured:.3f} (draft {spec['timing']['draft_step_ms_median']:.3f} ms /\n"
        f"target {spec['timing']['target_step_ms_median']:.3f} ms)\n"
        f"최고: γ={best['gamma']} → {best['speedup_latency_model']:.2f}×",
        transform=ax.transAxes, ha="right", va="top", fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#999999", alpha=0.95),
    )
    _style(ax, "(b) 지연 모델 speedup = E[N]/(1+γ·r) — γ 곡선, 측정 점, draft 비교")
    ax.legend(fontsize=7.5, loc="upper left", frameon=True)

    # (c) γ 격자: 토큰/반복, target 스텝/토큰
    ax = axes[1][0]
    x = np.arange(len(gamma_rows))
    labels = [f"γ={row['gamma']}" for row in gamma_rows]
    en_values = [row["tokens_per_iteration"] for row in gamma_rows]
    steps = [row["target_steps_per_token_sequential"] for row in gamma_rows]
    bars = ax.bar(x, en_values, 0.56, color=COLORS["p"], alpha=0.82, label="반복당 토큰 E[N] (측정)")
    for i, value in enumerate(en_values):
        ax.text(x[i], value + 0.08, f"{value:.2f}", ha="center", va="bottom", fontsize=8.2)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("반복당 토큰 수  E[N]")
    ax.set_ylim(0.0, max(en_values) * 1.25)
    ax2 = ax.twinx()
    ax2.plot(x, steps, "-o", color=COLORS["accepted_only"], markersize=6.4, linewidth=2.0,
             label="target 스텝/토큰 (순차 구현)")
    ax2.axhline(1.0, color="#444444", linestyle="--", linewidth=1.2, label="기준선: target 1스텝/토큰")
    for i, value in enumerate(steps):
        ax2.annotate(f"{value:.2f}", xy=(x[i], value), xytext=(0, 8), textcoords="offset points",
                     ha="center", fontsize=7.9, color=COLORS["accepted_only"],
                     bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.82))
    ax2.set_ylabel("내놓는 토큰당 target forward_step 수", color=COLORS["accepted_only"])
    ax2.set_ylim(0.0, max(max(steps), 1.0) * 1.35)
    ax2.grid(False)
    ax2.tick_params(axis="y", colors=COLORS["accepted_only"])
    _style(ax, "(c) γ ↑: 반복당 토큰은 늘지만 계산량(target 스텝/토큰)도 는다")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.8, loc="upper left", frameon=True)

    # (d) draft 비교
    ax = axes[1][1]
    order = ["distilled_small", "untrained_small", "target_as_draft"]
    label_map = {
        "distilled_small": "증류한 작은 draft\n(324p, 4배 작음)",
        "untrained_small": "학습 전 무작위\n(같은 324p 구조)",
        "target_as_draft": "target 그대로\n(1352p)",
    }
    color_map = {"distilled_small": COLORS["accept"], "untrained_small": COLORS["q"], "target_as_draft": COLORS["gray"]}
    speeds = [by_name[name]["speedup_latency_model"] for name in order]
    xs = np.arange(len(order))
    ax.bar(xs, speeds, 0.52, color=[color_map[n] for n in order], alpha=0.88)
    for i, name in enumerate(order):
        row = by_name[name]
        ax.text(xs[i], speeds[i] + 0.03,
                f"{speeds[i]:.2f}×\na={row['acceptance_rate']:.3f}\nE[N]={row['tokens_per_iteration']:.2f}\nr={row['draft_cost_ratio_measured']:.2f}",
                ha="center", va="bottom", fontsize=7.9)
    ax.axhline(1.0, color="#444444", linestyle="--", linewidth=1.2)
    ax.text(2.32, 1.03, "1.0× (이득 없음)", ha="left", va="bottom", fontsize=7.8, color="#444444")
    ax.set_xlim(-0.6, 3.0)
    ax.set_xticks(xs)
    ax.set_xticklabels([label_map[n] for n in order], fontsize=8.6)
    ax.set_ylabel("지연 모델 속도비 (γ=4)")
    ax.set_ylim(0.0, max(speeds) * 1.45)
    _style(ax, "(d) draft 선택 (γ=4): 가볍고 target과 비슷할 때만 이득")

    fig.tight_layout(pad=1.4, h_pad=2.9, w_pad=2.6)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def main() -> None:
    _set_korean_font()
    os.makedirs(FIGURE_DIR, exist_ok=True)
    data = _load()
    p1 = plot_rejection_sampling(data, os.path.join(FIGURE_DIR, "day12_rejection_sampling.png"))
    p2 = plot_specdec_speedup(data, os.path.join(FIGURE_DIR, "day12_specdec_speedup.png"))
    print("저장:", p1)
    print("저장:", p2)


if __name__ == "__main__":
    main()
