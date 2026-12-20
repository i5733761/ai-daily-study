"""Day 07 시각화 - 실험 결과(JSON)를 그림 두 장으로 그린다.

    figures/day07_training_kvcache.png
        (a) 학습/평가 손실 곡선 (2시드 평균 ± 표준편차)과 균등 기준선·문법 손실 하한
        (b) 평가 정확도: 전체(상한 0.9286) / 결정적 6전이 / 프롬프트 완전 일치
        (c) 생성 스텝별 누적 어텐션 점수 횟수 (KV Cache vs 전체 재계산, 로그)
        (d) 생성 스텝별 벽시계 시간 (KV Cache vs 전체 재계산)

    figures/day07_sampling.png
        (a) Temperature에 따른 토큰 확률 변화와 엔트로피 (고정 logits)
        (b) Top-k vs Top-p 절단: 정렬된 확률 막대와 누적확률
        (c) Temperature별 몬테카를로 생성 정확도와 고유 시퀀스 수
        (d) 전략별 정확도 vs 다양성 산점도 (200샘플)

이 스크립트만 matplotlib(와 numpy)를 쓴다. 다른 파일은 표준 라이브러리만 사용한다.

    python3 -m pip install matplotlib
    python3 day07/plot_results.py
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
RESULT_PATH = os.path.join(HERE, "results", "day07_results.json")
FIGURE_DIR = os.path.join(HERE, "figures")

COLORS = {
    "train": "#1f6feb",
    "eval": "#d1495b",
    "floor": "#555555",
    "accuracy": "#2a9d5c",
    "deterministic": "#1f6feb",
    "exact": "#e08b00",
    "cached": "#1f6feb",
    "uncached": "#d1495b",
    "topk": "#1f6feb",
    "topp": "#e08b00",
    "entropy": "#222222",
}


def _set_korean_font() -> None:
    for name in ("Noto Sans CJK KR", "NanumGothic", "Malgun Gothic", "AppleGothic"):
        if any(name in f.name for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = name
            break
    plt.rcParams["axes.unicode_minus"] = False


def _load(path: str = RESULT_PATH) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _strategy(data: dict, name: str) -> dict:
    for row in data["sampling_experiment"]["strategies"]:
        if row["name"] == name:
            return row
    raise KeyError(f"전략을 찾을 수 없습니다: {name}")


# ---------------------------------------------------------------------------
# 그림 1: 학습 + KV Cache
# ---------------------------------------------------------------------------
def plot_training_kvcache(data: dict, path: str) -> str:
    training = data["training_experiment"]
    summary = training["summary"]
    problem = training["problem"]
    steps = np.array(summary["record_steps"])

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 10.0))
    ax_a, ax_b = axes[0]
    ax_c, ax_d = axes[1]

    # --- (a) 학습/평가 손실 ---
    for row in training["rows"]:
        ax_a.plot(steps, row["eval_loss"], color=COLORS["eval"], alpha=0.25, linewidth=1.0)
    train_mean = np.array(summary["train_loss_mean"])
    train_std = np.array(summary["train_loss_std"])
    eval_mean = np.array(summary["eval_loss_mean"])
    eval_std = np.array(summary["eval_loss_std"])
    ax_a.plot(steps, train_mean, marker="o", color=COLORS["train"], linewidth=1.9, markersize=4.2,
              label="학습 손실 (배치 평균, 2시드 평균)")
    ax_a.fill_between(steps, np.maximum(train_mean - train_std, 1e-4), train_mean + train_std,
                      color=COLORS["train"], alpha=0.13, linewidth=0)
    ax_a.plot(steps, eval_mean, marker="s", color=COLORS["eval"], linewidth=1.9, markersize=4.2,
              label="평가 손실 (문법 16시퀀스, 2시드 평균)")
    ax_a.fill_between(steps, np.maximum(eval_mean - eval_std, 1e-4), eval_mean + eval_std,
                      color=COLORS["eval"], alpha=0.13, linewidth=0)
    ax_a.axhline(problem["baseline_uniform_loss"], color="#888888", linestyle=":", linewidth=1.2)
    ax_a.axhline(problem["loss_floor"], color=COLORS["floor"], linestyle="--", linewidth=1.2)
    ax_a.annotate(f"균등 기준선 ln 8 = {problem['baseline_uniform_loss']:.3f}",
                  xy=(300, problem["baseline_uniform_loss"]), xytext=(0, 6), textcoords="offset points",
                  ha="right", va="bottom", fontsize=7.8, color="#666666")
    ax_a.annotate("문법 손실 하한 0.0990\n(첫 전이만 반반 → (1/7)ln2)",
                  xy=(185, problem["loss_floor"]), xytext=(0, -8), textcoords="offset points",
                  ha="center", va="top", fontsize=7.8, color="#444444")
    ax_a.annotate(f"최종 평가 손실 {summary['final_eval_loss_mean']:.4f}",
                  xy=(steps[-1], eval_mean[-1]), xytext=(-6, 12), textcoords="offset points",
                  ha="right", va="bottom", fontsize=8.2, color=COLORS["eval"])
    ax_a.set_yscale("log")
    ax_a.set_ylim(0.06, 4.0)
    ax_a.set_xlim(-6, 314)
    ax_a.set_xlabel("학습 스텝")
    ax_a.set_ylabel("손실 (log, 교차 엔트로피)")
    ax_a.set_title("(a) 미니 GPT 학습 손실: 2.08 → 0.14 (문법 하한 0.099 근처)", fontsize=10.5)
    ax_a.grid(alpha=0.25, which="both")
    ax_a.legend(loc="upper right", fontsize=7.8, framealpha=0.95)

    # --- (b) 정확도 ---
    acc_all = np.array(summary["eval_accuracy_all_mean"])
    acc_det = np.array(summary["eval_accuracy_deterministic_mean"])
    exact = np.array(summary["eval_exact_match_mean"])
    ax_b.plot(steps, acc_det, marker="o", color=COLORS["deterministic"], linewidth=1.9, markersize=4.4,
              label="결정적 6전이 정확도 (position 1~6)")
    ax_b.plot(steps, exact, marker="^", color=COLORS["exact"], linewidth=1.9, markersize=4.4,
              label="프롬프트 [x0, x1] 뒤 6토큰 완전 일치")
    ax_b.plot(steps, acc_all, marker="s", color=COLORS["accuracy"], linewidth=1.9, markersize=4.4,
              label="전체 정확도 (position 0~6)")
    ax_b.axhline(problem["accuracy_ceiling"], color=COLORS["accuracy"], linestyle="--", linewidth=1.2)
    ax_b.annotate(f"전체 정확도 상한 {problem['accuracy_ceiling']:.4f}\n(첫 전이는 50%가 최선)",
                  xy=(150, problem["accuracy_ceiling"]), xytext=(0, -32), textcoords="offset points",
                  ha="center", va="top", fontsize=7.8, color="#2a6d47")
    ax_b.axhline(problem["baseline_uniform_accuracy"], color="#888888", linestyle=":", linewidth=1.1)
    ax_b.annotate(f"균등 기준 {problem['baseline_uniform_accuracy']:.3f}",
                  xy=(0, problem["baseline_uniform_accuracy"]), xytext=(4, 4), textcoords="offset points",
                  fontsize=7.6, color="#666666")
    ax_b.set_ylim(0.0, 1.08)
    ax_b.set_xlim(-6, 314)
    ax_b.set_xlabel("학습 스텝")
    ax_b.set_ylabel("정확도")
    ax_b.set_title("(b) 100스텝에 문법 상한 도달 — 결정적 6전이 100%", fontsize=10.5)
    ax_b.grid(alpha=0.25)
    ax_b.legend(loc="lower right", fontsize=7.6, framealpha=0.95)

    # --- (c) 누적 어텐션 점수 횟수 ---
    kv = data["kvcache_experiment"]
    kv_steps = kv["steps"]
    kv_summary = kv["summary"]
    x_steps = np.array([row["step"] for row in kv_steps])
    cached_scores = np.array([row["cached_attention_scores_cum"] for row in kv_steps])
    uncached_scores = np.array([row["uncached_attention_scores_cum"] for row in kv_steps])
    ax_c.plot(x_steps, uncached_scores, marker="s", color=COLORS["uncached"], linewidth=1.9, markersize=3.6,
              label="전체 재계산 (스텝마다 접두사 전체)")
    ax_c.plot(x_steps, cached_scores, marker="o", color=COLORS["cached"], linewidth=1.9, markersize=3.6,
              label="KV Cache (새 토큰의 Q만)")
    ax_c.annotate(f"{uncached_scores[-1]:,.0f}", xy=(x_steps[-1], uncached_scores[-1]), xytext=(6, 0),
                  textcoords="offset points", fontsize=8.4, color=COLORS["uncached"], va="center")
    ax_c.annotate(f"{cached_scores[-1]:,.0f}", xy=(x_steps[-1], cached_scores[-1]), xytext=(6, -2),
                  textcoords="offset points", fontsize=8.4, color=COLORS["cached"], va="center")
    ax_c.text(0.02, 0.95,
              f"총 어텐션 점수(층×헤드×쌍)\n캐시 {kv_summary['total_attention_scores_cached']:,} vs "
              f"재계산 {kv_summary['total_attention_scores_uncached']:,}\n비율 {kv_summary['attention_score_ratio']:.1f}× "
              f"(프롬프트 {kv['problem']['prompt_len']}토큰 + 생성 {kv['problem']['new_tokens']}토큰)",
              transform=ax_c.transAxes, va="top", fontsize=7.8, color="#333333",
              bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": "#cccccc", "alpha": 0.92})
    ax_c.set_yscale("log")
    ax_c.set_xlim(0, 37)
    ax_c.set_xlabel("생성 스텝 (토큰)")
    ax_c.set_ylabel("누적 어텐션 점수 계산 횟수 (log)")
    ax_c.set_title("(c) 누적 어텐션 점수: 재계산은 O(T³), 캐시는 O(T²)", fontsize=10.5)
    ax_c.grid(alpha=0.25, which="both")
    ax_c.legend(loc="lower right", fontsize=7.8, framealpha=0.95)

    # --- (d) 스텝별 벽시계 시간 ---
    cached_ms = np.array([row["cached_step_ms"] for row in kv_steps])
    uncached_ms = np.array([row["uncached_step_ms"] for row in kv_steps])
    seq_len = np.array([row["seq_len"] for row in kv_steps])
    ax_d.plot(seq_len, uncached_ms, marker="s", color=COLORS["uncached"], linewidth=1.9, markersize=3.6,
              label="전체 재계산 (스텝당 전체 forward)")
    ax_d.plot(seq_len, cached_ms, marker="o", color=COLORS["cached"], linewidth=1.9, markersize=3.6,
              label="KV Cache (스텝 1은 프리필, 이후 forward_step)")
    ax_d.annotate(f"{uncached_ms[-1]:.2f} ms", xy=(seq_len[-1], uncached_ms[-1]), xytext=(6, 0),
                  textcoords="offset points", fontsize=8.4, color=COLORS["uncached"], va="center")
    ax_d.annotate(f"{cached_ms[-1]:.2f} ms", xy=(seq_len[-1], cached_ms[-1]), xytext=(6, -4),
                  textcoords="offset points", fontsize=8.4, color=COLORS["cached"], va="center")
    ax_d.text(0.02, 0.95,
              f"총 시간(3회 중앙값)\n캐시 {kv_summary['total_time_cached_ms']:.2f} ms vs "
              f"재계산 {kv_summary['total_time_uncached_ms']:.2f} ms\n속도비 {kv_summary['time_speedup']:.1f}× · "
              f"마지막 스텝 {kv_summary['final_step_time_ratio']:.1f}×\n"
              f"logits 최대 차이 {kv_summary['max_logits_abs_diff']:.1e} · 토큰 일치 {kv_summary['tokens_identical']}",
              transform=ax_d.transAxes, va="top", fontsize=7.8, color="#333333",
              bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": "#cccccc", "alpha": 0.92})
    ax_d.set_yscale("log")
    ax_d.set_xlim(4, 40)
    ax_d.set_xlabel("현재 시퀀스 길이 (프롬프트 4 + 생성 토큰)")
    ax_d.set_ylabel("스텝당 벽시계 시간 (ms, log)")
    ax_d.set_title("(d) 스텝당 디코딩 시간: 길이 36에서 0.32 ms vs 8.96 ms", fontsize=10.5)
    ax_d.grid(alpha=0.25, which="both")
    ax_d.legend(loc="lower right", fontsize=7.8, framealpha=0.95)

    fig.tight_layout(pad=1.4, h_pad=2.6, w_pad=2.6)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# 그림 2: 디코딩 샘플링
# ---------------------------------------------------------------------------
def plot_sampling(data: dict, path: str) -> str:
    sampling = data["sampling_experiment"]
    analyses = {row["source"]: row for row in sampling["distribution_analysis"]}
    synthetic = analyses["synthetic"]
    initial = analyses["initial_model"]
    trained = analyses["trained_model"]

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 10.0))
    ax_a, ax_b = axes[0]
    ax_c, ax_d = axes[1]

    # --- (a) Temperature에 따른 확률과 엔트로피 (고정 logits) ---
    temps = np.array([row["temperature"] for row in synthetic["temperature_curve"]])
    probs = np.array([row["probs"] for row in synthetic["temperature_curve"]])  # (T, vocab)
    entropies = np.array([row["entropy"] for row in synthetic["temperature_curve"]])
    token_colors = ["#1f6feb", "#e08b00", "#2a9d5c", "#d1495b"]
    for token in range(4):
        ax_a.plot(temps, probs[:, token], marker="o", markersize=3.6, linewidth=1.7,
                  color=token_colors[token], label=f"토큰 {token} (logit {synthetic['logits'][token]:.1f})")
    ax_a.plot(temps, probs[:, 4:].sum(axis=1), marker="o", markersize=3.6, linewidth=1.5,
              color="#888888", linestyle="--", label="나머지 4개 토큰 합")
    ax_a.set_xscale("log")
    ax_a.set_xticks([0.1, 0.3, 0.5, 1.0, 1.5, 2.0])
    ax_a.set_xticklabels(["0.1", "0.3", "0.5", "1.0", "1.5", "2.0"])
    ax_a.set_ylim(0.0, 1.05)
    ax_a.set_xlabel("Temperature T (log)")
    ax_a.set_ylabel("토큰 확률")
    ax_a.set_title("(a) Temperature: T↓ 뾰족(0.993) ↔ T↑ 평평(0.256) · H 0.04→1.93", fontsize=10.5)
    ax_a.grid(alpha=0.25, which="both")
    ax_a.legend(loc="upper right", fontsize=7.2, framealpha=0.95)
    ax_a2 = ax_a.twinx()
    ax_a2.plot(temps, entropies, color=COLORS["entropy"], linestyle=":", marker="x", markersize=4.5,
               linewidth=1.5, label="엔트로피 H(T) (nats)")
    ax_a2.set_ylim(0.0, 2.4)
    ax_a2.set_ylabel("엔트로피 H (nats)")
    ax_a2.annotate(f"엔트로피 H(T) (오른쪽 축)\nT=1.0: H={synthetic['base_entropy']:.3f}",
                   xy=(1.0, synthetic["base_entropy"]), xytext=(-6, 26), textcoords="offset points",
                   ha="right", va="bottom", fontsize=7.6, color="#222222",
                   arrowprops={"arrowstyle": "->", "color": "#555555", "linewidth": 0.8},
                   bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "#cccccc", "alpha": 0.9})

    # --- (b) Top-k vs Top-p 절단 (정렬된 확률 + 누적확률) ---
    base_probs = np.array(synthetic["base_probs"])
    order = np.argsort(-base_probs, kind="stable")
    sorted_probs = base_probs[order]
    positions = np.arange(1, len(sorted_probs) + 1)
    top_k_kept = 3
    top_p_row = next(row for row in synthetic["top_p_curve"] if abs(row["p"] - 0.9) < 1e-9)
    top_p_kept = int(top_p_row["kept_tokens"])
    bar_colors = []
    for index in range(len(sorted_probs)):
        if index < top_k_kept:
            bar_colors.append(COLORS["topk"])
        elif index < top_p_kept:
            bar_colors.append("#9ec5ff")
        else:
            bar_colors.append("#c8c8c8")
    bars = ax_b.bar(positions, sorted_probs, width=0.7, color=bar_colors, zorder=3)
    for position, value, token in zip(positions, sorted_probs, order):
        ax_b.annotate(f"{value:.3f}", xy=(position, value), xytext=(0, 2), textcoords="offset points",
                      ha="center", va="bottom", fontsize=7.2, color="#222222")
    ax_b.set_xticks(positions)
    ax_b.set_xticklabels([f"토큰 {int(token)}" for token in order], fontsize=7.8)
    ax_b.set_ylim(0.0, 0.48)
    ax_b.set_ylabel("확률 p (T=1)")
    k_row = next(row for row in synthetic["top_k_curve"] if row["k"] == top_k_kept)
    ax_b.set_title(
        f"(b) Top-k={top_k_kept}: {k_row['kept_tokens']}개(질량 {k_row['kept_mass_of_base']:.3f}) vs "
        f"Top-p=0.9: {top_p_kept}개(질량 {top_p_row['kept_mass_of_base']:.3f})",
        fontsize=10.5,
    )
    ax_b.grid(alpha=0.25, axis="y", zorder=0)
    ax_b.axvline(top_k_kept + 0.5, color=COLORS["topk"], linestyle="--", linewidth=1.2, zorder=1)
    ax_b.axvline(top_p_kept + 0.5, color=COLORS["topp"], linestyle=":", linewidth=1.4, zorder=1)
    ax_b.annotate("top-k=3 절단", xy=(top_k_kept + 0.5, 0.44), xytext=(-4, 0), textcoords="offset points",
                  ha="right", va="center", fontsize=7.8, color=COLORS["topk"])
    ax_b.annotate("top-p=0.9 절단\n(5개, 누적질량 0.935)", xy=(top_p_kept + 0.5, 0.065), xytext=(6.3, 0.19),
                  textcoords="data", ha="center", va="center", fontsize=7.8, color="#b06a00")
    ax_b.annotate("", xy=(top_p_kept + 0.5, 0.12), xytext=(6.1, 0.175),
                  arrowprops={"arrowstyle": "->", "color": "#b06a00", "linewidth": 0.9})
    ax_b2 = ax_b.twinx()
    cumulative = np.cumsum(sorted_probs)
    ax_b2.plot(positions, cumulative, color=COLORS["entropy"], marker="o", markersize=3.8, linewidth=1.6,
               label="누적확률")
    ax_b2.axhline(0.9, color=COLORS["topp"], linestyle="--", linewidth=1.2)
    ax_b2.annotate("0.9", xy=(len(positions), 0.9), xytext=(4, 3), textcoords="offset points",
                   fontsize=7.8, color=COLORS["topp"])
    ax_b2.set_ylim(0.0, 1.05)
    ax_b2.set_ylabel("누적확률")

    # --- (c) Temperature별 정확도와 다양성 ---
    temp_names = ["t0.3", "t0.7", "t1.0", "t1.5", "t2.0"]
    temp_rows = [_strategy(data, name) for name in temp_names]
    temp_values = np.array([row["temperature"] for row in temp_rows])
    rule_acc = np.array([row["rule_accuracy"] * 100.0 for row in temp_rows])
    exact = np.array([row["exact_match_rate"] * 100.0 for row in temp_rows])
    unique = np.array([row["unique_sequences"] for row in temp_rows])
    ax_c.plot(temp_values, rule_acc, marker="o", color=COLORS["cached"], linewidth=1.9, markersize=5,
              label="규칙 정확도 (토큰 단위, %)")
    ax_c.plot(temp_values, exact, marker="^", color=COLORS["uncached"], linewidth=1.9, markersize=5,
              label="완전 일치율 (시퀀스 단위, %)")
    ax_c.set_ylim(45.0, 103.0)
    ax_c.set_xlim(0.15, 2.15)
    ax_c.set_xlabel("Temperature T")
    ax_c.set_ylabel("정확도 (%)")
    ax_c.set_title("(c) Temperature ↑ → 정확도 ↓, 고유 시퀀스 ↑", fontsize=10.5)
    ax_c.grid(alpha=0.25)
    ax_c2 = ax_c.twinx()
    ax_c2.bar(temp_values, unique, width=0.18, color=COLORS["entropy"], alpha=0.18, zorder=1,
              label="고유 시퀀스 수 (/200)")
    ax_c2.set_ylim(0.0, 70.0)
    ax_c2.set_ylabel("고유 시퀀스 수 (/200)")
    ax_c.text(0.02, 0.27,
              f"T=2.0: 정확도 {rule_acc[-1]:.1f}% · 완전일치 {exact[-1]:.1f}% · 고유 {int(unique[-1])}/200\n"
              f"T=0.3: 정확도 {rule_acc[0]:.1f}% · 완전일치 {exact[0]:.1f}% · 고유 {int(unique[0])}/200",
              transform=ax_c.transAxes, va="bottom", fontsize=7.7, color="#333333",
              bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": "#cccccc", "alpha": 0.92})
    lines_a, labels_a = ax_c.get_legend_handles_labels()
    lines_b, labels_b = ax_c2.get_legend_handles_labels()
    ax_c.legend(lines_a + lines_b, labels_a + labels_b, loc="lower left", fontsize=7.0, framealpha=0.95)

    # --- (d) 전략별 정확도 vs 다양성 ---
    strategies = sampling["strategies"]
    markers = {
        "greedy": ("*", "#222222", 140),
        "t0.3": ("o", "#6fb3f2", 50),
        "t0.7": ("o", "#1f6feb", 50),
        "t1.0": ("o", "#0b4a9e", 55),
        "t1.5": ("o", "#e08b00", 55),
        "t2.0": ("o", "#d1495b", 60),
        "topk3": ("D", "#2a9d5c", 55),
        "topp0.9": ("s", "#7e57c2", 55),
        "topp0.5": ("^", "#8c8c8c", 60),
    }
    clustered: list[str] = []
    for row in strategies:
        marker, color, size = markers[row["name"]]
        x_value = row["unique_sequences"]
        y_value = row["exact_match_rate"] * 100.0
        ax_d.scatter([x_value], [y_value], marker=marker, color=color, s=size, zorder=4,
                     edgecolors="white", linewidths=0.8)
        if x_value == 1 and y_value >= 99.9:
            clustered.append(row["label"])
        elif row["name"] == "t0.7":
            ax_d.annotate(row["label"], xy=(x_value, y_value), xytext=(14, 8),
                          textcoords="offset points", fontsize=8.0, color=color,
                          arrowprops={"arrowstyle": "-", "color": color, "linewidth": 0.8})
        elif row["name"] == "topk3":
            ax_d.annotate(row["label"], xy=(x_value, y_value), xytext=(14, -22),
                          textcoords="offset points", fontsize=8.0, color=color,
                          arrowprops={"arrowstyle": "-", "color": color, "linewidth": 0.8})
        elif row["name"] == "t1.0":
            ax_d.annotate(row["label"], xy=(x_value, y_value), xytext=(24, -8),
                          textcoords="offset points", fontsize=8.0, color=color,
                          arrowprops={"arrowstyle": "-", "color": color, "linewidth": 0.8})
        else:
            ax_d.annotate(row["label"], xy=(x_value, y_value), xytext=(8, 6),
                          textcoords="offset points", fontsize=8.2, color=color)
    if clustered:
        ax_d.annotate(" · ".join(clustered) + "\n(고유 1/200, 완전일치 100%)",
                      xy=(1.0, 100.0), xytext=(9.0, 87.0), textcoords="data",
                      fontsize=7.7, color="#333333",
                      arrowprops={"arrowstyle": "->", "color": "#777777", "linewidth": 0.9},
                      bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": "#cccccc", "alpha": 0.92})
    ax_d.set_xlim(-2, 62)
    ax_d.set_ylim(45.0, 108.0)
    ax_d.set_xlabel("고유 시퀀스 수 (/200) — 다양성")
    ax_d.set_ylabel("완전 일치율 (%) — 정확도")
    ax_d.set_title("(d) 정확도 vs 다양성: 전략별 200샘플 결과", fontsize=10.5)
    ax_d.grid(alpha=0.25)

    fig.tight_layout(pad=1.4, h_pad=2.8, w_pad=2.6)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def main() -> None:
    _set_korean_font()
    data = _load()
    os.makedirs(FIGURE_DIR, exist_ok=True)
    first = plot_training_kvcache(data, os.path.join(FIGURE_DIR, "day07_training_kvcache.png"))
    second = plot_sampling(data, os.path.join(FIGURE_DIR, "day07_sampling.png"))
    for path in (first, second):
        print(f"저장: {os.path.relpath(path, os.getcwd())}")


if __name__ == "__main__":
    main()
