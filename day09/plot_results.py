"""Day 09 시각화 - 실험 결과(JSON)를 그림 두 장으로 그린다.

    figures/day09_sinusoidal_rope_properties.png
        (a) 사인 위치 인코딩 주파수 스펙트럼 (차원 쌍별 파장, 로그)
        (b) RoPE 장기 감쇠: q와 delta칸 회전한 q의 코사인 유사도 (base 3종, 이론 vs 측정)
        (c) 이동 불변성: 같은 delta = 4를 절대 위치로 옮겼을 때 RoPE vs sinusoidal 덧셈
        (d) 학습된 점수 커널이 같은 delta에서 절대 위치에 따라 흔들리는 정도 (길이 32)

    figures/day09_offset_attention.png
        (a) 상대 오프셋 과제 학습 곡선 (길이 8, 5가지 인코딩)
        (b) 길이 8/16/24/32 평가 교차 엔트로피 (로그)
        (c) 길이별 정확도 — 길이 외삽 비교
        (d) 길이 32에서 질의 위치별 정답 키 가중치 (seed 0)

이 스크립트만 matplotlib(와 numpy)를 쓴다. 다른 파일은 표준 라이브러리만 사용한다.

    python3 -m pip install matplotlib
    python3 day09/plot_results.py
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
RESULT_PATH = os.path.join(HERE, "results", "day09_results.json")
FIGURE_DIR = os.path.join(HERE, "figures")

COLORS = {
    "none": "#8c8c8c",
    "learned_absolute": "#e08b00",
    "sinusoidal": "#d1495b",
    "sinusoidal_block": "#2a9d5c",
    "rope": "#1f6feb",
    "base_500": "#2a9d5c",
    "base_10000": "#1f6feb",
    "base_100000": "#e08b00",
    "gray": "#666666",
    "accent": "#7e57c2",
}

SCHEME_ORDER = ("none", "learned_absolute", "sinusoidal", "sinusoidal_block", "rope")
SCHEME_SHORT = {
    "none": "위치 없음",
    "learned_absolute": "학습 절대 위치",
    "sinusoidal": "Sinusoidal",
    "sinusoidal_block": "Sinusoidal\n(쌍별 블록)",
    "rope": "RoPE",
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


def _short(delta: int) -> str:
    return f"{delta:,}"


def plot_properties(data: dict, path: str) -> str:
    sin = data["sinusoidal_experiment"]
    rope = data["rope_experiment"]
    probe = data["offset_attention_experiment"]

    fig, axes = plt.subplots(2, 2, figsize=(16.0, 11.2))
    ax_a, ax_b, ax_c, ax_d = axes[0][0], axes[0][1], axes[1][0], axes[1][1]

    # ------------------------------------------------------------------ (a)
    spectrum = sin["spectrum"]
    pairs = np.array(spectrum["pair_index"])
    wavelengths = np.array(spectrum["wavelength"])
    threshold_count = spectrum["wavelength_counts_le"]["256"]
    total_pairs = len(pairs)
    fast_mask = wavelengths <= 256.0

    ax_a.plot(pairs, wavelengths, "-", color="#b8c4d6", lw=1.2, zorder=1)
    ax_a.scatter(pairs[fast_mask], wavelengths[fast_mask], s=26, color=COLORS["rope"], zorder=3,
                 label=f"파장 ≤ 256칸 ({threshold_count}/{total_pairs}쌍)")
    ax_a.scatter(pairs[~fast_mask], wavelengths[~fast_mask], s=26, color=COLORS["base_100000"], zorder=3,
                 label=f"파장 > 256칸 ({total_pairs - threshold_count}/{total_pairs}쌍)")
    ax_a.axhline(256.0, color=COLORS["gray"], ls="--", lw=1.0)
    ax_a.axhline(8.0, color=COLORS["sinusoidal"], ls=":", lw=1.1)
    ax_a.text(0.6, 285.0, "256칸", fontsize=7.8, color=COLORS["gray"])
    ax_a.set_yscale("log")
    ax_a.set_xlim(-0.8, total_pairs - 0.2)
    ax_a.set_ylim(3.3, wavelengths[-1] * 4.0)
    ax_a.text(13.8, 8.9, "학습 길이 8칸", fontsize=7.8, color=COLORS["sinusoidal"])
    ax_a.annotate(f"i=0: {wavelengths[0]:.2f}칸 (가장 빠름)",
                  xy=(0, wavelengths[0]), xytext=(1.2, 105.0), fontsize=7.8, color=COLORS["rope"],
                  arrowprops={"arrowstyle": "->", "color": COLORS["rope"], "lw": 0.9})
    ax_a.text(total_pairs - 0.5, wavelengths[-1] * 1.55, f"i={total_pairs - 1}: {wavelengths[-1]:,.0f}칸 (가장 느림)",
              fontsize=7.8, color=COLORS["base_100000"], ha="right")
    ax_a.set_xlabel("차원 쌍 i  (theta_i = 10000^(-2i/d))")
    ax_a.set_ylabel("주기(파장) 2π/theta_i  (칸, 로그 눈금)")
    ax_a.set_title(
        f"(a) 사인 주파수 스펙트럼: {spectrum['min_wavelength']:.2f}칸 ~ {spectrum['max_wavelength']:,.0f}칸",
        fontsize=10.5,
    )
    ax_a.text(
        0.985, 0.13,
        "빠른 쌍은 가까운 위치를, 느린 쌍은 먼 위치를 구분한다.\n"
        f"위치 0..255에서 최대 코사인 유사도 {sin['pairwise']['max_cosine_between_distinct']:.4f}(delta 1), "
        f"최소 거리 {sin['pairwise']['min_euclidean_distance']:.3f}",
        transform=ax_a.transAxes, fontsize=7.6, ha="right", va="bottom", color="#333333",
        bbox={"boxstyle": "round,pad=0.32", "facecolor": "white", "edgecolor": "#cccccc", "alpha": 0.93},
    )
    ax_a.grid(alpha=0.25, which="both")
    ax_a.legend(fontsize=7.6, loc="upper left", framealpha=0.94)

    # ------------------------------------------------------------------ (b)
    decay = rope["long_term_decay"]
    base_labels = {"base_500": "base = 500 (빠른 감쇠)", "base_10000": "base = 10,000 (기본)",
                   "base_100000": "base = 100,000 (느린 감쇠)"}
    for key in ("base_500", "base_10000", "base_100000"):
        series = decay[key]
        deltas = np.array(series["deltas"])
        theory = np.array(series["theory_similarity"])
        measured = np.array(series["measured_similarity"])
        mask = deltas >= 1
        ax_b.plot(deltas[mask], theory[mask], "-", color=COLORS[key], lw=1.8, label=base_labels[key])
        ax_b.scatter(deltas[mask], measured[mask], s=16, color=COLORS[key], alpha=0.9, zorder=4)
    ax_b.axhline(0.0, color="#999999", lw=0.8)
    ax_b.axhline(0.1, color=COLORS["gray"], ls=":", lw=1.0)
    ax_b.annotate(
        f"S(1) = {decay['base_10000']['similarity_at']['1']:.3f}\n"
        f"S(64) = {decay['base_10000']['similarity_at']['64']:.3f}\n"
        f"S(256) = {decay['base_10000']['similarity_at']['256']:.3f}",
        xy=(1, decay["base_10000"]["similarity_at"]["1"]), xytext=(1.35, 0.25),
        fontsize=8.0, color=COLORS["base_10000"],
        arrowprops={"arrowstyle": "->", "color": COLORS["base_10000"], "lw": 0.9},
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": "#cccccc", "alpha": 0.92},
    )
    ax_b.annotate(
        "RoPE 자기 유사도 =\nsinusoidal PE 위치 간\n코사인 유사도 (같은 함수)",
        xy=(64, decay["base_10000"]["theory_similarity"][decay["base_10000"]["deltas"].index(64)]),
        xytext=(7.0, 0.78), fontsize=7.8, color="#333333",
        arrowprops={"arrowstyle": "->", "color": "#777777", "lw": 0.9},
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": "#cccccc", "alpha": 0.92},
    )
    ax_b.set_xscale("log")
    ax_b.set_xticks([1, 4, 16, 64, 256])
    ax_b.set_xticklabels(["1", "4", "16", "64", "256"])
    ax_b.minorticks_off()
    ax_b.set_xlim(0.9, 280)
    ax_b.set_ylim(-0.2, 1.06)
    ax_b.set_xlabel("상대 위치 delta (로그 눈금)\n실선 = 이론 (1/(d/2)) Σ cos(delta·theta_i), 점 = 무작위 q 128개 평균 측정")
    ax_b.set_ylabel("코사인 유사도")
    ax_b.set_title("(b) RoPE 장기 감쇠: 가까운 상대 위치일수록 닮고 멀수록 식는다", fontsize=10.5)
    ax_b.grid(alpha=0.25)
    ax_b.legend(fontsize=7.6, loc="lower left", framealpha=0.94)

    # ------------------------------------------------------------------ (c)
    shift = rope["shift_invariance"]
    rows = shift["rows"]
    shift_labels = [str(row["shift"]) for row in rows]
    x_pos = np.arange(len(rows))
    rope_scores = np.array([row["rope_score"] for row in rows])
    additive_scores = np.array([row["sinusoidal_additive_score"] for row in rows])
    pe_dots = np.array([row["sinusoidal_pe_dot"] for row in rows])

    ax_c.plot(x_pos, rope_scores, "o-", color=COLORS["rope"], lw=1.9, ms=6,
              label=f"RoPE 회전 점수 (범위 {shift['rope_range']:.2e})")
    ax_c.plot(x_pos, additive_scores, "s--", color=COLORS["sinusoidal"], lw=1.7, ms=5.5,
              label=f"sinusoidal 덧셈 점수 (범위 {shift['additive_range']:.2f})")
    ax_c.plot(x_pos, pe_dots, "^:", color=COLORS["sinusoidal_block"], lw=1.5, ms=5,
              label=f"PE·PE 항만 (범위 {shift['sinusoidal_pe_dot_range']:.1e})")
    ax_c.axhline(shift["closed_form_score"], color=COLORS["rope"], ls=":", lw=1.0, alpha=0.7)
    for xi, row in zip(x_pos, rows):
        ax_c.annotate(f"m={row['pos_q']}, n={row['pos_k']}", xy=(xi, additive_scores[xi]),
                      xytext=(0, 11), textcoords="offset points", ha="center", fontsize=7.4, color="#555555")
    ax_c.annotate(f"RoPE: {rope_scores[0]:.6f}\n모든 절대 위치에서 동일",
                  xy=(x_pos[2], rope_scores[2]), xytext=(1.55, 1.0), textcoords="data",
                  fontsize=8.0, color=COLORS["rope"],
                  bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": "#cccccc", "alpha": 0.92})
    ax_c.set_xticks(x_pos)
    ax_c.set_xticklabels([f"s={label}\n(m={row['pos_q']}, n={row['pos_k']})" for label, row in zip(shift_labels, rows)],
                         fontsize=7.8)
    ax_c.set_xlabel("절대 위치 이동 s  (항상 같은 상대 오프셋 delta = 4)")
    ax_c.set_ylabel("내적 점수  <q, k>  (√d로 나누기 전)")
    ax_c.set_title("(c) 이동 불변성: RoPE는 절대 위치를 옮겨도 점수가 그대로", fontsize=10.5)
    ax_c.set_ylim(0.0, max(additive_scores.max(), pe_dots.max()) + 14.0)
    ax_c.grid(alpha=0.25)
    ax_c.legend(fontsize=7.2, loc="upper left", framealpha=0.94)

    # ------------------------------------------------------------------ (d)
    kernel_schemes = probe["kernel_diagnostic"]["schemes"]
    diag = probe["kernel_diagnostic"]
    kernel_colors = {"sinusoidal": COLORS["sinusoidal"], "sinusoidal_block": COLORS["sinusoidal_block"],
                     "rope": COLORS["rope"]}
    kernel_labels = {"sinusoidal": "Sinusoidal (전차원 투영)",
                     "sinusoidal_block": "Sinusoidal (쌍별 블록)",
                     "rope": "RoPE"}
    for scheme in ("sinusoidal", "sinusoidal_block", "rope"):
        if scheme not in kernel_schemes:
            continue
        kernel = kernel_schemes[scheme]["kernel"]
        deltas = np.array([row["delta"] for row in kernel])
        means = np.array([row["mean"] for row in kernel])
        mins = np.array([row["min"] for row in kernel])
        maxs = np.array([row["max"] for row in kernel])
        color = kernel_colors[scheme]
        ax_d.plot(deltas, means, "-", color=color, lw=1.8,
                  label=f"{kernel_labels[scheme]} (mean, 정확도 {kernel_schemes[scheme]['accuracy'] * 100:.0f}%)")
        if scheme != "rope":
            ax_d.fill_between(deltas, mins, maxs, color=color, alpha=0.13,
                              label=f"{kernel_labels[scheme]} min~max")
    ax_d.axhline(0.0, color="#999999", lw=0.8)
    ax_d.annotate("RoPE: min = max, std 0\n(상대 위치만의 함수)",
                  xy=(2, kernel_schemes["rope"]["kernel"][2]["mean"]),
                  xytext=(7.5, 86.0), fontsize=8.0, color=COLORS["rope"],
                  arrowprops={"arrowstyle": "->", "color": COLORS["rope"], "lw": 0.9},
                  bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": "#cccccc", "alpha": 0.92})
    ax_d.annotate("Sinusoidal: 같은 delta라도\n절대 위치에 따라 ±40 이상 출렁",
                  xy=(2, kernel_schemes["sinusoidal"]["kernel"][2]["mean"]),
                  xytext=(11.5, -78.0), fontsize=8.0, color=COLORS["sinusoidal"],
                  arrowprops={"arrowstyle": "->", "color": COLORS["sinusoidal"], "lw": 0.9},
                  bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": "#cccccc", "alpha": 0.92})
    ax_d.set_xlabel("상대 오프셋 delta = i - j")
    ax_d.set_ylabel("점수  score(i, j)  (1/√d 스케일 후)")
    ax_d.set_title(f"(d) 학습된 점수 커널 (길이 {diag['length']}, offset {diag['offset']}, seed {diag['seed']})",
                   fontsize=10.5)
    ax_d.set_xlim(-0.5, diag["length"] - 0.5)
    ax_d.grid(alpha=0.25)
    ax_d.legend(fontsize=7.2, loc="upper right", framealpha=0.94, ncol=1)

    fig.tight_layout(pad=1.4, h_pad=2.8, w_pad=2.6)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def plot_training(data: dict, path: str) -> str:
    probe = data["offset_attention_experiment"]
    schemes = probe["schemes"]
    eval_lengths = probe["config"]["eval_lengths"]
    uniform_ref = probe["config"]["uniform_ce_reference"]

    fig, axes = plt.subplots(2, 2, figsize=(16.0, 11.2))
    ax_a, ax_b, ax_c, ax_d = axes[0][0], axes[0][1], axes[1][0], axes[1][1]

    # ------------------------------------------------------------------ (a)
    for scheme in SCHEME_ORDER:
        history = schemes[scheme]["history"]
        steps = np.array(history["steps"])
        ce_mean = np.array(history["ce_mean"])
        ce_std = np.array(history["ce_std"])
        color = COLORS[scheme]
        ax_a.plot(steps, ce_mean, "-", color=color, lw=1.7, label=f"{SCHEME_SHORT[scheme].replace(chr(10), ' ')}")
        ax_a.fill_between(steps, np.maximum(ce_mean - ce_std, 1e-4), ce_mean + ce_std, color=color, alpha=0.15)
    ax_a.axhline(uniform_ref["8"], color=COLORS["gray"], ls="--", lw=1.1)
    ax_a.text(430, uniform_ref["8"] * 1.15, f"균일 attention 기준선 {uniform_ref['8']:.3f}", fontsize=7.8,
              color=COLORS["gray"])
    ax_a.set_yscale("log")
    ax_a.set_ylim(1e-4, 4.0)
    ax_a.set_xlabel("학습 스텝 (길이 8, offset 2, 전체 위치 배치)")
    ax_a.set_ylabel("평균 교차 엔트로피 (로그)")
    ax_a.set_title("(a) 학습 곡선 — 길이 8에서는 네 방식이 정답 키를 찾는다 (none은 기준선)", fontsize=10.5)
    ax_a.grid(alpha=0.25, which="both")
    ax_a.legend(fontsize=7.4, loc="lower left", framealpha=0.94)

    # ------------------------------------------------------------------ (b)
    x = np.arange(len(eval_lengths))
    width = 0.16
    for index, scheme in enumerate(SCHEME_ORDER):
        evals = schemes[scheme]["eval"]
        values = []
        for length in eval_lengths:
            entry = evals.get(str(length))
            values.append(entry["ce_mean"] if entry is not None else np.nan)
        offset = (index - (len(SCHEME_ORDER) - 1) / 2.0) * width
        bars = ax_b.bar(x + offset, values, width, color=COLORS[scheme], label=SCHEME_SHORT[scheme].replace("\n", " "))
        for bar, value, length in zip(bars, values, eval_lengths):
            if np.isnan(value):
                ax_b.text(bar.get_x() + bar.get_width() / 2.0, 4e-4, "—", ha="center", va="bottom",
                          fontsize=8.6, color="#777777")
                continue
            if scheme == "rope":
                ax_b.text(bar.get_x() + bar.get_width() / 2.0, value * 1.35, f"{value:.3f}", ha="center",
                          va="bottom", fontsize=6.6, color=COLORS["rope"], rotation=0)
            if scheme == "sinusoidal" and length == 24:
                ax_b.text(bar.get_x() + bar.get_width() / 2.0, value * 1.18, f"{value:.2f}", ha="center",
                          va="bottom", fontsize=6.8, color=COLORS["sinusoidal"])
    ax_b.set_yscale("log")
    ax_b.set_ylim(3e-4, 30.0)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels([f"길이 {length}\n({'학습' if length == 8 else '외삽'})" for length in eval_lengths])
    ax_b.set_xlabel("평가 시퀀스 길이 (학습은 길이 8만)")
    ax_b.set_ylabel("평가 교차 엔트로피 (로그, 낮을수록 좋음)")
    ax_b.set_title("(b) 길이 외삽에서 갈라진다 — sinusoidal은 오히려 나빠진다", fontsize=10.5)
    ax_b.grid(axis="y", alpha=0.25, which="both")
    ax_b.legend(fontsize=7.0, loc="upper left", ncol=2, framealpha=0.94)
    ax_b.text(0.985, 0.97, "학습 절대 위치 표는\n길이 8 밖의 위치가 아예 없다 (—)",
              transform=ax_b.transAxes, fontsize=7.4, ha="right", va="top", color="#333333",
              bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": "#cccccc", "alpha": 0.93})

    # ------------------------------------------------------------------ (c)
    for index, scheme in enumerate(SCHEME_ORDER):
        evals = schemes[scheme]["eval"]
        values = []
        for length in eval_lengths:
            entry = evals.get(str(length))
            values.append(entry["accuracy_mean"] if entry is not None else np.nan)
        offset = (index - (len(SCHEME_ORDER) - 1) / 2.0) * width
        bars = ax_c.bar(x + offset, values, width, color=COLORS[scheme], label=SCHEME_SHORT[scheme].replace("\n", " "))
        for bar, value, length in zip(bars, values, eval_lengths):
            if np.isnan(value):
                ax_c.text(bar.get_x() + bar.get_width() / 2.0, 0.02, "—", ha="center", va="bottom",
                          fontsize=8.6, color="#777777")
                continue
            if length in (16, 32):
                ax_c.text(bar.get_x() + bar.get_width() / 2.0, value + 0.02, f"{value:.2f}", ha="center",
                          va="bottom", fontsize=6.6, color="#222222")
    ax_c.set_xticks(x)
    ax_c.set_xticklabels([f"길이 {length}\n({'학습' if length == 8 else '외삽'})" for length in eval_lengths])
    ax_c.set_ylim(0.0, 1.34)
    ax_c.set_xlabel("평가 시퀀스 길이")
    ax_c.set_ylabel("정답 키(i-offset) argmax 정확도")
    ax_c.set_title("(c) 정확도 — RoPE만 32길이까지 100% 유지 (시드 3개 평균)", fontsize=10.5)
    ax_c.grid(axis="y", alpha=0.25)
    ax_c.legend(fontsize=6.9, loc="upper center", ncol=5, framealpha=0.94, columnspacing=0.8, handlelength=1.4)

    # ------------------------------------------------------------------ (d)
    kernel_schemes = probe["kernel_diagnostic"]["schemes"]
    for scheme, marker in (("sinusoidal", "o"), ("sinusoidal_block", "s"), ("rope", "^")):
        if scheme not in kernel_schemes:
            continue
        rows = kernel_schemes[scheme]["accuracy_by_position"]
        positions = [row["query_position"] for row in rows]
        weights = [row["weight_on_target"] for row in rows]
        correct_count = sum(1 for row in rows if row["correct"])
        ax_d.plot(positions, weights, f"{marker}-", color=COLORS[scheme], lw=1.4, ms=3.2,
                  label=f"{'Sinusoidal (전차원)' if scheme == 'sinusoidal' else ('Sinusoidal (쌍별 블록)' if scheme == 'sinusoidal_block' else 'RoPE')} — {correct_count}/{len(rows)}")
    ax_d.axhline(1.0, color="#999999", ls=":", lw=0.9)
    ax_d.set_ylim(-0.04, 1.32)
    ax_d.set_xlim(min(positions) - 0.5, max(positions) + 0.5)
    ax_d.set_xlabel("질의 위치 i (길이 32)")
    ax_d.set_ylabel("정답 키(i-2)에 준 attention 가중치")
    ax_d.set_title("(d) 길이 32, 위치별 정답 키 가중치 (seed 0) — sinusoidal은 위치마다 1↔0", fontsize=10.5)
    ax_d.grid(alpha=0.25)
    ax_d.legend(fontsize=7.2, loc="center left", bbox_to_anchor=(0.01, 0.42), framealpha=0.94)
    ax_d.text(0.985, 0.985,
              "RoPE: 30/30 정확, 가중치 0.999 일정\n쌍별 블록 sinusoidal: 30/30, 가중치 0.54~1.0\n전차원 sinusoidal: 13/30, 위치에 따라 1 ↔ 0",
              transform=ax_d.transAxes, fontsize=7.4, ha="right", va="top", color="#333333",
              bbox={"boxstyle": "round,pad=0.32", "facecolor": "white", "edgecolor": "#cccccc", "alpha": 0.93})

    fig.tight_layout(pad=1.4, h_pad=2.8, w_pad=2.6)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def main() -> None:
    _set_korean_font()
    data = _load()
    os.makedirs(FIGURE_DIR, exist_ok=True)
    first = plot_properties(data, os.path.join(FIGURE_DIR, "day09_sinusoidal_rope_properties.png"))
    second = plot_training(data, os.path.join(FIGURE_DIR, "day09_offset_attention.png"))
    for path in (first, second):
        print(f"저장: {os.path.relpath(path, os.getcwd())}")


if __name__ == "__main__":
    main()
