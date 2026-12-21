"""Day 08 시각화 - 실험 결과(JSON)를 그림 두 장으로 그린다.

    figures/day08_bpe_compression.png
        (a) 어휘 크기(vocab_size) vs 압축률(bytes/token, 학습·평가) + 기준선
        (b) 한국어 vs 영어 글자당 토큰 수
        (c) 머지 수에 따른 학습 말뭉치 토큰 수 감소
        (d) 머지 단계별로 선택된 쌍의 빈도(로그)

    figures/day08_bpe_analysis.png
        (a) 평가 말뭉치 최빈 토큰 상위 12개
        (b) 토큰 순위-빈도(Zipf) 곡선과 상위 k개 커버리지
        (c) 토큰 길이(바이트) 분포: 어휘 vs 실제 사용량
        (d) 학습에서 본/못 본 조각·단어의 토큰 수

이 스크립트만 matplotlib(와 numpy)를 쓴다. 다른 파일은 표준 라이브러리만 사용한다.

    python3 -m pip install matplotlib
    python3 day08/plot_results.py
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
RESULT_PATH = os.path.join(HERE, "results", "day08_results.json")
FIGURE_DIR = os.path.join(HERE, "figures")

COLORS = {
    "train": "#1f6feb",
    "val": "#d1495b",
    "ko": "#d1495b",
    "en": "#1f6feb",
    "gray": "#666666",
    "char": "#2a9d5c",
    "word": "#e08b00",
    "tokens": "#1f6feb",
    "unseen": "#d1495b",
    "seen": "#1f6feb",
    "hangul": "#e08b00",
    "accent": "#7e57c2",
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


def _pct(value: float, digits: int = 1) -> str:
    return f"{value * 100:.{digits}f}%"


def plot_compression(data: dict, path: str) -> str:
    vocab_rows = data["vocab_experiment"]
    baselines = data["baseline_experiment"]
    dynamics = data["merge_dynamics_experiment"]

    merges_grid = [row["merges"] for row in vocab_rows]
    vocab_sizes = [row["vocab_size"] for row in vocab_rows]
    train_bt = [row["train_bytes_per_token"] for row in vocab_rows]
    val_bt = [row["val_bytes_per_token"] for row in vocab_rows]
    ko_tpc = [row["ko_tokens_per_char"] for row in vocab_rows]
    en_tpc = [row["en_tokens_per_char"] for row in vocab_rows]

    fig, axes = plt.subplots(2, 2, figsize=(16.0, 11.2))
    ax_a, ax_b, ax_c, ax_d = axes[0][0], axes[0][1], axes[1][0], axes[1][1]

    # ------------------------------------------------------------------ (a)
    ax_a.plot(vocab_sizes, train_bt, "o-", color=COLORS["train"], lw=1.8, ms=4.5,
              label="학습 말뭉치 (98,241B)")
    ax_a.plot(vocab_sizes, val_bt, "s-", color=COLORS["val"], lw=1.8, ms=4.5,
              label="평가 말뭉치 (10,737B)")
    ax_a.fill_between(vocab_sizes, val_bt, train_bt, color="#999999", alpha=0.18)

    byte_base = baselines["byte_level"]["val_bytes_per_token"]
    char_base = baselines["char_level"]["val_bytes_per_token"]
    word_base = baselines["word_level"]["val_bytes_per_token"]
    ax_a.axhline(byte_base, color=COLORS["gray"], ls=":", lw=1.2,
                 label=f"바이트 그대로 {byte_base:.3f}")
    ax_a.axhline(char_base, color=COLORS["char"], ls="--", lw=1.2,
                 label=f"문자 수준 {char_base:.3f} (OOV 0.04%)")
    ax_a.axhline(word_base, color=COLORS["word"], ls="-.", lw=1.2,
                 label=f"단어 수준 {word_base:.3f} (OOV 8.8%)")

    ax_a.annotate(f"{train_bt[-1]:.3f}", xy=(vocab_sizes[-1], train_bt[-1]),
                  xytext=(-46, 13), textcoords="offset points", fontsize=8.6,
                  color=COLORS["train"], fontweight="bold")
    ax_a.annotate(f"{val_bt[-1]:.3f}", xy=(vocab_sizes[-1], val_bt[-1]),
                  xytext=(-50, -27), textcoords="offset points", fontsize=8.6,
                  color=COLORS["val"], fontweight="bold")

    gap_small = train_bt[merges_grid.index(1200)] - val_bt[merges_grid.index(1200)]
    gap_large = train_bt[-1] - val_bt[-1]
    ax_a.annotate(
        f"학습-평가 갭\n1,200머지: {gap_small:.3f}\n3,000머지: {gap_large:.3f}",
        xy=(vocab_sizes[-1], (train_bt[-1] + val_bt[-1]) / 2.0),
        xytext=(1080, 3.78), textcoords="data", fontsize=8.0, color="#333333",
        arrowprops={"arrowstyle": "->", "color": "#777777", "lw": 0.9},
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": "#cccccc", "alpha": 0.92},
    )
    ax_a.set_xscale("log")
    ax_a.set_xticks([256, 512, 1024, 2048, 3256])
    ax_a.set_xticklabels(["256", "512", "1,024", "2,048", "3,256"])
    ax_a.minorticks_off()
    ax_a.set_xlabel("어휘 크기 (바이트 256 + 머지 수, 로그 눈금)")
    ax_a.set_ylabel("바이트/토큰 (높을수록 압축)")
    ax_a.set_title("(a) 어휘가 커질수록 압축률↑, 하지만 수익은 체감", fontsize=10.5)
    ax_a.set_ylim(0.8, 4.55)
    ax_a.grid(alpha=0.25)
    ax_a.legend(fontsize=7.5, loc="lower right", framealpha=0.94)

    # ------------------------------------------------------------------ (b)
    ax_b.plot(vocab_sizes, ko_tpc, "o-", color=COLORS["ko"], lw=1.8, ms=4.5, label="한국어 단어")
    ax_b.plot(vocab_sizes, en_tpc, "s-", color=COLORS["en"], lw=1.8, ms=4.5, label="영어 단어")
    ax_b.fill_between(vocab_sizes, en_tpc, ko_tpc, color=COLORS["ko"], alpha=0.08)
    ratio = ko_tpc[-1] / en_tpc[-1]
    ax_b.annotate(f"한국어 {ko_tpc[-1]:.3f}\n(글자당)", xy=(vocab_sizes[-1], ko_tpc[-1]),
                  xytext=(-92, 24), textcoords="offset points", fontsize=8.5,
                  color=COLORS["ko"], fontweight="bold")
    ax_b.annotate(f"영어 {en_tpc[-1]:.3f}", xy=(vocab_sizes[-1], en_tpc[-1]),
                  xytext=(-88, -18), textcoords="offset points", fontsize=8.5,
                  color=COLORS["en"], fontweight="bold")
    ax_b.annotate(f"3,000머지에서\n한국어가 {ratio:.2f}× 더 많은 토큰",
                  xy=(vocab_sizes[-1], (ko_tpc[-1] + en_tpc[-1]) / 2.0),
                  xytext=(760, 1.52), textcoords="data", fontsize=8.3, color="#333333",
                  arrowprops={"arrowstyle": "->", "color": "#777777", "lw": 0.9},
                  bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": "#cccccc", "alpha": 0.92})
    ax_b.axhline(3.0, color=COLORS["ko"], ls=":", lw=1.1, alpha=0.7)
    ax_b.axhline(1.0, color=COLORS["en"], ls=":", lw=1.1, alpha=0.7)
    ax_b.text(262, 3.06, "m=0: 한글 음절 = UTF-8 3바이트 → 3.0 토큰/글자", fontsize=7.6, color=COLORS["ko"])
    ax_b.text(262, 1.06, "m=0: ASCII 글자 = 1바이트 → 1.0 토큰/글자", fontsize=7.6, color=COLORS["en"])
    ax_b.set_xscale("log")
    ax_b.set_xticks([256, 512, 1024, 2048, 3256])
    ax_b.set_xticklabels(["256", "512", "1,024", "2,048", "3,256"])
    ax_b.minorticks_off()
    ax_b.set_xlabel("어휘 크기 (로그 눈금)")
    ax_b.set_ylabel("글자당 토큰 수 (낮을수록 압축)")
    ax_b.set_title(f"(b) 같은 어휘에서 한국어가 영어보다 {ratio:.2f}× 많은 토큰", fontsize=10.5)
    ax_b.set_ylim(0.0, 3.35)
    ax_b.grid(alpha=0.25)
    ax_b.legend(fontsize=8.0, loc="upper right", framealpha=0.94)

    # ------------------------------------------------------------------ (c)
    token_counts = dynamics["token_counts"]
    steps = list(range(len(token_counts)))
    ax_c.plot(steps, token_counts, color=COLORS["tokens"], lw=1.8)
    markers = [0, 50, 100, 200, 400, 800, 1200, 1600, 2000, 3000]
    markers = [m for m in markers if m < len(token_counts)]
    ax_c.scatter([steps[m] for m in markers], [token_counts[m] for m in markers],
                 color=COLORS["val"], s=22, zorder=5)
    offsets = {0: (10, -12), 50: (8, 18), 400: (-8, 24), 1200: (-36, 28), 3000: (-58, 26)}
    for m in markers:
        if m in offsets:
            dx, dy = offsets[m]
            ax_c.annotate(f"{token_counts[m]:,}", xy=(steps[m], token_counts[m]),
                          xytext=(dx, dy), textcoords="offset points", fontsize=8.3,
                          color="#222222", fontweight="bold")
    ax_c.annotate("0머지: 98,241 토큰 (바이트 그대로)", xy=(0, token_counts[0]), xytext=(8, 6),
                  textcoords="offset points", fontsize=7.8, color="#444444")
    ax_c.set_xlabel("머지 수 (학습한 순서)")
    ax_c.set_ylabel("학습 말뭉치 토큰 수")
    ax_c.set_title("(c) 머지가 쌓이며 학습 토큰 98,241 → 29,186 (3.37배)", fontsize=10.5)
    ax_c.set_xlim(-40, len(steps) + 40)
    ax_c.set_ylim(0, max(token_counts) * 1.08)
    ax_c.grid(alpha=0.25)

    # ------------------------------------------------------------------ (d)
    merge_counts = dynamics["merge_counts"]
    merge_steps = list(range(1, len(merge_counts) + 1))
    ax_d.plot(merge_steps, merge_counts, color=COLORS["accent"], lw=1.4)
    ax_d.set_yscale("log")
    ax_d.axhline(dynamics.get("min_frequency", 2), color=COLORS["gray"], ls="--", lw=1.1)
    ax_d.text(40, 2.15, "min_frequency = 2 — 쌍 빈도가 2보다 작으면 멈춤", fontsize=7.8, color=COLORS["gray"])

    milestone_points = {rec["step"]: rec["count"] for rec in dynamics["milestones"]}
    callouts = [(1, (44, -8)), (50, (10, 16)), (400, (-2, 22)), (1200, (-38, 24)), (3000, (-44, 24))]
    for step, (dx, dy) in callouts:
        if step in milestone_points and step <= len(merge_counts):
            count = milestone_points[step]
            ax_d.scatter([step], [count], color=COLORS["val"], s=24, zorder=5)
            ax_d.annotate(f"{step}번째: {count:,}", xy=(step, count), xytext=(dx, dy),
                          textcoords="offset points", fontsize=8.1, color="#222222",
                          arrowprops={"arrowstyle": "-", "color": "#999999", "lw": 0.7})
    ax_d.set_xlabel("머지 단계")
    ax_d.set_ylabel("선택한 쌍의 빈도 (로그 눈금)")
    ax_d.set_title("(d) 머지가 갈수록 희귀한 쌍 선택 — 2,310 → 2", fontsize=10.5)
    ax_d.set_xlim(-40, len(merge_steps) + 60)
    ax_d.set_ylim(1.5, max(merge_counts) * 1.6)
    ax_d.grid(alpha=0.25, which="both")

    fig.tight_layout(pad=1.4, h_pad=2.8, w_pad=2.6)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def _merge_bin(values: list[int], cutoff: int = 9) -> tuple[list[float], list[str]]:
    """길이 1..cutoff와 cutoff+1 이상 합치기를 구분한다."""
    tail = sum(values[cutoff:]) if len(values) > cutoff else 0
    bins = [float(value) for value in values[:cutoff]] + [float(tail)]
    labels = [str(index) for index in range(1, cutoff + 1)] + [f"{cutoff + 1}+"]
    return bins, labels


def plot_analysis(data: dict, path: str) -> str:
    usage = data["usage_experiment"]
    val_tokens = usage["val_tokens"]

    fig, axes = plt.subplots(2, 2, figsize=(16.0, 11.2))
    ax_a, ax_b, ax_c, ax_d = axes[0][0], axes[0][1], axes[1][0], axes[1][1]

    # ------------------------------------------------------------------ (a)
    top_tokens = usage["top_tokens"][:15][::-1]
    labels = [repr(item["text"]) for item in top_tokens]
    counts = [item["count"] for item in top_tokens]
    colors = [
        COLORS["hangul"] if any("\uac00" <= ch <= "\ud7a3" for ch in item["text"]) else COLORS["tokens"]
        for item in top_tokens
    ]
    bars = ax_a.barh(range(len(top_tokens)), counts, color=colors, height=0.72)
    for index, (bar, item) in enumerate(zip(bars, top_tokens)):
        ax_a.text(bar.get_width() + max(counts) * 0.012, bar.get_y() + bar.get_height() / 2.0,
                  f"{item['count']} ({_pct(item['share'], 2)})", va="center", fontsize=8.0, color="#222222")
    ax_a.set_yticks(range(len(top_tokens)))
    ax_a.set_yticklabels(labels, fontsize=8.0)
    ax_a.set_xlim(0, max(counts) * 1.30)
    ax_a.set_xlabel("평가 말뭉치에서의 등장 횟수")
    ax_a.set_title(f"(a) 최빈 토큰 상위 15개 (총 {val_tokens:,}토큰) — 주황: 한글 토큰", fontsize=10.5)
    ax_a.grid(axis="x", alpha=0.25)

    # ------------------------------------------------------------------ (b)
    rank_curve = usage["rank_frequency"]
    ranks = np.arange(1, len(rank_curve) + 1)
    ax_b.plot(ranks, rank_curve, color=COLORS["tokens"], lw=1.6, marker="o", ms=2.2, label="실제 빈도")
    slope = usage["zipf_slope"]
    if slope is not None and rank_curve:
        reference = rank_curve[0] * (ranks ** slope)
        ax_b.plot(ranks, reference, color=COLORS["val"], ls="--", lw=1.3,
                  label=f"멱법칙 slope = {slope:.3f}")
    ax_b.set_xscale("log")
    ax_b.set_yscale("log")
    ax_b.set_xlabel("빈도 순위 (1~200, 로그)")
    ax_b.set_ylabel("등장 횟수 (로그)")
    ax_b.set_title("(b) 토큰 빈도 순위-빈도 (Zipf): 소수 토큰이 대부분을 덮는다", fontsize=10.5)
    coverage = {item["k"]: item for item in usage["coverage"]}
    covered_lines = ["상위 k개 토큰 커버리지"]
    for k in (10, 100, 500, 1000):
        if k in coverage:
            covered_lines.append(f"  k={k:,}: {_pct(coverage[k]['coverage'])}")
    covered_lines.append(f"사용된 토큰 종류: {usage['unique_tokens_used']:,}/{usage['vocab_size']:,}")
    ax_b.text(0.02, 0.04, "\n".join(covered_lines), transform=ax_b.transAxes, fontsize=7.9,
              va="bottom", ha="left",
              bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#cccccc", "alpha": 0.93})
    ax_b.grid(alpha=0.25, which="both")
    ax_b.legend(fontsize=8.0, loc="upper right", framealpha=0.94)

    # ------------------------------------------------------------------ (c)
    cutoff = 9
    vocab_bins, bin_labels = _merge_bin(usage["vocab_length_histogram"], cutoff)
    usage_bins, _ = _merge_bin(usage["usage_length_histogram"], cutoff)
    vocab_total = sum(vocab_bins)
    usage_total = sum(usage_bins)
    vocab_share = [value / vocab_total * 100.0 for value in vocab_bins]
    usage_share = [value / usage_total * 100.0 for value in usage_bins]
    positions = np.arange(len(bin_labels))
    width = 0.38
    ax_c.bar(positions - width / 2.0, vocab_share, width, color=COLORS["train"], label="어휘 전체 (3,256개)")
    ax_c.bar(positions + width / 2.0, usage_share, width, color=COLORS["val"], label="평가 사용량 (3,371토큰)")
    ax_c.set_xticks(positions)
    ax_c.set_xticklabels(bin_labels)
    ax_c.set_xlabel("토큰 길이 (바이트)")
    ax_c.set_ylabel("비율 (%)")
    long_vocab = sum(vocab_share[cutoff:])
    long_usage = sum(usage_share[cutoff:])
    ax_c.set_title("(c) 어휘는 긴 토큰을 품지만 실제 사용은 짧은 토큰에 쏠린다", fontsize=10.5)
    ax_c.text(0.98, 0.95,
              f"10바이트 이상 비율\n어휘: {long_vocab:.1f}%  vs  사용: {long_usage:.1f}%",
              transform=ax_c.transAxes, fontsize=8.4, ha="right", va="top",
              bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#cccccc", "alpha": 0.93})
    ax_c.grid(axis="y", alpha=0.25)
    ax_c.legend(fontsize=8.0, loc="upper right", bbox_to_anchor=(0.98, 0.78), framealpha=0.94)

    # ------------------------------------------------------------------ (d)
    chunk_stats = usage["chunk_stats"]
    word_stats = usage["word_stats"]
    bars_info = [
        ("조각 · 학습에 있음", chunk_stats["seen"]["tokens_per_chunk"], COLORS["seen"]),
        ("조각 · 처음 봄", chunk_stats["unseen"]["tokens_per_chunk"], COLORS["unseen"]),
        ("한국어 단어 · 학습에 있음", word_stats["ko_seen"]["tokens_per_word"], COLORS["seen"]),
        ("한국어 단어 · 처음 봄", word_stats["ko_unseen"]["tokens_per_word"], COLORS["unseen"]),
        ("영어 단어 · 학습에 있음", word_stats["en_seen"]["tokens_per_word"], COLORS["seen"]),
        ("영어 단어 · 처음 봄", word_stats["en_unseen"]["tokens_per_word"], COLORS["unseen"]),
    ]
    bar_labels = [item[0] for item in bars_info][::-1]
    bar_values = [item[1] for item in bars_info][::-1]
    bar_colors = [item[2] for item in bars_info][::-1]
    bars = ax_d.barh(range(len(bar_values)), bar_values, color=bar_colors, height=0.68)
    for bar, value in zip(bars, bar_values):
        ax_d.text(bar.get_width() + max(bar_values) * 0.015, bar.get_y() + bar.get_height() / 2.0,
                  f"{value:.3f}", va="center", fontsize=8.4, color="#222222")
    ax_d.set_yticks(range(len(bar_values)))
    ax_d.set_yticklabels(bar_labels, fontsize=8.4)
    ax_d.set_xlim(0, max(bar_values) * 1.45)
    ax_d.set_xlabel("단위당 토큰 수 (토큰/조각, 토큰/단어)")
    ax_d.set_title("(d) 처음 보는 조각·단어일수록 토큰이 더 든다 (<unk>는 0개)", fontsize=10.5)
    chunk_total_tokens = chunk_stats["seen"]["tokens"] + chunk_stats["unseen"]["tokens"]
    chunk_types_total = chunk_stats["seen"]["chunk_types"] + chunk_stats["unseen"]["chunk_types"]
    ko_words_total = word_stats["ko_seen"]["words"] + word_stats["ko_unseen"]["words"]
    en_words_total = word_stats["en_seen"]["words"] + word_stats["en_unseen"]["words"]
    note = (
        "처음 본 것의 비중\n"
        f"· 조각: 종류 {chunk_stats['unseen']['chunk_types']}/{chunk_types_total} "
        f"({_pct(chunk_stats['unseen']['chunk_types'] / chunk_types_total)}), "
        f"토큰 {_pct(chunk_stats['unseen']['tokens'] / chunk_total_tokens)}\n"
        f"· 한국어 단어: 종류 {word_stats['ko_unseen']['words']}/{ko_words_total} "
        f"({_pct(word_stats['ko_unseen']['words'] / ko_words_total)}), "
        f"토큰 {_pct(word_stats['ko_unseen']['share_of_language_tokens'])}\n"
        f"· 영어 단어: 종류 {word_stats['en_unseen']['words']}/{en_words_total} "
        f"({_pct(word_stats['en_unseen']['words'] / en_words_total)}), "
        f"토큰 {_pct(word_stats['en_unseen']['share_of_language_tokens'])}"
    )
    ax_d.text(0.985, 0.97, note, transform=ax_d.transAxes, fontsize=7.7, ha="right", va="top",
              bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#cccccc", "alpha": 0.93})
    ax_d.grid(axis="x", alpha=0.25)

    fig.tight_layout(pad=1.4, h_pad=2.8, w_pad=2.6)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def main() -> None:
    _set_korean_font()
    data = _load()
    os.makedirs(FIGURE_DIR, exist_ok=True)
    first = plot_compression(data, os.path.join(FIGURE_DIR, "day08_bpe_compression.png"))
    second = plot_analysis(data, os.path.join(FIGURE_DIR, "day08_bpe_analysis.png"))
    for path in (first, second):
        print(f"저장: {os.path.relpath(path, os.getcwd())}")


if __name__ == "__main__":
    main()
