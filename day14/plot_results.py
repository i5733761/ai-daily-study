"""Day 14 시각화 - 실험 결과(JSON)를 그림 두 장으로 그린다.

    figures/day14_flashatt_online_softmax.png
        (a) 키 타일 수 M에 따른 재척도 횟수/행: 측정 vs 조화수 H_M − 1 기대값 vs 최악(M−1)
        (b) exp 오버플로: q_scale에 따른 naive 실패 행 비율(막대)과 최대 점수(선) + 문턱 709.78
        (c) rescale=False 버그 재현: 재척도 생략 시 상대 L2 오차(막대)와 재척도 횟수(선)
        (d) 타일 어텐션 등가성: (N, B, causal) 격자에서 dense 대비 최대 절대 오차

    figures/day14_flashatt_tiling_io.png
        (a) causal 타일 건너뛰기: 계산한 타일 비율 vs N (블록 크기별)
        (b) HBM 트래픽 vs N (log-log): 표준 vs FlashAttention (d=64/128, causal 포함)
        (c) 작업 공간: 표준 S+P 행렬 vs SRAM 타일 (log-log)
        (d) IO 비율 vs 블록 크기 (d=128, N=16384): SRAM 예산에 드는 타일 표시

이 스크립트만 matplotlib(와 numpy)를 쓴다. 다른 파일은 표준 라이브러리만 사용한다.

    python3 -m pip install matplotlib
    python3 day14/plot_results.py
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
RESULT_PATH = os.path.join(HERE, "results", "day14_results.json")
FIGURE_DIR = os.path.join(HERE, "figures")

COLORS = {
    "measured": "#1f6feb",
    "harmonic": "#2a9d8f",
    "worst": "#d1495b",
    "standard": "#6b7280",
    "flash64": "#1f6feb",
    "flash128": "#e08b00",
    "causal": "#2a9d5c",
    "tile": "#9b5de5",
    "bug": "#d1495b",
    "gray": "#666666",
    "light": "#b8c4d6",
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
    ax.set_title(title, fontsize=12.0, pad=8)
    ax.grid(alpha=0.25, linestyle="--", linewidth=0.7)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------------------
# 그림 1: online softmax — 재척도 · 안정성 · 등가성
# ---------------------------------------------------------------------------
def plot_online_softmax(data: dict, path: str) -> str:
    rs = data["rescaling"]
    st = data["stability"]
    ex = data["exactness"]

    fig, axes = plt.subplots(2, 2, figsize=(16.0, 11.6))

    # (a) 재척도 횟수 vs 키 타일 수
    ax = axes[0][0]
    rows = sorted(rs["rows"], key=lambda r: r["key_blocks"])
    ms = [r["key_blocks"] for r in rows]
    meas = [r["mean_rescale_events"] for r in rows]
    pred = [r["harmonic_prediction"] for r in rows]
    ax.plot(ms, meas, marker="o", color=COLORS["measured"], linewidth=2.2, markersize=6,
            label="측정 평균 (행당 재척도 횟수)")
    ax.plot(ms, pred, linestyle="--", color=COLORS["harmonic"], linewidth=1.8,
            label="기대값 H_M − 1 (무작위 순서)")
    grid_m = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
    h = np.cumsum([1.0 / i for i in range(1, 513)])
    ax.plot(grid_m[1:], [h[m - 1] - 1.0 for m in grid_m[1:]], color=COLORS["harmonic"], linewidth=0.9, alpha=0.5)
    ax.plot(grid_m[1:], [m - 1 for m in grid_m[1:]], linestyle=":", color=COLORS["worst"], linewidth=1.8,
            label="최악 (타일마다 새 최댓값): M − 1")
    scen = {s["order"]: s for s in rs["order_scenarios"]}
    if "aligned_ascending" in scen:
        worst = scen["aligned_ascending"]
        ax.scatter([worst["key_blocks"]], [worst["mean_rescale_events"]], marker="X", s=110,
                   color=COLORS["worst"], zorder=5, label="구성한 최악 순서 (aligned)")
        ax.annotate(f"aligned: {worst['mean_rescale_events']:.0f}/{worst['max_possible']}",
                    xy=(worst["key_blocks"], worst["mean_rescale_events"]),
                    xytext=(worst["key_blocks"] * 0.30, worst["mean_rescale_events"] * 1.10),
                    fontsize=8.2, color=COLORS["worst"])
    at32 = next((r for r in rows if r["block_k"] == rs["config"]["order_block"]), None)
    if at32 is not None:
        ax.annotate(
            f"M=32 (B=16): 측정 {at32['mean_rescale_events']:.2f} · 기대 {at32['harmonic_prediction']:.2f}\n"
            f"random {scen['random']['mean_rescale_events']:.2f} · norm↑ {scen['norm_ascending']['mean_rescale_events']:.2f} · "
            f"norm↓ {scen['norm_descending']['mean_rescale_events']:.2f}",
            xy=(32, at32["mean_rescale_events"]),
            xytext=(0.42, 0.08),
            textcoords="axes fraction",
            fontsize=8.0,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#bbbbbb", alpha=0.92),
        )
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("키 타일 수 M (= N / block_k, N=512)")
    ax.set_ylabel("행당 재척도 횟수 (평균, log)")
    ax.legend(fontsize=7.8, loc="upper left")
    _style(ax, "(a) online softmax 재척도는 블록마다가 아니라 O(log M)번만 일어난다")

    # (b) exp 오버플로
    ax = axes[0][1]
    srows = st["rows"]
    xs = np.arange(len(srows))
    failed_pct = [r["unstable_failed_fraction"] * 100.0 for r in srows]
    bars = ax.bar(xs, failed_pct, color=COLORS["worst"], alpha=0.80, width=0.68,
                  label="naive(최댓값 빼기 없음) 실패 행 비율")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{r['q_scale']:g}" for r in srows], fontsize=7.4, rotation=45)
    ax.set_xlabel("Q 배율 q_scale (Q = q_scale · N(0,1), K ~ N(0,1), d=32)")
    ax.set_ylabel("실패(NaN) 행 비율 (%)", color=COLORS["worst"])
    ax.set_ylim(0, 105)

    ax2 = ax.twinx()
    ax2.plot(xs, [r["max_logit"] for r in srows], marker="o", color="#264653", linewidth=2.0,
             label="최대 점수 (max logit)")
    ax2.axhline(st["config"]["overflow_threshold"], linestyle="--", color=COLORS["gray"], linewidth=1.4,
                label="exp 오버플로 문턱 log(DBL_MAX) ≈ 709.78")
    ax2.set_yscale("log")
    ax2.set_ylabel("최대 점수 (log)", color="#264653")
    ax2.grid(False)
    first_fail = next((r for r in srows if r["unstable_failed_rows"] > 0), None)
    if first_fail is not None:
        idx = srows.index(first_fail)
        ax.annotate(
            f"q_scale={first_fail['q_scale']:g}: 최대 점수 {first_fail['max_logit']:.0f} → {first_fail['unstable_failed_rows']}/{st['config']['n']}행 NaN",
            xy=(idx, first_fail["unstable_failed_fraction"] * 100.0),
            xytext=(0.50, 0.24),
            textcoords="axes fraction",
            fontsize=8.0,
            arrowprops=dict(arrowstyle="->", color=COLORS["gray"], linewidth=1.0),
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#bbbbbb", alpha=0.92),
        )
    max_tiled = max(r["tiled_max_abs_error"] for r in srows)
    ax.text(0.02, 0.97,
            f"online tiled · 안정 dense: 모든 q_scale에서 NaN 0행\n최대 절대 오차 {max_tiled:.2e}",
            transform=ax.transAxes, ha="left", va="top", fontsize=8.0,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#bbbbbb", alpha=0.92))
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.4, loc="lower left", bbox_to_anchor=(0.30, 0.02))
    _style(ax, "(b) 최댓값을 빼지 않으면 점수가 709.78을 넘는 순간 softmax가 NaN이 된다")

    # (c) rescale=False 버그 재현
    ax = axes[1][0]
    ab = rs["ablation_no_rescale"]
    xs = np.arange(len(ab))
    rel = [r["relative_l2_error"] for r in ab]
    ax.bar(xs, rel, color=COLORS["bug"], alpha=0.82, width=0.62, label="rescale=False 상대 L2 오차")
    for i, r in enumerate(ab):
        ax.text(i, r["relative_l2_error"] + 0.008, f"{r['relative_l2_error']:.3f}", ha="center", va="bottom", fontsize=8.2)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"B={r['block_k']}" for r in ab])
    ax.set_xlabel("키 타일 크기 block_k (N=512)")
    ax.set_ylabel("dense 대비 상대 L2 오차")
    ax.set_ylim(0, 0.56)
    ax2 = ax.twinx()
    ax2.plot(xs, [r["rescale_events_mean"] for r in ab], marker="s", color=COLORS["harmonic"], linewidth=2.0,
             label="행당 재척도 횟수 (rescaling을 뺀 실행)")
    ax2.set_ylabel("행당 재척도 횟수", color=COLORS["harmonic"])
    ax2.grid(False)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.8, loc="upper right")
    ax.annotate("B=N: 타일 하나 → 재척도 0회 → 버그도 안 드러남(오차 0)",
                xy=(len(ab) - 1, 0.0), xytext=(len(ab) - 2.55, 0.40), fontsize=8.0,
                arrowprops=dict(arrowstyle="->", color=COLORS["gray"], linewidth=1.0),
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#bbbbbb", alpha=0.92))
    _style(ax, "(c) m만 올리고 이전 누적에 exp(m_old − m_new)를 곱하지 않으면 출력이 틀어진다")

    # (d) 등가성
    ax = axes[1][1]
    blocks = ex["config"]["blocks"]
    n_list = ex["config"]["n_list"]
    n_colors = {n_list[0]: "#8d99ae", n_list[1]: COLORS["harmonic"], n_list[-1]: COLORS["measured"]}
    bx = {b: i for i, b in enumerate(blocks)}
    for n in n_list:
        for causal, marker, ls in ((False, "o", "-"), (True, "s", "--")):
            ys = []
            for b in blocks:
                row = next(r for r in ex["rows"] if r["n"] == n and r["block"] == b and r["causal"] == causal)
                ys.append(row["max_abs_error"])
            ax.plot(range(len(blocks)), ys, marker=marker, linestyle=ls, color=n_colors[n],
                    linewidth=1.7, markersize=5.5, alpha=0.9,
                    label=f"N={n} · causal={'예' if causal else '아니오'}")
    ax.set_yscale("log")
    ax.set_xticks(range(len(blocks)))
    ax.set_xticklabels([f"B={b}" for b in blocks])
    ax.set_xlabel("타일 크기 B (= block_q = block_k)")
    ax.set_ylabel("dense 대비 최대 절대 오차 (log)")
    ax.set_ylim(1e-16, 3e-15)
    ax.text(0.02, 0.04,
            f"전체 {ex['cases']}케이스 · 최대 절대 오차 {ex['overall_max_abs_error']:.2e}\n"
            f"최대 상대 L2 오차 {ex['overall_max_relative_l2_error']:.2e} · NaN 0건\n"
            f"online softmax l 상대오차 최대 {max(r['l_rel_error'] for r in ex['softmax_stats_check']):.2e}",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=8.0,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#bbbbbb", alpha=0.92))
    ax.legend(fontsize=7.3, loc="upper right", ncol=2)
    _style(ax, "(d) 타일 어텐션은 근사가 아니다 — dense와 기계 정밀도(1e−16) 차이")

    fig.tight_layout(pad=1.4, h_pad=2.9, w_pad=2.6)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# 그림 2: causal 타일 건너뛰기 · HBM IO · 작업 공간
# ---------------------------------------------------------------------------
def plot_tiling_io(data: dict, path: str) -> str:
    cs = data["causal"]
    ioo = data["io"]

    fig, axes = plt.subplots(2, 2, figsize=(16.0, 11.6))

    # (a) causal 타일 건너뛰기
    ax = axes[0][0]
    blocks = cs["config"]["blocks"]
    n_list = cs["config"]["n_list"]
    block_colors = {16: "#8d99ae", 32: COLORS["harmonic"], 64: COLORS["measured"], 128: COLORS["worst"]}
    for b in blocks:
        rows = sorted([r for r in cs["sweep"] if r["block"] == b], key=lambda r: r["n"])
        ax.plot([r["n"] for r in rows], [r["computed_tile_fraction"] * 100.0 for r in rows],
                marker="o", color=block_colors.get(b, "#333333"), linewidth=2.0, markersize=5.5,
                label=f"B={b}")
    ax.axhline(50.0, linestyle="--", color=COLORS["gray"], linewidth=1.4, label="이론 하한 50% (N→∞)")
    focus = next((r for r in cs["sweep"] if r["n"] == 1024 and r["block"] == 64), None)
    if focus is not None:
        ax.annotate(
            f"N=1024, B=64: {focus['tiles_computed']}/{focus['tiles_grid']} 타일 ({focus['computed_tile_fraction'] * 100:.1f}%)\n"
            f"마스크 낭비 {focus['masked_waste_fraction'] * 100:.1f}% (원소 단위)",
            xy=(1024, focus["computed_tile_fraction"] * 100.0),
            xytext=(260, 60.0), fontsize=8.0,
            arrowprops=dict(arrowstyle="->", color=COLORS["gray"], linewidth=1.0),
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#bbbbbb", alpha=0.92),
        )
    ax.set_xscale("log", base=2)
    ax.set_xlabel("시퀀스 길이 N")
    ax.set_ylabel("계산한 타일 비율 (%) — 격자 대비")
    ax.set_ylim(45, 105)
    ax.legend(fontsize=7.8, loc="upper right", ncol=2)
    _style(ax, "(a) causal이면 대각선 위 타일을 통째로 건너뛴다 — 타일 수 ~ 절반")

    # (b) HBM 트래픽 vs N
    ax = axes[0][1]
    table = ioo["table"]
    for d, color in ((64, COLORS["flash64"]), (128, COLORS["flash128"])):
        rows = sorted([r for r in table if r["head_dim"] == d], key=lambda r: r["n"])
        ns = [r["n"] for r in rows]
        ax.plot(ns, [r["standard_total_bytes"] / 2**20 for r in rows], linestyle=":", color=color, linewidth=1.4, alpha=0.9)
        ax.plot(ns, [r["flash_total_bytes"] / 2**20 for r in rows], marker="o", color=color, linewidth=2.2,
                markersize=5.0, label=f"Flash · d={d} · B={rows[0]['block']}")
        ax.plot(ns, [r["flash_causal_total_bytes"] / 2**20 for r in rows], marker="s", linestyle="--",
                color=color, linewidth=1.6, markersize=4.5, alpha=0.85,
                label=f"Flash causal · d={d}")
    std_rows = sorted([r for r in table if r["head_dim"] == 128], key=lambda r: r["n"])
    ax.plot([r["n"] for r in std_rows], [r["standard_total_bytes"] / 2**20 for r in std_rows],
            marker="^", color=COLORS["standard"], linewidth=2.0, markersize=5.0,
            label="표준 어텐션 (S·P를 HBM에 물질화)")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("시퀀스 길이 N (fp16)")
    ax.set_ylabel("HBM 트래픽 (MiB, log)")
    b64 = next(r for r in table if r["head_dim"] == 64 and r["n"] == 16384)
    b128 = next(r for r in table if r["head_dim"] == 128 and r["n"] == 16384)
    ax.annotate(f"N=16384 · d=64: 비율 {b64['ratio_flash_over_standard']:.2f}×",
                xy=(16384, b64["flash_total_bytes"] / 2**20), xytext=(1500, 3000), fontsize=8.2,
                color=COLORS["flash64"],
                arrowprops=dict(arrowstyle="->", color=COLORS["flash64"], linewidth=1.0))
    ax.annotate(f"N=16384 · d=128: 비율 {b128['ratio_flash_over_standard']:.2f}×\n(타일 64×64 → KV 재읽기↑)",
                xy=(16384, b128["flash_total_bytes"] / 2**20), xytext=(1100, 1.5), fontsize=8.2,
                color=COLORS["flash128"],
                arrowprops=dict(arrowstyle="->", color=COLORS["flash128"], linewidth=1.0))
    ax.legend(fontsize=7.2, loc="upper left")
    _style(ax, "(b) HBM 트래픽 산술 — d=64는 4배, d=128은 타일이 작아 이득이 사라진다")

    # (c) 작업 공간
    ax = axes[1][0]
    for d, color in ((64, COLORS["flash64"]), (128, COLORS["flash128"])):
        rows = sorted([r for r in table if r["head_dim"] == d], key=lambda r: r["n"])
        ns = [r["n"] for r in rows]
        ax.plot(ns, [r["standard_workspace_bytes"] / 1024.0 for r in rows], linestyle="--", color=COLORS["standard"],
                linewidth=2.0, marker="^", markersize=4.5,
                label="표준: S + P 행렬 (N×N 두 장, fp16)" if d == 64 else None)
        ax.plot(ns, [r["flash_tile_workspace_bytes"] / 1024.0 for r in rows], marker="o", color=color,
                linewidth=2.2, markersize=5.0, label=f"Flash: SRAM 점수 타일 (d={d}, B={rows[0]['block']})")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("시퀀스 길이 N")
    ax.set_ylabel("작업 공간 (KiB, log) — 헤드 1개 기준")
    ax.annotate("N=16384: 1,048,576 KiB (1 GiB) vs 8 KiB (d=128 타일)",
                xy=(16384, 1024.0), xytext=(600, 200.0), fontsize=8.2,
                arrowprops=dict(arrowstyle="->", color=COLORS["gray"], linewidth=1.0),
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#bbbbbb", alpha=0.92))
    ax.legend(fontsize=7.6, loc="upper left")
    _style(ax, "(c) O(N²) → O(Bq·Bk): 작업 공간은 N과 무관하게 SRAM 타일 하나")

    # (d) IO 비율 vs 블록 크기
    ax = axes[1][1]
    sweep = ioo["block_sweep"]
    xs = np.arange(len(sweep))
    ratios = [r["ratio_flash_over_standard"] for r in sweep]
    colors = [COLORS["flash128"] if r["fits_sram"] else COLORS["light"] for r in sweep]
    bars = ax.bar(xs, ratios, color=colors, edgecolor=COLORS["flash128"], width=0.62,
                  hatch="", label="SRAM 예산(100 KiB)에 드는 타일")
    for i, r in enumerate(sweep):
        if not r["fits_sram"]:
            bars[i].set_hatch("///")
        ax.text(i, r["ratio_flash_over_standard"] + 0.06, f"{r['ratio_flash_over_standard']:.2f}×",
                ha="center", va="bottom", fontsize=8.2)
    ax.axhline(1.0, linestyle="--", color=COLORS["gray"], linewidth=1.4, label="표준 어텐션 = 1.0×")
    d64 = next(r for r in table if r["head_dim"] == 64 and r["n"] == 16384)
    ax.axhline(d64["ratio_flash_over_standard"], linestyle=":", color=COLORS["flash64"], linewidth=1.6,
               label=f"참고: d=64 최적 타일(B=128) = {d64['ratio_flash_over_standard']:.2f}×")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"B={r['block']}\n{r['sram_tile_bytes'] / 1024:.0f} KiB" for r in sweep])
    ax.set_xlabel("타일 크기 B (d=128, N=16384, fp16) — SRAM 필요량")
    ax.set_ylabel("Flash / 표준 HBM 트래픽 비율")
    ax.set_ylim(0, 4.4)
    ax.annotate("빗금 = SRAM 예산 초과 (B=128: 112 KiB)\n실제로는 쓰지 못하는 타일",
                xy=(len(sweep) - 2, 0.5), xytext=(0.6, 2.9), fontsize=8.0,
                arrowprops=dict(arrowstyle="->", color=COLORS["gray"], linewidth=1.0),
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#bbbbbb", alpha=0.92))
    ax.legend(fontsize=7.4, loc="upper right")
    _style(ax, "(d) 타일을 키우면 KV 재읽기가 줄지만 SRAM 예산이 상한을 만든다")

    fig.tight_layout(pad=1.4, h_pad=2.9, w_pad=2.6)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def main() -> None:
    _set_korean_font()
    os.makedirs(FIGURE_DIR, exist_ok=True)
    data = _load()
    p1 = plot_online_softmax(data, os.path.join(FIGURE_DIR, "day14_flashatt_online_softmax.png"))
    p2 = plot_tiling_io(data, os.path.join(FIGURE_DIR, "day14_flashatt_tiling_io.png"))
    print("저장:", p1)
    print("저장:", p2)


if __name__ == "__main__":
    main()
