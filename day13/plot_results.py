"""Day 13 시각화 - 실험 결과(JSON)를 그림 두 장으로 그린다.

    figures/day13_paged_memory.png
        (a) 블록 크기별 내부 단편화(낭비 슬롯 %) vs Naive 예약(최대 길이·p95) 낭비율
        (b) KV 슬롯 사용 분해: Naive 예약 vs Paged(B=64/16/8) — 토큰이 든 슬롯 + 낭비 슬롯
        (c) 시스템 프롬프트 공유(N=256): 공유 없음 vs fork 블록 공유 (블록 수, log 축)
        (d) 프롬프트 fork 후 k갈래 병렬 생성: 독립 저장 vs fork+COW

    figures/day13_continuous_batching.png
        (a) 오프라인: max_batch별 스텝당 토큰(throughput) — static vs continuous vs 이상선
        (b) 오프라인: 슬롯 점유율 — static vs continuous
        (c) 오프라인 max_batch=16: 요청별 지연 시간 분포(백분위 곡선)
        (d) 온라인(포아송 도착): 완료 요청 누적 곡선 — static vs continuous

이 스크립트만 matplotlib(와 numpy)를 쓴다. 다른 파일은 표준 라이브러리만 사용한다.

    python3 -m pip install matplotlib
    python3 day13/plot_results.py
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
RESULT_PATH = os.path.join(HERE, "results", "day13_results.json")
FIGURE_DIR = os.path.join(HERE, "figures")

COLORS = {
    "paged": "#1f6feb",
    "used": "#2a9d8f",
    "waste": "#d1495b",
    "waste_light": "#e78b9a",
    "naive": "#8d99ae",
    "static": "#e08b00",
    "continuous": "#2a9d5c",
    "ideal": "#555555",
    "shared": "#1f6feb",
    "unshared": "#b8c4d6",
    "gray": "#666666",
    "grid": "#cccccc",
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
# 그림 1: Paged KV Cache 메모리
# ---------------------------------------------------------------------------
def plot_paged_memory(data: dict, path: str) -> str:
    mem = data["paged_memory"]
    workload = mem["workload"]
    naive_max = mem["naive"]["max_len"]
    naive_p95 = mem["naive"]["p95"]
    paged = mem["paged"]
    total_tokens = workload["total_tokens"]

    fig, axes = plt.subplots(2, 2, figsize=(16.0, 11.6))

    # (a) 내부 단편화 vs 블록 크기
    ax = axes[0][0]
    block_sizes = [row["block_size"] for row in paged]
    waste_pct = [row["waste_fraction"] * 100.0 for row in paged]
    ax.plot(block_sizes, waste_pct, marker="o", color=COLORS["paged"], linewidth=2.2, label="Paged 내부 단편화")
    ax.axhline(naive_max["waste_fraction"] * 100.0, color=COLORS["waste"], linestyle="--", linewidth=1.6,
               label=f"Naive 예약(max {naive_max['reservation_slots_per_request']}) 낭비")
    ax.axhline(naive_p95["waste_fraction"] * 100.0, color=COLORS["static"], linestyle=":", linewidth=1.8,
               label=f"Naive 예약(p95 {naive_p95['reservation_slots_per_request']}) 낭비")
    for row in paged:
        if row["block_size"] in (1, 16, 64, 512):
            ax.annotate(f"{row['waste_fraction'] * 100:.1f}%", (row["block_size"], row["waste_fraction"] * 100.0),
                        textcoords="offset points", xytext=(0, 9), ha="center", fontsize=8.2, color=COLORS["paged"])
    ax.set_xscale("log", base=2)
    ax.set_xticks(block_sizes)
    ax.set_xticklabels([str(b) for b in block_sizes], fontsize=8.2)
    ax.set_xlabel("블록 크기 B (슬롯)")
    ax.set_ylabel("낭비 슬롯 비율 (%)")
    ax.set_ylim(-3, 82)
    ax.legend(fontsize=8.0, loc="center right")
    _style(ax, "(a) 블록 내부 단편화 vs Naive 예약 낭비")

    # (b) 슬롯 사용 분해 (절대량)
    ax = axes[0][1]
    by_size = {row["block_size"]: row for row in paged}
    items = [
        ("Naive\n(최대 1024 예약)", naive_max["allocated_slots"]),
        (f"Naive\n(p95 {naive_p95['reservation_slots_per_request']} 예약)", naive_p95["allocated_slots"]),
        ("Paged\nB=64", by_size[64]["allocated_slots"]),
        ("Paged\nB=16", by_size[16]["allocated_slots"]),
        ("Paged\nB=8", by_size[8]["allocated_slots"]),
    ]
    xs = np.arange(len(items))
    used_k = [total_tokens / 1000.0] * len(items)
    waste_k = [(slots - total_tokens) / 1000.0 for _, slots in items]
    ax.bar(xs, used_k, 0.56, color=COLORS["used"], label="토큰이 든 슬롯")
    ax.bar(xs, waste_k, 0.56, bottom=used_k, color=COLORS["waste"], alpha=0.82, label="낭비 슬롯(내부 단편화)")
    for i, (label, slots) in enumerate(items):
        util = total_tokens / slots * 100.0
        ax.text(xs[i], slots / 1000.0 + 4.0, f"{slots / 1000.0:.1f}k\n유효 {util:.1f}%", ha="center", va="bottom", fontsize=8.0)
    ax.set_xticks(xs)
    ax.set_xticklabels([label for label, _ in items], fontsize=8.4)
    ax.set_ylabel("KV 슬롯 수 (천 개)")
    ax.set_ylim(0, naive_max["allocated_slots"] / 1000.0 * 1.22)
    ax.legend(fontsize=8.0, loc="upper right")
    _style(ax, f"(b) 요청 {mem['config']['n_requests']}개 · 토큰 {total_tokens:,}개: 같은 데이터, 다른 배치")

    # (c) 접두사 공유 (N=256)
    ax = axes[1][0]
    rows = [r for r in data["prefix_sharing"]["sharing"] if r["n_requests"] == 256]
    prefixes = [r["prefix_tokens"] for r in rows]
    without = [r["without_sharing_blocks"] for r in rows]
    with_ = [r["with_sharing_blocks"] for r in rows]
    x = np.arange(len(prefixes))
    width = 0.38
    ax.bar(x - width / 2, without, width, color=COLORS["unshared"], edgecolor="#7d8fa8", label="공유 없음 (N개가 각자 저장)")
    ax.bar(x + width / 2, with_, width, color=COLORS["shared"], label="fork 블록 공유 (접두사는 한 번만)")
    ax.set_yscale("log")
    for i, r in enumerate(rows):
        if r["prefix_tokens"] > 0:
            ax.text(x[i], without[i] * 1.25, f"−{r['saving_fraction'] * 100:.1f}%", ha="center", va="bottom",
                    fontsize=8.6, color="#1c3f7a", fontweight="bold")
        ax.text(x[i] + width / 2, with_[i] * 1.08, f"{with_[i]:,}", ha="center", va="bottom", fontsize=7.6, color="#1c3f7a")
    ax.set_xticks(x)
    ax.set_xticklabels([f"P={p}" for p in prefixes], fontsize=8.6)
    ax.set_xlabel("공유 접두사 길이 P (토큰) / 꼬리 S=64, B=16")
    ax.set_ylabel("할당 물리 블록 수 (log)")
    ax.set_ylim(300, max(without) * 3.0)
    ax.legend(fontsize=8.0, loc="upper left")
    _style(ax, "(c) 시스템 프롬프트 공유 — 요청 256개가 prefix를 나눠 씀")

    # (d) COW 병렬 생성
    ax = axes[1][1]
    cow = data["prefix_sharing"]["cow"]
    ks = [r["branches"] for r in cow]
    indep = [r["independent_blocks"] for r in cow]
    shared = [r["fork_cow_blocks"] for r in cow]
    x = np.arange(len(ks))
    ax.bar(x - width / 2, indep, width, color=COLORS["unshared"], edgecolor="#7d8fa8", label="독립 저장 (k갈래가 각자)")
    ax.bar(x + width / 2, shared, width, color=COLORS["shared"], label="fork + copy-on-write")
    ax.plot(x + width / 2, [r["theoretical_min_blocks"] for r in cow], linestyle="none", marker="x",
            color="#111111", markersize=7, label="이론 최소(공유 꽉 찬 블록 + 갈래별)")
    for i, r in enumerate(cow):
        ax.text(x[i], max(indep[i], shared[i]) + 2.0,
                f"−{r['saving_fraction'] * 100:.1f}%\nCOW {r['cow_copies_total']}회", ha="center", va="bottom", fontsize=8.0)
    ax.set_xticks(x)
    ax.set_xticklabels([f"k={k}" for k in ks], fontsize=8.8)
    ax.set_xlabel("갈래 수 k (같은 프롬프트에서 병렬 샘플링) — P=130, G=48, B=16")
    ax.set_ylabel("할당 물리 블록 수")
    ax.set_ylim(0, max(indep) * 1.28)
    ax.legend(fontsize=7.8, loc="upper left")
    _style(ax, "(d) fork 후 갈라지기: 경계 부분 블록만 COW 복사")

    fig.tight_layout(pad=1.4, h_pad=2.9, w_pad=2.6)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# 그림 2: Continuous batching vs static batching
# ---------------------------------------------------------------------------
def plot_continuous_batching(data: dict, path: str) -> str:
    batch = data["batching"]
    sweep = batch["offline_sweep"]
    focus = batch["focus"]
    online = batch["online"]
    workload = batch["offline_workload"]

    fig, axes = plt.subplots(2, 2, figsize=(16.0, 11.6))

    max_batches = [row["max_batch"] for row in sweep]

    # (a) throughput
    ax = axes[0][0]
    static_tp = [row["static"]["throughput_tokens_per_step"] for row in sweep]
    cont_tp = [row["continuous"]["throughput_tokens_per_step"] for row in sweep]
    ideal_tp = [row["continuous"]["total_tokens"] / row["ideal_steps"] for row in sweep]
    ax.plot(max_batches, static_tp, marker="o", color=COLORS["static"], linewidth=2.2, label="static batching")
    ax.plot(max_batches, cont_tp, marker="s", color=COLORS["continuous"], linewidth=2.2, label="continuous batching")
    ax.plot(max_batches, ideal_tp, linestyle="--", color=COLORS["ideal"], linewidth=1.4,
            label="하한선 (총토큰 / max(ceil(총토큰/B), 최대 길이))")
    ax.set_xscale("log", base=2)
    ax.set_xticks(max_batches)
    ax.set_xticklabels([str(b) for b in max_batches], fontsize=8.4)
    ax.set_xlabel("max_batch (동시에 디코딩하는 최대 시퀀스 수)")
    ax.set_ylabel("스텝당 생성 토큰 (tokens / step)")
    best = max(sweep, key=lambda r: r["steps_ratio_static_over_continuous"])
    ax.annotate(f"B={best['max_batch']}: static {best['static']['steps']}스텝 → continuous {best['continuous']['steps']}스텝 ({best['steps_ratio_static_over_continuous']:.2f}×)",
                xy=(best["max_batch"], best["continuous"]["throughput_tokens_per_step"]),
                xytext=(13.0, 3.6),
                fontsize=8.2, arrowprops=dict(arrowstyle="->", color="#333333", lw=1.1))
    ax.legend(fontsize=8.0, loc="upper left")
    _style(ax, "(a) 오프라인 워크로드: 배치가 빌 때 채우느냐, 끝날 때까지 기다리느냐")

    # (b) 슬롯 점유율
    ax = axes[0][1]
    static_occ = [row["static"]["slot_occupancy"] for row in sweep]
    cont_occ = [row["continuous"]["slot_occupancy"] for row in sweep]
    ax.plot(max_batches, static_occ, marker="o", color=COLORS["static"], linewidth=2.2, label="static batching")
    ax.plot(max_batches, cont_occ, marker="s", color=COLORS["continuous"], linewidth=2.2, label="continuous batching")
    focus_row = next(r for r in sweep if r["max_batch"] == focus["max_batch"])
    ax.annotate(f"{focus_row['static']['slot_occupancy']:.3f}", (focus_row["max_batch"], focus_row["static"]["slot_occupancy"]),
                textcoords="offset points", xytext=(0, -16), ha="center", fontsize=8.4, color=COLORS["static"])
    ax.annotate(f"{focus_row['continuous']['slot_occupancy']:.3f}", (focus_row["max_batch"], focus_row["continuous"]["slot_occupancy"]),
                textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.4, color=COLORS["continuous"])
    ax.set_xscale("log", base=2)
    ax.set_xticks(max_batches)
    ax.set_xticklabels([str(b) for b in max_batches], fontsize=8.4)
    ax.set_ylim(0, 1.08)
    ax.set_xlabel("max_batch")
    ax.set_ylabel("슬롯 점유율 (토큰 / (스텝 × max_batch))")
    ax.legend(fontsize=8.0, loc="lower left")
    _style(ax, "(b) 슬롯 점유율 — static은 긴 요청을 기다리는 동안 슬롯이 논다")

    # (c) 지연 시간 분포 (max_batch=16)
    ax = axes[1][0]
    s_curve = focus["static"]
    c_curve = focus["continuous"]
    xs = [p["percentile"] * 100.0 for p in s_curve]
    ax.plot(xs, [p["latency"] for p in s_curve], marker="o", color=COLORS["static"], linewidth=2.0, label="static batching")
    ax.plot(xs, [p["latency"] for p in c_curve], marker="s", color=COLORS["continuous"], linewidth=2.0, label="continuous batching")
    ss, cs = focus["static_summary"], focus["continuous_summary"]
    ax.text(0.98, 0.95,
            f"static: 평균 {ss['mean_latency']:.0f} · p95 {ss['p95_latency']:.0f}\ncontinuous: 평균 {cs['mean_latency']:.0f} · p95 {cs['p95_latency']:.0f}",
            transform=ax.transAxes, ha="right", va="top", fontsize=8.4,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#bbbbbb", alpha=0.92))
    ax.set_xlabel("요청 백분위 (%)")
    ax.set_ylabel("지연 시간 (도착 → 마지막 토큰, 스텝)")
    ax.legend(fontsize=8.0, loc="upper left")
    _style(ax, f"(c) max_batch={focus['max_batch']}에서 요청별 지연 시간 분포")

    # (d) 온라인 완료 곡선
    ax = axes[1][1]
    s_curve_online = online["static_curve"]
    c_curve_online = online["continuous_curve"]
    ax.plot([p[0] for p in s_curve_online], [p[1] for p in s_curve_online], color=COLORS["static"], linewidth=2.2,
            label="static batching")
    ax.plot([p[0] for p in c_curve_online], [p[1] for p in c_curve_online], color=COLORS["continuous"], linewidth=2.2,
            label="continuous batching")
    so, co = online["static"], online["continuous"]
    cfg = online["config"]
    ax.text(0.98, 0.05,
            f"요청 {cfg['n_requests']}개 · 도착률 {cfg['rate_per_step']:.3f}/step · 부하 ρ={cfg['actual_load']:.2f}\n"
            f"static: 처리량 {so['throughput_tokens_per_step']:.1f} tok/step · 평균 지연 {so['mean_latency']:.0f} · p95 {so['p95_latency']:.0f}\n"
            f"continuous: 처리량 {co['throughput_tokens_per_step']:.1f} tok/step · 평균 지연 {co['mean_latency']:.0f} · p95 {co['p95_latency']:.0f}",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=7.9,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#bbbbbb", alpha=0.92))
    ax.set_xlabel("스텝")
    ax.set_ylabel("완료된 요청 수 (누적)")
    ax.legend(fontsize=8.0, loc="upper left")
    _style(ax, "(d) 온라인(포아송 도착) 완료 곡선 — 대기열이 쌓여도 continuous가 계속 흘린다")

    fig.tight_layout(pad=1.4, h_pad=2.9, w_pad=2.6)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def main() -> None:
    _set_korean_font()
    os.makedirs(FIGURE_DIR, exist_ok=True)
    data = _load()
    p1 = plot_paged_memory(data, os.path.join(FIGURE_DIR, "day13_paged_memory.png"))
    p2 = plot_continuous_batching(data, os.path.join(FIGURE_DIR, "day13_continuous_batching.png"))
    print("저장:", p1)
    print("저장:", p2)


if __name__ == "__main__":
    main()
