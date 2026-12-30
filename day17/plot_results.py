"""Day 17 시각화 - 실험 결과(JSON)를 그림 두 장으로 그린다.

    figures/day17_tree_verification.png
        (a) 깊이 3 이진 초안 트리 구조 — 각 노드는 조상만 본다(tree attention), 위치 id = 깊이
        (b) top-b 제안 수락률 a_b vs 분기 b (σ=0.5/1.0/1.5) — b=32에서 q 전체(Day 12 a_full)와 일치
        (c) 기대 토큰 E[N] vs 깊이 d: 선형 사슬(a_full) vs 트리 b=2/4/8/16
        (d) 검증 위치(노드)당 토큰 E[N]/nodes vs 깊이 d (로그 y) — 연산 바운드에서는 선형이 압도

    figures/day17_typical_bandwidth.png
        (a) target 엔트로피 H(p)에 따른 수락률: a_full(전체 분포 샘플)은 오르고 top-1/top-4는 내린다
        (b) typical acceptance (eps, delta) 그리드: 수락률 vs TVD(손실) — lossless 기준점은 TVD 0
        (c) Roofline: 위치 수 L에 따른 target 패스 지연(H100) — ridge 295까지 평탄, 이후 기울기
        (d) 7B/70B 쌍별 속도비 vs γ (α=0.7, 배치 1, H100) — 최적 γ 표시

이 스크립트만 matplotlib(와 numpy)를 쓴다. 다른 파일은 표준 라이브러리만 사용한다.

    python3 -m pip install matplotlib
    python3 day17/plot_results.py
"""

from __future__ import annotations

import json
import os

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
RESULT_PATH = os.path.join(HERE, "results", "day17_results.json")
FIGURE_DIR = os.path.join(HERE, "figures")

COLORS = {
    "s05": "#1f6feb",
    "s10": "#e08b00",
    "s15": "#d1495b",
    "linear": "#111827",
    "b1": "#9aa3b2",
    "b2": "#2a9d8f",
    "b4": "#e08b00",
    "b8": "#d1495b",
    "b16": "#9b5de5",
    "full": "#2a9d8f",
    "top1": "#d1495b",
    "top4": "#e08b00",
    "top8": "#1f6feb",
    "typ": "#9b5de5",
    "theory": "#4b5563",
    "gray": "#666666",
    "p7": "#1f6feb",
    "p70": "#d1495b",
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
    ax.set_title(title, fontsize=11.4, pad=8)
    ax.grid(alpha=0.25, linestyle="--", linewidth=0.7)
    ax.set_axisbelow(True)


def _note(ax, text: str, xy, xytext, fontsize: float = 8.0, color: str = "#333333") -> None:
    ax.annotate(
        text,
        xy=xy,
        xytext=xytext,
        fontsize=fontsize,
        color=color,
        arrowprops=dict(arrowstyle="->", color=COLORS["gray"], linewidth=1.0),
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#bbbbbb", alpha=0.93),
    )


# ---------------------------------------------------------------------------
# 그림 1: 트리 검증 · 트리 vs 선형
# ---------------------------------------------------------------------------
def plot_tree_verification(data: dict, path: str) -> str:
    tv = data["tree_verification"]
    tl = data["tree_vs_linear"]
    fig, axes = plt.subplots(2, 2, figsize=(16.0, 11.6))

    # (a) 이진 트리 구조 그림
    ax = axes[0][0]
    ax.set_xlim(-2.55, 2.2)
    ax.set_ylim(0.55, 3.75)
    ax.axis("off")
    xs_level = {
        1: [-1.1, 1.1],
        2: [-1.65, -0.55, 0.55, 1.65],
        3: [-1.95, -1.45, -0.95, -0.45, 0.45, 0.95, 1.45, 1.95],
    }
    ys = {1: 2.55, 2: 1.65, 3: 0.75}
    coords = {}
    for depth in (1, 2, 3):
        start = 2 ** depth - 2
        for i, x in enumerate(xs_level[depth]):
            node_id = start + i
            coords[node_id] = (x, ys[depth])
    # root(접두사)
    root = (0.0, 3.45)
    for c in (0, 1):
        ax.plot([root[0], coords[c][0]], [root[1], coords[c][1]], color="#9aa3b2", linewidth=1.3)
    for i in range(14):
        for c in (2 * i + 2, 2 * i + 3):  # BFS 이진 트리: 노드 i의 자식
            if c in coords:
                ax.plot([coords[i][0], coords[c][0]], [coords[i][1], coords[c][1]],
                        color="#9aa3b2", linewidth=1.3)
    # 수락 경로 강조: root → 0 → 3 → 8 (0의 자식 2,3 중 3; 3의 자식 8,9 중 8)
    path_nodes = [0, 3, 8]
    prev = root
    for n in path_nodes:
        ax.plot([prev[0], coords[n][0]], [prev[1], coords[n][1]], color=COLORS["s15"], linewidth=3.0)
        prev = coords[n]
    ax.add_patch(FancyBboxPatch((-0.55, 3.3), 1.1, 0.3, boxstyle="round,pad=0.03",
                                facecolor="#e8f0fe", edgecolor="#1f6feb", linewidth=1.4))
    ax.text(0, 3.45, "접두사 (KV 캐시)", ha="center", va="center", fontsize=8.6, color="#1f3b73")
    for i in range(14):
        x, y = coords[i]
        on_path = i in path_nodes
        ax.add_patch(plt.Circle((x, y), 0.105, facecolor=COLORS["s15"] if on_path else "#ffffff",
                                edgecolor="#4b5563", linewidth=1.2, zorder=3))
        ax.text(x, y, str(i), ha="center", va="center", fontsize=6.4, color="white" if on_path else "#222222", zorder=4)
    levels = tv["tree_structure"]["full_b2_d3"]["nodes_per_level"]
    for depth in (1, 2, 3):
        ax.text(-2.48, ys[depth], f"깊이 {depth}\n{levels[depth - 1]}개", fontsize=7.6, va="center", color=COLORS["gray"])
    ax.text(0.0, 0.42,
            f"노드 {tv['tree_structure']['full_b2_d3']['num_nodes']}개 · tree attention 형제 누수 "
            f"{tv['tree_structure']['full_b2_d3']['non_ancestor_visible']} · "
            f"형제 임베딩 섭동에 풀링 차이 {tv['attention_isolation']['sibling_perturb_diff']:.1f}\n"
            "각 노드는 접두사 + 자기 조상만 본다 · 위치 id = 깊이(같은 깊이는 같은 위치)",
            ha="center", va="center", fontsize=7.8, color="#333333")
    _style(ax, "(a) 초안 트리(분기 2, 깊이 3)와 tree attention — 빨간 길이 수락된 경로")

    # (b) 수락률 vs 분기 b
    ax = axes[0][1]
    style = {"0.5": (COLORS["s05"], "o"), "1.0": (COLORS["s10"], "s"), "1.5": (COLORS["s15"], "^")}
    for sigma, rows in tl["acceptance_by_branching"].items():
        color, marker = style.get(str(sigma), ("#333333", "o"))
        bs = [r["b"] for r in rows]
        al = [r["alpha_mean"] for r in rows]
        ax.plot(bs, al, marker=marker, color=color, linewidth=1.9, markersize=5.5, label=f"σ = {sigma}")
        ax.axhline(al[-1], color=color, linestyle=":", linewidth=1.0, alpha=0.6)
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8, 16, 32])
    ax.set_xticklabels(["1", "2", "4", "8", "16", "32"])
    ax.set_xlabel("후보 수 b (top-b(q) 제안, 32 = q 전체)")
    ax.set_ylabel("수락률 a_b = Σ min(p, r_b)")
    ax.set_ylim(0.1, 0.9)
    last = tl["acceptance_by_branching"]["1.0"]
    _note(
        ax,
        f"b=32 → r=q: a = a_full (Day 12)\n항등식 오차 {tl['max_full_vocab_identity_error']:.1e}",
        xy=(32, last[-1]["alpha_mean"]),
        xytext=(7.0, 0.74),
    )
    _note(
        ax,
        f"top-1(탐욕 후보) σ=1.0: {last[0]['alpha_mean']:.2f}\n→ b=8: {next(r for r in last if r['b'] == 8)['alpha_mean']:.2f}",
        xy=(1, last[0]["alpha_mean"]),
        xytext=(1.2, 0.40),
    )
    ax.legend(fontsize=8.0, loc="lower right")
    _style(ax, "(b) 후보를 늘리면 수락률이 오른다 (σ=1.0: 0.20 → 0.63)")

    # (c) E[N] vs depth
    ax = axes[1][0]
    curve = tl["depth_curve_sigma1"]
    lin = curve["linear"]
    ax.plot([r["depth"] for r in lin], [r["expected_tokens"] for r in lin], marker="o",
            color=COLORS["linear"], linewidth=2.3, markersize=6.0, label="선형 사슬 (q 전체 샘플, Day 12)")
    for key, color, marker, label in (
        ("tree_b2", COLORS["b2"], "s", "트리 b=2"),
        ("tree_b4", COLORS["b4"], "^", "트리 b=4"),
        ("tree_b8", COLORS["b8"], "D", "트리 b=8"),
        ("tree_b16", COLORS["b16"], "v", "트리 b=16"),
    ):
        rows = curve[key]
        ax.plot([r["depth"] for r in rows], [r["expected_tokens"] for r in rows], marker=marker,
                color=color, linewidth=1.7, markersize=5.0, label=label)
    ax.plot([r["depth"] for r in curve["tree_b1"]], [r["expected_tokens"] for r in curve["tree_b1"]],
            marker=".", color=COLORS["b1"], linewidth=1.5, linestyle="--", label="탐욕 후보 사슬 b=1")
    ax.axhline(tl["asymptote_expected_tokens"]["linear_full_q"], linestyle=":", color=COLORS["gray"],
               linewidth=1.1)
    ax.text(4.3, tl["asymptote_expected_tokens"]["linear_full_q"] + 0.04,
            f"선형 상한 1/(1−a_full) = {tl['asymptote_expected_tokens']['linear_full_q']:.2f}",
            fontsize=7.5, color=COLORS["gray"])
    ax.set_xlabel("깊이 d (= 선형의 lookahead γ)")
    ax.set_ylabel("한 패스 기대 토큰 E[N]")
    ax.set_ylim(1.0, 3.05)
    _note(ax, f"선형 d=8: E[N]={lin[-1]['expected_tokens']:.2f}\n(노드 8개)",
          xy=(8, lin[-1]["expected_tokens"]), xytext=(4.6, 2.35))
    b8 = curve["tree_b8"]
    _note(ax, f"트리 b=8, d=2: E[N]={b8[1]['expected_tokens']:.2f}\n(노드 {b8[1]['nodes']}개)",
          xy=(2, b8[1]["expected_tokens"]), xytext=(2.4, 1.55))
    ax.legend(fontsize=7.4, loc="lower right")
    _style(ax, "(c) σ=1.0: E[N] vs 깊이 — 기대 토큰은 선형이 더 크다")

    # (d) tokens per node
    ax = axes[1][1]
    ax.plot([r["depth"] for r in lin], [r["tokens_per_node"] for r in lin], marker="o",
            color=COLORS["linear"], linewidth=2.3, markersize=6.0, label="선형 사슬 (q 전체 샘플)")
    for key, color, marker, label in (
        ("tree_b2", COLORS["b2"], "s", "트리 b=2"),
        ("tree_b4", COLORS["b4"], "^", "트리 b=4"),
        ("tree_b8", COLORS["b8"], "D", "트리 b=8"),
    ):
        rows = curve[key]
        ax.plot([r["depth"] for r in rows], [r["tokens_per_node"] for r in rows], marker=marker,
                color=color, linewidth=1.7, markersize=5.0, label=label)
    ax.set_yscale("log")
    ax.set_xlabel("깊이 d")
    ax.set_ylabel("검증 위치(노드)당 토큰 E[N] / nodes (로그)")
    best = tl["best"]
    _note(
        ax,
        f"연산 바운드 최선\n선형 d=1: {best['compute_bound_linear']['tokens_per_node']:.2f} 토큰/노드\n"
        f"트리 최선(b2,d1): {best['compute_bound_tree']['tokens_per_node']:.2f}",
        xy=(1, best["compute_bound_linear"]["tokens_per_node"]),
        xytext=(2.6, 1.1),
    )
    ax.legend(fontsize=7.6, loc="lower left")
    _style(ax, "(d) 위치당 효율 — 트리는 노드가 지수로 늘어 연산 바운드에서 불리")

    fig.tight_layout(pad=1.4, h_pad=3.0, w_pad=2.6)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# 그림 2: 엔트로피 · typical acceptance · roofline
# ---------------------------------------------------------------------------
def plot_typical_bandwidth(data: dict, path: str) -> str:
    te = data["typical_and_entropy"]
    bw = data["bandwidth_arithmetic"]
    fig, axes = plt.subplots(2, 2, figsize=(16.0, 11.6))

    # (a) 엔트로피 vs 수락률
    ax = axes[0][0]
    sweep = te["entropy_sweep"]
    h = [r["entropy"] for r in sweep]
    for key, color, marker, label in (
        ("alpha_full", COLORS["full"], "o", "a_full (q 전체 샘플 제안)"),
        ("alpha_top8", COLORS["top8"], "s", "a_top8"),
        ("alpha_top4", COLORS["top4"], "^", "a_top4"),
        ("alpha_top1", COLORS["top1"], "v", "a_top1 (탐욕 후보)"),
        ("typical_accept", COLORS["typ"], "D", "typical acceptance (손실 있음)"),
    ):
        ax.plot(h, [r[key] for r in sweep], marker=marker, color=color, linewidth=1.9,
                markersize=5.2, label=label)
    ax.set_xlabel("target 엔트로피 H(p) (nats, 어휘 32 → 최대 3.47)")
    ax.set_ylabel("수락률")
    ax.set_ylim(0.05, 1.0)
    ax.text(h[0] - 0.02, sweep[0]["alpha_full"] + 0.17,
            f"T=0.5: a_full {sweep[0]['alpha_full']:.2f} → top-1 {sweep[0]['alpha_top1']:.2f}",
            fontsize=7.6, color=COLORS["gray"])
    ax.text(h[-1] - 1.25, 0.10,
            f"T=2.0: a_full {sweep[-1]['alpha_full']:.2f} ↑\ntop-1 {sweep[-1]['alpha_top1']:.2f} ↓",
            fontsize=7.6, color=COLORS["gray"])
    ax.legend(fontsize=7.4, loc="center right")
    _style(ax, "(a) 엔트로피가 오르면 a_full은 오르고 top-b 후보는 내린다")

    # (b) typical acceptance 그리드: 수락률 vs TVD
    ax = axes[0][1]
    eps_colors = {0.03: "#1f6feb", 0.09: "#e08b00", 0.2: "#2a9d8f", 0.4: "#9b5de5"}
    delta_markers = {0.1: "o", 0.3: "s", 1.0: "^"}
    for row in te["typical_grid"]:
        color = eps_colors.get(row["eps"], "#333333")
        marker = delta_markers.get(row["delta"], "o")
        ax.scatter(row["tvd_mean"], row["accept_mean"], s=58, color=color, marker=marker,
                   edgecolor="white", linewidth=0.6, zorder=3)
    # 범례용 가짜 핸들
    for eps, color in eps_colors.items():
        ax.scatter([], [], color=color, label=f"ε = {eps}")
    for delta, marker in delta_markers.items():
        ax.scatter([], [], color="#555555", marker=marker, label=f"δ = {delta}")
    lossless = te["lossless_reference"]
    ax.scatter([0.0], [lossless["accept_mean"]], s=140, marker="*", color="#111827", zorder=5,
               label="lossless 거절 샘플링 (TVD 0)")
    arg = te["typical_argmax_fallback"]
    ax.scatter([arg["tvd_mean"]], [arg["accept_mean"]], s=70, marker="X", color="#d1495b", zorder=5,
               label="typical + argmax 대체")
    ax.axvline(0.0, color="#999999", linewidth=0.8)
    ax.set_xlim(-0.01, 0.40)
    ax.set_ylim(0.5, 1.0)
    ax.set_xlabel("출력 분포 TVD vs target p (손실)")
    ax.set_ylabel("수락률")
    _note(
        ax,
        f"lossless: 수락 {lossless['accept_mean']:.2f}, TVD 0\n"
        f"typical (ε=0.09, δ=0.3): 수락 "
        f"{next(r for r in te['typical_grid'] if r['eps'] == 0.09 and r['delta'] == 0.3)['accept_mean']:.2f}, "
        f"TVD {next(r for r in te['typical_grid'] if r['eps'] == 0.09 and r['delta'] == 0.3)['tvd_mean']:.2f}",
        xy=(0.0, lossless["accept_mean"]),
        xytext=(0.05, 0.60),
    )
    ax.legend(fontsize=6.8, loc="upper right", ncol=2)
    _style(ax, "(b) typical acceptance: 수락률을 올리는 대신 분포 편향(TVD)이 남는다")

    # (c) roofline
    ax = axes[1][0]
    curves = bw["roofline_curves"]
    styles = {
        "7b_h100_b1": (COLORS["p7"], "-", "o", "7B · 배치 1 (H100)"),
        "7b_h100_b64": (COLORS["p7"], "--", "s", "7B · 배치 64 (H100)"),
        "70b_h100x2_b1": (COLORS["p70"], "-", "o", "70B · 배치 1 (H100×2)"),
        "70b_h100x2_b64": (COLORS["p70"], "--", "s", "70B · 배치 64 (H100×2)"),
    }
    for key, (color, ls, marker, label) in styles.items():
        rows = curves[key]
        ax.plot([r["positions"] for r in rows], [r["latency_ms"] for r in rows], color=color,
                linestyle=ls, marker=marker, markersize=4.5, linewidth=1.8, label=label)
    ridge = 295.343
    ax.axvline(ridge, linestyle=":", color=COLORS["gray"], linewidth=1.2)
    ax.text(ridge * 1.12, 1100.0, "ridge = peak_FLOPs / BW\n≈ 295 위치 (H100)", fontsize=7.4,
            color=COLORS["gray"])
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("한 패스가 검증하는 토큰 위치 수 L (시퀀스당)")
    ax.set_ylabel("target 패스 지연 (ms, 로그)")
    ax.legend(fontsize=7.4, loc="upper left")
    _style(ax, "(c) Roofline: L이 ridge를 넘으면 연산 바운드 (배치가 크면 그 지점이 일찍 온다)")

    # (d) 속도비 vs γ
    ax = axes[1][1]
    curves_s = bw["speedup_curve_alpha07"]
    pcolors = {"7b+1b": COLORS["p7"], "70b+7b": "#e08b00", "70b+1b": COLORS["p70"]}
    pair_meta = {p["pair"]: p for p in bw["speedup_pairs"]}
    for pair, rows in curves_s.items():
        gs = [r["gamma"] for r in rows]
        sp = [r["speedup"] for r in rows]
        meta = pair_meta.get(pair)
        label = f"{pair} (r={meta['r_params']:.3f})" if meta else pair
        ax.plot(gs, sp, marker="o", markersize=4.0, linewidth=1.9, color=pcolors.get(pair, "#333333"),
                label=label)
        best = max(rows, key=lambda r: r["speedup"])
        ax.scatter([best["gamma"]], [best["speedup"]], s=110, marker="*",
                   color=pcolors.get(pair, "#333333"), zorder=5)
    ax.axhline(1.0, linestyle="--", color=COLORS["gray"], linewidth=1.1)
    ax.text(1.3, 1.03, "손익분기 1.0×", fontsize=7.4, color=COLORS["gray"])
    ax.set_xlabel("lookahead γ")
    ax.set_ylabel("속도비 (α=0.7, 배치 1, H100)")
    ax.set_xticks(range(1, 17))
    ax.set_ylim(0.75, 3.5)
    note_lines = []
    for p in bw["speedup_pairs"]:
        a07 = p["by_alpha"]["0.7"]
        note_lines.append(
            f"{p['pair']}: r={p['r_params']:.3f}, γ*={a07['best_gamma']} → {a07['best_speedup']:.2f}× "
            f"({a07['best_tokens_per_s']:.0f} tok/s)"
        )
    ax.text(0.02, 0.98, "\n".join(note_lines), transform=ax.transAxes, ha="left", va="top",
            fontsize=7.4, bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#bbbbbb", alpha=0.94))
    ax.legend(fontsize=7.6, loc="center right")
    _style(ax, "(d) 7B/70B 속도비 vs γ — 초안이 가벼울수록 최적 γ가 크고 이득이 크다")

    fig.tight_layout(pad=1.4, h_pad=3.0, w_pad=2.6)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def main() -> None:
    _set_korean_font()
    os.makedirs(FIGURE_DIR, exist_ok=True)
    data = _load()
    p1 = plot_tree_verification(data, os.path.join(FIGURE_DIR, "day17_tree_verification.png"))
    p2 = plot_typical_bandwidth(data, os.path.join(FIGURE_DIR, "day17_typical_bandwidth.png"))
    print("저장:", p1)
    print("저장:", p2)


if __name__ == "__main__":
    main()
