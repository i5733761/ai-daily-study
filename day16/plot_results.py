"""Day 16 시각화 - 실험 결과(JSON)를 그림 두 장으로 그린다.

    figures/day16_moe_routing_load.png
        (a) gate bias로 expert 0에 쏠리게 하면: aux(1 → E)와 expert 0 점유율(1/E → 1)
        (b) top-k별 expert 부하 분포 (k=1,2,4): max share·유효 expert 수·aux 주석
        (c) capacity factor별 토큰 버림률: 직교 gate(측정 vs 이항 꼬리 이론) / 무작위 gate / 쏠린 gate
        (d) cap factor 1.0에서 N에 따른 버림률: 측정 vs 이론(~1/√N)

    figures/day16_moe_specialization_efficiency.png
        (a) 군집별 함수 과제: dense vs MoE(top-1 α별, top-2) 평가 MSE 곡선 (3시드 평균±표준편차)
        (b) moe_top1_a0.05 seed 0의 라우팅 혼동행렬(군집×expert) 히트맵
        (c) 붕괴 초기화(전문가 0에 ~92% 쏠림)에서 α별 최종 expert 점유율 — α=0은 붕괴 유지
        (d) MoE 파라미터 산술: expert 수 E에 따른 총 파라미터 vs 활성 파라미터 (top-k별)

이 스크립트만 matplotlib(와 numpy)를 쓴다. 다른 파일은 표준 라이브러리만 사용한다.

    python3 -m pip install matplotlib
    python3 day16/plot_results.py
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
RESULT_PATH = os.path.join(HERE, "results", "day16_results.json")
FIGURE_DIR = os.path.join(HERE, "figures")

COLORS = {
    "k1": "#1f6feb",
    "k2": "#e08b00",
    "k4": "#2a9d8f",
    "orth": "#2a9d5c",
    "random": "#1f6feb",
    "skew": "#d1495b",
    "theory": "#4b5563",
    "dense": "#6b7280",
    "dense32": "#9aa3b2",
    "moe0": "#d1495b",
    "moe001": "#e08b00",
    "moe005": "#2a9d8f",
    "moe02": "#9b5de5",
    "moe2": "#1f6feb",
    "total": "#111827",
    "gray": "#666666",
    "light": "#b8c4d6",
    "uniform": "#888888",
}

CONFIG_COLORS = {
    "dense_h16": COLORS["dense"],
    "dense_h32": COLORS["dense32"],
    "moe_top1_a0": COLORS["moe0"],
    "moe_top1_a0.01": COLORS["moe001"],
    "moe_top1_a0.05": COLORS["moe005"],
    "moe_top1_a0.2": COLORS["moe02"],
    "moe_top2_a0.05": COLORS["moe2"],
}

CONFIG_LABELS = {
    "dense_h16": "dense 8→16→8 (280p)",
    "dense_h32": "dense 8→32→8 (552p)",
    "moe_top1_a0": "MoE top-1 α=0 (활성 244p)",
    "moe_top1_a0.01": "MoE top-1 α=0.01",
    "moe_top1_a0.05": "MoE top-1 α=0.05",
    "moe_top1_a0.2": "MoE top-1 α=0.2",
    "moe_top2_a0.05": "MoE top-2 α=0.05 (활성 456p)",
}

COLLAPSED_COLORS = {
    "collapsed_a0": COLORS["moe0"],
    "collapsed_a0.01": COLORS["moe001"],
    "collapsed_a0.05": COLORS["moe005"],
    "collapsed_a0.2": COLORS["moe02"],
}

COLLAPSED_LABELS = {
    "collapsed_a0": "α=0",
    "collapsed_a0.01": "α=0.01",
    "collapsed_a0.05": "α=0.05",
    "collapsed_a0.2": "α=0.2",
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
# 그림 1: 라우팅 · aux · capacity
# ---------------------------------------------------------------------------
def plot_routing_load(data: dict, path: str) -> str:
    rb = data["routing_basics"]
    cap = data["capacity"]
    num_experts = int(rb["setup"]["num_experts"])

    fig, axes = plt.subplots(2, 2, figsize=(16.0, 11.6))

    # (a) skew sweep: aux & share0 vs bias
    ax = axes[0][0]
    sweep = rb["skew_sweep"]
    bias = [r["bias"] for r in sweep]
    aux = [r["aux"] for r in sweep]
    share0 = [r["expert0_share"] for r in sweep]
    ax.plot(bias, aux, marker="o", color=COLORS["skew"], linewidth=2.0, markersize=5.5,
            label="aux = E·Σ f_i·P_i")
    ax.axhline(1.0, linestyle=":", color=COLORS["theory"], linewidth=1.2)
    ax.axhline(float(num_experts), linestyle=":", color=COLORS["theory"], linewidth=1.2)
    ax.text(4.3, 1.45, "균일 라우팅 최솟값 1", fontsize=7.5, color=COLORS["gray"])
    ax.text(0.15, num_experts - 0.55, f"한 expert에 전부 몰림 → {num_experts}", fontsize=7.5,
            color=COLORS["gray"])
    ax.set_xlabel("expert 0 로짓에 더한 bias b")
    ax.set_ylabel("aux (α=1)", color=COLORS["skew"])
    ax.set_ylim(0, num_experts + 0.6)
    ax2 = ax.twinx()
    ax2.plot(bias, share0, marker="s", color=COLORS["k1"], linewidth=1.8, markersize=5.0,
             linestyle="--", label="expert 0 점유율")
    ax2.axhline(1.0 / num_experts, linestyle=":", color=COLORS["k1"], linewidth=1.0, alpha=0.6)
    ax2.set_ylabel("expert 0 점유율", color=COLORS["k1"])
    ax2.set_ylim(0, 1.05)
    row_b1 = next(r for r in sweep if abs(r["bias"] - 1.0) < 1e-9)
    _note(
        ax,
        f"b=1: 점유율 {row_b1['expert0_share'] * 100:.1f}%\naux={row_b1['aux']:.2f}",
        xy=(1.0, row_b1["aux"]),
        xytext=(2.3, 4.4),
    )
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=7.6, loc="center right")
    _style(ax, "(a) 쏠리면 aux가 1 → E로 커진다 (E=8, top-1)")

    # (b) top-k별 부하 분포
    ax = axes[0][1]
    rows = rb["by_top_k"]
    xs = np.arange(num_experts)
    width = 0.8 / max(1, len(rows))
    bar_colors = {"1": COLORS["k1"], "2": COLORS["k2"], "4": COLORS["k4"]}
    for idx_row, row in enumerate(rows):
        k = int(row["top_k"])
        offset = (idx_row - (len(rows) - 1) / 2) * width
        ax.bar(
            xs + offset,
            [s * 100 for s in row["shares"]],
            width=width * 0.92,
            color=bar_colors.get(str(k), COLORS["k1"]),
            edgecolor="white",
            label=(
                f"k={k}: aux {row['aux']:.3f}, 유효 {row['effective_experts']:.2f}, "
                f"max {row['max_share'] * 100:.1f}%"
            ),
        )
    ax.axhline(100.0 / num_experts, linestyle="--", color=COLORS["uniform"], linewidth=1.2,
               label=f"균일 {100.0 / num_experts:.1f}%")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"E{i}" for i in range(num_experts)])
    ax.set_xlabel("expert")
    ax.set_ylabel("배정 점유율 (%)")
    ax.set_ylim(0, max(max(r["shares"]) for r in rows) * 100 * 1.45)
    ax.legend(fontsize=7.3, loc="upper right")
    _style(ax, "(b) top-k를 키우면 부하가 균일해진다 (무작위 gate, N=1024)")

    # (c) drop rate vs capacity factor (N=1024)
    ax = axes[1][0]
    gates = cap["gates"]
    cf_list = [d["capacity_factor"] for d in gates["orthogonal"][1]["drops"]] \
        if len(gates["orthogonal"]) > 1 else [d["capacity_factor"] for d in gates["orthogonal"][0]["drops"]]
    gate_styles = (
        ("orthogonal", "직교 gate (균형)", COLORS["orth"], "o"),
        ("random", "무작위 gate (약한 불균형)", COLORS["random"], "s"),
        ("skew", "쏠린 gate (bias)", COLORS["skew"], "^"),
    )
    for gate_name, label, color, marker in gate_styles:
        rows_n = gates[gate_name]
        entry = next((r for r in rows_n if r["num_tokens"] == 1024), rows_n[0])
        drop_rates = [d["drop_rate"] * 100 for d in entry["drops"]]
        ax.plot(cf_list, drop_rates, marker=marker, color=color, linewidth=2.0, markersize=5.5,
                label=f"{label} — max {entry['max_share'] * 100:.1f}%")
        if gate_name == "orthogonal":
            theory = [d["theory_drop_rate"] * 100 for d in entry["drops"]]
            ax.plot(cf_list, theory, linestyle="--", color=color, linewidth=1.3, marker="x",
                    markersize=5.5, label="직교 gate 이론(이항 꼬리)")
        ax.axvline(entry["needed_capacity_factor"], color=color, linestyle=":", linewidth=1.0,
                   alpha=0.55)
    ax.set_xlabel("capacity_factor (C = ceil(cf·N·k/E))")
    ax.set_ylabel("버려진 배정 비율 (%)")
    ax.set_ylim(-2, 62)
    ax.legend(fontsize=7.4, loc="upper right")
    entry_orth = next((r for r in gates["orthogonal"] if r["num_tokens"] == 1024), gates["orthogonal"][0])
    _note(
        ax,
        f"cf=1.0에서 직교 gate {entry_orth['drops'][0]['drop_rate'] * 100:.1f}%\n"
        f"(이론 {entry_orth['drops'][0]['theory_drop_rate'] * 100:.1f}%), "
        f"필요 cf={entry_orth['needed_capacity_factor']:.2f}",
        xy=(1.0, entry_orth["drops"][0]["drop_rate"] * 100),
        xytext=(1.45, 10.0),
    )
    _style(ax, "(c) 쏠린 라우터는 capacity를 낭비한다 (N=1024, E=8, top-1)")

    # (d) drop rate at cf=1.0 vs N (orthogonal)
    ax = axes[1][1]
    orth_rows = sorted(gates["orthogonal"], key=lambda r: r["num_tokens"])
    ns = [r["num_tokens"] for r in orth_rows]
    measured = [r["drops"][0]["drop_rate"] * 100 for r in orth_rows]
    theory = [r["drops"][0]["theory_drop_rate"] * 100 for r in orth_rows]
    ax.plot(ns, measured, marker="o", color=COLORS["orth"], linewidth=2.0, markersize=6.0,
            label="측정 (토큰 순서 배정, cf=1.0)")
    ax.plot(ns, theory, linestyle="--", color=COLORS["theory"], linewidth=1.5, marker="x",
            markersize=6.0, label="이항분포 꼬리 이론")
    ref = [measured[0] * (ns[0] / n) ** 0.5 for n in ns]
    ax.plot(ns, ref, linestyle=":", color=COLORS["skew"], linewidth=1.4,
            label="~1/√N 기준선")
    ax.set_xscale("log", base=2)
    ax.set_xticks(ns)
    ax.set_xticklabels([str(n) for n in ns])
    ax.set_xlabel("배치 토큰 수 N (로그 스케일)")
    ax.set_ylabel("버려진 배정 비율 (%)")
    for idx_n, (n, m, t) in enumerate(zip(ns, measured, theory)):
        offset = (0, 12) if idx_n % 2 == 0 else (14, 8)
        ax.annotate(f"{m:.2f}%", (n, m), textcoords="offset points", xytext=offset,
                    fontsize=7.5, ha="center", color=COLORS["orth"])
    ax.set_ylim(0, max(measured) * 1.5)
    ax.legend(fontsize=7.5, loc="upper right")
    _style(ax, "(d) 균형 라우터에서도 cf=1.0이면 N에 따라 ~1/√N만큼 버린다")

    fig.tight_layout(pad=1.4, h_pad=3.0, w_pad=2.6)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# 그림 2: 특화 학습 · 붕괴 초기화 · 파라미터 산술
# ---------------------------------------------------------------------------
def plot_specialization_efficiency(data: dict, path: str) -> str:
    tr = data["training"]
    eff = data["efficiency"]

    fig, axes = plt.subplots(2, 2, figsize=(16.0, 11.6))

    # (a) 학습 곡선 (정상 초기화)
    ax = axes[0][0]
    cfg = {c["name"]: c for c in tr["configs"]}
    order = [
        "dense_h16", "dense_h32", "moe_top1_a0", "moe_top1_a0.01",
        "moe_top1_a0.05", "moe_top1_a0.2", "moe_top2_a0.05",
    ]
    for name in order:
        row = cfg[name]
        steps = row["eval_steps"]
        curve = np.array(row["curve_mean"], dtype=float)
        err = np.array(row["curve_std"], dtype=float)
        color = CONFIG_COLORS[name]
        linestyle = "--" if row["kind"] == "dense" else "-"
        ax.plot(steps, curve, marker="o", markersize=4.0, linewidth=1.9, color=color,
                linestyle=linestyle, label=f"{CONFIG_LABELS[name]} — {row['mse_mean']:.4f}")
        ax.fill_between(steps, np.maximum(curve - err, 1e-5), curve + err, color=color, alpha=0.13)
    ax.axhline(tr["setup"]["target_variance"], linestyle=":", color=COLORS["gray"], linewidth=1.1)
    ax.text(150, tr["setup"]["target_variance"] * 1.12, f"목표 분산 {tr['setup']['target_variance']:.3f}",
            fontsize=7.4, color=COLORS["gray"])
    ax.set_yscale("log")
    ax.set_xlabel("학습 스텝")
    ax.set_ylabel("평가 MSE (로그)")
    ax.legend(fontsize=6.9, loc="upper right")
    _style(ax, "(a) 군집별 함수 과제: MoE(활성 244p)가 dense(280~552p)를 이긴다")

    # (b) 라우팅 혼동행렬 히트맵
    ax = axes[0][1]
    heat_cfg = tr["heatmap_config"]
    cm = np.array(tr["heatmap_confusion_fractions"], dtype=float)
    entry = cfg[heat_cfg]
    im = ax.imshow(cm, cmap="Blues", vmin=0.0, vmax=1.0, aspect="auto")
    num_clusters = cm.shape[0]
    for c in range(num_clusters):
        for e in range(cm.shape[1]):
            value = cm[c, e]
            ax.text(e, c, f"{value * 100:.0f}%", ha="center", va="center", fontsize=9.0,
                    color="white" if value > 0.55 else "#1f2937")
    ax.set_xticks(range(cm.shape[1]))
    ax.set_xticklabels([f"E{e}" for e in range(cm.shape[1])])
    ax.set_yticks(range(num_clusters))
    ax.set_yticklabels([f"군집 {c}" for c in range(num_clusters)])
    ax.set_xlabel("라우팅된 expert")
    ax.set_ylabel("데이터 군집")
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03, label="군집 내 비율")
    ax.set_title(
        f"(b) {heat_cfg} 라우팅 (seed 0 히트맵 · 3시드 평균): 순도 {entry['purity_mean'] * 100:.1f}% · "
        f"1:1 정확도 {entry['perm_accuracy_mean'] * 100:.1f}% · NMI {entry['nmi_mean']:.2f}",
        fontsize=10.6, pad=8,
    )

    # (c) 붕괴 초기화: α별 최종 expert 점유율
    ax = axes[1][0]
    coll = tr["collapsed_configs"]
    n_cfg = len(coll)
    width = 0.8 / max(1, n_cfg)
    shares = np.array([row["shares_mean"] for row in coll], dtype=float) * 100
    n_exp = shares.shape[1]
    xs = np.arange(n_exp)
    for idx_cfg, row in enumerate(coll):
        offset = (idx_cfg - (n_cfg - 1) / 2) * width
        ax.bar(
            xs + offset,
            shares[idx_cfg],
            width=width * 0.92,
            color=COLLAPSED_COLORS.get(row["name"], COLORS["k1"]),
            edgecolor="white",
            label=(
                f"{COLLAPSED_LABELS.get(row['name'], row['name'])}: NMI {row['nmi_mean']:.2f}, "
                f"aux {row['aux_mean']:.2f}, MSE {row['mse_mean']:.3f}"
            ),
        )
    ax.axhline(100.0 / n_exp, linestyle="--", color=COLORS["uniform"], linewidth=1.2)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"E{e}" for e in range(n_exp)])
    ax.set_xlabel("expert")
    ax.set_ylabel("최종 점유율 (%)")
    init_share = coll[0]["init_shares_mean"][0] * 100
    ax.text(0.36, 0.96, f"초기 상태: expert 0에 {init_share:.0f}% (붕괴 초기화)\n점선 = 균일 {100.0 / n_exp:.0f}%",
            transform=ax.transAxes, va="top", fontsize=7.6,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#bbbbbb", alpha=0.93))
    ax.set_ylim(0, 100)
    ax.legend(fontsize=7.0, loc="upper right")
    _style(ax, "(c) 붕괴 초기화에서 α=0은 그대로 붕괴, α=0.05는 균형 회복")

    # (d) 파라미터 산술: E에 따른 총/활성 파라미터
    ax = axes[1][1]
    sweep = eff["expert_sweep"]
    series = {}
    for row in sweep:
        series.setdefault((row["num_experts"], row["top_k"]), row)
    experts_sorted = sorted({row["num_experts"] for row in sweep})
    total = [series[(e, 1)]["total_params"] / 1e9 for e in experts_sorted]
    ax.plot(experts_sorted, total, marker="o", color=COLORS["total"], linewidth=2.2, markersize=5.5,
            label="총 파라미터 (E에 비례, 메모리)")
    k_styles = (
        (1, COLORS["k1"], "o", "활성 파라미터 top-1"),
        (2, COLORS["k2"], "s", "활성 파라미터 top-2"),
        (4, COLORS["k4"], "^", "활성 파라미터 top-4"),
    )
    for k, color, marker, label in k_styles:
        xs_e = [e for e in experts_sorted if (e, k) in series]
        vals = [series[(e, k)]["active_params"] / 1e9 for e in xs_e]
        ax.plot(xs_e, vals, marker=marker, color=color, linewidth=1.9, markersize=5.0, label=label)
    ax.axhline(6.7387, linestyle="--", color=COLORS["dense"], linewidth=1.2)
    ax.text(20, 8.6, "dense 7B급 6.74B (전부 활성)", fontsize=7.4, color=COLORS["dense"])
    arch = {row["key"]: row for row in eff["architectures"]}
    mix = arch["mixtral_8x7b"]
    ax.scatter([8], [mix["active_params"] / 1e9], s=120, marker="*", color=COLORS["skew"], zorder=5,
               label="Mixtral 8×7B (E=8, top-2, d_ff=14336)")
    _note(
        ax,
        f"Mixtral 8×7B: 총 {mix['total_params'] / 1e9:.1f}B\n"
        f"활성 {mix['active_params'] / 1e9:.1f}B ({mix['active_fraction'] * 100:.1f}%)\n"
        f"희소성 {mix['sparsity_ratio']:.2f}× · fp16 {mix['fp16_total_gib']:.1f} GiB 상주",
        xy=(8, mix["active_params"] / 1e9),
        xytext=(18, 1.3),
    )
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(experts_sorted)
    ax.set_xticklabels([str(e) for e in experts_sorted])
    ax.set_xlabel("expert 수 E (로그 스케일)")
    ax.set_ylabel("파라미터 수 (십억, 로그)")
    ax.legend(fontsize=7.1, loc="upper left")
    _style(ax, "(d) expert를 늘리면 메모리는 선형, 활성 연산은 top-k만큼만")

    fig.tight_layout(pad=1.4, h_pad=3.0, w_pad=2.6)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def main() -> None:
    _set_korean_font()
    os.makedirs(FIGURE_DIR, exist_ok=True)
    data = _load()
    p1 = plot_routing_load(data, os.path.join(FIGURE_DIR, "day16_moe_routing_load.png"))
    p2 = plot_specialization_efficiency(
        data, os.path.join(FIGURE_DIR, "day16_moe_specialization_efficiency.png")
    )
    print("저장:", p1)
    print("저장:", p2)


if __name__ == "__main__":
    main()
