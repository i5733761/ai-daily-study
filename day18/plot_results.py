"""Day 18 시각화 - 실험 결과(JSON)를 그림 두 장으로 그린다.

    figures/day18_weight_quant_error.png
        (a) 이상치 채널이 있는 가중치에서 INT4 대칭·비대칭 × 스케일 배치별 SQNR
        (b) 비트 수(8→2)에 따른 SQNR — per_tensor / per_channel / g128 / g32
        (c) 이상치 배율(1→64×)에 따른 SQNR — per_tensor의 비단조 붕괴와 회복
        (d) 그룹 크기(16→256)에 따른 SQNR — 대칭/비대칭, per_channel 기준선

    figures/day18_outlier_smooth_bandwidth.png
        (a) 활성화 채널별 최대 절대값 — +20 상시 이상치 채널 6개
        (b) 출력 Y=WX의 상대 오차: W-only INT8/INT4, W8A8 per-tensor/token, SmoothQuant, AWQ
            (+ GPTQ 수치 주석)
        (c) α 스윕: SmoothQuant(α=0.5 최소)와 AWQ(α=0.3 최소) — U자 곡선
        (d) H100 배치 1 디코드 토큰/초: 7B/70B × fp16/INT8/INT4/INT3 (GPU 수 포함)

이 스크립트만 matplotlib(와 numpy)를 쓴다. 다른 파일은 표준 라이브러리만 사용한다.

    python3 -m pip install matplotlib
    python3 day18/plot_results.py
"""

from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
RESULT_PATH = os.path.join(HERE, "results", "day18_results.json")
FIGURE_DIR = os.path.join(HERE, "figures")

COLORS = {
    "per_tensor": "#d1495b",
    "per_channel": "#e08b00",
    "g128": "#2a9d8f",
    "g64": "#1f6feb",
    "g32": "#9b5de5",
    "sym": "#1f6feb",
    "asym": "#e08b00",
    "gray": "#666666",
    "light": "#9aa3b2",
    "p7": "#1f6feb",
    "p70": "#d1495b",
    "sq": "#2a9d8f",
    "awq": "#9b5de5",
    "w8": "#d1495b",
    "w4": "#e08b00",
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
    ax.set_title(title, fontsize=11.2, pad=8)
    ax.grid(alpha=0.25, linestyle="--", linewidth=0.7)
    ax.set_axisbelow(True)


def _box(ax, text: str, x: float = 0.02, y: float = 0.98, ha: str = "left", va: str = "top", fontsize: float = 7.6) -> None:
    ax.text(
        x, y, text, transform=ax.transAxes, ha=ha, va=va, fontsize=fontsize,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="white", edgecolor="#bbbbbb", alpha=0.94),
    )


# ---------------------------------------------------------------------------
# 그림 1: 가중치 양자화 오차
# ---------------------------------------------------------------------------
def plot_weight_quant_error(data: dict, path: str) -> str:
    wq = data["weight_quant_error"]
    schemes = wq["schemes"]
    cfg = wq["config"]

    def sink(bits, sym, gran, g=None):
        return next(
            s for s in schemes
            if s["bits"] == bits and s["symmetric"] is sym and s["gran"] == gran and s["group_size"] == g
        )

    fig, axes = plt.subplots(2, 2, figsize=(16.0, 11.6))

    # (a) INT4 스케일 배치별 SQNR (대칭/비대칭)
    ax = axes[0][0]
    labels = ["per_tensor", "per_channel", "group 128", "group 64", "group 32"]
    keys = [("per_tensor", None), ("per_channel", None), ("per_group", 128), ("per_group", 64), ("per_group", 32)]
    xs = list(range(len(keys)))
    width = 0.36
    sym_vals = [sink(4, True, gran, g)["sqnr_db"] for gran, g in keys]
    asym_vals = [sink(4, False, gran, g)["sqnr_db"] for gran, g in keys]
    b1 = ax.bar([x - width / 2 for x in xs], sym_vals, width=width, color=COLORS["sym"], label="대칭 INT4 (15레벨)")
    b2 = ax.bar([x + width / 2 for x in xs], asym_vals, width=width, color=COLORS["asym"], label="비대칭 INT4 (16레벨)")
    for rect, v in list(zip(b1, sym_vals)) + list(zip(b2, asym_vals)):
        ax.text(rect.get_x() + rect.get_width() / 2, v + (0.35 if v >= 0 else -1.1), f"{v:.1f}", ha="center", fontsize=7.3)
    ref8 = sink(8, True, "per_group", 128)["sqnr_db"]
    ax.axhline(ref8, color=COLORS["g128"], linestyle=":", linewidth=1.3)
    ax.text(len(keys) - 0.5, ref8 + 0.4, f"INT8 g128 대칭 {ref8:.1f} dB", ha="right", fontsize=7.4, color=COLORS["g128"])
    ax.axhline(0.0, color="#333333", linewidth=0.8)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=8.4)
    ax.set_ylabel("가중치 SQNR (dB)")
    ax.legend(fontsize=7.8, loc="upper left")
    _box(ax, f"가중치 {cfg['rows']}×{cfg['cols']}, 이상치 열 {cfg['outlier_channels']}개(×{cfg['outlier_strength']:.0f})\n"
             f"per_tensor 비대칭은 이상치가 min~max를 넓혀 음수가 된다", 0.02, 0.80)
    _style(ax, "(a) 이상치가 있으면 per_tensor는 무너지고, g128 그룹 하나로 per_channel에 붙는다")

    # (b) 비트 스윕
    ax = axes[0][1]
    bits_sweep = wq["bits_sweep"]
    bits = [r["bits"] for r in bits_sweep]
    for key, label in (("per_tensor", "per_tensor"), ("per_channel", "per_channel"), ("g128", "group 128"), ("g32", "group 32")):
        vals = [r[key] for r in bits_sweep]
        ax.plot(bits, vals, marker="o", linewidth=1.9, markersize=5, color=COLORS[key], label=label)
    ax.invert_xaxis()
    ax.set_xticks(bits)
    ax.set_xlabel("비트 수 (INTb, 대칭)")
    ax.set_ylabel("가중치 SQNR (dB)")
    ax.legend(fontsize=7.8, loc="upper left")
    b4 = next(r for r in bits_sweep if r["bits"] == 4)
    b2 = next(r for r in bits_sweep if r["bits"] == 2)
    _box(ax, f"4비트에서 g32 − per_tensor = {b4['g32'] - b4['per_tensor']:.1f} dB\n"
             f"per_channel − per_tensor = {b4['per_channel'] - b4['per_tensor']:.1f} dB\n"
             f"2비트에서도 g32 = {b2['g32']:.1f} dB (per_tensor {b2['per_tensor']:.1f})", 0.98, 0.62, ha="right", va="top")
    _style(ax, "(b) 비트를 하나 줄일 때마다 ~6 dB씩 — 그룹(g=128~32)이 5~10 dB를 되돌린다")

    # (c) 이상치 배율 스윕
    ax = axes[1][0]
    osweep = wq["outlier_sweep"]
    strengths = [r["strength"] for r in osweep]
    for key, label in (("per_tensor", "per_tensor"), ("per_channel", "per_channel"), ("g128", "group 128"), ("g32", "group 32")):
        vals = [r[key] for r in osweep]
        ax.plot(strengths, vals, marker="o", linewidth=1.9, markersize=5, color=COLORS[key], label=label)
    dip = min(osweep, key=lambda r: r["per_tensor"])
    ax.annotate(
        f"per_tensor 최저 {dip['per_tensor']:.1f} dB (×{dip['strength']})",
        xy=(dip["strength"], dip["per_tensor"]),
        xytext=(1.25, 4.2),
        fontsize=7.6, color=COLORS["per_tensor"],
        arrowprops=dict(arrowstyle="->", color=COLORS["gray"], linewidth=1.0),
    )
    ax.text(
        0.98, 0.04,
        "SQNR은 에너지 가중 비율 → 이상치가 너무 크면(×64)\n지배 채널이 상대적으로 정확해져 per_tensor도 회복.\n그래도 g32가 모든 배율에서 per_tensor보다 높다.",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=7.4,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#bbbbbb", alpha=0.94),
    )
    ax.set_xscale("log", base=2)
    ax.set_xticks(strengths)
    ax.set_xticklabels([f"×{s}" for s in strengths])
    ax.set_xlabel("이상치 입력 채널의 배율")
    ax.set_ylabel("가중치 SQNR (dB)")
    ax.legend(fontsize=7.8, loc="upper right")
    _style(ax, "(c) 이상치 배율 스윕 (INT4 대칭) — per_tensor의 붕괴와 비단조 회복")

    # (d) 그룹 크기 스윕
    ax = axes[1][1]
    gsweep = wq["group_sweep"]
    gs = [r["group_size"] for r in gsweep]
    ax.plot(gs, [r["sym"] for r in gsweep], marker="o", linewidth=1.9, color=COLORS["sym"], label="대칭 INT4")
    ax.plot(gs, [r["asym"] for r in gsweep], marker="s", linewidth=1.9, color=COLORS["asym"], label="비대칭 INT4")
    pc_sym = sink(4, True, "per_channel")["sqnr_db"]
    pc_asym = sink(4, False, "per_channel")["sqnr_db"]
    ax.axhline(pc_sym, color=COLORS["sym"], linestyle=":", linewidth=1.1)
    ax.axhline(pc_asym, color=COLORS["asym"], linestyle=":", linewidth=1.1)
    ax.text(gs[0], pc_asym + 0.3, f"per_channel 기준 {pc_asym:.1f} dB (비대칭)", fontsize=7.2, color=COLORS["asym"])
    g128 = next(r for r in gsweep if r["group_size"] == 128)
    ax.annotate(
        f"g=128: 대칭 {g128['sym']:.1f} / 비대칭 {g128['asym']:.1f} dB\n→ 4.125 / 4.25 비트/파라미터",
        xy=(128, g128["asym"]), xytext=(16, 10.2), fontsize=7.4,
        arrowprops=dict(arrowstyle="->", color=COLORS["gray"], linewidth=1.0),
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#bbbbbb", alpha=0.94),
    )
    ax.set_xscale("log", base=2)
    ax.set_xticks(gs)
    ax.set_xticklabels([str(g) for g in gs])
    ax.set_xlabel("그룹 크기 g (입력 채널 방향)")
    ax.set_ylabel("가중치 SQNR (dB)")
    ax.legend(fontsize=7.8, loc="upper right")
    _style(ax, "(d) 그룹 크기 스윕 — 비대칭의 이득(~3 dB)이 모든 그룹에서 유지된다")

    fig.tight_layout(pad=1.4, h_pad=3.0, w_pad=2.6)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# 그림 2: 활성화 이상치 · SmoothQuant/AWQ/GPTQ · 대역폭
# ---------------------------------------------------------------------------
def plot_outlier_smooth_bandwidth(data: dict, path: str) -> str:
    op = data["outlier_ptq"]
    gp = data["gptq_compensation"]
    mb = data["memory_bandwidth"]

    fig, axes = plt.subplots(2, 2, figsize=(16.0, 11.6))

    # (a) 활성화 채널 최대 절대값
    ax = axes[0][0]
    stats = op["activation_stats"]
    ch_max = stats["channel_max_abs"]
    outliers = set(op["config"]["outlier_channels"])
    n = len(ch_max)
    normal_x = [j for j in range(n) if j not in outliers]
    normal_y = [ch_max[j] for j in normal_x]
    out_x = sorted(outliers)
    out_y = [ch_max[j] for j in out_x]
    ax.bar(normal_x, normal_y, width=1.0, color=COLORS["light"], label="일반 채널")
    ax.bar(out_x, out_y, width=1.4, color=COLORS["per_tensor"], label="이상치 채널 (6개)")
    med = stats["median_channel_max"]
    ax.axhline(med, color=COLORS["gray"], linestyle="--", linewidth=1.2)
    ax.text(8, med + 0.8, f"채널 최대의 중앙값 {med:.2f}", fontsize=7.4, color=COLORS["gray"])
    for j, v in zip(out_x, out_y):
        ax.text(j, v + 0.5, f"ch{j}", fontsize=7.0, ha="center", color=COLORS["per_tensor"])
    _box(ax, f"활성화 {op['config']['tokens']}토큰×{op['config']['in_dim']}채널\n"
             f"이상치 {op['config']['outlier_channels']}개 채널 = +{op['config']['outlier_mag']:.0f} 상시\n"
             f"최대/중앙값 = {stats['max_to_median_ratio']:.1f}×, 5×중앙값 초과 채널 {stats['channels_over_5x_median']}개", 0.98, 0.98, ha="right", va="top")
    ax.set_ylim(0, 43)
    ax.set_xlabel("입력 채널 번호")
    ax.set_ylabel("채널별 최대 |x|")
    ax.legend(fontsize=7.8, loc="upper right", bbox_to_anchor=(0.99, 0.85))
    _style(ax, "(a) 활성화 이상치: 512채널 중 6개가 다른 채널의 10배 이상")

    # (b) 출력 상대 오차 (로그 x)
    ax = axes[0][1]
    m = {x["name"]: x for x in op["methods"]}
    rows = [
        ("w_only_int8_per_channel_sym", "W-only INT8 per_channel (대칭)", COLORS["p7"]),
        ("w_only_int8_per_channel_asym", "W-only INT8 per_channel (비대칭)", COLORS["p7"]),
        ("w8a8_per_tensor_per_tensor", "W8A8 per-tensor / per-tensor (기본)", COLORS["w8"]),
        ("w8a8_per_channel_per_tensor", "W8A8 per_channel / per-tensor", COLORS["w8"]),
        ("w8a8_per_tensor_per_token", "W8A8 per-tensor / per_token", COLORS["w8"]),
        ("w8a8_per_channel_per_token", "W8A8 per_channel / per_token", COLORS["w8"]),
        ("w8a8_smoothquant_pertensor", "SmoothQuant α=0.5 per-tensor", COLORS["sq"]),
        ("w8a8_smoothquant_perchannel_pertoken", "SmoothQuant α=0.5 pc+per_token", COLORS["sq"]),
        ("w_only_int4_g128_sym", "W-only INT4 g128 RTN (대칭)", COLORS["w4"]),
        ("w4a16_awq_g128_sym", "AWQ INT4 g128 α=0.3 (대칭)", COLORS["awq"]),
        ("w4a16_awq_g128_asym", "AWQ INT4 g128 α=0.3 (비대칭)", COLORS["awq"]),
    ]
    y = list(range(len(rows)))
    vals = [m[name]["output_rel_error"] for name, _, _ in rows]
    ax.barh(y, vals, color=[c for _, _, c in rows], height=0.68)
    for yi, v in zip(y, vals):
        ax.text(v * 1.1, yi, f"{v:.4f}", va="center", fontsize=7.4)
    ax.set_yticks(y)
    ax.set_yticklabels([label for _, label, _ in rows], fontsize=7.9)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlim(min(vals) / 1.8, max(vals) * 4.5)
    ax.set_xlabel("출력 Y=WX의 상대 프로베니우스 오차 (로그)")
    # GPTQ 수치 주석
    entries = gp["entries"]

    def find(method, bits, g, sym=False, damp=None, act=False):
        for e in entries:
            if (e["method"] == method and e["bits"] == bits and e["group_size"] == g and e["symmetric"] is sym
                    and e["act_order"] is act and (damp is None or e["damp"] == damp)):
                return e
        return None

    r4 = find("rtn", 4, 32)
    g4 = find("gptq", 4, 32, damp=0.01)
    rpc = find("rtn", 4, None)
    gpc = find("gptq", 4, None, damp=0.01)
    lines = ["GPTQ (별도 64×128 실험, 상관 입력 ρ=0.9):"]
    if r4 and g4:
        lines.append(f"4bit g32: RTN {r4['output_rel_error']:.4f} → GPTQ {g4['output_rel_error']:.4f}")
        lines.append(f"  (가중치 오차는 {r4['weight_rel_error']:.4f} → {g4['weight_rel_error']:.4f}로 커짐)")
    if rpc and gpc:
        lines.append(f"4bit per_channel: {rpc['output_rel_error']:.4f} → {gpc['output_rel_error']:.4f}")
    _box(ax, "\n".join(lines), 0.98, 0.04, ha="right", va="bottom", fontsize=7.3)
    _style(ax, "(b) W8A8 기본형보다 SmoothQuant·AWQ가 출력 오차를 크게 줄인다 (INT4는 GPTQ까지)")

    # (c) α 스윕
    ax = axes[1][0]
    sq_curves = op["smoothquant"]["curves"]
    awq_curves = op["awq"]["curves"]
    specs = [
        (sq_curves["wt_pertensor_act_pertensor"], "SmoothQuant per-tensor/per-tensor", COLORS["sq"]),
        (sq_curves["wt_perchannel_act_pertoken"], "SmoothQuant per_channel/per_token", "#1f6feb"),
        (awq_curves["sym"], "AWQ INT4 g128 (대칭)", COLORS["awq"]),
        (awq_curves["asym"], "AWQ INT4 g128 (비대칭)", COLORS["w4"]),
    ]
    for curve, label, color in specs:
        alphas = [r["alpha"] for r in curve]
        errs = [r["output_rel_error"] for r in curve]
        ax.plot(alphas, errs, marker="o", markersize=4.2, linewidth=1.9, color=color, label=label)
        best = min(curve, key=lambda r: r["output_rel_error"])
        ax.scatter([best["alpha"]], [best["output_rel_error"]], s=130, marker="*", color=color, zorder=5)
        ax.annotate(
            f"α={best['alpha']:.1f} · {best['output_rel_error']:.4f}",
            xy=(best["alpha"], best["output_rel_error"]),
            xytext=(best["alpha"] + 0.14, best["output_rel_error"] * (1.28 if best["output_rel_error"] > 0.03 else 0.70)),
            fontsize=7.3, color=color,
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.82),
        )
    ax.axhline(m["w8a8_per_tensor_per_tensor"]["output_rel_error"], color=COLORS["gray"], linestyle="--", linewidth=1.0)
    ax.text(0.01, m["w8a8_per_tensor_per_tensor"]["output_rel_error"] * 1.06,
            f"W8A8 per-tensor 기본 {m['w8a8_per_tensor_per_tensor']['output_rel_error']:.4f}", fontsize=7.2, color=COLORS["gray"])
    ax.axhline(m["w_only_int4_g128_sym"]["output_rel_error"], color=COLORS["gray"], linestyle=":", linewidth=1.0)
    ax.text(0.01, m["w_only_int4_g128_sym"]["output_rel_error"] * 1.07,
            f"INT4 g128 RTN {m['w_only_int4_g128_sym']['output_rel_error']:.4f}", fontsize=7.2, color=COLORS["gray"])
    ax.set_yscale("log")
    ax.set_xticks([r["alpha"] for r in sq_curves["wt_pertensor_act_pertensor"]])
    ax.set_xlabel("α (0=가중치 쪽으로 정규화, 1=활성화 쪽으로 정규화)")
    ax.set_ylabel("출력 상대 오차 (로그)")
    ax.legend(fontsize=7.6, loc="upper center")
    ax.set_ylim(0.006, 0.6)
    _style(ax, "(c) α 스윕 — 두 방법 모두 U자: SmoothQuant α=0.5, AWQ α=0.3이 최소")

    # (d) H100 배치 1 디코드 토큰/초
    ax = axes[1][1]
    fmt_order = ["fp16", "int8_per_channel_sym", "int8_g128_sym", "int4_g128_sym", "int4_g128_asym", "int4_g64_asym", "int3_g128_asym"]
    short = ["fp16", "INT8\npc", "INT8\ng128", "INT4 g128\n대칭", "INT4 g128\n비대칭", "INT4 g64\n비대칭", "INT3 g128\n비대칭"]
    xs = list(range(len(fmt_order)))
    width = 0.38
    for offset, model, color, label in ((-width / 2, "7B", COLORS["p7"], "7B (6.74Bp)"), (width / 2, "70B", COLORS["p70"], "70B (69.0Bp)")):
        rows_m = {r["name"]: r for r in mb["models"][model]["formats"]}
        toks = [rows_m[f]["tokens_per_s"] for f in fmt_order]
        bars = ax.bar([x + offset for x in xs], toks, width=width, color=color, alpha=0.9, label=label)
        for rect, f in zip(bars, fmt_order):
            row = rows_m[f]
            top = row["tokens_per_s"]
            ax.text(rect.get_x() + rect.get_width() / 2, top + 10, f"{top:.0f}", ha="center", fontsize=6.9)
            if model == "70B":
                gpu_txt = f"{row['gpus']}GPU"
                ax.text(rect.get_x() + rect.get_width() / 2, -110, gpu_txt, ha="center", fontsize=6.3, color=COLORS["p70"])
    rows70 = {r["name"]: r for r in mb["models"]["70B"]["formats"]}
    _box(ax, f"70B: fp16 2GPU ×1.00 → INT8 pc 1GPU ×{rows70['int8_per_channel_sym']['speedup_vs_fp16']:.2f} "
             f"(이득 0!) → INT4 g128 대칭 1GPU ×{rows70['int4_g128_sym']['speedup_vs_fp16']:.2f}\n"
             f"7B: fp16 ×1.00 → INT8 pc ×{next(r for r in mb['models']['7B']['formats'] if r['name'] == 'int8_per_channel_sym')['speedup_vs_fp16']:.2f} "
             f"→ INT4 g128 대칭 ×{next(r for r in mb['models']['7B']['formats'] if r['name'] == 'int4_g128_sym')['speedup_vs_fp16']:.2f}",
             0.02, 0.98, fontsize=7.3)
    ax.set_xticks(xs)
    ax.set_xticklabels(short, fontsize=7.8)
    ax.set_ylabel("H100 배치 1 디코드 토큰/초 (메모리 바운드)")
    ax.set_ylim(-300, 1420)
    ax.legend(fontsize=7.8, loc="upper right")
    _style(ax, "(d) 메모리 대역폭 산술 — 70B INT8은 GPU 2→1장이 되어 속도 이득이 없다")

    fig.tight_layout(pad=1.4, h_pad=3.0, w_pad=2.6)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def main() -> None:
    _set_korean_font()
    os.makedirs(FIGURE_DIR, exist_ok=True)
    data = _load()
    p1 = plot_weight_quant_error(data, os.path.join(FIGURE_DIR, "day18_weight_quant_error.png"))
    p2 = plot_outlier_smooth_bandwidth(data, os.path.join(FIGURE_DIR, "day18_outlier_smooth_bandwidth.png"))
    print("저장:", p1)
    print("저장:", p2)


if __name__ == "__main__":
    main()
