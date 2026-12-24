"""Day 11 시각화 - 실험 결과(JSON)를 그림 두 장으로 그린다.

    figures/day11_kv_quant_error.png
        (a) 양자화 배치별 K·V SQNR (dB) — K는 채널 이상치, V는 토큰 이상치
        (b) Key 채널별 max |K|와 INT4 per-token/per-channel의 채널별 최대 오차 (이상치 채널 음영)
        (c) fp16 대비 양자화 KV 캐시 어텐션의 출력 상대 오차와 argmax 일치율 (K만/V만/둘 다)
        (d) INT4 Key group(t, g) 스윕: SQNR vs 출력 상대 오차 (g=16/32/64/128 + per-token/per-channel)

    figures/day11_kv_quant_quality.png
        (a) 학습된 GQA(H=2, KV=2) 이중 조회 과제: KV 캐시 양자화별 평가 MSE (로그, 기준선 표시)
        (b) LLM급 KV 캐시 크기 (fp16 / INT8 / INT4 / 혼합) — 7B MHA·7B GQA·70B GQA
        (c) 컨텍스트 512..16384에서 정밀도별 KV 캐시 크기 (32층 · KV 32 · head_dim 128 산술)
        (d) 이상치 유형별 INT4 per-token vs per-channel 오차 — K는 채널, V는 토큰

이 스크립트만 matplotlib(와 numpy)를 쓴다. 다른 파일은 표준 라이브러리만 사용한다.

    python3 -m pip install matplotlib
    python3 day11/plot_results.py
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
RESULT_PATH = os.path.join(HERE, "results", "day11_results.json")
FIGURE_DIR = os.path.join(HERE, "figures")

COLORS = {
    "k": "#1f6feb",
    "v": "#e08b00",
    "token": "#d1495b",
    "channel": "#2a9d5c",
    "gray": "#666666",
    "accent": "#7e57c2",
    "light": "#b8c4d6",
    "fp16": "#8a8f98",
    "int8": "#1f6feb",
    "int4": "#d1495b",
    "mixed": "#2a9d5c",
}

# 그림 1(a)에 그릴 배치 8종 (긴 라벨은 두 줄로)
SCHEME_ORDER = (
    "int8_token",
    "int8_channel",
    "int4_token",
    "int4_channel",
    "int4_group_t32",
    "int4_group_c32",
    "int4_token_asym",
    "int4_channel_asym",
)
SCHEME_LABELS = {
    "int8_token": "INT8\n토큰",
    "int8_channel": "INT8\n채널",
    "int4_token": "INT4\n토큰",
    "int4_channel": "INT4\n채널",
    "int4_group_t32": "INT4\ngroup(t,32)",
    "int4_group_c32": "INT4\ngroup(c,32)",
    "int4_token_asym": "INT4 토큰\n비대칭",
    "int4_channel_asym": "INT4 채널\n비대칭",
}

PRECISION_ORDER = ("fp16", "int8_token", "int4_group32", "int4_token", "mixed_k4c_v8t")
PRECISION_LABELS = {
    "fp16": "fp16",
    "int8_token": "INT8\nper-token",
    "int4_group32": "INT4\ngroup(t,32)",
    "int4_token": "INT4\nper-token",
    "mixed_k4c_v8t": "K INT4 채널\n+ V INT8 토큰",
}
PRECISION_COLORS = {
    "fp16": "#8a8f98",
    "int8_token": "#1f6feb",
    "int4_group32": "#d1495b",
    "int4_token": "#e08b00",
    "mixed_k4c_v8t": "#2a9d5c",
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
# 그림 1: 양자화 오차와 어텐션 오차
# ---------------------------------------------------------------------------
def plot_quant_error(data: dict, path: str) -> str:
    quant = data["quantization_error_experiment"]
    attn = data["attention_error_experiment"]
    key_profile = quant["key_channel_profile"]

    fig, axes = plt.subplots(2, 2, figsize=(16.0, 11.6))

    # (a) SQNR K vs V
    ax = axes[0][0]
    by_name = {row["name"]: row for row in quant["rows"]}
    names = [n for n in SCHEME_ORDER if n in by_name]
    x = np.arange(len(names))
    width = 0.38
    k_vals = [by_name[n]["k_sqnr_db"] for n in names]
    v_vals = [by_name[n]["v_sqnr_db"] for n in names]
    ax.bar(x - width / 2, k_vals, width, color=COLORS["k"], label="K (채널 이상치)")
    ax.bar(x + width / 2, v_vals, width, color=COLORS["v"], label="V (토큰 이상치)")
    for i, (k, v) in enumerate(zip(k_vals, v_vals)):
        ax.text(i - width / 2, k + 0.6, f"{k:.1f}", ha="center", va="bottom", fontsize=7.6)
        ax.text(i + width / 2, v + 0.6, f"{v:.1f}", ha="center", va="bottom", fontsize=7.6)
    ax.set_xticks(x)
    ax.set_xticklabels([SCHEME_LABELS[n] for n in names], fontsize=8.4)
    ax.set_ylabel("SQNR (dB, 높을수록 좋음)")
    ax.set_ylim(0, max(max(k_vals), max(v_vals)) * 1.2)
    _style(ax, "(a) 양자화 배치별 SQNR — K는 채널, V는 토큰 배치가 유리")
    ax.legend(fontsize=8.4, loc="upper right", frameon=True)

    # (b) Key 채널 프로필
    ax = axes[0][1]
    channel_max = np.array(key_profile["channel_max_abs"])
    err_token = np.array(key_profile["int4_token_max_abs_error"])
    err_channel = np.array(key_profile["int4_channel_max_abs_error"])
    cols = np.arange(len(channel_max))
    for ch in key_profile["outlier_channels"]:
        ax.axvspan(ch - 0.5, ch + 0.5, color=COLORS["accent"], alpha=0.16, linewidth=0)
    ax.plot(cols, channel_max, color=COLORS["gray"], linewidth=1.6, label="채널별 max |K| (원본)")
    ax.plot(cols, err_token, color=COLORS["token"], linewidth=1.8, marker="o", markersize=3.0,
            label="INT4 per-token 최대 오차")
    ax.plot(cols, err_channel, color=COLORS["channel"], linewidth=1.8, marker="s", markersize=3.0,
            label="INT4 per-channel 최대 오차")
    ax.set_yscale("log")
    ax.set_xlim(-0.8, len(channel_max) - 0.2)
    ax.set_xlabel("채널(특징 차원) 인덱스")
    ax.set_ylabel("값 크기 / 절대 오차 (로그)")
    ax.annotate(
        "음영 = Key 이상치 채널 4개\n"
        f"일반 채널 평균 오차: per-token {key_profile['normal_channel_mean_error_int4_token']:.3f} "
        f"vs per-channel {key_profile['normal_channel_mean_error_int4_channel']:.3f}\n"
        f"이상치 채널 평균 오차: per-token {key_profile['outlier_channel_mean_error_int4_token']:.3f} "
        f"vs per-channel {key_profile['outlier_channel_mean_error_int4_channel']:.3f}",
        xy=(0.99, 0.04),
        xycoords="axes fraction",
        ha="right",
        va="bottom",
        fontsize=8.2,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#999999", alpha=0.95),
    )
    _style(ax, "(b) Key 채널별 오차 — per-token 스케일은 이상치 채널에 끌려 일반 채널을 망친다")
    ax.legend(fontsize=8.0, loc="upper right", frameon=True)

    # (c) 어텐션 출력 상대 오차와 argmax 일치율
    ax = axes[1][0]
    attn_rows = [row for row in attn["rows"] if row["name"] != "fp16"]
    attn_rows.sort(key=lambda row: row["output_relative_error"])
    y = np.arange(len(attn_rows))
    rels = [row["output_relative_error"] for row in attn_rows]
    argmax = [row["argmax_match_rate"] for row in attn_rows]
    colors = []
    for row in attn_rows:
        label = row["label"]
        if "K" in label and "V" not in label and "둘" not in label:
            colors.append(COLORS["k"])
        elif "V" in label and "K" not in label and "둘" not in label:
            colors.append(COLORS["v"])
        else:
            colors.append(COLORS["accent"])
    ax.barh(y, rels, 0.62, color=colors, alpha=0.9)
    for i, row in enumerate(attn_rows):
        ax.text(rels[i] + max(rels) * 0.012, y[i],
                f"{rels[i]:.4f} · argmax {row['argmax_match_rate']:.3f}",
                va="center", ha="left", fontsize=8.0)
    ax.set_yticks(y)
    ax.set_yticklabels([row["label"] for row in attn_rows], fontsize=8.4)
    ax.set_xlim(0, max(rels) * 1.55)
    ax.set_xlabel("어텐션 출력 상대 오차 (fp16 대비, 낮을수록 좋음)")
    from matplotlib.patches import Patch

    handles = [
        Patch(facecolor=COLORS["k"], label="K만 양자화 (softmax 가중치를 흔든다)"),
        Patch(facecolor=COLORS["v"], label="V만 양자화 (가중치는 그대로, 출력만 오염)"),
        Patch(facecolor=COLORS["accent"], label="K·V 둘 다"),
    ]
    ax.legend(handles=handles, fontsize=7.8, loc="lower right", frameon=True)
    _style(ax, "(c) 양자화 KV 캐시 어텐션 출력 오차와 argmax 일치율")

    # (d) INT4 key group sweep
    ax = axes[1][1]
    sweep = attn["group_sweep"]["rows"]
    positions = []
    tick_labels = []
    sqnr_vals = []
    out_vals = []
    for idx, row in enumerate(sweep):
        positions.append(idx)
        if row["group_size"] is not None:
            tick_labels.append(f"g={row['group_size']}")
        elif row["name"] == "int4_token":
            tick_labels.append("per-token\n(g=T)")
        else:
            tick_labels.append("per-channel\n(g=T)")
        sqnr_vals.append(row["k_sqnr_db"])
        out_vals.append(row["output_relative_error"])
    x = np.array(positions)
    bars = ax.bar(x, sqnr_vals, 0.58, color=COLORS["k"], alpha=0.82, label="K SQNR (dB, 왼쪽)")
    for i, val in enumerate(sqnr_vals):
        ax.text(x[i], val + 0.4, f"{val:.1f}", ha="center", va="bottom", fontsize=8.0)
    ax.set_xticks(x)
    ax.set_xticklabels(tick_labels, fontsize=8.6)
    ax.set_ylim(0, max(sqnr_vals) * 1.25)
    ax.set_ylabel("K SQNR (dB)")
    ax2 = ax.twinx()
    ax2.plot(x, out_vals, color=COLORS["token"], marker="o", linewidth=2.0, label="출력 상대 오차 (오른쪽)")
    for i, val in enumerate(out_vals):
        ax2.text(x[i], val + max(out_vals) * 0.05, f"{val:.3f}", ha="center", va="bottom",
                 fontsize=8.0, color=COLORS["token"])
    ax2.set_ylim(0, max(out_vals) * 1.32)
    ax2.set_ylabel("어텐션 출력 상대 오차 (V는 fp16)", color=COLORS["token"])
    ax2.tick_params(axis="y", colors=COLORS["token"])
    _style(ax, "(d) INT4 Key group(t,g) 스윕 — 토큰을 묶을수록 SQNR↑, 출력 오차↓")
    lines = bars.patches[0:1]
    legend_handles = [bars, ax2.lines[0]]
    ax.legend(legend_handles, ["K SQNR (dB, 왼쪽)", "출력 상대 오차 (오른쪽)"],
              fontsize=7.8, loc="upper right", frameon=True)

    fig.tight_layout(pad=1.4, h_pad=2.9, w_pad=2.6)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# 그림 2: 품질과 메모리
# ---------------------------------------------------------------------------
def plot_quality_memory(data: dict, path: str) -> str:
    quality = data["quality_experiment"]
    memory = data["memory_experiment"]
    quant = data["quantization_error_experiment"]
    key_profile = quant["key_channel_profile"]
    value_profile = quant["value_token_profile"]

    fig, axes = plt.subplots(2, 2, figsize=(16.0, 11.6))

    # (a) 품질 MSE (가로 막대, 로그)
    ax = axes[0][0]
    q_rows = sorted(quality["rows"], key=lambda row: row["mse_mean"])
    y = np.arange(len(q_rows))
    means = [row["mse_mean"] for row in q_rows]
    stds = [row["mse_std"] for row in q_rows]
    colors = []
    for row in q_rows:
        name = row["name"]
        if name == "fp16":
            colors.append(COLORS["fp16"])
        elif "int8" in name:
            colors.append(COLORS["int8"])
        elif "mixed" in name or "k4c_v8t" in name:
            colors.append(COLORS["mixed"])
        else:
            colors.append(COLORS["int4"])
    ax.barh(y, means, 0.62, xerr=stds, color=colors, alpha=0.9, capsize=3,
            error_kw={"elinewidth": 1.0, "ecolor": "#333333"})
    ax.set_xscale("log")
    for i, row in enumerate(q_rows):
        sqnr = ""
        if row["k_sqnr_db_mean"] is not None and row["v_sqnr_db_mean"] is not None:
            sqnr = f"  (K {row['k_sqnr_db_mean']:.1f} / V {row['v_sqnr_db_mean']:.1f} dB)"
        elif row["k_sqnr_db_mean"] is not None:
            sqnr = f"  (K {row['k_sqnr_db_mean']:.1f} dB)"
        elif row["v_sqnr_db_mean"] is not None:
            sqnr = f"  (V {row['v_sqnr_db_mean']:.1f} dB)"
        ax.text(max(row["mse_mean"] + row["mse_std"], row["mse_mean"] * 1.15) * 1.08, y[i],
                f"{row['mse_mean']:.5g}{sqnr}", va="center", ha="left", fontsize=7.9,
                bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.78),
                zorder=6)
    ax.axvline(quality["config"]["baseline_mse"], color=COLORS["gray"], linestyle=":", linewidth=1.3)
    ax.text(0.99, 0.03, f"기준선(0 예측) {quality['config']['baseline_mse']:.3f}",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=8.0, color=COLORS["gray"])
    ax.set_yticks(y)
    ax.set_yticklabels([row["label"] for row in q_rows], fontsize=8.4)
    ax.set_xlim(1e-4, 6.0)
    ax.set_xlabel("최종 평가 MSE (로그, 낮을수록 좋음) — 시드 3개 평균 ± 표준편차")
    _style(ax, "(a) 학습된 GQA(H=2, KV=2) 이중 조회: KV 캐시 양자화별 평가 MSE")

    # (b) LLM급 KV 캐시 크기 — 3개 설정
    ax = axes[0][1]
    llm = {row["name"]: row for row in memory["llm_configs"]}
    selected = [
        "7B급 MHA (H=32, KV=32)",
        "7B급 GQA (H=32, KV=8)",
        "70B급 GQA (H=64, KV=8, 80층, ctx 4096)",
    ]
    short_names = ["7B MHA\n(KV 32)", "7B GQA\n(KV 8)", "70B GQA\n(80층, KV 8)"]
    x = np.arange(len(selected))
    n_p = len(PRECISION_ORDER)
    width = 0.8 / n_p
    for p_idx, p_name in enumerate(PRECISION_ORDER):
        values = [llm[name]["precisions"][p_name]["gib"] for name in selected]
        offsets = x - 0.4 + width * (p_idx + 0.5)
        ax.bar(offsets, values, width * 0.92, color=PRECISION_COLORS[p_name],
               label=PRECISION_LABELS[p_name].replace("\n", " "))
        for xi, val in zip(offsets, values):
            ax.text(xi, val * 1.12, f"{val:.3g}", ha="center", va="bottom", fontsize=6.7, rotation=90)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=8.8)
    ax.set_ylabel("KV 캐시 크기 (GiB, 배치 1, 로그)")
    ax.set_ylim(0.05, 8.0)
    _style(ax, "(b) LLM급 KV 캐시 크기 — fp16 / INT8 / INT4 / 혼합 (head_dim 128 산술)")
    ax.legend(fontsize=7.2, loc="upper right", frameon=True, ncol=2)

    # (c) 컨텍스트 길이 격자
    ax = axes[1][0]
    grid = memory["context_grid"]
    seq_lens = np.array(grid["seq_lens"])
    for p_name in PRECISION_ORDER:
        gibs = np.array(grid["gib"][p_name])
        ax.plot(seq_lens, gibs, marker="o", markersize=4.2, linewidth=1.9,
                color=PRECISION_COLORS[p_name], label=PRECISION_LABELS[p_name].replace("\n", " "))
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(seq_lens)
    ax.set_xticklabels([f"{int(s):,}" for s in seq_lens], fontsize=8.2)
    ax.set_xlabel("컨텍스트 길이 (토큰)")
    ax.set_ylabel("KV 캐시 크기 (GiB, 배치 1)")
    idx_4096 = list(seq_lens).index(4096)
    fp16_4096 = grid["gib"]["fp16"][idx_4096]
    int4_4096 = grid["gib"]["int4_group32"][idx_4096]
    ax.annotate(
        f"컨텍스트 4,096 (32층 · KV 32):\nfp16 {fp16_4096:.2f} GiB → INT4 group(t,32) {int4_4096:.3f} GiB "
        f"({fp16_4096 / int4_4096:.2f}× 절감)",
        xy=(4096, fp16_4096),
        xytext=(0.03, 0.96),
        textcoords="axes fraction",
        ha="left",
        va="top",
        fontsize=8.3,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#999999", alpha=0.95),
        arrowprops=dict(arrowstyle="->", color="#666666", lw=1.0, connectionstyle="arc3,rad=-0.2"),
    )
    _style(ax, "(c) 컨텍스트에 따른 KV 캐시 크기 (32층 · KV 32 · head_dim 128 산술)")
    ax.legend(fontsize=7.6, loc="lower right", frameon=True)

    # (d) 이상치 유형별 per-token vs per-channel 오차
    ax = axes[1][1]
    groups = ["K · 일반 채널", "K · 이상치 채널", "V · 일반 토큰", "V · 이상치 토큰"]
    token_vals = [
        key_profile["normal_channel_mean_error_int4_token"],
        key_profile["outlier_channel_mean_error_int4_token"],
        value_profile["normal_token_mean_rms_error_int4_token"],
        value_profile["outlier_token_mean_rms_error_int4_token"],
    ]
    channel_vals = [
        key_profile["normal_channel_mean_error_int4_channel"],
        key_profile["outlier_channel_mean_error_int4_channel"],
        value_profile["normal_token_mean_rms_error_int4_channel"],
        value_profile["outlier_token_mean_rms_error_int4_channel"],
    ]
    x = np.arange(len(groups))
    width = 0.36
    ax.bar(x - width / 2, token_vals, width, color=COLORS["token"], label="INT4 per-token")
    ax.bar(x + width / 2, channel_vals, width, color=COLORS["channel"], label="INT4 per-channel")
    for i in range(len(groups)):
        ax.text(x[i] - width / 2, token_vals[i] + 0.012, f"{token_vals[i]:.3f}", ha="center", va="bottom", fontsize=8.0)
        ax.text(x[i] + width / 2, channel_vals[i] + 0.012, f"{channel_vals[i]:.3f}", ha="center", va="bottom", fontsize=8.0)
    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=8.8)
    ax.set_ylabel("평균 절대 오차 (K: 채널 max, V: 토큰 RMS)")
    ax.set_ylim(0, max(token_vals + channel_vals) * 1.28)
    _style(ax, "(d) 이상치 유형별 INT4 배치 — K는 채널, V는 토큰 배치가 정상 구간을 지킨다")
    ax.legend(fontsize=8.2, loc="upper left", frameon=True)

    fig.tight_layout(pad=1.4, h_pad=2.9, w_pad=2.6)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def main() -> None:
    _set_korean_font()
    os.makedirs(FIGURE_DIR, exist_ok=True)
    data = _load()
    p1 = plot_quant_error(data, os.path.join(FIGURE_DIR, "day11_kv_quant_error.png"))
    p2 = plot_quality_memory(data, os.path.join(FIGURE_DIR, "day11_kv_quant_quality.png"))
    print("저장:", p1)
    print("저장:", p2)


if __name__ == "__main__":
    main()
