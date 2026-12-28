"""Day 15 시각화 - 실험 결과(JSON)를 그림 두 장으로 그린다.

    figures/day15_lora_rank_fit.png
        (a) 목표 랭크 적합: LoRA rank별 평가 MSE — 측정 vs Eckart–Young 이론 vs 전체 파인튜닝
        (b) 가중치 상대 오차 ||W_eff − W*||_F / ||ΔW||_F — 측정 vs 최적 rank-r 이론
        (c) 스케일 (α/r) 선형성: ΔW 노름 vs α (r=4) + 초기화·병합 등가성 주석
        (d) 4096×4096 선형층의 LoRA 파라미터 비율 (rank별)

    figures/day15_lora_finetune_spectrum.png
        (a) 과제 B 적응 학습 곡선 (frozen / full / LoRA rank별 / 층별), 로그 스케일
        (b) 적응 품질 vs 학습 파라미터 비율 (파레토) + 망각 값 주석
        (c) 전체 파인튜닝 ΔW의 특이값 누적 에너지 — 저랭크 섭동 과제 vs 무작위 대조군
        (d) Adam 상태 메모리 (MB, 로그): GPT-2 small / 7B급 전체 파인튜닝 vs LoRA

이 스크립트만 matplotlib(와 numpy)를 쓴다. 다른 파일은 표준 라이브러리만 사용한다.

    python3 -m pip install matplotlib
    python3 day15/plot_results.py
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
RESULT_PATH = os.path.join(HERE, "results", "day15_results.json")
FIGURE_DIR = os.path.join(HERE, "figures")

COLORS = {
    "rankk": "#1f6feb",
    "gaussian": "#e08b00",
    "theory": "#4b5563",
    "full": "#d1495b",
    "frozen": "#6b7280",
    "lora": "#2a9d8f",
    "lora2": "#9b5de5",
    "layer1": "#1f6feb",
    "layer2": "#e08b00",
    "random": "#8a94a6",
    "accent": "#2a9d5c",
    "gray": "#666666",
    "light": "#b8c4d6",
}

CONFIG_COLORS = {
    "frozen": "#6b7280",
    "full": "#d1495b",
    "lora_both_r1": "#9b5de5",
    "lora_both_r2": "#2a9d8f",
    "lora_both_r4": "#1f6feb",
    "lora_layer1_r2": "#e08b00",
    "lora_layer2_r2": "#c2185b",
}

CONFIG_LABELS = {
    "frozen": "frozen (적응 없음)",
    "full": "전체 파인튜닝 (742p)",
    "lora_both_r1": "LoRA 양층 r=1 (86p)",
    "lora_both_r2": "LoRA 양층 r=2 (172p)",
    "lora_both_r4": "LoRA 양층 r=4 (344p)",
    "lora_layer1_r2": "LoRA 1층만 r=2 (96p)",
    "lora_layer2_r2": "LoRA 2층만 r=2 (76p)",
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
    ax.set_title(title, fontsize=11.6, pad=8)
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
# 그림 1: 랭크 적합 · 스케일 · 파라미터 비율
# ---------------------------------------------------------------------------
def plot_rank_fit(data: dict, path: str) -> str:
    fit = data["target_rank_fit"]
    me = data["merge_equivalence"]
    eff = data["efficiency"]

    fig, axes = plt.subplots(2, 2, figsize=(16.0, 11.6))

    # (a) 평가 MSE vs rank
    ax = axes[0][0]
    for key, color, label in (
        ("rankk", COLORS["rankk"], "목표: 완전 저랭크 (rank 3)"),
        ("gaussian", COLORS["gaussian"], "목표: 무작위 full-rank (가우시안)"),
    ):
        rows = sorted(fit["results"][key], key=lambda r: r["rank"])
        ranks = [r["rank"] for r in rows]
        mse = [r["test_mse_mean"] for r in rows]
        err = [r["test_mse_std"] for r in rows]
        ax.errorbar(ranks, mse, yerr=err, marker="o", color=color, linewidth=2.0,
                    markersize=5.5, capsize=3.0, label=label + " 측정 (2시드)")
        theory_ranks = [r["rank"] for r in rows if r["theory_best_mse"] > 0]
        theory_mse = [r["theory_best_mse"] for r in rows if r["theory_best_mse"] > 0]
        ax.plot(theory_ranks, theory_mse, linestyle="--", marker="x", color=color,
                linewidth=1.4, markersize=6.0, alpha=0.8, label=label + " 이론 하한")
        fb = fit["full_finetune"][key]["test_mse_mean"]
        ax.axhline(fb, linestyle=":", color=color, linewidth=1.2, alpha=0.75)
    ax.set_yscale("log")
    ax.set_ylim(1e-9, 0.3)
    ax.set_xticks([1, 2, 3, 4, 6, 8])
    ax.set_xlabel("LoRA rank r (d=16 선형층, 16×16)")
    ax.set_ylabel("최종 평가 MSE (로그)")
    row3 = next(r for r in fit["results"]["rankk"] if r["rank"] == 3)
    _note(ax, f"rank-3 목표: r=3에서 {row3['test_mse_mean']:.1e}\n(이론 0, 사실상 정확)",
          xy=(3, row3["test_mse_mean"]), xytext=(4.1, 4e-7))
    ax.text(1.02, 0.985, "점선 = 전체 파인튜닝 (rankk 4.8e−5 / gauss 1.9e−5)",
            transform=ax.transAxes, ha="right", va="top", fontsize=7.6, color=COLORS["gray"])
    ax.legend(fontsize=7.2, loc="lower left")
    _style(ax, "(a) 저랭크 목표는 r=k에서 0으로, full-rank 목표는 완만하게만 내려간다")

    # (b) 가중치 상대 오차 vs rank
    ax = axes[0][1]
    for key, color, label in (
        ("rankk", COLORS["rankk"], "rank 3 목표"),
        ("gaussian", COLORS["gaussian"], "full-rank 목표"),
    ):
        rows = sorted(fit["results"][key], key=lambda r: r["rank"])
        ranks = [r["rank"] for r in rows]
        meas = [r["weight_relative_error_mean"] for r in rows]
        err = [r["weight_relative_error_std"] for r in rows]
        theory = [r["theory_relative_error"] for r in rows]
        ax.errorbar(ranks, meas, yerr=err, marker="o", color=color, linewidth=2.0,
                    markersize=5.5, capsize=3.0, label=f"{label} 측정")
        ax.plot(ranks, [max(t, 1e-4) for t in theory], linestyle="--", marker="x", color=color,
                linewidth=1.4, markersize=6.0, alpha=0.8, label=f"{label} Eckart–Young 하한")
    ax.set_yscale("log")
    ax.set_ylim(1e-4, 1.5)
    ax.set_xticks([1, 2, 3, 4, 6, 8])
    ax.set_xlabel("LoRA rank r")
    ax.set_ylabel("||W_eff − W*||_F / ||ΔW||_F (로그)")
    _note(ax, "rank-3 목표 r=1: 0.8173 (이론 0.8165)\nr=2: 0.5836 (이론 0.5774)",
          xy=(1.1, 0.817), xytext=(2.6, 0.55))
    ax.text(0.98, 0.04, "이론 하한 0은 0.0001로 표시", transform=ax.transAxes, ha="right",
            fontsize=7.2, color=COLORS["gray"])
    ax.legend(fontsize=7.2, loc="lower left")
    _style(ax, "(b) 측정 오차는 항상 이론 하한 바로 위 — 최적 rank-r 근사에 거의 도달")

    # (c) 스케일 α/r 선형성
    ax = axes[1][0]
    rows = me["scaling"]["rows"]
    alphas = [r["alpha"] for r in rows]
    dnorms = [r["delta_norm"] for r in rows]
    ratio = next(r["delta_over_scaling"] for r in rows if r["scaling"] > 0)
    grid = np.linspace(0, max(alphas), 100)
    ax.plot(grid, [ratio * (a / me["config"]["rank"]) for a in grid], color=COLORS["theory"],
            linewidth=1.8, linestyle="--", label="이론: ||ΔW||_F = ||BA||_F · (α/r)")
    ax.plot(alphas, dnorms, marker="o", color=COLORS["lora"], linewidth=2.0, markersize=6.0,
            label="측정 (A·B 고정, rank=4)")
    ax.set_xlabel("α (rank=4)")
    ax.set_ylabel("||ΔW||_F = ||(α/r)BA||_F")
    ax.text(0.03, 0.97, (
        f"· B=0 초기화: ΔW=0, 어댑터 출력 − 기저 출력 = {me['init']['forward_diff_vs_base']:.1f}\n"
        f"· 병합 vs 어댑터 경로 최대 차이 = {me['merge']['max_abs_diff']:.2e}\n"
        f"· A→3A, B→B/3 불변성 차이 = {me['scaling']['rescaling_invariance_max_abs_diff']:.1e}\n"
        f"· (α/r) 선형성 최대 상대 편차 = {me['scaling']['delta_minus_scaling_times_BA_max_deviation']:.1e}"
    ), transform=ax.transAxes, va="top", fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#bbbbbb", alpha=0.93))
    ax.legend(fontsize=7.6, loc="lower right")
    _style(ax, "(c) ΔW는 (α/r)에 정확히 비례하고, 병합 가중치는 어댑터 경로와 같다")

    # (d) 4096×4096 층의 LoRA 파라미터 비율
    ax = axes[1][1]
    lrows = eff["layer_4096"]["rows"]
    ranks = [r["rank"] for r in lrows]
    pct = [r["percent_of_full"] for r in lrows]
    xs = np.arange(len(ranks))
    bars = ax.bar(xs, pct, color=[COLORS["lora"] if r <= 16 else COLORS["light"] for r in ranks],
                  edgecolor=COLORS["lora"], width=0.62)
    for i, r in enumerate(lrows):
        ax.text(i, r["percent_of_full"] * 1.35, f"{r['percent_of_full']:.3g}%\n{r['lora_params']:,}",
                ha="center", va="bottom", fontsize=7.0)
    ax.set_yscale("log")
    ax.set_ylim(0.02, 60)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"r={r}" for r in ranks])
    ax.set_xlabel(f"LoRA rank r (선형층 {eff['layer_4096']['in_features']}×{eff['layer_4096']['out_features']}, 전체 {eff['layer_4096']['full_params']:,}p)")
    ax.set_ylabel("전체 대비 학습 파라미터 비율 (%, 로그)")
    _style(ax, "(d) 4096×4096 한 층: r=8이면 0.39%, r=16이면 0.78%만 학습")

    fig.tight_layout(pad=1.4, h_pad=2.9, w_pad=2.6)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# 그림 2: 파인튜닝 곡선 · 파레토 · 스펙트럼 · 메모리
# ---------------------------------------------------------------------------
def plot_finetune_spectrum(data: dict, path: str) -> str:
    ft = data["finetune"]
    spec = data["spectrum"]
    eff = data["efficiency"]
    summary = {row["name"]: row for row in ft["summary"]}
    config = ft["config"]
    noise_floor = config["noise"] ** 2

    fig, axes = plt.subplots(2, 2, figsize=(16.0, 11.6))

    # (a) 학습 곡선
    ax = axes[0][0]
    order = ["frozen", "full", "lora_both_r1", "lora_both_r2", "lora_both_r4",
             "lora_layer1_r2", "lora_layer2_r2"]
    for name in order:
        row = summary[name]
        curve = row["curve"]
        steps = [c["step"] for c in curve]
        mses = [c["task_b_mse_mean"] for c in curve]
        stds = [c["task_b_mse_std"] for c in curve]
        color = CONFIG_COLORS[name]
        linestyle = "--" if name == "frozen" else "-"
        ax.plot(steps, mses, marker="o", markersize=4.0, linewidth=1.9 if name != "frozen" else 1.3,
                linestyle=linestyle, color=color, label=CONFIG_LABELS[name])
        if name != "frozen":
            ax.fill_between(steps, [m - s for m, s in zip(mses, stds)],
                            [m + s for m, s in zip(mses, stds)], color=color, alpha=0.10)
    ax.axhline(noise_floor, linestyle=":", color=COLORS["gray"], linewidth=1.3,
               label=f"잡음 바닥 σ² = {noise_floor:.4f}")
    ax.set_yscale("log")
    ax.set_xlabel("과제 B 적응 스텝 (Adam lr 0.01, 배치 10, 3시드 평균 ± 표준편차)")
    ax.set_ylabel("과제 B 평가 MSE (로그, 128표본)")
    _note(ax, f"full 최종 {summary['full']['task_b_mse_mean']:.4f}\nLoRA r=2: {summary['lora_both_r2']['task_b_mse_mean']:.4f}\nLoRA r=4: {summary['lora_both_r4']['task_b_mse_mean']:.4f}",
          xy=(config["adapt_steps"], summary["full"]["task_b_mse_mean"]),
          xytext=(config["adapt_steps"] * 0.45, 0.018))
    ax.legend(fontsize=7.0, loc="lower left", ncol=2)
    _style(ax, "(a) 과제 B 적응: LoRA r=2는 전체 파인튜닝과 같은 수준, r=1·층별은 부족")

    # (b) 파레토: Task B MSE vs 학습 파라미터 비율
    ax = axes[0][1]
    for name in order:
        row = summary[name]
        x = 100.0 * row["trainable_fraction"]
        y = row["task_b_mse_mean"]
        color = CONFIG_COLORS[name]
        ax.errorbar(x, y, yerr=row["task_b_mse_std"], marker="o" if name != "full" else "D",
                    color=color, markersize=7.5, capsize=3.0, linestyle="none")
    pts = {name: (100.0 * summary[name]["trainable_fraction"], summary[name]["task_b_mse_mean"]) for name in order}
    ax.annotate(
        f"frozen 0% · MSE {pts['frozen'][1]:.3f}",
        xy=pts["frozen"], xytext=(3.5, 0.205), fontsize=7.4, color=CONFIG_COLORS["frozen"],
        arrowprops=dict(arrowstyle="->", color=CONFIG_COLORS["frozen"], linewidth=1.0),
    )
    ax.annotate(
        f"full 100%\nMSE {pts['full'][1]:.4f}\n망각 +{summary['full']['forgetting_mean']:.3f}",
        xy=pts["full"], xytext=(67.0, 0.0115), fontsize=7.4, color=CONFIG_COLORS["full"],
        arrowprops=dict(arrowstyle="->", color=CONFIG_COLORS["full"], linewidth=1.0),
    )
    ax.annotate(
        f"LoRA r=2 23.2%\nMSE {pts['lora_both_r2'][1]:.4f}\n망각 +{summary['lora_both_r2']['forgetting_mean']:.3f}",
        xy=pts["lora_both_r2"], xytext=(26.0, 0.0145), fontsize=7.4, color=CONFIG_COLORS["lora_both_r2"],
        arrowprops=dict(arrowstyle="->", color=CONFIG_COLORS["lora_both_r2"], linewidth=1.0),
    )
    ax.annotate(
        f"LoRA r=4 46.4%\nMSE {pts['lora_both_r4'][1]:.4f} · 망각 +{summary['lora_both_r4']['forgetting_mean']:.3f}",
        xy=pts["lora_both_r4"], xytext=(42.0, 0.0044), fontsize=7.4, color=CONFIG_COLORS["lora_both_r4"],
        arrowprops=dict(arrowstyle="->", color=CONFIG_COLORS["lora_both_r4"], linewidth=1.0),
    )
    ax.text(0.015, 0.33, (
        "왼쪽 뭉침 (10–13% 파라미터):\n"
        f"· r=1: MSE {pts['lora_both_r1'][1]:.4f}, 망각 +{summary['lora_both_r1']['forgetting_mean']:.3f}\n"
        f"· 1층만 r=2: {pts['lora_layer1_r2'][1]:.4f}, +{summary['lora_layer1_r2']['forgetting_mean']:.3f}\n"
        f"· 2층만 r=2: {pts['lora_layer2_r2'][1]:.4f}, +{summary['lora_layer2_r2']['forgetting_mean']:.3f}"
    ), transform=ax.transAxes, va="top", fontsize=7.0,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#bbbbbb", alpha=0.93))
    ax.axhline(noise_floor, linestyle=":", color=COLORS["gray"], linewidth=1.3,
               label=f"잡음 바닥 σ² = {noise_floor:.4f}")
    ax.axhline(ft["base_task_b_mse_mean"], linestyle="--", color=COLORS["frozen"], linewidth=1.2,
               label=f"적응 전 (기저) 과제 B MSE = {ft['base_task_b_mse_mean']:.3f}")
    ax.set_yscale("log")
    ax.set_ylim(0.002, 0.3)
    ax.set_xlim(-4, 108)
    ax.set_xlabel("학습 파라미터 비율 (%, 총 742p 중)")
    ax.set_ylabel("과제 B 평가 MSE (로그)")
    ax.legend(fontsize=7.2, loc="upper right")
    _style(ax, "(b) 적응 품질 vs 학습 파라미터 — LoRA r=4는 46% 파라미터로 full보다 낮다")

    # (c) 특이값 누적 에너지
    ax = axes[1][0]
    layers = spec["layers"]
    for layer_name, color, label in (
        ("layer1", COLORS["layer1"], "1층 ΔW (32×16)"),
        ("layer2", COLORS["layer2"], "2층 ΔW (6×32)"),
    ):
        info = layers[layer_name]
        max_k = info["max_rank"]
        ks = list(range(1, max_k + 1))
        ft_spec = info["full_ft_spectrum_normalized_mean"]
        rand_spec = info["random_spectrum_normalized_mean"]
        ft_cum = np.cumsum(np.square(ft_spec))
        rand_cum = np.cumsum(np.square(rand_spec))
        ax.plot(ks, ft_cum, marker="o", markersize=3.5, color=color, linewidth=2.1,
                label=f"{label}: 전체 파인튜닝 ΔW")
        ax.plot(ks, rand_cum, marker="x", markersize=4.0, linestyle="--", color=color,
                linewidth=1.4, alpha=0.75, label=f"{label}: 무작위 대조군")
    ax.axhline(1.0, linestyle=":", color=COLORS["gray"], linewidth=1.0)
    ax.set_xlabel("상위 특이값 개수 k")
    ax.set_ylabel("누적 에너지 비율 Σ_{i≤k} σ_i² / Σ σ_i²")
    ax.set_ylim(0, 1.03)
    l1 = layers["layer1"]["full_ft_top_energy_mean"]
    r1 = layers["layer1"]["random_top_energy_mean"]
    l2 = layers["layer2"]["full_ft_top_energy_mean"]
    r2 = layers["layer2"]["random_top_energy_mean"]
    ax.text(0.44, 0.53, (
        f"top-2 에너지: 1층 {100 * l1['2']:.1f}% (무작위 {100 * r1['2']:.1f}%)\n"
        f"2층 {100 * l2['2']:.1f}% (무작위 {100 * r2['2']:.1f}%)\n"
        f"1층 top-4: {100 * l1['4']:.1f}% · 2층 top-4: {100 * l2['4']:.1f}%"
    ), transform=ax.transAxes, va="top", fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#bbbbbb", alpha=0.93))
    ax.legend(fontsize=7.1, loc="lower right")
    _style(ax, "(c) 과제 B용 전체 파인튜닝 ΔW는 상위 2개 특이값에 78%가 몰린다")

    # (d) Adam 상태 메모리 (MB, 로그)
    ax = axes[1][1]
    labels: list[str] = []
    values: list[float] = []
    colors: list[str] = []
    for arch in eff["architectures"]:
        short = "GPT-2 small (124.4M)" if arch["key"] == "gpt2_small" else "7B급 Llama (6.74B)"
        for cfg in arch["configs"]:
            if cfg["kind"] == "full":
                name = f"{short}\n전체 파인튜닝"
                color = COLORS["full"]
            else:
                scope = {"q_v": "q,v", "attn": "attn4", "all": "all"}[cfg["which"]]
                name = f"{short.split()[0]}\nLoRA {scope} r={cfg['rank']}"
                color = {"q_v": COLORS["lora"], "attn": COLORS["lora2"], "all": COLORS["layer1"]}[cfg["which"]]
            labels.append(name)
            values.append(cfg["optimizer_state_mb"])
            colors.append(color)
    xs = np.arange(len(values))
    ax.bar(xs, values, color=colors, edgecolor="white", width=0.72)
    ax.set_yscale("log")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, rotation=70, ha="right", fontsize=6.4)
    ax.set_ylabel("Adam 상태 메모리 m, v (MB, 로그)")
    arch7 = next(a for a in eff["architectures"] if a["key"] == "llama_7b")
    cfg16 = next(c for c in arch7["configs"] if c["kind"] == "lora" and c["which"] == "all" and c["rank"] == 16)
    arch2 = next(a for a in eff["architectures"] if a["key"] == "gpt2_small")
    cfg8 = next(c for c in arch2["configs"] if c["kind"] == "lora" and c["which"] == "all" and c["rank"] == 8)
    inf7 = next(r for r in eff["inference_overhead"] if r["architecture"] == "llama_7b" and r["rank"] == 16)
    _note(ax, f"7B: 51,412 MB → {cfg16['optimizer_state_mb']:.0f} MB ({cfg16['optimizer_reduction_factor']:.0f}× 감소)\n"
              f"GPT-2: 949 MB → {cfg8['optimizer_state_mb']:.1f} MB ({cfg8['optimizer_reduction_factor']:.0f}×)\n"
              f"추론 오버헤드(7B r=16): {inf7['unmerged_overhead_percent']:.2f}% → 병합 후 0",
          xy=(len(values) - 6, cfg16["optimizer_state_mb"]),
          xytext=(len(values) * 0.30, 2000.0))
    _style(ax, "(d) 학습 파라미터가 줄면 Adam 상태 메모리도 같은 비율로 줄어든다")

    fig.tight_layout(pad=1.4, h_pad=3.0, w_pad=2.6)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def main() -> None:
    _set_korean_font()
    os.makedirs(FIGURE_DIR, exist_ok=True)
    data = _load()
    p1 = plot_rank_fit(data, os.path.join(FIGURE_DIR, "day15_lora_rank_fit.png"))
    p2 = plot_finetune_spectrum(data, os.path.join(FIGURE_DIR, "day15_lora_finetune_spectrum.png"))
    print("저장:", p1)
    print("저장:", p2)


if __name__ == "__main__":
    main()
