"""Day 19 시각화 - 실험 결과(JSON)를 그림 두 장으로 그린다.

    figures/day19_bt_rm_vs_dpo.png
        (a) 학습 쌍 수 N(16→1024)에 따른 held-out 선호 정확도 — BT 보상 모델 vs DPO, 베이즈 상한
        (b) BT 보상 모델(N=1024)의 보정 곡선 — 예측 확률 구간별 실제 빈도와 Brier/log-loss
        (c) 복원한 선형 보상 가중치 vs 참 가중치 (코사인 유사도)
        (d) DPO 쌍 손실 −log σ(m)와 기울기 가중치 σ(−m) — 마진이 커지면 기울기가 꺼진다

    figures/day19_dpo_frontier_sequences.png
        (a) bandit 보상–KL 프론티어: 이론 최적 π*_β 선 위에 DPO β 포인트, unweighted 대조점
        (b) β 스윕: KL(π||π_ref)와 기대 보상 — DPO(실선) vs 이론 최적(점선)
        (c) MarkovLM 학습 곡선: held-out 선호 정확도 — DPO(β=0.5, 1.0) vs SFT-on-chosen
        (d) MarkovLM 최종 정책 비교: 기대 보상(막대)과 KL(마커) — SFT / DPO β / 이론 최적

이 스크립트만 matplotlib(와 numpy)를 쓴다. 다른 파일은 표준 라이브러리만 사용한다.

    python3 -m pip install matplotlib
    python3 day19/plot_results.py
"""

from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
RESULT_PATH = os.path.join(HERE, "results", "day19_results.json")
FIGURE_DIR = os.path.join(HERE, "figures")

COLORS = {
    "rm": "#1f6feb",
    "dpo": "#2a9d8f",
    "ceiling": "#d1495b",
    "sft": "#e08b00",
    "opt": "#666666",
    "unweighted": "#9b5de5",
    "loss": "#d1495b",
    "weight": "#1f6feb",
    "gray": "#666666",
    "light": "#9aa3b2",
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
# 그림 1: BT 보상 모델 vs DPO
# ---------------------------------------------------------------------------
def plot_bt_rm_vs_dpo(data: dict, path: str) -> str:
    e1 = data["bt_reward_model"]
    scaling = e1["scaling"]
    ns = [row["n_pairs"] for row in scaling]
    xs = list(range(len(ns)))

    rm_mean = [row["rm_accuracy"]["mean"] for row in scaling]
    rm_std = [row["rm_accuracy"]["std"] for row in scaling]
    dpo_mean = [row["dpo_accuracy"]["mean"] for row in scaling]
    dpo_std = [row["dpo_accuracy"]["std"] for row in scaling]
    ceiling = e1["bayes_ceiling"]

    fig, axes = plt.subplots(2, 2, figsize=(16.0, 11.6))

    # (a) 정확도 vs 데이터 크기
    ax = axes[0][0]
    ax.plot(xs, rm_mean, "-o", color=COLORS["rm"], linewidth=2.0, markersize=5.5, label="BT 선형 보상 모델")
    ax.fill_between(xs, [m - s for m, s in zip(rm_mean, rm_std)], [m + s for m, s in zip(rm_mean, rm_std)], color=COLORS["rm"], alpha=0.16)
    ax.plot(xs, dpo_mean, "-s", color=COLORS["dpo"], linewidth=2.0, markersize=5.5, label="DPO (tabular 정책)")
    ax.fill_between(xs, [m - s for m, s in zip(dpo_mean, dpo_std)], [m + s for m, s in zip(dpo_mean, dpo_std)], color=COLORS["dpo"], alpha=0.16)
    ax.axhline(ceiling, color=COLORS["ceiling"], linestyle=":", linewidth=1.5)
    ax.text(len(ns) - 1, ceiling + 0.006, f"베이즈 상한 {ceiling:.3f}", ha="right", fontsize=7.8, color=COLORS["ceiling"])
    ax.axhline(0.5, color="#333333", linestyle="--", linewidth=0.8)
    ax.text(-0.05, 0.505, "무작위 0.5", ha="left", fontsize=7.4, color="#333333")
    ax.annotate(f"N=16\nRM {rm_mean[0]:.3f} / DPO {dpo_mean[0]:.3f}", xy=(0, rm_mean[0]), xytext=(0.15, 0.57),
                fontsize=7.6, arrowprops=dict(arrowstyle="->", color=COLORS["gray"], lw=0.8))
    ax.annotate(f"N=1024\nRM {rm_mean[-1]:.3f} / DPO {dpo_mean[-1]:.3f}", xy=(len(ns) - 1, rm_mean[-1]), xytext=(len(ns) - 3.4, 0.655),
                fontsize=7.6, arrowprops=dict(arrowstyle="->", color=COLORS["gray"], lw=0.8))
    ax.set_xticks(xs)
    ax.set_xticklabels([str(n) for n in ns])
    ax.set_xlabel("학습 선호 쌍 수 N")
    ax.set_ylabel("held-out 선호 쌍 정확도")
    ax.set_ylim(0.45, 0.80)
    ax.legend(fontsize=7.8, loc="lower right")
    _box(ax, f"프롬프트 {e1['config']['prompts']}×응답 {e1['config']['responses']}, 특징 {e1['config']['feature_dim']}차원\n"
             f"시드 {len(e1['config']['seeds'])}개 평균±표준편차, 테스트 쌍 {e1['config']['test_pairs']:,}개")
    _style(ax, "(a) BT 보상 모델은 특징 공유로 작은 N에서 앞서고, DPO는 큰 N에서 따라붙는다")

    # (b) 보정 곡선
    ax = axes[0][1]
    calib = e1["calibration"]
    bins = calib["bins"]
    pred = [b["pred_mean"] for b in bins]
    emp = [b["empirical"] for b in bins]
    counts = [b["count"] for b in bins]
    ax.plot([0, 1], [0, 1], "--", color=COLORS["gray"], linewidth=1.0, label="완벽 보정 (y=x)")
    ax.plot(pred, emp, "-o", color=COLORS["rm"], linewidth=2.0, markersize=5.5, label="BT RM 예측 구간별 실제 빈도")
    for p, e, c in zip(pred, emp, counts):
        ax.text(p, e - 0.045, str(c), ha="center", fontsize=6.3, color=COLORS["gray"])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("BT RM 예측 확률 P(a 선호)")
    ax.set_ylabel("실제 빈도 (테스트 쌍)")
    ax.legend(fontsize=7.8, loc="upper left")
    _box(ax, f"N={calib['n_pairs']}, seed={calib['seed']}\n"
             f"log-loss {calib['log_loss']:.4f} · Brier {calib['brier']:.4f}\n"
             f"평균 예측 {calib['mean_predicted']:.4f} vs 양성 비율 {calib['positive_rate']:.4f}", 0.98, 0.02, ha="right", va="bottom")
    _style(ax, "(b) BT RM 확률 보정 — 예측 확률과 실제 빈도가 대각선에 붙는다")

    # (c) 가중치 복원
    ax = axes[1][0]
    wr = e1["weight_recovery"]
    true_w = wr["true"]
    learned_w = wr["learned"]
    dim = len(true_w)
    idx = list(range(dim))
    width = 0.36
    b1 = ax.bar([i - width / 2 for i in idx], true_w, width=width, color=COLORS["opt"], label="참 가중치")
    b2 = ax.bar([i + width / 2 for i in idx], learned_w, width=width, color=COLORS["rm"], label="학습 가중치")
    for rect, v in list(zip(b1, true_w)) + list(zip(b2, learned_w)):
        ax.text(rect.get_x() + rect.get_width() / 2, v + (0.035 if v >= 0 else -0.075), f"{v:.2f}", ha="center", fontsize=7.2)
    ax.axhline(0.0, color="#333333", linewidth=0.8)
    ax.set_xticks(idx)
    ax.set_xticklabels([f"φ{i}" for i in range(dim)])
    ax.set_ylabel("가중치")
    ax.set_ylim(-1.35, 1.80)
    ax.legend(fontsize=7.8, loc="upper right")
    _box(ax, f"BT 선형 보상 모델, N={wr['n_pairs']} (seed {wr['seed']})\n"
             f"코사인 유사도 {wr['cosine']:.4f} · 최소제곱 배율 {wr['ls_scale']:.3f}\n"
             f"배율 맞춘 참 가중치와 MAE {wr['mae_vs_scaled_true']:.4f}")
    _style(ax, "(c) 쌍 선호만으로 5차원 보상 가중치를 거의 그대로 복원")

    # (d) 마진에 따른 손실·기울기 가중치
    ax = axes[1][1]
    grid = data["gradient_weighting"]["margin_grid"]
    m = grid["margins"]
    l1, = ax.plot(m, grid["dpo_loss"], color=COLORS["loss"], linewidth=2.2, label="DPO/BT 쌍 손실 −log σ(m)")
    ax.set_xlabel("암묵적 보상 마진 m = r(선택) − r(거절)")
    ax.set_ylabel("쌍 손실", color=COLORS["loss"])
    ax.tick_params(axis="y", labelcolor=COLORS["loss"])
    ax2 = ax.twinx()
    l2, = ax2.plot(m, grid["grad_weight"], color=COLORS["weight"], linewidth=2.2, label="기울기 가중치 σ(−m)")
    l3, = ax2.plot(m, grid["constant_weight"], color=COLORS["unweighted"], linewidth=1.4, linestyle=":", label="가중치 1 (unweighted)")
    ax2.set_ylabel("기울기 가중치", color=COLORS["weight"])
    ax2.tick_params(axis="y", labelcolor=COLORS["weight"])
    for mm in (0.0, 2.0, 4.0):
        wgt = 1.0 / (1.0 + pow(2.718281828459045, mm))
        ax2.plot([mm], [wgt], "o", color=COLORS["weight"], markersize=5)
        ax2.annotate(f"m={mm:.0f}: {wgt:.3f}", xy=(mm, wgt), xytext=(mm - 1.6, wgt + 0.13), fontsize=7.4, color=COLORS["weight"],
                     arrowprops=dict(arrowstyle="->", color=COLORS["weight"], lw=0.8))
    ax.axvline(0.0, color="#333333", linestyle="--", linewidth=0.8)
    ax.text(0.06, 1.85, "m=0: 손실 ln2=0.693, 가중치 0.5", fontsize=7.4, color=COLORS["gray"])
    lines = [l1, l2, l3]
    ax.legend(lines, [ln.get_label() for ln in lines], fontsize=7.6, loc="center right")
    _box(ax, "기울기 가중치가 σ(−m)이므로 이미 잘 분리된 쌍은\nm이 커질수록 기울기가 지수적으로 꺼진다\n(unweighted는 가중치를 1로 고정)", 0.02, 0.02, va="bottom")
    _style(ax, "(d) DPO 손실과 기울기 가중치 — 쌍 손실 함수형은 BT 보상 모델과 같다")

    fig.suptitle("Day 19 — Bradley-Terry 보상 모델 vs DPO: 데이터 스케일링·보정·가중치 복원·기울기 가중치", fontsize=13.5, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# 그림 2: bandit 프론티어 · β 스윕 · MarkovLM 학습 곡선
# ---------------------------------------------------------------------------
def plot_frontier_and_sequences(data: dict, path: str) -> str:
    e2 = data["dpo_bandit"]
    e3 = data["dpo_sequences"]
    e4 = data["gradient_weighting"]

    fig, axes = plt.subplots(2, 2, figsize=(16.0, 11.6))

    # (a) 보상–KL 프론티어
    ax = axes[0][0]
    frontier = sorted(e2["frontier"], key=lambda r: r["kl"])
    ax.plot([f["kl"] for f in frontier], [f["expected_reward"] for f in frontier], "-", color=COLORS["opt"], linewidth=2.0,
            label="이론 최적 π*_β (β 연속 스윕)")
    beta_results = e2["beta_results"]
    ax.plot([r["kl"] for r in beta_results], [r["expected_reward"] for r in beta_results], "o", color=COLORS["dpo"], markersize=8,
            label="DPO 학습 결과 (β 8개)")
    for r in beta_results:
        ax.annotate(f"β={r['beta']:g}", xy=(r["kl"], r["expected_reward"]), xytext=(4, 4), textcoords="offset points", fontsize=6.8, color=COLORS["dpo"])
    for v in e4["variants"]:
        if v["mode"] == "unweighted":
            f = v["final"]
            ax.plot([f["kl"]], [f["expected_reward"]], "X", color=COLORS["unweighted"], markersize=11,
                    label="unweighted 대조 (가중치 1)" if v["beta"] == e4["config"]["betas"][0] else None)
            ax.annotate(f"unweighted β={v['beta']:g}\nJ갭 {f['objective_gap']:.3f}", xy=(f["kl"], f["expected_reward"]), xytext=(-6, -30),
                        textcoords="offset points", fontsize=6.8, color=COLORS["unweighted"])
    ax.plot([0.0], [e2["ref_expected_reward"]], "s", color=COLORS["gray"], markersize=7)
    ax.annotate("π_ref (KL=0)", xy=(0.0, e2["ref_expected_reward"]), xytext=(10, -12), textcoords="offset points", fontsize=7.4, color=COLORS["gray"])
    gaps = [r["objective_gap"] for r in beta_results]
    tvs = [r["tv_to_optimal"] for r in beta_results]
    _box(ax, f"DPO β 8개: 목표 J 갭 {min(gaps):.4f}~{max(gaps):.4f}\nTV(π_θ, π*_β) {min(tvs):.3f}~{max(tvs):.3f}\n"
             f"held-out 쌍 정확도 {beta_results[0]['heldout_accuracy']:.3f} (베이즈 상한 {e2['bayes_ceiling']:.3f})", 0.98, 0.02, ha="right", va="bottom")
    ax.set_xlabel("KL(π || π_ref)")
    ax.set_ylabel("기대 보상 E_π[r*]")
    ax.legend(fontsize=7.4, loc="upper left")
    _style(ax, "(a) DPO 해는 KL-정규화 최적 정책의 보상–KL 프론티어 위에 놓인다")

    # (b) β 스윕
    ax = axes[0][1]
    betas = [r["beta"] for r in beta_results]
    ax.plot(betas, [r["kl"] for r in beta_results], "-o", color=COLORS["rm"], linewidth=2.0, markersize=5.5, label="KL(π_θ||π_ref) DPO")
    ax.plot(betas, [r["optimal_kl"] for r in beta_results], "--o", color=COLORS["rm"], linewidth=1.4, markersize=4.5, alpha=0.7, label="KL(π*||π_ref) 최적")
    ax.set_xscale("log")
    ax.set_xticks(betas)
    ax.set_xticklabels([f"{b:g}" for b in betas])
    ax.minorticks_off()
    ax.set_xlabel("β (KL 정규화 강도)")
    ax.set_ylabel("KL(π || π_ref)", color=COLORS["rm"])
    ax.tick_params(axis="y", labelcolor=COLORS["rm"])
    ax2 = ax.twinx()
    ax2.plot(betas, [r["expected_reward"] for r in beta_results], "-s", color=COLORS["dpo"], linewidth=2.0, markersize=5.5, label="기대 보상 DPO")
    ax2.plot(betas, [r["optimal_expected_reward"] for r in beta_results], "--s", color=COLORS["dpo"], linewidth=1.4, markersize=4.5, alpha=0.7, label="기대 보상 최적")
    ax2.set_ylabel("기대 보상 E_π[r*]", color=COLORS["dpo"])
    ax2.tick_params(axis="y", labelcolor=COLORS["dpo"])
    h1, l_1 = ax.get_legend_handles_labels()
    h2, l_2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l_1 + l_2, fontsize=7.2, loc="upper right")
    _box(ax, "β가 작을수록 참조에서 멀어지고(큰 KL) 보상이 커진다\n실선 DPO · 점선 이론 최적 — 두 선이 겹친다", 0.02, 0.02, va="bottom")
    _style(ax, "(b) β를 바꾸면 보상과 KL이 함께 움직이고, DPO는 매 β에서 최적 곡선을 따라간다")

    # (c) MarkovLM 학습 곡선
    ax = axes[1][0]
    curves = e3["curves"]
    steps = curves["steps"]
    dpo_curves = curves["dpo"]
    for beta_key, color, label in (("0.5", "#e08b00", "DPO β=0.5 held-out"), ("1.0", COLORS["dpo"], "DPO β=1.0 held-out")):
        if beta_key in dpo_curves:
            pts = dpo_curves[beta_key]
            ax.plot([p["step"] for p in pts], [p["heldout_accuracy"] for p in pts], "-o", color=color, linewidth=2.0, markersize=3.6, label=label)
    sft_pts = curves["sft"]
    ax.plot([p["step"] for p in sft_pts], [p["heldout_accuracy"] for p in sft_pts], "-s", color=COLORS["sft"], linewidth=2.0, markersize=3.6, label="SFT-on-chosen held-out")
    if "1.0" in dpo_curves:
        pts = dpo_curves["1.0"]
        ax.plot([p["step"] for p in pts], [p["train_accuracy"] for p in pts], "--", color=COLORS["dpo"], linewidth=1.4, label="DPO β=1.0 train")
    ax.plot([p["step"] for p in sft_pts], [p["train_accuracy"] for p in sft_pts], "--", color=COLORS["sft"], linewidth=1.4, label="SFT train")
    ax.axhline(e3["bayes_ceiling"], color=COLORS["ceiling"], linestyle=":", linewidth=1.5)
    ax.text(steps[-1], e3["bayes_ceiling"] + 0.008, f"베이즈 상한 {e3['bayes_ceiling']:.3f}", ha="right", fontsize=7.8, color=COLORS["ceiling"])
    ax.axhline(0.5, color="#333333", linestyle="--", linewidth=0.8)
    ax.set_xlabel("학습 스텝")
    ax.set_ylabel("쌍 선호 정확도")
    ax.set_ylim(0.45, 0.90)
    ax.legend(fontsize=7.2, loc="lower right")
    _box(ax, f"MarkovLM: 어휘 {e3['config']['vocab']}·길이 {e3['config']['length']} → 응답 {e3['config']['n_sequences']}개\n"
             f"파라미터 {e3['config']['n_params']}개 · 학습 쌍 {e3['config']['train_pairs']} · 시드 {len(e3['config']['seeds'])}개 평균\n"
             "SFT는 chosen만 밀어 정확도가 0.61에 머문다", 0.02, 0.02, va="bottom")
    _style(ax, "(c) 자기회귀 언어모델에서도 DPO가 SFT-on-chosen을 크게 앞선다")

    # (d) MarkovLM 최종 정책 비교
    ax = axes[1][1]
    beta_results3 = e3["beta_results"]
    sft = e3["sft_baseline"]
    labels = ["SFT"] + [f"DPO β={r['beta']:g}" for r in beta_results3]
    positions = list(range(len(labels)))
    dpo_rewards = [sft["expected_reward"]] + [r["expected_reward"] for r in beta_results3]
    opt_rewards = [None] + [r["optimal_expected_reward"] for r in beta_results3]
    dpo_kls = [sft["kl"]] + [r["kl"] for r in beta_results3]
    opt_kls = [None] + [r["optimal_kl"] for r in beta_results3]
    bar_colors = [COLORS["sft"]] + [COLORS["dpo"]] * len(beta_results3)
    bars = ax.bar(positions, dpo_rewards, width=0.56, color=bar_colors, label="기대 보상 E_π[r*] (실선 막대 = SFT/DPO)")
    for i, rv in enumerate(opt_rewards):
        if rv is not None:
            ax.plot([i - 0.30, i + 0.30], [rv, rv], color="#333333", linewidth=2.2)
            ax.plot([i - 0.30, i - 0.5], [rv - 0.04, rv - 0.04], color="#333333", linewidth=0.0)
    ax.plot([], [], color="#333333", linewidth=2.2, label="가로선 = 이론 최적 π*_β 보상")
    for i, rv in enumerate(dpo_rewards):
        ax.text(i, rv - 0.30, f"{rv:.2f}", ha="center", fontsize=7.4, color="white")
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, fontsize=8.0)
    ax.set_ylabel("기대 보상 E_π[r*]")
    ax.set_ylim(0, 5.0)
    ax2 = ax.twinx()
    ax2.plot(positions, dpo_kls, "o", color=COLORS["rm"], markersize=7, label="KL DPO/SFT")
    ax2.plot(positions[1:], opt_kls[1:], "^", color=COLORS["opt"], markersize=6, markerfacecolor="white", label="KL 이론 최적")
    for i in range(1, len(positions)):
        ax2.plot([i, i], [min(dpo_kls[i], opt_kls[i]), max(dpo_kls[i], opt_kls[i])], "-", color=COLORS["light"], linewidth=1.0)
    ax2.set_ylabel("KL(π || π_ref)")
    ax2.set_ylim(0, 7.5)
    h1, l_1 = ax.get_legend_handles_labels()
    h2, l_2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l_1 + l_2, fontsize=7.0, loc="upper right")
    _box(ax, f"β=0.25/0.5에서는 DPO가 이론 최적보다 KL을 더 키워 보상도 더 높다\n"
             f"(학습 쌍 {e3['config']['train_pairs']}개의 표본 잡음에 과최적화, J 갭 "
             f"{min(r['objective_gap'] for r in beta_results3):.2f}~{max(r['objective_gap'] for r in beta_results3):.2f})", 0.02, 0.97)
    _style(ax, "(d) 작은 자기회귀 모델: DPO vs SFT vs 이론 최적 — 보상 막대와 KL 마커")

    fig.suptitle("Day 19 — DPO: 보상–KL 프론티어, β 스윕, MarkovLM에서 DPO vs SFT", fontsize=13.5, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def main() -> None:
    _set_korean_font()
    data = _load()
    p1 = plot_bt_rm_vs_dpo(data, os.path.join(FIGURE_DIR, "day19_bt_rm_vs_dpo.png"))
    p2 = plot_frontier_and_sequences(data, os.path.join(FIGURE_DIR, "day19_dpo_frontier_sequences.png"))
    for p in (p1, p2):
        print(f"saved: {p} ({os.path.getsize(p):,} bytes)")


if __name__ == "__main__":
    main()
