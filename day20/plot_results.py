"""Day 20 시각화 — 실험 결과(JSON)를 그림 두 장으로 그린다.

    figures/day20_ppo_clip_trust_region.png
        (a) 클립된 surrogate f(ρ, Â)와 log-확률 기울기 계수 — Â=+1/−1, ε=0.2, 클립 구간 음영
        (b) 고정 배치 40에폭 재사용: 참 기대 보상 vs epoch — unclipped vs ε=0.1/0.2/0.5
        (c) KL(π_epoch || π_old)(로그)와 ε=0.2의 클립 비율(오른쪽 축)
        (d) 최종 과적합 격차 — 중요도 가중 배치 추정 vs 참 기대 보상 막대

    figures/day20_gae_kl_optimum.png
        (a) GAE(λ) MSE vs λ — critic exact / half / zero / noisy
        (b) noisy critic의 MSE = 편향² + 분산 분해 (λ별 누적 막대)
        (c) PPO + KL 페널티(β=0.5) vs KL 페널티 없음: 목표 갭 J*−J vs iteration
        (d) 보상–KL 평면: 이론 프론티어 위에 PPO β 포인트, no_kl·kl_in_loss 대조점

이 스크립트만 matplotlib(와 numpy)를 쓴다. 다른 파일은 표준 라이브러리만 사용한다.

    python3 -m pip install matplotlib
    python3 day20/plot_results.py
"""

from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
RESULT_PATH = os.path.join(HERE, "results", "day20_results.json")
FIGURE_DIR = os.path.join(HERE, "figures")

COLORS = {
    "eps_0.1": "#1f6feb",
    "eps_0.2": "#2a9d8f",
    "eps_0.5": "#e08b00",
    "unclipped": "#d1495b",
    "exact": "#555555",
    "half": "#1f6feb",
    "zero": "#d1495b",
    "noisy": "#2a9d8f",
    "kl": "#1f6feb",
    "no_kl": "#d1495b",
    "frontier": "#555555",
    "kl_loss": "#2a9d8f",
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
# 그림 1: PPO-Clip 신뢰 영역
# ---------------------------------------------------------------------------
def plot_clip_trust_region(data: dict, path: str) -> str:
    e1 = data["ppo_clip_epochs"]
    variants = e1["variants"]
    order = ["eps_0.1", "eps_0.2", "eps_0.5", "unclipped"]
    labels = {
        "eps_0.1": "ε=0.1", "eps_0.2": "ε=0.2", "eps_0.5": "ε=0.5", "unclipped": "unclipped (클립 없음)",
    }

    fig, axes = plt.subplots(2, 2, figsize=(16.0, 11.6))

    # (a) 클립된 surrogate 곡선
    ax = axes[0][0]
    sc = e1["surrogate_curve"]
    rho = np.asarray(sc["rho"], dtype=float)
    eps = sc["clip_eps"]
    pos, neg = sc["adv_pos"], sc["adv_neg"]
    ax.plot(rho, pos["surrogate_unclipped"], "--", color=COLORS["light"], linewidth=1.3, label="unclipped: ρÂ")
    ax.plot(rho, neg["surrogate_unclipped"], "--", color=COLORS["light"], linewidth=1.3)
    ax.plot(rho, pos["surrogate"], "-", color=COLORS["eps_0.1"], linewidth=2.4, label="Â=+1 클립")
    ax.plot(rho, neg["surrogate"], "-", color=COLORS["unclipped"], linewidth=2.4, label="Â=−1 클립")
    ax.axvline(1.0 - eps, color="#333333", linestyle=":", linewidth=1.0)
    ax.axvline(1.0 + eps, color="#333333", linestyle=":", linewidth=1.0)
    ax.axvspan(1.0 + eps, 2.0, color=COLORS["eps_0.1"], alpha=0.07)
    ax.axvspan(0.0, 1.0 - eps, color=COLORS["unclipped"], alpha=0.07)
    ax.text(1.0 + eps + 0.02, 1.72, "Â>0: ρ>1+ε\n기울기 0", fontsize=7.4, color=COLORS["eps_0.1"], va="top")
    ax.text(1.0 - eps - 0.02, -1.72, "Â<0: ρ<1−ε\n기울기 0", fontsize=7.4, color=COLORS["unclipped"], ha="right", va="bottom")
    ax.set_xlim(0.0, 2.0)
    ax.set_ylim(-2.0, 2.0)
    ax.set_xlabel("확률 비율 ρ = π_θ(a|s) / π_old(a|s)")
    ax.set_ylabel("surrogate f(ρ, Â) = min(ρÂ, clip(ρ)Â)")
    ax.legend(fontsize=7.8, loc="upper left", bbox_to_anchor=(0.02, 0.86))
    _box(ax, f"ε = {eps:g} · 경계 ρ = {1-eps:g} / {1+eps:g}\n"
             f"∂L/∂log π_θ = −ρÂ (unclipped), 0 (clipped)\n"
             f"unclipped는 ρ=0에서 −0.8(Â>0)까지 제한 없이 벌어진다", 0.02, 0.98)
    _style(ax, "(a) PPO-Clip surrogate — 신뢰 영역 밖에서 기울기가 꺼진다")

    # (b) 참 기대 보상 vs epoch
    ax = axes[0][1]
    for name in order:
        cur = variants[name]["curves"]
        xs = cur["epochs"]
        mean = np.asarray(cur["expected_reward"]["mean"], dtype=float)
        std = np.asarray(cur["expected_reward"]["std"], dtype=float)
        ax.plot(xs, mean, "-", color=COLORS[name], linewidth=2.0, label=labels[name])
        ax.fill_between(xs, mean - std, mean + std, color=COLORS[name], alpha=0.14)
        ax.annotate(f"{variants[name]['final']['expected_reward']['mean']:.3f}",
                    xy=(xs[-1], mean[-1]), xytext=(4, 0), textcoords="offset points",
                    fontsize=7.6, color=COLORS[name], va="center")
    ax.axhline(e1["init_expected_reward"], color=COLORS["gray"], linestyle=":", linewidth=1.2)
    ax.axhline(e1["optimal_expected_reward"], color="#333333", linestyle="--", linewidth=1.0)
    ax.text(1.0, e1["init_expected_reward"] - 0.045, f"시작(균일) {e1['init_expected_reward']:.3f}", fontsize=7.4, color=COLORS["gray"])
    ax.text(1.0, e1["optimal_expected_reward"] - 0.05, f"이론 최적 {e1['optimal_expected_reward']:.3f}", fontsize=7.4, color="#333333")
    ax.set_xlabel("epoch (같은 배치를 재사용한 횟수)")
    ax.set_ylabel("참 기대 보상 E_π[r*]")
    ax.set_xlim(0, e1["config"]["epochs"] + 6)
    ax.set_ylim(0.25, 1.02)
    ax.legend(fontsize=7.5, loc="upper left")
    _box(ax, f"배치 {e1['config']['prompts']}프롬프트×{e1['config']['samples_per_prompt']}샘플, 관측 잡음 σ={e1['config']['noise_std']:g}\n"
             f"Adam lr={e1['config']['lr']:g}, 시드 {len(e1['config']['seeds'])}개 평균±표준편차\n"
             f"unclipped는 40에폭에 0.734까지 오르지만 과적합 격차가 0.534", 0.98, 0.98, ha="right")
    _style(ax, "(b) 고정 배치 다중 에폭 — unclipped는 배치 잡음까지 학습한다")

    # (c) KL(π_epoch || π_old)(로그) + ε=0.2 클립 비율
    ax = axes[1][0]
    for name in order:
        cur = variants[name]["curves"]
        xs = cur["epochs"]
        kl = np.maximum(np.asarray(cur["kl_to_old"]["mean"], dtype=float), 1e-8)
        ax.plot(xs, kl, "-", color=COLORS[name], linewidth=2.0, label=labels[name])
    ax.set_yscale("log")
    ax.set_ylim(1e-4, 5.0)
    ax.set_xlabel("epoch")
    ax.set_ylabel("KL(π_epoch || π_old)  (로그)")
    ax2 = ax.twinx()
    cur02 = variants["eps_0.2"]["curves"]
    ax2.plot(cur02["epochs"], cur02["clip_fraction"]["mean"], "o--", color="#222222", markersize=3.2,
             linewidth=1.2, label="ε=0.2 클립 비율(오른쪽)")
    ax2.set_ylim(-0.05, 1.05)
    ax2.set_ylabel("클립된 샘플 비율")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.4, loc="upper left")
    _box(ax, f"최종 KL: unclipped {variants['unclipped']['final']['kl_to_old']['mean']:.3f} · "
             f"ε=0.5 {variants['eps_0.5']['final']['kl_to_old']['mean']:.3f} · "
             f"ε=0.2 {variants['eps_0.2']['final']['kl_to_old']['mean']:.3f} · "
             f"ε=0.1 {variants['eps_0.1']['final']['kl_to_old']['mean']:.3f}\n"
             f"ε=0.2는 epoch 4쯤 클립 비율 {variants['eps_0.2']['curves']['clip_fraction']['mean'][4]:.2f}로 치솟고 KL이 0.16에서 멈춘다", 0.98, 0.02, ha="right", va="bottom")
    _style(ax, "(c) 클립은 KL을 묶어 둔다 — unclipped는 1.33까지 자란다")

    # (d) 최종 과적합 격차 막대
    ax = axes[1][1]
    xs = np.arange(len(order))
    width = 0.36
    is_vals = [variants[n]["final"]["batch_is_estimate"]["mean"] for n in order]
    is_err = [variants[n]["final"]["batch_is_estimate"]["std"] for n in order]
    true_vals = [variants[n]["final"]["expected_reward"]["mean"] for n in order]
    true_err = [variants[n]["final"]["expected_reward"]["std"] for n in order]
    bars1 = ax.bar(xs - width / 2, is_vals, width, yerr=is_err, capsize=3, color="#9aa3b2", alpha=0.9,
                   label="배치 중요도 가중 추정 (1/N)Σ ρ_s r_obs,s")
    ax.bar(xs + width / 2, true_vals, width, yerr=true_err, capsize=3,
           color=[COLORS[n] for n in order], label="참 기대 보상 E_π[r*]")
    for i, n in enumerate(order):
        gap = variants[n]["final"]["overfit_gap"]["mean"]
        top = max(is_vals[i] + is_err[i], true_vals[i] + true_err[i])
        ax.text(xs[i], top + 0.05, f"격차\n{gap:.3f}", ha="center", va="bottom", fontsize=7.4, color="#222222")
    ax.set_xticks(xs)
    ax.set_xticklabels([labels[n] for n in order], fontsize=8.2)
    ax.set_ylabel("보상 추정 / 참 기대 보상")
    ax.set_ylim(0, 1.85)
    ax.legend(fontsize=7.4, loc="upper left")
    _box(ax, f"최종 엔트로피: unclipped {variants['unclipped']['final']['entropy']['mean']:.2f} vs ε=0.2 {variants['eps_0.2']['final']['entropy']['mean']:.2f}\n"
             f"최대 |log ρ|: unclipped {variants['unclipped']['final']['max_abs_log_ratio']['mean']:.2f} vs ε=0.2 {variants['eps_0.2']['final']['max_abs_log_ratio']['mean']:.2f}\n"
             f"클립 비율 ε=0.2: {variants['eps_0.2']['final']['clip_fraction']['mean']:.0%} "
             f"(양의 우위 {variants['eps_0.2']['final']['clipped_positive_fraction']['mean']:.0%}·음의 우위 {variants['eps_0.2']['final']['clipped_negative_fraction']['mean']:.0%})",
         0.98, 0.98, ha="right")
    _style(ax, "(d) 과적합 격차 — 배치 추정과 참 보상의 벌어진 정도")

    fig.suptitle("Day 20 — PPO-Clip: 신뢰 영역(ratio clipping)이 다중 에폭의 과적합을 막는다", fontsize=13.5, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# 그림 2: GAE 편향–분산 + PPO KL 최적점
# ---------------------------------------------------------------------------
def plot_gae_and_kl(data: dict, path: str) -> str:
    e2 = data["gae_bias_variance"]
    e3 = data["ppo_kl_optimum"]
    critics = e2["critics"]
    critic_order = ["exact", "half", "zero", "noisy"]
    critic_labels = {
        "exact": "exact (V~=Vπ)", "half": "half (0.5·Vπ)", "zero": "zero (V~=0)", "noisy": "noisy (σ=0.4)",
    }

    fig, axes = plt.subplots(2, 2, figsize=(16.0, 11.6))

    # (a) MSE vs λ
    ax = axes[0][0]
    for name in critic_order:
        rows = critics[name]["rows"]
        lams = [r["lam"] for r in rows]
        mse = [r["mse"] for r in rows]
        ax.plot(lams, mse, "-o", color=COLORS[name], linewidth=2.0, markersize=5.0,
                label=f"{critic_labels[name]} · V_MAE {critics[name]['value_mae']:.3f}")
    noisy_rows = critics["noisy"]["rows"]
    best = min(noisy_rows, key=lambda r: r["mse"])
    ax.plot([best["lam"]], [best["mse"]], "*", color=COLORS["noisy"], markersize=16, markerfacecolor="white", zorder=5)
    ax.annotate(f"noisy 최소 MSE {best['mse']:.3f}\nλ={best['lam']:g}", xy=(best["lam"], best["mse"]),
                xytext=(0.33, 0.105), fontsize=7.6,
                arrowprops=dict(arrowstyle="->", color="#333333", lw=0.9))
    ax.set_yscale("log")
    ax.set_xlabel("GAE λ")
    ax.set_ylabel("MSE = E[(Â_λ − Aπ)²]  (로그)")
    ax.set_xticks([r["lam"] for r in noisy_rows])
    ax.set_xticklabels([f"{r['lam']:g}" for r in noisy_rows], fontsize=7.8)
    ax.legend(fontsize=7.4, loc="upper left")
    _box(ax, f"유한 지평 T={e2['config']['horizon']} · γ={e2['config']['gamma']:g} · 궤적 {e2['config']['n_trajectories']:,}개\n"
             f"exact critic은 편향 0: λ=0 MSE {critics['exact']['rows'][0]['mse']:.3f} → λ=1 {critics['exact']['rows'][-1]['mse']:.3f}\n"
             f"critic이 틀리면 편향이 λ와 함께 커진다(half: {critics['half']['rows'][0]['bias']:.2f}→{critics['half']['rows'][-1]['bias']:.2f})",
         0.98, 0.98, ha="right")
    _style(ax, "(a) GAE(λ) 편향–분산 — critic 품질에 따라 최적 λ가 달라진다")

    # (b) noisy critic MSE = bias² + variance
    ax = axes[0][1]
    lams = [r["lam"] for r in noisy_rows]
    xs = np.arange(len(lams))
    bias_sq = np.asarray([r["bias_sq"] for r in noisy_rows], dtype=float)
    var = np.asarray([r["variance"] for r in noisy_rows], dtype=float)
    mse = np.asarray([r["mse"] for r in noisy_rows], dtype=float)
    ax.bar(xs, bias_sq, width=0.58, color=COLORS["unclipped"], label="편향² (B_λ²)")
    ax.bar(xs, var, width=0.58, bottom=bias_sq, color=COLORS["noisy"], alpha=0.85, label="분산 Var(Â_λ)")
    ax.plot(xs, mse, "-o", color="#222222", linewidth=1.8, markersize=5, label="MSE = 편향² + 분산")
    for i, r in enumerate(noisy_rows):
        ax.text(xs[i], mse[i] + 0.012, f"{mse[i]:.3f}", ha="center", fontsize=7.2)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{l:g}" for l in lams], fontsize=7.8)
    ax.set_xlabel("GAE λ  (noisy critic σ=0.4)")
    ax.set_ylabel("MSE 분해")
    ax.set_ylim(0, max(mse) * 1.22)
    ax.legend(fontsize=7.4, loc="upper left")
    # 해석적 편향 vs 몬테카를로 편향 최대 차이
    max_diff = max(abs(r["bias"] - r["analytic_bias"]) for name in critic_order for r in critics[name]["rows"])
    _box(ax, f"해석적 편향 B_t(s,a) 후진 재귀 vs 몬테카를로 편향\n"
             f"전체 {len(critic_order)*len(lams)}개 (critic, λ) 점 최대 |차| = {max_diff:.4f}\n"
             f"λ=0.25에서 분산 감소가 편향 증가를 이겨 MSE 최소",
         0.98, 0.98, ha="right")
    _style(ax, "(b) 잡음 critic: 낮은 λ는 분산을, 높은 λ는 편향을 키운다")

    # (c) PPO KL 곡선: 목표 갭 vs iteration
    ax = axes[1][0]
    curves = e3["curves"]
    for key, label, color in (
        ("kl_reward", f"PPO + KL 페널티 (β={e3['config']['curve_beta']:g})", COLORS["kl"]),
        ("no_kl", f"KL 페널티 없음 (β={e3['config']['control_beta']:g}로 평가)", COLORS["no_kl"]),
    ):
        cur = curves[key]
        xs = cur["iterations"]
        mean = np.maximum(np.asarray(cur["objective_gap"]["mean"], dtype=float), 1e-7)
        std = np.asarray(cur["objective_gap"]["std"], dtype=float)
        ax.plot(xs, mean, "-", color=color, linewidth=2.2, label=label)
        ax.fill_between(xs, np.maximum(mean - std, 1e-7), mean + std, color=color, alpha=0.14)
        ax.annotate(f"{mean[-1]:.2e}", xy=(xs[-1], mean[-1]), xytext=(-4, 12 if key == "no_kl" else -16),
                    textcoords="offset points", ha="right", fontsize=7.6, color=color)
    ax.set_yscale("log")
    ax.set_ylim(1e-5, 1.0)
    ax.set_xlabel("PPO iteration")
    ax.set_ylabel("목표 갭 J*(β) − J(π_θ)  (로그)")
    ax.set_xlim(0, e3["config"]["iterations"])
    ax.legend(fontsize=7.8, loc="lower left")
    _box(ax, f"β={e3['config']['curve_beta']:g} · 배치 {e3['config']['batch_per_prompt']}/프롬프트 · {e3['config']['epochs']}에폭 · ε={e3['config']['clip_eps']:g}\n"
             f"KL 페널티 없음: 보상 1.199·KL 1.204로 폭주, J 갭 0.161에서 멈춘다\n"
             f"KL 페널티: 갭 0.383 → 0.010(10 it) → 0.00003(200 it)", 0.98, 0.98, ha="right")
    _style(ax, "(c) KL 페널티가 없으면 최적점을 지나 보상 해킹으로 간다")

    # (d) 보상–KL 평면
    ax = axes[1][1]
    frontier = e3["frontier"]
    ax.plot([p["kl"] for p in frontier], [p["expected_reward"] for p in frontier], "-",
            color=COLORS["frontier"], linewidth=2.0, label="이론 프론티어 π*_β (β 0.05→5)")
    beta_results = e3["beta_results"]
    bx = [r["kl_ref"]["mean"] for r in beta_results]
    by = [r["expected_reward"]["mean"] for r in beta_results]
    ax.plot(bx, by, "o", color=COLORS["kl"], markersize=7.0, label="PPO + KL 페널티 (β 8개)")
    for r, x, y in zip(beta_results, bx, by):
        ax.annotate(f"β={r['beta']:g}", xy=(x, y), xytext=(4, -10), textcoords="offset points", fontsize=7.2, color=COLORS["kl"])
    bandit = e3["bandit"]
    ax.plot([0.0], [bandit["ref_expected_reward"]], "P", color="#333333", markersize=9, label="π_ref (KL 0)")
    for ctrl in e3["controls"]:
        color = COLORS["no_kl"] if ctrl["name"] == "no_kl" else COLORS["kl_loss"]
        marker = "X" if ctrl["name"] == "no_kl" else "D"
        cx, cy = ctrl["kl_ref"]["mean"], ctrl["expected_reward"]["mean"]
        ax.plot([cx], [cy], marker, color=color, markersize=11,
                label=f"{'KL 페널티 없음' if ctrl['name'] == 'no_kl' else '손실에 KL 직접'} (J 갭 {ctrl['objective_gap']['mean']:.3f})")
        if ctrl["name"] == "no_kl":
            ax.annotate("보상 최대 1.2·KL 1.20\nβ=0.5 최적점에서 멀다", xy=(cx, cy), xytext=(cx - 0.42, cy - 0.12),
                        fontsize=7.4, color=color, arrowprops=dict(arrowstyle="->", color=color, lw=1.0))
    ax.set_xlabel("KL(π || π_ref)")
    ax.set_ylabel("기대 보상 E_π[r*]")
    ax.set_xlim(-0.05, 1.32)
    ax.set_ylim(0.30, 1.30)
    ax.legend(fontsize=7.1, loc="lower right")
    _box(ax, f"Day 19과 같은 bandit(프롬프트 3×응답 4), β 격자 {len(beta_results)}개\n"
             f"PPO 목표 갭 {min(r['objective_gap']['mean'] for r in beta_results):.5f}~{max(r['objective_gap']['mean'] for r in beta_results):.5f}\n"
             f"최대 TV(π, π*) {max(r['tv_to_optimal']['mean'] for r in beta_results):.3f}", 0.02, 0.98)
    _style(ax, "(d) PPO+KL은 이론 프론티어의 β 포인트 위에 내려앉는다")

    fig.suptitle("Day 20 — GAE(λ)의 편향–분산과 PPO + KL 페널티의 KL-정규화 최적점", fontsize=13.5, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def main() -> None:
    _set_korean_font()
    data = _load()
    p1 = plot_clip_trust_region(data, os.path.join(FIGURE_DIR, "day20_ppo_clip_trust_region.png"))
    p2 = plot_gae_and_kl(data, os.path.join(FIGURE_DIR, "day20_gae_kl_optimum.png"))
    for p in (p1, p2):
        print(f"saved: {p} ({os.path.getsize(p):,} bytes)")


if __name__ == "__main__":
    main()
