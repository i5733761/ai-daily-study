"""Day 03 실험 - 학습률 스케줄러 비교 & Adam+L2 vs AdamW(가중치 감쇠).

실험은 두 개다.

[1] 학습률 스케줄러 비교 (기울기 잡음이 있는 2차 함수)
    SGD에 Constant / StepLR / CosineAnnealingLR / WarmupCosineLR을 각각 붙여
    400스텝 돌린다. 잡음이 있는 기울기에서는 학습률이 0으로 가지 않는 한
    손실이 '잡음 바닥' 근처에서 더 내려가지 않는다. 학습률을 줄이는 스케줄이
    이 바닥을 어떻게 낮추는지 본다. 모든 스케줄은 같은 peak 학습률(0.1)과
    같은 잡음 열(seed 고정)을 본다.

[2] 가중치 감쇠: Adam+L2 vs AdamW
    곡률이 다른 두 좌표(k=100, k=1)의 2차 함수를 중심 (1, 1), 시작 (0, 0)에서
    학습률 0.05, weight_decay 0.1로 500스텝 최소화한다.
    Adam(감쇠 없음) / Adam+L2(coupled) / AdamW(decoupled)를 비교한다.
    감쇠가 기울기 안에 들어가느냐(Adam+L2), 따로 적용되느냐(AdamW)에 따라
    두 좌표가 얼마나 줄어드는지가 어떻게 달라지는지 본다.

실행:
    python3 day03/experiment.py
"""

from __future__ import annotations

import json
import math
import os
from typing import Sequence

try:  # 패키지로 import 될 때
    from . import optimizers as opt
    from . import schedulers as sch
except ImportError:  # 스크립트로 단독 실행될 때
    import optimizers as opt  # type: ignore[no-redef]
    import schedulers as sch  # type: ignore[no-redef]

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULT_DIR = os.path.join(BASE_DIR, "results")
RESULT_PATH = os.path.join(RESULT_DIR, "day03_results.json")

# [1] 스케줄러 비교 설정
SCHED_CURVATURE = (1.0, 1.0)
SCHED_CENTER = (0.0, 0.0)
SCHED_START = (4.0, -3.0)
SCHED_STEPS = 400
SCHED_PEAK_LR = 0.1
NOISE_STD = 1.0
NOISE_SEED = 42
TAIL_WINDOW = 50
STEPLR_STEP_SIZE = 100
STEPLR_GAMMA = 0.5
WARMUP_STEPS = 25

# [2] 가중치 감쇠 비교 설정
WD_CURVATURE = (100.0, 1.0)
WD_CENTER = (1.0, 1.0)
WD_START = (0.0, 0.0)
WD_STEPS = 500
WD_LEARNING_RATE = 0.05
WD_WEIGHT_DECAY = 0.1

SCHEDULE_NAMES = ("Constant", "StepLR", "Cosine", "WarmupCosine")
WEIGHT_DECAY_METHODS = ("Adam (wd=0)", "Adam+L2", "AdamW")


# ---------------------------------------------------------------------------
# 요약 도우미
# ---------------------------------------------------------------------------
def tail_mean(losses: Sequence[float], window: int = TAIL_WINDOW) -> float:
    """마지막 window스텝 손실의 산술평균. 스케줄의 '최종 성적'으로 쓴다."""
    if window < 1:
        raise ValueError("window는 1 이상이어야 합니다")
    if not losses:
        raise ValueError("losses가 비어 있습니다")
    tail = list(losses[-window:])
    return sum(tail) / len(tail)


def l2_objective(
    weights: Sequence[float],
    curvature: Sequence[float] = WD_CURVATURE,
    center: Sequence[float] = WD_CENTER,
    weight_decay: float = WD_WEIGHT_DECAY,
) -> float:
    """L2 정규화 목적함수: f(w) + 0.5 * wd * ||w||^2."""
    loss = 0.5 * sum(k * (w - c) ** 2 for w, k, c in zip(weights, curvature, center))
    penalty = 0.5 * weight_decay * sum(w * w for w in weights)
    return loss + penalty


def l2_regularized_optimum(
    curvature: Sequence[float] = WD_CURVATURE,
    center: Sequence[float] = WD_CENTER,
    weight_decay: float = WD_WEIGHT_DECAY,
) -> list[float]:
    """f(w) + 0.5*wd*||w||^2의 최솟값 위치: w_i = k_i*c_i/(k_i + wd)."""
    return [k * c / (k + weight_decay) for k, c in zip(curvature, center)]


def relative_shrink(weights: Sequence[float], center: Sequence[float]) -> list[float]:
    """중심 대비 가중치가 얼마나 줄었는지의 비율 (c_i - w_i) / c_i."""
    result = []
    for w, c in zip(weights, center):
        if c == 0:
            raise ValueError("center가 0이면 상대 감소량을 정의할 수 없습니다")
        result.append((c - w) / c)
    return result


# ---------------------------------------------------------------------------
# [1] 스케줄러 비교
# ---------------------------------------------------------------------------
def build_schedules(base_lr: float = SCHED_PEAK_LR, steps: int = SCHED_STEPS) -> dict[str, sch.LRScheduler]:
    """실험에서 비교할 네 스케줄러."""
    return {
        "Constant": sch.ConstantLR(base_lr),
        "StepLR": sch.StepLR(base_lr, step_size=STEPLR_STEP_SIZE, gamma=STEPLR_GAMMA),
        "Cosine": sch.CosineAnnealingLR(base_lr, t_max=steps, eta_min=0.0),
        "WarmupCosine": sch.WarmupCosineLR(
            base_lr, warmup_steps=WARMUP_STEPS, total_steps=steps, min_lr=0.0
        ),
    }


def run_schedule_comparison() -> list[opt.RunResult]:
    """같은 잡음 열·같은 peak 학습률로 네 스케줄을 비교한다."""
    results: list[opt.RunResult] = []
    for name, scheduler in build_schedules().items():
        # 스케줄마다 문제를 새로 만든다 -> 같은 seed라 같은 잡음 열을 본다.
        loss_fn, grad_fn = opt.make_noisy_quadratic_problem(
            curvature=SCHED_CURVATURE,
            center=SCHED_CENTER,
            noise_std=NOISE_STD,
            seed=NOISE_SEED,
        )
        optimizer = opt.SGD(SCHED_PEAK_LR, lr_schedule=scheduler)
        results.append(
            opt.optimize(
                optimizer,
                grad_fn,
                loss_fn,
                init=SCHED_START,
                steps=SCHED_STEPS,
                name=name,
            )
        )
    return results


def format_schedule_table(results: Sequence[opt.RunResult]) -> str:
    header = (
        f"{'schedule':<14} | {'tail mean':>11} | {'min loss':>11} | "
        f"{'final loss':>11} | {'last lr':>10}"
    )
    lines = [header, "-" * len(header)]
    for r in results:
        lines.append(
            f"{r.name:<14} | {tail_mean(r.losses):>11.3e} | {min(r.losses):>11.3e} | "
            f"{r.final_loss:>11.3e} | {r.lrs[-1] if r.lrs else float('nan'):>10.3e}"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# [2] 가중치 감쇠: Adam+L2 vs AdamW
# ---------------------------------------------------------------------------
def build_weight_decay_optimizers() -> list[tuple[str, opt.Optimizer]]:
    """실험에서 비교할 세 가지(이름, 옵티마이저)."""
    return [
        ("Adam (wd=0)", opt.AdamW(WD_LEARNING_RATE, weight_decay=0.0)),
        ("Adam+L2", opt.AdamL2(WD_LEARNING_RATE, weight_decay=WD_WEIGHT_DECAY)),
        ("AdamW", opt.AdamW(WD_LEARNING_RATE, weight_decay=WD_WEIGHT_DECAY)),
    ]


def run_weight_decay_comparison() -> list[opt.RunResult]:
    loss_fn, grad_fn = opt.make_quadratic_problem(curvature=WD_CURVATURE, center=WD_CENTER)
    results: list[opt.RunResult] = []
    for name, optimizer in build_weight_decay_optimizers():
        results.append(
            opt.optimize(
                optimizer,
                grad_fn,
                loss_fn,
                init=WD_START,
                steps=WD_STEPS,
                name=name,
            )
        )
    return results


def format_weight_decay_table(results: Sequence[opt.RunResult]) -> str:
    header = (
        f"{'method':<12} | {'w1 (k=100)':>10} | {'w2 (k=1)':>10} | "
        f"{'shrink1':>9} | {'shrink2':>9} | {'final loss':>10} | {'L2 obj':>10}"
    )
    lines = [header, "-" * len(header)]
    for r in results:
        w = r.points[-1]
        s = relative_shrink(w, WD_CENTER)
        lines.append(
            f"{r.name:<12} | {w[0]:>+10.6f} | {w[1]:>+10.6f} | "
            f"{s[0] * 100:>8.3f}% | {s[1] * 100:>8.3f}% | "
            f"{r.final_loss:>10.3e} | {l2_objective(w):>10.4f}"
        )
    w_opt = l2_regularized_optimum()
    s_opt = relative_shrink(w_opt, WD_CENTER)
    loss_opt = opt.quadratic_loss(w_opt, WD_CURVATURE, WD_CENTER)
    lines.append(
        f"{'L2 이론값':<12} | {w_opt[0]:>+10.6f} | {w_opt[1]:>+10.6f} | "
        f"{s_opt[0] * 100:>8.3f}% | {s_opt[1] * 100:>8.3f}% | "
        f"{loss_opt:>10.3e} | {l2_objective(w_opt):>10.4f}"
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 저장
# ---------------------------------------------------------------------------
def _finite_or_none(losses: Sequence[float]) -> list[float | None]:
    return [loss if math.isfinite(loss) else None for loss in losses]


def save_results(
    schedule_results: Sequence[opt.RunResult],
    wd_results: Sequence[opt.RunResult],
    path: str = RESULT_PATH,
) -> str:
    """plot_results.py가 그림을 그릴 수 있게 실험 결과를 JSON으로 남긴다."""
    schedules = build_schedules()
    payload = {
        "schedule_experiment": {
            "description": "noisy quadratic + SGD with LR schedules",
            "problem": {
                "loss": f"0.5 * ({SCHED_CURVATURE[0]:g} * x^2 + {SCHED_CURVATURE[1]:g} * y^2)",
                "curvature": list(SCHED_CURVATURE),
                "center": list(SCHED_CENTER),
                "start": list(SCHED_START),
                "steps": SCHED_STEPS,
                "optimizer": "SGD",
                "peak_learning_rate": SCHED_PEAK_LR,
                "noise_std": NOISE_STD,
                "noise_seed": NOISE_SEED,
                "tail_window": TAIL_WINDOW,
                "warmup_steps": WARMUP_STEPS,
            },
            "schedules": {
                name: {"type": type(s).__name__, "config": s.config}
                for name, s in schedules.items()
            },
            "runs": [
                {
                    "name": r.name,
                    "config": r.config,
                    "steps_run": r.steps_run,
                    "stop_reason": r.stop_reason,
                    "tail_mean_loss": tail_mean(r.losses),
                    "min_loss": min(r.losses),
                    "final_loss": r.final_loss,
                    "lr_schedule": [round(lr, 12) for lr in r.lrs],
                    "losses": _finite_or_none(r.losses),
                }
                for r in schedule_results
            ],
        },
        "weight_decay_experiment": {
            "description": "anisotropic quadratic + Adam / Adam+L2 / AdamW",
            "problem": {
                "loss": (
                    f"0.5 * ({WD_CURVATURE[0]:g}*(x-{WD_CENTER[0]:g})^2 + "
                    f"{WD_CURVATURE[1]:g}*(y-{WD_CENTER[1]:g})^2)"
                ),
                "curvature": list(WD_CURVATURE),
                "center": list(WD_CENTER),
                "start": list(WD_START),
                "steps": WD_STEPS,
                "learning_rate": WD_LEARNING_RATE,
                "weight_decay": WD_WEIGHT_DECAY,
                "l2_regularized_optimum": l2_regularized_optimum(),
            },
            "runs": [
                {
                    "name": r.name,
                    "config": r.config,
                    "steps_run": r.steps_run,
                    "stop_reason": r.stop_reason,
                    "weight_decay": r.config["weight_decay"],
                    "final_weights": [round(v, 10) for v in r.points[-1]],
                    "relative_shrink": relative_shrink(r.points[-1], WD_CENTER),
                    "final_loss": r.final_loss,
                    "l2_objective": l2_objective(r.points[-1]),
                    "points": [[round(x, 10), round(y, 10)] for x, y in r.points],
                    "losses": _finite_or_none(r.losses),
                }
                for r in wd_results
            ],
        },
    }
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    return path


def main() -> None:
    print("[1] 학습률 스케줄러 비교 (잡음 있는 2차 함수, SGD)")
    print(
        f"    f(x, y) = 0.5 * ({SCHED_CURVATURE[0]:g}x^2 + {SCHED_CURVATURE[1]:g}y^2),  "
        f"시작점 {SCHED_START},  {SCHED_STEPS}스텝,  peak lr={SCHED_PEAK_LR},  "
        f"기울기 잡음 N(0, {NOISE_STD}^2),  seed={NOISE_SEED}"
    )
    print(f"    tail mean = 마지막 {TAIL_WINDOW}스텝 손실 평균")
    print()
    schedule_results = run_schedule_comparison()
    print(format_schedule_table(schedule_results))
    print()

    print("[2] 가중치 감쇠: Adam+L2 vs AdamW")
    print(
        f"    f(x, y) = 0.5 * ({WD_CURVATURE[0]:g}(x-{WD_CENTER[0]:g})^2 + "
        f"{WD_CURVATURE[1]:g}(y-{WD_CENTER[1]:g})^2),  시작점 {WD_START},  "
        f"{WD_STEPS}스텝,  lr={WD_LEARNING_RATE},  wd={WD_WEIGHT_DECAY}"
    )
    print("    shrink = (중심 - w) / 중심,  L2 obj = f(w) + 0.5*wd*||w||^2")
    print()
    wd_results = run_weight_decay_comparison()
    print(format_weight_decay_table(wd_results))
    print()

    path = save_results(schedule_results, wd_results)
    print(f"결과 저장: {os.path.relpath(path, os.getcwd())}")


if __name__ == "__main__":
    main()
