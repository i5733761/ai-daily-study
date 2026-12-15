"""Day 02 실험 - 비등방성 손실 곡면에서 SGD / Momentum / RMSProp / Adam 비교.

실험은 두 단계다.

1) 학습률 탐색(sweep): 네 알고리즘은 보폭을 정하는 방식이 달라서 같은 학습률로
   비교하면 한쪽에 불리하다. 후보 학습률을 훑어 각자 300스텝 안에서 목표 손실에
   가장 빨리 닿는 값을 고른다.
2) 최종 비교: 고른 학습률로 같은 문제를 300스텝 돌려 궤적, 손실 곡선, 목표
   도달 스텝을 기록하고 `results/day02_results.json`으로 저장한다.
   plot_results.py가 이 파일을 읽어 그림을 그린다.

실행:
    python3 day02/experiment.py
"""

from __future__ import annotations

import json
import os
from typing import Sequence

try:  # 패키지로 import 될 때
    from . import optimizers as opt
except ImportError:  # 스크립트로 단독 실행될 때
    import optimizers as opt  # type: ignore[no-redef]

RESULT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
RESULT_PATH = os.path.join(RESULT_DIR, "day02_results.json")

CURVATURE = opt.DEFAULT_CURVATURE
START = opt.DEFAULT_START
STEPS = opt.DEFAULT_STEPS
TARGET_LOSS = opt.DEFAULT_TARGET_LOSS

SWEEP_CANDIDATES: dict[str, list[float]] = {
    "SGD": [0.005, 0.01, 0.015, 0.018, 0.019, 0.02],
    "Momentum": [0.003, 0.005, 0.008, 0.01, 0.015, 0.02],
    "RMSProp": [0.02, 0.03, 0.05, 0.08, 0.1],
    "Adam": [0.05, 0.08, 0.1, 0.15, 0.2, 0.3],
}


def build_optimizer(kind: str, learning_rate: float) -> opt.Optimizer:
    """이름으로 옵티마이저를 만든다(탐색용)."""
    if kind == "SGD":
        return opt.SGD(learning_rate)
    if kind == "Momentum":
        return opt.Momentum(learning_rate, beta=0.9)
    if kind == "RMSProp":
        return opt.RMSProp(learning_rate, beta=0.9)
    if kind == "Adam":
        return opt.Adam(learning_rate)
    raise opt.OptimizerError(f"모르는 옵티마이저입니다: {kind}")


def sweep(
    curvature: Sequence[float] = CURVATURE,
    start: Sequence[float] = START,
    steps: int = STEPS,
    target_loss: float = TARGET_LOSS,
) -> list[dict]:
    """후보 학습률을 훑어 (알고리즘, 학습률, 목표 도달 스텝, 최종 손실)을 모은다."""
    loss_fn, grad_fn = opt.make_quadratic_problem(curvature=curvature)
    rows: list[dict] = []
    for kind, rates in SWEEP_CANDIDATES.items():
        for rate in rates:
            result = opt.optimize(
                build_optimizer(kind, rate), grad_fn, loss_fn, init=start, steps=steps, tolerance=0.0
            )
            rows.append(
                {
                    "optimizer": kind,
                    "learning_rate": rate,
                    "steps_to_target": opt.steps_to_reach(result, target_loss),
                    "final_loss": result.final_loss,
                    "stop_reason": result.stop_reason,
                }
            )
    return rows


def pick_best(rows: Sequence[dict], target_loss: float = TARGET_LOSS) -> dict[str, dict]:
    """알고리즘마다 '목표에 닿았고 마지막까지 안정적인' 학습률을 고른다.

    목표 도달만 보면, 목표를 찍고 지나가 최적점 근처에서 진동하는 값이 1등이
    된다(RMSProp 0.1이 그런 예). 그래서 최종 손실이 목표 이하인 실행을 먼저
    보고, 그중에 도달 스텝이 작은 쪽을 고른다. 그런 실행이 없으면 최종 손실이
    가장 작은 쪽으로 대체한다.
    """
    best: dict[str, dict] = {}
    for row in rows:
        kind = row["optimizer"]
        reached = row["steps_to_target"]
        stable = reached is not None and row["final_loss"] <= target_loss
        key = (0 if stable else 1, 0 if reached is not None else 1, reached or 0, row["final_loss"])
        if kind not in best or key < best[kind]["_key"]:
            best[kind] = {**row, "_key": key, "stable": stable}
    for value in best.values():
        value.pop("_key", None)
    return best


def same_learning_rate_comparison(learning_rate: float = 0.01) -> list[opt.RunResult]:
    """모든 알고리즘에 똑같은 학습률을 줬을 때의 결과(왜 튜닝이 필요한지 보여 주는 용)."""
    loss_fn, grad_fn = opt.make_quadratic_problem(curvature=CURVATURE)
    kinds = ["SGD", "Momentum", "RMSProp", "Adam"]
    return [
        opt.optimize(
            build_optimizer(kind, learning_rate), grad_fn, loss_fn, init=START, steps=STEPS, tolerance=0.0
        )
        for kind in kinds
    ]


def run_final() -> list[opt.RunResult]:
    """탐색으로 고른 학습률(default_optimizers)로 최종 비교를 실행한다."""
    loss_fn, grad_fn = opt.make_quadratic_problem(curvature=CURVATURE)
    return [
        opt.optimize(o, grad_fn, loss_fn, init=START, steps=STEPS, tolerance=0.0)
        for o in opt.default_optimizers()
    ]


def save_results(results: Sequence[opt.RunResult], path: str = RESULT_PATH) -> str:
    """그림을 그릴 수 있게 궤적과 손실을 JSON으로 남긴다."""
    payload = {
        "problem": {
            "loss": f"0.5 * ({CURVATURE[0]:g} * x^2 + {CURVATURE[1]:g} * y^2)",
            "curvature": list(CURVATURE),
            "start": list(START),
            "steps": STEPS,
            "target_loss": TARGET_LOSS,
        },
        "runs": [
            {
                "name": r.name,
                "config": r.config,
                "steps_run": r.steps_run,
                "stop_reason": r.stop_reason,
                "steps_to_target": opt.steps_to_reach(r, TARGET_LOSS),
                "final_loss": r.final_loss,
                "points": [[round(x, 10), round(y, 10)] for x, y in r.points],
                "losses": [loss if loss != float("inf") else None for loss in r.losses],
            }
            for r in results
        ],
    }
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    return path


def main() -> None:
    print(f"f(x, y) = 0.5 * ({CURVATURE[0]:g}x^2 + {CURVATURE[1]:g}y^2),  시작점 {START},  {STEPS}스텝")
    print()

    rows = sweep()
    print("[1] 학습률 탐색")
    print(f"{'optimizer':<10} | {'lr':>6} | {'to 1e-06':>8} | {'final loss':>11}")
    print("-" * 46)
    for row in rows:
        reached = row["steps_to_target"]
        print(
            f"{row['optimizer']:<10} | {row['learning_rate']:>6g} | "
            f"{('-' if reached is None else reached):>8} | {row['final_loss']:>11.3e}"
        )
    print()

    best = pick_best(rows)
    print("[2] 알고리즘별 선택 (목표 도달 + 마지막까지 안정적인 값)")
    for kind, row in best.items():
        reached = row["steps_to_target"]
        print(
            f"    {kind:<9} lr={row['learning_rate']:<6g} "
            f"도달={'-' if reached is None else reached}스텝  최종손실={row['final_loss']:.3e}"
        )
    chosen = {kind: row["learning_rate"] for kind, row in best.items()}
    used = {o.name: o.config["learning_rate"] for o in opt.default_optimizers()}
    if chosen != used:
        print(f"    (주의) optimizers.default_optimizers()의 학습률 {used}와 다릅니다.")
    print()

    results = run_final()
    print("[3] 최종 비교")
    print(opt.format_comparison_table(results, target_loss=TARGET_LOSS))
    print()

    same = same_learning_rate_comparison(0.01)
    print("[4] 참고: 모두 학습률 0.01로 맞췄을 때")
    print(opt.format_comparison_table(same, target_loss=TARGET_LOSS))
    print()

    path = save_results(results)
    print(f"결과 저장: {os.path.relpath(path, os.getcwd())}")


if __name__ == "__main__":
    main()
