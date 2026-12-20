"""Day 07 실험 - 미니 GPT 학습, KV Cache 비용 비교, 디코딩 샘플링.

실험은 세 부분이다.

[1] 미니 GPT 학습 (next-token prediction)
    어휘 8개(토큰 0~7)의 작은 문법을 배운다. 시퀀스 길이 8:
        x_0 = 시작 토큰(0~7),  증분 d_0 ∈ {1, 2}
        x_{t+1} = (x_t + d_t) mod 8,   d_{t+1} = 3 - d_t   (증분이 1, 2, 1, 2, ... 교대)
    전체 문법은 8 × 2 = 16개 시퀀스뿐이다. 첫 토큰 x_0만 주어졌을 때 x_1은 x_0+1 또는
    x_0+2로 **원리적으로 반반**이라, 첫 전이(position 0)의 정확도 상한은 50%, 전체
    정확도 상한은 104/112 = 92.86%, 손실 하한은 (1/7) ln 2 = 0.0990이다. 두 번째
    토큰부터는 직전 두 토큰으로 증분이 정해지므로(causal attention이 앞 두 토큰을 봐야
    함) 6개 전이(position 1~6)는 결정적이다.
    MiniGPT(vocab 8, d_model 8, heads 2, d_ff 16, depth 2, Pre-LN, GELU)를 Adam lr 0.02,
    배치 8, 300스텝, 시드 2개로 학습하고 손실·정확도·완전 일치율을 기록한다.

[2] KV Cache: 동치성과 연산량
    학습한 모델(시드 0)로 프롬프트 4토큰 뒤에 32토큰을 탐욕 생성하면서
        (a) KV Cache로 새 토큰 하나만 계산 (forward_step)
        (b) 매 스텝 접두사 전체를 다시 계산 (forward)
    두 경로의 logits 최대 차이와 생성 토큰 일치 여부를 확인하고, 스텝별 벽시계 시간
    (3회 반복 중앙값)과 어텐션 점수 계산 횟수(층 × 헤드 × 허용 (질의, 키) 쌍)를 잰다.
    KV Cache는 토큰당 O(n) 점수로 끝나지만 재계산은 스텝마다 O(n^2)이라 누적이 커진다.

[3] 디코딩 샘플링: Temperature / Top-k / Top-p
    (a) 고정 logits(설명용 8개)와 학습한 모델의 실제 logits(프롬프트 [0, 1] 뒤)에 대해
        temperature 격자, top-k 격자, top-p 격자에서 분포의 엔트로피·남은 토큰 수·보존
        확률 질량을 기록한다.
    (b) 학습한 모델로 프롬프트 [0, 1] 뒤 6토큰을 전략별(탐욕, T=0.3/0.7/1.0/1.5/2.0,
        top-k=3, top-p=0.9/0.5) 200번씩 샘플링해 규칙 정확도, 완전 일치율, 고유 시퀀스
        수, 모델 기준 NLL(perplexity), 평균 남은 토큰 수를 비교한다.

실행:
    python3 day07/experiment.py
"""

from __future__ import annotations

import json
import math
import os
import random
import statistics
import sys
import time
from collections import Counter
from typing import Sequence

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:  # 스크립트로 단독 실행될 때 day05/day07을 찾기 위해
    sys.path.insert(0, _ROOT)

try:  # 패키지로 import 될 때
    from . import decoder as dec
    from . import sampling as smp
    from .decoder import KVCache, Matrix, MiniGPT, argmax_row, cross_entropy_with_logits
except ImportError:  # 폴더 안에서 단독 실행될 때
    import decoder as dec  # type: ignore[no-redef]
    import sampling as smp  # type: ignore[no-redef]
    from decoder import KVCache, Matrix, MiniGPT, argmax_row, cross_entropy_with_logits  # type: ignore[no-redef]

from day05.experiment import Adam  # type: ignore[import-not-found]  # Day 05의 Adam 재사용

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULT_DIR = os.path.join(BASE_DIR, "results")
RESULT_PATH = os.path.join(RESULT_DIR, "day07_results.json")

# [1] 학습
VOCAB_SIZE = 8
SEQ_LEN = 8
D_MODEL = 8
NUM_HEADS = 2
D_FF = 16
DEPTH = 2
ACTIVATION = "gelu"
TRAIN_SEEDS = (0, 1)
TRAIN_STEPS = 300
TRAIN_BATCH = 8
TRAIN_LR = 0.02
TRAIN_EVAL_EVERY = 25
TRAIN_DATA_SEED = 1000

# [2] KV Cache
KV_PROMPT = (0, 1, 3, 4)  # rule_sequence(0, 1)[:4]
KV_NEW_TOKENS = 32
KV_REPEATS = 3

# [3] 샘플링
SYNTHETIC_LOGITS = (2.0, 1.5, 1.0, 0.5, 0.0, -0.5, -1.0, -1.5)
TEMPERATURE_GRID = (0.1, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0)
TOP_K_GRID = (1, 2, 3, 4, 5, 6, 7, 8)
TOP_P_GRID = (0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0)
MC_PROMPT = (0, 1)
MC_NEW_TOKENS = 6
MC_SAMPLES = 200
MC_SEED = 2026
MC_STRATEGIES = (
    {"name": "greedy", "label": "Greedy", "temperature": 0.0, "top_k": None, "top_p": None},
    {"name": "t0.3", "label": "T = 0.3", "temperature": 0.3, "top_k": None, "top_p": None},
    {"name": "t0.7", "label": "T = 0.7", "temperature": 0.7, "top_k": None, "top_p": None},
    {"name": "t1.0", "label": "T = 1.0", "temperature": 1.0, "top_k": None, "top_p": None},
    {"name": "t1.5", "label": "T = 1.5", "temperature": 1.5, "top_k": None, "top_p": None},
    {"name": "t2.0", "label": "T = 2.0", "temperature": 2.0, "top_k": None, "top_p": None},
    {"name": "topk3", "label": "Top-k = 3", "temperature": 1.0, "top_k": 3, "top_p": None},
    {"name": "topp0.9", "label": "Top-p = 0.9", "temperature": 1.0, "top_k": None, "top_p": 0.9},
    {"name": "topp0.5", "label": "Top-p = 0.5", "temperature": 1.0, "top_k": None, "top_p": 0.5},
)


# ---------------------------------------------------------------------------
# 요약 도우미
# ---------------------------------------------------------------------------
def mean(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("평균을 낼 값이 비어 있습니다")
    return sum(values) / len(values)


def std(values: Sequence[float]) -> float:
    """모집단 표준편차(ddof=0)."""
    if not values:
        raise ValueError("표준편차를 낼 값이 비어 있습니다")
    mu = mean(values)
    return math.sqrt(sum((value - mu) ** 2 for value in values) / len(values))


def median(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("중앙값을 낼 값이 비어 있습니다")
    return statistics.median(values)


def _zeros_like(param: list[float] | Matrix) -> list[float] | Matrix:
    if param and isinstance(param[0], list):
        return [[0.0] * len(row) for row in param]  # type: ignore[union-attr]
    return [0.0] * len(param)


def _add_inplace(accumulator: list[float] | Matrix, source: list[float] | Matrix) -> None:
    if source and isinstance(source[0], list):
        for acc_row, src_row in zip(accumulator, source):  # type: ignore[arg-type]
            for i in range(len(acc_row)):
                acc_row[i] += src_row[i]
    else:
        for i in range(len(accumulator)):
            accumulator[i] += source[i]  # type: ignore[index, operator]


def _assign_like(target: list[float] | Matrix, source: list[float] | Matrix) -> None:
    if source and isinstance(source[0], list):
        for dst_row, src_row in zip(target, source):  # type: ignore[arg-type]
            for i in range(len(dst_row)):
                dst_row[i] = src_row[i]
    else:
        for i in range(len(target)):
            target[i] = source[i]  # type: ignore[index]


# ---------------------------------------------------------------------------
# [1] 작은 문법 데이터
# ---------------------------------------------------------------------------
def rule_sequence(start: int, first_increment: int, length: int = SEQ_LEN, vocab_size: int = VOCAB_SIZE) -> list[int]:
    """증분이 1, 2, 1, 2, ... 교대하며 mod vocab_size로 도는 시퀀스를 만든다."""
    if not isinstance(start, int) or isinstance(start, bool) or not (0 <= start < vocab_size):
        raise ValueError(f"start는 [0, {vocab_size}) 정수여야 합니다 (받은 값: {start!r})")
    if first_increment not in (1, 2):
        raise ValueError(f"first_increment는 1 또는 2여야 합니다 (받은 값: {first_increment!r})")
    if not isinstance(length, int) or isinstance(length, bool) or length < 2:
        raise ValueError("length는 2 이상의 정수여야 합니다")
    sequence = [start]
    increment = first_increment
    for _ in range(length - 1):
        sequence.append((sequence[-1] + increment) % vocab_size)
        increment = 3 - increment
    return sequence


def build_grammar(vocab_size: int = VOCAB_SIZE, length: int = SEQ_LEN) -> list[list[int]]:
    """가능한 모든 시퀀스: 시작 토큰 8개 × 첫 증분 2개 = 16개."""
    return [
        rule_sequence(start, first_increment, length, vocab_size)
        for start in range(vocab_size)
        for first_increment in (1, 2)
    ]


def continue_sequence(prefix: Sequence[int], steps: int, vocab_size: int = VOCAB_SIZE) -> list[int]:
    """프리픽스(길이 >= 2) 뒤의 결정적 다음 토큰 steps개를 규칙으로 계산한다."""
    if len(prefix) < 2:
        raise ValueError("prefix는 2개 이상의 토큰이어야 합니다")
    if not isinstance(steps, int) or isinstance(steps, bool) or steps < 1:
        raise ValueError("steps는 1 이상의 정수여야 합니다")
    out = list(prefix)
    # 직전 두 토큰의 차이(증분)가 d면 다음 증분은 3-d이고, 그다음은 다시 d다.
    previous_increment = (out[-1] - out[-2]) % vocab_size
    if previous_increment not in (1, 2):
        raise ValueError(f"prefix의 마지막 증분이 1 또는 2가 아닙니다 ({previous_increment})")
    increment = 3 - previous_increment
    for _ in range(steps):
        out.append((out[-1] + increment) % vocab_size)
        increment = 3 - increment
    return out[len(prefix):]


def grammar_ceiling(grammar: Sequence[Sequence[int]]) -> dict[str, float]:
    """문법 자체의 이론 상한: 프리픽스별 다수결 정확도와 조건부 엔트로피 손실 하한.

    position t는 seq[0..t]를 보고 seq[t+1]을 맞히는 자리다(총 len-1개).
    """
    n_seq = len(grammar)
    n_pos = len(grammar[0]) - 1
    correct = 0
    total = 0
    floor_loss = 0.0
    for position in range(n_pos):
        groups: dict[tuple[int, ...], Counter[int]] = {}
        for seq in grammar:
            prefix = tuple(seq[: position + 1])
            groups.setdefault(prefix, Counter())[seq[position + 1]] += 1
        for counter in groups.values():
            count = sum(counter.values())
            correct += max(counter.values())
            total += count
            for value in counter.values():
                prob = value / count
                floor_loss -= value * math.log(prob)
    return {
        "accuracy_ceiling": correct / total,
        "loss_floor": floor_loss / total,
    }


def evaluate_grammar(model: MiniGPT, grammar: Sequence[Sequence[int]]) -> dict[str, object]:
    """모든 문법 시퀀스에 대해 손실·정확도·프롬프트 조건 완전 일치율을 잰다."""
    losses: list[float] = []
    per_position_correct = [0] * (len(grammar[0]) - 1)
    exact_prompt = 0
    position0_nll: list[float] = []
    for sequence in grammar:
        inputs = sequence[:-1]
        targets = sequence[1:]
        logits = model.forward(inputs)
        loss, _ = cross_entropy_with_logits(logits, targets)
        losses.append(loss)
        predictions = [argmax_row(row) for row in logits]
        correct_flags = [pred == target for pred, target in zip(predictions, targets)]
        for index, flag in enumerate(correct_flags):
            per_position_correct[index] += int(flag)
        # position 1~6이 모두 맞으면 프롬프트 [x0, x1] 뒤 탐욕 생성 6토큰이 정답과 일치한다
        if all(correct_flags[1:]):
            exact_prompt += 1
        probs0 = smp.softmax_with_temperature(logits[0], 1.0)
        position0_nll.append(-math.log(max(probs0[targets[0]], 1e-300)))

    n_seq = len(grammar)
    n_pos = len(grammar[0]) - 1
    total_positions = n_seq * n_pos
    det_correct = sum(per_position_correct[1:])
    det_total = n_seq * (n_pos - 1)
    return {
        "loss": mean(losses),
        "accuracy_all": sum(per_position_correct) / total_positions,
        "accuracy_deterministic": det_correct / det_total,
        "exact_match_prompt": exact_prompt / n_seq,
        "per_position_accuracy": [count / n_seq for count in per_position_correct],
        "position0_nll": mean(position0_nll),
    }


def train_model(
    seed: int,
    steps: int = TRAIN_STEPS,
    batch_size: int = TRAIN_BATCH,
    learning_rate: float = TRAIN_LR,
    eval_every: int = TRAIN_EVAL_EVERY,
    grammar: Sequence[Sequence[int]] | None = None,
) -> tuple[MiniGPT, dict[str, object]]:
    """미니 GPT 하나를 Adam으로 학습하고 기록을 남긴다."""
    if not isinstance(steps, int) or isinstance(steps, bool) or steps < 1:
        raise ValueError("steps는 1 이상의 정수여야 합니다")
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
        raise ValueError("batch_size는 1 이상의 정수여야 합니다")
    if grammar is None:
        grammar = build_grammar()

    model = MiniGPT(
        VOCAB_SIZE, D_MODEL, NUM_HEADS, D_FF, DEPTH, activation=ACTIVATION, seed=seed
    )
    optimizer = Adam(model, learning_rate=learning_rate, beta1=0.9, beta2=0.999, eps=1e-8)
    rng = random.Random(TRAIN_DATA_SEED + seed)

    initial = evaluate_grammar(model, grammar)
    record_steps = [0]
    train_loss_curve = [initial["loss"]]
    eval_loss_curve = [initial["loss"]]
    accuracy_all_curve = [initial["accuracy_all"]]
    accuracy_det_curve = [initial["accuracy_deterministic"]]
    exact_curve = [initial["exact_match_prompt"]]

    window_sum = 0.0
    window_count = 0
    grad_norms: list[float] = []

    for step in range(1, steps + 1):
        accumulators = [_zeros_like(values) for values, _ in model.parameter_pairs()]
        step_loss = 0.0
        for _ in range(batch_size):
            sequence = grammar[rng.randrange(len(grammar))]
            step_loss += model.forward_loss(sequence[:-1], sequence[1:])
            for (_, grads), acc in zip(model.parameter_pairs(), accumulators):
                _add_inplace(acc, grads)
        step_loss /= batch_size
        for (_, grads), acc in zip(model.parameter_pairs(), accumulators):
            _assign_like(grads, acc)
        grad_norms.append(model.gradient_norm())
        optimizer.step()

        window_sum += step_loss
        window_count += 1
        if step % eval_every == 0 or step == steps:
            evaluated = evaluate_grammar(model, grammar)
            record_steps.append(step)
            train_loss_curve.append(window_sum / window_count)
            eval_loss_curve.append(evaluated["loss"])
            accuracy_all_curve.append(evaluated["accuracy_all"])
            accuracy_det_curve.append(evaluated["accuracy_deterministic"])
            exact_curve.append(evaluated["exact_match_prompt"])
            window_sum = 0.0
            window_count = 0

    history: dict[str, object] = {
        "seed": seed,
        "num_parameters": model.num_parameters(),
        "record_steps": record_steps,
        "train_loss": train_loss_curve,
        "eval_loss": eval_loss_curve,
        "eval_accuracy_all": accuracy_all_curve,
        "eval_accuracy_deterministic": accuracy_det_curve,
        "eval_exact_match": exact_curve,
        "initial_grad_norm": grad_norms[0],
        "max_grad_norm": max(grad_norms),
        "final_eval": evaluate_grammar(model, grammar),
    }
    return model, history


def run_training_experiment(
    seeds: Sequence[int] = TRAIN_SEEDS,
    steps: int = TRAIN_STEPS,
    batch_size: int = TRAIN_BATCH,
    learning_rate: float = TRAIN_LR,
) -> tuple[dict[str, object], list[MiniGPT]]:
    grammar = build_grammar()
    ceiling = grammar_ceiling(grammar)
    rows: list[dict[str, object]] = []
    models: list[MiniGPT] = []
    for seed in seeds:
        model, history = train_model(
            seed, steps=steps, batch_size=batch_size, learning_rate=learning_rate, grammar=grammar
        )
        rows.append(history)
        models.append(model)

    record_steps = rows[0]["record_steps"]
    summary: dict[str, object] = {
        "record_steps": record_steps,
        "train_loss_mean": [mean([row["train_loss"][i] for row in rows]) for i in range(len(record_steps))],
        "train_loss_std": [std([row["train_loss"][i] for row in rows]) for i in range(len(record_steps))],
        "eval_loss_mean": [mean([row["eval_loss"][i] for row in rows]) for i in range(len(record_steps))],
        "eval_loss_std": [std([row["eval_loss"][i] for row in rows]) for i in range(len(record_steps))],
        "eval_accuracy_all_mean": [mean([row["eval_accuracy_all"][i] for row in rows]) for i in range(len(record_steps))],
        "eval_accuracy_deterministic_mean": [
            mean([row["eval_accuracy_deterministic"][i] for row in rows]) for i in range(len(record_steps))
        ],
        "eval_exact_match_mean": [mean([row["eval_exact_match"][i] for row in rows]) for i in range(len(record_steps))],
        "final_eval_loss_mean": mean([row["final_eval"]["loss"] for row in rows]),
        "final_eval_loss_std": std([row["final_eval"]["loss"] for row in rows]),
        "final_accuracy_all_mean": mean([row["final_eval"]["accuracy_all"] for row in rows]),
        "final_accuracy_deterministic_mean": mean(
            [row["final_eval"]["accuracy_deterministic"] for row in rows]
        ),
        "final_exact_match_mean": mean([row["final_eval"]["exact_match_prompt"] for row in rows]),
        "final_position0_nll_mean": mean([row["final_eval"]["position0_nll"] for row in rows]),
    }
    experiment: dict[str, object] = {
        "description": "mini GPT next-token prediction training on the alternating-increment mod-8 grammar",
        "problem": {
            "vocab_size": VOCAB_SIZE,
            "seq_len": SEQ_LEN,
            "num_grammar_sequences": len(grammar),
            "d_model": D_MODEL,
            "num_heads": NUM_HEADS,
            "d_ff": D_FF,
            "depth": DEPTH,
            "activation": ACTIVATION,
            "steps": steps,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "seeds": list(seeds),
            "optimizer": "Adam(beta1=0.9, beta2=0.999, eps=1e-8)",
            "rule": "x_{t+1} = (x_t + d_t) mod 8, d_{t+1} = 3 - d_t, d_0 in {1, 2}",
            "baseline_uniform_loss": math.log(VOCAB_SIZE),
            "baseline_uniform_accuracy": 1.0 / VOCAB_SIZE,
            "accuracy_ceiling": ceiling["accuracy_ceiling"],
            "loss_floor": ceiling["loss_floor"],
            "accuracy_ceiling_note": "첫 전이(x0만 보고 x1 예측)는 반반이라 상한이 50%, 나머지 6개 전이는 결정적",
        },
        "rows": rows,
        "summary": summary,
    }
    return experiment, models


def format_training_table(experiment: dict) -> str:
    problem = experiment["problem"]
    lines = [
        f"  어휘 {problem['vocab_size']}, 길이 {problem['seq_len']}, 문법 시퀀스 {problem['num_grammar_sequences']}개, "
        f"d_model {problem['d_model']}, heads {problem['num_heads']}, d_ff {problem['d_ff']}, depth {problem['depth']}",
        f"  기준선(균등) 손실 {problem['baseline_uniform_loss']:.4f} · 정확도 {problem['baseline_uniform_accuracy']:.3f} / "
        f"문법 상한 손실 {problem['loss_floor']:.4f} · 정확도 {problem['accuracy_ceiling']:.4f}",
        f"  {'seed':>4} | {'파라미터':>7} | {'최종 손실':>8} | {'정확도(전체)':>11} | {'정확도(결정적 6전이)':>18} | "
        f"{'프롬프트 완전일치':>16} | {'g1':>5} | {'gmax':>5}",
        "  " + "-" * 104,
    ]
    for row in experiment["rows"]:
        final = row["final_eval"]
        lines.append(
            f"  {row['seed']:>4} | {row['num_parameters']:>7} | {final['loss']:>8.4f} | "
            f"{final['accuracy_all']:>11.4f} | {final['accuracy_deterministic']:>18.4f} | "
            f"{final['exact_match_prompt']:>16.4f} | {row['initial_grad_norm']:>5.1f} | {row['max_grad_norm']:>5.1f}"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# [2] KV Cache 동치성과 비용
# ---------------------------------------------------------------------------
def attention_score_count(depth: int, heads: int, n_q: int, n_k: int | None = None, causal: bool = True) -> int:
    """어텐션 점수(q·k 내적) 계산 횟수.

    causal이면 n_q == n_k인 전체 시퀀스에서 허용 쌍은 n(n+1)/2개다. 캐시 스텝처럼
    n_q=1이고 n_k=n이면 n개(마스크 없이 모든 캐시 키를 본다).
    """
    if n_k is None:
        n_k = n_q
    if causal and n_k == n_q:
        pairs = n_q * (n_q + 1) // 2
    else:
        pairs = n_q * n_k
    return depth * heads * pairs


def run_kv_cache_experiment(
    model: MiniGPT,
    prompt: Sequence[int] = KV_PROMPT,
    new_tokens: int = KV_NEW_TOKENS,
    repeats: int = KV_REPEATS,
) -> dict[str, object]:
    """탐욕 생성으로 캐시 있음/없음의 동치성·스텝별 시간·어텐션 점수 횟수를 잰다."""
    prompt_ids = dec.check_token_ids(prompt, model.vocab_size)
    if not isinstance(new_tokens, int) or isinstance(new_tokens, bool) or new_tokens < 1:
        raise ValueError("new_tokens는 1 이상의 정수여야 합니다")
    if not isinstance(repeats, int) or isinstance(repeats, bool) or repeats < 1:
        raise ValueError("repeats는 1 이상의 정수여야 합니다")

    prompt_len = len(prompt_ids)
    depth = model.depth
    heads = model.num_heads
    d_k = model.d_model // model.num_heads

    cached_runs: list[dict[str, object]] = []
    uncached_runs: list[dict[str, object]] = []
    cached_logits_runs: list[list[list[float]]] = []
    uncached_logits_runs: list[list[list[float]]] = []
    tokens_identical = True

    for _ in range(repeats):
        # --- KV Cache 경로 ---
        cache = KVCache(depth, heads)
        ids = list(prompt_ids)
        step_times: list[float] = []
        scores_per_step: list[int] = []
        tokens: list[int] = []
        logits_history: list[list[float]] = []

        start = time.perf_counter()
        logits: list[float] | None = None
        prefill_scores = 0
        for position, token in enumerate(ids):
            logits = model.forward_step(token, cache)
            prefill_scores += attention_score_count(depth, heads, 1, position + 1, causal=False)
        elapsed = time.perf_counter() - start
        step_times.append(elapsed * 1000.0)
        scores_per_step.append(prefill_scores)
        assert logits is not None
        logits_history.append(logits)
        next_token = argmax_row(logits)
        tokens.append(next_token)
        ids.append(next_token)

        for _step in range(2, new_tokens + 1):
            previous_token = ids[-1]
            start = time.perf_counter()
            logits = model.forward_step(previous_token, cache)
            elapsed = time.perf_counter() - start
            step_times.append(elapsed * 1000.0)
            scores_per_step.append(attention_score_count(depth, heads, 1, len(ids), causal=False))
            logits_history.append(logits)
            next_token = argmax_row(logits)
            tokens.append(next_token)
            ids.append(next_token)

        cached_runs.append(
            {
                "step_times_ms": step_times,
                "scores_per_step": scores_per_step,
                "tokens": tokens,
                "total_time_ms": sum(step_times),
                "total_scores": sum(scores_per_step),
            }
        )
        cached_logits_runs.append(logits_history)

        # --- 매 스텝 전체 재계산 경로 ---
        ids = list(prompt_ids)
        step_times = []
        scores_per_step = []
        tokens = []
        logits_history = []
        for _step in range(1, new_tokens + 1):
            n_before = len(ids)
            start = time.perf_counter()
            logits = model.forward(ids)[-1]
            elapsed = time.perf_counter() - start
            step_times.append(elapsed * 1000.0)
            scores_per_step.append(attention_score_count(depth, heads, n_before, causal=True))
            logits_history.append(logits)
            next_token = argmax_row(logits)
            tokens.append(next_token)
            ids.append(next_token)
        uncached_runs.append(
            {
                "step_times_ms": step_times,
                "scores_per_step": scores_per_step,
                "tokens": tokens,
                "total_time_ms": sum(step_times),
                "total_scores": sum(scores_per_step),
            }
        )
        uncached_logits_runs.append(logits_history)
        if tokens != cached_runs[-1]["tokens"]:
            tokens_identical = False

    max_logit_diff = 0.0
    for cached_logits, uncached_logits in zip(cached_logits_runs[0], uncached_logits_runs[0]):
        for a, b in zip(cached_logits, uncached_logits):
            max_logit_diff = max(max_logit_diff, abs(a - b))

    # 스텝별 중앙값 (반복 회차 중앙값)
    steps_rows: list[dict[str, object]] = []
    cum_cached_values = [0.0] * repeats
    cum_uncached_values = [0.0] * repeats
    cached_scores_cum = 0
    uncached_scores_cum = 0
    for index in range(new_tokens):
        cached_ms = median([run["step_times_ms"][index] for run in cached_runs])
        uncached_ms = median([run["step_times_ms"][index] for run in uncached_runs])
        for repeat_index in range(repeats):
            cum_cached_values[repeat_index] += cached_runs[repeat_index]["step_times_ms"][index]
            cum_uncached_values[repeat_index] += uncached_runs[repeat_index]["step_times_ms"][index]
        cached_scores = cached_runs[0]["scores_per_step"][index]
        uncached_scores = uncached_runs[0]["scores_per_step"][index]
        cached_scores_cum += cached_scores
        uncached_scores_cum += uncached_scores
        seq_len_after = prompt_len + index + 1
        steps_rows.append(
            {
                "step": index + 1,
                "seq_len": seq_len_after,
                "cached_step_ms": cached_ms,
                "uncached_step_ms": uncached_ms,
                "cached_cumulative_ms": median(cum_cached_values),
                "uncached_cumulative_ms": median(cum_uncached_values),
                "cached_attention_scores_step": cached_scores,
                "uncached_attention_scores_step": uncached_scores,
                "cached_attention_scores_cum": cached_scores_cum,
                "uncached_attention_scores_cum": uncached_scores_cum,
                # 다음 토큰을 예측하는 데 들어 있는 캐시 길이 = 지금까지 처리한 토큰 수
                "kv_cache_scalars": depth * 2 * heads * d_k * (prompt_len + index),
            }
        )

    total_cached_ms = median([run["total_time_ms"] for run in cached_runs])
    total_uncached_ms = median([run["total_time_ms"] for run in uncached_runs])
    total_cached_scores = cached_runs[0]["total_scores"]
    total_uncached_scores = uncached_runs[0]["total_scores"]

    return {
        "description": "KV cache incremental decoding vs full prefix recomputation: equivalence, wall time, attention score counts",
        "problem": {
            "prompt_ids": prompt_ids,
            "prompt_len": prompt_len,
            "new_tokens": new_tokens,
            "repeats": repeats,
            "depth": depth,
            "num_heads": heads,
            "d_k": d_k,
            "d_model": model.d_model,
            "timing_note": "스텝 1은 캐시 경로에서 프롬프트 프리필(P번의 forward_step), 재계산 경로에서 length P 전체 forward. "
            "스텝 s는 각 경로에서 다음 토큰 logits을 얻는 벽시계 시간(ms, repeats회 중앙값).",
            "attention_score_note": "층 × 헤드 × 허용 (질의, 키) 쌍. 전체 재계산은 n(n+1)/2, 캐시 스텝은 n개.",
        },
        "steps": steps_rows,
        "summary": {
            "tokens_identical": tokens_identical,
            "max_logits_abs_diff": max_logit_diff,
            "total_time_cached_ms": total_cached_ms,
            "total_time_uncached_ms": total_uncached_ms,
            "time_speedup": total_uncached_ms / total_cached_ms if total_cached_ms > 0 else None,
            "total_attention_scores_cached": total_cached_scores,
            "total_attention_scores_uncached": total_uncached_scores,
            "attention_score_ratio": total_uncached_scores / total_cached_scores if total_cached_scores > 0 else None,
            "kv_cache_scalars_final": depth * 2 * heads * d_k * (prompt_len + new_tokens - 1),
            "generated_tokens": cached_runs[0]["tokens"],
            "final_step_time_ratio": (
                steps_rows[-1]["uncached_step_ms"] / steps_rows[-1]["cached_step_ms"]
                if steps_rows[-1]["cached_step_ms"] > 0
                else None
            ),
        },
    }


def format_kv_cache_table(experiment: dict) -> str:
    problem = experiment["problem"]
    summary = experiment["summary"]
    lines = [
        f"  프롬프트 {problem['prompt_ids']} ({problem['prompt_len']}토큰) 뒤 {problem['new_tokens']}토큰 탐욕 생성, "
        f"반복 {problem['repeats']}회 중앙값",
        f"  토큰 일치: {summary['tokens_identical']} · logits 최대 차이 {summary['max_logits_abs_diff']:.2e}",
        f"  {'step':>4} | {'길이':>4} | {'캐시 ms':>8} | {'재계산 ms':>9} | {'캐시 누적 ms':>11} | "
        f"{'재계산 누적 ms':>12} | {'캐시 점수':>9} | {'재계산 점수':>10}",
        "  " + "-" * 84,
    ]
    for row in experiment["steps"]:
        if row["step"] in (1, 2, 4, 8, 16, 24, 32) or row["step"] == problem["new_tokens"]:
            lines.append(
                f"  {row['step']:>4} | {row['seq_len']:>4} | {row['cached_step_ms']:>8.3f} | "
                f"{row['uncached_step_ms']:>9.3f} | {row['cached_cumulative_ms']:>11.2f} | "
                f"{row['uncached_cumulative_ms']:>12.2f} | {row['cached_attention_scores_cum']:>9} | "
                f"{row['uncached_attention_scores_cum']:>10}"
            )
    lines.append(
        f"  합계: 캐시 {summary['total_time_cached_ms']:.2f} ms vs 재계산 {summary['total_time_uncached_ms']:.2f} ms "
        f"(속도비 {summary['time_speedup']:.1f}×) · 어텐션 점수 {summary['total_attention_scores_cached']:,} vs "
        f"{summary['total_attention_scores_uncached']:,} ({summary['attention_score_ratio']:.1f}×)"
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# [3] 디코딩 샘플링
# ---------------------------------------------------------------------------
def analyze_logits(logits: Sequence[float]) -> dict[str, object]:
    """고정 logits 하나에 대해 temperature·top-k·top-p 곡선을 계산한다."""
    base = smp.softmax_with_temperature(logits, 1.0)

    temperature_curve: list[dict[str, object]] = []
    for temperature in TEMPERATURE_GRID:
        probs = smp.softmax_with_temperature(logits, temperature)
        ent = smp.entropy(probs)
        temperature_curve.append(
            {
                "temperature": temperature,
                "probs": probs,
                "entropy": ent,
                "perplexity": math.exp(ent),
                "max_prob": max(probs),
                "argmax": smp.greedy_token(logits),
                "argmax_prob": probs[smp.greedy_token(logits)],
            }
        )

    top_k_curve: list[dict[str, object]] = []
    for k in TOP_K_GRID:
        probs = smp.process_logits(logits, temperature=1.0, top_k=k)
        counts = smp.kept_counts(logits, temperature=1.0, top_k=k)
        ent = smp.entropy(probs)
        top_k_curve.append(
            {
                "k": k,
                "kept_tokens": counts["kept_by_k"],
                "kept_mass_of_base": counts["kept_mass_of_base"],
                "entropy": ent,
                "max_prob": max(probs),
            }
        )

    top_p_curve: list[dict[str, object]] = []
    for p in TOP_P_GRID:
        probs = smp.process_logits(logits, temperature=1.0, top_p=p)
        counts = smp.kept_counts(logits, temperature=1.0, top_p=p)
        ent = smp.entropy(probs)
        top_p_curve.append(
            {
                "p": p,
                "kept_tokens": counts["kept_by_p"],
                "kept_mass_of_base": counts["kept_mass_of_base"],
                "entropy": ent,
                "max_prob": max(probs),
            }
        )

    return {
        "logits": list(logits),
        "base_probs": base,
        "base_entropy": smp.entropy(base),
        "base_perplexity": math.exp(smp.entropy(base)),
        "base_argmax": smp.greedy_token(logits),
        "temperature_curve": temperature_curve,
        "top_k_curve": top_k_curve,
        "top_p_curve": top_p_curve,
    }


def sample_sequences(
    model: MiniGPT,
    prompt: Sequence[int],
    true_continuation: Sequence[int],
    strategy: dict[str, object],
    num_samples: int = MC_SAMPLES,
    seed: int = MC_SEED,
) -> dict[str, object]:
    """한 전략으로 num_samples개 시퀀스를 KV Cache로 생성해 지표를 모은다."""
    prompt_ids = dec.check_token_ids(prompt, model.vocab_size)
    steps = len(true_continuation)
    rng = random.Random(seed)
    name = str(strategy["name"])
    is_greedy = name == "greedy"

    all_sequences: list[tuple[int, ...]] = []
    correct_tokens = 0
    exact = 0
    nll_total = 0.0
    kept_total = 0
    for _ in range(num_samples):
        cache = KVCache(model.depth, model.num_heads)
        logits: list[float] = []
        for token in prompt_ids:
            logits = model.forward_step(token, cache)
        generated: list[int] = []
        for step_index in range(steps):
            base_probs = smp.softmax_with_temperature(logits, 1.0)
            if is_greedy:
                next_token = smp.greedy_token(logits)
                kept = 1
            else:
                probs = smp.process_logits(
                    logits,
                    temperature=float(strategy["temperature"]),
                    top_k=strategy["top_k"],  # type: ignore[arg-type]
                    top_p=strategy["top_p"],  # type: ignore[arg-type]
                )
                next_token = smp.sample_from_probs(probs, rng)
                kept = sum(1 for value in probs if value > 0.0)
            nll_total += -math.log(max(base_probs[next_token], 1e-300))
            kept_total += kept
            generated.append(next_token)
            if step_index < steps - 1:
                logits = model.forward_step(next_token, cache)
        all_sequences.append(tuple(generated))
        correct_tokens += sum(1 for a, b in zip(generated, true_continuation) if a == b)
        if tuple(generated) == tuple(true_continuation):
            exact += 1

    total_tokens = num_samples * steps
    unique_sequences = len(set(all_sequences))
    mean_nll = nll_total / total_tokens
    return {
        "name": name,
        "label": strategy["label"],
        "temperature": strategy["temperature"],
        "top_k": strategy["top_k"],
        "top_p": strategy["top_p"],
        "num_samples": num_samples,
        "steps": steps,
        "rule_accuracy": correct_tokens / total_tokens,
        "exact_match_rate": exact / num_samples,
        "unique_sequences": unique_sequences,
        "unique_sequences_ratio": unique_sequences / num_samples,
        "mean_base_nll": mean_nll,
        "base_perplexity": math.exp(mean_nll),
        "mean_kept_tokens": kept_total / total_tokens,
        "example_completion": list(all_sequences[0]),
    }


def run_sampling_experiment(model: MiniGPT) -> dict[str, object]:
    # 학습한 모델의 실제 logits: 프롬프트 [0, 1] 뒤 다음 토큰(정답 3) 예측
    prompt_ids = list(MC_PROMPT)
    trained_logits = model.forward(prompt_ids)[-1]

    # 초기화 시점 모델의 logits (비교용 — 학습 전 분포는 넓다)
    initial_model = MiniGPT(VOCAB_SIZE, D_MODEL, NUM_HEADS, D_FF, DEPTH, activation=ACTIVATION, seed=0)
    initial_logits = initial_model.forward(prompt_ids)[-1]

    distribution_analysis = [
        {"source": "synthetic", "label": "고정 logits (설명용)", **analyze_logits(SYNTHETIC_LOGITS)},
        {"source": "trained_model", "label": "학습한 모델 (프롬프트 [0, 1] 뒤)", **analyze_logits(trained_logits)},
        {"source": "initial_model", "label": "초기화 모델 (프롬프트 [0, 1] 뒤)", **analyze_logits(initial_logits)},
    ]

    true_continuation = continue_sequence(prompt_ids, MC_NEW_TOKENS)
    strategies: list[dict[str, object]] = []
    for index, strategy in enumerate(MC_STRATEGIES):
        strategies.append(
            sample_sequences(
                model,
                prompt_ids,
                true_continuation,
                strategy,
                num_samples=MC_SAMPLES,
                seed=MC_SEED + index,
            )
        )

    return {
        "description": "temperature / top-k / top-p sampling: distribution mechanics and Monte Carlo generation outcomes",
        "problem": {
            "prompt_ids": prompt_ids,
            "true_continuation": true_continuation,
            "new_tokens": MC_NEW_TOKENS,
            "num_samples": MC_SAMPLES,
            "temperature_grid": list(TEMPERATURE_GRID),
            "top_k_grid": list(TOP_K_GRID),
            "top_p_grid": list(TOP_P_GRID),
            "synthetic_logits": list(SYNTHETIC_LOGITS),
            "nll_note": "mean_base_nll은 각 샘플 토큰을 모델의 T=1 기본 분포로 평가한 NLL(전략별 필터 이전)",
        },
        "distribution_analysis": distribution_analysis,
        "strategies": strategies,
    }


def format_sampling_table(sampling: dict) -> str:
    lines = ["  [분포 분석 — temperature 곡선]"]
    for analysis in sampling["distribution_analysis"]:
        lines.append(f"  * {analysis['label']} ({analysis['source']}): 기본 엔트로피 {analysis['base_entropy']:.4f}, "
                     f"argmax {analysis['base_argmax']}")
        parts = []
        for row in analysis["temperature_curve"]:
            if row["temperature"] in (0.1, 0.3, 0.5, 1.0, 1.5, 2.0):
                parts.append(f"T={row['temperature']}: H={row['entropy']:.3f}, p_max={row['max_prob']:.3f}")
        lines.append("    " + " | ".join(parts))
    lines.append("  [분포 분석 — top-k / top-p (T=1)]")
    synthetic = sampling["distribution_analysis"][0]
    lines.append(
        "    top-k: " + ", ".join(f"k={r['k']}→{r['kept_tokens']}개(질량 {r['kept_mass_of_base']:.3f})"
                                 for r in synthetic["top_k_curve"])
    )
    lines.append(
        "    top-p: " + ", ".join(f"p={r['p']}→{r['kept_tokens']}개(질량 {r['kept_mass_of_base']:.3f})"
                                 for r in synthetic["top_p_curve"])
    )
    lines.append("  [몬테카를로 생성 — 프롬프트 [0, 1] 뒤 6토큰, 200샘플]")
    lines.append(
        f"  {'전략':<14} | {'규칙 정확도':>9} | {'완전 일치':>8} | {'고유 시퀀스':>10} | "
        f"{'기본 NLL':>8} | {'PPL':>7} | {'남은 토큰':>8}"
    )
    lines.append("  " + "-" * 78)
    for row in sampling["strategies"]:
        lines.append(
            f"  {row['label']:<14} | {row['rule_accuracy']:>9.3f} | {row['exact_match_rate']:>8.3f} | "
            f"{row['unique_sequences']:>4}/{row['num_samples']:<5} | {row['mean_base_nll']:>8.4f} | "
            f"{row['base_perplexity']:>7.3f} | {row['mean_kept_tokens']:>8.2f}"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 저장
# ---------------------------------------------------------------------------
def _round(value: float, sig: int = 6) -> float | None:
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    if value == 0.0:
        return 0.0
    exponent = math.floor(math.log10(abs(value)))
    decimals = max(sig - 1 - exponent, 0)
    return round(value, min(decimals, 15))


def _clean(obj: object) -> object:
    if isinstance(obj, dict):
        return {key: _clean(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [_clean(value) for value in obj]
    if isinstance(obj, (str, bool)):
        return obj
    if isinstance(obj, int):
        return obj
    if isinstance(obj, float):
        return _round(obj)
    return obj


def save_results(
    training_experiment: dict,
    kv_cache_experiment: dict,
    sampling_experiment: dict,
    path: str = RESULT_PATH,
) -> str:
    payload = {
        "day": 7,
        "date": "2026-12-20",
        "model_config": {
            "vocab_size": VOCAB_SIZE,
            "d_model": D_MODEL,
            "num_heads": NUM_HEADS,
            "d_ff": D_FF,
            "depth": DEPTH,
            "activation": ACTIVATION,
            "norm": "pre",
            "causal": True,
        },
        "training_experiment": training_experiment,
        "kvcache_experiment": kv_cache_experiment,
        "sampling_experiment": sampling_experiment,
    }
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(_clean(payload), fh, ensure_ascii=False, indent=2)
    return path


def main() -> None:
    print("[1] 미니 GPT 학습 — 교대 증분 mod 8 문법 (next-token prediction)")
    print(f"    시드 {list(TRAIN_SEEDS)}, {TRAIN_STEPS}스텝, 배치 {TRAIN_BATCH}, lr {TRAIN_LR}")
    print()
    training_experiment, models = run_training_experiment()
    print(format_training_table(training_experiment))
    print()

    print("[2] KV Cache vs 전체 재계산 — 동치성, 스텝별 시간, 어텐션 점수 횟수")
    print()
    kv_cache_experiment = run_kv_cache_experiment(models[0])
    print(format_kv_cache_table(kv_cache_experiment))
    print()

    print("[3] 디코딩 샘플링 — Temperature / Top-k / Top-p")
    print()
    sampling_experiment = run_sampling_experiment(models[0])
    print(format_sampling_table(sampling_experiment))
    print()

    path = save_results(training_experiment, kv_cache_experiment, sampling_experiment)
    print(f"결과 저장: {os.path.relpath(path, os.getcwd())}")


if __name__ == "__main__":
    main()
