"""Day 13 실험 - PagedAttention: 블록 KV Cache 메모리, 접두사 공유, 어텐션 등가성, continuous batching.

실험은 네 부분이다.

[1] 블록 페이징 vs 연속 예약 메모리 (paged_memory)
    요청 256개(출력 길이 로그정규, 중앙값 200, σ 0.85, [16, 1024]). 모든 요청이 동시에 살아 있다고 보고
      - Naive: 요청마다 최대 길이 1024슬롯을 통째로 예약(연속 배치) → 낭비율 고정
      - Paged: 블록 크기 B ∈ {1..512}로 쪼개 실제 구현한 BlockAllocator에 전부 올려 사용 블록 수를 잰다
    블록 크기에 따른 내부 단편화(마지막 블록의 빈 슬롯)와 풀 사용량을 비교한다.

[2] 블록 공유와 Copy-on-Write 접두사 (prefix_sharing)
    (a) 같은 시스템 프롬프트(P토큰)를 N개 요청이 공유: 공유 없이 각자 저장 vs 루트 시퀀스를 fork해
        블록을 공유. P·N 격자에서 절약한 블록 수를 실제 allocator로 잰다.
    (b) 한 프롬프트에서 k갈래로 갈라지는 병렬 샘플링: 블록 경계에 안 맞는 프롬프트 길이(P=130, B=16)에서
        fork 후 양쪽이 이어 쓰면 경계 부분 블록만 COW 복사된다. 독립 저장 대비 블록 수, COW 복사 횟수·
        복사한 토큰 수를 잰다.

[3] Paged 어텐션의 등가성 (attention)
    (a) 무작위 K/V에서 블록 크기 × 길이 격자 전체에 대해 paged 어텐션 = dense 어텐션 최대 오차.
        마지막 블록의 남는 슬롯에 1e6 같은 큰 값을 심어도(poison) 무시되는지 확인.
    (b) Day 07 MiniGPT(무작위 초기화)를 dense KVCache로 탐욕 디코딩한 logits와 paged cache로 돌린 logits 비교.
    (c) 프롬프트를 한 번만 prefill하고 fork한 두 갈래가 서로 다른 토큰으로 이어 갈 때 COW가 실제 K/V에서도
        dense 독립 실행과 같은 logits을 내는지 확인.

[4] Continuous batching vs static batching 서빙 시뮬레이션 (batching)
    (a) 오프라인(모든 요청 동시 도착): max_batch 격자에서 총 스텝, 스텝당 토큰, 슬롯 점유율, 지연 시간 비교.
    (b) 온라인(포아송 도착, 부하 ρ=0.8, max_batch=32): 같은 부하에서 완료 곡선·지연 시간 비교.

실행:
    python3 day13/experiment.py
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from typing import Sequence

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:  # 스크립트로 단독 실행될 때 day07/day13을 찾기 위해
    sys.path.insert(0, _ROOT)

from day07.decoder import KVCache, MiniGPT  # noqa: E402

try:  # 패키지로 import 될 때
    from . import paged as pg
    from . import scheduler as sc
except ImportError:  # 폴더 안에서 단독 실행될 때
    import paged as pg  # type: ignore[no-redef]
    import scheduler as sc  # type: ignore[no-redef]

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULT_DIR = os.path.join(BASE_DIR, "results")
RESULT_PATH = os.path.join(RESULT_DIR, "day13_results.json")

# ---------------------------------------------------------------------------
# 실험 설정
# ---------------------------------------------------------------------------
# [1] 메모리
MEM_N_REQUESTS = 256
MEM_MEDIAN = 200.0
MEM_SIGMA = 0.85
MEM_LOW = 16
MEM_HIGH = 1024
MEM_MAX_LEN = 1024
MEM_SEED = 2026
MEM_BLOCK_SIZES = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)

# [2] 접두사 공유
PREFIX_BLOCK_SIZE = 16
PREFIX_N_LIST = (1, 4, 16, 64, 256)
PREFIX_LENGTHS = (0, 128, 512, 1024, 2048)
PREFIX_SUFFIX = 64

COW_BLOCK_SIZE = 16
COW_PROMPT_LEN = 130
COW_GEN_LEN = 48
COW_BRANCH_LIST = (1, 2, 4, 8)

# [3] 어텐션
ATTN_HEAD_DIM = 8
ATTN_BLOCK_SIZES = (1, 2, 4, 8, 16, 32, 64)
ATTN_LENGTHS = tuple(range(1, 33))
ATTN_SEED = 2026
ATTN_POISON = 1e6
MINIGPT_CFG = {"vocab_size": 8, "d_model": 8, "num_heads": 2, "d_ff": 16, "depth": 2, "seed": 2026}
MINIGPT_BLOCK_SIZES = (1, 2, 4, 8, 16)
MINIGPT_STEPS = 10
MINIGPT_PROMPT_LENGTHS = (1, 2, 3, 5, 8)
MINIGPT_PROMPT_SEED = 7
FORK_BLOCK_SIZES = (2, 4, 8, 16)

# [4] 배칭
BATCH_N_OFFLINE = 128
BATCH_POLICIES = ("static", "continuous")
BATCH_MAX_BATCHES = (1, 2, 4, 8, 16, 32, 64, 128)
OFFLINE_MEDIAN = 200.0
OFFLINE_SIGMA = 0.9
OFFLINE_LOW = 8
OFFLINE_HIGH = 1024
OFFLINE_SEED = 2026
FOCUS_BATCH = 16
ONLINE_MAX_BATCH = 32
ONLINE_HORIZON = 3000
ONLINE_LOAD = 0.8
ONLINE_ARRIVAL_SEED = 99
ONLINE_LENGTH_SEED = 4242
ONLINE_CURVE_STRIDE = 50


# ---------------------------------------------------------------------------
# 도우미
# ---------------------------------------------------------------------------
def mean(values: Sequence[float]) -> float:
    values = list(values)
    if not values:
        raise ValueError("빈 목록의 평균은 구할 수 없습니다")
    return sum(values) / len(values)


def median(values: Sequence[float]) -> float:
    values = sorted(values)
    if not values:
        raise ValueError("빈 목록의 중앙값은 구할 수 없습니다")
    return sc.percentile(values, 0.5)


def _round(value: float, sig: int = 6) -> float:
    if value == 0:
        return 0.0
    if math.isnan(value) or math.isinf(value):
        return float(value)
    return float(f"{value:.{sig}g}")


def _clean(obj: object) -> object:
    if isinstance(obj, dict):
        return {str(key): _clean(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(value) for value in obj]
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return obj
    if isinstance(obj, int):
        return obj
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        if obj == 0.0:
            return 0.0
        return _round(obj)
    return obj


def save_results(data: dict, path: str = RESULT_PATH) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(_clean(data), handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    return path


def load_results(path: str = RESULT_PATH) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


# ---------------------------------------------------------------------------
# [1] 메모리: 연속 예약 vs 블록 페이징
# ---------------------------------------------------------------------------
def _paged_pool_slots(lengths: Sequence[int], block_size: int, pool_slots: int) -> dict[str, object]:
    """고정 물리 풀(pool_slots 슬롯)에 모든 요청의 토큰을 실제 allocator로 올려 본다."""
    if pool_slots % block_size != 0:
        raise ValueError("pool_slots가 block_size로 나누어떨어져야 합니다")
    cache = pg.PagedKVCache(1, 1, 1, block_size, pool_slots // block_size)
    for length in lengths:
        seq = cache.new_sequence()
        for _ in range(length):
            seq.append_slot()
    used_blocks = cache.allocator.used_blocks
    total_tokens = sum(lengths)
    allocated_slots = used_blocks * block_size
    formula_blocks = sum(pg.blocks_needed(length, block_size) for length in lengths)
    if formula_blocks != used_blocks:
        raise AssertionError(f"할당 블록 수가 공식과 다릅니다 ({used_blocks} != {formula_blocks})")
    return {
        "block_size": block_size,
        "used_blocks": used_blocks,
        "allocated_slots": allocated_slots,
        "internal_fragmentation_slots": allocated_slots - total_tokens,
        "utilization": total_tokens / allocated_slots,
        "waste_fraction": 1.0 - total_tokens / allocated_slots,
        "pool_fraction": allocated_slots / pool_slots,
        "mean_blocks_per_request": used_blocks / len(lengths),
        "block_table_entries_total": used_blocks,
    }


def paged_memory_experiment(
    n_requests: int = MEM_N_REQUESTS,
    median: float = MEM_MEDIAN,
    sigma: float = MEM_SIGMA,
    low: int = MEM_LOW,
    high: int = MEM_HIGH,
    max_len: int = MEM_MAX_LEN,
    block_sizes: Sequence[int] = MEM_BLOCK_SIZES,
    seed: int = MEM_SEED,
) -> dict[str, object]:
    lengths = sc.lognormal_lengths(n_requests, seed, median=median, sigma=sigma, low=low, high=high)
    total_tokens = sum(lengths)
    pool_slots = n_requests * max_len  # Naive(최대 길이 예약)가 요구하는 슬롯 = 고정 물리 풀 크기
    p95_len = int(math.ceil(sc.percentile(lengths, 0.95)))

    naive_max = {
        "reservation_slots_per_request": max_len,
        "reservation_total": "max_len (고정 예약)",
        "allocated_slots": pool_slots,
        "utilization": total_tokens / pool_slots,
        "waste_fraction": 1.0 - total_tokens / pool_slots,
    }
    naive_p95_slots = n_requests * p95_len
    naive_p95 = {
        "reservation_slots_per_request": p95_len,
        "allocated_slots": naive_p95_slots,
        "utilization": total_tokens / naive_p95_slots,
        "waste_fraction": 1.0 - total_tokens / naive_p95_slots,
    }

    paged_results = [_paged_pool_slots(lengths, block_size, pool_slots) for block_size in block_sizes]

    return {
        "config": {
            "n_requests": n_requests,
            "median": median,
            "sigma": sigma,
            "low": low,
            "high": high,
            "max_len": max_len,
            "seed": seed,
            "block_sizes": list(block_sizes),
        },
        "workload": {
            "total_tokens": total_tokens,
            "mean_length": mean(lengths),
            "median_length": median_length(lengths),
            "p95_length": p95_len,
            "max_length": max(lengths),
            "min_length": min(lengths),
            "pool_slots": pool_slots,
            "sample_lengths": list(lengths[:10]),
        },
        "naive": {"max_len": naive_max, "p95": naive_p95},
        "paged": paged_results,
    }


def median_length(lengths: Sequence[int]) -> float:
    return sc.percentile(list(lengths), 0.5)


# ---------------------------------------------------------------------------
# [2] 접두사 공유 + copy-on-write
# ---------------------------------------------------------------------------
def _separate_blocks(n: int, prefix: int, suffix: int, block_size: int) -> tuple[int, int]:
    """공유 없이 N개 시퀀스가 각자 (prefix+suffix) 토큰을 저장. (사용 블록, 풀 블록) 반환."""
    pool_blocks = n * pg.blocks_needed(prefix + suffix, block_size)
    cache = pg.PagedKVCache(1, 1, 1, block_size, pool_blocks)
    for _ in range(n):
        seq = cache.new_sequence()
        for _ in range(prefix + suffix):
            seq.append_slot()
    return cache.allocator.used_blocks, pool_blocks


def _shared_prefix_blocks(n: int, prefix: int, suffix: int, block_size: int) -> tuple[int, int]:
    """루트 시퀀스로 접두사 P를 한 번만 저장하고 fork한 N갈래가 꼬리 S를 이어 쓴다."""
    pool_blocks = n * pg.blocks_needed(prefix + suffix, block_size)
    cache = pg.PagedKVCache(1, 1, 1, block_size, pool_blocks)
    root = cache.new_sequence()
    for _ in range(prefix):
        root.append_slot()
    branches = [root] + [root.fork() for _ in range(n - 1)]
    for seq in branches:
        for _ in range(suffix):
            seq.append_slot()
    return cache.allocator.used_blocks, pool_blocks


def _cow_branches(k: int, prompt_len: int, gen_len: int, block_size: int) -> dict[str, object]:
    total = prompt_len + gen_len
    independent_blocks, pool_blocks = _separate_blocks(k, prompt_len, gen_len, block_size)
    cache = pg.PagedKVCache(1, 1, 1, block_size, pool_blocks)
    root = cache.new_sequence()
    for _ in range(prompt_len):
        root.append_slot()
    branches = [root] + [root.fork() for _ in range(k - 1)]
    for seq in branches:
        for _ in range(gen_len):
            seq.append_slot()
    used_blocks = cache.allocator.used_blocks
    full_shared = prompt_len // block_size
    per_branch_blocks = pg.blocks_needed(total, block_size) - full_shared
    theoretical_min = full_shared + k * per_branch_blocks
    return {
        "branches": k,
        "independent_blocks": independent_blocks,
        "fork_cow_blocks": used_blocks,
        "shared_full_prefix_blocks": full_shared,
        "theoretical_min_blocks": theoretical_min,
        "matches_theoretical_min": used_blocks == theoretical_min,
        "saved_blocks": independent_blocks - used_blocks,
        "saving_fraction": 1.0 - used_blocks / independent_blocks,
        "cow_copies_total": sum(seq.cow_copies for seq in branches),
        "tokens_copied_total": sum(seq.tokens_copied for seq in branches),
        "partial_offset": prompt_len % block_size,
        "shared_full_block_refcount": (
            cache.allocator.ref_count[branches[0].blocks[0]] if full_shared > 0 else 0
        ),
    }


def prefix_sharing_experiment(
    block_size: int = PREFIX_BLOCK_SIZE,
    n_list: Sequence[int] = PREFIX_N_LIST,
    prefix_lengths: Sequence[int] = PREFIX_LENGTHS,
    suffix: int = PREFIX_SUFFIX,
    cow_prompt_len: int = COW_PROMPT_LEN,
    cow_gen_len: int = COW_GEN_LEN,
    cow_branches: Sequence[int] = COW_BRANCH_LIST,
) -> dict[str, object]:
    sharing: list[dict[str, object]] = []
    for n in n_list:
        for prefix in prefix_lengths:
            without_blocks, pool_blocks = _separate_blocks(n, prefix, suffix, block_size)
            with_blocks, _ = _shared_prefix_blocks(n, prefix, suffix, block_size)
            sharing.append(
                {
                    "n_requests": n,
                    "prefix_tokens": prefix,
                    "suffix_tokens": suffix,
                    "block_size": block_size,
                    "without_sharing_blocks": without_blocks,
                    "with_sharing_blocks": with_blocks,
                    "saved_blocks": without_blocks - with_blocks,
                    "saving_fraction": 1.0 - with_blocks / without_blocks,
                    "without_sharing_slots": without_blocks * block_size,
                    "with_sharing_slots": with_blocks * block_size,
                    "pool_blocks": pool_blocks,
                    "shared_prefix_blocks": pg.blocks_needed(prefix, block_size),
                }
            )
    cow = [_cow_branches(k, cow_prompt_len, cow_gen_len, block_size) for k in cow_branches]
    return {
        "config": {
            "block_size": block_size,
            "n_list": list(n_list),
            "prefix_lengths": list(prefix_lengths),
            "suffix": suffix,
            "cow_prompt_len": cow_prompt_len,
            "cow_gen_len": cow_gen_len,
            "cow_branches": list(cow_branches),
        },
        "sharing": sharing,
        "cow": cow,
    }


# ---------------------------------------------------------------------------
# [3] Paged 어텐션 등가성
# ---------------------------------------------------------------------------
def random_attention_check(
    head_dim: int = ATTN_HEAD_DIM,
    block_sizes: Sequence[int] = ATTN_BLOCK_SIZES,
    lengths: Sequence[int] = ATTN_LENGTHS,
    seed: int = ATTN_SEED,
    poison: float = ATTN_POISON,
) -> dict[str, object]:
    rng = random.Random(seed)
    cases = 0
    max_error = 0.0
    worst: dict[str, object] | None = None
    poisoned_cases = 0
    exact_cases = 0
    for block_size in block_sizes:
        for length in lengths:
            blocks = pg.blocks_needed(length, block_size) + 2
            cache = pg.PagedKVCache(1, 1, head_dim, block_size, blocks)
            seq = cache.new_sequence()
            keys: list[list[float]] = []
            values: list[list[float]] = []
            for _ in range(length):
                block, offset = seq.append_slot()
                k = [rng.gauss(0.0, 1.0) for _ in range(head_dim)]
                v = [rng.gauss(0.0, 1.0) for _ in range(head_dim)]
                cache.write(block, offset, 0, 0, k, v)
                keys.append(k)
                values.append(v)
            # 마지막 블록의 남는 슬롯을 큰 값으로 오염시킨다 — Paged 어텐션은 읽으면 안 된다.
            remainder = length % block_size
            if remainder != 0:
                last_block = seq.blocks[-1]
                for offset in range(remainder, block_size):
                    cache.write(last_block, offset, 0, 0, [poison] * head_dim, [-poison] * head_dim)
                poisoned_cases += 1
            query = [rng.gauss(0.0, 1.0) for _ in range(head_dim)]
            got = cache.attention(seq, 0, 0, query)
            expected = pg.dense_attention(query, keys, values)
            error = max(abs(a - b) for a, b in zip(got, expected)) if got else 0.0
            cases += 1
            if error == 0.0:
                exact_cases += 1
            if error > max_error:
                max_error = error
                worst = {"block_size": block_size, "length": length, "error": error}
    return {
        "cases": cases,
        "poisoned_cases": poisoned_cases,
        "exact_equality_cases": exact_cases,
        "max_abs_error": max_error,
        "worst_case": worst,
    }


def _minigpt_model(cfg: dict = MINIGPT_CFG) -> MiniGPT:
    return MiniGPT(**cfg)


def minigpt_equivalence_experiment(
    cfg: dict = MINIGPT_CFG,
    block_sizes: Sequence[int] = MINIGPT_BLOCK_SIZES,
    steps: int = MINIGPT_STEPS,
    prompt_lengths: Sequence[int] = MINIGPT_PROMPT_LENGTHS,
    prompt_seed: int = MINIGPT_PROMPT_SEED,
) -> dict[str, object]:
    model = _minigpt_model(cfg)
    rng = random.Random(prompt_seed)
    prompts = [[rng.randrange(model.vocab_size) for _ in range(length)] for length in prompt_lengths]
    dense_runs = [pg.dense_decode_greedy(model, prompt, steps) for prompt in prompts]

    max_logit_error = 0.0
    mismatches = 0
    comparisons = 0
    sample_generations: list[dict[str, object]] = []
    for block_size in block_sizes:
        for prompt, (dense_logits, dense_tokens) in zip(prompts, dense_runs):
            max_len = len(prompt) + steps + 1
            num_blocks = pg.blocks_needed(max_len, block_size) + 4
            cache = pg.PagedKVCache(model.depth, model.num_heads, model.d_model // model.num_heads, block_size, num_blocks)
            paged_logits, paged_tokens, seq = pg.paged_decode_greedy(model, prompt, steps, cache)
            if len(paged_logits) != len(dense_logits):
                raise AssertionError("logits 길이가 다릅니다")
            for row_p, row_d in zip(paged_logits, dense_logits):
                error = max(abs(a - b) for a, b in zip(row_p, row_d))
                max_logit_error = max(max_logit_error, error)
                comparisons += 1
            if paged_tokens != dense_tokens:
                mismatches += 1
            if block_size == block_sizes[0]:
                sample_generations.append(
                    {
                        "prompt": prompt,
                        "dense_tokens": dense_tokens,
                        "paged_tokens": paged_tokens,
                    }
                )
    return {
        "model": {"num_parameters": model.num_parameters(), **cfg},
        "prompt_lengths": list(prompt_lengths),
        "steps": steps,
        "block_sizes": list(block_sizes),
        "logit_comparisons": comparisons,
        "max_logit_abs_error": max_logit_error,
        "token_sequence_mismatches": mismatches,
        "sample_generations": sample_generations,
    }


def _dense_last_logits(model: MiniGPT, tokens: Sequence[int]) -> list[float]:
    cache = KVCache(model.depth, model.num_heads)
    logits: list[float] = []
    for token in tokens:
        logits = model.forward_step(token, cache)
    return logits


def prefix_fork_equivalence_experiment(
    cfg: dict = MINIGPT_CFG,
    block_sizes: Sequence[int] = FORK_BLOCK_SIZES,
    prompt_length: int = 5,
    prompt_seed: int = 11,
    steps: int = 4,
) -> dict[str, object]:
    """프롬프트를 paged cache에 한 번만 prefill → fork한 두 갈래가 다른 토큰으로 이어 쓴다(COW)."""
    model = _minigpt_model(cfg)
    rng = random.Random(prompt_seed)
    prompt = [rng.randrange(model.vocab_size) for _ in range(prompt_length)]
    branch_tokens = [
        [rng.randrange(model.vocab_size) for _ in range(steps)],
        [rng.randrange(model.vocab_size) for _ in range(steps)],
    ]
    dense_targets = []
    for tokens in branch_tokens:
        dense_targets.append([_dense_last_logits(model, prompt + tokens[: i + 1]) for i in range(steps)])

    results: list[dict[str, object]] = []
    overall_max_error = 0.0
    for block_size in block_sizes:
        num_blocks = pg.blocks_needed(prompt_length + steps, block_size) * 2 + 8
        cache = pg.PagedKVCache(model.depth, model.num_heads, model.d_model // model.num_heads, block_size, num_blocks)
        root = cache.new_sequence()
        for token in prompt:
            pg.paged_forward_step(model, token, root)
        branches = [root.fork(), root.fork()]
        max_error = 0.0
        for branch, tokens, targets in zip(branches, branch_tokens, dense_targets):
            for step_index, token in enumerate(tokens):
                logits = pg.paged_forward_step(model, token, branch)
                error = max(abs(a - b) for a, b in zip(logits, targets[step_index]))
                max_error = max(max_error, error)
        overall_max_error = max(overall_max_error, max_error)
        results.append(
            {
                "block_size": block_size,
                "max_logit_abs_error": max_error,
                "cow_copies_total": sum(seq.cow_copies for seq in branches),
                "tokens_copied_total": sum(seq.tokens_copied for seq in branches),
                "allocated_blocks": cache.allocator.used_blocks,
                "shared_full_blocks": cache.allocator.shared_blocks,
                "root_prefix_length": root.length,
            }
        )
    return {
        "prompt_length": prompt_length,
        "steps_per_branch": steps,
        "prompt": prompt,
        "branch_tokens": branch_tokens,
        "overall_max_logit_abs_error": overall_max_error,
        "by_block_size": results,
    }


def attention_experiment() -> dict[str, object]:
    return {
        "random": random_attention_check(),
        "minigpt": minigpt_equivalence_experiment(),
        "prefix_fork": prefix_fork_equivalence_experiment(),
    }


# ---------------------------------------------------------------------------
# [4] Continuous batching vs static batching
# ---------------------------------------------------------------------------
def _summary_entry(result: sc.SimulationResult) -> dict[str, object]:
    summary = result.summary()
    return {
        "steps": result.steps,
        "completed": result.completed,
        "total_tokens": result.total_tokens,
        "throughput_tokens_per_step": summary["throughput_tokens_per_step"],
        "slot_occupancy": summary["slot_occupancy"],
        "mean_latency": summary["mean_latency"],
        "p50_latency": summary["p50_latency"],
        "p95_latency": summary["p95_latency"],
        "max_latency": summary["max_latency"],
        "mean_wait": summary["mean_wait"],
        "max_wait": summary["max_wait"],
    }


def _latency_curve(result: sc.SimulationResult, points: Sequence[float]) -> list[dict[str, float]]:
    latencies = result.latency_list()
    return [{"percentile": q, "latency": sc.percentile(latencies, q)} for q in points]


def batching_experiment(
    n_offline: int = BATCH_N_OFFLINE,
    max_batches: Sequence[int] = BATCH_MAX_BATCHES,
    median: float = OFFLINE_MEDIAN,
    sigma: float = OFFLINE_SIGMA,
    low: int = OFFLINE_LOW,
    high: int = OFFLINE_HIGH,
    seed: int = OFFLINE_SEED,
    focus_batch: int = FOCUS_BATCH,
    online_max_batch: int = ONLINE_MAX_BATCH,
    online_horizon: int = ONLINE_HORIZON,
    online_load: float = ONLINE_LOAD,
    online_arrival_seed: int = ONLINE_ARRIVAL_SEED,
    online_length_seed: int = ONLINE_LENGTH_SEED,
    online_curve_stride: int = ONLINE_CURVE_STRIDE,
) -> dict[str, object]:
    # -- (a) 오프라인: 모두 스텝 0에 도착
    lengths = sc.lognormal_lengths(n_offline, seed, median=median, sigma=sigma, low=low, high=high)
    offline_requests = sc.make_requests(lengths, [0] * n_offline)
    total_tokens = sum(lengths)
    sweep: list[dict[str, object]] = []
    focus_curves: dict[str, object] = {}
    percentile_points = (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0)
    for max_batch in max_batches:
        static_res = sc.simulate_static(offline_requests, max_batch)
        cont_res = sc.simulate_continuous(offline_requests, max_batch)
        ideal_steps = max(math.ceil(total_tokens / max_batch), max(lengths))  # 스텝 수 하한(용량 + 최장 요청)
        sweep.append(
            {
                "max_batch": max_batch,
                "ideal_steps": ideal_steps,
                "static": _summary_entry(static_res),
                "continuous": _summary_entry(cont_res),
                "steps_ratio_static_over_continuous": static_res.steps / cont_res.steps,
                "occupancy_ratio_continuous_over_static": cont_res.slot_occupancy / static_res.slot_occupancy
                if static_res.slot_occupancy > 0
                else None,
            }
        )
        if max_batch == focus_batch:
            focus_curves = {
                "max_batch": focus_batch,
                "static": _latency_curve(static_res, percentile_points),
                "continuous": _latency_curve(cont_res, percentile_points),
                "static_summary": _summary_entry(static_res),
                "continuous_summary": _summary_entry(cont_res),
                "static_latencies": static_res.latency_list(),
                "continuous_latencies": cont_res.latency_list(),
            }

    # -- (b) 온라인: 포아송 도착, 부하 ρ = rate × E[L] / max_batch
    mean_len = mean(lengths)
    rate = online_load * online_max_batch / mean_len
    arrivals = sc.poisson_arrivals(rate, online_horizon, online_arrival_seed)
    n_online = len(arrivals)
    online_lengths = sc.lognormal_lengths(n_online, online_length_seed, median=median, sigma=sigma, low=low, high=high)
    online_requests = sc.make_requests(online_lengths, arrivals)
    static_online = sc.simulate_static(online_requests, online_max_batch)
    cont_online = sc.simulate_continuous(online_requests, online_max_batch)
    online = {
        "config": {
            "max_batch": online_max_batch,
            "horizon_steps": online_horizon,
            "target_load": online_load,
            "arrival_seed": online_arrival_seed,
            "length_seed": online_length_seed,
            "rate_per_step": rate,
            "n_requests": n_online,
            "mean_length": mean(online_lengths),
            "actual_load": rate * mean(online_lengths) / online_max_batch,
            "first_arrival": arrivals[0] if arrivals else None,
            "last_arrival": arrivals[-1] if arrivals else None,
        },
        "static": _summary_entry(static_online),
        "continuous": _summary_entry(cont_online),
        "static_curve": sc.completion_curve(static_online, online_curve_stride),
        "continuous_curve": sc.completion_curve(cont_online, online_curve_stride),
    }

    return {
        "config": {
            "n_offline": n_offline,
            "median": median,
            "sigma": sigma,
            "low": low,
            "high": high,
            "seed": seed,
            "max_batches": list(max_batches),
        },
        "offline_workload": {
            "total_tokens": total_tokens,
            "mean_length": mean_len,
            "median_length": median_length(lengths),
            "p95_length": sc.percentile(lengths, 0.95),
            "max_length": max(lengths),
            "min_length": min(lengths),
        },
        "offline_sweep": sweep,
        "focus": focus_curves,
        "online": online,
    }


# ---------------------------------------------------------------------------
# 전체 실행
# ---------------------------------------------------------------------------
def run_all() -> dict[str, object]:
    started = time.perf_counter()
    data: dict[str, object] = {
        "meta": {
            "day": 13,
            "date": "2026-12-26",
            "topic": "PagedAttention & continuous batching — block KV cache, copy-on-write prefix sharing, serving scheduler",
        }
    }
    t0 = time.perf_counter()
    data["paged_memory"] = paged_memory_experiment()
    print(f"[1] paged_memory: {time.perf_counter() - t0:.1f}s")
    t0 = time.perf_counter()
    data["prefix_sharing"] = prefix_sharing_experiment()
    print(f"[2] prefix_sharing: {time.perf_counter() - t0:.1f}s")
    t0 = time.perf_counter()
    data["attention"] = attention_experiment()
    print(f"[3] attention: {time.perf_counter() - t0:.1f}s")
    t0 = time.perf_counter()
    data["batching"] = batching_experiment()
    print(f"[4] batching: {time.perf_counter() - t0:.1f}s")
    data["meta"]["elapsed_seconds"] = time.perf_counter() - started  # type: ignore[index]
    return data


def main() -> None:
    data = run_all()
    path = save_results(data)
    print(f"saved: {path}")
    mem = data["paged_memory"]
    print("--- [1] memory ---")
    print("naive util(max_len):", round(mem["naive"]["max_len"]["utilization"], 4))  # type: ignore[index]
    for row in mem["paged"]:  # type: ignore[union-attr]
        print(
            f"B={row['block_size']:>3}: blocks={row['used_blocks']:>6}, "
            f"util={row['utilization']:.4f}, waste={row['waste_fraction']:.4f}, pool={row['pool_fraction']:.4f}"
        )
    print("--- [2] prefix sharing (N=256) ---")
    for row in data["prefix_sharing"]["sharing"]:  # type: ignore[index]
        if row["n_requests"] == 256:
            print(
                f"P={row['prefix_tokens']:>4}: {row['without_sharing_blocks']} -> {row['with_sharing_blocks']} "
                f"(-{row['saving_fraction'] * 100:.1f}%)"
            )
    print("--- [2] COW ---")
    for row in data["prefix_sharing"]["cow"]:  # type: ignore[index]
        print(
            f"k={row['branches']}: indep={row['independent_blocks']} fork+cow={row['fork_cow_blocks']} "
            f"cow_copies={row['cow_copies_total']} ({row['saving_fraction'] * 100:.1f}%)"
        )
    print("--- [3] attention ---")
    att = data["attention"]
    print("random max error:", att["random"]["max_abs_error"], "cases:", att["random"]["cases"])  # type: ignore[index]
    print("minigpt max logit error:", att["minigpt"]["max_logit_abs_error"], "mismatches:", att["minigpt"]["token_sequence_mismatches"])  # type: ignore[index]
    print("prefix fork max error:", att["prefix_fork"]["overall_max_logit_abs_error"])  # type: ignore[index]
    print("--- [4] batching offline ---")
    for row in data["batching"]["offline_sweep"]:  # type: ignore[index]
        s, c = row["static"], row["continuous"]
        print(
            f"B={row['max_batch']:>3}: static steps={s['steps']:>6} occ={s['slot_occupancy']:.3f} p95={s['p95_latency']:.0f} | "
            f"cont steps={c['steps']:>6} occ={c['slot_occupancy']:.3f} p95={c['p95_latency']:.0f} | ratio={row['steps_ratio_static_over_continuous']:.2f}"
        )
    on = data["batching"]["online"]  # type: ignore[index]
    print("--- [4] batching online ---")
    print("requests:", on["config"]["n_requests"], "rate:", round(on["config"]["rate_per_step"], 4))
    for name in ("static", "continuous"):
        s = on[name]
        print(
            f"{name}: steps={s['steps']} throughput={s['throughput_tokens_per_step']:.2f} "
            f"occ={s['slot_occupancy']:.3f} mean_lat={s['mean_latency']:.1f} p95={s['p95_latency']:.1f} mean_wait={s['mean_wait']:.1f}"
        )


if __name__ == "__main__":
    main()
