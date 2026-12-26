"""Day 13 - Continuous Batching vs Static Batching: LLM 서빙 스케줄링 이산 시뮬레이터.

PagedAttention이 "메모리를 어떻게 나누는가"라면, continuous batching(vLLM, Orca 계열)은
"그 메모리의 빈자리를 언제 다시 채우는가"다.

스텝 모델(가정을 분명히 적는다):
- 스텝(iteration) 하나 = 배치에 올라간 시퀀스들이 각자 토큰 1개를 생성하는 한 번의 패스.
- 한 스텝에 실행할 수 있는 시퀀스 수는 `max_batch`개까지. 배치 크기 ≤ max_batch에서 스텝 시간은
  1틱(상수)으로 본다. decode는 KV Cache를 매 스텝 전부 읽는 메모리 대역폭 병목이라 배치를 키워도
  스텝 시간이 거의 늘지 않는다는 근사다(실제 GPU에서 배치가 아주 커지면 compute-bound로 넘어간다).
- 요청은 도착 시각 `arrival`(스텝 번호)과 생성할 토큰 수 `length`를 가진다. 프리필(프롬프트) 비용은
  이 모델에 넣지 않는다(디코딩 스케줄링만 본다).

정책:
- **static batching**: 한 배치를 꽉 채워(최대 max_batch) 시작하면, 그 배치의 모든 요청이 끝날 때까지
  (가장 긴 요청이 끝날 때까지) 자리를 다시 채우지 않는다. 먼저 끝난 요청의 슬롯은 그 배치가 끝날 때까지 논다.
- **continuous batching**: 요청 하나가 끝나면 그 다음 스텝에서 빈 슬롯을 대기열의 다음 요청으로 바로 채운다.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Sequence


class SchedulerError(ValueError):
    """시뮬레이터 입력이나 정책 인자가 약속과 다를 때 발생한다."""


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass(frozen=True)
class Request:
    request_id: int
    arrival: int
    length: int


@dataclass
class SimulationResult:
    policy: str
    max_batch: int
    steps: int
    completed: int
    total_tokens: int
    latencies: dict[int, int]  # request_id -> 마지막 토큰이 나온 스텝 − 도착 스텝
    admits: dict[int, int]  # request_id -> 배치에 올라간 스텝
    arrivals: dict[int, int]  # request_id -> 도착 스텝

    @property
    def throughput(self) -> float:
        """스텝당 생성 토큰 수 (tokens / step)."""
        return self.total_tokens / self.steps if self.steps > 0 else 0.0

    @property
    def slot_occupancy(self) -> float:
        """전체 슬롯(스텝 × max_batch) 중 실제로 토큰을 만든 슬롯의 비율."""
        if self.steps == 0:
            return 0.0
        return self.total_tokens / (self.steps * self.max_batch)

    def latency_list(self) -> list[int]:
        return [self.latencies[rid] for rid in sorted(self.latencies)]

    def wait_list(self) -> list[int]:
        return [self.admits[rid] - self.arrivals[rid] for rid in sorted(self.admits)]

    def summary(self) -> dict[str, float]:
        latencies = self.latency_list()
        waits = self.wait_list()
        return {
            "steps": self.steps,
            "completed": self.completed,
            "total_tokens": self.total_tokens,
            "throughput_tokens_per_step": self.throughput,
            "slot_occupancy": self.slot_occupancy,
            "mean_latency": mean(latencies) if latencies else 0.0,
            "p50_latency": percentile(latencies, 0.50) if latencies else 0.0,
            "p95_latency": percentile(latencies, 0.95) if latencies else 0.0,
            "max_latency": max(latencies) if latencies else 0,
            "mean_wait": mean(waits) if waits else 0.0,
            "max_wait": max(waits) if waits else 0,
        }


# ---------------------------------------------------------------------------
# 통계 도우미
# ---------------------------------------------------------------------------
def mean(values: Sequence[float]) -> float:
    values = list(values)
    if not values:
        raise SchedulerError("빈 목록의 평균은 구할 수 없습니다")
    return sum(values) / len(values)


def percentile(values: Sequence[float], q: float) -> float:
    """선형 보간 백분위수 (numpy의 기본 'linear' 방식과 같다). q는 0~1."""
    ordered = sorted(values)
    if not ordered:
        raise SchedulerError("빈 목록의 백분위수는 구할 수 없습니다")
    if not (0.0 <= q <= 1.0):
        raise SchedulerError(f"q는 0~1이어야 합니다 (받은 값: {q!r})")
    if len(ordered) == 1:
        return float(ordered[0])
    position = (len(ordered) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(ordered[lower])
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


# ---------------------------------------------------------------------------
# 워크로드 생성
# ---------------------------------------------------------------------------
def lognormal_lengths(
    count: int,
    seed: int,
    median: float = 200.0,
    sigma: float = 0.9,
    low: int = 8,
    high: int = 1024,
) -> list[int]:
    """출력 길이 표본 — 로그정규(중앙값 `median`, 로그 표준편차 `sigma`)을 [low, high]로 자른다.

    LLM 응답 길이는 짧은 답이 많고 긴 답 꼬리가 길어서 균등분포보다 로그정규가 현실적이다.
    """
    if not _is_int(count) or count <= 0:
        raise SchedulerError(f"count는 양의 정수여야 합니다 (받은 값: {count!r})")
    if not _is_int(seed):
        raise SchedulerError("seed는 정수여야 합니다")
    if median <= 0 or sigma < 0:
        raise SchedulerError("median > 0, sigma >= 0 이어야 합니다")
    if not (_is_int(low) and _is_int(high)) or low <= 0 or high < low:
        raise SchedulerError(f"low, high 범위가 잘못되었습니다 (low={low!r}, high={high!r})")
    rng = random.Random(seed)
    mu = math.log(median)
    lengths: list[int] = []
    for _ in range(count):
        value = int(round(math.exp(rng.gauss(mu, sigma))))
        lengths.append(min(high, max(low, value)))
    return lengths


def poisson_arrivals(rate: float, num_steps: int, seed: int) -> list[int]:
    """스텝 [0, num_steps) 동안의 포아송 도착 시각 목록(스텝 번호, 오름차순).

    지수분포 간격(평균 1/rate)을 누적한다. 첫 도착도 0에서 시작한 지수분포 대기 뒤에 온다.
    """
    if rate <= 0:
        raise SchedulerError(f"rate는 양수여야 합니다 (받은 값: {rate!r})")
    if not _is_int(num_steps) or num_steps <= 0:
        raise SchedulerError(f"num_steps는 양의 정수여야 합니다 (받은 값: {num_steps!r})")
    if not _is_int(seed):
        raise SchedulerError("seed는 정수여야 합니다")
    rng = random.Random(seed)
    arrivals: list[int] = []
    t = 0.0
    while True:
        t += rng.expovariate(rate)
        step = int(math.floor(t))
        if step >= num_steps:
            break
        arrivals.append(step)
    return arrivals


def make_requests(lengths: Sequence[int], arrivals: Sequence[int]) -> list[Request]:
    if len(lengths) != len(arrivals):
        raise SchedulerError(f"lengths와 arrivals의 길이가 다릅니다 ({len(lengths)} != {len(arrivals)})")
    requests: list[Request] = []
    for rid, (length, arrival) in enumerate(zip(lengths, arrivals)):
        if not _is_int(length) or length <= 0:
            raise SchedulerError(f"length[{rid}]는 양의 정수여야 합니다 (받은 값: {length!r})")
        if not _is_int(arrival) or arrival < 0:
            raise SchedulerError(f"arrival[{rid}]는 0 이상의 정수여야 합니다 (받은 값: {arrival!r})")
        requests.append(Request(rid, arrival, length))
    return requests


def validate_requests(requests: Sequence[Request], max_batch: int) -> list[Request]:
    if not _is_int(max_batch) or max_batch <= 0:
        raise SchedulerError(f"max_batch는 양의 정수여야 합니다 (받은 값: {max_batch!r})")
    seen: set[int] = set()
    ordered: list[Request] = []
    for r in requests:
        if not isinstance(r, Request):
            raise SchedulerError("requests는 Request 목록이어야 합니다")
        if r.request_id in seen:
            raise SchedulerError(f"request_id가 중복되었습니다: {r.request_id}")
        if not _is_int(r.length) or r.length <= 0:
            raise SchedulerError(f"length는 양의 정수여야 합니다 (request {r.request_id}, 받은 값: {r.length!r})")
        if not _is_int(r.arrival) or r.arrival < 0:
            raise SchedulerError(f"arrival은 0 이상의 정수여야 합니다 (request {r.request_id}, 받은 값: {r.arrival!r})")
        seen.add(r.request_id)
        ordered.append(r)
    return sorted(ordered, key=lambda r: (r.arrival, r.request_id))


# ---------------------------------------------------------------------------
# 정책 두 가지
# ---------------------------------------------------------------------------
def simulate_static(requests: Sequence[Request], max_batch: int) -> SimulationResult:
    """Static batching: 대기열 앞에서 최대 max_batch개를 한 배치로 묶어, 배치가 전부 끝나야 다음 배치를 시작."""
    ordered = validate_requests(requests, max_batch)
    n = len(ordered)
    if n == 0:
        return SimulationResult("static", max_batch, 0, 0, 0, {}, {}, {})
    latencies: dict[int, int] = {}
    admits: dict[int, int] = {}
    arrivals = {r.request_id: r.arrival for r in ordered}
    t = 0
    i = 0
    while i < n:
        if ordered[i].arrival > t:
            t = ordered[i].arrival
        j = i
        while j < n and j - i < max_batch and ordered[j].arrival <= t:
            j += 1
        batch = ordered[i:j]
        duration = max(r.length for r in batch)
        for r in batch:
            admits[r.request_id] = t
            latencies[r.request_id] = t + r.length - r.arrival
        t += duration
        i = j
    result = SimulationResult(
        policy="static",
        max_batch=max_batch,
        steps=t,
        completed=n,
        total_tokens=sum(r.length for r in ordered),
        latencies=latencies,
        admits=admits,
        arrivals=arrivals,
    )
    return result


def simulate_continuous(requests: Sequence[Request], max_batch: int) -> SimulationResult:
    """Continuous batching: 끝난 요청의 슬롯을 다음 스텝 바로 다음 대기 요청으로 채운다(FCFS)."""
    ordered = validate_requests(requests, max_batch)
    n = len(ordered)
    if n == 0:
        return SimulationResult("continuous", max_batch, 0, 0, 0, {}, {}, {})
    latencies: dict[int, int] = {}
    admits: dict[int, int] = {}
    arrivals = {r.request_id: r.arrival for r in ordered}
    running: list[list[object]] = []  # [Request, generated_so_far]
    t = 0
    i = 0
    while i < n or running:
        while i < n and len(running) < max_batch and ordered[i].arrival <= t:
            r = ordered[i]
            running.append([r, 0])
            admits[r.request_id] = t
            i += 1
        if not running:
            t = ordered[i].arrival
            continue
        nxt: list[list[object]] = []
        for r, generated in running:
            generated = int(generated) + 1
            if generated == r.length:  # type: ignore[attr-defined]
                latencies[r.request_id] = (t + 1) - r.arrival  # type: ignore[attr-defined]
            else:
                nxt.append([r, generated])
        running = nxt
        t += 1
    result = SimulationResult(
        policy="continuous",
        max_batch=max_batch,
        steps=t,
        completed=n,
        total_tokens=sum(r.length for r in ordered),
        latencies=latencies,
        admits=admits,
        arrivals=arrivals,
    )
    return result


# ---------------------------------------------------------------------------
# 완료 곡선(그림·지표용)
# ---------------------------------------------------------------------------
def completion_curve(result: SimulationResult, stride: int = 1) -> list[tuple[int, int]]:
    """(스텝, 그 스텝까지 마지막 토큰이 나온 요청 수) — `stride` 간격으로 샘플."""
    if not _is_int(stride) or stride <= 0:
        raise SchedulerError(f"stride는 양의 정수여야 합니다 (받은 값: {stride!r})")
    finishes = sorted(result.admits[rid] + result.latencies[rid] for rid in result.admits)
    if not finishes:
        return [(0, 0)]
    curve: list[tuple[int, int]] = [(0, 0)]
    total = len(finishes)
    index = 0
    step = stride
    while index < total and step < result.steps:
        while index < total and finishes[index] <= step:
            index += 1
        curve.append((step, index))
        step += stride
    if curve[-1] != (result.steps, total):
        curve.append((result.steps, total))
    return curve
