"""Day 12 - Day 07 MiniGPT(KV Cache) 위에서 돌아가는 Speculative Decoding 엔진.

target 모델과 draft 모델이 각자 KVCache를 들고, 한 반복(step)에서

    1. draft가 γ개 토큰을 제안한다 (draft 분포 q_0 .. q_{γ-1} 기록)
    2. target이 그 γ개 토큰을 캐시에 먹이며 분포 p_1 .. p_γ를 계산한다
       (p_0은 직전 반복에서 이미 계산해 둔 것 — 합쳐서 γ개 초안을 "한 번에" 검증)
    3. verify_sampling(또는 verify_greedy)으로 수락/거절을 정하고 새 토큰 하나까지 내놓는다
    4. 두 캐시를 "접두사 + 수락한 토큰" 길이로 되감고(truncate_cache), 새 토큰을 먹여
       다음 반복의 p_0 · q_0을 준비한다

이 파일은 표준 라이브러리만 사용한다(Day 07의 MiniGPT·KVCache·샘플링 도우미 재사용).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Sequence

from day07.decoder import KVCache, MiniGPT, argmax_row
from day07.sampling import sample_from_probs, softmax_with_temperature

try:  # 패키지로 import 될 때
    from . import specdec as sd
except ImportError:  # 폴더 안에서 단독 실행될 때
    import specdec as sd  # type: ignore[no-redef]


class EngineError(sd.SpecDecError):
    """엔진 사용 순서나 모델 구성이 약속과 다를 때 발생한다."""


@dataclass
class StepOutcome:
    """한 반복의 결과."""

    emitted: list[int]
    num_accepted: int
    gamma: int
    draft_tokens: list[int]
    accepted_flags: list[bool]

    @property
    def num_emitted(self) -> int:
        return len(self.emitted)


@dataclass
class GenerationStats:
    """여러 반복을 합친 통계."""

    iterations: int = 0
    emitted: int = 0
    drafted: int = 0
    accepted: int = 0
    per_position_accepted: list[int] = field(default_factory=list)
    per_position_drafted: list[int] = field(default_factory=list)
    per_iteration_emitted: list[int] = field(default_factory=list)
    target_positions: int = 0
    target_maintenance_steps: int = 0

    def add(self, outcome: StepOutcome) -> None:
        self.iterations += 1
        self.emitted += outcome.num_emitted
        self.drafted += outcome.gamma
        self.accepted += outcome.num_accepted
        while len(self.per_position_drafted) < outcome.gamma:
            self.per_position_drafted.append(0)
            self.per_position_accepted.append(0)
        for i in range(outcome.gamma):
            self.per_position_drafted[i] += 1
            if i < outcome.num_accepted:
                self.per_position_accepted[i] += 1
        self.per_iteration_emitted.append(outcome.num_emitted)
        self.target_positions += outcome.gamma  # 검증이 계산한 p_1..p_γ
        self.target_maintenance_steps += 1  # 새 토큰을 먹여 p_0 준비

    @property
    def acceptance_rate(self) -> float:
        """전체 초안 중 수락 비율 (a 추정)."""
        return self.accepted / self.drafted if self.drafted else 0.0

    @property
    def tokens_per_iteration(self) -> float:
        return self.emitted / self.iterations if self.iterations else 0.0

    @property
    def position_acceptance(self) -> list[float]:
        """초안 자리 i(0부터)가 통과한 비율 — a^i 꼴로 줄어드는지 본다."""
        return [
            (acc / drafted if drafted else 0.0)
            for acc, drafted in zip(self.per_position_accepted, self.per_position_drafted)
        ]

    def describe(self) -> dict[str, object]:
        return {
            "iterations": self.iterations,
            "emitted": self.emitted,
            "drafted": self.drafted,
            "accepted": self.accepted,
            "acceptance_rate": self.acceptance_rate,
            "tokens_per_iteration": self.tokens_per_iteration,
            "position_acceptance": self.position_acceptance,
            "per_position_accepted": list(self.per_position_accepted),
            "per_position_drafted": list(self.per_position_drafted),
            "per_iteration_emitted": list(self.per_iteration_emitted),
            "target_positions": self.target_positions,
            "target_maintenance_steps": self.target_maintenance_steps,
        }


def _check_model_pair(target: object, draft: object) -> tuple[MiniGPT, MiniGPT]:
    for model, name in ((target, "target"), (draft, "draft")):
        if not isinstance(model, MiniGPT):
            raise EngineError(f"{name}은(는) MiniGPT 인스턴스여야 합니다")
    if target.vocab_size != draft.vocab_size:  # type: ignore[attr-defined]
        raise EngineError(
            f"target과 draft의 어휘 크기가 다릅니다 ({target.vocab_size} != {draft.vocab_size})"  # type: ignore[attr-defined]
        )
    return target, draft  # type: ignore[return-value]


class SpeculativeDecoder:
    """target + draft MiniGPT를 KV Cache와 함께 굴리는 상태 기계."""

    def __init__(self, target: MiniGPT, draft: MiniGPT) -> None:
        self.target, self.draft = _check_model_pair(target, draft)
        self.target_cache = KVCache(target.depth, target.num_heads)
        self.draft_cache = KVCache(draft.depth, draft.num_heads)
        self.target_logits: list[float] | None = None
        self.draft_logits: list[float] | None = None
        self.position = 0

    # -- 접두사 ------------------------------------------------------------
    def prefill(self, prompt_ids: Sequence[int]) -> "SpeculativeDecoder":
        """프롬프트를 두 모델의 캐시에 먹이고 다음 토큰 분포(p_0, q_0)를 준비한다."""
        if isinstance(prompt_ids, (str, bytes)) or not hasattr(prompt_ids, "__iter__"):
            raise EngineError("prompt_ids는 정수 목록이어야 합니다")
        ids = list(prompt_ids)
        if not ids:
            raise EngineError("prompt_ids가 비어 있습니다")
        for token in ids:
            if isinstance(token, bool) or not isinstance(token, int):
                raise EngineError(f"토큰은 정수여야 합니다 (받은 값: {token!r})")
            if not (0 <= token < self.target.vocab_size):
                raise EngineError(
                    f"토큰 {token}이(가) 어휘 범위 [0, {self.target.vocab_size}) 밖입니다"
                )
        for token in ids:
            self.target_logits = self.target.forward_step(token, self.target_cache)
            self.draft_logits = self.draft.forward_step(token, self.draft_cache)
        self.position = len(ids)
        return self

    # -- 한 반복 -----------------------------------------------------------
    def step(
        self,
        gamma: int,
        rng: random.Random,
        temperature: float = 1.0,
        mode: str = "sample",
    ) -> StepOutcome:
        """초안 γ개 제안 → target 검증 → 수락/거절 → 캐시 되감기.

        mode="sample"은 lossless rejection sampling, mode="greedy"는 탐욕 검증
        (target 탐욕 디코딩과 토큰열이 정확히 같다).
        """
        if self.target_logits is None or self.draft_logits is None:
            raise EngineError("prefill()을 먼저 호출해야 합니다")
        sd.check_gamma(gamma)
        sd.check_rng(rng)
        if mode not in ("sample", "greedy"):
            raise EngineError(f"mode는 'sample' 또는 'greedy'여야 합니다 (받은 값: {mode!r})")
        if mode == "sample":
            if (
                isinstance(temperature, bool)
                or not isinstance(temperature, (int, float))
                or not math.isfinite(float(temperature))
                or float(temperature) <= 0.0
            ):
                raise EngineError("temperature는 0보다 큰 실수여야 합니다")

        # 1) draft가 γ개 제안 — 자리별 draft 분포 q_i 기록
        draft_tokens: list[int] = []
        q_list: list[list[float]] = []
        logits = self.draft_logits
        for _ in range(gamma):
            if mode == "sample":
                q = softmax_with_temperature(logits, float(temperature))
                q_list.append(q)
                token = sample_from_probs(q, rng)
            else:
                token = argmax_row(logits)
            draft_tokens.append(token)
            logits = self.draft.forward_step(token, self.draft_cache)

        # 2) target이 초안을 검증 — p_0은 이미 있고, γ개를 먹이며 p_1..p_γ 계산
        target_greedy = [argmax_row(self.target_logits)]
        p_list: list[list[float]] = []
        if mode == "sample":
            p_list.append(softmax_with_temperature(self.target_logits, float(temperature)))
        logits = self.target_logits
        for token in draft_tokens:
            logits = self.target.forward_step(token, self.target_cache)
            if mode == "sample":
                p_list.append(softmax_with_temperature(logits, float(temperature)))
            else:
                target_greedy.append(argmax_row(logits))

        # 3) 수락/거절 규칙
        if mode == "sample":
            emitted, accepted_count = sd.verify_sampling(p_list, q_list, draft_tokens, rng)
        else:
            emitted, accepted_count = sd.verify_greedy(target_greedy, draft_tokens)

        accepted_flags = [i < accepted_count for i in range(gamma)]

        # 4) 캐시 되감기: 접두사 + 수락한 초안까지만 남기고, 새 토큰을 먹인다
        keep = self.position + accepted_count
        sd.truncate_cache(self.target_cache, keep)
        sd.truncate_cache(self.draft_cache, keep)
        new_token = emitted[-1]
        self.target_logits = self.target.forward_step(new_token, self.target_cache)
        self.draft_logits = self.draft.forward_step(new_token, self.draft_cache)
        self.position = keep + 1

        return StepOutcome(
            emitted=emitted,
            num_accepted=accepted_count,
            gamma=gamma,
            draft_tokens=draft_tokens,
            accepted_flags=accepted_flags,
        )


# ---------------------------------------------------------------------------
# 생성 루프
# ---------------------------------------------------------------------------
def speculative_generate(
    target: MiniGPT,
    draft: MiniGPT,
    prompt_ids: Sequence[int],
    max_new_tokens: int,
    gamma: int,
    rng: random.Random,
    temperature: float = 1.0,
    mode: str = "sample",
) -> tuple[list[int], GenerationStats]:
    """speculative decoding으로 max_new_tokens개를 생성한다(프롬프트 제외)."""
    if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens < 1:
        raise EngineError("max_new_tokens는 1 이상의 정수여야 합니다")
    decoder = SpeculativeDecoder(target, draft).prefill(prompt_ids)
    stats = GenerationStats()
    out: list[int] = []
    while len(out) < max_new_tokens:
        outcome = decoder.step(gamma, rng, temperature=temperature, mode=mode)
        stats.add(outcome)
        out.extend(outcome.emitted)
    return out[:max_new_tokens], stats


def sample_generate(
    model: MiniGPT,
    prompt_ids: Sequence[int],
    max_new_tokens: int,
    rng: random.Random,
    temperature: float = 1.0,
) -> list[int]:
    """기준선: target 하나로 KV Cache 샘플링(토큰당 forward_step 1회)."""
    if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens < 1:
        raise EngineError("max_new_tokens는 1 이상의 정수여야 합니다")
    cache = KVCache(model.depth, model.num_heads)
    logits: list[float] | None = None
    for token in prompt_ids:
        logits = model.forward_step(token, cache)
    assert logits is not None
    out: list[int] = []
    for _ in range(max_new_tokens):
        probs = softmax_with_temperature(logits, float(temperature))
        token = sample_from_probs(probs, rng)
        out.append(token)
        logits = model.forward_step(token, cache)
    return out


def greedy_generate(
    model: MiniGPT, prompt_ids: Sequence[int], max_new_tokens: int
) -> list[int]:
    """기준선: target 탐욕 디코딩(KV Cache)."""
    if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens < 1:
        raise EngineError("max_new_tokens는 1 이상의 정수여야 합니다")
    cache = KVCache(model.depth, model.num_heads)
    logits: list[float] | None = None
    for token in prompt_ids:
        logits = model.forward_step(token, cache)
    assert logits is not None
    out: list[int] = []
    for _ in range(max_new_tokens):
        token = argmax_row(logits)
        out.append(token)
        logits = model.forward_step(token, cache)
    return out
