"""Day 17 - Speculative Decoding Part 2: 트리 검증 · typical acceptance · 대역폭 산술.

Day 12가 Speculative Decoding의 기본형(초안 토큰 γ개를 한 줄로 검증하는 거절 샘플링,
`E[N] = (1 - a^(γ+1)) / (1 - a)`, `speedup = E[N] / (1 + γ·r)`)을 다뤘다면,
Day 17은 그 다음 층을 다룬다.

1. **트리 검증 (tree verification, Medusa / SpecInfer 계열)**
   초안이 후보 토큰 여러 개를 트리로 내놓으면 target은 **한 번의 패스로 트리의 모든 노드**를
   검증한다. 각 노드는 **조상(ancestor) 토큰만 본다**(tree attention mask). 위치 id는 depth다.
   노드 하나의 후보 집합 C(자식 토큰들)에서 제안 분포는 q를 C 위로 다시 정규화한 것이다:
       r(x) = q(x) / Σ_{c∈C} q(c)   (x ∈ C),   r(x) = 0   (x ∉ C)
   이 r에 대해 Day 12와 같은 규칙을 쓰면(strict 없음 — 같은 항등식)
       a = Σ_x min(p(x), r(x))
       residual = normalize(max(0, p - r))
       출력 분포 = min(p, r) + (1 - a)·residual = p
   로 **여전히 정확히 p**다. 후보를 top-b(q)로 고르면 b가 커질수록 수락률 a_b가 오른다.
   트리 모양(분기 b, 깊이 d)의 노드 수는 b + b² + … + b^d이고, 한 패스가 내놓는 기대 토큰 수는
   여전히 E[N] = (1 - a^(d+1)) / (1 - a)다. 다만 **검증하는 target 위치 수는 노드 수만큼 늘어난다** —
   위치당 효율 E[N]/nodes로 보면 계산이 비싼 구간에서는 트리가 선형 사슬보다 불리하다.

2. **Typical acceptance (Medusa)**
   Medusa는 거절 샘플링 대신 "target 확률이 문턱보다 크면 수락"이라는 규칙을 쓴다:
       threshold = min(eps, delta · exp(-H(p))),   H(p) = -Σ p log p
       p(x) > threshold 이면 수락
   이 규칙은 **손실이 있다**(분포가 p와 달라진다). 거절 시 target p에서 재샘플하는 단순화 모델로
   출력 분포를 정확히 계산해 수락률과 총변동거리(TVD)를 함께 잰다.

3. **엔트로피 · 온도와 수락률**
   같은 온도 T로 스케일한 target p = softmax(z/T), draft q = softmax((z+η)/T)에서
   엔트로피 H(p)가 변할 때 (i) 전체 분포에서 샘플한 토큰을 제안하는 Day 12 방식(a_full)과
   (ii) top-b 후보 제안(a_b)이 **반대 방향으로 움직인다**.

4. **HBM 대역폭 바운드 산술 (7B/70B)**
   디코드 한 스텝의 시간은 `max(가중치+KV 바이트 / BW, 2·P·B·L / peak FLOPs)`다.
   fp16에서 가중치 바이트 = 2·P, 토큰당 FLOPs = 2·P라 산술 강도는 1 FLOP/byte이고,
   **ridge point = peak_TFLOPs / BW_TBps** 개의 토큰 위치까지가 메모리 바운드다
   (H100 SXM: 989.4 / 3.35 ≈ 295). 초안 검증의 이득은 이 구간에서만 나온다.

이 파일은 표준 라이브러리만 사용한다(그림만 matplotlib).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Iterable, Sequence

PROB_TOLERANCE = 1e-6


class TreeSpecError(ValueError):
    """인자나 확률분포가 약속과 다를 때 발생한다."""


# ---------------------------------------------------------------------------
# 입력 검사
# ---------------------------------------------------------------------------
def _check_finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TreeSpecError(f"{name}은(는) 실수여야 합니다 (받은 값: {value!r})")
    result = float(value)
    if not math.isfinite(result):
        raise TreeSpecError(f"{name}은(는) 유한한 값이어야 합니다 (받은 값: {value!r})")
    return result


def check_int(value: object, name: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise TreeSpecError(f"{name}은(는) {minimum} 이상의 정수여야 합니다 (받은 값: {value!r})")
    return value


def check_probability(value: object, name: str = "prob") -> float:
    result = _check_finite(value, name)
    if result < 0.0 or result > 1.0:
        raise TreeSpecError(f"{name}은(는) 0 이상 1 이하여야 합니다 (받은 값: {value!r})")
    return result


def check_distribution(probs: Iterable[float], name: str = "probs") -> list[float]:
    """확률분포(원소 ≥ 0, 합 = 1 ± 1e-6)를 검증해 실수 목록으로 돌려준다."""
    try:
        raw = list(probs)
    except TypeError as exc:
        raise TreeSpecError(f"{name}은(는) 실수 목록이어야 합니다") from exc
    if not raw:
        raise TreeSpecError(f"{name}가 비어 있습니다")
    checked: list[float] = []
    for value in raw:
        result = _check_finite(value, name)
        if result < 0.0:
            raise TreeSpecError(f"{name}에는 음수가 들어올 수 없습니다 (받은 값: {value!r})")
        checked.append(result)
    total = sum(checked)
    if abs(total - 1.0) > PROB_TOLERANCE:
        raise TreeSpecError(f"{name}의 합이 1이 아닙니다 (합: {total!r})")
    return checked


def check_pair(p: Iterable[float], q: Iterable[float]) -> tuple[list[float], list[float]]:
    p_list = check_distribution(p, "p")
    q_list = check_distribution(q, "q")
    if len(p_list) != len(q_list):
        raise TreeSpecError(f"p와 q의 길이가 다릅니다 ({len(p_list)} != {len(q_list)})")
    return p_list, q_list


# ---------------------------------------------------------------------------
# 기본 확률 도우미
# ---------------------------------------------------------------------------
def softmax(logits: Sequence[float], temperature: float = 1.0) -> list[float]:
    """수치 안정 softmax(logits / temperature)."""
    t = _check_finite(temperature, "temperature")
    if t <= 0.0:
        raise TreeSpecError(f"temperature는 0보다 커야 합니다 (받은 값: {temperature!r})")
    try:
        values = [_check_finite(v, "logit") for v in logits]
    except TypeError as exc:
        raise TreeSpecError("logits는 실수 목록이어야 합니다") from exc
    if not values:
        raise TreeSpecError("logits가 비어 있습니다")
    scaled = [v / t for v in values]
    m = max(scaled)
    exps = [math.exp(v - m) for v in scaled]
    total = sum(exps)
    return [e / total for e in exps]


def entropy(p: Sequence[float]) -> float:
    """섀넌 엔트로피 H(p) = -Σ p log p (nats)."""
    dist = check_distribution(p, "p")
    total = 0.0
    for value in dist:
        if value > 0.0:
            total -= value * math.log(value)
    return total


def kl_divergence(p: Sequence[float], q: Sequence[float]) -> float:
    """KL(p ‖ q) (nats). p_i > 0인데 q_i = 0이면 +inf."""
    p_list, q_list = check_pair(p, q)
    total = 0.0
    for pi, qi in zip(p_list, q_list):
        if pi <= 0.0:
            continue
        if qi <= 0.0:
            return math.inf
        total += pi * math.log(pi / qi)
    return total


def total_variation(p: Sequence[float], q: Sequence[float]) -> float:
    """TV(p, q) = 0.5 · Σ |p - q|."""
    p_list, q_list = check_pair(p, q)
    return 0.5 * sum(abs(a - b) for a, b in zip(p_list, q_list))


def argmax(values: Sequence[float]) -> int:
    if not values:
        raise TreeSpecError("빈 목록에는 argmax가 없습니다")
    best = 0
    for i in range(1, len(values)):
        if values[i] > values[best]:
            best = i
    return best


def top_k_candidates(q: Sequence[float], k: int) -> list[int]:
    """확률 내림차순 상위 k개 토큰 인덱스(동점이면 인덱스 작은 쪽 먼저)."""
    dist = check_distribution(q, "q")
    count = check_int(k, "k", minimum=1)
    if count > len(dist):
        raise TreeSpecError(f"k({count})가 어휘 크기({len(dist)})보다 큽니다")
    return sorted(range(len(dist)), key=lambda i: (-dist[i], i))[:count]


def restricted_proposal(q: Sequence[float], candidates: Sequence[int]) -> list[float]:
    """후보 집합 C 위로 다시 정규화한 제안 분포 r(x) = q(x)/Σ_C q (x∈C), 그 밖은 0."""
    dist = check_distribution(q, "q")
    if not candidates:
        raise TreeSpecError("candidates가 비어 있습니다")
    seen: set[int] = set()
    picked: list[int] = []
    for c in candidates:
        idx = check_int(c, "candidate", minimum=0)
        if idx >= len(dist):
            raise TreeSpecError(f"후보 {idx}가 어휘 범위(0..{len(dist) - 1}) 밖입니다")
        if idx in seen:
            raise TreeSpecError(f"후보 {idx}가 중복되었습니다")
        seen.add(idx)
        picked.append(idx)
    mass = sum(dist[i] for i in picked)
    if mass <= 0.0:
        raise TreeSpecError("후보들의 draft 확률 질량이 0이라 제안 분포를 만들 수 없습니다")
    r = [0.0] * len(dist)
    for i in picked:
        r[i] = dist[i] / mass
    return r


def acceptance_with_proposal(p: Sequence[float], r: Sequence[float]) -> float:
    """수락률 a = Σ_x min(p(x), r(x)) = 1 - TV(p, r)."""
    p_list, r_list = check_pair(p, r)
    return sum(min(pi, ri) for pi, ri in zip(p_list, r_list))


def residual_after_proposal(p: Sequence[float], r: Sequence[float]) -> list[float]:
    """거절 시 뽑는 residual = normalize(max(0, p - r))."""
    p_list, r_list = check_pair(p, r)
    raw = [max(0.0, pi - ri) for pi, ri in zip(p_list, r_list)]
    total = sum(raw)
    if total <= 1e-15:
        raise TreeSpecError("p = r이라 residual 분포가 없습니다 (거절이 일어나지 않음)")
    return [value / total for value in raw]


def exact_step_distribution(p: Sequence[float], r: Sequence[float]) -> list[float]:
    """제안 r에 대한 수락/거절 규칙 한 스텝의 정확한 출력 분포 = p.

    min(p, r) + (1 - a)·residual,  a = Σ min(p, r),  residual = max(0, p - r)/(1 - a).
    r이 후보 집합 C 위로 제한된 분포여도(C 밖은 0) 항등식은 그대로 성립한다.
    """
    p_list, r_list = check_pair(p, r)
    a = acceptance_with_proposal(p_list, r_list)
    if a >= 1.0 - 1e-15:
        return [min(pi, ri) for pi, ri in zip(p_list, r_list)]
    residual = residual_after_proposal(p_list, r_list)
    return [min(pi, ri) + (1.0 - a) * res for pi, ri, res in zip(p_list, r_list, residual)]


def accepted_only_distribution(p: Sequence[float], r: Sequence[float]) -> list[float]:
    """수락된 토큰만 모은 분포 normalize(min(p, r)) — 보정을 빼면 p와 달라진다."""
    p_list, r_list = check_pair(p, r)
    raw = [min(pi, ri) for pi, ri in zip(p_list, r_list)]
    total = sum(raw)
    if total <= 0.0:
        raise TreeSpecError("수락 질량 Σ min(p, r)이 0입니다")
    return [value / total for value in raw]


def sample_from_probs(probs: Sequence[float], rng: random.Random) -> int:
    """역변환법으로 토큰 하나를 뽑는다."""
    if not isinstance(rng, random.Random):
        raise TreeSpecError("rng는 random.Random 인스턴스여야 합니다")
    u = rng.random() * sum(probs)
    cumulative = 0.0
    last_positive = 0
    for index, value in enumerate(probs):
        if value > 0.0:
            last_positive = index
        cumulative += value
        if u < cumulative:
            return index
    return last_positive


def rejection_step(
    p: Sequence[float], r: Sequence[float], rng: random.Random
) -> tuple[int, bool]:
    """제안 r에서 뽑아 p로 수락 검사하는 한 스텝.

    반환: (토큰, 수락 여부). r은 후보 집합 위로 제한된 분포여도 된다(그 경우 r(c)=0인
    토큰은 뽑히지 않는다). 거절하면 residual에서 새로 뽑는다.
    """
    p_list, r_list = check_pair(p, r)
    if not isinstance(rng, random.Random):
        raise TreeSpecError("rng는 random.Random 인스턴스여야 합니다")
    proposal = sample_from_probs(r_list, rng)
    r_x = r_list[proposal]
    if r_x <= 0.0:  # pragma: no cover - r에서 뽑힌 토큰의 질량은 항상 > 0
        raise TreeSpecError("제안에서 뽑힌 토큰의 확률이 0입니다")
    if rng.random() < min(1.0, p_list[proposal] / r_x):
        return proposal, True
    residual = residual_after_proposal(p_list, r_list)
    return sample_from_probs(residual, rng), False


# ---------------------------------------------------------------------------
# 초안 트리와 tree attention
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TreeNode:
    parent: int  # -1이면 root(접두사)의 직계 자식
    token: int
    depth: int  # 1부터 시작(접두사 다음에 붙는 토큰의 자리)


@dataclass(frozen=True)
class DraftTree:
    nodes: tuple[TreeNode, ...]
    children: tuple[tuple[int, ...], ...]

    @property
    def num_nodes(self) -> int:
        return len(self.nodes)

    @property
    def max_depth(self) -> int:
        return max((node.depth for node in self.nodes), default=0)

    @property
    def parents(self) -> list[int]:
        return [node.parent for node in self.nodes]

    @property
    def tokens(self) -> list[int]:
        return [node.token for node in self.nodes]

    @property
    def depths(self) -> list[int]:
        return [node.depth for node in self.nodes]


def build_tree_from_levels(levels: Sequence[Sequence[Sequence[int]]]) -> DraftTree:
    """깊이별 후보 목록에서 트리를 만든다(BFS 순서로 노드 번호 부여).

    levels[d-1]은 깊이 d의 후보 목록들이고, 부모 노드마다 하나씩(노드 번호 순) 들어 있다.
    levels[0]은 root 하나뿐이므로 `[ [후보 토큰들] ]` 모양이다.
    """
    if not levels:
        raise TreeSpecError("levels가 비어 있습니다")
    parents: list[int] = []
    tokens: list[int] = []
    depths: list[int] = []
    children: list[list[int]] = []
    prev_level: list[int] = [-1]  # root
    for depth, candidates_per_parent in enumerate(levels, start=1):
        if len(candidates_per_parent) != len(prev_level):
            raise TreeSpecError(
                f"깊이 {depth}의 부모 수({len(prev_level)})와 후보 목록 수"
                f"({len(candidates_per_parent)})가 다릅니다"
            )
        current_level: list[int] = []
        for parent_id, candidates in zip(prev_level, candidates_per_parent):
            if not candidates:
                raise TreeSpecError(f"깊이 {depth}의 부모 {parent_id}에 후보가 없습니다")
            for token in candidates:
                idx = check_int(token, "token", minimum=0)
                node_id = len(parents)
                parents.append(parent_id)
                tokens.append(idx)
                depths.append(depth)
                children.append([])
                if parent_id >= 0:
                    children[parent_id].append(node_id)
                current_level.append(node_id)
        prev_level = current_level
    nodes = tuple(TreeNode(parent=p, token=t, depth=d) for p, t, d in zip(parents, tokens, depths))
    return DraftTree(nodes=nodes, children=tuple(tuple(c) for c in children))


def build_linear_tree(tokens: Sequence[int]) -> DraftTree:
    """토큰 하나씩 이어지는 사슬(분기 1). 노드 수 = len(tokens)."""
    if not tokens:
        raise TreeSpecError("tokens가 비어 있습니다")
    # levels[0]은 [[t0]] (root의 자식 1개), 이후는 부모 1개당 후보 1개
    levels = [[[tokens[0]]]] + [[[t]] for t in tokens[1:]]
    return build_tree_from_levels(levels)


def build_full_tree(branching: int, depth: int, token_offset: int = 0) -> DraftTree:
    """완전 b진 트리(깊이 1..depth). 각 부모의 자식 토큰은 offset + 0..b-1."""
    b = check_int(branching, "branching", minimum=1)
    d = check_int(depth, "depth", minimum=1)
    offset = check_int(token_offset, "token_offset", minimum=0)
    levels: list[list[list[int]]] = []
    num_parents = 1
    for _ in range(d):
        children_tokens = [offset + i for i in range(b)]
        levels.append([list(children_tokens) for _ in range(num_parents)])
        num_parents *= b
    return build_tree_from_levels(levels)


def tree_node_count(branching: int, depth: int) -> int:
    """완전 b진 트리(깊이 1..d)의 노드 수 b + b² + … + b^d."""
    b = check_int(branching, "branching", minimum=1)
    d = check_int(depth, "depth", minimum=1)
    return sum(b ** i for i in range(1, d + 1))


def ancestor_indices(tree: DraftTree, node_id: int) -> list[int]:
    """node_id에서 root 쪽으로 올라가며 만나는 조상 노드(자기 자신 포함, root 먼저)."""
    check_int(node_id, "node_id", minimum=0)
    if node_id >= tree.num_nodes:
        raise TreeSpecError(f"node_id {node_id}가 노드 수 {tree.num_nodes} 밖입니다")
    chain: list[int] = []
    cur = node_id
    while cur >= 0:
        chain.append(cur)
        cur = tree.nodes[cur].parent
    chain.reverse()
    return chain


def tree_attention_mask(tree: DraftTree, prefix_length: int = 0) -> list[list[bool]]:
    """tree attention 마스크: 행=노드, 열=접두사(prefix_length개) + 노드.

    각 노드는 접두사 전부와 **자기 조상(자신 포함)**만 본다. 형제·사촌 노드는 못 본다.
    """
    plen = check_int(prefix_length, "prefix_length", minimum=0)
    n = tree.num_nodes
    mask: list[list[bool]] = []
    for i in range(n):
        anc = set(ancestor_indices(tree, i))
        row = [True] * plen + [(j in anc) for j in range(n)]
        mask.append(row)
    return mask


def tree_positions(tree: DraftTree, prefix_length: int = 0) -> list[int]:
    """각 노드 토큰의 절대 위치 id = prefix_length + depth - 1 (같은 깊이는 같은 위치)."""
    plen = check_int(prefix_length, "prefix_length", minimum=0)
    return [plen + node.depth - 1 for node in tree.nodes]


def nodes_per_level(tree: DraftTree) -> list[int]:
    """깊이 1..max_depth의 노드 수."""
    if tree.num_nodes == 0:
        return []
    counts = [0] * tree.max_depth
    for node in tree.nodes:
        counts[node.depth - 1] += 1
    return counts


def tree_path_tokens(tree: DraftTree, node_id: int) -> list[int]:
    """root에서 node_id까지의 토큰열."""
    return [tree.nodes[i].token for i in ancestor_indices(tree, node_id)]


# ---------------------------------------------------------------------------
# 기대 토큰 수와 효율
# ---------------------------------------------------------------------------
def expected_tokens(accept_prob: float, gamma: int) -> float:
    """E[N] = Σ_{i=0}^{γ} a^i = (1 - a^(γ+1)) / (1 - a)  (a = 1이면 γ + 1)."""
    a = check_probability(accept_prob, "accept_prob")
    g = check_int(gamma, "gamma", minimum=1)
    if a >= 1.0:
        return float(g + 1)
    return (1.0 - a ** (g + 1)) / (1.0 - a)


def expected_tokens_heterogeneous(alphas: Sequence[float]) -> float:
    """자리별 수락률이 다를 때 E[N] = 1 + a_1 + a_1 a_2 + … + a_1…a_d."""
    total = 1.0
    prod = 1.0
    for i, value in enumerate(alphas):
        prod *= check_probability(value, f"alphas[{i}]")
        total += prod
    return total


def tokens_per_node(expected: float, nodes: int) -> float:
    """검증한 target 위치(노드) 하나당 내놓는 토큰 수 = E[N] / nodes."""
    e = _check_finite(expected, "expected")
    n = check_int(nodes, "nodes", minimum=1)
    if e <= 0.0:
        raise TreeSpecError("expected는 0보다 커야 합니다")
    return e / n


def tree_expected_tokens(accept_prob: float, depth: int) -> float:
    """분기 b인 완전 트리의 기대 토큰 수 — 깊이 d가 γ 역할을 하므로 공식은 같다."""
    return expected_tokens(accept_prob, depth)


# ---------------------------------------------------------------------------
# Typical acceptance (Medusa)
# ---------------------------------------------------------------------------
def typical_threshold(entropy_value: float, eps: float, delta: float) -> float:
    """문턱 = min(eps, delta · exp(-H(p)))."""
    h = _check_finite(entropy_value, "entropy")
    e = _check_finite(eps, "eps")
    d = _check_finite(delta, "delta")
    if h < 0.0 or e < 0.0 or d < 0.0:
        raise TreeSpecError("entropy·eps·delta는 0 이상이어야 합니다")
    return min(e, d * math.exp(-h))


def typical_accept_mask(p: Sequence[float], eps: float, delta: float) -> list[bool]:
    """p(x) ≥ threshold인 토큰을 수락한다고 표시한다(Medusa typical acceptance)."""
    dist = check_distribution(p, "p")
    threshold = typical_threshold(entropy(dist), eps, delta)
    return [value >= threshold for value in dist]


def typical_step_distribution(
    p: Sequence[float],
    q: Sequence[float],
    eps: float,
    delta: float,
    fallback: str = "sample",
) -> tuple[list[float], float]:
    """typical acceptance 한 스텝의 출력 분포와 수락률.

    x ~ q로 뽑은 토큰이 p(x) ≥ threshold이면 수락(그대로 출력). 거절하면
    fallback="sample"이면 target p에서, "argmax"이면 target argmax를 출력한다(단순화 모델).
    반환: (출력 분포, 수락률 a_typ).
    """
    p_list, q_list = check_pair(p, q)
    if fallback not in ("sample", "argmax"):
        raise TreeSpecError(f"fallback은 'sample' 또는 'argmax'여야 합니다 (받은 값: {fallback!r})")
    mask = typical_accept_mask(p_list, eps, delta)
    a_typ = sum(qi for qi, ok in zip(q_list, mask) if ok)
    if fallback == "sample":
        dist = [(qi if ok else 0.0) + (1.0 - a_typ) * pi for qi, ok, pi in zip(q_list, mask, p_list)]
    else:
        best = argmax(p_list)
        dist = [(qi if ok else 0.0) + ((1.0 - a_typ) if i == best else 0.0) for i, (qi, ok) in enumerate(zip(q_list, mask))]
    return dist, a_typ


def typical_tvd(p: Sequence[float], q: Sequence[float], eps: float, delta: float, fallback: str = "sample") -> tuple[float, float]:
    """(TVD(typical 출력, p), 수락률)을 함께 돌려준다."""
    dist, a_typ = typical_step_distribution(p, q, eps, delta, fallback)
    return total_variation(dist, p), a_typ


# ---------------------------------------------------------------------------
# 모델 규격 · 대역폭 / Roofline 산술
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ModelConfig:
    name: str
    params: int
    n_layers: int
    kv_heads: int
    head_dim: int

    def weight_bytes(self, bytes_per_param: float = 2.0) -> float:
        return self.params * float(bytes_per_param)

    def kv_bytes_per_token(self, bytes_per_param: float = 2.0) -> float:
        # K와 V 두 벌 × 층 × KV헤드 × head_dim × 바이트
        return 2.0 * self.n_layers * self.kv_heads * self.head_dim * float(bytes_per_param)


@dataclass(frozen=True)
class HardwareConfig:
    name: str
    bw_tbs: float  # HBM 대역폭 TB/s
    peak_tflops: float  # fp16 dense TFLOPs
    num_gpus: int = 1

    @property
    def aggregate_bw_tbs(self) -> float:
        return self.bw_tbs * self.num_gpus

    @property
    def aggregate_peak_tflops(self) -> float:
        return self.peak_tflops * self.num_gpus

    @property
    def ridge_point(self) -> float:
        """ridge point = peak FLOPs / BW (FLOPs per byte) — fp16 행렬-벡터에서 이 값만큼의
        토큰 위치까지가 메모리 바운드다(산술 강도 = 2·P FLOPs / 2·P bytes = 1 FLOP/byte)."""
        return self.aggregate_peak_tflops / self.aggregate_bw_tbs


def dense_transformer_params(
    d: int,
    layers: int,
    d_ff: int,
    heads: int,
    kv_heads: int,
    vocab: int,
    tied: bool = False,
    swiglu: bool = True,
    norm_mult: int = 4,
) -> int:
    """Day 15/16과 같은 규약의 파라미터 수(bias 없음, GQA, SwiGLU 3행렬, 층당 LayerNorm 4d)."""
    for value, name in ((d, "d"), (layers, "layers"), (d_ff, "d_ff"), (heads, "heads"), (kv_heads, "kv_heads"), (vocab, "vocab")):
        check_int(value, name, minimum=1)
    if d % heads != 0:
        raise TreeSpecError(f"d({d})가 heads({heads})로 나누어지지 않습니다")
    if kv_heads > heads:
        raise TreeSpecError("kv_heads는 heads보다 클 수 없습니다")
    d_head = d // heads
    d_kv = kv_heads * d_head
    attn = d * d + 2 * d * d_kv + d * d  # q, k, v, o
    ln = norm_mult * d  # 층당 LayerNorm 2개 × (weight + beta)
    ffn = (3 if swiglu else 2) * d * d_ff
    embed = vocab * d
    head = 0 if tied else vocab * d
    final_ln = 2 * d
    return embed + layers * (attn + ln + ffn) + head + final_ln


def memory_time_ms(
    model: ModelConfig,
    hw: HardwareConfig,
    batch: int = 1,
    positions: int = 1,
    context: int = 0,
    bytes_per_param: float = 2.0,
) -> float:
    """이번 패스가 HBM에서 읽는 바이트(가중치 + 배치·(컨텍스트+위치) KV) / BW."""
    check_int(batch, "batch", minimum=1)
    check_int(positions, "positions", minimum=1)
    check_int(context, "context", minimum=0)
    moved = model.weight_bytes(bytes_per_param) + batch * (context + positions) * model.kv_bytes_per_token(bytes_per_param)
    return moved / (hw.aggregate_bw_tbs * 1e12) * 1000.0


def compute_time_ms(
    model: ModelConfig, hw: HardwareConfig, batch: int = 1, positions: int = 1
) -> float:
    """이번 패스의 선형층 FLOPs ≈ 2·P·batch·positions / peak."""
    check_int(batch, "batch", minimum=1)
    check_int(positions, "positions", minimum=1)
    flops = 2.0 * model.params * batch * positions
    return flops / (hw.aggregate_peak_tflops * 1e12) * 1000.0


def pass_latency_ms(
    model: ModelConfig,
    hw: HardwareConfig,
    batch: int = 1,
    positions: int = 1,
    context: int = 0,
    bytes_per_param: float = 2.0,
) -> dict:
    """한 번의 target 패스 지연 = max(메모리 시간, 연산 시간)."""
    mem = memory_time_ms(model, hw, batch, positions, context, bytes_per_param)
    comp = compute_time_ms(model, hw, batch, positions)
    return {
        "memory_ms": mem,
        "compute_ms": comp,
        "latency_ms": max(mem, comp),
        "compute_bound": comp > mem,
    }


def memory_bound_batch_limit(
    model: ModelConfig,
    hw: HardwareConfig,
    positions: int,
    context: int = 0,
    max_batch: int = 4096,
    bytes_per_param: float = 2.0,
) -> int:
    """positions개 위치를 검증할 때 compute ≤ memory를 유지하는 최대 배치."""
    check_int(positions, "positions", minimum=1)
    best = 0
    for batch in range(1, max_batch + 1):
        res = pass_latency_ms(model, hw, batch, positions, context, bytes_per_param)
        if res["compute_bound"]:
            break
        best = batch
    return best


def speculative_pass(
    target: ModelConfig,
    draft: ModelConfig,
    hw: HardwareConfig,
    batch: int,
    gamma: int,
    accept_prob: float,
    context: int = 0,
    bytes_per_param: float = 2.0,
) -> dict:
    """배치 B·lookahead γ에서 roofline 기반 초당 토큰과 속도비.

    - target은 γ+1개 위치를 한 패스로 검증(가중치 1회 읽기 + (γ+1)·B 연산).
    - draft는 γ번 순차 패스(컨텍스트가 한 토큰씩 늘어난다고 보고 context+i 사용).
    - 기준선은 target 단독·1토큰 패스.
    """
    g = check_int(gamma, "gamma", minimum=1)
    e_n = expected_tokens(accept_prob, g)
    base = pass_latency_ms(target, hw, batch, 1, context, bytes_per_param)
    target_pass = pass_latency_ms(target, hw, batch, g + 1, context, bytes_per_param)
    draft_ms = 0.0
    for i in range(g):
        draft_ms += pass_latency_ms(draft, hw, batch, 1, context + i, bytes_per_param)["latency_ms"]
    total_ms = target_pass["latency_ms"] + draft_ms
    base_ms_per_token = base["latency_ms"] / batch
    spec_ms_per_token = total_ms / (batch * e_n)
    return {
        "gamma": g,
        "expected_tokens": e_n,
        "baseline_ms_per_token": base_ms_per_token,
        "target_pass_ms": target_pass["latency_ms"],
        "target_context_positions": g + 1,
        "target_compute_bound": target_pass["compute_bound"],
        "draft_ms_total": draft_ms,
        "spec_ms_per_token": spec_ms_per_token,
        "speedup": base_ms_per_token / spec_ms_per_token,
        "memory_bound_batch_limit": memory_bound_batch_limit(target, hw, g + 1, context, min(batch * 4, 4096), bytes_per_param),
    }
