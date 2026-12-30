"""Day 17 실험 — Speculative Decoding Part 2: 트리 검증 · typical acceptance · 엔트로피 · 대역폭 산술.

[1] 트리 검증의 무손실성 (`tree_verification`)
    - 후보 집합 C = top-b(q), 제안 분포 r = norm(q|C)로 제한해도
      한 노드의 출력 분포가 정확히 target p인지(오차 ~1e-16) 전 노드에서 확인.
    - 몬테카를로 100,000회로 경험 분포 TV와 "수락된 토큰만 모은 분포"의 편향도 측정.
    - tree attention 마스크: 각 노드가 접두사 + 자기 조상만 보고 형제·사촌은 못 보는지,
      위치 id가 깊이만의 함수인지, 형제 임베딩을 흔들어도 풀링이 변하지 않는지 확인.

[2] 트리 vs 선형 사슬 (`tree_vs_linear`)
    - 합성 (p, q) 쌍(어휘 32, 로짓 N(0,1.5²), draft = target + σ·N(0,1))에서
      분기 b=1,2,4,8,16,32의 top-b 제안 수락률 a_b.
    - 깊이 d=1..8에서 선형 사슬(Day 12: 전체 q에서 샘플한 토큰 제안, a_full)과
      트리의 E[N], target이 계산하는 위치(노드) 수, 위치당 토큰 E[N]/nodes.
    - 같은 위치 예산(4,8,16,32)에서 최선의 선형 vs 최선의 트리.
    - 메모리 바운드 지표(max E[N])와 연산 바운드 지표(max E[N]/nodes)의 최선 구조.

[3] 엔트로피 · 온도 · typical acceptance (`typical_and_entropy`)
    - 온도 T를 양쪽에 같이 적용하며 target 엔트로피 H(p)가 커질 때
      a_full(전체 분포 샘플 제안)과 a_1/a_4/a_8(top-b 후보 제안)이 어떻게 갈리는지.
    - draft 온도만 다른 불일치(T_d)에서의 수락률.
    - typical acceptance(threshold = min(eps, delta·exp(-H)))의 수락률·TVD 그리드,
      거절 시 argmax 대체 변형, draft 품질(σ)별 TVD와 "문턱 아래 target 질량".

[4] 7B/70B HBM 대역폭 바운드 산술 (`bandwidth_arithmetic`)
    - 규격: Llama 7B(6,738,681,856p), Llama 70B(68,977,967,104p), 1B draft(1,235,881,984p).
    - 하드웨어: H100 SXM, A100 80GB, RTX 4090. ridge point = peak_TFLOPs / BW_TBps.
    - 한 패스 지연 = max(가중치+KV 바이트 / BW, 2·P·배치·위치 / peak).
    - 쌍(7B+1B, 70B+7B, 70B+1B) × 수락률 α의 최적 γ·속도비·손익분기, 배치 효과, KV 바이트.

실행:
    python3 day17/experiment.py
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
import time

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:  # 스크립트로 단독 실행될 때 day12/day17을 찾기 위해
    sys.path.insert(0, _ROOT)

try:  # 패키지로 import 될 때
    from . import treespec as ts
except ImportError:  # 폴더 안에서 단독 실행될 때
    import treespec as ts  # type: ignore[no-redef]

RESULT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "day17_results.json")

# ---------------------------------------------------------------------------
# 실험 기본 설정
# ---------------------------------------------------------------------------
SEED = 2026
VOCAB = 32
PAIRS = 40
LOGIT_STD = 1.5

TREE_SIGMAS = (0.5, 1.0, 1.5)
TREE_BRANCHES = (1, 2, 4, 8, 16, 32)
TREE_DEPTHS = (1, 2, 3, 4, 5, 6, 7, 8)
TREE_SEED = 4242

ENTROPY_TEMPS = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0)
DRAFT_TEMPS = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0)
TYPICAL_EPS = (0.03, 0.09, 0.2, 0.4)
TYPICAL_DELTA = (0.1, 0.3, 1.0)
TYPICAL_DEFAULT = (0.09, 0.3)


# ---------------------------------------------------------------------------
# 도우미
# ---------------------------------------------------------------------------
def mean(values: list[float]) -> float:
    if not values:
        raise ValueError("빈 리스트의 평균은 없습니다")
    return sum(values) / len(values)


def std(values: list[float]) -> float:
    if not values:
        raise ValueError("빈 리스트의 표준편차는 없습니다")
    if len(values) == 1:
        return 0.0
    mu = mean(values)
    return math.sqrt(sum((v - mu) ** 2 for v in values) / len(values))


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


def save_results(payload: dict, path: str = RESULT_PATH) -> str:
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(_clean(payload), handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    return path


def load_results(path: str = RESULT_PATH) -> dict:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def randn_list(n: int, rng: random.Random, std_dev: float = 1.0) -> list[float]:
    return [rng.gauss(0.0, std_dev) for _ in range(n)]


def make_pair(
    vocab: int, sigma: float, rng: random.Random, logit_std: float = LOGIT_STD
) -> tuple[list[float], list[float]]:
    """target p = softmax(z), draft q = softmax(z + σ·N(0,1))."""
    z = randn_list(vocab, rng, logit_std)
    noise = randn_list(vocab, rng, 1.0)
    q_logits = [zi + sigma * ni for zi, ni in zip(z, noise)]
    return ts.softmax(z), ts.softmax(q_logits)


# ---------------------------------------------------------------------------
# [1] 트리 검증의 무손실성 · tree attention
# ---------------------------------------------------------------------------
def tree_verification_experiment(
    cases: int = 12,
    vocab: int = 8,
    depth: int = 3,
    seed: int = SEED,
    mc_draws: int = 100_000,
    mc_seed: int = 17,
) -> dict:
    """제한 제안 분포 r = norm(q|C)에서도 노드별 출력 분포가 정확히 p인지 확인한다."""
    sigmas = (0.25, 0.5, 1.0, 1.5)
    branches = (2, 4)

    max_dist_error = 0.0
    max_acceptance_error = 0.0
    accepted_only_tvds: list[float] = []
    nodes_checked = 0
    per_case = []

    for case in range(cases):
        rng = random.Random(seed + case)
        sigma = sigmas[case % len(sigmas)]
        branch = branches[case % len(branches)]

        # 각 노드마다 독립적인 (p, q)를 뽑아 트리 깊이만큼 자식을 만든다.
        frontier_pq = [(None, make_pair(vocab, sigma, rng))]  # (parent_id, (p, q))
        node_id = 0
        case_max_error = 0.0
        for level in range(1, depth + 1):
            next_frontier = []
            for parent_id, (p, q) in frontier_pq:
                # 노드 자체의 분포는 부모가 정해 준다(첫 레벨은 root의 p, q).
                candidates = ts.top_k_candidates(q, min(branch, vocab))
                r = ts.restricted_proposal(q, candidates)
                exact = ts.exact_step_distribution(p, r)
                err = max(abs(a - b) for a, b in zip(exact, p))
                case_max_error = max(case_max_error, err)
                max_dist_error = max(max_dist_error, err)
                a = ts.acceptance_with_proposal(p, r)
                max_acceptance_error = max(
                    max_acceptance_error, abs(a - (1.0 - ts.total_variation(p, r)))
                )
                only = ts.accepted_only_distribution(p, r)
                accepted_only_tvds.append(ts.total_variation(only, p))
                nodes_checked += 1
                # 자식 노드들의 분포는 새로 뽑는다(자식이 다음 레벨의 부모가 된다).
                for _c in candidates:
                    next_frontier.append((node_id, make_pair(vocab, sigma, rng)))
                    node_id += 1
            frontier_pq = next_frontier
        per_case.append({"sigma": sigma, "branching": branch, "max_dist_error": case_max_error})

    # 몬테카를로: 대표 쌍 하나에서 경험 분포와 "수락만 모은" 편향을 잰다
    rng_mc = random.Random(seed + 777)
    p_mc, q_mc = make_pair(vocab, 1.0, rng_mc)
    branch_mc = 3
    r_mc = ts.restricted_proposal(q_mc, ts.top_k_candidates(q_mc, branch_mc))
    a_mc = ts.acceptance_with_proposal(p_mc, r_mc)
    rng_draw = random.Random(mc_seed)
    counts = [0] * vocab
    acc_only_counts = [0] * vocab
    accepted = 0
    for _ in range(mc_draws):
        token, ok = ts.rejection_step(p_mc, r_mc, rng_draw)
        counts[token] += 1
        if ok:
            accepted += 1
            acc_only_counts[token] += 1
    empirical = [c / mc_draws for c in counts]
    acc_total = sum(acc_only_counts)
    accepted_only_emp = [c / acc_total for c in acc_only_counts]

    # 트리 구조 · tree attention
    structures = {}
    for name, tree in (
        ("full_b2_d3", ts.build_full_tree(2, 3)),
        ("full_b4_d2", ts.build_full_tree(4, 2)),
        ("linear_g4", ts.build_linear_tree([1, 2, 3, 4])),
    ):
        mask = ts.tree_attention_mask(tree, prefix_length=3)
        positions = ts.tree_positions(tree, prefix_length=3)
        row_counts = [sum(row) for row in mask]
        sibling_leaks = 0
        for i in range(tree.num_nodes):
            anc = set(ts.ancestor_indices(tree, i))
            for j in range(tree.num_nodes):
                visible = mask[i][3 + j]
                if visible and j not in anc:
                    sibling_leaks += 1
        structures[name] = {
            "num_nodes": tree.num_nodes,
            "max_depth": tree.max_depth,
            "nodes_per_level": ts.nodes_per_level(tree),
            "mask_shape": [len(mask), len(mask[0])],
            "mask_row_ones": row_counts,
            "mask_expected_row_ones": [3 + node.depth for node in tree.nodes],
            "non_ancestor_visible": sibling_leaks,
            "positions": positions,
            "distinct_positions": len(set(positions)),
            "children_of_root": list(tree.children[0]) if tree.num_nodes else [],
        }

    # toy 어텐션 풀링으로 형제 격리 확인: 노드 표현 = 조상+접두사 평균
    tree = ts.build_full_tree(3, 3)
    mask = ts.tree_attention_mask(tree, prefix_length=2)
    rng_emb = random.Random(seed + 99)
    prefix_emb = randn_list(2, rng_emb, 1.0)
    node_emb = randn_list(tree.num_nodes, rng_emb, 1.0)

    def pooled(mask_rows: list[list[bool]], pref: list[float], emb: list[float]) -> list[float]:
        values = pref + emb
        out = []
        for row in mask_rows:
            seen = [v for v, flag in zip(values, row) if flag]
            out.append(sum(seen) / len(seen))
        return out

    base = pooled(mask, prefix_emb, node_emb)
    sibling = tree.children[0][0]  # 노드 0의 형제 = 노드 1
    target_node = tree.children[0][1]
    emb_mod = list(node_emb)
    emb_mod[sibling] += 5.0
    sib_diff = abs(pooled(mask, prefix_emb, emb_mod)[target_node] - base[target_node])
    emb_mod2 = list(node_emb)
    emb_mod2[target_node] += 5.0
    self_diff = abs(pooled(mask, prefix_emb, emb_mod2)[target_node] - base[target_node])

    return {
        "config": {
            "cases": cases,
            "vocab": vocab,
            "depth": depth,
            "sigmas": list(sigmas),
            "branches": list(branches),
            "mc_draws": mc_draws,
        },
        "exactness": {
            "nodes_checked": nodes_checked,
            "max_dist_error": max_dist_error,
            "max_acceptance_identity_error": max_acceptance_error,
            "mean_accepted_only_tvd": mean(accepted_only_tvds),
            "max_accepted_only_tvd": max(accepted_only_tvds),
            "per_case": per_case,
        },
        "monte_carlo": {
            "vocab": vocab,
            "branching": branch_mc,
            "draws": mc_draws,
            "accept_prob_theory": a_mc,
            "empirical_accept_rate": accepted / mc_draws,
            "tvd_output_vs_p": ts.total_variation(empirical, p_mc),
            "tvd_accepted_only_vs_p": ts.total_variation(accepted_only_emp, p_mc),
            "target_p": p_mc,
            "proposal_r": r_mc,
            "empirical_output": empirical,
        },
        "tree_structure": structures,
        "attention_isolation": {
            "sibling_perturb_diff": sib_diff,
            "self_perturb_diff": self_diff,
            "prefix_length": 2,
        },
    }


# ---------------------------------------------------------------------------
# [2] 트리 vs 선형 사슬
# ---------------------------------------------------------------------------
def tree_vs_linear_experiment(
    vocab: int = VOCAB,
    pairs: int = PAIRS,
    sigmas: tuple[float, ...] = TREE_SIGMAS,
    branches: tuple[int, ...] = TREE_BRANCHES,
    depths: tuple[int, ...] = TREE_DEPTHS,
    seed: int = TREE_SEED,
) -> dict:
    acceptance_table: dict[str, list[dict]] = {}
    pair_alphas: dict[tuple[float, int], list[float]] = {}
    pair_alpha_full: dict[float, list[float]] = {}
    max_full_vocab_diff = 0.0

    for sigma in sigmas:
        rng = random.Random(seed + int(round(sigma * 100)))
        all_pq = [make_pair(vocab, sigma, rng) for _ in range(pairs)]
        alphas: dict[int, list[float]] = {b: [] for b in branches}
        fulls: list[float] = []
        for p, q in all_pq:
            a_full = ts.acceptance_with_proposal(p, q)
            fulls.append(a_full)
            for b in branches:
                if b > vocab:
                    continue
                r = ts.restricted_proposal(q, ts.top_k_candidates(q, b))
                alphas[b].append(ts.acceptance_with_proposal(p, r))
        pair_alpha_full[sigma] = fulls
        for b in branches:
            if b > vocab:
                continue
            pair_alphas[(sigma, b)] = alphas[b]
        # b = vocab이면 r = q → a_b == a_full 이어야 한다
        if vocab in alphas:
            max_full_vocab_diff = max(
                max_full_vocab_diff,
                max(abs(a - b) for a, b in zip(alphas[vocab], fulls)),
            )
        acceptance_table[f"{sigma}"] = [
            {
                "b": b,
                "alpha_mean": mean(alphas[b]),
                "alpha_std": std(alphas[b]),
                "alpha_min": min(alphas[b]),
                "alpha_max": max(alphas[b]),
            }
            for b in branches
            if b <= vocab
        ]

    # 깊이 곡선 (σ=1.0)
    sigma_main = 1.0
    fulls = pair_alpha_full[sigma_main]
    curve: dict[str, list[dict]] = {"linear": []}
    for d in depths:
        e_n = mean([ts.expected_tokens(a, d) for a in fulls])
        curve["linear"].append(
            {
                "depth": d,
                "alpha": mean(fulls),
                "expected_tokens": e_n,
                "nodes": d,
                "tokens_per_node": e_n / d,
            }
        )
    for b in branches:
        if b == 1 or b > vocab:
            continue
        key = f"tree_b{b}"
        curve[key] = []
        for d in depths:
            e_n = mean([ts.expected_tokens(a, d) for a in pair_alphas[(sigma_main, b)]])
            nodes = ts.tree_node_count(b, d)
            curve[key].append(
                {
                    "depth": d,
                    "alpha": mean(pair_alphas[(sigma_main, b)]),
                    "expected_tokens": e_n,
                    "nodes": nodes,
                    "tokens_per_node": e_n / nodes,
                }
            )
    # b=1(최빈 후보 1개)은 "탐욕 후보 사슬"로 따로
    curve["tree_b1"] = []
    for d in depths:
        e_n = mean([ts.expected_tokens(a, d) for a in pair_alphas[(sigma_main, 1)]])
        nodes = ts.tree_node_count(1, d)
        curve["tree_b1"].append(
            {
                "depth": d,
                "alpha": mean(pair_alphas[(sigma_main, 1)]),
                "expected_tokens": e_n,
                "nodes": nodes,
                "tokens_per_node": e_n / nodes,
            }
        )

    # 같은 위치 예산에서 최선의 선형(γ=d, a_full) vs 최선의 트리(노드 수 ≤ 예산)
    equal_budget = []
    for budget in (4, 8, 16, 32):
        d_lin = min(budget, max(depths))
        e_lin = mean([ts.expected_tokens(a, min(d_lin, max(depths))) for a in fulls])
        e_greedy = mean([ts.expected_tokens(a, min(budget, max(depths))) for a in pair_alphas[(sigma_main, 1)]])
        best_tree = None
        for b in branches:
            if b > vocab:
                continue
            for d in depths:
                nodes = ts.tree_node_count(b, d)
                if nodes <= budget:
                    e_n = mean([ts.expected_tokens(a, d) for a in pair_alphas[(sigma_main, b)]])
                    if best_tree is None or e_n > best_tree["expected_tokens"]:
                        best_tree = {
                            "branching": b,
                            "depth": d,
                            "nodes": nodes,
                            "expected_tokens": e_n,
                            "tokens_per_node": e_n / nodes,
                        }
        equal_budget.append(
            {
                "budget": budget,
                "linear": {
                    "depth": d_lin,
                    "nodes": d_lin,
                    "expected_tokens": e_lin,
                    "tokens_per_node": e_lin / d_lin,
                },
                "greedy_chain_b1": {
                    "depth": min(budget, max(depths)),
                    "nodes": min(budget, max(depths)),
                    "expected_tokens": e_greedy,
                    "tokens_per_node": e_greedy / min(budget, max(depths)),
                },
                "best_tree": best_tree,
            }
        )

    # 메모리 바운드(위치가 공짜) vs 연산 바운드(위치당 효율) 최선 — 트리는 노드 256개 이내만
    max_tree_nodes = 256
    best_mem_linear = max(curve["linear"], key=lambda row: row["expected_tokens"])
    best_greedy_chain = max(curve["tree_b1"], key=lambda row: row["expected_tokens"])
    realistic = [
        row | {"family": key}
        for key, rows in curve.items()
        if key.startswith("tree_b") and key != "tree_b1"
        for row in rows
        if row["nodes"] <= max_tree_nodes
    ]
    best_mem_tree = max(realistic, key=lambda row: row["expected_tokens"])
    best_cmp_linear = max(curve["linear"], key=lambda row: row["tokens_per_node"])
    best_cmp_greedy = max(curve["tree_b1"], key=lambda row: row["tokens_per_node"])
    best_cmp_tree = max(realistic, key=lambda row: row["tokens_per_node"])

    # 이론 상한 1/(1-a)
    asymptote = {
        f"tree_b{b}": 1.0 / (1.0 - mean(pair_alphas[(sigma_main, b)]))
        for b in branches
        if b <= vocab
    }
    asymptote["linear_full_q"] = 1.0 / (1.0 - mean(fulls))

    return {
        "config": {
            "vocab": vocab,
            "pairs": pairs,
            "sigmas": list(sigmas),
            "branches": list(branches),
            "depths": list(depths),
            "logit_std": LOGIT_STD,
            "seed": seed,
        },
        "acceptance_by_branching": acceptance_table,
        "max_full_vocab_identity_error": max_full_vocab_diff,
        "alpha_full_by_sigma": {f"{s}": mean(pair_alpha_full[s]) for s in sigmas},
        "depth_curve_sigma1": curve,
        "equal_budget": equal_budget,
        "best": {
            "max_tree_nodes": max_tree_nodes,
            "memory_bound_linear": best_mem_linear,
            "memory_bound_tree": best_mem_tree,
            "memory_bound_greedy_chain": best_greedy_chain,
            "compute_bound_linear": best_cmp_linear,
            "compute_bound_tree": best_cmp_tree,
            "compute_bound_greedy_chain": best_cmp_greedy,
        },
        "asymptote_expected_tokens": asymptote,
    }


# ---------------------------------------------------------------------------
# [3] 엔트로피 · 온도 · typical acceptance
# ---------------------------------------------------------------------------
def typical_and_entropy_experiment(
    vocab: int = VOCAB,
    pairs: int = PAIRS,
    seed: int = 999,
    mc_seed: int = 5,
) -> dict:
    # (a) 온도를 양쪽에 같이 적용하며 target 엔트로피를 바꾼다
    entropy_sweep = []
    for T in ENTROPY_TEMPS:
        rng = random.Random(seed + int(round(T * 100)))
        hs, a_full, a1, a4, a8, a_typ, tvd_typ = [], [], [], [], [], [], []
        for _ in range(pairs):
            z = randn_list(vocab, rng, LOGIT_STD)
            noise = randn_list(vocab, rng, 1.0)
            p = ts.softmax([zi / T for zi in z])
            q = ts.softmax([(zi + ni) / T for zi, ni in zip(z, noise)])
            hs.append(ts.entropy(p))
            a_full.append(ts.acceptance_with_proposal(p, q))
            for b, bucket in ((1, a1), (4, a4), (8, a8)):
                r = ts.restricted_proposal(q, ts.top_k_candidates(q, b))
                bucket.append(ts.acceptance_with_proposal(p, r))
            tvd, at = ts.typical_tvd(p, q, TYPICAL_DEFAULT[0], TYPICAL_DEFAULT[1], "sample")
            a_typ.append(at)
            tvd_typ.append(tvd)
        entropy_sweep.append(
            {
                "temperature": T,
                "entropy": mean(hs),
                "normalized_entropy": mean(hs) / math.log(vocab),
                "alpha_full": mean(a_full),
                "alpha_top1": mean(a1),
                "alpha_top4": mean(a4),
                "alpha_top8": mean(a8),
                "typical_accept": mean(a_typ),
                "typical_tvd": mean(tvd_typ),
            }
        )

    # (b) target은 T=1, draft만 온도를 바꾼 불일치
    mismatch = []
    for Td in DRAFT_TEMPS:
        rng = random.Random(seed + 500 + int(round(Td * 100)))
        buckets: dict[int, list[float]] = {b: [] for b in (1, 4, 8, 16, 32)}
        fulls = []
        kls = []
        for _ in range(pairs):
            z = randn_list(vocab, rng, LOGIT_STD)
            p = ts.softmax(z)
            q = ts.softmax([zi / Td for zi in z])
            fulls.append(ts.acceptance_with_proposal(p, q))
            kls.append(ts.kl_divergence(p, q))
            for b in buckets:
                r = ts.restricted_proposal(q, ts.top_k_candidates(q, min(b, vocab)))
                buckets[b].append(ts.acceptance_with_proposal(p, r))
        mismatch.append(
            {
                "draft_temperature": Td,
                "kl_pq": mean(kls),
                "alpha_full": mean(fulls),
                "alpha_top1": mean(buckets[1]),
                "alpha_top4": mean(buckets[4]),
                "alpha_top8": mean(buckets[8]),
                "alpha_top16": mean(buckets[16]),
                "alpha_top32": mean(buckets[32]),
            }
        )

    # (c) typical acceptance (eps, delta) 그리드 — T=1, σ=1.0 쌍
    rng_c = random.Random(seed + 1000)
    pairs_t1 = [make_pair(vocab, 1.0, rng_c) for _ in range(pairs)]
    lossless_a = mean([ts.acceptance_with_proposal(p, q) for p, q in pairs_t1])
    lossless_e = mean([ts.expected_tokens(ts.acceptance_with_proposal(p, q), 4) for p, q in pairs_t1])
    typical_grid = []
    for eps in TYPICAL_EPS:
        for delta in TYPICAL_DELTA:
            accs, tvds, overs, e_ns = [], [], [], []
            for p, q in pairs_t1:
                dist, a_typ = ts.typical_step_distribution(p, q, eps, delta, "sample")
                mask = ts.typical_accept_mask(p, eps, delta)
                accs.append(a_typ)
                tvds.append(ts.total_variation(dist, p))
                overs.append(sum(qi for qi, ok, pi in zip(q, mask, p) if ok and pi < qi))
                e_ns.append(ts.expected_tokens(a_typ, 4))
            typical_grid.append(
                {
                    "eps": eps,
                    "delta": delta,
                    "accept_mean": mean(accs),
                    "tvd_mean": mean(tvds),
                    "tvd_max": max(tvds),
                    "over_accept_mass": mean(overs),
                    "expected_tokens_gamma4": mean(e_ns),
                }
            )
    argmax_accs, argmax_tvds = [], []
    for p, q in pairs_t1:
        dist, a_typ = ts.typical_step_distribution(p, q, TYPICAL_DEFAULT[0], TYPICAL_DEFAULT[1], "argmax")
        argmax_accs.append(a_typ)
        argmax_tvds.append(ts.total_variation(dist, p))

    # (d) draft 품질(σ)별 typical acceptance
    by_draft_quality = []
    for sigma in (0.05, 0.25, 0.5, 1.0):
        rng_q = random.Random(seed + 2000 + int(round(sigma * 100)))
        alphas, accs, tvds, rej = [], [], [], []
        for _ in range(pairs):
            p, q = make_pair(vocab, sigma, rng_q)
            alphas.append(ts.acceptance_with_proposal(p, q))
            th = ts.typical_threshold(ts.entropy(p), TYPICAL_DEFAULT[0], TYPICAL_DEFAULT[1])
            rej.append(sum(pi for pi in p if pi < th))
            tvd, a_typ = ts.typical_tvd(p, q, TYPICAL_DEFAULT[0], TYPICAL_DEFAULT[1], "sample")
            accs.append(a_typ)
            tvds.append(tvd)
        by_draft_quality.append(
            {
                "sigma": sigma,
                "alpha_full": mean(alphas),
                "typical_accept": mean(accs),
                "typical_tvd": mean(tvds),
                "rejected_target_mass": mean(rej),
            }
        )

    # (e) 몬테카를로로 typical acceptance의 출력 분포를 한 예시에서 확인
    p0, q0 = pairs_t1[0]
    rng_mc = random.Random(mc_seed)
    mask0 = ts.typical_accept_mask(p0, TYPICAL_DEFAULT[0], TYPICAL_DEFAULT[1])
    th0 = ts.typical_threshold(ts.entropy(p0), TYPICAL_DEFAULT[0], TYPICAL_DEFAULT[1])
    draws = 50_000
    counts = [0] * vocab
    acc_n = 0
    for _ in range(draws):
        tok = ts.sample_from_probs(q0, rng_mc)
        if mask0[tok]:
            counts[tok] += 1
            acc_n += 1
        else:
            tok2 = ts.sample_from_probs(p0, rng_mc)
            counts[tok2] += 1
    emp = [c / draws for c in counts]
    exact_dist, a0 = ts.typical_step_distribution(p0, q0, TYPICAL_DEFAULT[0], TYPICAL_DEFAULT[1], "sample")

    return {
        "config": {
            "vocab": vocab,
            "pairs": pairs,
            "entropy_temps": list(ENTROPY_TEMPS),
            "draft_temps": list(DRAFT_TEMPS),
            "typical_default": list(TYPICAL_DEFAULT),
            "seed": seed,
        },
        "entropy_sweep": entropy_sweep,
        "draft_temperature_mismatch": mismatch,
        "typical_grid": typical_grid,
        "lossless_reference": {
            "accept_mean": lossless_a,
            "expected_tokens_gamma4": lossless_e,
            "tvd": 0.0,
        },
        "typical_argmax_fallback": {
            "eps": TYPICAL_DEFAULT[0],
            "delta": TYPICAL_DEFAULT[1],
            "accept_mean": mean(argmax_accs),
            "tvd_mean": mean(argmax_tvds),
        },
        "by_draft_quality": by_draft_quality,
        "typical_monte_carlo": {
            "draws": draws,
            "threshold": th0,
            "entropy": ts.entropy(p0),
            "accept_theory": a0,
            "accept_empirical": acc_n / draws,
            "tvd_exact_vs_p": ts.total_variation(exact_dist, p0),
            "tvd_empirical_vs_exact": ts.total_variation(emp, exact_dist),
            "tvd_empirical_vs_p": ts.total_variation(emp, p0),
            "target_p": p0,
            "exact_dist": exact_dist,
            "empirical_dist": emp,
        },
    }


# ---------------------------------------------------------------------------
# [4] 7B/70B HBM 대역폭 바운드 산술
# ---------------------------------------------------------------------------
def build_models_and_hardware() -> tuple[dict[str, ts.ModelConfig], dict[str, ts.HardwareConfig]]:
    models = {
        "llama_7b": ts.ModelConfig(
            name="llama_7b",
            params=ts.dense_transformer_params(4096, 32, 11008, 32, 32, 32000, False, True),
            n_layers=32,
            kv_heads=32,
            head_dim=128,
        ),
        "llama_70b": ts.ModelConfig(
            name="llama_70b",
            params=ts.dense_transformer_params(8192, 80, 28672, 64, 8, 32000, False, True),
            n_layers=80,
            kv_heads=8,
            head_dim=128,
        ),
        "llama_1b": ts.ModelConfig(
            name="llama_1b",
            params=ts.dense_transformer_params(2048, 16, 8192, 32, 8, 128256, True, True),
            n_layers=16,
            kv_heads=8,
            head_dim=64,
        ),
    }
    hardware = {
        "h100": ts.HardwareConfig("H100 SXM", 3.35, 989.4, 1),
        "h100x2": ts.HardwareConfig("H100 SXM ×2 (TP=2)", 3.35, 989.4, 2),
        "a100x2": ts.HardwareConfig("A100 80GB ×2 (TP=2)", 2.039, 312.0, 2),
        "rtx4090": ts.HardwareConfig("RTX 4090", 1.008, 165.2, 1),
    }
    return models, hardware


def bandwidth_arithmetic_experiment() -> dict:
    models, hw = build_models_and_hardware()
    m7, m70, m1 = models["llama_7b"], models["llama_70b"], models["llama_1b"]

    # (a) 모델 규격
    model_rows = []
    for model, hw_key in ((m7, "h100"), (m70, "h100x2"), (m1, "h100")):
        h = hw[hw_key]
        base = ts.pass_latency_ms(model, h, 1, 1, 0)
        kv = model.kv_bytes_per_token(2.0)
        model_rows.append(
            {
                "name": model.name,
                "params": model.params,
                "weight_gb_fp16": model.weight_bytes(2.0) / 1e9,
                "weight_gib_fp16": model.weight_bytes(2.0) / 2**30,
                "kv_kib_per_token": kv / 1024.0,
                "kv_gib_ctx2048_batch32": 32 * 2048 * kv / 2**30,
                "kv_over_weight_ctx2048_batch32": 32 * 2048 * kv / model.weight_bytes(2.0),
                "kv_over_weight_ctx2048_batch1": 2048 * kv / model.weight_bytes(2.0),
                "hardware": h.name,
                "baseline_ms_per_token": base["latency_ms"],
                "baseline_tokens_per_s": 1000.0 / base["latency_ms"],
                "baseline_compute_bound": base["compute_bound"],
                "memory_ms": base["memory_ms"],
                "compute_ms": base["compute_ms"],
            }
        )
    # 4비트 가중치(0.5 B/param) 70B를 H100 1장에 올린 가정
    int4_70b_gb = m70.params * 0.5 / 1e9
    int4_70b_ms = int4_70b_gb / (hw["h100"].aggregate_bw_tbs * 1e3) * 1000.0

    # (b) 하드웨어 roofline
    hw_rows = []
    for key, h in hw.items():
        hw_rows.append(
            {
                "key": key,
                "name": h.name,
                "bw_tbs_aggregate": h.aggregate_bw_tbs,
                "peak_tflops_aggregate": h.aggregate_peak_tflops,
                "ridge_point_positions": h.ridge_point,
                "memory_ms_7b_one_position": ts.memory_time_ms(m7, h, 1, 1, 0),
                "compute_ms_7b_one_position": ts.compute_time_ms(m7, h, 1, 1),
                "baseline_ms_7b": ts.pass_latency_ms(m7, h, 1, 1, 0)["latency_ms"],
            }
        )

    # (c) roofline 곡선 (그림용): 위치 L에 따른 target 패스 지연
    positions_grid = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
    roofline_curves = {}
    for label, model, h, batch in (
        ("7b_h100_b1", m7, hw["h100"], 1),
        ("7b_h100_b64", m7, hw["h100"], 64),
        ("70b_h100x2_b1", m70, hw["h100x2"], 1),
        ("70b_h100x2_b64", m70, hw["h100x2"], 64),
    ):
        rows = []
        for pos in positions_grid:
            res = ts.pass_latency_ms(model, h, batch, pos, 0)
            rows.append(
                {
                    "positions": pos,
                    "latency_ms": res["latency_ms"],
                    "memory_ms": res["memory_ms"],
                    "compute_ms": res["compute_ms"],
                    "compute_bound": res["compute_bound"],
                }
            )
        roofline_curves[label] = rows

    # (d) 쌍별 최적 γ · 속도비
    pairs_def = [
        ("7b+1b", m7, m1, hw["h100"]),
        ("70b+7b", m70, m7, hw["h100x2"]),
        ("70b+1b", m70, m1, hw["h100x2"]),
    ]
    speedup_pairs = []
    speedup_curve_alpha07 = {}
    for label, target, draft, h in pairs_def:
        r_param = draft.params / target.params
        base = ts.pass_latency_ms(target, h, 1, 1, 0)
        entry = {
            "pair": label,
            "target": target.name,
            "draft": draft.name,
            "hardware": h.name,
            "r_params": r_param,
            "baseline_ms_per_token": base["latency_ms"],
            "baseline_tokens_per_s": 1000.0 / base["latency_ms"],
            "by_alpha": {},
        }
        for alpha in (0.5, 0.7, 0.9):
            best = None
            for g in range(1, 33):
                res = ts.speculative_pass(target, draft, h, 1, g, alpha, 0)
                if best is None or res["speedup"] > best["speedup"]:
                    best = {"gamma": g, **res}
            gamma4 = ts.speculative_pass(target, draft, h, 1, 4, alpha, 0)
            entry["by_alpha"][f"{alpha}"] = {
                "best_gamma": best["gamma"],
                "best_speedup": best["speedup"],
                "best_expected_tokens": best["expected_tokens"],
                "best_tokens_per_s": 1000.0 / best["spec_ms_per_token"],
                "tokens_per_s_gamma4": 1000.0 / gamma4["spec_ms_per_token"],
                "expected_tokens_gamma4": gamma4["expected_tokens"],
                "breakeven_r_gamma4": (gamma4["expected_tokens"] - 1.0) / 4.0,
                "target_compute_bound_best": best["target_compute_bound"],
            }
            if alpha == 0.7:
                speedup_curve_alpha07[label] = [
                    {
                        "gamma": g,
                        "speedup": ts.speculative_pass(target, draft, h, 1, g, alpha, 0)["speedup"],
                        "expected_tokens": ts.expected_tokens(alpha, g),
                    }
                    for g in range(1, 17)
                ]
        speedup_pairs.append(entry)

    # (e) 배치 효과 — 검증 위치(γ+1)·배치가 ridge를 넘으면 연산 바운드
    batch_effect = []
    for label, target, draft, h in (
        ("7b+1b", m7, m1, hw["h100"]),
        ("70b+1b", m70, m1, hw["h100x2"]),
    ):
        for gamma in (4, 8):
            limit = ts.memory_bound_batch_limit(target, h, gamma + 1, 0)
            rows = []
            for batch in (1, 8, 16, 32, 64, 128):
                res = ts.speculative_pass(target, draft, h, batch, gamma, 0.7, 0)
                rows.append(
                    {
                        "batch": batch,
                        "speedup": res["speedup"],
                        "target_compute_bound": res["target_compute_bound"],
                        "target_pass_ms": res["target_pass_ms"],
                        "draft_ms_total": res["draft_ms_total"],
                        "spec_tokens_per_s": 1000.0 / res["spec_ms_per_token"],
                        "baseline_tokens_per_s": 1000.0 / res["baseline_ms_per_token"],
                    }
                )
            batch_effect.append(
                {
                    "pair": label,
                    "gamma": gamma,
                    "positions_per_sequence": gamma + 1,
                    "memory_bound_batch_limit": limit,
                    "rows": rows,
                }
            )

    # (f) KV 캐시 산술
    kv_rows = []
    for model in (m7, m70):
        kv = model.kv_bytes_per_token(2.0)
        kv_rows.append(
            {
                "name": model.name,
                "kv_bytes_per_token": kv,
                "kv_kib_per_token": kv / 1024.0,
                "weight_bytes": model.weight_bytes(2.0),
                "kv_read_ctx2048_batch1_mib": 2048 * kv / 2**20,
                "kv_read_ratio_ctx2048_batch1": 2048 * kv / model.weight_bytes(2.0),
                "kv_memory_ctx2048_batch32_gib": 32 * 2048 * kv / 2**30,
                "weight_gib": model.weight_bytes(2.0) / 2**30,
                "extra_kv_bytes_gamma8_vs_weight": 8 * kv / model.weight_bytes(2.0),
            }
        )

    return {
        "models": model_rows,
        "int4_70b": {
            "weight_gb": int4_70b_gb,
            "h100_single_ms_per_token": int4_70b_ms,
            "h100_single_tokens_per_s": 1000.0 / int4_70b_ms,
        },
        "hardware": hw_rows,
        "roofline_curves": roofline_curves,
        "speedup_pairs": speedup_pairs,
        "speedup_curve_alpha07": speedup_curve_alpha07,
        "batch_effect": batch_effect,
        "kv_cache": kv_rows,
    }


# ---------------------------------------------------------------------------
# 전체 실행
# ---------------------------------------------------------------------------
def main() -> dict[str, object]:
    t0 = time.perf_counter()
    data: dict[str, object] = {
        "meta": {
            "day": 17,
            "title": "Speculative Decoding Part 2 — tree verification, typical acceptance, bandwidth arithmetic",
            "date": "2026-12-30",
        }
    }

    t = time.perf_counter()
    data["tree_verification"] = tree_verification_experiment()
    print(f"[1] tree_verification: {time.perf_counter() - t:.2f}s")

    t = time.perf_counter()
    data["tree_vs_linear"] = tree_vs_linear_experiment()
    print(f"[2] tree_vs_linear: {time.perf_counter() - t:.2f}s")

    t = time.perf_counter()
    data["typical_and_entropy"] = typical_and_entropy_experiment()
    print(f"[3] typical_and_entropy: {time.perf_counter() - t:.2f}s")

    t = time.perf_counter()
    data["bandwidth_arithmetic"] = bandwidth_arithmetic_experiment()
    print(f"[4] bandwidth_arithmetic: {time.perf_counter() - t:.2f}s")

    save_results(data)
    print(f"saved: {RESULT_PATH}  total {time.perf_counter() - t0:.2f}s")
    return data


if __name__ == "__main__":
    main()
