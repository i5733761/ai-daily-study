"""Day 07 - 미니 Autoregressive Transformer(GPT)와 KV Cache를 직접 구현한다.

Day 06까지 만든 Transformer Stack(Pre-LN 블록 + causal 마스크)은 시퀀스 하나를
한 번에 통과시켜 각 위치의 표현을 내놓는다. 이를 **다음 토큰 예측(next-token
prediction)** 언어 모델로 완성하려면 세 조각이 더 필요하다.

    입력: 토큰 ID -> 토큰 임베딩 + 사인·코사인 위치 인코딩
    본체: TransformerStack(depth, causal=True)  (Day 06, Pre-LN, GELU, GELU_tanh, tanh, ReLU)
    출력: 마지막 LayerNorm 표현 -> LM Head(선형 투영) -> 어휘 크기 logits

    P(x_{t+1} | x_0 ... x_t) = softmax(LM Head(hidden_t))

학습은 각 위치 t에서 다음 토큰 x_{t+1}을 맞히는 교차 엔트로피 손실로 한다.

    loss = -(1/n) sum_t log softmax(logits_t)[x_{t+1}]
    dLogits_t = (softmax(logits_t) - onehot(x_{t+1})) / n

추론(생성)은 한 토큰씩 이어 붙이며 같은 forward를 반복한다. 매 스텝 전체 접두사를
다시 계산하면 O(T^2)의 어텐션 비용이 다시 들지만, **KV Cache**를 쓰면 지난 토큰들의
Key·Value를 층/헤드별로 저장해 두고 새 토큰의 Q만 계산해 캐시 전체와 비교한다.

    KVCache[layer][head] = (K (t x d_k), V (t x d_k))
    forward_step(token_id, cache) -> 그 위치의 다음 토큰 logits

cached forward_step은 전체 시퀀스 forward와 수학적으로 같은 logits를 내야 한다
(테스트와 실험 2에서 직접 비교한다). 단, forward_step은 추론 전용이라 backward용
캐시(block/ffn/LN의 _cache)를 덮어쓴다 — 학습 forward와 섞어 쓰지 않는다.

이 파일은 Day 04의 LayerNorm, Day 05의 MultiHeadAttention·softmax·사인 위치 인코딩,
Day 06의 TransformerStack을 그대로 가져다 쓰고 NumPy 없이 표준 라이브러리만 쓴다.

실행 예:
    python3 day07/decoder.py
"""

from __future__ import annotations

import math
import os
import random
import sys
from typing import Iterable, Sequence

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:  # 스크립트로 단독 실행될 때 day05/day06을 찾기 위해
    sys.path.insert(0, _ROOT)

try:  # 패키지로 import 될 때
    from ..day05.attention import (  # type: ignore[import-not-found]
        Matrix,
        sinusoidal_positional_encoding,
        softmax,
    )
    from ..day06.transformer import TransformerStack  # type: ignore[import-not-found]
except ImportError:  # 저장소 루트가 sys.path에 있을 때 (python3 -m pytest 등)
    from day05.attention import (  # type: ignore[no-redef]
        Matrix,
        sinusoidal_positional_encoding,
        softmax,
    )
    from day06.transformer import TransformerStack  # type: ignore[no-redef]


class DecoderError(ValueError):
    """미니 GPT와 KV Cache의 인자나 입력이 약속과 다를 때 발생한다."""


# ---------------------------------------------------------------------------
# 입력 검증 / 도우미
# ---------------------------------------------------------------------------
def _check_positive_int(value: object, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise DecoderError(f"{name}는 1 이상의 정수여야 합니다 (받은 값: {value!r})")
    return value


def _check_non_negative_int(value: object, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise DecoderError(f"{name}는 0 이상의 정수여야 합니다 (받은 값: {value!r})")
    return value


def check_token_ids(token_ids: Iterable[int], vocab_size: int) -> list[int]:
    """토큰 ID 목록을 검증하고 정수 리스트로 복사한다."""
    vocab_size = _check_positive_int(vocab_size, "vocab_size")
    try:
        raw = list(token_ids)
    except TypeError as exc:
        raise DecoderError("token_ids는 반복 가능한 정수 목록이어야 합니다") from exc
    if not raw:
        raise DecoderError("token_ids가 비어 있습니다")
    ids: list[int] = []
    for index, value in enumerate(raw):
        if not isinstance(value, int) or isinstance(value, bool):
            raise DecoderError(f"token_ids[{index}]는 정수여야 합니다 (받은 값: {value!r})")
        if value < 0 or value >= vocab_size:
            raise DecoderError(
                f"token_ids[{index}]가 어휘 범위 [0, {vocab_size}) 밖입니다 (받은 값: {value})"
            )
        ids.append(value)
    return ids


def _check_matrix_rows(values: Iterable[Iterable[float]], name: str, width: int | None = None) -> Matrix:
    """2차원 실수 행렬을 검증해 복사한다."""
    try:
        rows = [list(row) for row in values]
    except TypeError as exc:
        raise DecoderError(f"{name}은(는) 2차원 리스트여야 합니다") from exc
    if not rows:
        raise DecoderError(f"{name}의 행이 비어 있습니다")
    expected = len(rows[0]) if width is None else width
    if expected == 0:
        raise DecoderError(f"{name}의 열 수가 0입니다")
    matrix: Matrix = []
    for index, row in enumerate(rows):
        if len(row) != expected:
            raise DecoderError(f"{name}의 {index}번째 행 길이가 다릅니다 ({len(row)} != {expected})")
        checked: list[float] = []
        for value in row:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise DecoderError(f"{name}에는 실수만 들어갈 수 있습니다")
            result = float(value)
            if not math.isfinite(result):
                raise DecoderError(f"{name}에는 유한한 실수만 들어갈 수 있습니다")
            checked.append(result)
        matrix.append(checked)
    return matrix


def argmax_row(values: Sequence[float]) -> int:
    """가장 큰 값의 인덱스. 동점이면 작은 인덱스(안정 정렬)를 고른다."""
    if not values:
        raise DecoderError("argmax할 값이 비어 있습니다")
    best_index = 0
    best_value = values[0]
    for index in range(1, len(values)):
        if values[index] > best_value:
            best_value = values[index]
            best_index = index
    return best_index


def _zeros_like(param: list[float] | Matrix) -> list[float] | Matrix:
    if param and isinstance(param[0], list):
        return [[0.0] * len(row) for row in param]  # type: ignore[union-attr]
    return [0.0] * len(param)


def _count_values(param: list[float] | Matrix) -> int:
    if param and isinstance(param[0], list):
        return sum(len(row) for row in param)  # type: ignore[union-attr]
    return len(param)


def _sum_squares(param: list[float] | Matrix) -> float:
    if param and isinstance(param[0], list):
        return sum(value * value for row in param for value in row)  # type: ignore[union-attr]
    return sum(value * value for value in param)


def _zero_values(param: list[float] | Matrix) -> None:
    if param and isinstance(param[0], list):
        for row in param:  # type: ignore[union-attr]
            for i in range(len(row)):
                row[i] = 0.0
    else:
        for i in range(len(param)):
            param[i] = 0.0  # type: ignore[index]


# ---------------------------------------------------------------------------
# 토큰 임베딩
# ---------------------------------------------------------------------------
class TokenEmbedding:
    """토큰 ID -> d_model차원 벡터 (학습되는 lookup table).

    forward는 weight[token_id] 행을 그대로 꺼낸다. backward는 dX의 각 행을 그 토큰의
    grad_weight 행에 **더한다** — 같은 토큰이 시퀀스에 여러 번 나오면 기울기가 합산돼야
    하기 때문이다(한 번의 backward 안에서의 합산이고, 미니배치 누적은 호출자가 한다).
    """

    def __init__(self, vocab_size: int, d_model: int, seed: int = 0) -> None:
        vocab_size = _check_positive_int(vocab_size, "vocab_size")
        d_model = _check_positive_int(d_model, "d_model")
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise DecoderError("seed는 정수여야 합니다")

        self.vocab_size = vocab_size
        self.d_model = d_model
        self.seed = seed

        rng = random.Random(seed)
        limit = math.sqrt(6.0 / (vocab_size + d_model))  # Xavier uniform
        self.weight: Matrix = [
            [rng.uniform(-limit, limit) for _ in range(d_model)] for _ in range(vocab_size)
        ]
        self.grad_weight: Matrix = _zeros_like(self.weight)  # type: ignore[assignment]
        self._last_ids: list[int] | None = None

    def forward(self, token_ids: Iterable[int]) -> Matrix:
        ids = check_token_ids(token_ids, self.vocab_size)
        self._last_ids = ids
        return [self.weight[token][:] for token in ids]

    def backward(self, dX: Iterable[Iterable[float]]) -> None:
        if self._last_ids is None:
            raise DecoderError("backward 전에 forward를 먼저 호출해야 합니다")
        grad = _check_matrix_rows(dX, "dX", self.d_model)
        if len(grad) != len(self._last_ids):
            raise DecoderError(f"dX의 행 수가 forward와 다릅니다 ({len(grad)} != {len(self._last_ids)})")
        self.grad_weight = _zeros_like(self.weight)  # type: ignore[assignment]
        for row_index, token in enumerate(self._last_ids):
            target = self.grad_weight[token]  # type: ignore[index]
            source = grad[row_index]
            for j in range(self.d_model):
                target[j] += source[j]

    def parameter_pairs(self) -> list[tuple[list[float] | Matrix, list[float] | Matrix]]:
        return [(self.weight, self.grad_weight)]

    def num_parameters(self) -> int:
        return self.vocab_size * self.d_model

    def describe(self) -> dict[str, object]:
        return {"vocab_size": self.vocab_size, "d_model": self.d_model, "num_parameters": self.num_parameters()}


# ---------------------------------------------------------------------------
# LM Head (d_model -> vocab_size 선형 투영)
# ---------------------------------------------------------------------------
class LMHead:
    """hidden (n x d_model) -> logits (n x vocab_size).

        logits = hidden W + b,   W는 (d_model x vocab_size)

    day05·day06의 투영과 같이 행벡터가 오른쪽에서 곱해진다.
    """

    def __init__(self, d_model: int, vocab_size: int, bias: bool = True, seed: int = 0) -> None:
        d_model = _check_positive_int(d_model, "d_model")
        vocab_size = _check_positive_int(vocab_size, "vocab_size")
        if not isinstance(bias, bool):
            raise DecoderError("bias는 True/False여야 합니다")
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise DecoderError("seed는 정수여야 합니다")

        self.d_model = d_model
        self.vocab_size = vocab_size
        self.bias = bias
        self.seed = seed

        rng = random.Random(seed)
        limit = math.sqrt(6.0 / (d_model + vocab_size))  # Xavier uniform
        self.W: Matrix = [[rng.uniform(-limit, limit) for _ in range(vocab_size)] for _ in range(d_model)]
        self.b: list[float] | None = [0.0] * vocab_size if bias else None
        self.grad_W: Matrix = _zeros_like(self.W)  # type: ignore[assignment]
        self.grad_b: list[float] | None = [0.0] * vocab_size if bias else None
        self._cache: Matrix | None = None

    def forward(self, hidden: Iterable[Iterable[float]]) -> Matrix:
        h = _check_matrix_rows(hidden, "hidden", self.d_model)
        d_model = self.d_model
        vocab_size = self.vocab_size
        logits: Matrix = []
        for row in h:
            produced = [0.0] * vocab_size
            for j in range(vocab_size):
                total = self.b[j] if self.b is not None else 0.0
                for t in range(d_model):
                    total += row[t] * self.W[t][j]
                produced[j] = total
            logits.append(produced)
        self._cache = h
        return logits

    def backward(self, dLogits: Iterable[Iterable[float]]) -> Matrix:
        if self._cache is None:
            raise DecoderError("backward 전에 forward를 먼저 호출해야 합니다")
        h = self._cache
        n = len(h)
        d_model = self.d_model
        vocab_size = self.vocab_size
        grad_logits = _check_matrix_rows(dLogits, "dLogits", vocab_size)
        if len(grad_logits) != n:
            raise DecoderError(f"dLogits의 행 수가 hidden과 다릅니다 ({len(grad_logits)} != {n})")

        self.grad_W = [
            [sum(h[i][t] * grad_logits[i][j] for i in range(n)) for j in range(vocab_size)]
            for t in range(d_model)
        ]
        if self.bias:
            self.grad_b = [sum(grad_logits[i][j] for i in range(n)) for j in range(vocab_size)]
        dHidden = [
            [sum(grad_logits[i][j] * self.W[t][j] for j in range(vocab_size)) for t in range(d_model)]
            for i in range(n)
        ]
        return dHidden

    def parameter_pairs(self) -> list[tuple[list[float] | Matrix, list[float] | Matrix]]:
        pairs: list[tuple[list[float] | Matrix, list[float] | Matrix]] = [(self.W, self.grad_W)]
        if self.bias:
            pairs.append((self.b, self.grad_b))  # type: ignore[arg-type]
        return pairs

    def num_parameters(self) -> int:
        return sum(_count_values(values) for values, _ in self.parameter_pairs())

    def zero_grad(self) -> None:
        for _, grads in self.parameter_pairs():
            _zero_values(grads)

    def describe(self) -> dict[str, object]:
        return {
            "d_model": self.d_model,
            "vocab_size": self.vocab_size,
            "bias": self.bias,
            "num_parameters": self.num_parameters(),
        }


# ---------------------------------------------------------------------------
# 교차 엔트로피 손실
# ---------------------------------------------------------------------------
def cross_entropy_with_logits(
    logits: Iterable[Iterable[float]], targets: Sequence[int]
) -> tuple[float, Matrix]:
    """각 위치의 다음 토큰 logits와 정답 토큰으로 평균 교차 엔트로피와 dLogits를 낸다.

        loss_t = -log softmax(logits_t)[target_t]
        dLogits_t = (softmax(logits_t) - onehot(target_t)) / n
    """
    rows = [list(row) for row in logits]
    if not rows:
        raise DecoderError("logits가 비어 있습니다")
    vocab_size = len(rows[0])
    if vocab_size == 0:
        raise DecoderError("logits의 어휘 차원이 0입니다")
    checked = _check_matrix_rows(rows, "logits", vocab_size)
    target_list = list(targets)
    if len(target_list) != len(checked):
        raise DecoderError(f"targets의 길이가 logits와 다릅니다 ({len(target_list)} != {len(checked)})")
    n = len(checked)

    total_loss = 0.0
    dLogits: Matrix = []
    for i, row in enumerate(checked):
        target = target_list[i]
        if not isinstance(target, int) or isinstance(target, bool) or target < 0 or target >= vocab_size:
            raise DecoderError(f"targets[{i}]가 어휘 범위 [0, {vocab_size}) 밖입니다 (받은 값: {target!r})")
        top = max(row)
        exps = [math.exp(value - top) for value in row]
        denom = sum(exps)
        log_denom = math.log(denom)
        # -log softmax(target) = -(row[target] - top - log(sum exp(row - top)))
        total_loss += -(row[target] - top - log_denom)
        d_row = [value / denom / n for value in exps]
        d_row[target] -= 1.0 / n
        dLogits.append(d_row)
    return total_loss / n, dLogits


# ---------------------------------------------------------------------------
# KV Cache
# ---------------------------------------------------------------------------
class KVCache:
    """층·헤드별 Key/Value 캐시.

    keys[layer][head]는 (지금까지의 토큰 수 x d_k) 행렬(행 리스트)이고
    values[layer][head]도 같은 모양이다. 새 토큰 하나를 append하면 각 층·헤드에
    한 행씩 쌓인다.
    """

    def __init__(self, num_layers: int, num_heads: int) -> None:
        self.num_layers = _check_positive_int(num_layers, "num_layers")
        self.num_heads = _check_positive_int(num_heads, "num_heads")
        self.keys: list[list[Matrix]] = [
            [[] for _ in range(self.num_heads)] for _ in range(self.num_layers)
        ]
        self.values: list[list[Matrix]] = [
            [[] for _ in range(self.num_heads)] for _ in range(self.num_layers)
        ]

    def _check_place(self, layer: int, head: int) -> None:
        if not isinstance(layer, int) or isinstance(layer, bool) or not (0 <= layer < self.num_layers):
            raise DecoderError(f"layer가 범위 [0, {self.num_layers}) 밖입니다 (받은 값: {layer!r})")
        if not isinstance(head, int) or isinstance(head, bool) or not (0 <= head < self.num_heads):
            raise DecoderError(f"head가 범위 [0, {self.num_heads}) 밖입니다 (받은 값: {head!r})")

    def append(self, layer: int, head: int, k_row: Sequence[float], v_row: Sequence[float]) -> None:
        self._check_place(layer, head)
        if len(k_row) != len(v_row):
            raise DecoderError(f"k_row와 v_row의 길이가 다릅니다 ({len(k_row)} != {len(v_row)})")
        self.keys[layer][head].append([float(value) for value in k_row])
        self.values[layer][head].append([float(value) for value in v_row])

    def length(self, layer: int = 0, head: int = 0) -> int:
        self._check_place(layer, head)
        return len(self.keys[layer][head])

    def reset(self) -> None:
        for layer in range(self.num_layers):
            for head in range(self.num_heads):
                self.keys[layer][head] = []
                self.values[layer][head] = []

    def num_scalars(self) -> int:
        """캐시가 들고 있는 실수(Key + Value)의 총 개수."""
        total = 0
        for layer in range(self.num_layers):
            for head in range(self.num_heads):
                total += sum(len(row) for row in self.keys[layer][head])
                total += sum(len(row) for row in self.values[layer][head])
        return total

    def describe(self) -> dict[str, object]:
        return {
            "num_layers": self.num_layers,
            "num_heads": self.num_heads,
            "length": self.length(0, 0),
            "num_scalars": self.num_scalars(),
        }


# ---------------------------------------------------------------------------
# 미니 GPT
# ---------------------------------------------------------------------------
class MiniGPT:
    """작은 autoregressive Transformer 언어 모델.

        X = Embed(token_ids) + PE(pos)        (n x d_model)
        H = TransformerStack(X, causal=True)  (Day 06, Pre-LN, 마지막 LayerNorm 포함)
        logits = LMHead(H)                    (n x vocab_size)

    모든 파라미터는 parameter_pairs()로 (값, 기울기) 쌍을 내놓아 Day 05 실험의 Adam을
    그대로 쓸 수 있다. backward는 한 번의 forward·backward마다 각 기울기를 덮어쓴다
    (미니배치 누적은 호출자가 한다).
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        num_heads: int,
        d_ff: int,
        depth: int,
        activation: str = "gelu",
        seed: int = 0,
        eps: float = 1e-5,
    ) -> None:
        vocab_size = _check_positive_int(vocab_size, "vocab_size")
        d_model = _check_positive_int(d_model, "d_model")
        if d_model % 2 != 0:
            raise DecoderError(f"사인 위치 인코딩을 쓰려면 d_model이 짝수여야 합니다 (받은 값: {d_model})")
        _check_positive_int(num_heads, "num_heads")
        _check_positive_int(d_ff, "d_ff")
        _check_positive_int(depth, "depth")
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise DecoderError("seed는 정수여야 합니다")

        self.vocab_size = vocab_size
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_ff = d_ff
        self.depth = depth
        self.activation = activation
        self.seed = seed

        self.embed = TokenEmbedding(vocab_size, d_model, seed=seed)
        self.stack = TransformerStack(
            depth,
            d_model,
            num_heads,
            d_ff,
            activation=activation,
            norm="pre",
            causal=True,
            residual=True,
            bias=True,
            seed=seed + 1,
            eps=eps,
        )
        self.head = LMHead(d_model, vocab_size, bias=True, seed=seed + 2)

        self._cache_ids: list[int] | None = None

    # -- 학습용 순전파·역전파 --------------------------------------------
    def _positional(self, n: int) -> Matrix:
        return sinusoidal_positional_encoding(n, self.d_model)

    def forward(self, token_ids: Iterable[int]) -> Matrix:
        """token_ids (n개) -> logits (n x vocab_size)."""
        ids = check_token_ids(token_ids, self.vocab_size)
        n = len(ids)
        embedded = self.embed.forward(ids)
        pe = self._positional(n)
        X = [
            [embedded[i][j] + pe[i][j] for j in range(self.d_model)]
            for i in range(n)
        ]
        hidden = self.stack.forward(X)
        logits = self.head.forward(hidden)
        self._cache_ids = ids
        return logits

    def backward(self, dLogits: Iterable[Iterable[float]]) -> None:
        """dL/dLogits (n x vocab_size) -> 모든 파라미터의 grad_* 갱신."""
        if self._cache_ids is None:
            raise DecoderError("backward 전에 forward를 먼저 호출해야 합니다")
        dHidden = self.head.backward(dLogits)
        dX = self.stack.backward(dHidden)
        self.embed.backward(dX)

    def forward_loss(self, token_ids: Iterable[int], targets: Sequence[int]) -> float:
        """forward + 교차 엔트로피 손실 + backward까지 한 번에. 평균 손실을 반환한다."""
        logits = self.forward(token_ids)
        loss, dLogits = cross_entropy_with_logits(logits, targets)
        self.backward(dLogits)
        return loss

    # -- 추론용 KV Cache 순전파 -------------------------------------------
    def _cached_attention(
        self, attn: object, x_row: list[float], cache: KVCache, layer_index: int
    ) -> list[float]:
        """한 토큰(1 x d_model)에 대해 MultiHeadAttention을 캐시와 함께 계산한다.

        Day 05 MultiHeadAttention의 가중치(W_q·W_k·W_v·W_o, bias)를 그대로 쓰고,
        새 토큰의 Q·K·V만 투영해 K·V를 캐시에 append한 뒤 Q가 캐시 전체의 K를 본다.
        인과 마스크는 필요 없다 — 캐시에는 현재 위치까지의 키만 들어 있다.
        """
        d_model = self.d_model
        d_k = attn.d_k  # type: ignore[attr-defined]
        q = [
            (attn.b_q[j] if attn.bias else 0.0)  # type: ignore[attr-defined]
            + sum(x_row[t] * attn.W_q[t][j] for t in range(d_model))  # type: ignore[attr-defined]
            for j in range(d_model)
        ]
        k = [
            (attn.b_k[j] if attn.bias else 0.0)  # type: ignore[attr-defined]
            + sum(x_row[t] * attn.W_k[t][j] for t in range(d_model))  # type: ignore[attr-defined]
            for j in range(d_model)
        ]
        v = [
            (attn.b_v[j] if attn.bias else 0.0)  # type: ignore[attr-defined]
            + sum(x_row[t] * attn.W_v[t][j] for t in range(d_model))  # type: ignore[attr-defined]
            for j in range(d_model)
        ]

        concat: list[float] = []
        for h in range(self.num_heads):
            start = h * d_k
            end = start + d_k
            q_h = q[start:end]
            k_h = k[start:end]
            v_h = v[start:end]
            cache.append(layer_index, h, k_h, v_h)
            keys = cache.keys[layer_index][h]
            values = cache.values[layer_index][h]
            scale = attn.heads[h].resolve_scale(d_k)  # type: ignore[attr-defined]
            scores = [
                scale * sum(q_h[t] * keys[pos][t] for t in range(d_k))
                for pos in range(len(keys))
            ]
            weights = softmax(scores)
            out_h = [
                sum(weights[pos] * values[pos][t] for pos in range(len(keys)))
                for t in range(d_k)
            ]
            concat.extend(out_h)

        out = [
            (attn.b_o[j] if attn.bias else 0.0)  # type: ignore[attr-defined]
            + sum(concat[t] * attn.W_o[t][j] for t in range(d_model))  # type: ignore[attr-defined]
            for j in range(d_model)
        ]
        return out

    def forward_step(self, token_id: int, cache: KVCache) -> list[float]:
        """캐시에 새 토큰 하나를 먹이고 그 위치의 다음 토큰 logits (vocab_size개)를 반환한다.

        위치는 cache.length()에서 자동으로 정해진다. 추론 전용이며 backward 캐시를
        덮어쓴다.
        """
        if not isinstance(token_id, int) or isinstance(token_id, bool):
            raise DecoderError(f"token_id는 정수여야 합니다 (받은 값: {token_id!r})")
        if token_id < 0 or token_id >= self.vocab_size:
            raise DecoderError(
                f"token_id가 어휘 범위 [0, {self.vocab_size}) 밖입니다 (받은 값: {token_id})"
            )
        if not isinstance(cache, KVCache):
            raise DecoderError("cache는 KVCache 인스턴스여야 합니다")
        if cache.num_layers != self.depth or cache.num_heads != self.num_heads:
            raise DecoderError(
                f"캐시 모양이 모델과 다릅니다 (캐시 layers={cache.num_layers}, heads={cache.num_heads} / "
                f"모델 layers={self.depth}, heads={self.num_heads})"
            )

        position = cache.length(0, 0)
        for layer_index, block in enumerate(self.stack.blocks):
            if cache.length(layer_index, 0) != position:
                raise DecoderError("캐시의 층별 길이가 서로 다릅니다 — 캐시가 손상되었습니다")
        for layer_index in range(self.depth):
            for head_index in range(self.num_heads):
                if cache.length(layer_index, head_index) != position:
                    raise DecoderError("캐시의 헤드별 길이가 서로 다릅니다 — 캐시가 손상되었습니다")
        if self.stack.norm != "pre":  # pragma: no cover - MiniGPT는 항상 Pre-LN
            raise DecoderError("forward_step은 Pre-LN 블록만 지원합니다")

        pe_row = self._positional(position + 1)[position]
        h = [
            [self.embed.weight[token_id][j] + pe_row[j] for j in range(self.d_model)]
        ]

        for layer_index, block in enumerate(self.stack.blocks):
            a = block.ln1.forward(h)
            attn_out = self._cached_attention(block.attn, a[0], cache, layer_index)
            h = [[h[0][j] + attn_out[j] for j in range(self.d_model)]]
            b = block.ln2.forward(h)
            ffn_out = block.ffn.forward(b)
            h = [[h[0][j] + ffn_out[0][j] for j in range(self.d_model)]]

        if self.stack.final_norm is not None:
            h = self.stack.final_norm.forward(h)

        logits = self.head.forward(h)
        return logits[0]

    # -- 파라미터 ---------------------------------------------------------
    def parameter_pairs(self) -> list[tuple[list[float] | Matrix, list[float] | Matrix]]:
        pairs: list[tuple[list[float] | Matrix, list[float] | Matrix]] = []
        pairs.extend(self.embed.parameter_pairs())
        pairs.extend(self.stack.parameter_pairs())
        pairs.extend(self.head.parameter_pairs())
        return pairs

    def num_parameters(self) -> int:
        return sum(_count_values(values) for values, _ in self.parameter_pairs())

    def zero_grad(self) -> None:
        for _, grads in self.parameter_pairs():
            _zero_values(grads)

    def gradient_norm(self) -> float:
        return math.sqrt(sum(_sum_squares(grads) for _, grads in self.parameter_pairs()))

    def describe(self) -> dict[str, object]:
        return {
            "vocab_size": self.vocab_size,
            "d_model": self.d_model,
            "num_heads": self.num_heads,
            "d_ff": self.d_ff,
            "depth": self.depth,
            "activation": self.activation,
            "norm": "pre",
            "causal": True,
            "num_parameters": self.num_parameters(),
            "embedding_parameters": self.embed.num_parameters(),
            "stack_parameters": self.stack.num_parameters(),
            "head_parameters": self.head.num_parameters(),
        }

    def __repr__(self) -> str:  # pragma: no cover - 디버깅용
        return f"MiniGPT({self.describe()})"


# ---------------------------------------------------------------------------
# 탐욕 디코딩 도우미 (캐시 유무 비교용)
# ---------------------------------------------------------------------------
def greedy_decode(
    model: MiniGPT,
    prompt_ids: Iterable[int],
    max_new_tokens: int,
    use_cache: bool = True,
) -> list[int]:
    """탐욕(가장 큰 logit) 디코딩으로 max_new_tokens개를 이어 붙인 전체 토큰 목록을 반환한다.

    use_cache=True면 KVCache + forward_step으로 새 토큰 하나만 계산하고,
    use_cache=False면 매 스텝 접두사 전체를 model.forward로 다시 계산한다.
    두 경로는 같은 토큰을 내야 한다.
    """
    max_new_tokens = _check_non_negative_int(max_new_tokens, "max_new_tokens")
    ids = check_token_ids(prompt_ids, model.vocab_size)
    out = list(ids)
    if max_new_tokens == 0:
        return out

    if use_cache:
        cache = KVCache(model.depth, model.num_heads)
        logits: list[float] | None = None
        for token in ids:
            logits = model.forward_step(token, cache)
        assert logits is not None
        next_token = argmax_row(logits)
        out.append(next_token)
        for _ in range(max_new_tokens - 1):
            logits = model.forward_step(next_token, cache)
            next_token = argmax_row(logits)
            out.append(next_token)
        return out

    for _ in range(max_new_tokens):
        logits = model.forward(out)[-1]
        out.append(argmax_row(logits))
    return out


def main() -> None:
    """작은 예제로 모델 모양·파라미터 수·KV Cache 동치성을 확인한다."""
    model = MiniGPT(vocab_size=8, d_model=8, num_heads=2, d_ff=16, depth=2, seed=0)
    prompt = [0, 1, 2]
    full_logits = model.forward(prompt)
    print(
        f"MiniGPT: vocab 8, d_model 8, heads 2, d_ff 16, depth 2 -> 파라미터 {model.num_parameters()}개"
    )
    print(f"입력 {len(prompt)}토큰 -> logits {len(full_logits)} x {len(full_logits[0])}")

    cache = KVCache(model.depth, model.num_heads)
    max_diff = 0.0
    for position, token in enumerate(prompt):
        step_logits = model.forward_step(token, cache)
        diff = max(abs(a - b) for a, b in zip(step_logits, full_logits[position]))
        max_diff = max(max_diff, diff)
    print(f"전체 forward vs KV Cache 한 토큰씩: logits 최대 차이 {max_diff:.3e}, 캐시 {cache.num_scalars()}개 실수")

    cached = greedy_decode(model, prompt, max_new_tokens=5, use_cache=True)
    recomputed = greedy_decode(model, prompt, max_new_tokens=5, use_cache=False)
    print("탐욕 생성 (cache / no cache):", cached, "/", recomputed, "-> 일치:", cached == recomputed)


if __name__ == "__main__":
    main()
