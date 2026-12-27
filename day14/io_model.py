"""Day 14 - FlashAttention IO 산술 모델: SRAM 타일 예산, HBM 트래픽, 작업 공간 크기.

표준 라이브러리만 사용한다. GPU 실측이 아니라 **산술 모델**이다 — 단위는 바이트.

가정(분명히 적어 둔다):
- 원소 하나는 fp16(2 바이트). Q, K, V, O, S, P 모두 fp16이라 본다.
- 한 SM의 SRAM 예산을 보수적으로 100 KiB(102,400 B)로 잡는다 (A100 108 KB 급).
  타일 하나를 SRAM에 올릴 때 필요한 양:
      Q_i (Bq×d) + O_i (Bq×d) + K_j (Bk×d) + V_j (Bk×d) + S/P 타일 (Bq×Bk)
  → sram_tile_bytes(Bq, Bk, d) = (2·Bq·d + 2·Bk·d + Bq·Bk) · elem_bytes
- **표준(비융합) 어텐션**은 S = QK^T (n_q×n_k) 와 P = softmax(S) (n_q×n_k)를 HBM에 물질화한다.
  HBM 왕복 원소 수 = 읽기(Q, K, V, S, P) + 쓰기(S, P, O)
                  = 3·n_q·d + 2·n_k·d + 4·n_q·n_k  ... (self-attention n_q=n_k=N 이면 4Nd + 4N²)
- **FlashAttention**은 S/P 타일을 HBM에 쓰지 않는다. 타일 루프에서 HBM을 오가는 것:
  - Q: 질의 타일마다 한 번 → 전체 n_q·d (읽기)
  - O: 질의 타일마다 한 번 → 전체 n_q·d (쓰기)
  - K, V: 질의 타일마다 그 타일에 필요한 키 타일 전부를 **다시** 읽는다
    → (질의 타일 수) × (n_k·d·2)  (causal이면 건너뛴 타일 제외)
  키·값을 질의 타일 수만큼 재사용하지 않고 다시 읽는 것이 트레이드오프다(타일이 작을수록 재읽기↑).
- 작업 공간(work space): 표준은 S와 P 두 장(2·n_q·n_k·elem_bytes),
  FlashAttention은 SRAM 안의 점수 타일(Bq·Bk·elem_bytes) 뿐 — O(N²) → O(1) 블록.
"""

from __future__ import annotations

import math

try:  # 패키지로 import 될 때
    from .flashatt import FlashAttentionError
except ImportError:  # 폴더 안에서 단독 실행될 때
    from flashatt import FlashAttentionError  # type: ignore[no-redef]

SRAM_BUDGET_BYTES = 100 * 1024  # 100 KiB
FP16_BYTES = 2


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _check_pos_int(value: object, name: str) -> int:
    if not _is_int(value) or value < 1:
        raise FlashAttentionError(f"{name}은 1 이상의 정수여야 합니다")
    return int(value)  # type: ignore[arg-type]


def _check_elem_bytes(value: object) -> int:
    if not _is_int(value) or value < 1:
        raise FlashAttentionError("elem_bytes는 1 이상의 정수여야 합니다")
    return int(value)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# SRAM 타일 예산
# ---------------------------------------------------------------------------
def sram_tile_bytes(block_q: int, block_k: int, d: int, elem_bytes: int = FP16_BYTES) -> int:
    """타일 하나를 SRAM에 올리는 데 필요한 바이트 (Q_i, O_i, K_j, V_j, S/P 타일)."""
    bq = _check_pos_int(block_q, "block_q")
    bk = _check_pos_int(block_k, "block_k")
    d = _check_pos_int(d, "d")
    eb = _check_elem_bytes(elem_bytes)
    return (2 * bq * d + 2 * bk * d + bq * bk) * eb


def tile_fits_sram(
    block_q: int,
    block_k: int,
    d: int,
    sram_bytes: int = SRAM_BUDGET_BYTES,
    elem_bytes: int = FP16_BYTES,
) -> bool:
    if not _is_int(sram_bytes) or sram_bytes < 1:
        raise FlashAttentionError("sram_bytes는 1 이상의 정수여야 합니다")
    return sram_tile_bytes(block_q, block_k, d, elem_bytes) <= sram_bytes


def max_square_tile(d: int, sram_bytes: int = SRAM_BUDGET_BYTES, elem_bytes: int = FP16_BYTES) -> int:
    """예산 안에 들어가는 가장 큰 2의 거듭제곱 정사각 타일 B (Bq = Bk = B)."""
    d = _check_pos_int(d, "d")
    if not _is_int(sram_bytes) or sram_bytes < 1:
        raise FlashAttentionError("sram_bytes는 1 이상의 정수여야 합니다")
    best = 0
    b = 1
    while sram_tile_bytes(b, b, d, elem_bytes) <= sram_bytes:
        best = b
        b *= 2
    if best == 0:
        raise FlashAttentionError("주어진 SRAM 예산에 들어가는 타일이 없습니다")
    return best


# ---------------------------------------------------------------------------
# 타일 스케줄 (타일 수·원소 수) — tiled_attention 의 루프와 같은 규칙
# ---------------------------------------------------------------------------
def tile_schedule(
    n_q: int,
    n_k: int,
    block_q: int,
    block_k: int,
    causal: bool = False,
) -> dict[str, int]:
    """타일 격자에서 실제로 계산하는 타일 수·면적·유효 원소 수.

    causal이면 k_start >= q_end 인 타일을 통째로 건너뛴다 (tiled_attention과 동일).
    """
    n_q = _check_pos_int(n_q, "n_q")
    n_k = _check_pos_int(n_k, "n_k")
    bq = _check_pos_int(block_q, "block_q")
    bk = _check_pos_int(block_k, "block_k")
    if not isinstance(causal, bool):
        raise FlashAttentionError("causal은 bool이어야 합니다")
    if causal and n_q != n_k:
        raise FlashAttentionError("causal 스케줄은 n_q == n_k 일 때만 정의합니다")
    n_q_blocks = (n_q + bq - 1) // bq
    n_k_blocks = (n_k + bk - 1) // bk
    computed = 0
    skipped = 0
    partial = 0
    computed_elements = 0
    for q_start in range(0, n_q, bq):
        q_end = min(q_start + bq, n_q)
        for k_start in range(0, n_k, bk):
            k_end = min(k_start + bk, n_k)
            if causal and k_start >= q_end:
                skipped += 1
                continue
            computed += 1
            computed_elements += (q_end - q_start) * (k_end - k_start)
            if causal and k_end - 1 > q_start:
                partial += 1
    valid = n_q * (n_q + 1) // 2 if causal else n_q * n_k
    return {
        "tiles_grid": n_q_blocks * n_k_blocks,
        "tiles_computed": computed,
        "tiles_skipped": skipped,
        "tiles_partial": partial,
        "computed_elements": computed_elements,
        "valid_elements": valid,
    }


# ---------------------------------------------------------------------------
# HBM 트래픽
# ---------------------------------------------------------------------------
def standard_io_bytes(
    n_q: int,
    n_k: int,
    d: int,
    elem_bytes: int = FP16_BYTES,
) -> dict[str, int]:
    """표준(비융합) 어텐션의 HBM 읽기/쓰기 바이트."""
    n_q = _check_pos_int(n_q, "n_q")
    n_k = _check_pos_int(n_k, "n_k")
    d = _check_pos_int(d, "d")
    eb = _check_elem_bytes(elem_bytes)
    q_read = n_q * d
    k_read = n_k * d
    v_read = n_k * d
    s_write = n_q * n_k
    s_read = n_q * n_k
    p_write = n_q * n_k
    p_read = n_q * n_k
    o_write = n_q * d
    read = q_read + k_read + v_read + s_read + p_read
    write = s_write + p_write + o_write
    return {
        "q_read_bytes": q_read * eb,
        "kv_read_bytes": (k_read + v_read) * eb,
        "score_matrix_read_bytes": (s_read + p_read) * eb,
        "score_matrix_write_bytes": (s_write + p_write) * eb,
        "o_write_bytes": o_write * eb,
        "read_bytes": read * eb,
        "write_bytes": write * eb,
        "total_bytes": (read + write) * eb,
        "total_elements": read + write,
    }


def flash_io_bytes(
    n_q: int,
    n_k: int,
    d: int,
    block_q: int,
    block_k: int,
    causal: bool = False,
    elem_bytes: int = FP16_BYTES,
) -> dict[str, int]:
    """FlashAttention 타일 루프의 HBM 읽기/쓰기 바이트.

    Q는 질의 타일마다 한 번, O는 질의 타일마다 한 번,
    K·V는 질의 타일마다 필요한 키 타일 전부를 다시 읽는다.
    """
    n_q = _check_pos_int(n_q, "n_q")
    n_k = _check_pos_int(n_k, "n_k")
    d = _check_pos_int(d, "d")
    bq = _check_pos_int(block_q, "block_q")
    bk = _check_pos_int(block_k, "block_k")
    eb = _check_elem_bytes(elem_bytes)
    if not isinstance(causal, bool):
        raise FlashAttentionError("causal은 bool이어야 합니다")
    if causal and n_q != n_k:
        raise FlashAttentionError("causal IO 모델은 n_q == n_k 일 때만 정의합니다")
    q_read = n_q * d
    o_write = n_q * d
    kv_read = 0
    kv_block_loads = 0
    for q_start in range(0, n_q, bq):
        q_end = min(q_start + bq, n_q)
        cols = min(n_k, q_end) if causal else n_k
        kv_read += 2 * cols * d  # K + V
        kv_block_loads += 2 * ((cols + bk - 1) // bk)
    read = q_read + kv_read
    write = o_write
    return {
        "q_read_bytes": q_read * eb,
        "kv_read_bytes": kv_read * eb,
        "o_write_bytes": o_write * eb,
        "read_bytes": read * eb,
        "write_bytes": write * eb,
        "total_bytes": (read + write) * eb,
        "total_elements": read + write,
        "kv_block_loads": kv_block_loads,
    }


# ---------------------------------------------------------------------------
# 작업 공간 (S·P 행렬 vs SRAM 타일)
# ---------------------------------------------------------------------------
def standard_workspace_bytes(n_q: int, n_k: int, elem_bytes: int = FP16_BYTES) -> int:
    """표준 어텐션이 HBM에 물질화하는 S, P 두 장의 바이트."""
    n_q = _check_pos_int(n_q, "n_q")
    n_k = _check_pos_int(n_k, "n_k")
    eb = _check_elem_bytes(elem_bytes)
    return 2 * n_q * n_k * eb


def flash_tile_workspace_bytes(block_q: int, block_k: int, elem_bytes: int = FP16_BYTES) -> int:
    """FlashAttention이 점수 타일에 쓰는 SRAM 바이트 (S/P 타일 한 장)."""
    bq = _check_pos_int(block_q, "block_q")
    bk = _check_pos_int(block_k, "block_k")
    eb = _check_elem_bytes(elem_bytes)
    return bq * bk * eb


def mib(num_bytes: float) -> float:
    """바이트 → MiB."""
    return num_bytes / float(1024 * 1024)


def gib(num_bytes: float) -> float:
    """바이트 → GiB."""
    return num_bytes / float(1024 * 1024 * 1024)


def ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def asymptotic_ratio(d: int, block_q: int) -> float:
    """N ≫ d 일 때 flash / standard HBM 트래픽 비율의 근사: d / (2·Bq)."""
    d = _check_pos_int(d, "d")
    bq = _check_pos_int(block_q, "block_q")
    return d / (2.0 * bq)


def harmonic(n: int) -> float:
    """조화수 H_n = 1 + 1/2 + … + 1/n (online softmax 재척도 횟수 기대값)."""
    if not _is_int(n) or n < 1:
        raise FlashAttentionError("n은 1 이상의 정수여야 합니다")
    total = 0.0
    for i in range(1, n + 1):
        total += 1.0 / i
    return total


__all__ = [
    "SRAM_BUDGET_BYTES",
    "FP16_BYTES",
    "FlashAttentionError",
    "sram_tile_bytes",
    "tile_fits_sram",
    "max_square_tile",
    "tile_schedule",
    "standard_io_bytes",
    "flash_io_bytes",
    "standard_workspace_bytes",
    "flash_tile_workspace_bytes",
    "mib",
    "gib",
    "ceil_div",
    "asymptotic_ratio",
    "harmonic",
]
