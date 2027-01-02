# AI Daily Study

가톨릭대학교 인공지능학과에서 공부하는 내용을 **하루에 한 주제씩** 직접 구현하고 정리하는 저장소입니다.
개념만 읽고 넘어가지 않고, 매일 실행되는 코드와 테스트, 그리고 막힌 지점까지 남기는 것을 목표로 합니다.

- 라이브러리가 대신 해 주는 일을 표준 라이브러리로 한 번씩 직접 구현해 봅니다.
- 모든 코드는 실행 가능하고, 단위 테스트로 동작을 검증합니다.
- 이해한 것과 아직 헷갈리는 것을 구분해서 적습니다.

## 요구 사항

- Python 3.10 이상
- 추가 패키지 없음 — Day 별 코드는 **표준 라이브러리만** 사용합니다.
- 테스트는 기본 제공 `unittest`로 돌아가며, `pytest`가 설치되어 있으면 그쪽으로도 실행됩니다(선택).
- 그림을 다시 그릴 때만 `matplotlib`(+ `numpy`)가 필요합니다. 저장된 PNG는 바로 볼 수 있습니다.

## 실행 방법

```bash
git clone https://github.com/i5733761/ai-daily-study.git
cd ai-daily-study

# 전체 테스트 (unittest)
python3 -m unittest discover -v

# 전체 테스트 (pytest, 설치되어 있을 때)
python3 -m pytest -q

# Day 01 실습: 학습률 비교 표 출력
python3 day01_gradient_descent/gd_linear_regression.py

# Day 02 실습: 학습률 탐색 + SGD/Momentum/RMSProp/Adam 비교
python3 day02/experiment.py

# Day 03 실습: 학습률 스케줄러 비교 + Adam+L2 vs AdamW
python3 day03/experiment.py

# Day 04 실습: BatchNorm vs LayerNorm + Inverted Dropout
python3 day04/experiment.py

# Day 05 실습: Scaled Dot-Product Attention + Multi-Head Attention
python3 day05/experiment.py

# Day 06 실습: Transformer Block (잔차 연결 · Pre-LN vs Post-LN · FFN 활성화)
python3 day06/experiment.py

# Day 07 실습: 미니 Autoregressive Transformer(GPT) · KV Cache · 디코딩 샘플링
python3 day07/experiment.py

# Day 08 실습: 바이트 레벨 BPE 토크나이저 (학습·압축률·머지 동향·토큰 사용)
python3 day08/experiment.py

# Day 09 실습: 위치 인코딩 — Sinusoidal PE vs RoPE (주파수 스펙트럼·이동 불변성·상대 오프셋 외삽)
python3 day09/experiment.py

# Day 10 실습: GQA · MQA — KV 헤드 공유 (KV 캐시 메모리·디코딩 비용·값 공간 차원·uptraining)
python3 day10/experiment.py

# Day 11 실습: KV Cache 양자화 — INT8/INT4, per-token/per-channel/group-wise
python3 day11/experiment.py

# Day 12 실습: Speculative Decoding — draft 제안 + target 검증, lossless rejection sampling
python3 day12/experiment.py

# Day 13 실습: PagedAttention · continuous batching — 블록 KV Cache·COW 접두사 공유·서빙 스케줄링
python3 day13/experiment.py

# Day 14 실습: FlashAttention — 타일 어텐션·online softmax·causal 타일 건너뛰기·HBM IO 산술
python3 day14/experiment.py

# Day 15 실습: LoRA — 저랭크 어댑터·병합 등가성·랭크 적합·파인튜닝·스펙트럼·메모리 산술
python3 day15/experiment.py

# Day 16 실습: Mixture of Experts (MoE) — sparse top-k 라우팅·load balancing·capacity·특화 학습·파라미터 산술
python3 day16/experiment.py

# Day 17 실습: Speculative Decoding Part 2 — 트리 검증·typical acceptance·엔트로피·7B/70B 대역폭 산술
python3 day17/experiment.py

# Day 18 실습: LLM Weight Quantization(PTQ) — 스케일 배치·활성화 이상치·SmoothQuant·AWQ·GPTQ·메모리/대역폭 산술
python3 day18/experiment.py

# Day 19 실습: DPO vs Bradley-Terry 보상 모델 — 선호 데이터로 정책 직접 최적화·KL-정규화 최적 정책·β 프론티어·기울기 가중치
python3 day19/experiment.py

# Day 20 실습: PPO-Clip + GAE + KL 페널티 — 신뢰 영역(ratio clipping)·GAE(λ) 편향–분산·KL-정규화 최적점
python3 day20/experiment.py
```

특정 Day만 실행하려면 해당 폴더를 지정합니다.

```bash
python3 -m pytest day02 -q
python3 -m unittest discover -s day02 -t . -v
python3 -m pytest day03 -q
python3 -m unittest discover -s day03 -t . -v
python3 -m pytest day04 -q
python3 -m unittest discover -s day04 -t . -v
python3 -m pytest day05 -q
python3 -m unittest discover -s day05 -t . -v
python3 -m pytest day06 -q
python3 -m unittest discover -s day06 -t . -v
python3 -m pytest day07 -q
python3 -m unittest discover -s day07 -t . -v
python3 -m pytest day08 -q
python3 -m unittest discover -s day08 -t . -v
python3 -m pytest day09 -q
python3 -m unittest discover -s day09 -t . -v
python3 -m pytest day10 -q
python3 -m unittest discover -s day10 -t . -v
python3 -m pytest day11 -q
python3 -m unittest discover -s day11 -t . -v
python3 -m pytest day12 -q
python3 -m unittest discover -s day12 -t . -v
python3 -m pytest day13 -q
python3 -m unittest discover -s day13 -t . -v
python3 -m pytest day14 -q
python3 -m unittest discover -s day14 -t . -v
python3 -m pytest day15 -q
python3 -m unittest discover -s day15 -t . -v
python3 -m pytest day16 -q
python3 -m unittest discover -s day16 -t . -v
python3 -m pytest day17 -q
python3 -m unittest discover -s day17 -t . -v
python3 -m pytest day18 -q
python3 -m unittest discover -s day18 -t . -v
python3 -m pytest day19 -q
python3 -m unittest discover -s day19 -t . -v
python3 -m pytest day20 -q
python3 -m unittest discover -s day20 -t . -v
```

Day 02~Day 20 그림을 다시 그리려면(선택):

```bash
python3 -m pip install matplotlib
python3 day02/experiment.py      # results/day02_results.json 갱신
python3 day02/plot_results.py    # day02/figures/*.png 다시 생성
python3 day03/experiment.py      # results/day03_results.json 갱신
python3 day03/plot_results.py    # day03/figures/*.png 다시 생성
python3 day04/experiment.py      # results/day04_results.json 갱신 (약 25초)
python3 day04/plot_results.py    # day04/figures/*.png 다시 생성
python3 day05/experiment.py      # results/day05_results.json 갱신 (약 32초)
python3 day05/plot_results.py    # day05/figures/*.png 다시 생성
python3 day06/experiment.py      # results/day06_results.json 갱신 (약 60~70초)
python3 day06/plot_results.py    # day06/figures/*.png 다시 생성
python3 day07/experiment.py      # results/day07_results.json 갱신 (약 20초)
python3 day07/plot_results.py    # day07/figures/*.png 다시 생성
python3 day08/experiment.py      # results/day08_results.json 갱신 (약 2초)
python3 day08/plot_results.py    # day08/figures/*.png 다시 생성
python3 day09/experiment.py      # results/day09_results.json 갱신 (약 8초)
python3 day09/plot_results.py    # day09/figures/*.png 다시 생성
python3 day10/experiment.py      # results/day10_results.json 갱신 (약 40초)
python3 day10/plot_results.py    # day10/figures/*.png 다시 생성
python3 day11/experiment.py      # results/day11_results.json 갱신 (약 12초)
python3 day11/plot_results.py    # day11/figures/*.png 다시 생성
python3 day12/experiment.py      # results/day12_results.json 갱신 (약 52초)
python3 day12/plot_results.py    # day12/figures/*.png 다시 생성
python3 day13/experiment.py      # results/day13_results.json 갱신 (약 1초)
python3 day13/plot_results.py    # day13/figures/*.png 다시 생성
python3 day14/experiment.py      # results/day14_results.json 갱신 (약 8초)
python3 day14/plot_results.py    # day14/figures/*.png 다시 생성
python3 day15/experiment.py      # results/day15_results.json 갱신 (약 21초)
python3 day15/plot_results.py    # day15/figures/*.png 다시 생성
python3 day16/experiment.py      # results/day16_results.json 갱신 (약 26초)
python3 day16/plot_results.py    # day16/figures/*.png 다시 생성
python3 day17/experiment.py      # results/day17_results.json 갱신 (약 1초)
python3 day17/plot_results.py    # day17/figures/*.png 다시 생성
python3 day18/experiment.py      # results/day18_results.json 갱신 (약 36초)
python3 day18/plot_results.py    # day18/figures/*.png 다시 생성
python3 day19/experiment.py      # results/day19_results.json 갱신 (약 10초)
python3 day19/plot_results.py    # day19/figures/*.png 다시 생성
python3 day20/experiment.py      # results/day20_results.json 갱신 (약 15초)
python3 day20/plot_results.py    # day20/figures/*.png 다시 생성
```

## 일별 학습 로그

| Day | 날짜 | 주제 | 코드 | 테스트 |
| --- | --- | --- | --- | --- |
| 01 | 2026-12-13 | 경사하강법으로 구현하는 선형 회귀 — 학습률에 따른 수렴·발산 비교 | [`day01_gradient_descent/`](day01_gradient_descent/) · [NOTES](day01_gradient_descent/NOTES.md) | 18 passed |
| 02 | 2026-12-16 | Momentum·RMSProp·Adam 직접 구현 — 비등방성 곡면에서 진동 없이 수렴하기 | [`day02/`](day02/) · [NOTES](day02/NOTES.md) | 36 passed |
| 03 | 2026-12-16 | 학습률 스케줄러(Step·Cosine·WarmupCosine)와 가중치 감쇠(Adam vs AdamW) | [`day03/`](day03/) · [NOTES](day03/NOTES.md) | 60 passed |
| 04 | 2026-12-17 | 정규화(BatchNorm vs LayerNorm)와 드롭아웃(Inverted Dropout) | [`day04/`](day04/) · [NOTES](day04/NOTES.md) | 96 passed |
| 05 | 2026-12-18 | Scaled Dot-Product Attention과 Multi-Head Attention — 스케일·head·마스크 | [`day05/`](day05/) · [NOTES](day05/NOTES.md) | 98 passed |
| 06 | 2026-12-19 | Transformer Block — 잔차 연결, Pre-LN vs Post-LN, FFN(ReLU vs GELU) | [`day06/`](day06/) · [NOTES](day06/NOTES.md) | 71 passed |
| 07 | 2026-12-20 | 미니 Autoregressive Transformer(GPT) — KV Cache와 디코딩 샘플링(Temperature·Top-k·Top-p) | [`day07/`](day07/) · [NOTES](day07/NOTES.md) | 47 passed |
| 08 | 2026-12-21 | 바이트 레벨 BPE 토크나이저 직접 구현 — 어휘 크기·압축률·한국어/영어 토큰 비용 | [`day08/`](day08/) · [NOTES](day08/NOTES.md) | 89 passed |
| 09 | 2026-12-22 | 위치 인코딩 — Sinusoidal PE vs RoPE: 주파수 스펙트럼·이동 불변성·상대 오프셋 외삽 | [`day09/`](day09/) · [NOTES](day09/NOTES.md) | 78 passed |
| 10 | 2026-12-23 | GQA · MQA — KV 헤드 공유: KV 캐시 메모리·디코딩 비용·값 공간 차원·uptraining | [`day10/`](day10/) · [NOTES](day10/NOTES.md) | 68 passed |
| 11 | 2026-12-24 | KV Cache 양자화(INT8/INT4) — per-token·per-channel·group-wise, 이상치 방향과 어텐션 오차 | [`day11/`](day11/) · [NOTES](day11/NOTES.md) | 78 passed |
| 12 | 2026-12-25 | Speculative Decoding — draft 제안 + target 검증, lossless rejection sampling, 속도 산술 | [`day12/`](day12/) · [NOTES](day12/NOTES.md) | 91 passed |
| 13 | 2026-12-26 | PagedAttention · continuous batching — 블록 KV Cache, copy-on-write 접두사 공유, 서빙 스케줄링 | [`day13/`](day13/) · [NOTES](day13/NOTES.md) | 72 passed |
| 14 | 2026-12-27 | FlashAttention — 타일 어텐션·online softmax·causal 타일 건너뛰기·HBM IO 산술 | [`day14/`](day14/) · [NOTES](day14/NOTES.md) | 75 passed |
| 15 | 2026-12-28 | LoRA — 저랭크 어댑터(ΔW=(α/r)BA)·병합 등가성·랭크 적합·파인튜닝·스펙트럼·메모리 산술 | [`day15/`](day15/) · [NOTES](day15/NOTES.md) | 73 passed |
| 16 | 2026-12-29 | Mixture of Experts (MoE) — sparse top-k 라우팅·load balancing(aux)·expert capacity와 버리기·특화 학습·파라미터 산술 | [`day16/`](day16/) · [NOTES](day16/NOTES.md) | 94 passed |
| 17 | 2026-12-30 | Speculative Decoding Part 2 — 트리 검증(tree attention)·typical acceptance·엔트로피/온도·7B/70B HBM 대역폭 roofline 산술 | [`day17/`](day17/) · [NOTES](day17/NOTES.md) | 91 passed |
| 18 | 2026-12-31 | LLM Weight Quantization(PTQ) — 스케일 배치(per-tensor/channel/group)·활성화 이상치·SmoothQuant·AWQ·GPTQ 오차 보상·7B/70B 메모리/대역폭 산술 | [`day18/`](day18/) · [NOTES](day18/NOTES.md) | 107 passed |
| 19 | 2027-01-01 | DPO(Direct Preference Optimization) vs Bradley-Terry 보상 모델 — KL-정규화 최적 정책·β 보상–KL 프론티어·SFT-on-chosen 대조·기울기 가중치 σ(−m)·MarkovLM 자기회귀 정책 | [`day19/`](day19/) · [NOTES](day19/NOTES.md) | 130 passed |
| 20 | 2027-01-02 | PPO-Clip + GAE + KL 페널티 — 비율 클립 신뢰 영역·고정 배치 다중 에폭 과적합·GAE(λ) 편향–분산(해석적 편향 재귀)·KL 페널티로 KL-정규화 최적 정책 수렴·reward hacking 대조 | [`day20/`](day20/) · [NOTES](day20/NOTES.md) | 118 passed |

전체 1,590개 테스트가 `unittest`와 `pytest` 양쪽에서 통과합니다.

## 실험 결과 요약 (Day 02)

`f(x, y) = 0.5 * (x^2 + 100*y^2)`, 시작점 `(10, 2)`, 500스텝, 목표 손실 `1e-6`.
학습률은 알고리즘마다 후보를 훑어 고른 값입니다.

| 알고리즘 | 학습률 | 목표 도달 | 500스텝 후 손실 |
| --- | --- | --- | --- |
| SGD | 0.019 | 463스텝 | 2.33e-07 |
| Momentum | 0.003 | 141스텝 | 2.90e-21 |
| RMSProp | 0.03 | 미달 | 1.13e-02 |
| Adam | 0.3 | 162스텝 | 5.40e-22 |

![수렴 궤적](day02/figures/day02_trajectory.png)

![손실 곡선](day02/figures/day02_loss_curves.png)

## 실험 결과 요약 (Day 03)

### 1) 학습률 스케줄러 — 잡음 있는 기울기에서의 SGD

`f(x, y) = 0.5 * (x^2 + y^2)`, 시작점 `(4, -3)`, 400스텝, peak 학습률 `0.1`,
기울기 잡음 `N(0, 1^2)`을 모든 스케줄에 같은 열(`seed=42`)로 더했습니다.
성적은 마지막 50스텝 손실의 평균(꼬리 평균)입니다.

| 스케줄 | 꼬리 평균 손실 | 마지막 학습률 |
| --- | --- | --- |
| Constant | 6.81e-02 | 0.1 |
| StepLR (100스텝마다 ×0.5) | 8.06e-03 | 0.0125 |
| CosineAnnealingLR (t_max=400, eta_min=0) | 5.33e-03 | 1.54e-06 |
| WarmupCosineLR (warmup 25, total 400) | 5.85e-03 | 0 |

### 2) 가중치 감쇠 — Adam+L2 vs AdamW

`f(x, y) = 0.5 * (100*(x-1)^2 + 1*(y-1)^2)`, 시작점 `(0, 0)`, 500스텝, 학습률 `0.05`,
`weight_decay=0.1`. 상대 감소량은 `(중심 - w) / 중심`입니다.

| 방법 | 최종 w1 (k=100) | 최종 w2 (k=1) | 상대 감소 (w1 / w2) |
| --- | --- | --- | --- |
| Adam (wd=0) | 1.000000 | 1.000000 | 0.000% / 0.000% |
| Adam+L2 | 0.999001 | 0.909091 | 0.100% / 9.091% |
| AdamW | 0.989169 | 0.989169 | 1.083% / 1.083% |

Adam+L2는 L2 정규화 최적점 `k*c/(k+wd)`에 정확히 수렴해 곡률에 따라 감쇠가 91배
차이 났고, AdamW는 두 좌표를 같은 비율로 줄였습니다.

![학습률 스케줄과 손실](day03/figures/day03_lr_schedules.png)

![Adam+L2 vs AdamW](day03/figures/day03_adam_vs_adamw.png)

## 실험 결과 요약 (Day 04)

모델은 `6 → 8(tanh) → 1` MLP이고, 정규화 층은 첫 선형층 뒤·tanh 앞에 넣었습니다.
학습 256개 / 평가 256개, 목표값 잡음 `σ=0.5`(잡음 바닥 `0.25`), 400스텝,
미니배치 SGD `lr=0.05`, 배치 32, 시드 3개 평균입니다.

### 1) 정규화 × 피처 스케일

목표값은 배율을 곱하기 전의 표준화된 값으로 계산했으므로, 큰 배율이 걸린 특징에는 아주
작은 가중치를 주어야 같은 함수를 맞힙니다. `mode gap`은 같은 데이터에서 학습 모드 예측과
추론 모드 예측의 평균 차이입니다.

| 설정 | NoNorm | BatchNorm | LayerNorm |
| --- | --- | --- | --- |
| 균일 (모두 ×1) | **0.284** | 0.295 | 0.355 |
| 피처별 불균형 (앞 3개 ×10) | 0.612 | **0.360** | 0.585 |
| 샘플별 차이 (×0.1~×10) | 0.772 | 0.978 | **0.533** |

(숫자는 추론 모드 손실, 낮을수록 좋음)

피처마다 배율이 다르면 특징별로 정규화하는 BatchNorm이, 샘플마다 크기가 다르면 샘플 안에서
정규화하는 LayerNorm이 이깁니다. 샘플별 차이 설정에서 BatchNorm은 학습/추론 격차가
`0.1404`로 커져 NoNorm보다도 나빠졌습니다.

### 2) 배치 크기 (BatchNorm vs LayerNorm)

| 배치 B | 1 | 4 | 8 | 16 | 32 | 64 |
| --- | --- | --- | --- | --- | --- | --- |
| BatchNorm | 2.520 | 0.466 | 0.337 | 0.310 | 0.312 | **0.291** |
| LayerNorm | 0.796 | 0.513 | 0.473 | 0.428 | 0.430 | **0.409** |
| BatchNorm mode gap | 0.0012 | 0.2466 | 0.0862 | 0.0532 | 0.0482 | 0.0503 |

배치 1에서 BatchNorm은 배치 분산이 0이라 정규화가 정보를 전부 지워 아무것도 배우지
못했습니다(2.520 ≈ 기준선 2.358). LayerNorm은 배치를 보지 않으므로 격차가 항상 0입니다.

### 3) Inverted Dropout

학습셋 64개 / 평가 512개, 잡음 `σ=0.8`, 800스텝, 배치 16, 시드 3개 평균.

| p | 0.0 | 0.1 | 0.3 | 0.5 | 0.7 |
| --- | --- | --- | --- | --- | --- |
| 학습 손실 | 0.148 | 0.402 | 0.670 | 0.826 | 0.930 |
| 평가 손실 | 2.330 | 1.783 | 1.676 | 1.644 | **1.634** |
| 과적합 격차 | 2.182 | 1.381 | 1.006 | 0.818 | **0.704** |

기댓값은 두 방식 모두 보존됩니다(40,000회 통과에서 Inverted 평균/입력 `1.0008`, Classic `0.9001`).
차이는 **추론 경로에 스케일 곱셈이 남느냐**입니다. Inverted는 추론이 항등이라 표준이 되었습니다.

![BatchNorm vs LayerNorm](day04/figures/day04_norm_batchnorm_vs_layernorm.png)

![Inverted Dropout](day04/figures/day04_inverted_dropout.png)

## 실험 결과 요약 (Day 05)

### 1) 스케일 `1/sqrt(d_k)` — scaled vs unscaled

`Q, K ~ N(0,1)` 독립, 토큰 8개, `d_v=8`, 시드 8개 평균입니다. `logit 분산`은 한 질의 행의
8개 scaled logits 표본분산(n-1)이고 이론값은 `d_k * scale²`입니다. `softmax J`는 softmax
야코비안의 프로베니우스 노름, `dS RMS`는 backward로 얻는 `dL/dS`의 제곱평균제곱근입니다.

| d_k | 방식 | logit 분산 (이론) | 최대 가중치 | 정규화 엔트로피 | 유효 키 수 | softmax J | dS RMS |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 4 | scaled (1/√d_k) | 0.955 (1.0) | 0.375 | 0.822 | 5.714 | 0.355 | 0.298 |
| 4 | unscaled (=1.0) | 3.822 (4.0) | 0.580 | 0.568 | 3.668 | 0.314 | 0.256 |
| 8 | scaled | 1.055 (1.0) | 0.358 | 0.828 | 5.713 | 0.369 | 0.336 |
| 8 | unscaled | 8.443 (8.0) | 0.666 | 0.437 | 2.695 | 0.314 | 0.269 |
| 16 | scaled | 0.954 (1.0) | 0.343 | 0.840 | 5.845 | 0.366 | 0.346 |
| 16 | unscaled | 15.270 (16.0) | 0.723 | 0.346 | 2.231 | 0.282 | 0.284 |
| 32 | scaled | 0.942 (1.0) | 0.380 | 0.820 | 5.645 | 0.357 | 0.347 |
| 32 | unscaled | 30.138 (32.0) | 0.843 | 0.197 | 1.669 | 0.163 | 0.155 |
| 64 | scaled | 1.054 (1.0) | 0.342 | 0.838 | 5.781 | 0.371 | 0.342 |
| 64 | unscaled | 67.486 (64.0) | 0.877 | 0.159 | 1.479 | 0.152 | 0.134 |
| 128 | scaled | 1.073 (1.0) | 0.376 | 0.811 | 5.537 | 0.365 | 0.339 |
| 128 | unscaled | 137.284 (128.0) | 0.906 | 0.111 | 1.318 | 0.123 | 0.094 |

scaled는 d_k=128에서도 엔트로피 0.81·최대 가중치 0.376으로 일정하지만, unscaled는 최대 가중치
0.906·유효 키 수 1.32개로 한 키에 쏠리고 softmax 야코비안과 `dL/dS`가 함께 사라집니다
(0.365 → 0.123, 0.339 → 0.094).

### 2) Multi-Head — 이전·다음 토큰 동시 조회

토큰 4개(내용 4차원 + 위치 one-hot 4차원, `d_model=8`), 목표는 각 위치 i에서
`[내용(i-1), 내용(i+1)]`. 400스텝, 배치 16, Adam `lr=0.02`, 평가 64시퀀스, 기준선(0 예측)
MSE 1.010.

| head 수 | d_k | 파라미터 | 최종 평가 MSE (3시드 평균) |
| --- | --- | --- | --- |
| 1 | 8 | 288 | 0.40736 ± 0.00483 |
| **2** | **4** | **288** | **0.00018 ± 0.00001** |
| 4 | 2 | 288 | 0.00046 ± 0.00017 |

h=2의 head 0은 이전 토큰에 0.71, head 1은 다음 토큰에 0.94를 주었고(seed 0, argmax 일치율
각 100%), 출력 투영이 두 head를 분리해 냈습니다. 파라미터 수와 점수 곱셈 수는 세 경우 모두
같습니다(288개, 288회). 단일 head는 0.41에서 멈추는데, 이 값이 0.5보다 낮은 것은 위치
one-hot이 값 채널에도 들어가 내용 의존 가중치가 출력으로 새기 때문입니다(`W_v`의 위치 행을
지우면 0.5490으로 올라감).

### 3) causal 마스크와 순서

- causal 가중치 위쪽 삼각형 최대 절댓값 0, 행 합 오차 1.11e-16.
- 미래 토큰 섭동 시 과거 출력 누수: 마스크 없음 0.5275 → causal **0.000000**.
- 역전파 기울기의 미래 누수: 0.5796 → **0.000000**.
- 마스크 없는 어텐션은 토큰을 뒤섞으면 출력·가중치가 오차 0으로 같이 뒤섞입니다(순서 등변성).
  위치 인코딩을 더하면 뒤섞기 출력 오차가 0.8937로 커집니다.

![스케일 1/sqrt(d_k)](day05/figures/day05_scaled_dot_product.png)

![Multi-Head Attention](day05/figures/day05_multihead_attention.png)

## 실험 결과 요약 (Day 06)

### 1) 잔차 연결과 깊이별 기울기

Pre-LN 블록(`d_model=8`, heads 2, `d_ff=16`, 토큰 4, GELU)을 depth 1~32로 쌓고 마지막
LayerNorm을 끈 상태에서 `X ~ N(0,1)` 입력과 `dOut ~ N(0,1)` 출력 기울기로 역전파했습니다
(시드 8개, 같은 시드의 입력을 두 경우에 그대로 사용). 표는 `||dL/dX|| / ||dOut||`의 중앙값
(괄호는 평균)과 마지막 블록 출력(잔차 스트림)의 RMS입니다.

| depth | 잔차 있음 (중앙값, 평균) | 잔차 없음 (중앙값, 평균) | 출력 RMS (있음 / 없음) |
| --- | --- | --- | --- |
| 1 | 1.445 (1.553) | 0.787 (0.872) | 1.321 / 0.508 |
| 2 | 1.758 (1.922) | 0.605 (0.660) | 1.455 / 0.532 |
| 4 | 2.610 (2.931) | 0.312 (0.323) | 2.226 / 0.555 |
| 8 | 3.382 (3.619) | 0.0934 (0.196) | 2.677 / 0.575 |
| 16 | 4.718 (5.353) | 0.005884 (0.214) | 4.231 / 0.596 |
| 32 | **7.19** (9.709) | **3.743e-5** (0.0164) | **5.575** / 0.682 |

잔차가 없으면 기울기가 depth 32에서 중앙값 `3.74e-5`배로 사라지고, 잔차가 있으면 1 아래로
내려가지 않습니다(각 블록의 기여가 더해져 커집니다). 잔차 스트림의 RMS도 1.32 → 5.58로 커져
Pre-LN에 마지막 LayerNorm이 필요한 이유를 보여 줍니다.

### 2) Pre-LN vs Post-LN

**(a) 초기화에서의 층별 기울기** (depth 16, causal=True, residual=True, 시드 8개 평균)

| depth | norm | 전체 파라미터 기울기 | 맨 위 블록 | 맨 아래 블록 | 위/아래 비율 |
| --- | --- | --- | --- | --- | --- |
| 2 | pre | 43.04 | 21.39 | 35.27 | 0.70 |
| 2 | post | 40.24 | 25.29 | 30.58 | 0.92 |
| 4 | pre | 44.72 | 13.54 | 32.69 | 0.53 |
| 4 | post | 48.75 | 22.92 | 27.64 | 1.11 |
| 8 | pre | 65.87 | 11.88 | 41.19 | 0.37 |
| 8 | post | 78.83 | 27.07 | 24.73 | 2.59 |
| 16 | pre | 50.61 | **6.69** | 29.64 | **0.31** |
| 16 | post | 90.30 | **26.53** | 16.54 | **11.13** |

Post-LN은 깊어져도 맨 위 블록 기울기가 ~26으로 남고 전체 기울기도 커지지만(40→90),
Pre-LN은 맨 위 블록 기울기가 작아지고(21→6.7) 전체는 depth와 거의 무관합니다.

**(b) 학습 비교** — 이중 조회 과제, depth 3 블록 스택, 250스텝, 배치 8, Adam `lr=0.05`,
기준선(0 예측) MSE 1.010, 시드 2개 평균.

| 변형 | 파라미터 | 최종 평가 MSE | 시드별 | 최대 기울기 노름 |
| --- | --- | --- | --- | --- |
| **Pre-LN · GELU** | 1816 | **0.2531 ± 0.0204** | 0.233, 0.273 | 1.6 |
| Post-LN · GELU | 1800 | 0.9990 ± 0.0126 | 1.012, 0.986 | 4.4 |
| Post-LN · GELU · warmup 100 | 1800 | 0.6713 ± 0.0895 | 0.761, 0.582 | 2.1 |
| Pre-LN · GELU · warmup 100 | 1816 | 0.4812 ± 0.2112 | 0.692, 0.270 | 2.0 |
| Pre-LN · GELU · 잔차 없음 | 1816 | 1.0067 ± 0.0042 | 1.002, 1.011 | 12.6 |
| Pre-LN · ReLU | 1816 | 0.4016 ± 0.1392 | 0.541, 0.262 | 1.5 |

Pre-LN은 warmup 없이 수렴하고 Post-LN은 기준선 근처에 머뭅니다. warmup 100을 주면 Post-LN도
0.671까지 내려가지만 250스텝 예산에서는 Pre-LN(0.253)에 못 미치고, Pre-LN에는 오히려
손해입니다(0.253 → 0.481). 잔차를 끄면 Pre-LN도 전혀 배우지 못합니다(1.007).

### 3) FFN 활성화 — ReLU vs GELU

`x ~ N(0,1)`에서 적분한 통계(활성값=0 / 기울기=0 비율, 최소 기울기)와 FFN 한 층(8→32→8)의
은닉 0 비율, FFN 단독 회귀 학습(8→32→8, 300스텝, 시드 3개, 기준선 0.4205)입니다.

| activation | 평균 | 2차 모멘트 | 활성값=0 | 기울기=0 | 최소 기울기 | FFN 은닉 활성=0 | FFN 회귀 MSE |
| --- | --- | --- | --- | --- | --- | --- | --- |
| relu | 0.3989 | 0.5000 | **0.500** | **0.500** | 0.0000 | **0.502** | **0.0235** |
| gelu | 0.2821 | 0.4252 | 0 | 0 | **-0.1289** | 0.000 | 0.0329 |
| gelu_tanh | 0.2820 | 0.4252 | 0 | 0 | -0.1290 | 0.000 | 0.0329 |
| tanh | 0.0000 | 0.3943 | 0 | 0 | 0.0000 | 0.000 | **0.0044** |

GELU(exact)와 tanh 근사 GELU의 최대 오차는 **4.73e-4** (x=-2.70), RMS 2.01e-4이고 학습
곡선도 소수점 넷째 자리까지 같습니다. ReLU는 입력의 절반을 정확히 0으로 지우고, GELU는
0이 되는 곳 없이 음의 기울기 구간(-0.129)이 있습니다. 블록 학습에서는 GELU가 빨랐지만
(0.253 vs 0.402, 단 seed 1은 0.273 vs 0.262로 거의 같음) 작은 FFN 회귀에서는 ReLU가 약간
낮았고 매끄러운 목표에는 tanh가 가장 좋았습니다. 활성화의 우열은 과제에 따라 달랐습니다.

![잔차·Pre-LN vs Post-LN](day06/figures/day06_residual_preln_postln.png)

![FFN 활성화](day06/figures/day06_ffn_activations.png)

## 실험 결과 요약 (Day 07)

### 1) 미니 GPT 학습 — 교대 증분 mod 8 문법 (next-token prediction)

어휘 8개, 길이 8인 작은 문법(`x_{t+1} = (x_t + d_t) mod 8`, 증분 `d`가 1, 2, 1, 2 … 교대)의 시퀀스
16개를 MiniGPT(`d_model=8`, heads 2, `d_ff=16`, depth 2, Pre-LN, GELU, 파라미터 1352개)로 학습했습니다.
Adam `lr=0.02`, 배치 8, 300스텝, 시드 2개, 평가는 문법 16개 전체입니다.

| seed | 최종 손실 | 정확도(전체 7전이) | 정확도(결정적 6전이) | 프롬프트 완전 일치 | position 0 NLL |
| --- | --- | --- | --- | --- | --- |
| 0 | 0.1145 | 0.9286 | **1.0000** | **1.0000** | 0.7615 |
| 1 | 0.1683 | 0.9286 | **1.0000** | **1.0000** | 1.0638 |
| 평균 | **0.1414 ± 0.0269** | 0.9286 | 1.0000 | 1.0000 | 0.9126 |

- 첫 토큰 `x_0`만 보고 `x_1`을 맞히는 자리는 `x_0+1`과 `x_0+2`가 반반이라 **정확도 상한이
  104/112 = 0.9286**, 손실 하한이 `(1/7) ln 2 = 0.0990`입니다. 모델은 100스텝에 이 상한에 도달했고
  결정적 6전이는 100%, 프롬프트 조건 완전 일치도 16/16입니다.
- 최종 손실 0.1414가 하한 0.0990보다 높은 것은 첫 전이에서 모델이 한쪽에 확신을 줘 NLL이
  `ln 2 = 0.6931`보다 커졌기 때문입니다(seed 0 0.7615, seed 1 1.0638).
- 균등 기준선은 손실 `ln 8 = 2.0794`, 정확도 0.125입니다.

### 2) KV Cache — 동치성과 연산량

학습한 모델(seed 0)로 프롬프트 `[0, 1, 3, 4]` 뒤 32토큰을 탐욕 생성하며 **캐시(새 토큰만 계산)**와
**매 스텝 전체 재계산**을 비교했습니다(3회 반복 중앙값).

| 지표 | KV Cache | 전체 재계산 | 비율 |
| --- | --- | --- | --- |
| logits 최대 절대 차이 / 생성 토큰 | **6.22e-15** 이내 (32토큰 완전 일치) | 기준 | 동치 확인 |
| 어텐션 점수 계산 횟수 (층×헤드×쌍) | 2,520 | 31,040 | **12.3×** |
| 총 벽시계 시간 (32토큰) | 8.33 ms | 131.68 ms | **15.8×** |
| 마지막 스텝(길이 36) 시간 | 0.316 ms | 8.960 ms | **28.4×** |
| KV Cache 크기 (길이 35) | 1,120 실수 | — | — |

- 캐시는 스텝마다 길이 n만큼(선형) 늘어 누적 O(T²), 재계산은 스텝마다 n(n+1)/2라 누적 O(T³)입니다.
- 프리필(스텝 1)은 캐시 0.733 ms vs 재계산 0.684 ms로 비슷하고, 이득은 스텝 2부터 커집니다.

### 3) 디코딩 샘플링 — Temperature / Top-k / Top-p

고정 logits `[2.0, 1.5, 1.0, 0.5, 0.0, -0.5, -1.0, -1.5]`(기본 엔트로피 1.6104)에서:

| T | 0.1 | 0.3 | 0.5 | 1.0 | 1.5 | 2.0 |
| --- | --- | --- | --- | --- | --- | --- |
| 엔트로피 H | 0.041 | 0.597 | 1.038 | 1.610 | 1.832 | 1.930 |
| max prob | 0.993 | 0.811 | 0.632 | 0.401 | 0.305 | 0.256 |

| top-k | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 남긴 토큰 / 보존 질량 | 1 / 0.401 | 2 / 0.644 | 3 / 0.791 | 4 / 0.881 | 5 / 0.935 | 6 / 0.968 | 7 / 0.988 | 8 / 1.000 |

| top-p | 0.3 | 0.5 | 0.7 | 0.8 | 0.9 | 0.95 | 0.99 | 1.0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 남긴 토큰 / 보존 질량 | 1 / 0.401 | 2 / 0.644 | 3 / 0.791 | 4 / 0.881 | **5 / 0.935** | 6 / 0.968 | 8 / 1.000 | 8 / 1.000 |

학습한 모델로 프롬프트 `[0, 1]` 뒤 6토큰을 전략별로 200번 생성(정답 연속 `[3, 4, 6, 7, 1, 2]`):

| 전략 | 규칙 정확도(토큰) | 완전 일치율 | 고유 시퀀스(/200) | 기본 NLL | 평균 남은 토큰 |
| --- | --- | --- | --- | --- | --- |
| Greedy | 1.000 | 1.000 | 1 | 0.0073 | 1.00 |
| T = 0.3 | 1.000 | 1.000 | 1 | 0.0073 | 8.00 |
| T = 0.7 | 0.999 | 0.995 | 2 | 0.0107 | 8.00 |
| T = 1.0 | 0.983 | 0.970 | 6 | 0.0378 | 8.00 |
| T = 1.5 | 0.895 | 0.770 | 31 | 0.2973 | 8.00 |
| T = 2.0 | 0.743 | 0.540 | 54 | 0.6789 | 8.00 |
| Top-k = 3 | 0.995 | 0.985 | 3 | 0.0245 | 3.00 |
| Top-p = 0.9 | 1.000 | 1.000 | 1 | 0.0073 | 1.00 |
| Top-p = 0.5 | 1.000 | 1.000 | 1 | 0.0073 | 1.00 |

- Temperature는 정확도와 다양성을 맞바꿉니다(T=1.0 완전 일치 97.0%, 고유 6/200 → T=2.0 54.0%, 고유 54/200).
- 학습한 모델은 `p_max = 0.989`로 확신이 세서 top-p=0.9/0.5는 1개만 남겨 탐욕과 같아지고, top-k=3은
  3개를 남겨 완전 일치 98.5%에 고유 3/200을 만듭니다(분포가 평평한 초기화 모델에서는 top-k=3이 3개,
  top-p=0.9가 6개를 남김).

![미니 GPT 학습과 KV Cache](day07/figures/day07_training_kvcache.png)

![디코딩 샘플링](day07/figures/day07_sampling.png)

## 실험 결과 요약 (Day 08)

말뭉치는 이 저장소 Day 01~07 `NOTES.md` 7개(69,117자 / 108,979바이트)를 이어 붙인 한·영·코드 혼합 문서입니다.
줄 단위 시드 42 셔플로 90% 학습(98,241바이트) / 10% 평가(10,737바이트)로 나눴고,
바이트 레벨 BPE를 머지 3,000개(어휘 256 → 3,256)까지 학습했습니다.

### 1) 어휘 크기 vs 압축률 (평가 말뭉치)

| 머지 | 어휘 | 평가 토큰 | 평가 B/T | 학습 B/T | 평가 tok/char | 한국어 tok/char | 영어 tok/char |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 256 | 10,737 | 1.000 | 1.000 | 1.564 | 3.000 | 1.000 |
| 100 | 356 | 7,429 | 1.445 | 1.451 | 1.082 | 2.004 | 0.954 |
| 400 | 656 | 5,597 | 1.918 | 1.955 | 0.816 | 1.462 | 0.702 |
| 800 | 1,056 | 4,570 | 2.349 | 2.391 | 0.666 | 1.230 | 0.536 |
| 1,200 | 1,456 | 4,088 | 2.626 | 2.693 | 0.596 | 1.083 | 0.461 |
| 2,000 | 2,256 | 3,618 | 2.968 | 3.082 | 0.527 | 0.950 | 0.397 |
| **3,000** | **3,256** | **3,371** | **3.185** | **3.366** | **0.491** | **0.853** | **0.348** |

- 학습 말뭉치 토큰 98,241 → 29,186(3.37배), 평가 토큰 10,737 → 3,371(3.19배).
- 수익 체감: 0→800머지에서 평가 B/T +1.349(머지당 0.00169), 2,000→3,000머지에서 +0.217(머지당 0.000217, 약 1/7.8).
- 학습-평가 갭 0.067(1,200머지) → 0.181(3,000머지).
- 한국어는 같은 어휘에서도 영어보다 글자당 토큰이 2.45배 많습니다(0.853 vs 0.348).

### 2) 기준선 비교

| 토크나이저 | 어휘 | 평가 토큰 | B/T | OOV 토큰 | OOV 종류 | 왕복 일치 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 바이트 그대로 | 256 | 10,737 | 1.000 | 0 | 0% | 예 |
| 문자 수준 | 670 | 6,863 | 1.564 | 3 (0.044%) | 3 (0.718%) | 아니오 |
| 단어 수준 | 3,720 | 2,622 | 4.095 | 230 (8.772%) | 217 (23.899%) | — |
| **바이트 레벨 BPE (머지 3,000)** | **3,256** | **3,371** | **3.185** | **0** | **0%** | **예** |

- 단어 수준은 B/T가 가장 높지만 OOV 토큰 8.77%(한국어 단어 17.82% vs 영어 단어 5.70%)가 `<unk>`입니다.
- BPE는 어휘가 더 작으면서 OOV 0개·왕복 100%를 유지합니다.

### 3) 머지 동향과 토큰 사용

- 머지 빈도: 1번째 2,310 → 50번째 184 → 400번째 34 → 1,200번째 9 → 3,000번째 2.
- 가장 긴 토큰: ` 라이브러리만`(19바이트, 머지 1,441), ` TransformerStack`(17바이트, 1,805).
- 머지 성격: 완성 한글 1,450 (48.3%) · 비ASCII 바이트·조각 564 (18.8%) · ASCII 글자·숫자 872 (29.1%) · 공백·기호 114 (3.8%).
  초반 1–100머지는 비ASCII 조각 57%이고, 후반 1,501–3,000머지는 완성 한글 53.4%·ASCII 단어 29.3%입니다.
- 평가 3,371토큰 중 쓰인 토큰 종류는 1,016개(어휘의 31.2%)뿐이고, 상위 100개가 55.8%·상위 500개가 84.7%를 덮습니다(Zipf 기울기 -0.877).
- 어휘의 10.3%는 10바이트 이상 토큰이지만 실제 사용량의 4.5%만 차지합니다.
- 처음 보는 조각은 2.378 vs 1.086 토큰/조각, 처음 보는 한국어 단어는 3.085 vs 1.787 토큰/단어,
  처음 보는 영어 단어는 2.667 vs 1.121 토큰/단어가 듭니다. 한국어 단어 종류의 17.6%가 처음 보는 단어인데 한국어 토큰의 26.9%를 차지합니다.

![바이트 레벨 BPE 압축률](day08/figures/day08_bpe_compression.png)

![BPE 토큰 사용 분석](day08/figures/day08_bpe_analysis.png)

## 실험 결과 요약 (Day 09)

위치 인코딩 두 가지 — Sinusoidal PE(Vaswani et al., 2017)와 RoPE(Su et al., 2021) — 를 표준 라이브러리로
직접 구현하고 `d_model=64`, `base=10000`에서 구조를 쟀습니다. 실험 3은 내용 없이 위치만 가진 단일
attention head로 "질의 i가 키 i−2를 보도록" 길이 8만 학습해 길이 16/24/32로 외삽했습니다(시드 3개, d_model=16).

### 1) Sinusoidal PE — 주파수 스펙트럼과 상대 내적

- 차원 쌍 32개의 파장(주기)은 6.28칸(i=0)에서 47,117칸(i=31)까지. 파장 ≤ 256칸은 13/32쌍.
- `PE(p)·PE(p+delta) = Σ cos(delta·theta_i)` 항등식 최대 오차 4.44e-13. 코사인 유사도는 delta 1에서 0.9662,
  delta 64에서 0.4346, delta 128에서 0.2839 (이론=측정).
- 위치 0..255 서로 다른 쌍의 최대 코사인 유사도 0.9662(delta 1), 최소 유클리드 거리 1.4719 (위치 벡터 노름 √32 = 5.6569).

### 2) RoPE — 이동 불변성과 장기 감쇠

| 검증 | 결과 |
| --- | --- |
| 노름 보존 / 역회전 (64샘플) | 최대 오차 1.40e-14 / 0.0 |
| 회전 내적 vs 닫힌 공식 `q·R(m−n)k` (64시도) | 최대 오차 1.69e-13 |

- 같은 delta = 4를 절대 위치 s = 0, 7, 50, 300, 1500으로 옮겨도: RoPE 점수 12.6481 일정(범위 1.78e-14),
  sinusoidal 덧셈 점수는 34.59~47.92로 흔들림(범위 13.33). PE·PE 항만은 23.9344 일정(범위 2.84e-14) —
  흔들림은 내용과의 교차항 `q·PE(n) + PE(m)·k` 때문입니다.
- 장기 감쇠(q와 delta칸 회전한 q의 코사인 유사도, 무작위 q 128개 평균):

| delta | 1 | 16 | 64 | 128 | 256 | \|S\|<0.1 처음 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base 500 | 0.9538 | 0.4304 | 0.2352 | 0.0188 | −0.0556 | 128 |
| base 10,000 | 0.9662 | 0.6054 | 0.4346 | 0.2839 | 0.3537 | 256 안에 없음 |
| base 100,000 | 0.9712 | 0.6723 | 0.5801 | 0.5203 | 0.4048 | 256 안에 없음 |

- sinusoidal PE의 위치 간 코사인 유사도와 RoPE 자기 유사도 이론 곡선은 같은 함수입니다(최대차 0).

### 3) 상대 오프셋 attention — 길이 8 학습 → 16/24/32 외삽

균일 attention CE 기준선: 길이 8에서 1.6519, 32에서 2.6955. (CE / 정확도, 시드 3개 평균, offset=2)

| 방식 | 파라미터 | 길이 8 (학습) | 길이 16 | 길이 24 | 길이 32 |
| --- | ---: | --- | --- | --- | --- |
| 위치 없음 (`none`) | 32 | 1.652 / 0.167 | 2.141 / 0.071 | 2.459 / 0.045 | 2.695 / 0.033 |
| 학습 절대 위치 (`learned_absolute`) | 256 | **3.40e-5 / 1.000** | — | — | — |
| Sinusoidal (전차원 투영) | 512 | 8.31e-5 / 1.000 | 2.745 / 0.643 | 7.186 / 0.409 | 6.766 / 0.411 |
| Sinusoidal (쌍별 2×2 블록) | 64 | 5.18e-4 / 1.000 | 0.202 / 0.905 | 0.129 / 0.939 | 0.096 / 0.956 |
| **RoPE** | **32** | 6.05e-4 / 1.000 | **8.77e-4 / 1.000** | **9.96e-4 / 1.000** | **1.11e-3 / 1.000** |

- 길이 8에서는 `none`을 뺀 네 방식 모두 정확도 1.000. `learned_absolute`는 길이 8 밖의 위치 표가 없어 외삽이 안 됩니다.
- 길이 32에서 RoPE만 세 시드 모두 정확도 1.000(CE 0.0011), 쌍별 블록 sinusoidal은 0.956, 전차원 sinusoidal은
  0.411로 무너집니다(CE 6.766 — 균일 기준선 2.695보다도 나쁨).
- 길이 32 seed 0의 점수 커널: RoPE는 모든 delta에서 min = max(표준편차 0.00, delta 2 봉우리 44.43),
  전차원 sinusoidal은 delta 2 평균 25.97이지만 절대 위치에 따라 최소 −21.9 ~ 최대 123.9(표준편차 37.9)로 출렁입니다.

![Sinusoidal PE와 RoPE 성질](day09/figures/day09_sinusoidal_rope_properties.png)

![상대 오프셋 attention 외삽](day09/figures/day09_offset_attention.png)

## 실험 결과 요약 (Day 10)

MHA의 KV 헤드를 질의 헤드보다 적게 두는 GQA·MQA를 표준 라이브러리로 구현했습니다.
`GroupedQueryAttention(d_model, num_heads, num_kv_heads)` 하나로 MHA(`G=H`), GQA, MQA(`G=1`)를 표현하고,
`GQAKVCache`·`decode_step`으로 KV 헤드 G개만 캐시에 쌓습니다.

### 1) 파라미터·동치성 (d_model=32, H=8, d_k=4)

| 종류 | KV 헤드 | 파라미터 (비율) | KV 투영 | KV Cache 비율 |
| --- | ---: | ---: | ---: | ---: |
| MHA | 8 | 4,224 (100%) | 2,112 | 1× |
| GQA | 4 | 3,168 (75.0%) | 1,056 | 1/2 |
| GQA | 2 | 2,640 (62.5%) | 528 | 1/4 |
| MQA | 1 | 2,376 (56.25%) | 264 | 1/8 |

- KV 열을 그룹 크기만큼 복제한 MHA와 GQA의 출력·가중치는 **최대차 0.0**, 입력 기울기 1e-15,
  KV 기울기의 그룹 합 대조 2e-15 — 정확히 같은 함수입니다.
- GQA/MQA 전부 수치 미분과 파라미터별 기울기 대조를 통과했습니다.

### 2) KV Cache 메모리 (head_dim 128, fp16, 배치 1 — 공식 산술)

| 설정 | 층 | H | KV | 컨텍스트 | 토큰당 | 전체 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 7B급 MHA | 32 | 32 | 32 | 4,096 | 512 KiB | 2.00 GiB |
| 7B급 GQA | 32 | 32 | 8 | 4,096 | 128 KiB | 0.50 GiB |
| 7B급 MQA | 32 | 32 | 1 | 4,096 | 16 KiB | 0.0625 GiB |
| 8B급 GQA | 32 | 32 | 8 | 8,192 | 128 KiB | 1.00 GiB |
| 70B급 GQA | 80 | 64 | 8 | 4,096 | 320 KiB | 1.25 GiB |

- 실제 `GQAKVCache`에 토큰을 쌓아 `2·L·G·T·d_k`와 개수가 일치하는 것도 확인했습니다.

### 3) 디코딩 한 토큰의 비용 (d=4096, H=32, d_k=128, ctx=4096)

| KV 헤드 | KV 읽기 비율 | 점수(QK^T+AV) 비율 | 총 곱셈/층 | 총 비율 |
| ---: | ---: | ---: | ---: | ---: |
| 32 (MHA) | 1.000× | 1.000× | 134.22M | 100% |
| 8 (GQA) | 0.250× | 1.000× | 109.05M | 81.25% |
| 4 (GQA) | 0.125× | 1.000× | 104.86M | 78.13% |
| 1 (MQA) | 0.031× | 1.000× | 101.71M | 75.78% |

- KV 읽기와 K/V 투영만 줄고, 점수 계산 `2·H·T·d_k`는 H에만 비례해 **그대로**입니다.
- Python 구현 시간(d=64, H=8, ctx 128 + 32토큰): 202.5 → 181.8 → 159.4 ms (1.11× / 1.27×).
  캐시 실수는 8배 줄지만 이 구현은 점수 계산 루프가 지배적이라 시간 이득은 작습니다.

### 4) 품질과 uptraining — 이중 조회 과제 (기준선 1.0100, 400스텝, 시드 3개)

| 변형 | H | KV | d_k | 값 공간 G·d_k | 파라미터 | 최종 MSE |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| MHA | 4 | 4 | 2 | 8 | 288 | 0.000456 ± 0.000167 |
| **GQA** | 4 | 2 | 2 | 4 | 216 | **0.000208 ± 0.000032** |
| MQA | 4 | 1 | 2 | 2 | 180 | **0.534 ± 0.059** |
| **MQA** | 2 | 1 | 4 | 4 | 216 | **0.000123 ± 0.000013** |

- MQA(H4·KV1)는 값 공간이 2차원이라 랭크 2 근사 하한 0.1760 아래로 내려갈 수 없습니다(실제 0.534).
  같은 MQA라도 H=2(d_k=4, 값 공간 4)는 0.000123으로 가장 좋았습니다 — 원인은 공유가 아니라 값 공간 차원.
- uptraining: 학습된 MHA의 KV 헤드를 그룹 평균하면 MSE가 1.026(GQA-2)·1.134(MQA-1)로 무너지지만,
  GQA-2는 400스텝 파인튜닝으로 **0.000480**까지 회복합니다. MQA-1은 200스텝 후 0.515로 남습니다.
- 헤드별 가중치에서 GQA-2 그룹 0의 h0은 prev(0.80), h1은 next(0.67)를 봐 — KV를 공유해도 질의 헤드는
  각자의 Q로 다른 위치를 봅니다.

![GQA/MQA 구조와 비용](day10/figures/day10_gqa_mqa_structure.png)

![GQA/MQA 품질과 uptraining](day10/figures/day10_gqa_quality.png)

## 실험 결과 요약 (Day 11)

KV 캐시에 담기는 숫자 자체를 낮은 비트로 줄이는 **KV Cache Quantization**을 표준 라이브러리로 구현했습니다.
대칭·비대칭 균일 양자화와 스케일 블록 배치 5종(`per_tensor`, `per_token`, `per_channel`, `per_group_rows`,
`per_group_cols`)을 만들고, `QuantizedMatrix`·`QuantizedKVCache`로 저장 바이트까지 셉니다.

### 1) 양자화 오차 — K 채널 이상치 / V 토큰 이상치 (128 x 64, SQNR dB)

| 배치 | K SQNR | V SQNR |
| --- | ---: | ---: |
| INT8 per-tensor | 38.63 | 33.17 |
| INT8 per-token | 41.08 | **44.61** |
| INT8 per-channel | **47.02** | 38.33 |
| INT4 per-tensor | 13.48 | 8.29 |
| INT4 per-token | 16.05 | **19.30** |
| INT4 per-channel | **21.79** | 13.11 |
| INT4 group(t,32) | **23.21** | 16.23 |
| INT4 group(c,32) | 16.60 | **20.53** |
| INT4 per-token 비대칭 | 17.20 | 21.03 |
| INT4 per-channel 비대칭 | **25.09** | 15.21 |

- K는 채널 이상치가 모든 토큰에 반복되어 **per-channel**(21.79), V는 토큰 이상치가 간헐적이라 **per-token**(19.30)이 유리합니다.
- per-token은 이상치 채널에 스케일을 뺏겨 **일반 채널을 망칩니다**: K 일반 채널 평균 오차 per-token 0.5715 vs per-channel 0.1982
  (이상치 채널은 0.5334 vs 0.6398). V도 일반 토큰 0.1051 vs 0.4062.

### 2) 어텐션 출력 오차 (T=256, d=64, 질의 32)

| 설정 | 출력 상대오차 | 가중치 TV | argmax 일치 |
| --- | ---: | ---: | ---: |
| K INT4·토큰 | 0.329 | 0.113 | 0.469 |
| K INT4·채널 | 0.157 | 0.0583 | 0.688 |
| V INT4·토큰 | 0.0997 | **0** | **1.000** |
| V INT4·채널 | 0.249 | **0** | **1.000** |
| 둘 다 INT4·토큰 (naive) | 0.346 | 0.113 | 0.469 |
| K INT4·채널 + V INT8·토큰 | 0.157 | 0.0583 | 0.688 |

- **K 양자화는 softmax 가중치를 흔들고**(TV>0, argmax↓), **V 양자화는 가중치를 그대로 둔 채** 출력만 오염시킵니다(TV=0, argmax 1.000).
- INT4 Key group(t,g) 스윕: g=16에서 K SQNR 24.03 dB·출력 0.106·argmax 0.875로 per-token(15.97 dB·0.329·0.469)을 크게 개선합니다.

### 3) 품질 — 학습된 GQA(H=2, KV=2) 이중 조회 (기준선 1.00997, 400스텝, 시드 3개)

| KV 캐시 설정 | K SQNR | V SQNR | 최종 MSE |
| --- | ---: | ---: | --- |
| fp16 (기준) | — | — | **0.000179 ± 1.3e-05** |
| 둘 다 INT8·토큰 | 50.78 | 50.60 | 0.000194 ± 8.9e-06 |
| 둘 다 INT4·토큰 | 25.30 | 25.27 | **0.00567 ± 0.00099** |
| K INT4·채널 + V INT4·토큰 | 26.16 | 25.27 | 0.00692 ± 0.0026 |
| K INT4·채널 + V INT8·토큰 | 26.16 | 50.60 | 0.00235 ± 0.0022 |
| K INT4·채널만 (V fp16) | 26.16 | — | 0.00233 ± 0.0022 |
| V INT4·토큰만 (K fp16) | — | 25.27 | 0.00471 ± 0.00036 |

- INT8 캐시는 거의 무손실(약 +8%), INT4 캐시는 fp16보다 MSE가 30~39배 나빠지지만(기준선의 0.6% 수준) 과제는 여전히 풉니다.
- 이 toy 모델에서는 KIVI식 K채널+V토큰이 둘 다 per-token보다 살짝 나빴습니다 — 캐시에 뚜렷한 채널 이상치 구조가 없기 때문으로 봅니다.

### 4) KV 캐시 메모리 (head_dim 128, fp16 2B, 보조 2B/블록, 배치 1 — 공식 산술)

| 설정 | fp16 | INT8 per-token | INT4 group(t,32) | INT4 per-token | 혼합 K4채널+V8토큰 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 7B급 MHA (32층·KV32·ctx 4096) | 2.00 GiB | 1.0156 GiB | 0.5625 GiB | 0.5156 GiB | 0.7581 GiB |
| 7B급 GQA (32층·KV8·ctx 4096) | 0.50 GiB | 0.2539 GiB | 0.1406 GiB | 0.1289 GiB | 0.1895 GiB |
| 7B급 MQA (32층·KV1·ctx 4096) | 0.0625 GiB | 0.0317 GiB | 0.0176 GiB | 0.0161 GiB | 0.0237 GiB |
| 70B급 GQA (80층·KV8·ctx 4096) | 1.25 GiB | 0.6348 GiB | 0.3516 GiB | 0.3223 GiB | 0.4738 GiB |

- ctx 4,096(32층·KV32)에서 fp16 2.00 → INT4 group(t,32) 0.5625 GiB(**3.56× 절감**). 스케일·offset 보조 바이트 포함.
- 실제 `QuantizedKVCache`(2층·KV2·d_k4·T8, K INT4 per-channel + V INT8 per-token)가 공식과 정확히 **288B**로 일치합니다.

![KV 캐시 양자화 오차와 어텐션 오차](day11/figures/day11_kv_quant_error.png)

![KV 캐시 양자화 품질과 메모리](day11/figures/day11_kv_quant_quality.png)

## 실험 결과 요약 (Day 12)

draft(작은 모델)가 γ개 토큰을 제안하고 target이 한 번에 검증하는 **Speculative Decoding**을 표준 라이브러리로
구현했습니다. 검증은 lossless rejection sampling(q에서 뽑아 p/q로 수락, 거절하면 `normalize(max(0, p−q))`에서
재추출)이고, 수락 확률은 `a = Σ min(p, q) = 1 − TV(p, q)`, 반복당 기대 토큰은 `E[N] = (1 − a^{γ+1})/(1 − a)`,
지연 모델은 `speedup(γ) = E[N] / (1 + γ·r)`입니다(r = draft 비용 / target 검증 호출 비용).

### 1) 거절 샘플링의 무손실성

- 임의의 (p, q) 120쌍에서 정확 출력 분포와 p의 최대 오차 **1.11e−16**, `|a − (1 − TV)|` 최대 1.11e−16.
- 예시 쌍(p 수락률 0.7224)에서 200,000회 몬테카를로: 수락률 측정 0.7236, 출력 분포 TV(p) **0.0035**,
  "수락된 토큰만 모은 분포" TV(p) **0.1776** — 거절 후 residual 보정이 p를 정확히 복원합니다.

### 2) 초안 잡음 σ에 따른 수락률 (어휘 32, 40쌍 평균)

| σ | 0.1 | 0.25 | 0.5 | 0.75 | 1.0 | 1.5 | 2.0 | 3.0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 수락률 a | 0.964 | 0.911 | 0.827 | 0.731 | 0.650 | 0.502 | 0.397 | 0.303 |
| KL(p‖q) | 0.0042 | 0.0259 | 0.1020 | 0.2462 | 0.4361 | 0.9101 | 1.5995 | 2.7104 |

**속도 모델** `speedup = E[N]/(1 + γ·r)` (γ=1..32 전수 최적 γ, 괄호는 speedup):

| 수락률 a | r=0.1 | r=0.2 | r=0.3 | r=1.0 | γ=4 손익분기 r |
| --- | --- | --- | --- | --- | ---: |
| 0.6 | γ=3 (1.67×) | γ=2 (1.40×) | γ=1 (1.23×) | γ=1 (0.80×) | 0.326 |
| 0.8 | γ=6 (2.47×) | γ=4 (1.87×) | γ=3 (1.55×) | γ=1 (0.90×) | 0.590 |
| 0.9 | γ=10 (3.43×) | γ=7 (2.37×) | γ=5 (1.87×) | γ=1 (0.95×) | 0.774 |
| 0.95 | γ=15 (4.48×) | γ=10 (2.87×) | γ=8 (2.18×) | γ=1 (0.98×) | 0.881 |

### 3) MiniGPT end-to-end — 문법 길이 16, 672토큰 평가, 시드 3개

target(1352p, loss 0.0646) + target 분포에 KL 증류한 작은 draft(324p, loss 0.254), r = 0.341(target 0.219 ms / draft 0.075 ms).

- 탐욕 검증: 프롬프트 24개 × γ {1,2,4,8} 모두 **24/24** target 탐욕 디코딩과 완전 일치.
- 샘플링 무손실성: 프롬프트 `[0]` 뒤 첫 토큰 4,000회 — TV(spec, p_0) **0.0045**, TV(기준선, p_0) 0.0133.

| γ | 수락률 a | E[N] 측정 (공식) | target 스텝/토큰 | 지연 모델 speedup | 순수 Python 벽시계 |
| ---: | ---: | --- | ---: | ---: | ---: |
| 1 | 0.836 | 1.836 (1.836) | 1.089 | 1.369× | 0.653× |
| 2 | 0.789 | 2.578 (2.412) | 1.164 | 1.532× | 0.635× |
| **3** | 0.738 | **3.214** (2.685) | 1.244 | **1.588×** | 0.587× |
| 4 | 0.676 | 3.702 (2.648) | 1.351 | 1.565× | 0.543× |
| 6 | 0.607 | 4.644 (2.469) | 1.507 | 1.524× | 0.486× |
| 8 | 0.438 | 4.506 (1.779) | 1.997 | 1.208× | 0.360× |

- 측정 E[N]이 공식보다 큰 이유: 자리별 수락률이 균일하지 않고(γ=6: 0.908 → 0.344) 앞 자리를 통과한 반복이 더 쉬운 자리라서입니다.
- **target이 계산하는 위치 수는 (γ+1)/E[N]배로 늘어납니다**(γ=8에서 2.00배). 줄어드는 것은 순차 검증 호출 수(γ=4에서 0.27배/토큰)뿐이고,
  순수 Python 순차 구현의 벽시계는 오히려 느립니다(이득은 병렬 패스 하드웨어의 지연 시간 가정 위의 산술).
- draft 비교(γ=4): 증류 324p **1.57×**(a=0.676) / 학습 전 무작위 324p **0.48×**(a=0.034) / target 자체 draft **1.00×**(a=1.000, r=1 — 완벽해도 이득 없음).

![거절 샘플링의 무손실성](day12/figures/day12_rejection_sampling.png)

![Speculative Decoding 속도 모델과 MiniGPT 측정](day12/figures/day12_specdec_speedup.png)

## 실험 결과 요약 (Day 13)

여러 요청이 동시에 쓰는 KV Cache 메모리를 `block_size` 슬롯짜리 물리 블록으로 쪼개고, 시퀀스는 블록 테이블로만
가리키게 한 **PagedAttention**입니다. `fork()`는 블록을 참조 카운트로 공유하고 경계 부분 블록만 copy-on-write로
복사합니다. 서빙은 static batching(배치가 끝나야 다음 배치)과 **continuous batching**(요청이 끝나면 다음 스텝에
바로 슬롯을 채움)을 이산 시뮬레이션으로 비교했습니다.

### 1) 블록 페이징 vs 연속 예약 — 요청 256개, 총 67,199토큰

로그정규 길이(중앙값 200, σ 0.85, [16, 1024], 총 67,199토큰, 평균 262.5, p95 672), 물리 풀 = 256 × 1024 = 262,144슬롯.

- Naive 최대 1024 예약: 유효율 **25.63%** (낭비 74.37%), p95 672 예약도 유효율 39.06%.

| 블록 B | 할당 블록 | 할당 슬롯 | 내부 단편화 | 유효율 | 풀 사용률 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 8,507 | 68,056 | 857 | 98.74% | 25.96% |
| **16** | **4,314** | **69,024** | **1,825** | **97.36%** | **26.33%** |
| 32 | 2,227 | 71,264 | 4,065 | 94.30% | 27.19% |
| 64 | 1,176 | 75,264 | 8,065 | 89.28% | 28.71% |
| 256 | 392 | 100,352 | 33,153 | 66.96% | 38.28% |
| 512 | 289 | 147,968 | 80,769 | 45.41% | 56.45% |

B=16이면 같은 데이터가 풀의 26.33%로 들어갑니다(73.7% 절약). B=1은 낭비 0이지만 블록·테이블 항목이 67,199개로
B=16(4,314개)의 15.6배 — 블록 크기는 단편화와 메타데이터의 맞바꿈입니다.

### 2) 접두사 공유와 copy-on-write (B=16, 꼬리 64토큰)

| N=256, 접두사 P | 공유 없음 블록 | 블록 공유 | 절약 |
| ---: | ---: | ---: | ---: |
| 128 | 3,072 | 1,032 | 66.4% |
| 512 | 9,216 | 1,056 | 88.5% |
| 1024 | 17,408 | 1,088 | 93.8% |
| 2048 | 33,792 | 1,152 | 96.6% |

같은 프롬프트에서 k갈래로 갈라질 때(P=130 → offset 2, G=48): k=8에서 독립 96블록 → fork+COW **40블록**(58.3% 절약,
이론 최소와 일치). COW 복사는 **k−1회**(마지막 남은 참조는 복사 불필요), 복사한 토큰은 (k−1)×2 = 14개뿐 —
블록 전체가 아니라 경계 블록에 채워진 슬롯만 복사합니다.

### 3) Paged 어텐션 등가성

- 무작위 K/V 224케이스(B 7종 × 길이 1..32): dense 어텐션과 최대 절대 오차 **0.0** (224/224 비트 동일).
  남는 슬롯을 1e6으로 오염시킨 161케이스도 오차 0.0 — 길이 이후 슬롯은 읽지 않습니다.
- Day 07 MiniGPT(1,352 파라미터, seed 2026) 탐욕 디코딩: 프롬프트 5개 × B 5종 = **345회 logits 비교**, 최대 오차 **0.0**, 토큰열 불일치 0.
- 프롬프트 prefill 한 번 + fork 두 갈래(COW)를 실제 K/V로: B=2,4,8,16 모두 logits 최대 오차 **0.0**, 갈래당 COW 1회.

### 4) Continuous batching vs static batching

오프라인(요청 128개 동시 도착, 총 33,695토큰, 평균 263.2, p95 746.5):

| max_batch | static 스텝 (점유율) | continuous 스텝 (점유율) | 스텝 비 | static 평균/p95 지연 | continuous 평균/p95 지연 |
| ---: | --- | --- | ---: | --- | --- |
| 4 | 16,384 (0.514) | 8,552 (0.985) | 1.92× | 8,004 / 15,739 | 4,171 / 8,134 |
| 8 | 10,794 (0.390) | 4,575 (0.921) | 2.36× | 5,086 / 10,044 | 2,097 / 4,050 |
| **16** | **6,435 (0.327)** | **2,473 (0.852)** | **2.60×** | 3,011 / 5,840 | 1,071 / 2,048 |
| 32 | 3,836 (0.274) | 1,628 (0.647) | 2.36× | 1,669 / 3,411 | 574 / 1,291 |

- max_batch=16에서 static 5.24 tok/step → continuous **13.63 tok/step** (스텝 하한 2,106에 가까움).
- B=1과 B=128(전부 한 배치)에서는 두 정책이 같고, static 점유율 하한은 E[L]/max(L) ≈ 0.257입니다.
- 온라인(포아송 도착, max_batch=32, ρ=0.82, 요청 311개, 3,000스텝): continuous 처리량 **21.36 vs 9.35 tok/step**,
  평균 지연 **271 vs 2,600스텝**(p95 856 vs 5,210), 슬롯 점유율 0.668 vs 0.292.

![Paged KV Cache 메모리와 접두사 공유](day13/figures/day13_paged_memory.png)

![Continuous batching vs static batching](day13/figures/day13_continuous_batching.png)

## 실험 결과 요약 (Day 14)

`S = QKᵀ/√d`와 `P = softmax(S)`를 HBM에 만들지 않고, Q·K·V를 타일로 쪼개 SRAM 안에서만 계산하며 softmax 통계를
**online softmax**로 갱신하는 **FlashAttention**입니다. causal이면 대각선 위 타일을 통째로 건너뛰고, HBM 트래픽·작업 공간은
산술 모델로 계산했습니다(100 KiB SRAM 예산, fp16).

### 1) 등가성과 online softmax — 근사가 아니다

- 24케이스(N ∈ {16, 64, 256} × B ∈ {1, 4, 16, 64} × causal 유/무, d=16): dense 대비 **최대 절대 오차 8.88e-16**, NaN 0.
- online softmax의 `(m, l)` 자체도 두-패스 값과 l 상대오차 최대 **2.10e-16**.
- 재척도(rescaling)는 블록마다가 아니라 **O(log M)번**: N=512에서 키 타일 512개면 행당 **6.03회**(조화수 기대값 H_M−1 = 5.82),
  32개면 3.02회(기대 3.06). 타일마다 새 최댓값이 오는 구성 최악 순서는 정확히 **M−1 = 31회**(그때도 오차 2.50e-16).
- `rescale=False` 버그(새 최댓값이 오면 m만 올리고 이전 누적에 `exp(m_old−m_new)`를 안 곱함): B=4에서 상대 L2 오차 **0.476**,
  B=16 0.419, B=64 0.298. 타일 하나(B=N)면 재척도 0회라 버그도 안 드러납니다.
- 최댓값을 빼지 않는 naive softmax는 점수가 `log(DBL_MAX) ≈ 709.78`을 넘는 순간 NaN: q_scale=224에서 64행 중 5행,
  q_scale=512에서 **62/64행 NaN**. online tiled는 같은 입력에서 NaN 0·최대 오차 4.44e-16.

### 2) causal 타일 건너뛰기

- N=1024·B=64: 격자 256타일 중 **136타일만 계산(53.1%)**, 타일 면적 기준 마스크 낭비 5.79%. N=8192·B=64면 50.39%.
- N=128 검증: dense causal 대비 최대 오차 7.77e-16, 미래 토큰을 교란해도 과거 행 출력 차이 **0.0**(건너뛴 타일은 아예 안 읽음).

### 3) HBM 트래픽과 작업 공간 (산술, SRAM 100 KiB·fp16)

| d | 타일 B | SRAM | N=16384 Flash/표준 | Flash causal/표준 | 표준 S+P (헤드당) | Flash 타일 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 128 | 96 KiB | **0.251×** | 0.127× | 1024 MiB | 32 KiB |
| 128 | 64 | 72 KiB | 0.996× | 0.502× | 1024 MiB | 8 KiB |

- 점근 비율 `d/(2·Bq)`: d=64는 4배 절감, **d=128은 타일이 64×64밖에 안 들어가 트래픽 이득 ≈ 0** (KV 재읽기가 표준의 S·P 왕복과 같아짐).
  블록 B=128이면 0.50×지만 SRAM 160 KiB로 예산 초과.
- 작업 공간은 O(N²) → O(1): N=16384에서 표준 S+P가 헤드당 1 GiB — 7B급 32헤드면 레이어당 **32 GiB**, 70B급 64헤드면 **64 GiB**
  vs FlashAttention 타일 256 KiB/512 KiB.
- 순수 Python 벽시계는 tiled가 dense보다 1.06~1.07배 **느림** — 속도 이득은 SRAM/HBM 계층이 있는 GPU 커널의 융합에서 나옵니다.

![FlashAttention online softmax — 재척도·안정성·등가성](day14/figures/day14_flashatt_online_softmax.png)

![FlashAttention causal 타일 건너뛰기·HBM IO·작업 공간](day14/figures/day14_flashatt_tiling_io.png)

## 실험 결과 요약 (Day 15)

사전학습 가중치 `W`를 동결하고 업데이트만 저랭크 곱 `ΔW = (α/r)·B A`(`B: out×r`, `A: r×in`, `B=0` 초기화)로 제한하는
**LoRA**입니다. 추론 시에는 `W + (α/r)BA`를 미리 합쳐(merge) 추가 연산을 0으로 만듭니다.

### 1) 병합 등가성 · 초기화 · 기울기

- `B=0` 초기화: `ΔW = 0`, 어댑터 출력 − 기저 출력 = **0.0**. 첫 스텝에서 `∂L/∂A = 0`(A 변화 0.0), `∂L/∂B ≠ 0`(‖grad_B‖ 21.06),
  두 번째 스텝에서야 `‖grad_A‖ = 90.08`.
- 어댑터 경로 `xWᵀ + (α/r)(xAᵀ)Bᵀ` vs 병합 경로 `xW_effᵀ`: 최대 절대 차이 **1.33e-15**(상대 L2 1.31e-16).
  `merge()`는 기저 W를 바꾸지 않고, `unmerge()` 후 출력 차이 0.0. 병합 상태의 `backward()`는 오류로 막힘.
- 수치 미분 기울기 최대 오차: A 5.96e-09, B 2.23e-09, X 4.18e-09. LoRA 모드에서 기저 `grad_W`·`grad_b`는 정확히 0.
- `‖ΔW‖_F = ‖BA‖_F·(α/r)` 선형성 편차 0.0, `A→3A, B→B/3` 불변성 2.22e-16.

### 2) 목표 랭크 적합 — Eckart–Young 하한

16×16 선형층, `x ~ N(0,I)`, Adam lr 0.02, 160스텝, 시드 2개. `||ΔW||_F = 1.0`.

| rank r | 파라미터(%) | rank-3 목표 MSE (이론) | 가중치 상대 오차 (이론) | 가우시안 목표 MSE (이론) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 12.5% | 4.14e-02 (4.17e-02) | 0.8173 (0.8165) | 4.76e-02 (4.64e-02) |
| 2 | 25.0% | 2.20e-02 (2.08e-02) | 0.5836 (0.5774) | 3.35e-02 (3.28e-02) |
| 3 | 37.5% | **1.61e-07** (0) | **0.0016** (0) | — |
| 4 | 50.0% | 4.69e-07 (0) | 0.0027 (0) | 2.15e-02 (1.98e-02) |
| 8 | 100% | 7.15e-06 (0) | 0.0102 (0) | 5.95e-03 (5.17e-03) |
| 전체 파인튜닝 | 100% | 4.81e-05 | 0.0272 | 1.85e-05 |

- rank-3 목표는 r=3에서 오차가 0으로 떨어지고, full-rank 가우시안 목표는 파라미터를 전부 써도(r=8) 5.95e-03이 남습니다.

### 3) 파인튜닝(과제 A → B)과 스펙트럼

742p MLP(16→32 tanh→6)를 과제 A로 사전학습(R² 0.940)한 뒤, 기저 가중치에 rank-2·노름 50% 섭동을 준 과제 B에 적응(3시드, 잡음 바닥 0.0025):

| 설정 | 학습 파라미터 | 과제 B MSE | 망각(과제 A 오차 변화) |
| --- | ---: | ---: | ---: |
| frozen | 0 (0%) | 0.1337 ± 0.0111 | 0 |
| 전체 파인튜닝 | 742 (100%) | 0.00651 ± 0.00003 | +0.1308 |
| LoRA 양층 r=1 | 86 (11.6%) | 0.0283 ± 0.0075 | +0.1016 |
| LoRA 양층 r=2 | 172 (23.2%) | 0.00853 ± 0.0021 | +0.1185 |
| LoRA 양층 r=4 | 344 (46.4%) | **0.00333 ± 0.00066** | +0.1276 |
| LoRA 1층만 r=2 | 96 (12.9%) | 0.0262 ± 0.0074 | +0.1022 |
| LoRA 2층만 r=2 | 76 (10.2%) | 0.0303 ± 0.0080 | +0.1005 |

- 전체 파인튜닝 ΔW의 상위 2개 특이값 에너지: **1층 78.2%·2층 76.8%** (같은 노름 무작위 행렬 29.4%·51.4%).
- 망각은 LoRA r=1·층별 +0.10, r=2 +0.12, r=4 +0.13, 전체 +0.13 — 같은 입력 분포에서 두 과제를 비교해 차이가 작습니다.

### 4) 파라미터 · 메모리 · 추론 산술

| 규격 | 전체 파인튜닝 파라미터 (Adam 상태) | LoRA 전체 선형층 r=16 파라미터 (Adam 상태) | Adam 상태 절감 |
| --- | ---: | ---: | ---: |
| 4096×4096 한 층 | 16,777,216 | r=8: 65,536 (**0.391%**) | — |
| GPT-2 small (124.4M) | 124,439,808 (949.4 MB) | 2,654,208 (2.13%, 20.2 MB) | 46.9× (r=8: 93.8×) |
| 7B급 Llama (6.74B) | 6,738,681,856 (51,412 MB) | 39,976,960 (0.59%, 305 MB) | **168.6×** |

- 추론 오버헤드(병합 전, 7B r=16): 토큰당 39.98M 곱셈-덧셈 = 기본의 0.617% → **병합 후 0**.

![LoRA 랭크 적합·스케일·파라미터 비율](day15/figures/day15_lora_rank_fit.png)

![LoRA 파인튜닝 곡선·파레토·스펙트럼·메모리](day15/figures/day15_lora_finetune_spectrum.png)

## 실험 결과 요약 (Day 16)

FFN 하나를 E개의 expert로 늘리고, 토큰마다 gate가 고른 **top-k expert만** 실행하는 **Mixture of Experts (MoE)**입니다
(Switch Transformer / GShard / Mixtral). 활성 연산은 expert 가중치의 k/E만큼이지만 메모리에는 E개 expert 전부가
올라가 있어야 합니다. load-balancing 보조 손실 `aux = α·E·Σ f_i·P_i`와 capacity
`C = ceil(capacity_factor·N·k/E)`로 expert가 넘치면 토큰을 버립니다.

### 1) 라우팅 기초와 load-balancing 보조 손실

N=1024, d=16, E=8, gate `W ~ N(0, 1/d)` (renormalize top-k):

| top-k | max share | 유효 expert exp(H) | aux | 선택된 확률 질량 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 19.5% | 7.311 | 1.0497 | 0.357 |
| 2 | 14.7% | 7.897 | 1.0186 | 0.554 |
| 4 | 12.8% | 7.999 | 1.0008 | 0.796 |

- expert 0에 bias b를 더하면 점유율 12.4%(b=0) → 39.7%(b=1) → 90.8%(b=3) → 100%(b=8), aux는 1.05 → 7.95.
- 합성 패턴: 균일 1.000 / 확률은 균일한데 배정만 붕괴 1.000 / 배정 붕괴+확률 반반 4.000 / 둘 다 붕괴 8.000.
- **gate가 정확히 0이면** 동점 tie-break로 전원 expert 0에 가는데 확률이 균일해 **aux = 1.0 그대로**입니다(aux의 맹점).
- aux만으로 gate를 학습하면(상수 특징 bias, lr 0.5) aux 2.217 → 1.000, 점유율 70.7% → 12.5%, 15스텝에 균형.

### 2) Capacity와 token dropping (E=8, top-1)

| gate (N=1024) | max share | 유효 expert | aux | 필요 cf = 8·max share | 버림률 cf=1.0 | cf=1.25 | cf=2.0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 직교 (균형) | 13.8% | 7.98 | 1.0024 | 1.10 | **3.03%** | 0% | 0% |
| 무작위 | 17.8% | 7.65 | 1.0288 | 1.42 | 11.52% | 4.20% | 0% |
| 쏠림 (bias) | 50.2% | 4.58 | 1.8526 | 4.02 | **45.02%** | 38.77% | 25.20% |

- 직교 gate에서 cf=1.0 버림률은 N=256 6.25% → 1024 3.03% → 4096 1.39% → 16384 0.26% (~1/√N,
  이항 꼬리 이론 6.58 / 3.30 / 1.65 / 0.82%).
- 버리기 정책(first / highest_prob / random)은 버리는 **개수**가 같고(461개) 남는 배정의 평균 gate 확률만 다릅니다
  (highest_prob 0.473 vs first 0.412). expert-choice는 버림 0·부하 완전 균일 대신 cf=1.0에서 토큰의 15.8%가 0 expert.

### 3) 특화 학습 — 군집별 함수 (4군집, 600/400토큰, 300스텝, 시드 3개)

| 설정 | 총p / 활성p | 평가 MSE | 순도 | 1:1 정확도 | NMI |
| --- | ---: | ---: | ---: | ---: | ---: |
| dense 8→16→8 | 280 / 280 | 0.0428 ± 0.0036 | — | — | — |
| dense 8→32→8 | 552 / 552 | 0.0363 ± 0.0032 | — | — | — |
| MoE top-1 α=0 | 880 / 244 | 0.0170 ± 0.0044 | 83.3% | 79.4% | 0.694 |
| MoE top-1 α=0.01 | 880 / 244 | **0.0157 ± 0.0022** | 83.2% | 83.2% | 0.717 |
| MoE top-1 α=0.05 | 880 / 244 | 0.0175 ± 0.0011 | 81.7% | 81.7% | 0.689 |
| MoE top-1 α=0.2 | 880 / 244 | 0.0258 ± 0.0043 | 73.1% | 73.1% | 0.539 |
| MoE top-2 α=0.05 | 880 / 456 | **0.0139 ± 0.0035** | 85.1% | 79.5% | 0.720 |

- **붕괴 초기화**(expert 0에 92.6% 쏠림): α=0은 95.9%로 더 쏠리고 expert 3개가 죽음(aux 2.85, NMI 0.090, MSE 0.0456)
  — 그런데 **순도는 95.9%로 가장 높음**. α=0.05는 균형 회복(aux 1.005, dead 0, NMI 0.528, MSE 0.0243), α=0.2는 과잉 균형(NMI 0.223).

### 4) 파라미터 · 메모리 · 통신 산술

| 규격 | 총 파라미터 | 활성 파라미터 | 활성 비율 | 희소성 | fp16 총/활성 GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 7B급 Llama dense (E=1) | 6,738,681,856 | 6,738,681,856 | 100.00% | 1.00× | 12.55 / 12.55 |
| Switch 7B급 (E=8, top-1) | 36,234,076,160 | 5,934,424,064 | 16.38% | 6.11× | 67.49 / 11.05 |
| Mixtral 8×7B (E=8, top-2) | 46,703,058,944 | 12,880,191,488 | 27.58% | 3.63× | 86.99 / 23.99 |

- Mixtral 규격 all-to-all dispatch: 레이어당 토큰 16 KiB(숨은 상태 8 KiB의 2배), 32층 한 방향 512 KiB·왕복 1 MiB.

![MoE 라우팅·aux·capacity](day16/figures/day16_moe_routing_load.png)

![MoE 특화 학습·붕괴 초기화·파라미터 산술](day16/figures/day16_moe_specialization_efficiency.png)

## 실험 결과 요약 (Day 17)

Day 12의 Speculative Decoding 기본형(한 줄 γ개 초안 → lossless 거절 샘플링 `min(p,r)` + `norm(max(0,p−r))` 보정,
`E[N]=(1−a^(γ+1))/(1−a)`)을 이어, **후보 트리 검증(Medusa/SpecInfer 계열)·typical acceptance·엔트로피·
7B/70B HBM 대역폭 roofline**을 다룹니다. 후보 집합 C 위로 q를 다시 정규화한 제안 `r = q/Σ_C q`에서도
출력 분포는 정확히 p이고(노드 168개 최대 오차 1.1e−16), 트리의 대가는 노드 수 `b+b²+…+b^d`의 지수 증가입니다.

### 1) 트리 검증과 트리 vs 선형 사슬 (어휘 32, 쌍 40, σ=1.0)

| 구조 | 수락률 a | 깊이 8 E[N] | 노드 수 | 위치당 토큰 |
| --- | ---: | ---: | ---: | ---: |
| 선형 (q 전체 샘플 제안, Day 12) | 0.633 | **2.812** | 8 | **0.351** |
| 트리 b=2 (top-2 제안) | 0.320 | 1.546 | 510 | 0.0030 |
| 트리 b=4 | 0.437 | 1.885 | 87,380 | ~1e−5 |
| 트리 b=8 | 0.529 | 2.235 | 19.2M | ~1e−7 |
| 탐욕 후보 사슬 b=1 | 0.201 | 1.303 | 8 | 0.163 |

- top-b 수락률: σ=1.0에서 b=1 0.20 → b=4 0.44 → b=16 0.60 → b=32(= q 전체 = a_full) 0.63.
- 같은 위치 예산 8에서 선형 E[N] 2.81 vs 최선 트리 1.53. 연산 바운드 위치당 토큰: 선형 d=1 1.63 vs 트리 최선 0.66.
  다만 **탐욕 후보 사슬(1.20~1.30)보다는 트리가 낫다** — Medusa/SpecInfer가 후보 트리를 쓰는 이유.
- tree attention: 각 노드는 접두사 + 자기 조상만 본다(형제·사촌 누수 0, 행 1 개수 = 접두사 + 깊이, 위치 id = 깊이).

### 2) 엔트로피 · typical acceptance

| T (엔트로피 H) | 0.5 (1.59) | 1.0 (2.51) | 1.5 (3.00) | 2.0 (3.20) |
| --- | ---: | ---: | ---: | ---: |
| a_full (q 전체 샘플 제안) | 0.507 | 0.668 | 0.747 | **0.818** |
| a_top1 (탐욕 후보) | 0.257 | 0.230 | 0.136 | **0.101** |
| a_top4 | 0.462 | 0.464 | 0.365 | 0.296 |

- 엔트로피가 오르면 a_full은 오르고 top-1/top-4는 내린다(퍼진 분포일수록 샘플 제안이 유리, 최빈 후보는 불리).
- typical acceptance (ε=0.09, δ=0.3, threshold = min(ε, δ·exp(−H))): 수락 0.658(lossless) → **0.792**, γ=4 E[N] 2.62 → 3.43,
  그러나 **TVD 0.31**(손실). draft가 완벽(σ=0.05, a_full 0.98)해도 TVD 0.14 — 문턱 아래로 잘라낸 target 질량 m≈0.17 때문(`q=p`이면 TVD = m(1−m)).

### 3) 7B/70B HBM 대역폭 roofline (fp16, 배치 1)

| 쌍 | r = P_draft/P_target | 기준선 | α=0.7 최적 γ / 속도비 | α=0.9 최적 γ / 속도비 |
| --- | ---: | ---: | --- | --- |
| 7B + 1B (H100) | 0.183 | 248.6 tok/s | γ=3 → **1.63×** (406 tok/s) | γ=7 → 2.49× |
| 70B + 7B (H100×2) | 0.098 | 48.6 tok/s | γ=4 → **1.99×** | γ=10 → 3.47× |
| 70B + 1B (H100×2) | 0.018 | 48.6 tok/s | γ=8 → **2.80×** (136 tok/s) | γ=20 → **6.56×** (318 tok/s) |

- ridge point = peak TFLOPs / BW: H100 **295 위치**, A100 153, RTX 4090 164. H100 7B 배치 1은 L=1 4.02 ms → L=256 4.06 ms → L=512 6.97 ms(연산 바운드).
- 배치가 ridge를 나눠 쓰면: 70B+1B γ=8(L=9, B_max≈32)은 B=64 1.53×, B=128 **0.79×(손해)**; 7B+1B γ=8은 B=64에서 0.94×.
- KV: 7B MHA 512 KiB/token(배치 32·ctx 2048이면 32 GiB = 가중치의 2.55배), 70B GQA 320 KiB/token(20 GiB).
  70B fp16 138 GB는 H100 2장(TP=2), 4비트 34.5 GB면 H100 1장 10.3 ms(97 tok/s).

![SpecDec Part 2 트리 검증](day17/figures/day17_tree_verification.png)

![SpecDec Part 2 엔트로피·typical·roofline](day17/figures/day17_typical_bandwidth.png)

## 실험 결과 요약 (Day 18)

Day 11의 KV Cache 양자화(캐시에 담긴 K/V)를 이어, **가중치·활성화의 학습 후 양자화(PTQ)**를 다룹니다.
스케일을 어디에 두는가(per-tensor / per-channel / per-group g=128), 활성화 이상치를 어떻게 다루는가(SmoothQuant·AWQ),
반올림 오차를 버리지 않고 어디로 넘기는가(GPTQ), 4비트 가중치가 실제로 몇 바이트이고 GPU에서 몇 배 빨라지는지를
표준 라이브러리 구현과 합성 실험으로 확인합니다.

### 1) 가중치 양자화 오차 — 스케일 배치 (256×512, 이상치 열 8개 ×16)

| 배치 | INT8 대칭 | INT8 비대칭 | INT4 대칭 | INT4 비대칭 |
| --- | ---: | ---: | ---: | ---: |
| per_tensor | 24.45 dB / 8.000 bpp | 24.48 / 8.000 | 5.46 / 4.000 | **−2.92** / 4.000 |
| per_channel | 30.51 / 8.031 | 32.63 / 8.063 | 7.84 / 4.031 | 8.05 / 4.063 |
| group 128 | 34.20 / 8.125 | 37.83 / 8.250 | 10.73 / 4.125 | 13.32 / 4.250 |
| group 64 | 36.63 / 8.250 | 40.90 / 8.500 | 12.98 / 4.250 | 16.28 / 4.500 |
| group 32 | 39.39 / 8.500 | 43.87 / 9.000 | 15.65 / 4.500 | 19.29 / 5.000 |

- INT4 대칭 SQNR: per_tensor 5.46 → per_channel 7.84 → g128 10.73 → g64 12.98 → g32 15.65 dB.
  **g128 하나로 per_channel보다 +2.9 dB**, 보조 비트는 0.125비트뿐입니다.
- 비대칭은 group/per_channel에서 +2.6~3.6 dB 이득이지만, **per_tensor INT4에서는 이상치 열이 min~max를 넓혀
  offset이 치우쳐 −2.92 dB로 붕괴**(대칭 5.46보다 나쁨)합니다. "블록이 좁을수록 비대칭이 좋다".
- 비트 스윕(대칭): 비트당 ~6 dB씩 떨어지고 4비트에서 그룹(g=128~32)이 per_tensor보다 +5.3~10.2 dB.
- 이상치 배율 스윕(INT4 대칭) per_tensor: ×1 10.69 → ×8 **3.88** → ×16 5.46 → ×64 13.22 dB.
  SQNR은 에너지 가중 비율이라 이상치가 신호 에너지를 독점하면 그 열이 상대적으로 정확해져 회복하지만,
  최대 절대 오차는 0.166~0.178로 계속 큽니다. g32는 모든 배율에서 15.6~21.6 dB로 일관되게 높습니다.
- 그룹 크기 스윕(INT4) 대칭/비대칭: g16 18.16/22.39, g32 15.65/19.29, g64 12.98/16.28, g128 10.73/13.32, g256 9.03/10.49 dB.

### 2) 활성화 이상치와 PTQ 방법 (활성화 64토큰×512채널, 이상치 채널 6개)

- 채널별 최대 |x| 상위 6개가 이상치(ch410 32.03 ~ ch506 26.43), 중앙값 2.57 — **최대/중앙값 12.4×**.
- W8A8 per-tensor 기본 0.0334는 W-only INT8(0.0079)의 **4.2배** 오차. SmoothQuant α=0.5에서 0.0173(+5.7 dB),
  W per_channel + X per_token에 얹으면 0.0103(+8.0 dB).
- SmoothQuant α 스윕은 U자: per-tensor 0.0380(α=0) → **0.0173(α=0.5)** → 0.0449(α=1.0).
- AWQ(INT4 g128, W4A16): α=0.3에서 대칭 0.1288→0.0753, 비대칭 0.1015→0.0597로 **오차 42% 감소**.
  α→1에서는 그룹 범위가 폭발해 RTN보다 나빠집니다.

| 방법 | 출력 상대 오차 | SQNR |
| --- | ---: | ---: |
| W-only INT8 per_channel 대칭 | 0.00787 | 42.08 dB |
| W-only INT4 g128 대칭 RTN | 0.12883 | 17.80 |
| W8A8 per-tensor / per-tensor (기본) | 0.03343 | 29.52 |
| W8A8 per_channel / per_token | 0.02602 | 31.69 |
| SmoothQuant α=0.5 (W·X per-tensor) | **0.01733** | 35.22 |
| SmoothQuant α=0.5 (W per_channel, X per_token) | **0.01034** | 39.71 |
| AWQ INT4 g128 α=0.3 비대칭 | 0.05972 | 24.48 |

### 3) GPTQ 오차 보상 (64×128, AR(1) ρ=0.9 입력 + 이상치 열 4개 ×6)

- 4bit g32: RTN 출력 0.0764 → GPTQ **0.0498** (−35%, +3.7 dB), 가중치 오차는 0.0789 → 0.1098 (+39%).
  **GPTQ는 "가중치를 더 잘 양자화"하는 게 아니라 출력이 보는 방향으로 오차를 재분배**합니다.
- 3비트에서도 출력 0.1579 → 0.1096(+3.2 dB), 대칭 4bit g32 0.0909 → 0.0608(+3.5 dB).
- act_order(per_channel): 출력 0.0651 → 0.0599(+0.7 dB), 가중치 오차는 더 커집니다.
  damp 0.001 → 0.0567(과소 보정), **0.01 → 0.0498(최선)**, 0.1 → 0.0506.

### 4) 메모리 · 대역폭 산술 (H100 SXM 80GB·3.35 TB/s, 배치 1 디코드)

| 포맷 | 7B 가중치 GB | 7B 토큰/초 (배속) | 70B 가중치 GB | 70B GPU | 70B 토큰/초 (배속) |
| --- | ---: | ---: | ---: | ---: | ---: |
| fp16 | 13.477 | 248.6 (×1.00) | 137.956 | 2 | 48.6 (×1.00) |
| INT8 per_channel 대칭 | 6.742 | 496.9 (×2.00) | 69.012 | 1 | 48.5 (×0.9995) |
| INT4 g128 대칭 | 3.475 | 964.1 (×3.88) | 35.567 | 1 | 94.2 (×1.94) |
| INT4 g128 비대칭 | 3.580 | 935.8 (×3.76) | 36.645 | 1 | 91.4 (×1.88) |
| INT3 g128 비대칭 | 2.738 | 1,223.7 (×4.92) | 28.022 | 1 | 119.5 (×2.46) |

- **70B INT8의 함정**: 가중치 바이트는 절반이지만 GPU가 2장→1장이 되어 대역폭도 절반 → 48.5 vs 48.6 tok/s로 **이득 0(×0.9995)**.
  INT4(35.6 GB, 1장)에서야 ×1.94.
- 보조 비트의 실체: INT4 g128 대칭 4.125, g128 비대칭 4.25, g32 비대칭 5.0 bpw.
- KV 등가 컨텍스트(7B MHA 512 KiB/토큰): fp16 25.7k 토큰 → INT4 6.6k 토큰. 가중치를 줄이면 같은 KV 캐시가 상대적으로 일찍 지배합니다.

![Weight Quantization 오차](day18/figures/day18_weight_quant_error.png)

![활성화 이상치·SmoothQuant·대역폭](day18/figures/day18_outlier_smooth_bandwidth.png)

## 실험 결과 요약 (Day 19)

Day 01~18이 경사하강법·옵티마이저·트랜스포머 블록·어텐션·토크나이저·서빙·LoRA·MoE·양자화를 다뤘다면,
Day 19는 처음으로 **선호 데이터(preference pair)로 모델을 정렬(alignment)하는 문제**를 다룹니다.
Bradley-Terry(BT) 보상 모델과 DPO(Direct Preference Optimization)를 표준 라이브러리만으로 구현하고,
tabular contextual bandit과 작은 자기회귀 언어모델(MarkovLM)에서 **KL-정규화 최적 정책 π*_β**와 직접 비교합니다.

- BT 보상 모델: `P(y_w ≻ y_l | x) = σ(r(x,y_w) − r(x,y_l))`, 쌍 손실 `−log σ(m)`.
- DPO: 암묵적 보상 `r̂_θ = β log(π_θ/π_ref)`, 손실 `−log σ(r̂_w − r̂_l)`, 기울기 가중치 `σ(−m)`.
  KL-정규화 최적해를 뒤집으면 보상 차이에서 분할 함수 `β log Z(x)`가 상쇄되므로 보상 모델도 RL 루프도 필요 없습니다.
- softmax 정책에서는 `−p`까지 상쇄되어 그래디언트가 `−β·σ(−m)·(1[k=y_w] − 1[k=y_l])`로 끝납니다.

### 1) BT 보상 모델 vs DPO — 데이터 스케일링 (프롬프트 4×응답 6, 특징 5차원, 베이즈 상한 0.7624)

| N | BT RM 정확도 | DPO 정확도 | BT RM log-loss | BT RM Brier |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 0.648 ± 0.037 | 0.517 ± 0.081 | 0.808 | 0.253 |
| 32 | 0.709 ± 0.039 | 0.638 ± 0.028 | 0.630 | 0.201 |
| 64 | 0.734 ± 0.025 | 0.650 ± 0.041 | 0.532 | 0.179 |
| 128 | 0.750 ± 0.007 | 0.725 ± 0.011 | 0.525 | 0.173 |
| 256 | 0.751 ± 0.010 | 0.736 ± 0.014 | 0.502 | 0.167 |
| 512 | 0.756 ± 0.008 | 0.747 ± 0.005 | 0.500 | 0.166 |
| 1024 | 0.758 ± 0.006 | 0.742 ± 0.004 | 0.500 | 0.165 |

- 작은 N에서는 특징을 공유하는 선형 BT RM(파라미터 5개)이 프롬프트별 로짓을 따로 두는 tabular DPO(24개)보다
  sample-efficient합니다(N=16: 0.648 vs 0.517). N이 커지면 DPO도 상한 근처까지 따라붙습니다(0.742 vs 상한 0.762).
- BT RM(N=1024): 확률 보정 평균 예측 0.5008 vs 실제 양성 비율 0.496, Brier 0.1648.
  가중치 복원 코사인 유사도 **0.9972**(MAE 0.0389) — 쌍 선호만으로 5차원 보상을 거의 그대로 복원합니다.

### 2) DPO bandit — 이론 최적 정책과의 일치, β 스윕 (프롬프트 3×응답 4, 학습 3,000쌍)

| β | DPO 기대 보상 | DPO KL | J | J* | J 갭 | TV(π_θ, π*) | held-out 정확도 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.1 | 1.1988 | 1.1956 | 1.0793 | 1.0793 | 0.00005 | 0.0014 | 0.727 |
| 0.2 | 1.1767 | 1.0443 | 0.9679 | 0.9689 | 0.00105 | 0.0146 | 0.727 |
| 0.35 | 1.1025 | 0.7502 | 0.8400 | 0.8440 | 0.00400 | 0.0350 | 0.727 |
| 0.5 | 1.0201 | 0.5351 | 0.7525 | 0.7583 | 0.00580 | 0.0433 | 0.727 |
| 0.75 | 0.9036 | 0.3251 | 0.6598 | 0.6660 | 0.00621 | 0.0434 | 0.727 |
| 1.0 | 0.8161 | 0.2135 | 0.6026 | 0.6081 | 0.00551 | 0.0379 | 0.727 |
| 1.5 | 0.7005 | 0.1093 | 0.5365 | 0.5406 | 0.00405 | 0.0279 | 0.727 |
| 2.0 | 0.6305 | 0.0653 | 0.4998 | 0.5029 | 0.00308 | 0.0214 | 0.727 |

- β 8개 모두 목표 갭 0.00005~0.0062, TV 0.0014~0.0434 — DPO 해가 KL-정규화 최적 정책 π*_β에 거의 정확히 닿습니다.
- β가 커지면 KL(1.196→0.065)과 기대 보상(1.199→0.631)이 함께 줄고, DPO 포인트가 이론적 보상–KL 프론티어 위에 놓입니다.
  β>0이면 쌍 정확도는 β와 무관(0.727) — β가 바꾸는 것은 확률의 크기입니다.
- 암묵적 보상 r̂과 참 보상의 상관계수 0.9894(β=1.0), 응답 쌍 18개의 차이 부호 모두 일치.

### 3) MarkovLM — DPO vs SFT-on-chosen (프롬프트 2, 어휘 5, 길이 3, 응답 125개 완전 열거, 파라미터 60개)

| 방법 | 기대 보상 | KL | J | J 갭 | TV(π_θ, π*) | held-out 정확도 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SFT-on-chosen | 0.972 ± 0.048 | 0.825 | 0.146 | 1.087 | 0.522 | **0.613 ± 0.033** |
| DPO β=0.25 | 3.743 ± 0.422 | 4.713 | 2.565 | 0.263 | 0.378 | **0.793 ± 0.007** |
| DPO β=0.5 | 3.360 ± 0.270 | 3.512 | 1.604 | 0.354 | 0.434 | **0.789 ± 0.001** |
| DPO β=1.0 | 2.335 ± 0.221 | 1.392 | 0.943 | 0.290 | 0.279 | **0.788 ± 0.008** |
| DPO β=2.0 | 1.410 ± 0.073 | 0.422 | 0.566 | 0.167 | 0.156 | **0.788 ± 0.002** |

- DPO는 SFT-on-chosen보다 held-out 쌍 정확도가 **+17.5%p** 높습니다(0.788~0.793 vs 0.613).
  chosen만 밀어 올리는 SFT는 rejected를 낮추는 힘이 없어 선호 순위를 잘 못 배웁니다.
- β=0.5는 100~150스텝에서 0.797 정점 후 250스텝 0.789로 내려앉고 KL은 2.16→3.51로 계속 커집니다 — 표본 400쌍의 잡음에 과최적화.
  β=0.5·1.0·2.0에서 최종 KL이 이론 최적 KL보다 큽니다(3.51 vs 2.37, 1.39 vs 0.89, 0.42 vs 0.28).

### 4) 기울기 가중치 σ(−m)의 역할 (같은 bandit, 1,500스텝)

| β | 변형 | 기대 보상 | KL | J | J 갭 | TV | 최종 평균 마진 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.5 | DPO | 1.0201 | 0.535 | 0.7525 | **0.0058** | 0.043 | 0.553 |
| 0.5 | unweighted | 0.9752 | 0.692 | 0.6292 | **0.1291** | 0.239 | 23.43 |
| 1.0 | DPO | 0.8161 | 0.214 | 0.6026 | **0.0055** | 0.038 | 0.553 |
| 1.0 | unweighted | 0.9752 | 0.692 | 0.2832 | **0.3250** | 0.248 | 46.87 |

- unweighted는 마진을 23~47까지 키우며 KL 0.692에서 목표 갭이 되레 커집니다. **σ(−m)가 최적점에서 기울기를 끄는 장치**입니다.
- 두 변형 모두 held-out 정확도는 0.727로 같습니다 — 순위는 같고 확률의 크기(KL)만 달라집니다.

![BT RM vs DPO](day19/figures/day19_bt_rm_vs_dpo.png)

![DPO 보상–KL 프론티어·MarkovLM 학습](day19/figures/day19_dpo_frontier_sequences.png)

## 실험 결과 요약 (Day 20)

Day 19가 선호 데이터로 정책을 직접 최적화하는 DPO를 다뤘다면, Day 20은 **보상(모델)을 받아 정책을 RL로 최적화하는 2단계 파이프라인의 2단계** —
PPO(Proximal Policy Optimization)의 세 부품 **Clipped surrogate · GAE(λ) · KL 페널티**를 표준 라이브러리만으로 구현합니다.

- PPO-Clip: `ρ = π_θ(a|s)/π_old(a|s)`, `f(ρ, Â) = min(ρÂ, clip(ρ, 1−ε, 1+ε)Â)`, `L = −mean f`.
  log-확률에 대한 손실 기울기 계수는 unclipped `−ρÂ`, clipped `0` — 클립은 "기울기 스위치"입니다.
- GAE(λ): `δ_t = r_t + γV(s_{t+1}) − V(s_t)`, `Â_t = δ_t + γλÂ_{t+1}`.
  critic이 틀렸을 때의 정확한 편향 `B_t(s,a)`를 후진 재귀로 계산해 몬테카를로 편향과 대조합니다.
- KL 페널티: 보상 페널티 `r − β(log π_old − log π_ref)`(고전 PPO-RLHF)와 손실 `+β KL(π_θ‖π_ref)` 두 방식.
  최적점은 Day 19의 닫힌 해 `π*_β ∝ π_ref exp(r*/β)`입니다.

### 1) 고정 배치 다중 에폭 — PPO-Clip의 신뢰 영역 (프롬프트 4×응답 5, 관측 잡음 σ=0.8, 같은 40샘플 배치를 40에폭 재사용, 시드 5개)

| 변형 | 참 기대 보상 | 배치 중요도가중 추정 | 과적합 격차 | KL(π_epoch‖π_old) | 엔트로피 | 클립 비율 | 최대 ‖log ρ‖ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| unclipped (클립 없음) | 0.7339 ± 0.0865 | 1.2676 ± 0.1893 | **0.5337** | **1.3287** | **0.2807** | 0.00 | **4.579** |
| ε=0.5 | 0.5359 ± 0.0412 | 0.8050 ± 0.0866 | 0.2690 | 0.3475 | 1.2620 | 0.59 | 2.180 |
| ε=0.2 | 0.4712 ± 0.0377 | 0.6614 ± 0.0915 | 0.1903 | 0.1567 | 1.4527 | **0.645** | 1.231 |
| ε=0.1 | 0.4422 ± 0.0305 | 0.5875 ± 0.0803 | 0.1453 | 0.0969 | 1.5125 | 0.655 | 0.970 |

- 시작(균일 정책) 기대 보상 0.3425, 이론 최적 0.975. 세 클립 변형은 KL 0.10~0.35·엔트로피 1.26~1.51에서 멈추지만
  unclipped는 KL 1.33·엔트로피 0.28까지 붕괴하고 과적합 격차가 0.534입니다.
- ε=0.2는 샘플의 64.5%(양의 우위 0.320·음의 우위 0.325)에서 기울기를 껐고, epoch 20 부근에서 참 보상이 포화합니다.
- 다만 softmax 행을 공유하므로 clip이 비율을 1±ε로 강제하지는 않습니다(ε=0.2인데 최대 |log ρ| 1.23).

### 2) GAE(λ) 편향–분산 (유한 지평 T=4, 상태 2×행동 2, γ=0.9, 궤적 8,000개)

| λ | exact MSE | half 편향 / 분산 / MSE | zero 편향 / 분산 / MSE | noisy 편향 / 분산 / MSE |
| ---: | ---: | ---: | ---: | ---: |
| 0.00 | 0.0629 | +0.1605 / 0.0730 / 0.0987 | +0.3218 / 0.1303 / 0.2338 | −0.0275 / 0.1785 / 0.1792 |
| 0.25 | 0.0699 | +0.1972 / 0.0764 / 0.1153 | +0.3954 / 0.1191 / 0.2755 | −0.0501 / 0.1729 / **0.1754** |
| 0.50 | 0.0952 | +0.2507 / 0.0977 / 0.1606 | +0.5028 / 0.1262 / 0.3789 | −0.0868 / 0.1871 / 0.1946 |
| 0.75 | 0.1566 | +0.3266 / 0.1583 / 0.2650 | +0.6555 / 0.1786 / 0.6082 | −0.1432 / 0.2356 / 0.2561 |
| 0.90 | 0.2278 | +0.3855 / 0.2344 / 0.3830 | +0.7737 / 0.2617 / 0.8603 | −0.1889 / 0.2977 / 0.3334 |
| 0.95 | 0.2606 | +0.4075 / 0.2706 / 0.4367 | +0.8181 / 0.3043 / 0.9736 | −0.2063 / 0.3274 / 0.3699 |
| 1.00 | 0.2992 | +0.4309 / 0.3139 / 0.4996 | +0.8651 / 0.3568 / 1.1053 | −0.2250 / 0.3628 / 0.4134 |

- 해석적 편향 재귀 vs 몬테카를로 편향의 최대 차 **0.0033**. exact critic은 편향 0, MSE가 λ=0 0.0629 → λ=1 0.2992.
- 계통적으로 틀린 half/zero critic은 λ=0이 최선(λ를 키우면 편향이 2~2.7배), 잡음 critic(σ=0.4)은 **λ=0.25에서 MSE 최소 0.1754**.

### 3) PPO + KL 페널티 → KL-정규화 최적 정책 (Day 19와 같은 bandit, 200 iteration × 4에폭, 시드 2개)

| β | PPO 기대 보상 | PPO KL | J* | J 갭 | TV(π, π*) | 엔트로피 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.1 | 1.1970 | 1.1826 | 1.0793 | 0.00051 | 0.0012 | 0.0291 |
| 0.2 | 1.1674 | 0.9940 | 0.9689 | 0.00036 | 0.0010 | 0.2287 |
| 0.35 | 1.0826 | 0.6818 | 0.8440 | 0.00005 | 0.0003 | 0.5644 |
| 0.5 | 0.9976 | 0.4786 | 0.7583 | **0.00003** | 0.0030 | 0.7886 |
| 0.75 | 0.8786 | 0.2847 | 0.6660 | 0.00099 | 0.0156 | 1.0098 |
| 1.0 | 0.7957 | 0.1891 | 0.6081 | 0.00157 | 0.0201 | 1.1160 |
| 1.5 | 0.6967 | 0.1063 | 0.5406 | 0.00333 | 0.0262 | 1.2086 |
| 2.0 | 0.6205 | 0.0619 | 0.5029 | 0.00613 | 0.0342 | 1.2716 |

- β 8개 모두 목표 갭 **0.00003~0.0061**, TV 0.0003~0.0342 — PPO+KL이 닫힌 해 π*_β에 거의 정확히 닿습니다(Day 19 DPO와 같은 오더).
- 대조군(β=0.5 기준): KL 페널티 없음은 보상 1.199(최대)·KL 1.204로 폭주해 **J 갭 0.1612·TV 0.275·엔트로피 0.007**(reward hacking),
  손실에 KL 직접(`kl_in_loss`)은 J 갭 0.00468·TV 0.030으로 같은 최적점에 도달합니다.
- β=0.5 학습 곡선: KL 페널티는 갭 0.383 → 0.0099(10 it) → 0.00003(100 it); 페널티 없음은 갭이 0.06(10 it) → 0.161(200 it)로 커집니다.

![PPO-Clip 신뢰 영역](day20/figures/day20_ppo_clip_trust_region.png)

![GAE 편향–분산과 PPO+KL 최적점](day20/figures/day20_gae_kl_optimum.png)

## 폴더 구조

```
.
├── README.md
├── .gitignore
├── day01_gradient_descent/
│   ├── gd_linear_regression.py   # 모델·손실·기울기·학습·학습률 비교 실험
│   ├── test_gd.py                # unittest / pytest 공용 단위 테스트
│   └── NOTES.md                  # 수식 정리와 실습 결과
├── day02/
│   ├── optimizers.py             # SGD·Momentum·RMSProp·Adam 구현 + 학습 루프
│   ├── experiment.py             # 학습률 탐색, 최종 비교, 결과 JSON 저장
│   ├── plot_results.py           # 그림 생성(matplotlib, 선택)
│   ├── test_optimizers.py        # 단위 테스트 36개
│   ├── NOTES.md                  # 수식 정리와 실험 해석
│   ├── results/day02_results.json
│   └── figures/
│       ├── day02_trajectory.png
│       └── day02_loss_curves.png
├── day03/
│   ├── schedulers.py             # ConstantLR·StepLR·CosineAnnealingLR·WarmupCosineLR
│   ├── optimizers.py             # SGD(스케줄 연동)·Adam+L2·AdamW + 학습 루프
│   ├── experiment.py             # 스케줄 비교·가중치 감쇠 비교, 결과 JSON 저장
│   ├── plot_results.py           # 그림 생성(matplotlib, 선택)
│   ├── test_schedulers.py        # 스케줄러 단위 테스트
│   ├── test_optimizers.py        # 옵티마이저·실험 단위 테스트 (합계 60개)
│   ├── NOTES.md                  # 수식 정리와 실험 해석
│   ├── results/day03_results.json
│   └── figures/
│       ├── day03_lr_schedules.png
│       └── day03_adam_vs_adamw.png
├── day04/
│   ├── normalization.py          # BatchNorm1d·LayerNorm(+running 통계, 학습/추론 모드)
│   ├── dropout.py                # Inverted / Classic Dropout
│   ├── mlp.py                    # Linear·Tanh·MLP + 미니배치 SGD 학습 루프
│   ├── experiment.py             # 정규화×스케일·배치 크기·드롭아웃 실험, 결과 JSON 저장
│   ├── plot_results.py           # 그림 생성(matplotlib, 선택)
│   ├── test_normalization.py     # 정규화 단위 테스트
│   ├── test_dropout.py           # 드롭아웃 단위 테스트
│   ├── test_mlp.py               # Linear/Tanh/MLP·학습 루프 테스트 (day04 합계 96개)
│   ├── test_experiment.py        # 데이터 생성·집계·저장 도우미 테스트
│   ├── NOTES.md                  # 수식 정리와 실험 해석
│   ├── results/day04_results.json
│   └── figures/
│       ├── day04_norm_batchnorm_vs_layernorm.png
│       └── day04_inverted_dropout.png
├── day05/
│   ├── attention.py            # softmax·ScaledDotProductAttention·MultiHeadAttention·위치 인코딩
│   ├── experiment.py           # 스케일·이중 조회·마스크 실험, 결과 JSON 저장
│   ├── plot_results.py         # 그림 생성(matplotlib, 선택)
│   ├── test_attention.py       # 어텐션 단위 테스트
│   ├── test_multihead.py       # Multi-Head·마스크·순서 등변성 테스트
│   ├── test_experiment.py      # 실험·데이터·Adam·저장 도우미 테스트 (day05 합계 98개)
│   ├── NOTES.md                # 수식 정리와 실험 해석
│   ├── results/day05_results.json
│   └── figures/
│       ├── day05_scaled_dot_product.png
│       └── day05_multihead_attention.png
├── day06/
│   ├── transformer.py            # 활성화(ReLU·GELU·GELU_tanh·tanh)·FeedForward·TransformerBlock·TransformerStack
│   ├── experiment.py             # 잔차·Pre/Post-LN 초기화 기울기·학습 비교·FFN 활성화 실험, 결과 JSON 저장
│   ├── plot_results.py           # 그림 생성(matplotlib, 선택)
│   ├── test_transformer.py       # 활성화·도우미 단위 테스트
│   ├── test_feedforward.py       # FeedForward 순전파·역전파 테스트
│   ├── test_block.py             # TransformerBlock·TransformerStack 테스트
│   ├── test_experiment.py        # 실험·데이터·저장 도우미 테스트 (day06 합계 71개)
│   ├── NOTES.md                  # 수식 정리와 실험 해석
│   ├── results/day06_results.json
│   └── figures/
│       ├── day06_residual_preln_postln.png
│       └── day06_ffn_activations.png
├── day07/
    ├── decoder.py                # TokenEmbedding·LMHead·교차 엔트로피·KVCache·MiniGPT·greedy_decode
    ├── sampling.py               # Temperature softmax·Top-k·Top-p·샘플링·엔트로피
    ├── experiment.py             # 학습·KV Cache 비용·샘플링 실험, 결과 JSON 저장
    ├── plot_results.py           # 그림 생성(matplotlib, 선택)
    ├── test_decoder.py           # 임베딩·LM Head·손실·MiniGPT 역전파·KV Cache 동치성 테스트
    ├── test_sampling.py          # Temperature·Top-k·Top-p·샘플링·엔트로피 테스트
    ├── test_experiment.py        # 문법·학습·KV 실험·샘플링 실험·저장 테스트 (day07 합계 47개)
    ├── NOTES.md                  # 수식 정리와 실험 해석
    ├── results/day07_results.json
    └── figures/
        ├── day07_training_kvcache.png
        └── day07_sampling.png
├── day08/
    ├── bpe.py                    # 사전 토큰화·BPETokenizer·train_bpe·바이트-유니코드 표
    ├── baselines.py              # CharTokenizer·WordTokenizer 기준선
    ├── experiment.py             # 어휘 격자·기준선·머지 동향·토큰 사용 실험, 결과 JSON 저장
    ├── plot_results.py           # 그림 생성(matplotlib, 선택)
    ├── test_bpe.py               # 사전 토큰화·학습·인코딩·스냅샷·예외 테스트
    ├── test_baselines.py         # 문자 수준·단어 수준 기준선 테스트
    ├── test_experiment.py        # 분할·어휘 격자·기준선·머지·사용·저장 테스트 (day08 합계 89개)
    ├── NOTES.md                  # 수식 정리와 실험 해석
    ├── results/day08_results.json
    └── figures/
        ├── day08_bpe_compression.png
        └── day08_bpe_analysis.png
├── day09/
    ├── positional.py             # sinusoidal PE(각속도·파장·인코딩·상대 내적)·RoPE(회전·역회전·닫힌 공식·자기 유사도)
    ├── probe.py                  # 위치 전용 attention head(5가지 인코딩)·Adam·score_kernel·train_head
    ├── experiment.py             # sinusoidal 구조·RoPE 성질·상대 오프셋 외삽 실험, 결과 JSON 저장
    ├── plot_results.py           # 그림 생성(matplotlib, 선택)
    ├── test_positional.py        # sinusoidal PE·RoPE 회전·공식·이동 불변성 테스트
    ├── test_probe.py             # head 구조·수치 미분 대조·Adam·커널 진단 테스트
    ├── test_experiment.py        # 실험 도우미·세 실험 함수·저장 테스트 (day09 합계 78개)
    ├── NOTES.md                  # 수식 정리와 실험 해석
    ├── results/day09_results.json
    └── figures/
        ├── day09_sinusoidal_rope_properties.png
        └── day09_offset_attention.png
├── day10/
    ├── gqa.py                    # GroupedQueryAttention(MHA·GQA·MQA)·GQAKVCache·decode_step·mean_pool_kv_to_gqa
    ├── experiment.py             # 구조·캐시·디코딩 비용·품질/uptraining 실험, 결과 JSON 저장
    ├── plot_results.py           # 그림 생성(matplotlib, 선택)
    ├── test_gqa.py               # 순전파·역전파·동치성·평균 풀링 테스트
    ├── test_cache.py             # KV Cache·decode_step·비용 공식 테스트
    ├── test_experiment.py        # 실험 도우미·네 실험 함수·저장 테스트 (day10 합계 68개)
    ├── NOTES.md                  # 수식 정리와 실험 해석
    ├── results/day10_results.json
    └── figures/
        ├── day10_gqa_mqa_structure.png
        └── day10_gqa_quality.png
├── day11/
    ├── kvquant.py                # 균일 양자화(대칭·비대칭)·5가지 블록 배치·QuantizedMatrix/KVCache·저장량 공식
    ├── experiment.py             # 양자화 오차·어텐션 오차·품질·메모리 실험, 결과 JSON 저장
    ├── plot_results.py           # 그림 생성(matplotlib, 선택)
    ├── test_kvquant.py           # 검증·블록 배치·저장 바이트·오차 지표·QuantizedKVCache 테스트
    ├── test_attention_quant.py   # softmax·어텐션 오차 지표·양자화 KV 캐시 순전파 테스트
    ├── test_experiment.py        # 데이터 생성·네 실험 함수·저장 테스트 (day11 합계 78개)
    ├── NOTES.md                  # 수식 정리와 실험 해석
    ├── results/day11_results.json
    └── figures/
        ├── day11_kv_quant_error.png
        └── day11_kv_quant_quality.png
├── day12/
    ├── specdec.py                # 거절 샘플링·탐욕 검증·E[N]/speedup 산술·KVCache 되감기
    ├── engine.py                 # MiniGPT KV Cache 위 SpeculativeDecoder·GenerationStats·생성 루프
    ├── experiment.py             # 무손실성·수락률/속도·MiniGPT end-to-end 실험, 결과 JSON 저장
    ├── plot_results.py           # 그림 생성(matplotlib, 선택)
    ├── test_specdec.py           # 확률 이론·검증 규칙·속도 산술·캐시 되감기 테스트
    ├── test_engine.py            # SpeculativeDecoder·캐시 정합성·무손실성·통계 테스트
    ├── test_experiment.py        # 실험 도우미·거절/수락률 실험·학습 도우미·저장 JSON 검증 (day12 합계 91개)
    ├── NOTES.md                  # 수식 정리와 실험 해석
    ├── results/day12_results.json
    └── figures/
        ├── day12_rejection_sampling.png
        └── day12_specdec_speedup.png
├── day13/
    ├── paged.py                  # BlockAllocator·PagedSequence(COW)·PagedKVCache·paged_attention·MiniGPT paged_forward_step
    ├── scheduler.py              # lognormal_lengths·poisson_arrivals·simulate_static·simulate_continuous·completion_curve
    ├── experiment.py             # 메모리·접두사 공유·어텐션 등가성·배칭 실험, 결과 JSON 저장
    ├── plot_results.py           # 그림 생성(matplotlib, 선택)
    ├── test_paged.py             # 할당자·블록 테이블·COW·paged 어텐션·MiniGPT 등가성 테스트
    ├── test_scheduler.py         # 통계·워크로드 생성·static/continuous 시뮬레이션·완료 곡선 테스트
    ├── test_experiment.py        # 실험 도우미·네 실험 함수·저장 JSON/그림 검증 (day13 합계 72개)
    ├── NOTES.md                  # 수식 정리와 실험 해석
    ├── results/day13_results.json
    └── figures/
        ├── day13_paged_memory.png
        └── day13_continuous_batching.png
├── day14/
    ├── flashatt.py               # dense/naive 참조 어텐션·OnlineSoftmaxRow·tiled_attention·TileStats·오차 지표
    ├── io_model.py               # SRAM 타일 예산·tile_schedule·표준/Flash HBM 트래픽·작업 공간·조화수
    ├── experiment.py             # 등가성·재척도·안정성·causal·IO 산술·벽시계 실험, 결과 JSON 저장
    ├── plot_results.py           # 그림 생성(matplotlib, 선택)
    ├── test_flashatt.py          # 검증·참조 어텐션·online softmax·타일 어텐션·지표 테스트
    ├── test_io.py                # SRAM 예산·타일 스케줄·HBM 트래픽·작업 공간 테스트
    ├── test_experiment.py        # 실험 도우미·여섯 실험 함수·저장 JSON/그림 검증 (day14 합계 75개)
    ├── NOTES.md                  # 수식 정리와 실험 해석
    ├── results/day14_results.json
    └── figures/
        ├── day14_flashatt_online_softmax.png
        └── day14_flashatt_tiling_io.png
├── day15/
    ├── lora.py                   # LoRALinear·LoRAMLP·병합/해제·Jacobi 고유값·특이값·저랭크 행렬 생성
    ├── experiment.py             # 병합 등가성·랭크 적합·파인튜닝/스펙트럼·파라미터/메모리 산술 실험, 결과 JSON 저장
    ├── plot_results.py           # 그림 생성(matplotlib, 선택)
    ├── test_lora.py              # 검증·행렬 도우미·순/역전파 수치 미분·병합·저랭크 생성 테스트
    ├── test_spectrum.py          # Jacobi 고유값·특이값·에너지·Eckart–Young 테스트
    ├── test_mlp.py               # LoRAMLP 모드별 파라미터 수·수치 미분·Adam 학습·apply_linear 테스트
    ├── test_experiment.py        # 실험 도우미·축소 실험 함수·저장 JSON/그림 검증 (day15 합계 73개)
    ├── NOTES.md                  # 수식 정리와 실험 해석
    ├── results/day15_results.json
    └── figures/
        ├── day15_lora_rank_fit.png
        └── day15_lora_finetune_spectrum.png
├── day16/
    ├── moe.py                    # softmax·top-k·load balancing aux·capacity 버리기·expert-choice·Expert·MoELayer
    ├── experiment.py             # 라우팅·aux·capacity·특화 학습·파라미터/통신 산술 실험, 결과 JSON 저장
    ├── plot_results.py           # 그림 생성(matplotlib, 선택)
    ├── test_routing.py           # softmax·top-k·부하 지표·aux·capacity·expert-choice 테스트
    ├── test_moe.py               # Expert·MoELayer 순/역전파 수치 미분·renorm gate 기울기 0·capacity 버리기 테스트
    ├── test_experiment.py        # 실험 도우미·축소 실험 함수·저장 JSON/그림 검증 (day16 합계 94개)
    ├── NOTES.md                  # 수식 정리와 실험 해석
    ├── results/day16_results.json
    └── figures/
        ├── day16_moe_routing_load.png
        └── day16_moe_specialization_efficiency.png
├── day17/
    ├── treespec.py               # 제한 제안 거절 샘플링·초안 트리/tree attention·E[N]·typical acceptance·모델/roofline 규격
    ├── experiment.py             # 트리 무손실성·트리 vs 선형·엔트로피/typical·7B/70B 대역폭 산술 실험, 결과 JSON 저장
    ├── plot_results.py           # 그림 생성(matplotlib, 선택)
    ├── test_treespec.py          # 확률 도우미·제한 제안 무손실성·트리 마스크·E[N]·typical·규격/roofline 테스트
    ├── test_experiment.py        # 실험 도우미·축소/전체 실험 함수·저장 JSON/그림 검증 (day17 합계 91개)
    ├── NOTES.md                  # 수식 정리와 실험 해석
    ├── results/day17_results.json
    └── figures/
        ├── day17_tree_verification.png
        └── day17_typical_bandwidth.png
├── day18/
│   ├── quantptq.py             # 대칭/비대칭 균일 양자화·스케일 배치·SmoothQuant·AWQ·GPTQ·메모리/대역폭 산술
│   ├── experiment.py           # 가중치 오차·활성화 이상치·GPTQ 보상·메모리 산술 실험, 결과 JSON 저장
│   ├── plot_results.py         # 그림 생성(matplotlib, 선택)
│   ├── test_quantptq.py        # 양자화·활성화·SmoothQuant·AWQ·GPTQ·산술 테스트
│   ├── test_experiment.py      # 실험 도우미·네 실험 함수·저장 JSON/그림 검증 (day18 합계 107개)
│   ├── NOTES.md                # 수식 정리와 실험 해석
│   ├── results/day18_results.json
│   └── figures/
│       ├── day18_weight_quant_error.png
│       └── day18_outlier_smooth_bandwidth.png
├── day19/
│   ├── code.py                 # BT 보상 모델·DPO 손실/그래디언트·tabular bandit·MarkovLM·지표
│   ├── experiment.py           # BT vs DPO 스케일링·bandit β 스윕·MarkovLM DPO vs SFT·기울기 가중치 실험
│   ├── plot_results.py         # 그림 생성(matplotlib, 선택)
│   ├── test_day19.py           # 보상 모델·DPO 손실/그래디언트·bandit·MarkovLM·저장 JSON/그림 검증 (day19 합계 130개)
│   ├── NOTES.md                # 수식 정리와 실험 해석
│   ├── results/day19_results.json
│   └── figures/
│       ├── day19_bt_rm_vs_dpo.png
│       └── day19_dpo_frontier_sequences.png
└── day20/
    ├── ppo.py                  # PPO-Clip surrogate/그래디언트·k3 KL·Adam·tabular bandit·GAE(λ)·유한 지평 MDP·해석적 편향 재귀·PPO+KL 학습
    ├── experiment.py           # 고정 배치 다중 에폭·GAE 편향–분산·PPO KL 최적점 실험, 결과 JSON 저장
    ├── plot_results.py         # 그림 생성(matplotlib, 선택)
    ├── test_ppo.py             # 수학·클립·그래디언트 유한 차분·bandit·Adam·GAE·MDP·편향 재귀 테스트 (72개)
    ├── test_experiment.py      # 실험 도우미·축소 실험·저장 JSON·그림 검증 (day20 합계 118개)
    ├── NOTES.md                # 수식 정리와 실험 해석
    ├── results/day20_results.json
    └── figures/
        ├── day20_ppo_clip_trust_region.png
        └── day20_gae_kl_optimum.png
```

각 Day 폴더는 같은 구성(구현 `.py`, 테스트, `NOTES.md`)을 따릅니다.

## 참고

- 코드와 수치는 실제로 실행한 결과만 적습니다. 벤치마크나 성능 수치를 지어내지 않습니다.
- 개인정보(주소, 전화번호, 실명 메일 등)는 저장소에 올리지 않습니다.
