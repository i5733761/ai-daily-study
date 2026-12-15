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
```

특정 Day만 실행하려면 해당 폴더를 지정합니다.

```bash
python3 -m pytest day02 -q
python3 -m unittest discover -s day02 -t . -v
```

Day 02 그림을 다시 그리려면(선택):

```bash
python3 -m pip install matplotlib
python3 day02/experiment.py      # results/day02_results.json 갱신
python3 day02/plot_results.py    # figures/*.png 다시 생성
```

## 일별 학습 로그

| Day | 날짜 | 주제 | 코드 | 테스트 |
| --- | --- | --- | --- | --- |
| 01 | 2026-12-13 | 경사하강법으로 구현하는 선형 회귀 — 학습률에 따른 수렴·발산 비교 | [`day01_gradient_descent/`](day01_gradient_descent/) · [NOTES](day01_gradient_descent/NOTES.md) | 18 passed |
| 02 | 2026-12-16 | Momentum·RMSProp·Adam 직접 구현 — 비등방성 곡면에서 진동 없이 수렴하기 | [`day02/`](day02/) · [NOTES](day02/NOTES.md) | 36 passed |

전체 54개 테스트가 `unittest`와 `pytest` 양쪽에서 통과합니다.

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

## 폴더 구조

```
.
├── README.md
├── .gitignore
├── day01_gradient_descent/
│   ├── gd_linear_regression.py   # 모델·손실·기울기·학습·학습률 비교 실험
│   ├── test_gd.py                # unittest / pytest 공용 단위 테스트
│   └── NOTES.md                  # 수식 정리와 실습 결과
└── day02/
    ├── optimizers.py             # SGD·Momentum·RMSProp·Adam 구현 + 학습 루프
    ├── experiment.py             # 학습률 탐색, 최종 비교, 결과 JSON 저장
    ├── plot_results.py           # 그림 생성(matplotlib, 선택)
    ├── test_optimizers.py        # 단위 테스트 36개
    ├── NOTES.md                  # 수식 정리와 실험 해석
    ├── results/day02_results.json
    └── figures/
        ├── day02_trajectory.png
        └── day02_loss_curves.png
```

각 Day 폴더는 같은 구성(구현 `.py`, 테스트, `NOTES.md`)을 따릅니다.

## 참고

- 코드와 수치는 실제로 실행한 결과만 적습니다. 벤치마크나 성능 수치를 지어내지 않습니다.
- 개인정보(주소, 전화번호, 실명 메일 등)는 저장소에 올리지 않습니다.
