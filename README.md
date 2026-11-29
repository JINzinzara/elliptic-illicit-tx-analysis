# Elliptic 비트코인 불법 거래 탐지 및 자금 흐름 분석

비트코인 거래 그래프(Elliptic Data Set)에서 불법(illicit) 거래의 시간·연결 구조 패턴을 탐색하고, Random Forest로 탐지 성능과 그 한계를 검증한 프로젝트이다.

**핵심 결과**
- **랜덤 분할은 성능을 과대평가**: 같은 모델의 PR_AUC가 랜덤 분할 0.98, time step 분할 0.79
- **이웃하는 거래 정보는 주로 오탐을 감소**: 정밀도 0.893 &rarr; 0.968 (recall 0.714 &rarr; 0.722)
- **선행 연구(Weber et al., 2019)의 Random Forest 결과 재현**: F1 0.827 (선행 연구 0.788)
- **time step의 43단계(다크마켓 폐쇄) 이후 recall 급락 (0.85 &rarr; 0.02)**: 거래 유형이 변화하면 과거 패턴으로 학습된 모델은 부적절
- **SMOTE로 클래스 불균형 보정 후, 43단계 이후 recall 변화 없음(0.018)**: 성능 저하의 원인은 불균형이 아닌 분포의 변화

## 데이터

[Elliptic Data Set (Kaggle)](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set)

| 항목 | 값 |
|-----|----|
| 거래(node) | 203,769 |
| 자금 흐름(edge) | 234,355 |
| 라벨 | illicit 4,545 / licit 42,019 / unknown 157,205 |
| time step | 49단계 (각 약 2주 묶음) |
| 특성 | local  93개(거래 자체 정보) + aggregated 72개(1홉 이웃 거래 정보 요약), 익명화 |

*데이터는 위 링크에서 다운받아 사용. 다운로드 후 `data/raw/`에 저장*

## 실행 방법

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn networkx jupyter ipykernel
```

| notebook | 내용 |
|----------|-----|
| `notebooks/01_eda.ipynb` | 데이터 검증, time step별 분포, 그래프 구조, 특성 효과크기 |
| `notebooks/02_model.ipynb` | 분할 방식·특성 조합별 Random Forest 비교, time step별 recall |

## EDA 주요 분석 결과

**1. 불법 거래(illicit) 비율은 time step에 따라 크게 변한다**<br>
라벨이 있는 거래 중 illicit 비율(time_step별 평균)은 train 구간(1-34단계) 13.37%, test 구간(35-49단계) 6.77%로 절반 수준이며, 43단계 이후 급감한다.<br>
따라서 평가는 랜덤 분할이 아닌 time step 기준으로 분할하고, accuracy 대신 precision·recall·PR-AUC를 구간별 양성 비율(무작위 예측 baseline)과 비교해 해석하였다.

**2. 불법 거래는 단순한 1(in):1(out) 연결 형태에 몰려 있다**<br>
networkx로 방향 그래프를 구성했다. 그 결과 모든 거래가 최소 하나의 다른 거래와 연결되어 있고,<br>
degree는 대부분 0-1에 몰린 오른쪽 꼬리 분포였기에 평균 대신 비율로 비교했다.

|  | illicit | licit |
|--|---------|-------|
| in-degree $\ge$ 2 | 3.9% | 20.1% |
| out-degree $\ge$ 2 | 6.7% | 23.3% |
| in-degree = 1 | 69.6% | 46.7% |
| out-degree = 0 (데이터 안에서 추적이 끊기는 현상) | 32.6% | 24.5% |

불법 자금이 한 거래씩 이어지는 사슬 형태(예: peel chain)로 이동할 가능성을 시사한다 -> 경로 단위 검증은 차후 검증

**3. 자금 흐름은 한 time step 안에서만 이어진다**<br>
234,355개 edge 모두 in·out 거래의 time step이 동일했다. 따라서 이 데이터로는 약 2주 묶음 안에서만 자금 추적이 가능하다.

**4. 판별 특성은 local 특성이 중심이며, 43단계 이후 그 차이가 약해진다**<br>
표본 약 20만개로 큰 표본은 미세한 차이도 통계적으로 유의하게 나오므로, p값 대신 Cohen's d(효과크기)로 특성을 비교하였다.<br>
상위 10개 특성 중 7개가 local 특성에 해당하였고, 최대 효과크기 |d| = 0.91(특성 54)이었다. 상관계수(r)도 순위는 동일하였으나, 클래스 불균형으로 인해 크기가 약 1/3.5로 압축되었다.<br>
상위 10개 특성의 효과크기를 time step별로 재계산한 결과, 43단계 이후 거의 모든 특성에서 두 클래스의 차이가 옅어진다.

## 모델 분석 결과

Random Forest(n_estimators=300) / time step은 1-34단계 train, 35-49단계 test / 랜덤 분할 8:2 층화 분할

| 분할 | 특성 | baseline | PR-AUC | ROC-AUC |precision | recall | F1 |
|-----|-----|----------|--------|---------|----------|--------|----|
| time | local | 0.065 | 0.783 | 0.905 | 0.893 | 0.714 | 0.793 |
| time | 전체 | 0.065 | 0.794 | 0.932 | 0.968 | 0.722 | 0.827 |
| random | local | 0.098 | 0.972 | 0.995 | 0.987 | 0.845 | 0.910 |
| random | 전체 | 0.098 | 0.982 | 0.997 | 0.998 | 0.879 | 0.935 |

- **랜덤 분할 vs time step 분할:**<br> 랜덤 분할은 같은 time step의 이웃 거래가 train·test에 섞이고(aggregated 특성을 통한 정보 누수), time step에 따른 분포 변화가 가려져 성능이 과대평가된다. 두 test 데이터는 illicit 비율(baseline)이 달라 PR-AUC를 그대로 비교할 수 없기에, baseline에서 만점까지의 거리 중 얼마나 올라갔는지로 보정하였다: (PR-AUC - baseline) / (1 - baseline) = random 0.98,  time step 0.78. 보정 후, recall(0.879 &rarr; 0.722)에서도 랜덤 분할이 높았다.
- **local vs 전체:**<br> 이웃하는 거래의 정보를 더하면 recall은 비슷하고 precision은 크게 오른다. 또한 오탐 비율은 10.7%에서 3.2%로 크게 감소하였다.
- **ROC-AUC vs PR-AUC:**<br> 불균형 데이터에서 ROC-AUC(0.932)는 PR-AUC(0.794)보다 높게 나온다. 다만 불균형 데이터에서 ROC-AUC의 과대평가 위험이 있으므로, 주 지표는 PR-AUC로 삼았다.
- **모델 특성 중요도 vs Cohen's d:**<br> 54번 특성은 두 방법 모두 1위였으나, 상위 10개 중 겹치는 특성은 3개(54, 56, 91)뿐이었다. Cohen's d는 특성 하나의 평균 차이만 보고, Random Forest는 특성 조합과 구간을 함께 사용하기 때문이다. 또한 모델 상위 10개 중 9개가 local 특성으로, 판정의 중심은 거래 자체 정보였다.

---
**선행 연구(논문)과 비교 (time step 분할, illicit 기준)**

|  | precision | recall | F1 |
|--|-----------|--------|----|
| Weber et al. RF (전체 특성) | 0.956 | 0.670 | 0.788 |
| 프로젝트 RF (전체 특성) | 0.968 | 0.722 | 0.827 |
| Weber et al. RF (local) | 0.803 | 0.611 | 0.694 |
| 프로젝트 RF (local) | 0.893 | 0.714 | 0.793 |

---
**time step별 recall (time step 분할, 전체 특성)**

| 구간 | illicit 수 | recall |
|-----|-----------|--------|
| 35-42단계 | 914 | 0.852 |
| 43-49단계 | 169 | 0.018 |

43단계 이후 모델은 169건 중 3건만 탐지했다. illicit 비율 급감, 특성 차이 약화와 동일한 시점이며, 선행 연구에서 보고된 다크마켓 폐쇄 시점과 일치한다.

---
**SMOTE 실험: 불균형 보정은 분포 변화를 해결하지 못한다**

train 데이터(1-34단계)에만 SMOTE를 적용해 illicit를 3,462건에서 26,432건으로 늘린 뒤 같은 Random Forest로 비교하였다. test 데이터는 원본과 동일하게 평가하였다.

| 모델 | PR-AUC | ROC-AUC | precision | recall | F1 | recall 35-42 | recall 43-49 |
|-----|--------|---------|-----------|--------|----|--------------|--------------|
| RF | 0.794 | 0.932 | 0.968 | 0.722 | 0.827 | 0.852 | 0.018 |
| RF+SMOTE | 0.805 | 0.946 | 0.909 | 0.720 | 0.804 | 0.850 | 0.018 |

- 43단계 이후 recall은 변하지 않았다. 놓친 illicit 대부분이 학습 구간에 없던 새로운 유형이었기에 기존 illicit로 채운 합성 데이터로는 판정하지 못한다.
- recall은 동일한 채 precision은 0.968애서 0.909로 감소했다. 합성 데이터가 illicit 판정 영역을 넓혀 경계 근처의 licit까지 illicit로 판정하였다고 보인다.
- PR-AUC는 소폭 올라 순위 매기기 능력은 조금 나아졌지만, threshold 0.5에서는 오탐이 증가하였다. 실제 적용 시에는 threshold 조정이 필요하다.

## 한계

- 특성이 익명화되어 있어 각 특성이 실제로 무엇을 뜻하는지 해석할 수 없다
- 라벨은 거래의 카테고리 기준이며, 77%가 unknown이었기에 train·test에서 제외하였다
- 자금 흐름이 time step 안에서만 이어져, 2주를 넘는 장기 추적은 분석할 수 없다
- 43단계 이후 성능 붕괴의 원인(다크마켓 폐쇄)은 선행 연구의 설명을 끌어왔으며, 현재 데이터만으로는 인과관계를 확인할 수 없다
- 일부 time step는 illicit 수가 적어 단계별 지표가 불안정하다

## 이후 발전 방향

- illicit 거래에서 시작해 edge 방향을 따라가는 경로 분석으로 사슬 형태 가설 검증
- 분포 변화에 대응하는 주기적 재학습, threshold 조정 실험
- time step 기준 검증 구간(예: 1-24 train / 25-34 validation)을 둔 하이퍼파라미터 탐색, XGBoost 등 다른 모델과 비교

## 참고문헌
- Weber, M. et al. (2019). Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics. KDD Workshop on Anomaly Detection in Finance. [arXiv:1908.02591](https://arxiv.org/abs/1908.02591)