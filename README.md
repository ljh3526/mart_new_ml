# Feature Selection for Large-Scale Imbalanced Data

대규모 불균형 데이터를 위한 2단계 특성 선택 파이프라인

## 개요

이 프로젝트는 **500만 행 × 10,000 특성**의 대규모 불균형 데이터(10% 양성 클래스)에서 **Precision을 극대화**하는 최적의 특성 선택 프레임워크를 제공합니다.

### 핵심 특징

- **2단계 접근법**: Phase 1 (빠른 필터링) + Phase 2 (정밀 선택)
- **불균형 데이터 특화**: Hellinger Distance, 클래스 가중치, 샘플링 기법
- **메모리 효율성**: 청크 단위 대용량 데이터 처리
- **Precision 최적화**: PR-AUC, F-beta, 임계값 최적화
- **안정성 보장**: Bootstrap 신뢰구간, 안정성 점수

## 설치

### 필수 요구사항

```bash
pip install -r requirements.txt
```

### 핵심 라이브러리

- Python >= 3.8
- scikit-learn >= 1.0.0
- imbalanced-learn >= 0.9.0
- LightGBM >= 3.3.0 또는 XGBoost >= 1.5.0

## 빠른 시작

### 기본 사용법

```python
from feature_selection import IntegratedFeatureSelectionPipeline

# 파이프라인 생성
pipeline = IntegratedFeatureSelectionPipeline(
    phase1_target=100,  # Phase 1 목표: 100개 특성
    phase2_target=50,   # Phase 2 목표: 50개 특성
    verbose=True
)

# 특성 선택
X_selected = pipeline.fit_transform(X, y)

# 선택된 특성 확인
selected_features = pipeline.get_selected_features()
print(f"선택된 특성: {len(selected_features)}개")
```

### 완전한 분류 파이프라인

```python
from feature_selection import ImbalancedClassificationPipeline

# 특성 선택 + 샘플링 + 분류
pipeline = ImbalancedClassificationPipeline(
    feature_selection_params={
        'phase1_target': 100,
        'phase2_target': 50,
    },
    use_sampling=True,
    sampling_method='borderline_smote',
    sampling_strategy=0.3,  # 30:70 비율
    use_lightgbm=True
)

# 학습 및 예측
pipeline.fit(X_train, y_train)
predictions = pipeline.predict(X_test)
probabilities = pipeline.predict_proba(X_test)
```

## 파이프라인 구조

### Phase 1: 고속 필터링 (10,000 → 100)

5단계 필터 기반 방법:

1. **VarianceThreshold** (0.01): 저분산 특성 제거
2. **Hellinger Distance** (k=300): 불균형 데이터 특화 필터
3. **Mutual Information** (k=200): 비선형 의존성 포착
4. **Correlation Filter** (0.90): 중복 특성 제거
5. **F-test** (k=100): 선형 관계 확인

```python
from feature_selection import OptimizedPhase1Pipeline

phase1 = OptimizedPhase1Pipeline(
    target_features=100,
    variance_threshold=0.01,
    hellinger_k=300,
    mi_k=200,
    correlation_threshold=0.90
)

X_filtered = phase1.fit_transform(X, y)
```

### Phase 2: 정밀 선택 (100 → 30-50)

3단계 Wrapper-Embedded 하이브리드:

1. **LightGBM/XGBoost 스크리닝**: 초기 중요도 기반 선택
2. **LASSO L1 정규화**: 선형 관계 정제
3. **RFECV**: Precision 기반 최종 선택

```python
from feature_selection import IntegratedPhase2Strategy

phase2 = IntegratedPhase2Strategy(
    target_features=50,
    use_lightgbm=True,
    pos_class_weight=9.0,
    cv_folds=5
)

X_selected = phase2.fit_transform(X_phase1, y)
```

## 핵심 기능

### 1. Hellinger Distance

불균형 데이터에 가장 효과적인 특성 선택 방법:

```python
from feature_selection import HellingerDistanceSelector

selector = HellingerDistanceSelector(k=100, n_bins=10)
X_selected = selector.fit_transform(X, y)
```

### 2. 임계값 최적화

Precision을 최대화하면서 최소 재현율 제약 만족:

```python
from feature_selection import optimize_threshold_with_constraints

results = optimize_threshold_with_constraints(
    model=fitted_model,
    X_val=X_val,
    y_val=y_val,
    min_recall=0.3,
    beta=0.5  # Precision 중시
)

optimal_threshold = results['optimal_threshold']
print(f"최적 임계값: {optimal_threshold:.3f}")
```

### 3. 종합 평가

불균형 데이터에 특화된 평가 메트릭:

```python
from feature_selection import comprehensive_evaluation

results = comprehensive_evaluation(
    model=model,
    X_train=X_train,
    y_train=y_train,
    X_test=X_test,
    y_test=y_test,
    threshold=0.5,
    print_report=True
)

# Precision, Recall, F1, F0.5, PR-AUC, ROC-AUC 등
```

### 4. 대용량 데이터 처리

메모리 효율적인 청크 단위 처리:

```python
from feature_selection import process_large_table_chunked

X_filtered, selected_features = process_large_table_chunked(
    table_path='large_dataset.csv',
    y=y,
    chunk_size=10000,
    target_features=100
)
```

## 프로젝트 구조

```
mart_new_ml/
├── feature_selection/
│   ├── __init__.py                 # 모듈 초기화
│   ├── hellinger.py                # Hellinger Distance 구현
│   ├── phase1_filters.py           # Phase 1 필터링 파이프라인
│   ├── phase2_selection.py         # Phase 2 정밀 선택
│   ├── evaluation.py               # 평가 및 검증 유틸리티
│   └── pipeline.py                 # 통합 파이프라인
├── examples/
│   └── usage_example.py            # 사용 예제
├── requirements.txt                # 의존성 패키지
└── README.md                       # 프로젝트 문서
```

## 예제 실행

```bash
cd examples
python usage_example.py
```

### 포함된 예제:

1. **기본 특성 선택**: Phase 1 + Phase 2 사용
2. **완전한 분류 파이프라인**: 특성 선택 + 샘플링 + 분류
3. **임계값 최적화**: F-beta 최대화
4. **사용자 정의 설정**: Phase별 세밀한 조정
5. **대용량 데이터 처리**: 청크 단위 처리

## 알고리즘 상세

### Hellinger Distance

두 확률 분포 간의 거리를 측정하여 클래스 분리도가 높은 특성 선택:

```
HD = sqrt(1 - BC)
BC = sum(sqrt(P_class0 * P_class1))
```

- 장점: 불균형에 강건, 다수 클래스 편향 없음
- 사용 시점: Phase 1의 2단계 (F-test보다 우선)

### BorderlineSMOTE

경계선 부근의 소수 클래스만 과샘플링:

```python
from imblearn.over_sampling import BorderlineSMOTE

sampler = BorderlineSMOTE(
    sampling_strategy=0.3,  # 완전 균형 피함
    k_neighbors=5
)
```

- 장점: 과적합 위험 감소
- 권장 비율: 30:70 (완전 균형 50:50 지양)

### RFECV (Recursive Feature Elimination)

교차검증 기반 재귀적 특성 제거:

```python
from sklearn.feature_selection import RFECV
from sklearn.model_selection import StratifiedKFold

rfe = RFECV(
    estimator=LGBMClassifier(),
    step=10,
    cv=StratifiedKFold(5),
    scoring='precision'
)
```

## 성능 최적화 팁

### 1. 특성 개수 조정

```python
# 다양한 특성 개수 시도
from feature_selection import determine_optimal_features

optimal_n, results = determine_optimal_features(
    X, y,
    estimator=LGBMClassifier(),
    feature_counts=[20, 30, 40, 50, 75],
    stability_weight=0.3
)
```

### 2. 클래스 가중치 설정

```python
# 불균형 비율에 따라 조정
# 예: 10% 양성 → weight = 9.0
pos_ratio = np.sum(y == 1) / len(y)
pos_weight = (1 - pos_ratio) / pos_ratio
```

### 3. CV Fold 수

- 데이터 크기 < 5,000: cv=3
- 데이터 크기 5,000-50,000: cv=5
- 데이터 크기 > 50,000: cv=3 (계산 시간 고려)

## 연구 기반

이 구현은 다음 연구들을 통합하고 최적화했습니다:

1. **2단계 특성 선택**: 빠른 필터링 + 정밀 선택
2. **Hellinger Distance**: 불균형 데이터 특화 메트릭
3. **보수적 샘플링**: 30:70 비율로 과적합 방지
4. **PR-AUC 최적화**: ROC-AUC 대신 PR-AUC 사용
5. **안정성 평가**: Bootstrap 신뢰구간 포함

## 라이선스

MIT License

## 기여

Pull Request와 Issue를 환영합니다!

## 참고 문헌

- Zhang et al. (2023). Feature Selection for Imbalanced Data
- Hellinger Distance in Classification (2020)
- BorderlineSMOTE for Imbalanced Learning (2005)
- LightGBM: A Highly Efficient Gradient Boosting Decision Tree (2017)

## 문의

프로젝트 관련 문의사항은 Issue를 통해 남겨주세요.
