"""
Phase 1: 고속 필터링 파이프라인

10,000개의 특성을 100개 미만으로 빠르게 축소하는 필터 기반 방법들을 제공합니다.
메모리 효율적이고 계산 복잡도가 낮은 방법들로 구성되어 있습니다.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import (
    VarianceThreshold,
    SelectKBest,
    f_classif,
    mutual_info_classif
)
from sklearn.pipeline import Pipeline
import warnings

from .hellinger import HellingerDistanceSelector


class CorrelationFilter(BaseEstimator, TransformerMixin):
    """
    상관관계 기반 중복 특성 제거 필터

    높은 상관관계를 가진 특성들 중 하나만 남기고 제거합니다.
    이는 다중공선성을 줄이고 모델의 안정성을 향상시킵니다.

    Parameters
    ----------
    threshold : float, default=0.90
        상관관계 임계값. 이 값보다 높은 상관관계를 가진 특성 쌍 중
        하나를 제거합니다.

    method : str, default='pearson'
        상관관계 계산 방법 ('pearson', 'spearman', 'kendall')

    Attributes
    ----------
    corr_matrix_ : ndarray
        특성 간 상관관계 행렬

    features_to_drop_ : list
        제거할 특성의 인덱스 리스트
    """

    def __init__(self, threshold=0.90, method='pearson'):
        self.threshold = threshold
        self.method = method

    def fit(self, X, y=None):
        """
        상관관계 행렬을 계산하고 제거할 특성을 결정합니다.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            입력 데이터

        y : array-like, optional
            사용되지 않음 (API 일관성을 위해 존재)

        Returns
        -------
        self : object
        """
        # DataFrame으로 변환 (상관관계 계산 편의성)
        if isinstance(X, np.ndarray):
            X_df = pd.DataFrame(X)
        else:
            X_df = X.copy()

        # 상관관계 행렬 계산
        self.corr_matrix_ = X_df.corr(method=self.method).abs()

        # 제거할 특성 찾기
        self.features_to_drop_ = set()
        n_features = X_df.shape[1]

        # 상삼각 행렬만 확인 (중복 방지)
        for i in range(n_features):
            for j in range(i + 1, n_features):
                if self.corr_matrix_.iloc[i, j] > self.threshold:
                    # 두 특성 중 하나를 제거 (뒤쪽 인덱스 제거)
                    self.features_to_drop_.add(j)

        self.features_to_drop_ = sorted(list(self.features_to_drop_))

        # 유지할 특성의 마스크 생성
        self.mask_ = np.ones(n_features, dtype=bool)
        self.mask_[self.features_to_drop_] = False

        return self

    def transform(self, X):
        """
        선택된 특성만 반환합니다.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            입력 데이터

        Returns
        -------
        X_filtered : array-like of shape (n_samples, n_features_selected)
            필터링된 데이터
        """
        if isinstance(X, pd.DataFrame):
            return X.iloc[:, self.mask_]
        else:
            return X[:, self.mask_]

    def get_support(self, indices=False):
        """
        선택된 특성의 마스크 또는 인덱스를 반환합니다.

        Parameters
        ----------
        indices : bool, default=False
            True면 인덱스를, False면 마스크를 반환

        Returns
        -------
        support : ndarray
            마스크 또는 인덱스 배열
        """
        if indices:
            return np.where(self.mask_)[0]
        return self.mask_


class OptimizedPhase1Pipeline:
    """
    최적화된 Phase 1 특성 선택 파이프라인

    대규모 데이터셋(10,000개 특성)을 효율적으로 처리하기 위한
    5단계 필터링 파이프라인입니다.

    Processing Flow:
    ----------------
    1. VarianceThreshold (0.01): 저분산 특성 제거
    2. HellingerDistance (k=300): 불균형 데이터 특화 필터
    3. Mutual Information (k=200): 비선형 의존성 포착
    4. CorrelationFilter (0.90): 중복 특성 제거
    5. F-test (k=target_features): 선형 관계 확인

    Parameters
    ----------
    target_features : int, default=100
        최종 선택할 특성의 개수

    variance_threshold : float, default=0.01
        분산 임계값

    hellinger_k : int, default=300
        Hellinger Distance로 선택할 특성 개수

    mi_k : int, default=200
        Mutual Information으로 선택할 특성 개수

    correlation_threshold : float, default=0.90
        상관관계 제거 임계값

    mi_neighbors : int, default=7
        MI 계산 시 사용할 이웃 개수 (안정성 향상)

    verbose : bool, default=True
        진행 상황 출력 여부

    Examples
    --------
    >>> from phase1_filters import OptimizedPhase1Pipeline
    >>> import numpy as np
    >>> X = np.random.randn(5000, 10000)
    >>> y = np.random.randint(0, 2, 5000)
    >>> pipeline = OptimizedPhase1Pipeline(target_features=100)
    >>> X_filtered = pipeline.fit_transform(X, y)
    >>> X_filtered.shape
    (5000, 100)
    """

    def __init__(
        self,
        target_features=100,
        variance_threshold=0.01,
        hellinger_k=300,
        mi_k=200,
        correlation_threshold=0.90,
        mi_neighbors=7,
        verbose=True
    ):
        self.target_features = target_features
        self.variance_threshold = variance_threshold
        self.hellinger_k = hellinger_k
        self.mi_k = mi_k
        self.correlation_threshold = correlation_threshold
        self.mi_neighbors = mi_neighbors
        self.verbose = verbose

        # 파이프라인 구성
        self.pipeline = None
        self.feature_names_in_ = None
        self.n_features_in_ = None

    def fit(self, X, y):
        """
        Phase 1 파이프라인을 학습합니다.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            입력 데이터

        y : array-like of shape (n_samples,)
            타겟 변수

        Returns
        -------
        self : object
        """
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = X.columns.tolist()
            X_array = X.values
        else:
            X_array = np.asarray(X)
            self.feature_names_in_ = None

        self.n_features_in_ = X_array.shape[1]

        if self.verbose:
            print(f"Phase 1 파이프라인 시작: {self.n_features_in_} 특성")
            print("=" * 60)

        # 1단계: 분산 임계치
        if self.verbose:
            print(f"\n[1/5] VarianceThreshold (threshold={self.variance_threshold})")

        variance_selector = VarianceThreshold(threshold=self.variance_threshold)
        X_array = variance_selector.fit_transform(X_array)

        if self.verbose:
            print(f"      → {X_array.shape[1]} 특성 유지")

        # 2단계: Hellinger Distance
        if self.verbose:
            print(f"\n[2/5] Hellinger Distance (k={self.hellinger_k})")

        hellinger_selector = HellingerDistanceSelector(k=min(self.hellinger_k, X_array.shape[1]))
        X_array = hellinger_selector.fit_transform(X_array, y)

        if self.verbose:
            print(f"      → {X_array.shape[1]} 특성 선택")

        # 3단계: Mutual Information
        if self.verbose:
            print(f"\n[3/5] Mutual Information (k={self.mi_k}, neighbors={self.mi_neighbors})")

        def mi_scorer(X, y):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return mutual_info_classif(X, y, n_neighbors=self.mi_neighbors, random_state=42)

        mi_selector = SelectKBest(mi_scorer, k=min(self.mi_k, X_array.shape[1]))
        X_array = mi_selector.fit_transform(X_array, y)

        if self.verbose:
            print(f"      → {X_array.shape[1]} 특성 선택")

        # 4단계: 상관관계 필터
        if self.verbose:
            print(f"\n[4/5] Correlation Filter (threshold={self.correlation_threshold})")

        corr_filter = CorrelationFilter(threshold=self.correlation_threshold)
        X_array = corr_filter.fit_transform(X_array)

        if self.verbose:
            print(f"      → {X_array.shape[1]} 특성 유지")

        # 5단계: F-test
        if self.verbose:
            print(f"\n[5/5] F-test (k={self.target_features})")

        f_selector = SelectKBest(f_classif, k=min(self.target_features, X_array.shape[1]))
        X_array = f_selector.fit_transform(X_array, y)

        if self.verbose:
            print(f"      → {X_array.shape[1]} 특성 최종 선택")
            print("\n" + "=" * 60)
            print(f"Phase 1 완료: {self.n_features_in_} → {X_array.shape[1]} 특성")

        # 전체 파이프라인 저장
        self.pipeline = Pipeline([
            ('variance', variance_selector),
            ('hellinger', hellinger_selector),
            ('mi', mi_selector),
            ('correlation', corr_filter),
            ('f_test', f_selector)
        ])

        return self

    def transform(self, X):
        """
        학습된 파이프라인을 사용하여 특성을 선택합니다.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            입력 데이터

        Returns
        -------
        X_filtered : array-like of shape (n_samples, n_selected_features)
            필터링된 데이터
        """
        if self.pipeline is None:
            raise RuntimeError("fit() 메서드를 먼저 호출해야 합니다.")

        if isinstance(X, pd.DataFrame):
            X_array = X.values
        else:
            X_array = np.asarray(X)

        return self.pipeline.transform(X_array)

    def fit_transform(self, X, y):
        """
        파이프라인을 학습하고 변환을 수행합니다.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            입력 데이터

        y : array-like of shape (n_samples,)
            타겟 변수

        Returns
        -------
        X_filtered : array-like of shape (n_samples, n_selected_features)
            필터링된 데이터
        """
        return self.fit(X, y).transform(X)

    def get_selected_features(self):
        """
        선택된 특성의 인덱스 또는 이름을 반환합니다.

        Returns
        -------
        selected : list
            특성 이름이 있으면 이름을, 없으면 인덱스를 반환
        """
        if self.pipeline is None:
            raise RuntimeError("fit() 메서드를 먼저 호출해야 합니다.")

        # 각 단계의 마스크를 역추적
        mask = np.ones(self.n_features_in_, dtype=bool)

        for name, transformer in self.pipeline.steps:
            if hasattr(transformer, 'get_support'):
                support = transformer.get_support()
                new_mask = np.zeros(self.n_features_in_, dtype=bool)
                new_mask[np.where(mask)[0][support]] = True
                mask = new_mask

        selected_indices = np.where(mask)[0]

        if self.feature_names_in_ is not None:
            return [self.feature_names_in_[i] for i in selected_indices]
        else:
            return selected_indices.tolist()


def process_large_table_chunked(
    table_path,
    y,
    chunk_size=10000,
    target_features=100,
    **pipeline_kwargs
):
    """
    대용량 테이블을 청크 단위로 처리하는 메모리 효율적 함수

    Parameters
    ----------
    table_path : str
        CSV 파일 경로

    y : array-like
        타겟 변수

    chunk_size : int, default=10000
        한 번에 읽을 행의 개수

    target_features : int, default=100
        최종 선택할 특성 개수

    **pipeline_kwargs : dict
        OptimizedPhase1Pipeline에 전달할 추가 파라미터

    Returns
    -------
    X_filtered : ndarray
        필터링된 특성 데이터

    selected_features : list
        선택된 특성 이름 또는 인덱스
    """
    print(f"청크 단위 처리 시작 (chunk_size={chunk_size})")

    # 첫 번째 청크로 파이프라인 학습
    first_chunk = pd.read_csv(table_path, nrows=chunk_size)
    pipeline = OptimizedPhase1Pipeline(
        target_features=target_features,
        **pipeline_kwargs
    )
    pipeline.fit(first_chunk, y[:chunk_size])

    # 선택된 특성 확인
    selected_features = pipeline.get_selected_features()
    print(f"\n선택된 특성: {len(selected_features)}개")

    # 전체 데이터에 적용
    print("\n전체 데이터 변환 중...")
    chunks = []
    for i, chunk in enumerate(pd.read_csv(table_path, chunksize=chunk_size)):
        X_chunk = pipeline.transform(chunk)
        chunks.append(X_chunk)
        if (i + 1) % 10 == 0:
            print(f"  {(i + 1) * chunk_size} 행 처리 완료")

    X_filtered = np.vstack(chunks)
    print(f"\n최종 데이터 shape: {X_filtered.shape}")

    return X_filtered, selected_features
