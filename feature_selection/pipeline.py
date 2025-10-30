"""
통합 특성 선택 파이프라인

Phase 1 + Phase 2를 결합하고 불균형 데이터 처리를 포함한
end-to-end 특성 선택 파이프라인을 제공합니다.
"""

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, ClassifierMixin
import warnings

try:
    from imblearn.pipeline import Pipeline as ImbPipeline
    from imblearn.over_sampling import BorderlineSMOTE, SMOTE
    from imblearn.under_sampling import RandomUnderSampler
    IMBLEARN_AVAILABLE = True
except ImportError:
    IMBLEARN_AVAILABLE = False
    warnings.warn("imbalanced-learn을 사용할 수 없습니다. pip install imbalanced-learn을 실행하세요.")

try:
    from lightgbm import LGBMClassifier
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

from .phase1_filters import OptimizedPhase1Pipeline
from .phase2_selection import IntegratedPhase2Strategy


class IntegratedFeatureSelectionPipeline:
    """
    통합 특성 선택 파이프라인

    대규모 불균형 데이터를 위한 완전한 특성 선택 솔루션:
    - Phase 1: 10,000 → 100 특성 (빠른 필터링)
    - Phase 2: 100 → 30-50 특성 (정밀 선택)
    - 불균형 데이터 처리 (선택적)

    Parameters
    ----------
    phase1_target : int, default=100
        Phase 1 목표 특성 개수

    phase2_target : int, default=50
        Phase 2 목표 특성 개수

    use_sampling : bool, default=False
        샘플링 기법 사용 여부

    sampling_strategy : float, default=0.3
        샘플링 비율 (0.3 = 30:70)

    pos_class_weight : float, default=9.0
        양성 클래스 가중치

    use_lightgbm : bool, default=True
        LightGBM 사용 여부 (False면 XGBoost)

    verbose : bool, default=True
        진행 상황 출력

    random_state : int, default=42
        난수 시드

    Examples
    --------
    >>> from pipeline import IntegratedFeatureSelectionPipeline
    >>> import numpy as np
    >>> X = np.random.randn(5000, 10000)
    >>> y = np.random.randint(0, 2, 5000)
    >>> pipeline = IntegratedFeatureSelectionPipeline()
    >>> X_final = pipeline.fit_transform(X, y)
    >>> print(X_final.shape)
    (5000, 50)
    """

    def __init__(
        self,
        phase1_target=100,
        phase2_target=50,
        use_sampling=False,
        sampling_strategy=0.3,
        pos_class_weight=9.0,
        use_lightgbm=True,
        verbose=True,
        random_state=42
    ):
        self.phase1_target = phase1_target
        self.phase2_target = phase2_target
        self.use_sampling = use_sampling
        self.sampling_strategy = sampling_strategy
        self.pos_class_weight = pos_class_weight
        self.use_lightgbm = use_lightgbm
        self.verbose = verbose
        self.random_state = random_state

        self.phase1_pipeline_ = None
        self.phase2_pipeline_ = None
        self.feature_names_in_ = None
        self.n_features_in_ = None

    def fit(self, X, y):
        """
        통합 파이프라인을 학습합니다.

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
            X = X.values
        else:
            X = np.asarray(X)

        self.n_features_in_ = X.shape[1]

        if self.verbose:
            print("\n" + "=" * 80)
            print("통합 특성 선택 파이프라인 시작")
            print("=" * 80)
            print(f"입력 데이터: {X.shape[0]:,} 샘플 × {X.shape[1]:,} 특성")
            print(f"클래스 분포: {np.bincount(y)}")
            print(f"불균형 비율: {np.sum(y == 1) / len(y) * 100:.1f}% 양성")
            print("=" * 80)

        # Phase 1: 고속 필터링
        if self.verbose:
            print("\n" + "▶" * 40)
            print("PHASE 1: 고속 필터링")
            print("▶" * 40)

        self.phase1_pipeline_ = OptimizedPhase1Pipeline(
            target_features=self.phase1_target,
            verbose=self.verbose
        )

        X_phase1 = self.phase1_pipeline_.fit_transform(X, y)

        # Phase 2: 정밀 선택
        if self.verbose:
            print("\n" + "▶" * 40)
            print("PHASE 2: 정밀 선택")
            print("▶" * 40)

        self.phase2_pipeline_ = IntegratedPhase2Strategy(
            target_features=self.phase2_target,
            use_lightgbm=self.use_lightgbm,
            pos_class_weight=self.pos_class_weight,
            verbose=self.verbose,
            random_state=self.random_state
        )

        X_phase2 = self.phase2_pipeline_.fit_transform(X_phase1, y)

        if self.verbose:
            print("\n" + "=" * 80)
            print("파이프라인 학습 완료")
            print("=" * 80)
            print(f"최종 특성: {X_phase2.shape[1]}개")
            print(f"축소율: {X_phase2.shape[1] / self.n_features_in_ * 100:.2f}%")
            print("=" * 80 + "\n")

        return self

    def transform(self, X):
        """
        학습된 파이프라인으로 특성을 선택합니다.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            입력 데이터

        Returns
        -------
        X_selected : ndarray
            선택된 특성
        """
        if self.phase1_pipeline_ is None or self.phase2_pipeline_ is None:
            raise RuntimeError("fit() 메서드를 먼저 호출해야 합니다.")

        if isinstance(X, pd.DataFrame):
            X = X.values
        else:
            X = np.asarray(X)

        X_phase1 = self.phase1_pipeline_.transform(X)
        X_phase2 = self.phase2_pipeline_.transform(X_phase1)

        return X_phase2

    def fit_transform(self, X, y):
        """
        파이프라인을 학습하고 변환을 수행합니다.
        """
        return self.fit(X, y).transform(X)

    def get_selected_features(self):
        """
        선택된 특성의 이름 또는 인덱스를 반환합니다.

        Returns
        -------
        selected_features : list
            특성 이름 또는 인덱스
        """
        if self.phase1_pipeline_ is None:
            raise RuntimeError("fit() 메서드를 먼저 호출해야 합니다.")

        # Phase 1에서 선택된 특성
        phase1_features = self.phase1_pipeline_.get_selected_features()

        # Phase 2에서 선택된 인덱스 (Phase 1 결과 기준)
        phase2_mask = self.phase2_pipeline_.steps_[-1][1].get_support()
        phase2_indices = np.where(phase2_mask)[0]

        # 원본 데이터 기준 인덱스로 변환
        if self.feature_names_in_ is not None:
            # 특성 이름이 있는 경우
            phase1_feature_names = phase1_features
            final_features = [phase1_feature_names[i] for i in phase2_indices]
        else:
            # 인덱스만 있는 경우
            phase1_indices = phase1_features
            final_features = [phase1_indices[i] for i in phase2_indices]

        return final_features

    def get_feature_importance(self):
        """
        최종 선택된 특성의 중요도를 반환합니다.

        Returns
        -------
        importances : ndarray or None
            특성 중요도 (사용 가능한 경우)
        """
        if self.phase2_pipeline_ is None:
            raise RuntimeError("fit() 메서드를 먼저 호출해야 합니다.")

        return self.phase2_pipeline_.get_feature_importances()


class ImbalancedClassificationPipeline(BaseEstimator, ClassifierMixin):
    """
    불균형 데이터를 위한 완전한 분류 파이프라인

    특성 선택 + 샘플링 + 분류를 통합한 end-to-end 파이프라인입니다.

    Parameters
    ----------
    feature_selection_params : dict, optional
        IntegratedFeatureSelectionPipeline의 파라미터

    use_sampling : bool, default=True
        샘플링 사용 여부

    sampling_method : str, default='borderline_smote'
        샘플링 방법 ('smote', 'borderline_smote', 'undersample')

    sampling_strategy : float, default=0.3
        샘플링 비율

    classifier_params : dict, optional
        분류기 파라미터

    use_lightgbm : bool, default=True
        LightGBM 사용 여부

    verbose : bool, default=True
        진행 상황 출력

    random_state : int, default=42
        난수 시드

    Examples
    --------
    >>> from pipeline import ImbalancedClassificationPipeline
    >>> import numpy as np
    >>> X = np.random.randn(5000, 10000)
    >>> y = np.random.randint(0, 2, 5000)
    >>> pipeline = ImbalancedClassificationPipeline()
    >>> pipeline.fit(X, y)
    >>> predictions = pipeline.predict(X)
    """

    def __init__(
        self,
        feature_selection_params=None,
        use_sampling=True,
        sampling_method='borderline_smote',
        sampling_strategy=0.3,
        classifier_params=None,
        use_lightgbm=True,
        verbose=True,
        random_state=42
    ):
        self.feature_selection_params = feature_selection_params or {}
        self.use_sampling = use_sampling
        self.sampling_method = sampling_method
        self.sampling_strategy = sampling_strategy
        self.classifier_params = classifier_params or {}
        self.use_lightgbm = use_lightgbm
        self.verbose = verbose
        self.random_state = random_state

        self.feature_selector_ = None
        self.pipeline_ = None

    def fit(self, X, y):
        """
        파이프라인을 학습합니다.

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
        # 1. 특성 선택
        if self.verbose:
            print("\n" + "🔍" * 40)
            print("1단계: 특성 선택")
            print("🔍" * 40)

        self.feature_selector_ = IntegratedFeatureSelectionPipeline(
            verbose=self.verbose,
            random_state=self.random_state,
            **self.feature_selection_params
        )

        X_selected = self.feature_selector_.fit_transform(X, y)

        # 2. 분류 파이프라인 구성
        if self.verbose:
            print("\n" + "🤖" * 40)
            print("2단계: 분류 모델 학습")
            print("🤖" * 40)

        steps = []

        # 샘플링 단계 (선택적)
        if self.use_sampling and IMBLEARN_AVAILABLE:
            if self.sampling_method == 'borderline_smote':
                sampler = BorderlineSMOTE(
                    sampling_strategy=self.sampling_strategy,
                    k_neighbors=5,
                    random_state=self.random_state
                )
            elif self.sampling_method == 'smote':
                sampler = SMOTE(
                    sampling_strategy=self.sampling_strategy,
                    k_neighbors=5,
                    random_state=self.random_state
                )
            elif self.sampling_method == 'undersample':
                sampler = RandomUnderSampler(
                    sampling_strategy=self.sampling_strategy,
                    random_state=self.random_state
                )
            else:
                raise ValueError(f"Unknown sampling method: {self.sampling_method}")

            steps.append(('sampler', sampler))

            if self.verbose:
                print(f"샘플링 방법: {self.sampling_method}")
                print(f"샘플링 비율: {self.sampling_strategy}")

        # 분류기
        if self.use_lightgbm and LIGHTGBM_AVAILABLE:
            classifier = LGBMClassifier(
                is_unbalance=True,
                class_weight='balanced',
                n_estimators=100,
                random_state=self.random_state,
                verbose=-1,
                **self.classifier_params
            )
            if self.verbose:
                print("분류기: LightGBM")
        elif XGBOOST_AVAILABLE:
            classifier = XGBClassifier(
                scale_pos_weight=9.0,
                n_estimators=100,
                random_state=self.random_state,
                verbosity=0,
                **self.classifier_params
            )
            if self.verbose:
                print("분류기: XGBoost")
        else:
            raise ImportError("LightGBM 또는 XGBoost가 필요합니다.")

        steps.append(('classifier', classifier))

        # 파이프라인 생성 및 학습
        if self.use_sampling and IMBLEARN_AVAILABLE:
            self.pipeline_ = ImbPipeline(steps)
        else:
            self.pipeline_ = Pipeline(steps)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.pipeline_.fit(X_selected, y)

        if self.verbose:
            print("\n✅ 파이프라인 학습 완료!")

        return self

    def predict(self, X):
        """
        예측을 수행합니다.

        Parameters
        ----------
        X : array-like
            입력 데이터

        Returns
        -------
        predictions : ndarray
            클래스 예측값
        """
        X_selected = self.feature_selector_.transform(X)
        return self.pipeline_.predict(X_selected)

    def predict_proba(self, X):
        """
        클래스 확률을 예측합니다.

        Parameters
        ----------
        X : array-like
            입력 데이터

        Returns
        -------
        probabilities : ndarray
            클래스 확률
        """
        X_selected = self.feature_selector_.transform(X)
        return self.pipeline_.predict_proba(X_selected)

    def get_selected_features(self):
        """
        선택된 특성을 반환합니다.
        """
        return self.feature_selector_.get_selected_features()


def create_production_pipeline(
    phase1_target=100,
    phase2_target=50,
    use_sampling=True,
    sampling_strategy=0.3,
    use_lightgbm=True,
    random_state=42
):
    """
    프로덕션 환경을 위한 최적화된 파이프라인을 생성합니다.

    Parameters
    ----------
    phase1_target : int, default=100
        Phase 1 목표 특성 개수

    phase2_target : int, default=50
        Phase 2 목표 특성 개수

    use_sampling : bool, default=True
        샘플링 사용 여부

    sampling_strategy : float, default=0.3
        샘플링 비율

    use_lightgbm : bool, default=True
        LightGBM 사용 여부

    random_state : int, default=42
        난수 시드

    Returns
    -------
    pipeline : ImbalancedClassificationPipeline
        설정된 파이프라인
    """
    pipeline = ImbalancedClassificationPipeline(
        feature_selection_params={
            'phase1_target': phase1_target,
            'phase2_target': phase2_target,
            'use_lightgbm': use_lightgbm,
            'verbose': True
        },
        use_sampling=use_sampling,
        sampling_method='borderline_smote',
        sampling_strategy=sampling_strategy,
        use_lightgbm=use_lightgbm,
        verbose=True,
        random_state=random_state
    )

    return pipeline
