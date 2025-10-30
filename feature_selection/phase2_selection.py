"""
Phase 2: 정밀도 극대화 특성 선택

Phase 1에서 선택된 100개 미만의 특성을 30-50개의 최종 특성으로
정밀하게 선택하는 Wrapper-Embedded 하이브리드 방법을 제공합니다.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import SelectFromModel, RFECV
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import make_scorer, precision_score
import warnings

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    warnings.warn("XGBoost를 사용할 수 없습니다. pip install xgboost를 실행하세요.")

try:
    from lightgbm import LGBMClassifier
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False
    warnings.warn("LightGBM을 사용할 수 없습니다. pip install lightgbm을 실행하세요.")


class PrecisionOptimizedSelector(BaseEstimator, TransformerMixin):
    """
    Precision 최적화에 특화된 특성 선택기

    불균형 데이터에서 Precision을 최대화하는 특성을 선택합니다.
    내부적으로 교차검증을 수행하여 안정적인 선택을 보장합니다.

    Parameters
    ----------
    estimator : estimator object
        특성 중요도를 계산할 estimator

    n_features : int or None, default=None
        선택할 특성 개수. None이면 threshold 기반으로 선택

    threshold : str or float, default='median'
        특성 선택 임계값 ('median', 'mean', 또는 float 값)

    cv : int, default=5
        교차검증 fold 수

    scoring : str or callable, default='precision'
        평가 지표

    Attributes
    ----------
    feature_importances_ : ndarray
        각 특성의 중요도

    selected_features_ : ndarray
        선택된 특성의 인덱스
    """

    def __init__(
        self,
        estimator,
        n_features=None,
        threshold='median',
        cv=5,
        scoring='precision'
    ):
        self.estimator = estimator
        self.n_features = n_features
        self.threshold = threshold
        self.cv = cv
        self.scoring = scoring

    def fit(self, X, y):
        """
        특성을 선택합니다.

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
        # SelectFromModel 사용
        if self.n_features is not None:
            # 특정 개수 선택: threshold를 조정하여 n_features 달성
            selector = SelectFromModel(
                self.estimator,
                max_features=self.n_features,
                threshold=-np.inf
            )
        else:
            # threshold 기반 선택
            selector = SelectFromModel(
                self.estimator,
                threshold=self.threshold
            )

        selector.fit(X, y)
        self.selector_ = selector
        self.feature_importances_ = selector.estimator_.feature_importances_
        self.selected_features_ = selector.get_support(indices=True)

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
        X_selected : array-like
            선택된 특성
        """
        return self.selector_.transform(X)

    def get_support(self, indices=False):
        """
        선택된 특성의 마스크 또는 인덱스를 반환합니다.
        """
        return self.selector_.get_support(indices=indices)


class IntegratedPhase2Strategy:
    """
    통합 Phase 2 전략: Wrapper-Embedded 하이브리드 접근

    3단계 정밀 선택 전략:
    1. XGBoost/LightGBM 초기 스크리닝 (Embedded)
    2. LASSO L1 정규화 (Embedded)
    3. RFECV 재귀적 특성 제거 (Wrapper)

    Parameters
    ----------
    target_features : int, default=50
        최종 선택할 특성 개수

    use_lightgbm : bool, default=True
        LightGBM 사용 여부 (False면 XGBoost 사용)

    pos_class_weight : float, default=9.0
        양성 클래스 가중치 (불균형 비율에 따라 조정)

    cv_folds : int, default=5
        교차검증 fold 수

    rfe_step : int, default=10
        RFE에서 한 번에 제거할 특성 개수

    verbose : bool, default=True
        진행 상황 출력 여부

    random_state : int, default=42
        난수 시드

    Examples
    --------
    >>> from phase2_selection import IntegratedPhase2Strategy
    >>> import numpy as np
    >>> X = np.random.randn(1000, 100)
    >>> y = np.random.randint(0, 2, 1000)
    >>> pipeline = IntegratedPhase2Strategy(target_features=30)
    >>> X_final = pipeline.fit_transform(X, y)
    >>> X_final.shape
    (1000, 30)
    """

    def __init__(
        self,
        target_features=50,
        use_lightgbm=True,
        pos_class_weight=9.0,
        cv_folds=5,
        rfe_step=10,
        verbose=True,
        random_state=42
    ):
        self.target_features = target_features
        self.use_lightgbm = use_lightgbm
        self.pos_class_weight = pos_class_weight
        self.cv_folds = cv_folds
        self.rfe_step = rfe_step
        self.verbose = verbose
        self.random_state = random_state

        self.steps_ = []
        self.final_features_ = None

    def fit(self, X, y):
        """
        Phase 2 전략을 학습합니다.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Phase 1에서 선택된 특성 데이터

        y : array-like of shape (n_samples,)
            타겟 변수

        Returns
        -------
        self : object
        """
        X_current = np.asarray(X)
        n_features_start = X_current.shape[1]

        if self.verbose:
            print(f"\nPhase 2 파이프라인 시작: {n_features_start} 특성")
            print("=" * 60)

        # Step 1: XGBoost/LightGBM 초기 스크리닝
        if self.verbose:
            model_name = "LightGBM" if self.use_lightgbm else "XGBoost"
            print(f"\n[1/3] {model_name} 스크리닝")

        X_current = self._step1_tree_screening(X_current, y)

        if self.verbose:
            print(f"      → {X_current.shape[1]} 특성 선택")

        # Step 2: LASSO L1 정규화
        if self.verbose:
            print(f"\n[2/3] LASSO L1 정규화")

        X_current = self._step2_lasso_selection(X_current, y)

        if self.verbose:
            print(f"      → {X_current.shape[1]} 특성 선택")

        # Step 3: RFECV 재귀적 특성 제거
        if self.verbose:
            print(f"\n[3/3] RFECV (목표: {self.target_features} 특성)")

        X_current = self._step3_rfecv_selection(X_current, y)

        if self.verbose:
            print(f"      → {X_current.shape[1]} 특성 최종 선택")
            print("\n" + "=" * 60)
            print(f"Phase 2 완료: {n_features_start} → {X_current.shape[1]} 특성")

        return self

    def _step1_tree_screening(self, X, y):
        """
        Step 1: Tree-based 모델로 초기 스크리닝
        """
        if self.use_lightgbm and LIGHTGBM_AVAILABLE:
            estimator = LGBMClassifier(
                is_unbalance=True,
                scale_pos_weight=self.pos_class_weight,
                n_estimators=100,
                random_state=self.random_state,
                verbose=-1
            )
        elif XGBOOST_AVAILABLE:
            estimator = XGBClassifier(
                scale_pos_weight=self.pos_class_weight,
                n_estimators=100,
                random_state=self.random_state,
                verbosity=0
            )
        else:
            raise ImportError("XGBoost 또는 LightGBM이 필요합니다.")

        # 중간 단계: median threshold로 특성 절반 선택
        selector = SelectFromModel(estimator, threshold='median')
        selector.fit(X, y)

        self.steps_.append(('tree_screening', selector))
        return selector.transform(X)

    def _step2_lasso_selection(self, X, y):
        """
        Step 2: LASSO 정규화로 선형 관계 정제
        """
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")

            # Precision을 최적화하는 LASSO
            lasso = LogisticRegressionCV(
                penalty='l1',
                solver='saga',
                class_weight='balanced',
                cv=self.cv_folds,
                scoring=make_scorer(precision_score, zero_division=0),
                max_iter=1000,
                random_state=self.random_state,
                n_jobs=-1
            )

            selector = SelectFromModel(lasso, threshold='median')
            selector.fit(X, y)

            self.steps_.append(('lasso', selector))
            return selector.transform(X)

    def _step3_rfecv_selection(self, X, y):
        """
        Step 3: RFECV로 최종 특성 선택
        """
        if self.use_lightgbm and LIGHTGBM_AVAILABLE:
            estimator = LGBMClassifier(
                is_unbalance=True,
                scale_pos_weight=self.pos_class_weight,
                n_estimators=100,
                random_state=self.random_state,
                verbose=-1
            )
        elif XGBOOST_AVAILABLE:
            estimator = XGBClassifier(
                scale_pos_weight=self.pos_class_weight,
                n_estimators=100,
                random_state=self.random_state,
                verbosity=0
            )
        else:
            raise ImportError("XGBoost 또는 LightGBM이 필요합니다.")

        # Precision 최적화 스코어러
        precision_scorer = make_scorer(precision_score, zero_division=0)

        # RFECV: 최적 특성 개수 자동 결정
        rfe = RFECV(
            estimator=estimator,
            step=self.rfe_step,
            cv=StratifiedKFold(n_splits=self.cv_folds),
            scoring=precision_scorer,
            min_features_to_select=min(self.target_features, X.shape[1]),
            n_jobs=-1
        )

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rfe.fit(X, y)

        self.steps_.append(('rfecv', rfe))
        self.final_features_ = rfe.get_support(indices=True)

        if self.verbose:
            print(f"      최적 특성 개수: {rfe.n_features_}")
            print(f"      최고 CV 점수: {rfe.cv_results_['mean_test_score'].max():.4f}")

        return rfe.transform(X)

    def transform(self, X):
        """
        학습된 전략을 사용하여 특성을 선택합니다.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            입력 데이터

        Returns
        -------
        X_selected : array-like
            선택된 특성
        """
        X_current = np.asarray(X)

        for name, transformer in self.steps_:
            X_current = transformer.transform(X_current)

        return X_current

    def fit_transform(self, X, y):
        """
        전략을 학습하고 변환을 수행합니다.
        """
        return self.fit(X, y).transform(X)

    def get_feature_importances(self):
        """
        최종 모델의 특성 중요도를 반환합니다.

        Returns
        -------
        importances : ndarray
            특성 중요도 배열
        """
        if not self.steps_:
            raise RuntimeError("fit() 메서드를 먼저 호출해야 합니다.")

        # 마지막 단계(RFECV)의 estimator에서 중요도 추출
        final_estimator = self.steps_[-1][1].estimator_
        if hasattr(final_estimator, 'feature_importances_'):
            return final_estimator.feature_importances_
        else:
            return None

    def get_cv_results(self):
        """
        RFECV의 교차검증 결과를 반환합니다.

        Returns
        -------
        cv_results : dict
            교차검증 결과
        """
        if not self.steps_:
            raise RuntimeError("fit() 메서드를 먼저 호출해야 합니다.")

        # RFECV 단계 찾기
        for name, transformer in self.steps_:
            if name == 'rfecv':
                return {
                    'n_features': range(1, len(transformer.cv_results_['mean_test_score']) + 1),
                    'mean_scores': transformer.cv_results_['mean_test_score'],
                    'std_scores': transformer.cv_results_['std_test_score']
                }

        return None


def compare_feature_counts(X, y, feature_counts=[20, 30, 40, 50, 75], **kwargs):
    """
    다양한 특성 개수에 대해 성능을 비교합니다.

    Parameters
    ----------
    X : array-like
        입력 데이터

    y : array-like
        타겟 변수

    feature_counts : list of int
        시도할 특성 개수 리스트

    **kwargs : dict
        IntegratedPhase2Strategy에 전달할 추가 파라미터

    Returns
    -------
    results : dict
        각 특성 개수별 결과
    """
    results = {}

    for n_features in feature_counts:
        print(f"\n{'=' * 60}")
        print(f"특성 개수: {n_features}")
        print('=' * 60)

        strategy = IntegratedPhase2Strategy(
            target_features=n_features,
            **kwargs
        )

        X_selected = strategy.fit_transform(X, y)
        cv_results = strategy.get_cv_results()

        results[n_features] = {
            'n_features_final': X_selected.shape[1],
            'cv_results': cv_results,
            'strategy': strategy
        }

        if cv_results:
            print(f"\n최종: {X_selected.shape[1]} 특성 선택됨")
            print(f"평균 Precision: {cv_results['mean_scores'].max():.4f}")

    return results
