"""
Hellinger Distance Feature Selector

Hellinger Distance는 불균형 데이터에서 특히 효과적인 특성 선택 방법입니다.
두 확률 분포 간의 거리를 측정하여 클래스 간 분리도가 높은 특성을 선택합니다.
"""

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.feature_selection import SelectorMixin
from scipy.stats import entropy


class HellingerDistanceSelector(BaseEstimator, SelectorMixin):
    """
    Hellinger Distance 기반 특성 선택기

    불균형 데이터에 강건한 특성 선택 방법으로, 각 특성에 대해
    양성/음성 클래스의 분포 간 Hellinger Distance를 계산하여
    가장 큰 값을 가진 k개의 특성을 선택합니다.

    Parameters
    ----------
    k : int, default=100
        선택할 특성의 개수

    n_bins : int, default=10
        연속형 변수를 이산화할 때 사용할 bin의 개수

    Attributes
    ----------
    scores_ : ndarray of shape (n_features,)
        각 특성의 Hellinger Distance 점수

    selected_indices_ : ndarray of shape (k,)
        선택된 특성의 인덱스

    Examples
    --------
    >>> from hellinger import HellingerDistanceSelector
    >>> import numpy as np
    >>> X = np.random.randn(1000, 100)
    >>> y = np.random.randint(0, 2, 1000)
    >>> selector = HellingerDistanceSelector(k=20)
    >>> X_selected = selector.fit_transform(X, y)
    >>> X_selected.shape
    (1000, 20)
    """

    def __init__(self, k=100, n_bins=10):
        self.k = k
        self.n_bins = n_bins

    def fit(self, X, y):
        """
        Hellinger Distance를 계산하여 특성을 선택합니다.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            훈련 데이터

        y : array-like of shape (n_samples,)
            타겟 변수

        Returns
        -------
        self : object
            Fitted selector
        """
        X = np.asarray(X)
        y = np.asarray(y)

        n_samples, n_features = X.shape
        self.scores_ = np.zeros(n_features)

        # 클래스별 샘플 인덱스
        unique_classes = np.unique(y)
        if len(unique_classes) != 2:
            raise ValueError("Hellinger Distance는 이진 분류에서만 사용 가능합니다.")

        class_0_idx = y == unique_classes[0]
        class_1_idx = y == unique_classes[1]

        # 각 특성에 대해 Hellinger Distance 계산
        for i in range(n_features):
            feature_col = X[:, i]

            # NaN 처리
            if np.any(np.isnan(feature_col)):
                self.scores_[i] = 0.0
                continue

            # 각 클래스의 분포 계산
            class_0_data = feature_col[class_0_idx]
            class_1_data = feature_col[class_1_idx]

            # Hellinger Distance 계산
            self.scores_[i] = self._calculate_hellinger_distance(
                class_0_data, class_1_data
            )

        # 상위 k개 특성 선택
        self.selected_indices_ = np.argsort(self.scores_)[::-1][:self.k]

        return self

    def _calculate_hellinger_distance(self, data1, data2):
        """
        두 데이터셋 간의 Hellinger Distance를 계산합니다.

        Parameters
        ----------
        data1 : array-like
            첫 번째 클래스의 특성 값

        data2 : array-like
            두 번째 클래스의 특성 값

        Returns
        -------
        distance : float
            Hellinger Distance (0~1 범위)
        """
        # 데이터를 히스토그램으로 변환
        # 범위 결정: 두 데이터셋을 합친 범위
        min_val = min(np.min(data1), np.min(data2))
        max_val = max(np.max(data1), np.max(data2))

        # 범위가 0인 경우 (모든 값이 동일)
        if max_val == min_val:
            return 0.0

        bins = np.linspace(min_val, max_val, self.n_bins + 1)

        # 히스토그램 생성 (정규화)
        hist1, _ = np.histogram(data1, bins=bins, density=True)
        hist2, _ = np.histogram(data2, bins=bins, density=True)

        # 확률 분포로 변환 (합이 1이 되도록)
        hist1 = hist1 / (np.sum(hist1) + 1e-10)
        hist2 = hist2 / (np.sum(hist2) + 1e-10)

        # Hellinger Distance 계산
        # HD = sqrt(1 - BC), BC는 Bhattacharyya Coefficient
        # BC = sum(sqrt(p * q))
        bc = np.sum(np.sqrt(hist1 * hist2))
        hellinger = np.sqrt(1 - bc)

        return hellinger

    def _get_support_mask(self):
        """
        선택된 특성의 마스크를 반환합니다.

        Returns
        -------
        mask : ndarray of shape (n_features,)
            선택된 특성은 True, 아니면 False
        """
        mask = np.zeros(len(self.scores_), dtype=bool)
        mask[self.selected_indices_] = True
        return mask

    def get_feature_importance(self):
        """
        각 특성의 Hellinger Distance 점수를 반환합니다.

        Returns
        -------
        scores : ndarray of shape (n_features,)
            각 특성의 중요도 점수
        """
        return self.scores_


class AdaptiveHellingerSelector(HellingerDistanceSelector):
    """
    적응형 Hellinger Distance 선택기

    특성의 타입(연속형/범주형)을 자동으로 감지하여
    적절한 방법으로 Hellinger Distance를 계산합니다.

    Parameters
    ----------
    k : int, default=100
        선택할 특성의 개수

    n_bins : int, default=10
        연속형 변수를 이산화할 때 사용할 bin의 개수

    categorical_threshold : int, default=20
        범주형 변수로 판단할 고유값 개수의 임계치
    """

    def __init__(self, k=100, n_bins=10, categorical_threshold=20):
        super().__init__(k=k, n_bins=n_bins)
        self.categorical_threshold = categorical_threshold

    def _calculate_hellinger_distance(self, data1, data2):
        """
        특성 타입에 따라 적응적으로 Hellinger Distance를 계산합니다.
        """
        # 고유값 개수 확인
        n_unique = len(np.unique(np.concatenate([data1, data2])))

        if n_unique <= self.categorical_threshold:
            # 범주형: 직접 확률 계산
            return self._categorical_hellinger(data1, data2)
        else:
            # 연속형: 부모 클래스의 방법 사용
            return super()._calculate_hellinger_distance(data1, data2)

    def _categorical_hellinger(self, data1, data2):
        """
        범주형 변수에 대한 Hellinger Distance 계산
        """
        # 모든 카테고리 찾기
        all_categories = np.unique(np.concatenate([data1, data2]))

        # 각 카테고리의 확률 계산
        prob1 = np.zeros(len(all_categories))
        prob2 = np.zeros(len(all_categories))

        for i, cat in enumerate(all_categories):
            prob1[i] = np.sum(data1 == cat) / len(data1)
            prob2[i] = np.sum(data2 == cat) / len(data2)

        # Hellinger Distance 계산
        bc = np.sum(np.sqrt(prob1 * prob2))
        hellinger = np.sqrt(1 - bc)

        return hellinger
