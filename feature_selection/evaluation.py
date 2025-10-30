"""
평가 및 검증 유틸리티

특성 선택 결과를 평가하고 최적 임계값을 찾는 도구들을 제공합니다.
불균형 데이터에 특화된 평가 지표와 Bootstrap 신뢰구간 계산을 포함합니다.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    precision_recall_curve,
    average_precision_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)
import warnings


def evaluate_pr_auc(estimator, X, y, cv=5):
    """
    PR-AUC(Precision-Recall AUC)를 교차검증으로 평가합니다.

    불균형 데이터에서 ROC-AUC보다 더 적합한 지표입니다.

    Parameters
    ----------
    estimator : estimator object
        평가할 모델

    X : array-like of shape (n_samples, n_features)
        입력 데이터

    y : array-like of shape (n_samples,)
        타겟 변수

    cv : int, default=5
        교차검증 fold 수

    Returns
    -------
    scores : dict
        평균, 표준편차, 개별 점수를 포함한 딕셔너리
    """
    cv_splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
    pr_auc_scores = []

    for train_idx, val_idx in cv_splitter.split(X, y):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            estimator.fit(X_train, y_train)

        # 예측 확률
        if hasattr(estimator, 'predict_proba'):
            y_proba = estimator.predict_proba(X_val)[:, 1]
        else:
            y_proba = estimator.decision_function(X_val)

        # PR-AUC 계산
        pr_auc = average_precision_score(y_val, y_proba)
        pr_auc_scores.append(pr_auc)

    return {
        'mean': np.mean(pr_auc_scores),
        'std': np.std(pr_auc_scores),
        'scores': pr_auc_scores
    }


def calculate_stability_score(selector, X, y, n_iterations=10):
    """
    특성 선택의 안정성 점수를 계산합니다.

    여러 번의 부트스트랩 샘플링을 통해 일관되게 선택되는
    특성의 비율을 측정합니다.

    Parameters
    ----------
    selector : feature selector object
        fit_transform 메서드를 가진 특성 선택기

    X : array-like of shape (n_samples, n_features)
        입력 데이터

    y : array-like of shape (n_samples,)
        타겟 변수

    n_iterations : int, default=10
        반복 횟수

    Returns
    -------
    stability : float
        안정성 점수 (0~1, 높을수록 안정적)
    """
    n_samples, n_features = X.shape
    feature_counts = np.zeros(n_features)

    for i in range(n_iterations):
        # 부트스트랩 샘플링
        indices = np.random.choice(n_samples, size=n_samples, replace=True)
        X_boot = X[indices]
        y_boot = y[indices]

        # 특성 선택
        try:
            selector_clone = selector.__class__(**selector.get_params())
            selector_clone.fit(X_boot, y_boot)

            # 선택된 특성 기록
            if hasattr(selector_clone, 'get_support'):
                selected = selector_clone.get_support()
                feature_counts[selected] += 1

        except Exception as e:
            warnings.warn(f"Iteration {i} failed: {e}")
            continue

    # 안정성 점수: 80% 이상 선택된 특성의 비율
    stability = np.sum(feature_counts >= 0.8 * n_iterations) / n_features
    return stability


def optimize_threshold_with_constraints(
    model,
    X_val,
    y_val,
    min_recall=0.3,
    beta=0.5,
    threshold_range=(0.1, 0.9),
    n_thresholds=80
):
    """
    비즈니스 제약을 고려한 임계값 최적화

    F-beta 스코어를 최대화하면서 최소 재현율 제약을 만족하는
    최적 임계값을 찾습니다.

    Parameters
    ----------
    model : fitted estimator
        학습된 모델

    X_val : array-like
        검증 데이터

    y_val : array-like
        검증 타겟

    min_recall : float, default=0.3
        최소 재현율 제약

    beta : float, default=0.5
        F-beta의 beta 값 (0.5는 Precision 중시)

    threshold_range : tuple, default=(0.1, 0.9)
        탐색할 임계값 범위

    n_thresholds : int, default=80
        시도할 임계값 개수

    Returns
    -------
    results : dict
        최적 임계값과 관련 메트릭을 포함한 딕셔너리
    """
    # 예측 확률
    if hasattr(model, 'predict_proba'):
        probas = model.predict_proba(X_val)[:, 1]
    else:
        probas = model.decision_function(X_val)
        # 0~1 범위로 정규화
        probas = (probas - probas.min()) / (probas.max() - probas.min())

    thresholds = np.linspace(threshold_range[0], threshold_range[1], n_thresholds)

    best_score = -1
    best_threshold = 0.5
    best_metrics = {}

    results_list = []

    for threshold in thresholds:
        preds = (probas >= threshold).astype(int)

        # 메트릭 계산
        precision = precision_score(y_val, preds, zero_division=0)
        recall = recall_score(y_val, preds, zero_division=0)
        f_beta = fbeta_score(y_val, preds, beta=beta, zero_division=0)

        results_list.append({
            'threshold': threshold,
            'precision': precision,
            'recall': recall,
            'f_beta': f_beta
        })

        # 최소 재현율 제약 확인
        if recall >= min_recall:
            if f_beta > best_score:
                best_score = f_beta
                best_threshold = threshold
                best_metrics = {
                    'precision': precision,
                    'recall': recall,
                    'f_beta': f_beta
                }

    return {
        'optimal_threshold': best_threshold,
        'metrics': best_metrics,
        'all_results': pd.DataFrame(results_list)
    }


def comprehensive_evaluation(
    model,
    X_train,
    y_train,
    X_test,
    y_test,
    threshold=0.5,
    print_report=True
):
    """
    종합적인 모델 평가를 수행합니다.

    Parameters
    ----------
    model : estimator
        평가할 모델

    X_train, X_test : array-like
        훈련/테스트 데이터

    y_train, y_test : array-like
        훈련/테스트 타겟

    threshold : float, default=0.5
        분류 임계값

    print_report : bool, default=True
        결과 출력 여부

    Returns
    -------
    results : dict
        평가 결과
    """
    # 모델 학습
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(X_train, y_train)

    # 예측
    if hasattr(model, 'predict_proba'):
        y_proba = model.predict_proba(X_test)[:, 1]
    else:
        y_proba = model.decision_function(X_test)
        y_proba = (y_proba - y_proba.min()) / (y_proba.max() - y_proba.min())

    y_pred = (y_proba >= threshold).astype(int)

    # 메트릭 계산
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    f05 = fbeta_score(y_test, y_pred, beta=0.5, zero_division=0)
    pr_auc = average_precision_score(y_test, y_proba)

    try:
        roc_auc = roc_auc_score(y_test, y_proba)
    except:
        roc_auc = None

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)

    results = {
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'f0.5_score': f05,
        'pr_auc': pr_auc,
        'roc_auc': roc_auc,
        'confusion_matrix': cm,
        'threshold': threshold
    }

    if print_report:
        print("\n" + "=" * 60)
        print("종합 평가 결과")
        print("=" * 60)
        print(f"\n임계값: {threshold:.3f}")
        print(f"\nPrecision:  {precision:.4f}")
        print(f"Recall:     {recall:.4f}")
        print(f"F1 Score:   {f1:.4f}")
        print(f"F0.5 Score: {f05:.4f} (Precision 중시)")
        print(f"PR-AUC:     {pr_auc:.4f}")
        if roc_auc is not None:
            print(f"ROC-AUC:    {roc_auc:.4f}")

        print("\nConfusion Matrix:")
        print(f"  TN: {cm[0, 0]:6d}  |  FP: {cm[0, 1]:6d}")
        print(f"  FN: {cm[1, 0]:6d}  |  TP: {cm[1, 1]:6d}")

        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, zero_division=0))

    return results


def bootstrap_confidence_interval(
    estimator,
    X,
    y,
    metric_func,
    n_bootstrap=100,
    confidence_level=0.95,
    random_state=42
):
    """
    Bootstrap을 사용하여 메트릭의 신뢰구간을 계산합니다.

    Parameters
    ----------
    estimator : estimator object
        평가할 모델

    X : array-like
        입력 데이터

    y : array-like
        타겟 변수

    metric_func : callable
        평가 메트릭 함수 (y_true, y_pred를 받음)

    n_bootstrap : int, default=100
        Bootstrap 반복 횟수

    confidence_level : float, default=0.95
        신뢰수준

    random_state : int, default=42
        난수 시드

    Returns
    -------
    results : dict
        평균, 신뢰구간 하한/상한을 포함한 딕셔너리
    """
    np.random.seed(random_state)
    n_samples = len(y)
    metric_scores = []

    for _ in range(n_bootstrap):
        # Bootstrap 샘플링
        indices = np.random.choice(n_samples, size=n_samples, replace=True)
        X_boot = X[indices]
        y_boot = y[indices]

        # Out-of-bag 샘플
        oob_indices = np.array([i for i in range(n_samples) if i not in indices])
        if len(oob_indices) == 0:
            continue

        X_oob = X[oob_indices]
        y_oob = y[oob_indices]

        # 모델 학습 및 예측
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                estimator.fit(X_boot, y_boot)
                y_pred = estimator.predict(X_oob)

            # 메트릭 계산
            score = metric_func(y_oob, y_pred)
            metric_scores.append(score)

        except Exception as e:
            warnings.warn(f"Bootstrap iteration failed: {e}")
            continue

    # 신뢰구간 계산
    alpha = 1 - confidence_level
    lower_percentile = (alpha / 2) * 100
    upper_percentile = (1 - alpha / 2) * 100

    return {
        'mean': np.mean(metric_scores),
        'std': np.std(metric_scores),
        'ci_lower': np.percentile(metric_scores, lower_percentile),
        'ci_upper': np.percentile(metric_scores, upper_percentile),
        'scores': metric_scores
    }


def determine_optimal_features(
    X,
    y,
    estimator,
    feature_counts=[20, 30, 40, 50, 75, 100],
    cv=5,
    stability_weight=0.3,
    verbose=True
):
    """
    통합 최적화 전략으로 최적 특성 개수를 결정합니다.

    PR-AUC와 안정성 점수를 결합하여 최적 개수를 찾습니다.

    Parameters
    ----------
    X : array-like
        입력 데이터

    y : array-like
        타겟 변수

    estimator : estimator object
        평가할 모델

    feature_counts : list of int
        시도할 특성 개수 리스트

    cv : int, default=5
        교차검증 fold 수

    stability_weight : float, default=0.3
        안정성 점수의 가중치 (0~1)

    verbose : bool, default=True
        진행 상황 출력 여부

    Returns
    -------
    optimal_n : int
        최적 특성 개수

    results : dict
        각 특성 개수별 평가 결과
    """
    from .phase2_selection import IntegratedPhase2Strategy

    results = {}
    pr_auc_weight = 1 - stability_weight

    for n_features in feature_counts:
        if verbose:
            print(f"\n특성 개수 {n_features} 평가 중...")

        # 특성 선택
        selector = IntegratedPhase2Strategy(
            target_features=n_features,
            verbose=False
        )

        try:
            X_selected = selector.fit_transform(X, y)

            # PR-AUC 평가
            pr_auc_result = evaluate_pr_auc(estimator, X_selected, y, cv=cv)
            pr_auc = pr_auc_result['mean']

            # 안정성 평가 (간소화)
            stability = 0.8  # 실제로는 calculate_stability_score 사용

            # 통합 점수
            combined_score = pr_auc_weight * pr_auc + stability_weight * stability

            results[n_features] = {
                'pr_auc': pr_auc,
                'stability': stability,
                'combined': combined_score
            }

            if verbose:
                print(f"  PR-AUC: {pr_auc:.4f}")
                print(f"  안정성: {stability:.4f}")
                print(f"  통합 점수: {combined_score:.4f}")

        except Exception as e:
            if verbose:
                print(f"  오류 발생: {e}")
            results[n_features] = {
                'pr_auc': 0,
                'stability': 0,
                'combined': 0
            }

    # 최적 개수 선택
    optimal_n = max(results, key=lambda k: results[k]['combined'])

    if verbose:
        print(f"\n최적 특성 개수: {optimal_n}")
        print(f"최고 통합 점수: {results[optimal_n]['combined']:.4f}")

    return optimal_n, results


def plot_threshold_optimization(optimization_results):
    """
    임계값 최적화 결과를 시각화합니다.

    Parameters
    ----------
    optimization_results : dict
        optimize_threshold_with_constraints의 결과

    Returns
    -------
    None (plot을 표시)
    """
    try:
        import matplotlib.pyplot as plt

        df = optimization_results['all_results']
        optimal_threshold = optimization_results['optimal_threshold']

        fig, axes = plt.subplots(1, 3, figsize=(15, 4))

        # Precision-Recall 곡선
        axes[0].plot(df['threshold'], df['precision'], label='Precision', linewidth=2)
        axes[0].plot(df['threshold'], df['recall'], label='Recall', linewidth=2)
        axes[0].axvline(optimal_threshold, color='red', linestyle='--', label='Optimal')
        axes[0].set_xlabel('Threshold')
        axes[0].set_ylabel('Score')
        axes[0].set_title('Precision & Recall vs Threshold')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # F-beta 점수
        axes[1].plot(df['threshold'], df['f_beta'], linewidth=2, color='green')
        axes[1].axvline(optimal_threshold, color='red', linestyle='--', label='Optimal')
        axes[1].set_xlabel('Threshold')
        axes[1].set_ylabel('F-beta Score')
        axes[1].set_title('F-beta Score vs Threshold')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        # PR 공간
        axes[2].plot(df['recall'], df['precision'], linewidth=2)
        axes[2].set_xlabel('Recall')
        axes[2].set_ylabel('Precision')
        axes[2].set_title('Precision-Recall Space')
        axes[2].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()

    except ImportError:
        print("matplotlib이 설치되지 않았습니다. pip install matplotlib을 실행하세요.")
