"""
Feature Selection for Large-Scale Imbalanced Data

대규모 불균형 데이터를 위한 2단계 특성 선택 라이브러리

Main Components:
----------------
- Phase 1: OptimizedPhase1Pipeline - 고속 필터링 (10,000 → 100)
- Phase 2: IntegratedPhase2Strategy - 정밀 선택 (100 → 30-50)
- Integrated: IntegratedFeatureSelectionPipeline - 통합 파이프라인
- Classification: ImbalancedClassificationPipeline - 완전한 분류 파이프라인

Usage:
------
>>> from feature_selection import IntegratedFeatureSelectionPipeline
>>> pipeline = IntegratedFeatureSelectionPipeline()
>>> X_selected = pipeline.fit_transform(X, y)
"""

__version__ = '1.0.0'
__author__ = 'Feature Selection Research Team'

from .hellinger import HellingerDistanceSelector, AdaptiveHellingerSelector
from .phase1_filters import (
    OptimizedPhase1Pipeline,
    CorrelationFilter,
    process_large_table_chunked
)
from .phase2_selection import (
    IntegratedPhase2Strategy,
    PrecisionOptimizedSelector,
    compare_feature_counts
)
from .evaluation import (
    evaluate_pr_auc,
    calculate_stability_score,
    optimize_threshold_with_constraints,
    comprehensive_evaluation,
    bootstrap_confidence_interval,
    determine_optimal_features
)
from .pipeline import (
    IntegratedFeatureSelectionPipeline,
    ImbalancedClassificationPipeline,
    create_production_pipeline
)

__all__ = [
    # Hellinger Distance
    'HellingerDistanceSelector',
    'AdaptiveHellingerSelector',

    # Phase 1
    'OptimizedPhase1Pipeline',
    'CorrelationFilter',
    'process_large_table_chunked',

    # Phase 2
    'IntegratedPhase2Strategy',
    'PrecisionOptimizedSelector',
    'compare_feature_counts',

    # Evaluation
    'evaluate_pr_auc',
    'calculate_stability_score',
    'optimize_threshold_with_constraints',
    'comprehensive_evaluation',
    'bootstrap_confidence_interval',
    'determine_optimal_features',

    # Integrated Pipeline
    'IntegratedFeatureSelectionPipeline',
    'ImbalancedClassificationPipeline',
    'create_production_pipeline',
]
