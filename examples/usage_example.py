"""
Feature Selection Pipeline 사용 예제

대규모 불균형 데이터에 대한 특성 선택 및 분류 파이프라인 사용법을 보여줍니다.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.datasets import make_classification

# 상대 경로로 모듈 import
import sys
sys.path.append('..')

from feature_selection import (
    IntegratedFeatureSelectionPipeline,
    ImbalancedClassificationPipeline,
    comprehensive_evaluation,
    optimize_threshold_with_constraints
)


def example_1_basic_feature_selection():
    """
    예제 1: 기본 특성 선택

    Phase 1 + Phase 2를 사용한 간단한 특성 선택 예제
    """
    print("\n" + "=" * 80)
    print("예제 1: 기본 특성 선택")
    print("=" * 80)

    # 불균형 데이터 생성 (10% 양성 클래스)
    X, y = make_classification(
        n_samples=5000,
        n_features=1000,  # 1000개 특성으로 시작
        n_informative=50,
        n_redundant=100,
        n_repeated=50,
        n_classes=2,
        weights=[0.9, 0.1],  # 10% 양성
        flip_y=0.01,
        random_state=42
    )

    print(f"\n데이터 크기: {X.shape}")
    print(f"클래스 분포: {np.bincount(y)}")
    print(f"양성 클래스 비율: {np.sum(y == 1) / len(y) * 100:.1f}%")

    # 특성 선택 파이프라인
    pipeline = IntegratedFeatureSelectionPipeline(
        phase1_target=100,
        phase2_target=50,
        verbose=True
    )

    # 학습 및 변환
    X_selected = pipeline.fit_transform(X, y)

    print(f"\n최종 선택된 특성: {X_selected.shape[1]}개")

    # 선택된 특성 확인
    selected_features = pipeline.get_selected_features()
    print(f"\n선택된 특성 인덱스 (처음 10개): {selected_features[:10]}")

    # 특성 중요도
    importances = pipeline.get_feature_importance()
    if importances is not None:
        print(f"\n특성 중요도 (Top 5):")
        top_indices = np.argsort(importances)[::-1][:5]
        for idx in top_indices:
            print(f"  특성 {selected_features[idx]}: {importances[idx]:.4f}")


def example_2_complete_classification_pipeline():
    """
    예제 2: 완전한 분류 파이프라인

    특성 선택 + 샘플링 + 분류를 포함한 end-to-end 파이프라인
    """
    print("\n" + "=" * 80)
    print("예제 2: 완전한 분류 파이프라인")
    print("=" * 80)

    # 불균형 데이터 생성
    X, y = make_classification(
        n_samples=5000,
        n_features=1000,
        n_informative=50,
        n_redundant=100,
        n_classes=2,
        weights=[0.9, 0.1],
        random_state=42
    )

    # 훈련/테스트 분할
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    print(f"\n훈련 데이터: {X_train.shape}")
    print(f"테스트 데이터: {X_test.shape}")

    # 완전한 파이프라인 생성
    pipeline = ImbalancedClassificationPipeline(
        feature_selection_params={
            'phase1_target': 100,
            'phase2_target': 50,
        },
        use_sampling=True,
        sampling_method='borderline_smote',
        sampling_strategy=0.3,
        use_lightgbm=True,
        verbose=True
    )

    # 학습
    pipeline.fit(X_train, y_train)

    # 예측
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)

    print(f"\n예측 완료!")
    print(f"예측 클래스 분포: {np.bincount(y_pred)}")

    # 성능 평가
    results = comprehensive_evaluation(
        pipeline.pipeline_,
        pipeline.feature_selector_.transform(X_train),
        y_train,
        pipeline.feature_selector_.transform(X_test),
        y_test,
        threshold=0.5,
        print_report=True
    )


def example_3_threshold_optimization():
    """
    예제 3: 임계값 최적화

    Precision을 최대화하면서 최소 재현율 제약을 만족하는 임계값 찾기
    """
    print("\n" + "=" * 80)
    print("예제 3: 임계값 최적화")
    print("=" * 80)

    # 데이터 생성
    X, y = make_classification(
        n_samples=3000,
        n_features=500,
        n_informative=30,
        n_classes=2,
        weights=[0.9, 0.1],
        random_state=42
    )

    # 분할
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42
    )

    # 파이프라인 학습
    pipeline = ImbalancedClassificationPipeline(
        feature_selection_params={'phase1_target': 50, 'phase2_target': 30},
        use_sampling=False,
        verbose=False
    )
    pipeline.fit(X_train, y_train)

    # 임계값 최적화
    print("\n임계값 최적화 중...")
    optimization_results = optimize_threshold_with_constraints(
        model=pipeline.pipeline_,
        X_val=pipeline.feature_selector_.transform(X_val),
        y_val=y_val,
        min_recall=0.3,
        beta=0.5
    )

    print(f"\n최적 임계값: {optimization_results['optimal_threshold']:.3f}")
    print("\n최적 임계값에서의 성능:")
    for metric, value in optimization_results['metrics'].items():
        print(f"  {metric}: {value:.4f}")

    # 다양한 임계값 결과 보기
    print("\n임계값별 성능 (샘플):")
    df = optimization_results['all_results']
    sample_indices = [0, len(df) // 4, len(df) // 2, 3 * len(df) // 4, -1]
    print(df.iloc[sample_indices].to_string(index=False))


def example_4_custom_phase_configuration():
    """
    예제 4: 사용자 정의 Phase 설정

    각 Phase의 파라미터를 세밀하게 조정하는 예제
    """
    print("\n" + "=" * 80)
    print("예제 4: 사용자 정의 Phase 설정")
    print("=" * 80)

    # 데이터 생성
    X, y = make_classification(
        n_samples=2000,
        n_features=500,
        n_informative=40,
        n_classes=2,
        weights=[0.9, 0.1],
        random_state=42
    )

    # Phase 1 파이프라인 직접 사용
    from feature_selection import OptimizedPhase1Pipeline

    phase1 = OptimizedPhase1Pipeline(
        target_features=80,
        variance_threshold=0.02,  # 분산 임계값 조정
        hellinger_k=250,  # Hellinger 선택 개수
        mi_k=150,  # MI 선택 개수
        correlation_threshold=0.85,  # 상관관계 임계값
        verbose=True
    )

    X_phase1 = phase1.fit_transform(X, y)
    print(f"\nPhase 1 완료: {X_phase1.shape[1]}개 특성")

    # Phase 2 파이프라인 직접 사용
    from feature_selection import IntegratedPhase2Strategy

    phase2 = IntegratedPhase2Strategy(
        target_features=30,
        use_lightgbm=True,
        pos_class_weight=9.0,
        cv_folds=5,
        rfe_step=5,  # RFE 단계 크기
        verbose=True
    )

    X_phase2 = phase2.fit_transform(X_phase1, y)
    print(f"\nPhase 2 완료: {X_phase2.shape[1]}개 특성")

    # CV 결과 확인
    cv_results = phase2.get_cv_results()
    if cv_results:
        print("\nRFECV 결과:")
        n_features = cv_results['n_features']
        mean_scores = cv_results['mean_scores']
        print(f"  최적 특성 개수: {n_features[np.argmax(mean_scores)]}")
        print(f"  최고 CV 점수: {np.max(mean_scores):.4f}")


def example_5_large_dataset_chunked_processing():
    """
    예제 5: 대용량 데이터 청크 처리

    메모리에 맞지 않는 대용량 데이터를 청크 단위로 처리
    """
    print("\n" + "=" * 80)
    print("예제 5: 대용량 데이터 청크 처리 (시뮬레이션)")
    print("=" * 80)

    # 시뮬레이션을 위해 작은 데이터셋을 CSV로 저장
    X, y = make_classification(
        n_samples=10000,
        n_features=200,
        n_informative=30,
        n_classes=2,
        weights=[0.9, 0.1],
        random_state=42
    )

    # 임시 CSV 파일 생성
    import tempfile
    import os

    temp_dir = tempfile.gettempdir()
    csv_path = os.path.join(temp_dir, 'large_dataset.csv')

    df = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(X.shape[1])])
    df.to_csv(csv_path, index=False)

    print(f"\n임시 CSV 파일 생성: {csv_path}")
    print(f"파일 크기: {os.path.getsize(csv_path) / 1024:.1f} KB")

    # 청크 처리
    from feature_selection import process_large_table_chunked

    print("\n청크 단위 처리 시작...")
    X_filtered, selected_features = process_large_table_chunked(
        table_path=csv_path,
        y=y,
        chunk_size=2000,
        target_features=50,
        verbose=True
    )

    print(f"\n처리 완료!")
    print(f"최종 데이터 shape: {X_filtered.shape}")
    print(f"선택된 특성 (처음 10개): {selected_features[:10]}")

    # 임시 파일 삭제
    os.remove(csv_path)
    print(f"\n임시 파일 삭제됨")


def main():
    """
    모든 예제 실행
    """
    print("\n" + "🚀" * 40)
    print("Feature Selection Pipeline 사용 예제")
    print("🚀" * 40)

    try:
        example_1_basic_feature_selection()
    except Exception as e:
        print(f"\n⚠️  예제 1 오류: {e}")

    try:
        example_2_complete_classification_pipeline()
    except Exception as e:
        print(f"\n⚠️  예제 2 오류: {e}")

    try:
        example_3_threshold_optimization()
    except Exception as e:
        print(f"\n⚠️  예제 3 오류: {e}")

    try:
        example_4_custom_phase_configuration()
    except Exception as e:
        print(f"\n⚠️  예제 4 오류: {e}")

    try:
        example_5_large_dataset_chunked_processing()
    except Exception as e:
        print(f"\n⚠️  예제 5 오류: {e}")

    print("\n" + "✅" * 40)
    print("모든 예제 실행 완료!")
    print("✅" * 40 + "\n")


if __name__ == '__main__':
    main()
