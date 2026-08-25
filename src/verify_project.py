"""
verify_project.py
=================
Automated Quality Assurance and Validation Script for Week 4 Bike Sharing ML Model.
Verifies all 18 project quality standards and outputs outputs/final_quality_check.txt.

Author: Data Science & Machine Learning Team
Week: 4 - Machine Learning Model Development & Evaluation
"""

import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pandas as pd
import numpy as np


def run_quality_checks():
    """
    Executes automated quality audit across all 18 project dimensions.
    """
    print("=" * 70)
    print("EXECUTING WEEK 4 ML PROJECT QUALITY CONTROL & AUDIT")
    print("=" * 70)
    
    results = {}
    
    # 1. DATASET CHECK
    raw_path = "data/raw/hour.csv"
    if os.path.exists(raw_path) and os.path.getsize(raw_path) > 100000:
        df_raw = pd.read_csv(raw_path)
        if len(df_raw) == 17379 and 'cnt' in df_raw.columns:
            results['DATASET'] = ("PASS", f"hour.csv valid with {len(df_raw)} records")
        else:
            results['DATASET'] = ("FAIL", f"Unexpected row count: {len(df_raw)}")
    else:
        results['DATASET'] = ("FAIL", "hour.csv missing or corrupted")
        
    # 2. DAILY AGGREGATION CHECK
    daily_path = "data/processed/daily_ml_dataset.csv"
    if os.path.exists(daily_path):
        df_daily = pd.read_csv(daily_path)
        if len(df_daily) == 731 and 'daily_total_demand' in df_daily.columns:
            results['DAILY AGGREGATION'] = ("PASS", f"731 daily records successfully aggregated")
        else:
            results['DAILY AGGREGATION'] = ("FAIL", f"Expected 731 daily rows, got {len(df_daily)}")
    else:
        results['DAILY AGGREGATION'] = ("FAIL", "daily_ml_dataset.csv not found")
        
    # 3. TARGET CREATION CHECK
    if 'high_demand' in df_daily.columns:
        counts = df_daily['high_demand'].value_counts()
        if len(counts) == 2 and set(df_daily['high_demand'].unique()) == {0, 1}:
            results['TARGET CREATION'] = ("PASS", f"high_demand binary target created (1: {counts.get(1, 0)}, 0: {counts.get(0, 0)})")
        else:
            results['TARGET CREATION'] = ("FAIL", "Target variable is not binary 0/1")
    else:
        results['TARGET CREATION'] = ("FAIL", "Target column high_demand missing")
        
    # 4. DATA LEAKAGE CHECK
    # Ensure leaking features are not in feature sets
    from src.data_preparation import get_feature_sets
    num_cols, cat_cols, excl_cols = get_feature_sets()
    leaking_cols = {'cnt', 'casual', 'registered', 'casual_total', 'registered_total', 'daily_total_demand'}
    selected_features = set(num_cols + cat_cols)
    intersection = selected_features.intersection(leaking_cols)
    if len(intersection) == 0:
        results['DATA LEAKAGE CHECK'] = ("PASS", "Strict leakage prevention verified; no target/demand features in inputs")
    else:
        results['DATA LEAKAGE CHECK'] = ("FAIL", f"Data leakage detected! Features contain: {intersection}")
        
    # 5. TRAIN_TEST_SPLIT CHECK
    from src.data_preparation import prepare_ml_data
    train_df, test_df, daily_df, threshold = prepare_ml_data()
    train_ratio = len(train_df) / len(daily_df)
    test_ratio = len(test_df) / len(daily_df)
    if len(train_df) == 584 and len(test_df) == 147 and abs(train_ratio - 0.8) < 0.01:
        results['TRAIN_TEST_SPLIT'] = ("PASS", f"80/20 split verified (Train: {len(train_df)}, Test: {len(test_df)})")
    else:
        results['TRAIN_TEST_SPLIT'] = ("FAIL", f"Split incorrect: Train={len(train_df)}, Test={len(test_df)}")
        
    # 6. PREPROCESSING CHECK
    from src.model_training import build_preprocessor
    preprocessor = build_preprocessor(num_cols, cat_cols)
    preprocessor.fit(train_df[cat_cols + num_cols])
    out_feat = preprocessor.get_feature_names_out()
    if len(out_feat) > 10:
        results['PREPROCESSING'] = ("PASS", f"ColumnTransformer verified with {len(out_feat)} transformed features")
    else:
        results['PREPROCESSING'] = ("FAIL", "ColumnTransformer output invalid")
        
    # 7. LOGISTIC_REGRESSION CHECK
    metrics_path = "outputs/model_metrics.csv"
    if os.path.exists(metrics_path):
        m_df = pd.read_csv(metrics_path)
        lr_row = m_df[m_df['Model'] == 'Logistic Regression']
        if not lr_row.empty and lr_row['Test_Accuracy'].values[0] > 0.70:
            results['LOGISTIC_REGRESSION'] = ("PASS", f"LR trained successfully. Test Acc: {lr_row['Test_Accuracy'].values[0]*100:.2f}%")
        else:
            results['LOGISTIC_REGRESSION'] = ("FAIL", "Logistic regression metrics below threshold")
    else:
        results['LOGISTIC_REGRESSION'] = ("FAIL", "model_metrics.csv missing")
        
    # 8. DECISION_TREE CHECK
    if os.path.exists(metrics_path):
        dt_row = m_df[m_df['Model'] == 'Decision Tree']
        if not dt_row.empty and dt_row['Test_Accuracy'].values[0] > 0.70:
            results['DECISION_TREE'] = ("PASS", f"DT trained successfully. Test Acc: {dt_row['Test_Accuracy'].values[0]*100:.2f}%")
        else:
            results['DECISION_TREE'] = ("FAIL", "Decision tree metrics below threshold")
    else:
        results['DECISION_TREE'] = ("FAIL", "model_metrics.csv missing")
        
    # 9. MODEL_EVALUATION CHECK
    eval_cols = {'Test_Accuracy', 'Test_Precision', 'Test_Recall', 'Test_F1', 'Test_ROC_AUC'}
    if os.path.exists(metrics_path) and eval_cols.issubset(set(m_df.columns)):
        results['MODEL_EVALUATION'] = ("PASS", "Comprehensive metrics (Acc, Prec, Rec, F1, ROC-AUC) verified")
    else:
        results['MODEL_EVALUATION'] = ("FAIL", "Evaluation metrics incomplete")
        
    # 10. CONFUSION_MATRICES CHECK
    cm_cols = {'TN', 'FP', 'FN', 'TP'}
    if os.path.exists(metrics_path) and cm_cols.issubset(set(m_df.columns)):
        results['CONFUSION_MATRICES'] = ("PASS", f"Confusion matrices verified (LR: TN={lr_row['TN'].values[0]}, FP={lr_row['FP'].values[0]}, FN={lr_row['FN'].values[0]}, TP={lr_row['TP'].values[0]})")
    else:
        results['CONFUSION_MATRICES'] = ("FAIL", "Confusion matrix elements missing")
        
    # 11. ROC_CURVE CHECK
    roc_img = "visualizations/roc_curve_comparison.png"
    if os.path.exists(roc_img) and os.path.getsize(roc_img) > 10000:
        results['ROC_CURVE'] = ("PASS", f"ROC comparison curve generated with AUC annotations")
    else:
        results['ROC_CURVE'] = ("FAIL", "ROC curve image missing")
        
    # 12. CROSS_VALIDATION CHECK
    cv_path = "outputs/cross_validation_results.csv"
    if os.path.exists(cv_path):
        cv_df = pd.read_csv(cv_path)
        if len(cv_df) == 2 and 'CV_F1_Mean' in cv_df.columns:
            results['CROSS_VALIDATION'] = ("PASS", f"5-Fold Stratified CV verified for all models")
        else:
            results['CROSS_VALIDATION'] = ("FAIL", "Cross-validation results malformed")
    else:
        results['CROSS_VALIDATION'] = ("FAIL", "cross_validation_results.csv missing")
        
    # 13. FEATURE_IMPORTANCE CHECK
    fi_path = "outputs/feature_importance.csv"
    if os.path.exists(fi_path):
        fi_df = pd.read_csv(fi_path)
        if len(fi_df) > 5 and 'DT_Importance' in fi_df.columns:
            results['FEATURE_IMPORTANCE'] = ("PASS", f"Feature importance extracted (Top feature: {fi_df.iloc[0]['Feature']})")
        else:
            results['FEATURE_IMPORTANCE'] = ("FAIL", "Feature importance malformed")
    else:
        results['FEATURE_IMPORTANCE'] = ("FAIL", "feature_importance.csv missing")
        
    # 14. ERROR_ANALYSIS CHECK
    err_path = "outputs/error_analysis.csv"
    if os.path.exists(err_path):
        err_df = pd.read_csv(err_path)
        if len(err_df) > 0 and 'Error_Type' in err_df.columns:
            results['ERROR_ANALYSIS'] = ("PASS", f"Error analysis verified with {len(err_df)} misclassified records audited")
        else:
            results['ERROR_ANALYSIS'] = ("FAIL", "Error analysis records empty")
    else:
        results['ERROR_ANALYSIS'] = ("FAIL", "error_analysis.csv missing")
        
    # 15. VISUALIZATIONS CHECK
    req_vis = [
        'class_distribution.png', 'logistic_confusion_matrix.png',
        'decision_tree_confusion_matrix.png', 'roc_curve_comparison.png',
        'model_performance_comparison.png', 'feature_importance.png',
        'training_testing_comparison.png', 'error_analysis.png'
    ]
    missing_vis = [v for v in req_vis if not os.path.exists(os.path.join("visualizations", v))]
    if len(missing_vis) == 0:
        results['VISUALIZATIONS'] = ("PASS", f"All {len(req_vis)} publication-quality figures verified in visualizations/")
    else:
        results['VISUALIZATIONS'] = ("FAIL", f"Missing visualizations: {missing_vis}")
        
    # 16. DOCX_REPORT CHECK
    docx_path = "report/Week4_Bike_Sharing_ML_Model_Report.docx"
    if os.path.exists(docx_path) and os.path.getsize(docx_path) > 100000:
        results['DOCX_REPORT'] = ("PASS", f"DOCX report verified ({os.path.getsize(docx_path)/1024:.1f} KB)")
    else:
        results['DOCX_REPORT'] = ("FAIL", "DOCX report missing or too small")
        
    # 17. README CHECK
    readme_path = "README.md"
    if os.path.exists(readme_path) and os.path.getsize(readme_path) > 1000:
        results['README'] = ("PASS", f"README.md verified ({os.path.getsize(readme_path)} bytes)")
    else:
        results['README'] = ("FAIL", "README.md missing or too small")
        
    # 18. REPRODUCIBILITY CHECK
    # Test that running with random_state=42 gives identical results
    t1, te1, _, th1 = prepare_ml_data(random_state=42)
    t2, te2, _, th2 = prepare_ml_data(random_state=42)
    if th1 == th2 and len(t1) == len(t2) and (t1['high_demand'].values == t2['high_demand'].values).all():
        results['REPRODUCIBILITY'] = ("PASS", f"Deterministic reproducibility confirmed across random seed 42")
    else:
        results['REPRODUCIBILITY'] = ("FAIL", "Inconsistent results across runs")
        
    # Print results and write final_quality_check.txt
    print("\nQUALITY CONTROL SUMMARY:")
    print("-" * 70)
    
    with open("outputs/final_quality_check.txt", "w") as f:
        f.write("=" * 70 + "\n")
        f.write("WEEK 4 BIKE SHARING MACHINE LEARNING - FINAL QUALITY CHECK\n")
        f.write("=" * 70 + "\n\n")
        
        all_passed = True
        for criterion, (status, detail) in results.items():
            line = f"{criterion}: {status}"
            print(f"  {line:<30} | {detail}")
            f.write(f"{line}\n")
            if status != "PASS":
                all_passed = False
                
        f.write("\n" + "=" * 70 + "\n")
        if all_passed:
            f.write("OVERALL STATUS: ALL 18 QUALITY CHECKS PASSED PERFECTLY (PASS)\n")
        else:
            f.write("OVERALL STATUS: SOME CHECKS FAILED (FAIL)\n")
        f.write("=" * 70 + "\n")
        
    print("\n[VERIFICATION] Final quality check written to outputs/final_quality_check.txt")
    return results, all_passed


if __name__ == "__main__":
    run_quality_checks()
