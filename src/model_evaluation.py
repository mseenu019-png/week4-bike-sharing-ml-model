"""
model_evaluation.py
===================
Comprehensive model evaluation, error analysis, feature importance extraction,
and metric serialization for Week 4 Bike Sharing Machine Learning Models.

Author: Data Science & Machine Learning Team
Week: 4 - Machine Learning Model Development & Evaluation
"""

import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, classification_report, roc_curve
)

from src.model_training import run_training_pipeline


def evaluate_models(fitted_models, X_train, y_train, X_test, y_test):
    """
    Evaluates fitted models on both Training and Testing datasets.
    Calculates Accuracy, Precision, Recall, F1, and ROC-AUC.
    
    Returns:
    --------
    metrics_df : pd.DataFrame
    eval_dict : dict
    """
    metrics_rows = []
    eval_dict = {}
    
    for name, model in fitted_models.items():
        # Training predictions
        train_preds = model.predict(X_train)
        train_probs = model.predict_proba(X_train)[:, 1]
        
        # Testing predictions
        test_preds = model.predict(X_test)
        test_probs = model.predict_proba(X_test)[:, 1]
        
        # Calculate metrics
        train_acc = accuracy_score(y_train, train_preds)
        train_prec = precision_score(y_train, train_preds)
        train_rec = recall_score(y_train, train_preds)
        train_f1 = f1_score(y_train, train_preds)
        train_auc = roc_auc_score(y_train, train_probs)
        
        test_acc = accuracy_score(y_test, test_preds)
        test_prec = precision_score(y_test, test_preds)
        test_rec = recall_score(y_test, test_preds)
        test_f1 = f1_score(y_test, test_preds)
        test_auc = roc_auc_score(y_test, test_probs)
        
        # Confusion matrix elements
        cm = confusion_matrix(y_test, test_preds)
        tn, fp, fn, tp = cm.ravel()
        
        # ROC curve
        fpr, tpr, thresholds = roc_curve(y_test, test_probs)
        
        # Classification report
        report_str = classification_report(
            y_test, test_preds,
            target_names=['Low Demand (0)', 'High Demand (1)'],
            digits=4
        )
        
        row = {
            'Model': name,
            'Train_Accuracy': train_acc,
            'Test_Accuracy': test_acc,
            'Train_Precision': train_prec,
            'Test_Precision': test_prec,
            'Train_Recall': train_rec,
            'Test_Recall': test_rec,
            'Train_F1': train_f1,
            'Test_F1': test_f1,
            'Train_ROC_AUC': train_auc,
            'Test_ROC_AUC': test_auc,
            'TN': int(tn),
            'FP': int(fp),
            'FN': int(fn),
            'TP': int(tp),
            'Overfit_Gap_Accuracy': train_acc - test_acc,
            'Overfit_Gap_F1': train_f1 - test_f1
        }
        metrics_rows.append(row)
        
        eval_dict[name] = {
            'train_preds': train_preds,
            'train_probs': train_probs,
            'test_preds': test_preds,
            'test_probs': test_probs,
            'confusion_matrix': cm,
            'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp,
            'fpr': fpr, 'tpr': tpr, 'thresholds': thresholds,
            'report': report_str,
            'metrics': row
        }
        
        print(f"\n[MODEL EVALUATION] {name} Performance:")
        print(f"  - Test Accuracy:  {test_acc:.4f} (Train: {train_acc:.4f})")
        print(f"  - Test Precision: {test_prec:.4f}")
        print(f"  - Test Recall:    {test_rec:.4f}")
        print(f"  - Test F1-Score:  {test_f1:.4f} (Train: {train_f1:.4f})")
        print(f"  - Test ROC-AUC:   {test_auc:.4f} (Train: {train_auc:.4f})")
        print(f"  - Confusion Matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}")
    
    metrics_df = pd.DataFrame(metrics_rows)
    os.makedirs("outputs", exist_ok=True)
    metrics_df.to_csv("outputs/model_metrics.csv", index=False)
    
    # Save classification reports text file
    with open("outputs/classification_reports.txt", "w") as f:
        f.write("=" * 60 + "\n")
        f.write("WEEK 4 BIKE SHARING ML: CLASSIFICATION REPORTS\n")
        f.write("=" * 60 + "\n\n")
        for name, data in eval_dict.items():
            f.write(f"MODEL: {name}\n")
            f.write("-" * 40 + "\n")
            f.write(data['report'] + "\n\n")
    
    return metrics_df, eval_dict


def extract_feature_importance(fitted_models):
    """
    Extracts feature importances for Decision Tree and coefficients for Logistic Regression.
    
    Returns:
    --------
    fi_df : pd.DataFrame
    """
    preprocessor = fitted_models['Decision Tree'].named_steps['preprocessor']
    feature_names = preprocessor.get_feature_names_out()
    
    # Clean feature names for clean reporting
    cleaned_feature_names = []
    for fn in feature_names:
        clean_name = fn.replace('num__', '').replace('cat__', '')
        cleaned_feature_names.append(clean_name)
    
    # Decision Tree importances
    dt_model = fitted_models['Decision Tree'].named_steps['classifier']
    dt_importances = dt_model.feature_importances_
    
    # Logistic Regression coefficients
    lr_model = fitted_models['Logistic Regression'].named_steps['classifier']
    lr_coefs = lr_model.coef_[0]
    
    fi_df = pd.DataFrame({
        'Feature_Raw': feature_names,
        'Feature': cleaned_feature_names,
        'DT_Importance': dt_importances,
        'LR_Coefficient': lr_coefs,
        'LR_Abs_Coefficient': np.abs(lr_coefs)
    }).sort_values(by='DT_Importance', ascending=False).reset_index(drop=True)
    
    fi_df.to_csv("outputs/feature_importance.csv", index=False)
    print("\n[MODEL EVALUATION] Feature Importances extracted and saved to outputs/feature_importance.csv")
    print(fi_df[['Feature', 'DT_Importance', 'LR_Coefficient']].head(10))
    
    return fi_df


def perform_error_analysis(test_df, eval_dict):
    """
    Conducts detailed error analysis on False Positives and False Negatives
    for both models, identifying patterns across season, weather, and temperature.
    
    Returns:
    --------
    error_analysis_df : pd.DataFrame
    error_summary : dict
    """
    error_records = []
    error_summary = {}
    
    for name, data in eval_dict.items():
        preds = data['test_preds']
        probs = data['test_probs']
        
        test_analysis_df = test_df.copy().reset_index(drop=True)
        test_analysis_df['Predicted'] = preds
        test_analysis_df['Probability'] = probs
        test_analysis_df['Model'] = name
        
        # Categorize prediction outcome
        conditions = [
            (test_analysis_df['high_demand'] == 1) & (test_analysis_df['Predicted'] == 1),
            (test_analysis_df['high_demand'] == 0) & (test_analysis_df['Predicted'] == 0),
            (test_analysis_df['high_demand'] == 0) & (test_analysis_df['Predicted'] == 1),
            (test_analysis_df['high_demand'] == 1) & (test_analysis_df['Predicted'] == 0)
        ]
        choices = ['True Positive (TP)', 'True Negative (TN)', 'False Positive (FP)', 'False Negative (FN)']
        test_analysis_df['Error_Type'] = np.select(conditions, choices, default='Unknown')
        
        # Filter to misclassifications
        errors_df = test_analysis_df[test_analysis_df['Error_Type'].isin(['False Positive (FP)', 'False Negative (FN)'])].copy()
        
        total_test = len(test_analysis_df)
        fp_count = int(data['fp'])
        fn_count = int(data['fn'])
        total_errors = fp_count + fn_count
        error_rate = total_errors / total_test
        
        error_summary[name] = {
            'total_test': total_test,
            'total_errors': total_errors,
            'error_rate': error_rate,
            'fp_count': fp_count,
            'fp_pct_of_test': fp_count / total_test * 100,
            'fn_count': fn_count,
            'fn_pct_of_test': fn_count / total_test * 100,
            'fp_pct_of_errors': (fp_count / total_errors * 100) if total_errors > 0 else 0,
            'fn_pct_of_errors': (fn_count / total_errors * 100) if total_errors > 0 else 0
        }
        
        error_records.append(errors_df)
        
        print(f"\n[ERROR ANALYSIS] {name}:")
        print(f"  - Total Misclassifications: {total_errors} / {total_test} ({error_rate * 100:.2f}%)")
        print(f"  - False Positives (Type I):  {fp_count} ({error_summary[name]['fp_pct_of_test']:.2f}% of test set)")
        print(f"  - False Negatives (Type II): {fn_count} ({error_summary[name]['fn_pct_of_test']:.2f}% of test set)")
    
    combined_errors_df = pd.concat(error_records, ignore_index=True)
    combined_errors_df.to_csv("outputs/error_analysis.csv", index=False)
    print("\n[ERROR ANALYSIS] Detailed error analysis saved to outputs/error_analysis.csv")
    
    return combined_errors_df, error_summary


def write_model_summary(metrics_df, cv_summary_df, fi_df, error_summary, threshold):
    """
    Generates a structured text summary of model findings, metrics, and comparisons.
    """
    with open("outputs/model_summary.txt", "w") as f:
        f.write("=" * 70 + "\n")
        f.write("WEEK 4 BIKE SHARING MACHINE LEARNING MODEL SUMMARY\n")
        f.write("=" * 70 + "\n\n")
        
        f.write(f"1. PROBLEM FORMULATION & DATASET\n")
        f.write(f"   - Target Variable: high_demand (1 = High Demand, 0 = Low Demand)\n")
        f.write(f"   - Training Threshold (Median): {threshold:.2f} total daily rides\n")
        f.write(f"   - Train/Test Split: 80% Train (584 days), 20% Test (147 days)\n")
        f.write(f"   - Random Seed: 42\n\n")
        
        f.write(f"2. 5-FOLD STRATIFIED CROSS-VALIDATION RESULTS (TRAINING DATA)\n")
        f.write("-" * 70 + "\n")
        f.write(cv_summary_df.to_string(index=False) + "\n\n")
        
        f.write(f"3. TEST SET PERFORMANCE COMPARISON\n")
        f.write("-" * 70 + "\n")
        f.write(metrics_df[['Model', 'Test_Accuracy', 'Test_Precision', 'Test_Recall', 'Test_F1', 'Test_ROC_AUC', 'TN', 'FP', 'FN', 'TP']].to_string(index=False) + "\n\n")
        
        f.write(f"4. OVERFITTING / UNDERFITTING DIAGNOSTICS\n")
        f.write("-" * 70 + "\n")
        f.write(metrics_df[['Model', 'Train_Accuracy', 'Test_Accuracy', 'Overfit_Gap_Accuracy', 'Train_F1', 'Test_F1', 'Overfit_Gap_F1']].to_string(index=False) + "\n\n")
        
        f.write(f"5. TOP 8 PREDICTIVE FEATURES (DECISION TREE)\n")
        f.write("-" * 70 + "\n")
        f.write(fi_df[['Feature', 'DT_Importance', 'LR_Coefficient']].head(8).to_string(index=False) + "\n\n")
        
        f.write(f"6. ERROR BREAKDOWN\n")
        f.write("-" * 70 + "\n")
        for m, err in error_summary.items():
            f.write(f"   - {m}: Total Errors = {err['total_errors']}/{err['total_test']} ({err['error_rate']*100:.2f}%)\n")
            f.write(f"     * False Positives: {err['fp_count']} ({err['fp_pct_of_errors']:.1f}% of errors)\n")
            f.write(f"     * False Negatives: {err['fn_count']} ({err['fn_pct_of_errors']:.1f}% of errors)\n")
        
        f.write("\n" + "=" * 70 + "\n")
    
    print("[MODEL EVALUATION] Complete summary written to outputs/model_summary.txt")


def run_full_evaluation_pipeline():
    """
    Executes complete end-to-end training and evaluation pipeline.
    """
    training_data = run_training_pipeline()
    
    fitted_models = training_data['fitted_models']
    X_train = training_data['X_train']
    y_train = training_data['y_train']
    X_test = training_data['X_test']
    y_test = training_data['y_test']
    test_df = training_data['test_df']
    threshold = training_data['threshold']
    cv_summary_df = training_data['cv_summary_df']
    
    metrics_df, eval_dict = evaluate_models(fitted_models, X_train, y_train, X_test, y_test)
    fi_df = extract_feature_importance(fitted_models)
    errors_df, error_summary = perform_error_analysis(test_df, eval_dict)
    
    write_model_summary(metrics_df, cv_summary_df, fi_df, error_summary, threshold)
    
    return {
        'training_data': training_data,
        'metrics_df': metrics_df,
        'eval_dict': eval_dict,
        'fi_df': fi_df,
        'errors_df': errors_df,
        'error_summary': error_summary
    }


if __name__ == "__main__":
    results = run_full_evaluation_pipeline()
    print("\n[MODEL EVALUATION] Evaluation pipeline completed successfully.")
