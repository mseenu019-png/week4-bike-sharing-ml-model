"""
model_training.py
=================
Module for defining ML pipelines, performing 5-Fold Stratified Cross-Validation,
and fitting Logistic Regression and Decision Tree models.

Author: Data Science & Machine Learning Team
Week: 4 - Machine Learning Model Development & Evaluation
"""

import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate

from src.data_preparation import prepare_ml_data, get_feature_sets


def build_preprocessor(numerical_cols, categorical_cols):
    """
    Constructs a Scikit-Learn ColumnTransformer for numerical scaling
    and categorical one-hot encoding.
    """
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numerical_cols),
            ('cat', OneHotEncoder(drop='first', handle_unknown='ignore', sparse_output=False), categorical_cols)
        ],
        remainder='drop'
    )
    return preprocessor


def build_pipelines(numerical_cols, categorical_cols, random_state=42):
    """
    Builds the Logistic Regression and Decision Tree pipelines.
    
    Parameters:
    -----------
    numerical_cols : list
    categorical_cols : list
    random_state : int
    
    Returns:
    --------
    dict of Pipeline objects
    """
    preprocessor = build_preprocessor(numerical_cols, categorical_cols)
    
    # Model 1: Logistic Regression Classifier
    lr_pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', LogisticRegression(
            random_state=random_state,
            max_iter=1000,
            C=1.0,
            solver='lbfgs'
        ))
    ])
    
    # Model 2: Decision Tree Classifier (Regularized to prevent overfitting)
    dt_pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', DecisionTreeClassifier(
            random_state=random_state,
            max_depth=4,
            min_samples_split=10,
            min_samples_leaf=5,
            criterion='gini'
        ))
    ])
    
    return {
        'Logistic Regression': lr_pipeline,
        'Decision Tree': dt_pipeline
    }


def perform_cross_validation(pipelines, X_train, y_train, n_splits=5, random_state=42):
    """
    Performs 5-Fold Stratified Cross-Validation on the training dataset.
    Calculates Accuracy, Precision, Recall, F1, and ROC-AUC for each fold.
    
    Returns:
    --------
    cv_summary_df : pd.DataFrame
    cv_raw_dict : dict
    """
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    scoring = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
    
    cv_results = {}
    summary_rows = []
    
    for model_name, pipeline in pipelines.items():
        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            return_train_score=True
        )
        cv_results[model_name] = scores
        
        row = {
            'Model': model_name,
            'CV_Accuracy_Mean': scores['test_accuracy'].mean(),
            'CV_Accuracy_Std': scores['test_accuracy'].std(),
            'CV_Precision_Mean': scores['test_precision'].mean(),
            'CV_Precision_Std': scores['test_precision'].std(),
            'CV_Recall_Mean': scores['test_recall'].mean(),
            'CV_Recall_Std': scores['test_recall'].std(),
            'CV_F1_Mean': scores['test_f1'].mean(),
            'CV_F1_Std': scores['test_f1'].std(),
            'CV_ROC_AUC_Mean': scores['test_roc_auc'].mean(),
            'CV_ROC_AUC_Std': scores['test_roc_auc'].std(),
            'Train_Accuracy_Mean': scores['train_accuracy'].mean(),
            'Train_F1_Mean': scores['train_f1'].mean(),
            'Train_ROC_AUC_Mean': scores['train_roc_auc'].mean()
        }
        summary_rows.append(row)
        
        print(f"\n[MODEL TRAINING] {model_name} 5-Fold Cross-Validation:")
        print(f"  - Accuracy:  {row['CV_Accuracy_Mean']:.4f} (+/- {row['CV_Accuracy_Std']:.4f})")
        print(f"  - Precision: {row['CV_Precision_Mean']:.4f} (+/- {row['CV_Precision_Std']:.4f})")
        print(f"  - Recall:    {row['CV_Recall_Mean']:.4f} (+/- {row['CV_Recall_Std']:.4f})")
        print(f"  - F1-Score:  {row['CV_F1_Mean']:.4f} (+/- {row['CV_F1_Std']:.4f})")
        print(f"  - ROC-AUC:   {row['CV_ROC_AUC_Mean']:.4f} (+/- {row['CV_ROC_AUC_Std']:.4f})")
    
    cv_summary_df = pd.DataFrame(summary_rows)
    os.makedirs("outputs", exist_ok=True)
    cv_summary_df.to_csv("outputs/cross_validation_results.csv", index=False)
    print(f"\n[MODEL TRAINING] Cross-validation results saved to outputs/cross_validation_results.csv")
    
    return cv_summary_df, cv_results


def train_and_fit_models(pipelines, X_train, y_train):
    """
    Fits final model pipelines on full training set.
    
    Returns:
    --------
    dict of fitted Pipeline objects
    """
    fitted_models = {}
    for name, pipe in pipelines.items():
        print(f"[MODEL TRAINING] Fitting {name} on {len(X_train)} training observations...")
        pipe.fit(X_train, y_train)
        fitted_models[name] = pipe
    return fitted_models


def run_training_pipeline(raw_path="data/raw/hour.csv"):
    """
    Complete model training pipeline execution.
    """
    train_df, test_df, daily_df, threshold = prepare_ml_data(raw_path=raw_path)
    num_cols, cat_cols, excl_cols = get_feature_sets()
    
    feature_cols = cat_cols + num_cols
    X_train = train_df[feature_cols]
    y_train = train_df['high_demand']
    X_test = test_df[feature_cols]
    y_test = test_df['high_demand']
    
    pipelines = build_pipelines(num_cols, cat_cols)
    cv_summary_df, cv_raw_dict = perform_cross_validation(pipelines, X_train, y_train)
    fitted_models = train_and_fit_models(pipelines, X_train, y_train)
    
    return {
        'fitted_models': fitted_models,
        'cv_summary_df': cv_summary_df,
        'cv_raw_dict': cv_raw_dict,
        'train_df': train_df,
        'test_df': test_df,
        'daily_df': daily_df,
        'threshold': threshold,
        'X_train': X_train,
        'y_train': y_train,
        'X_test': X_test,
        'y_test': y_test,
        'num_cols': num_cols,
        'cat_cols': cat_cols,
        'feature_cols': feature_cols
    }


if __name__ == "__main__":
    results = run_training_pipeline()
    print("[MODEL TRAINING] Training pipeline completed successfully.")
