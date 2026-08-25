"""
visualization.py
================
Module for generating publication-grade machine learning visualizations
for Week 4 Bike Sharing Model Development and Evaluation.

Author: Data Science & Machine Learning Team
Week: 4 - Machine Learning Model Development & Evaluation
"""

import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd

from src.model_evaluation import run_full_evaluation_pipeline

# Styling settings
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.sans-serif'] = 'Arial'
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.titleweight'] = 'bold'
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['axes.labelweight'] = 'bold'
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10

# Corporate Color Palette
NAVY = "#1B365D"
TEAL = "#008080"
CORAL = "#E2583E"
SLATE = "#5C768D"
AMBER = "#D9822B"
GREEN = "#2E7D32"
LIGHT_BG = "#F8F9FA"


def plot_class_distribution(daily_df, train_df, test_df, threshold, save_dir="visualizations"):
    """
    1. Class Distribution Plot
    Visualizes target variable distribution across overall, train, and test splits.
    """
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    
    datasets = [
        ('Overall Dataset (N=731)', daily_df),
        ('Training Set (80%, N=584)', train_df),
        ('Testing Set (20%, N=147)', test_df)
    ]
    
    colors = [SLATE, TEAL]
    labels = ['Low Demand (0)', 'High Demand (1)']
    
    for ax, (title, df) in zip(axes, datasets):
        counts = df['high_demand'].value_counts().sort_index()
        total = len(df)
        pcts = [c / total * 100 for c in counts]
        
        bars = ax.bar(['Low Demand (0)', 'High Demand (1)'], counts, color=colors, width=0.55, edgecolor='black', linewidth=1)
        ax.set_title(title, pad=12)
        ax.set_ylabel('Number of Days')
        ax.set_ylim(0, max(counts) * 1.25)
        
        for bar, count, pct in zip(bars, counts, pcts):
            yval = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width()/2,
                yval + max(counts)*0.03,
                f"{count} days\n({pct:.1f}%)",
                ha='center', va='bottom', fontsize=10, fontweight='bold'
            )
            
    fig.suptitle(
        f"Figure 1: Target Variable (high_demand) Class Distribution Across Splits\n(High Demand Threshold: {threshold:.0f} Total Daily Rides)",
        fontsize=15, fontweight='bold', y=1.05
    )
    plt.tight_layout()
    os.makedirs(save_dir, exist_ok=True)
    fig_path = os.path.join(save_dir, "class_distribution.png")
    plt.savefig(fig_path, bbox_inches='tight')
    plt.close()
    print(f"[VISUALIZATION] Saved: {fig_path}")


def plot_confusion_matrices(eval_dict, save_dir="visualizations"):
    """
    2 & 3. Confusion Matrix Plots for Logistic Regression and Decision Tree
    """
    for model_name, filename, color_map in [
        ('Logistic Regression', 'logistic_confusion_matrix.png', 'Blues'),
        ('Decision Tree', 'decision_tree_confusion_matrix.png', 'Greens')
    ]:
        data = eval_dict[model_name]
        cm = data['confusion_matrix']
        tn, fp, fn, tp = data['tn'], data['fp'], data['fn'], data['tp']
        total = tn + fp + fn + tp
        
        fig, ax = plt.subplots(figsize=(7, 6))
        
        # Annotations text
        annot = np.array([
            [f"True Negative (TN)\n{tn} ({tn/total*100:.1f}%)", f"False Positive (FP)\n{fp} ({fp/total*100:.1f}%)"],
            [f"False Negative (FN)\n{fn} ({fn/total*100:.1f}%)", f"True Positive (TP)\n{tp} ({tp/total*100:.1f}%)"]
        ])
        
        sns.heatmap(
            cm, annot=annot, fmt='', cmap=color_map, cbar=False,
            xticklabels=['Predicted Low (0)', 'Predicted High (1)'],
            yticklabels=['Actual Low (0)', 'Actual High (1)'],
            annot_kws={'fontsize': 11, 'fontweight': 'bold'},
            linewidths=2, linecolor='white', ax=ax
        )
        
        acc = (tp + tn) / total
        err = (fp + fn) / total
        ax.set_title(
            f"{model_name} Test Confusion Matrix\nAccuracy: {acc*100:.2f}% | Error Rate: {err*100:.2f}% (N=147)",
            pad=15
        )
        ax.set_xlabel('Predicted Label', labelpad=10)
        ax.set_ylabel('Actual True Label', labelpad=10)
        
        plt.tight_layout()
        os.makedirs(save_dir, exist_ok=True)
        fig_path = os.path.join(save_dir, filename)
        plt.savefig(fig_path, bbox_inches='tight')
        plt.close()
        print(f"[VISUALIZATION] Saved: {fig_path}")


def plot_roc_curve_comparison(eval_dict, save_dir="visualizations"):
    """
    4. ROC Curve Comparison Plot
    """
    fig, ax = plt.subplots(figsize=(8, 6.5))
    
    lr_data = eval_dict['Logistic Regression']
    dt_data = eval_dict['Decision Tree']
    
    lr_auc = lr_data['metrics']['Test_ROC_AUC']
    dt_auc = dt_data['metrics']['Test_ROC_AUC']
    
    # Plot curves
    ax.plot(
        lr_data['fpr'], lr_data['tpr'],
        color=NAVY, lw=2.5,
        label=f"Logistic Regression (AUC = {lr_auc:.4f})"
    )
    ax.plot(
        dt_data['fpr'], dt_data['tpr'],
        color=GREEN, lw=2.5, linestyle='-',
        label=f"Decision Tree (AUC = {dt_auc:.4f})"
    )
    
    # Baseline diagonal
    ax.plot([0, 1], [0, 1], color='gray', lw=1.5, linestyle='--', label='Random Chance Baseline (AUC = 0.5000)')
    
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])
    ax.set_xlabel('False Positive Rate (1 - Specificity)', labelpad=10)
    ax.set_ylabel('True Positive Rate (Sensitivity / Recall)', labelpad=10)
    ax.set_title('Figure 4: Receiver Operating Characteristic (ROC) Curve Comparison\nTest Set Evaluation (N=147)', pad=15)
    ax.legend(loc='lower right', frameon=True, facecolor=LIGHT_BG, edgecolor='none', fontsize=10)
    
    # Highlight high sensitivity zone
    ax.fill_between(dt_data['fpr'], dt_data['tpr'], alpha=0.08, color=GREEN)
    ax.fill_between(lr_data['fpr'], lr_data['tpr'], alpha=0.05, color=NAVY)
    
    plt.tight_layout()
    os.makedirs(save_dir, exist_ok=True)
    fig_path = os.path.join(save_dir, "roc_curve_comparison.png")
    plt.savefig(fig_path, bbox_inches='tight')
    plt.close()
    print(f"[VISUALIZATION] Saved: {fig_path}")


def plot_model_performance_comparison(metrics_df, cv_summary_df, save_dir="visualizations"):
    """
    5. Model Performance Comparison Bar Chart
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
    
    lr_row = metrics_df[metrics_df['Model'] == 'Logistic Regression'].iloc[0]
    dt_row = metrics_df[metrics_df['Model'] == 'Decision Tree'].iloc[0]
    
    lr_vals = [
        lr_row['Test_Accuracy'] * 100,
        lr_row['Test_Precision'] * 100,
        lr_row['Test_Recall'] * 100,
        lr_row['Test_F1'] * 100,
        lr_row['Test_ROC_AUC'] * 100
    ]
    
    dt_vals = [
        dt_row['Test_Accuracy'] * 100,
        dt_row['Test_Precision'] * 100,
        dt_row['Test_Recall'] * 100,
        dt_row['Test_F1'] * 100,
        dt_row['Test_ROC_AUC'] * 100
    ]
    
    x = np.arange(len(metrics))
    width = 0.35
    
    rects1 = ax.bar(x - width/2, lr_vals, width, label='Logistic Regression', color=NAVY, edgecolor='black', linewidth=0.8)
    rects2 = ax.bar(x + width/2, dt_vals, width, label='Decision Tree', color=TEAL, edgecolor='black', linewidth=0.8)
    
    ax.set_ylabel('Score (%)')
    ax.set_title('Figure 5: Test Set Performance Comparison Across Evaluation Metrics', pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylim(70, 105)
    ax.legend(loc='lower right', frameon=True, facecolor=LIGHT_BG)
    
    # Add values on top of bars
    for rect in rects1:
        h = rect.get_height()
        ax.annotate(f'{h:.2f}%',
                    xy=(rect.get_x() + rect.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=9, fontweight='bold')
        
    for rect in rects2:
        h = rect.get_height()
        ax.annotate(f'{h:.2f}%',
                    xy=(rect.get_x() + rect.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=9, fontweight='bold')
        
    plt.tight_layout()
    os.makedirs(save_dir, exist_ok=True)
    fig_path = os.path.join(save_dir, "model_performance_comparison.png")
    plt.savefig(fig_path, bbox_inches='tight')
    plt.close()
    print(f"[VISUALIZATION] Saved: {fig_path}")


def plot_feature_importance(fi_df, save_dir="visualizations"):
    """
    6. Feature Importance Horizontal Bar Plot
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
    
    # Decision Tree Importances (Top 10)
    top_dt = fi_df[fi_df['DT_Importance'] > 0.001].sort_values(by='DT_Importance', ascending=True)
    if len(top_dt) > 10:
        top_dt = top_dt.tail(10)
        
    ax1.barh(top_dt['Feature'], top_dt['DT_Importance'], color=TEAL, edgecolor='black', linewidth=0.8)
    ax1.set_title('Decision Tree: Gini Feature Importance', pad=12)
    ax1.set_xlabel('Relative Importance')
    for i, (v, name) in enumerate(zip(top_dt['DT_Importance'], top_dt['Feature'])):
        ax1.text(v + 0.01, i, f"{v:.3f} ({v*100:.1f}%)", va='center', fontsize=9, fontweight='bold')
    ax1.set_xlim(0, max(top_dt['DT_Importance']) * 1.25)
    
    # Logistic Regression Top Coefficients (Top 10 by absolute magnitude)
    top_lr = fi_df.sort_values(by='LR_Abs_Coefficient', ascending=True).tail(10)
    lr_colors = [GREEN if c > 0 else CORAL for c in top_lr['LR_Coefficient']]
    ax2.barh(top_lr['Feature'], top_lr['LR_Coefficient'], color=lr_colors, edgecolor='black', linewidth=0.8)
    ax2.set_title('Logistic Regression: Model Coefficients (Log-Odds Impact)', pad=12)
    ax2.set_xlabel('Coefficient Value (Positive = High Demand, Negative = Low Demand)')
    ax2.axvline(0, color='black', linestyle='--', alpha=0.7)
    
    for i, v in enumerate(top_lr['LR_Coefficient']):
        offset = 0.05 if v >= 0 else -0.05
        ha = 'left' if v >= 0 else 'right'
        ax2.text(v + offset, i, f"{v:+.2f}", va='center', ha=ha, fontsize=9, fontweight='bold')
        
    fig.suptitle('Figure 6: Model Interpretation and Predictive Feature Importance', fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout()
    os.makedirs(save_dir, exist_ok=True)
    fig_path = os.path.join(save_dir, "feature_importance.png")
    plt.savefig(fig_path, bbox_inches='tight')
    plt.close()
    print(f"[VISUALIZATION] Saved: {fig_path}")


def plot_training_testing_comparison(metrics_df, save_dir="visualizations"):
    """
    7. Training vs Testing Comparison (Overfitting/Underfitting Diagnostic)
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    
    models = ['Logistic Regression', 'Decision Tree']
    metrics = ['Accuracy', 'F1-Score', 'ROC-AUC']
    
    for ax, model_name in zip(axes, models):
        row = metrics_df[metrics_df['Model'] == model_name].iloc[0]
        
        train_vals = [row['Train_Accuracy'] * 100, row['Train_F1'] * 100, row['Train_ROC_AUC'] * 100]
        test_vals = [row['Test_Accuracy'] * 100, row['Test_F1'] * 100, row['Test_ROC_AUC'] * 100]
        
        x = np.arange(len(metrics))
        width = 0.35
        
        r1 = ax.bar(x - width/2, train_vals, width, label='Training Set (N=584)', color=SLATE, edgecolor='black', linewidth=0.8)
        r2 = ax.bar(x + width/2, test_vals, width, label='Testing Set (N=147)', color=AMBER, edgecolor='black', linewidth=0.8)
        
        ax.set_title(f"{model_name}: Generalization Diagnostics", pad=12)
        ax.set_ylabel('Score (%)')
        ax.set_xticks(x)
        ax.set_xticklabels(metrics)
        ax.set_ylim(70, 105)
        ax.legend(loc='lower right', frameon=True, facecolor=LIGHT_BG)
        
        for r in r1:
            h = r.get_height()
            ax.annotate(f'{h:.1f}%', xy=(r.get_x() + r.get_width()/2, h), xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=8, fontweight='bold')
        for r in r2:
            h = r.get_height()
            ax.annotate(f'{h:.1f}%', xy=(r.get_x() + r.get_width()/2, h), xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=8, fontweight='bold')
            
    fig.suptitle('Figure 7: Training vs. Testing Performance Comparison (Overfitting Analysis)', fontsize=15, fontweight='bold', y=1.03)
    plt.tight_layout()
    os.makedirs(save_dir, exist_ok=True)
    fig_path = os.path.join(save_dir, "training_testing_comparison.png")
    plt.savefig(fig_path, bbox_inches='tight')
    plt.close()
    print(f"[VISUALIZATION] Saved: {fig_path}")


def plot_error_analysis(errors_df, error_summary, save_dir="visualizations"):
    """
    8. Error Analysis Plot
    Analyzes False Positives and False Negatives across seasons and weather conditions.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    
    # Subplot 1: Error Breakdown by Type across models
    models = list(error_summary.keys())
    fps = [error_summary[m]['fp_count'] for m in models]
    fns = [error_summary[m]['fn_count'] for m in models]
    
    x = np.arange(len(models))
    width = 0.35
    
    axes[0].bar(x - width/2, fps, width, label='False Positives (Predicted High, Actual Low)', color=CORAL, edgecolor='black', linewidth=0.8)
    axes[0].bar(x + width/2, fns, width, label='False Negatives (Predicted Low, Actual High)', color=AMBER, edgecolor='black', linewidth=0.8)
    axes[0].set_title('Misclassification Counts by Error Type', pad=12)
    axes[0].set_ylabel('Number of Misclassified Days')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(models)
    axes[0].set_ylim(0, max(max(fps), max(fns)) * 1.4)
    axes[0].legend(loc='upper right', frameon=True, facecolor=LIGHT_BG, fontsize=9)
    
    for i, (fp_val, fn_val) in enumerate(zip(fps, fns)):
        axes[0].text(i - width/2, fp_val + 0.3, f"{fp_val} days", ha='center', va='bottom', fontsize=9, fontweight='bold')
        axes[0].text(i + width/2, fn_val + 0.3, f"{fn_val} days", ha='center', va='bottom', fontsize=9, fontweight='bold')
        
    # Subplot 2: Errors by Season (Decision Tree Errors as baseline representative)
    dt_errors = errors_df[errors_df['Model'] == 'Decision Tree']
    season_names = {1: 'Spring', 2: 'Summer', 3: 'Fall', 4: 'Winter'}
    dt_errors = dt_errors.copy()
    dt_errors['season_name'] = dt_errors['season'].map(season_names)
    
    season_counts = dt_errors['season_name'].value_counts()
    for s in ['Spring', 'Summer', 'Fall', 'Winter']:
        if s not in season_counts:
            season_counts[s] = 0
    season_counts = season_counts[['Spring', 'Summer', 'Fall', 'Winter']]
    
    axes[1].bar(season_counts.index, season_counts.values, color=SLATE, width=0.55, edgecolor='black', linewidth=0.8)
    axes[1].set_title('Decision Tree Misclassifications by Season', pad=12)
    axes[1].set_ylabel('Number of Misclassified Days')
    axes[1].set_ylim(0, max(season_counts.values) * 1.4 if max(season_counts.values) > 0 else 5)
    
    for i, (s_name, count) in enumerate(season_counts.items()):
        axes[1].text(i, count + 0.2, f"{count} errors", ha='center', va='bottom', fontsize=9, fontweight='bold')
        
    fig.suptitle('Figure 8: Error Analysis - False Positive and False Negative Characteristics', fontsize=15, fontweight='bold', y=1.03)
    plt.tight_layout()
    os.makedirs(save_dir, exist_ok=True)
    fig_path = os.path.join(save_dir, "error_analysis.png")
    plt.savefig(fig_path, bbox_inches='tight')
    plt.close()
    print(f"[VISUALIZATION] Saved: {fig_path}")


def generate_all_visualizations(save_dir="visualizations"):
    """
    Generates all 8 project visualizations.
    """
    print("\n" + "=" * 60)
    print("GENERATING ALL PUBLICATION-QUALITY VISUALIZATIONS")
    print("=" * 60)
    
    eval_results = run_full_evaluation_pipeline()
    
    t_data = eval_results['training_data']
    daily_df = t_data['daily_df']
    train_df = t_data['train_df']
    test_df = t_data['test_df']
    threshold = t_data['threshold']
    
    metrics_df = eval_results['metrics_df']
    cv_summary_df = t_data['cv_summary_df']
    eval_dict = eval_results['eval_dict']
    fi_df = eval_results['fi_df']
    errors_df = eval_results['errors_df']
    error_summary = eval_results['error_summary']
    
    # 1. Class distribution
    plot_class_distribution(daily_df, train_df, test_df, threshold, save_dir=save_dir)
    
    # 2 & 3. Confusion matrices
    plot_confusion_matrices(eval_dict, save_dir=save_dir)
    
    # 4. ROC curve comparison
    plot_roc_curve_comparison(eval_dict, save_dir=save_dir)
    
    # 5. Model performance comparison
    plot_model_performance_comparison(metrics_df, cv_summary_df, save_dir=save_dir)
    
    # 6. Feature importance
    plot_feature_importance(fi_df, save_dir=save_dir)
    
    # 7. Training vs testing comparison
    plot_training_testing_comparison(metrics_df, save_dir=save_dir)
    
    # 8. Error analysis
    plot_error_analysis(errors_df, error_summary, save_dir=save_dir)
    
    print("\n[VISUALIZATION] All 8 visualizations generated successfully in", save_dir)


if __name__ == "__main__":
    generate_all_visualizations()
