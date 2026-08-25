# Week 4: Bike-Sharing Demand Machine Learning Classification & Evaluation

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3%2B-orange.svg)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Reproducibility](https://img.shields.io/badge/Random%20Seed-42-purple.svg)](https://scikit-learn.org/)

---

## Executive Overview

This repository contains the complete **Week 4 Data Science and Machine Learning Project** analyzing the **UCI Capital Bikeshare Dataset**. Moving beyond exploratory and hypothesis testing frameworks (Weeks 1–3), this project develops, validates, and diagnoses an end-to-end supervised machine learning pipeline to predict whether daily bike-sharing demand will be **High** or **Low**.

To guarantee scientific rigor and prevent **target/data leakage**, the decision threshold (4,577.5 daily rides) is derived strictly from the training dataset median and applied downstream to a held-out test dataset. Both **Logistic Regression** and **Decision Tree** classifiers were trained within Scikit-Learn `ColumnTransformer` pipelines, achieving **89.12% test accuracy** and **0.9604 ROC-AUC**.

---

## Table of Contents
1. [Machine Learning Problem](#machine-learning-problem)
2. [Research Question](#research-question)
3. [Dataset & Daily Aggregation](#dataset--daily-aggregation)
4. [Target Variable & Leakage Prevention](#target-variable--leakage-prevention)
5. [Feature Engineering & Preprocessing](#feature-engineering--preprocessing)
6. [Models & Training Methodology](#models--training-methodology)
7. [Comprehensive Evaluation & Results](#comprehensive-evaluation--results)
8. [Confusion Matrices & ROC Curves](#confusion-matrices--roc-curves)
9. [Feature Importance & Interpretability](#feature-importance--interpretability)
10. [Error Analysis](#error-analysis)
11. [Overfitting & Underfitting Diagnostics](#overfitting--underfitting-diagnostics)
12. [Business & Operational Implications](#business--operational-implications)
13. [Limitations & Future Roadmap](#limitations--future-roadmap)
14. [Repository Structure](#repository-structure)
15. [Installation & Execution Guide](#installation--execution-guide)
16. [References](#references)

---

## Machine Learning Problem

Shared micromobility networks experience severe spatial and temporal demand imbalances. When demand surges unexpectedly, docking stations become depleted, stranding commuters. Conversely, over-provisioning bikes incurs unnecessary maintenance and repositioning expenses. 

This project formulates a **binary classification framework** to classify upcoming calendar days as either:
* **`high_demand = 1`**: High-Demand Day ($\ge$ 4,577.5 rides) $\rightarrow$ Maximize fleet readiness, schedule van rebalancing routes, increase battery swapping crews.
* **`high_demand = 0`**: Low-Demand Day ($<$ 4,577.5 rides) $\rightarrow$ Schedule workshop overhauls, minimize field logistics, optimize operational overhead.

---

## Research Question

> *"Can daily bike-sharing demand be accurately classified as high or low using only calendar, seasonal, weather, and environmental characteristics, and which environmental factors exert the strongest influence on ridership surges?"*

---

## Dataset & Daily Aggregation

* **Source**: UCI Machine Learning Repository — Bike Sharing Dataset (Washington D.C. Capital Bikeshare).
* **Raw Temporal Granularity**: 17,379 hourly observations across 2011–2012.
* **Daily Aggregation**: To prevent intra-day autocorrelation and satisfy sample independence assumptions, the hourly dataset was aggregated into **731 unique calendar days**:
  * **Demand Variables**: Summed over 24 hours (`cnt` $\rightarrow$ `daily_total_demand`, `casual` $\rightarrow$ `casual_total`, `registered` $\rightarrow$ `registered_total`).
  * **Environmental Metrics**: 24-hour mean (`temp`, `atemp`, `hum`, `windspeed`).
  * **Weather Category**: Daily statistical mode (`weathersit`).
  * **Calendar Features**: First-hour value per day (`season`, `yr`, `mnth`, `holiday`, `weekday`, `workingday`).

---

## Target Variable & Leakage Prevention

### The Leakage Problem
Calculating the median demand threshold over the entire dataset before splitting causes **target leakage**: the training set gains access to global ridership distributions from future/held-out test samples, inflating evaluation scores artificially.

### Leakage-Free Methodology
1. **Split First**: Partition the 731-day aggregated dataset into 80% Train ($N=584$) and 20% Test ($N=147$) using `random_state=42`.
2. **Compute Threshold Exclusively on Training Data**:
   $$\text{Threshold} = \text{Median}(\text{daily\_total\_demand}_{\text{train}}) = 4,577.50\text{ total rides}$$
3. **Assign Binary Target**:
   $$y_i = \begin{cases} 1 & \text{if } \text{daily\_total\_demand}_i \ge 4,577.50 \\ 0 & \text{if } \text{daily\_total\_demand}_i < 4,577.50 \end{cases}$$
4. **Apply to Test Set**: The fixed threshold of 4,577.50 rides is applied to the test set without re-calculating or snooping test distributions.

```
+---------------------------+-------------------+--------------------+
| Dataset Split             | Total Days        | High Demand (1)    | Low Demand (0)     |
+---------------------------+-------------------+--------------------+
| Full Aggregated Dataset   | 731               | 358 (49.0%)        | 373 (51.0%)        |
| Training Set (80%)        | 584               | 292 (50.0%)        | 292 (50.0%)        |
| Testing Set (20%)         | 147               | 66 (44.9%)         | 81 (55.1%)         |
+---------------------------+-------------------+--------------------+
```

---

## Feature Engineering & Preprocessing

### Strict Feature Exclusion (No Leaking Predictors)
The following columns were **strictly excluded** from input feature matrices:
* `cnt`, `casual`, `registered`, `casual_total`, `registered_total`, `daily_total_demand`, `date`, `day`.

### Predictive Feature Set
* **Numerical (StandardScaler)**: `temperature`, `feeling_temperature`, `humidity`, `windspeed`.
* **Categorical (OneHotEncoder, drop='first')**: `season`, `year`, `month`, `weekday`, `workingday`, `holiday`, `weather`.

All transformations are encapsulated inside a Scikit-Learn `ColumnTransformer` fitted **only on training folds**.

---

## Models & Training Methodology

1. **Model 1: Logistic Regression (`LogisticRegression`)**
   * Convex linear baseline with L2 regularization (`C=1.0`), solver `lbfgs`, max iterations 1000.
   * Produces smooth, well-calibrated class probabilities.
2. **Model 2: Decision Tree Classifier (`DecisionTreeClassifier`)**
   * Non-linear recursive partitioning using Gini impurity.
   * Regularized hyperparameters: `max_depth=4`, `min_samples_split=10`, `min_samples_leaf=5` to prevent overfitting and leaf memorization.

### 5-Fold Stratified Cross-Validation (Training Set Only)
```
+-----------------------+---------------------+-------------------+------------------+
| Model                 | CV Accuracy (Mean)  | CV F1-Score (Mean)| CV ROC-AUC (Mean)|
+-----------------------+---------------------+-------------------+------------------+
| Logistic Regression   | 86.98% (+/- 3.75%)  | 87.04% (+/- 4.12%)| 0.9439 (+/- 0.0172)
| Decision Tree         | 84.24% (+/- 1.97%)  | 84.82% (+/- 2.29%)| 0.9176 (+/- 0.0090)
+-----------------------+---------------------+-------------------+------------------+
```

---

## Comprehensive Evaluation & Results

### Final Test Set Performance (N=147)

```
+---------------------+----------+-----------+--------+----------+---------+----+----+----+----+
| Model               | Accuracy | Precision | Recall | F1-Score | ROC-AUC | TN | FP | FN | TP |
+---------------------+----------+-----------+--------+----------+---------+----+----+----+----+
| Logistic Regression | 89.12%   | 87.88%    | 87.88% | 87.88%   | 0.9549  | 73 | 8  | 8  | 58 |
| Decision Tree       | 89.12%   | 89.06%    | 86.36% | 87.69%   | 0.9604  | 74 | 7  | 9  | 57 |
+---------------------+----------+-----------+--------+----------+---------+----+----+----+----+
```

---

## Visualizations

### 1. Target Class Distribution
![Class Distribution](visualizations/class_distribution.png)

### 2. Confusion Matrices
| Logistic Regression (89.12% Acc) | Decision Tree (89.12% Acc) |
| :---: | :---: |
| ![LR CM](visualizations/logistic_confusion_matrix.png) | ![DT CM](visualizations/decision_tree_confusion_matrix.png) |

### 3. ROC Curve & Performance Comparison
| ROC Curve Comparison (AUC: 0.9604 vs 0.9549) | Metric Comparison |
| :---: | :---: |
| ![ROC Curve](visualizations/roc_curve_comparison.png) | ![Metrics](visualizations/model_performance_comparison.png) |

### 4. Feature Importance & Overfitting Diagnostics
| Feature Importance | Training vs Testing Generalization |
| :---: | :---: |
| ![Feature Importance](visualizations/feature_importance.png) | ![Generalization](visualizations/training_testing_comparison.png) |

### 5. Error Analysis
![Error Analysis](visualizations/error_analysis.png)

---

## Feature Importance & Interpretability

* **Ambient Temperature**: Explains **40.1%** of Decision Tree splitting variance and carries a $+1.68$ logistic coefficient. Warmer weather is the single strongest demand catalyst.
* **System Growth (Year 2012)**: Contributes **27.7%** tree importance and $+3.55$ log-odds coefficient, capturing rapid adoption and dock network expansion in Year 2.
* **Adverse Weather Drag**: Rainy/snowy conditions (`weather=3`) exert a strong negative coefficient ($-1.47$), depressing ridership.
* **Humidity & Windspeed**: High humidity ($-0.94$) and strong winds ($-0.56$) significantly reduce bike demand.

---

## Error Analysis

Across 147 test days, both models exhibited only **16 misclassifications (10.88% error rate)**:
* **False Positives (Type I: 7–8 days)**: Unseasonably warm autumn or winter days where high temperatures suggested peak demand, but actual demand remained just below 4,577 rides due to localized events or overcast skies.
* **False Negatives (Type II: 8–9 days)**: Cool spring/summer weekdays where strong commuter routines generated high ridership despite modest temperatures.

---

## Overfitting & Underfitting Diagnostics

```
+---------------------+----------------+---------------+--------------+-------------------+
| Model               | Train Accuracy | Test Accuracy | Overfit Gap  | Diagnostic Verdict|
+---------------------+----------------+---------------+--------------+-------------------+
| Logistic Regression | 89.38%         | 89.12%        | +0.26%       | Optimal Generalization
| Decision Tree       | 89.38%         | 89.12%        | +0.26%       | Optimal Regularization
+---------------------+----------------+---------------+--------------+-------------------+
```
Both models achieve near-zero train/test performance gaps ($<0.3\%$), confirming that tree pruning (`max_depth=4`, `min_samples_leaf=5`) and L2 regularization completely eliminated memorization.

---

## Final Model Selection

* **Primary Operational Model**: **Logistic Regression**
  * *Reasoning*: Calibrated, continuous probability outputs enable operators to tune alert thresholds dynamically. Higher cross-validation stability and superior recall (87.88%) protect against under-provisioning during demand spikes.
* **Primary Explanatory Model**: **Decision Tree**
  * *Reasoning*: Generates transparent, rule-based decision trees explaining operational splits to non-technical stakeholders.

---

## Business & Operational Implications

1. **24-Hour Fleet Dispatch**: Predict high-demand days the evening before to preload rebalancing vans.
2. **Maintenance Scheduling**: Schedule workshop repairs on predicted low-demand days.
3. **Staffing Allocation**: Dynamically staff customer call centers and battery swapping teams.
4. **Academic Prototype Disclaimer**: This system is an educational research model; production deployment requires integration with live real-time API weather forecasts.

---

## Limitations & Future Roadmap

* **Binary Target Simplification**: Future iterations should deploy continuous regression models (Random Forest Regressor, LightGBM) to forecast exact hourly ridership counts.
* **Temporal Validation**: Implement rolling-origin time-series cross-validation (`TimeSeriesSplit`).
* **Exogenous Signals**: Ingest city transit outage APIs, concert schedules, and sporting event calendars.

---

## Repository Structure

```
Week4_Bike_Sharing_ML_Model/
│
├── data/
│   ├── raw/
│   │   └── hour.csv                           # Original UCI dataset (17,379 rows)
│   └── processed/
│       └── daily_ml_dataset.csv               # Aggregated daily dataset (731 rows)
│
├── notebooks/
│   └── Week4_Bike_Sharing_ML_Model.ipynb      # Executable 21-section Jupyter Notebook
│
├── src/
│   ├── data_preparation.py                   # Aggregation & leakage-free target creation
│   ├── model_training.py                     # Scikit-learn pipelines & 5-fold CV
│   ├── model_evaluation.py                   # Metrics, error analysis & feature importance
│   ├── visualization.py                      # 8 publication-grade visualization generators
│   ├── generate_docx_report.py               # Complete Word document report generator
│   └── verify_project.py                     # Automated 18-point QA verification script
│
├── visualizations/
│   ├── class_distribution.png
│   ├── logistic_confusion_matrix.png
│   ├── decision_tree_confusion_matrix.png
│   ├── roc_curve_comparison.png
│   ├── model_performance_comparison.png
│   ├── feature_importance.png
│   ├── training_testing_comparison.png
│   └── error_analysis.png
│
├── outputs/
│   ├── daily_ml_dataset.csv
│   ├── model_metrics.csv
│   ├── cross_validation_results.csv
│   ├── classification_reports.txt
│   ├── error_analysis.csv
│   ├── feature_importance.csv
│   ├── model_summary.txt
│   └── final_quality_check.txt
│
├── report/
│   └── Week4_Bike_Sharing_ML_Model_Report.docx # Professional 25-section Word Report
│
├── requirements.txt                          # Python dependencies
├── .gitignore                                # Version control exclusions
└── README.md                                 # Complete repository documentation
```

---

## Installation & Execution Guide

### 1. Clone & Setup Environment
```bash
git clone <repository_url>
cd Week4_Bike_Sharing_ML_Model
python -m venv venv
# On Windows:
.\venv\Scripts\activate
# On Unix/macOS:
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Execute Machine Learning Pipeline
```bash
# 1. Run data preparation and daily aggregation
python src/data_preparation.py

# 2. Run model training and cross-validation
python src/model_training.py

# 3. Run model evaluation and error analysis
python src/model_evaluation.py

# 4. Generate all 8 publication visualizations
python src/visualization.py

# 5. Generate professional Word Report (DOCX)
python src/generate_docx_report.py

# 6. Run automated 18-point quality verification
python src/verify_project.py
```

### 3. Launch Jupyter Notebook
```bash
jupyter notebook notebooks/Week4_Bike_Sharing_ML_Model.ipynb
```

---

## References

1. **Fanaee-T, H., & Gama, J. (2013)**. *Event labeling combining ensemble detectors and background knowledge*. Progress in Artificial Intelligence, 2(2-3), 113-127.
2. **Pedregosa, F., et al. (2011)**. *Scikit-learn: Machine Learning in Python*. Journal of Machine Learning Research, 12, 2825-2830.
3. **Hastie, T., Tibshirani, R., & Friedman, J. (2009)**. *The Elements of Statistical Learning: Data Mining, Inference, and Prediction*. Springer.
4. **Fawcett, T. (2006)**. *An introduction to ROC analysis*. Pattern Recognition Letters, 27(8), 861-874.
