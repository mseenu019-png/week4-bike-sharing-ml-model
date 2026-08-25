"""
data_preparation.py
===================
Module for loading, aggregating, and preparing the UCI Bike Sharing Dataset
for Machine Learning binary classification.

Author: Data Science & Machine Learning Team
Week: 4 - Machine Learning Model Development & Evaluation
"""

import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def load_raw_hourly_data(raw_data_path="data/raw/hour.csv"):
    """
    Loads raw hourly bike sharing dataset from CSV.
    
    Parameters:
    -----------
    raw_data_path : str
        Path to hour.csv
        
    Returns:
    --------
    pd.DataFrame
        Raw hourly dataset
    """
    if not os.path.exists(raw_data_path):
        raise FileNotFoundError(f"Raw dataset not found at {raw_data_path}")
    
    df = pd.read_csv(raw_data_path)
    print(f"[DATA PREPARATION] Raw hourly dataset loaded successfully. Shape: {df.shape}")
    return df


def aggregate_hourly_to_daily(hourly_df):
    """
    Aggregates hourly bike sharing records into daily observations.
    Each row represents one calendar day (731 total days).
    
    Parameters:
    -----------
    hourly_df : pd.DataFrame
        Raw hourly data
        
    Returns:
    --------
    pd.DataFrame
        Daily aggregated dataset with calendar, environmental, and demand totals.
    """
    # Define aggregation mapping
    # Calendar features: first value of the day (constant across hours)
    # Weather/Environmental: daily averages or modal weather state
    # Demand features: sums across all hours of the day
    agg_mapping = {
        'yr': 'first',
        'mnth': 'first',
        'holiday': 'first',
        'weekday': 'first',
        'workingday': 'first',
        'season': 'first',
        'weathersit': lambda x: x.mode()[0] if not x.mode().empty else x.iloc[0],
        'temp': 'mean',
        'atemp': 'mean',
        'hum': 'mean',
        'windspeed': 'mean',
        'casual': 'sum',
        'registered': 'sum',
        'cnt': 'sum'
    }
    
    daily_df = hourly_df.groupby('dteday').agg(agg_mapping).reset_index()
    
    # Rename columns to standard readable names
    daily_df.rename(columns={
        'dteday': 'date',
        'yr': 'year',
        'mnth': 'month',
        'weathersit': 'weather',
        'temp': 'temperature',
        'atemp': 'feeling_temperature',
        'hum': 'humidity',
        'casual': 'casual_total',
        'registered': 'registered_total',
        'cnt': 'daily_total_demand'
    }, inplace=True)
    
    # Extract day of month
    daily_df['day'] = pd.to_datetime(daily_df['date']).dt.day
    
    # Reorder columns logically
    ordered_cols = [
        'date', 'year', 'month', 'day', 'weekday', 'workingday', 'holiday', 'season',
        'weather', 'temperature', 'feeling_temperature', 'humidity', 'windspeed',
        'casual_total', 'registered_total', 'daily_total_demand'
    ]
    daily_df = daily_df[ordered_cols]
    
    print(f"[DATA PREPARATION] Aggregated {len(hourly_df)} hourly records into {len(daily_df)} daily records.")
    return daily_df


def prepare_ml_data(raw_path="data/raw/hour.csv", test_size=0.2, random_state=42):
    """
    Executes complete data preparation pipeline:
    1. Loads raw hourly data
    2. Aggregates to daily observations
    3. Performs Train/Test split (80/20)
    4. Computes high_demand threshold strictly from training set median
    5. Applies threshold to train and test sets to prevent target leakage
    6. Saves processed datasets
    
    Returns:
    --------
    train_df : pd.DataFrame
    test_df : pd.DataFrame
    daily_df : pd.DataFrame
    threshold : float
    """
    hourly_df = load_raw_hourly_data(raw_path)
    daily_df = aggregate_hourly_to_daily(hourly_df)
    
    # Train / Test split BEFORE target creation to prevent target leakage
    train_df, test_df = train_test_split(daily_df, test_size=test_size, random_state=random_state)
    
    # Compute threshold ONLY on training data
    train_median_demand = float(train_df['daily_total_demand'].median())
    print(f"[DATA PREPARATION] Calculated High-Demand Threshold (Train Median): {train_median_demand:.2f} rides")
    
    # Assign target variable
    train_df = train_df.copy()
    test_df = test_df.copy()
    daily_df = daily_df.copy()
    
    train_df['high_demand'] = (train_df['daily_total_demand'] >= train_median_demand).astype(int)
    test_df['high_demand'] = (test_df['daily_total_demand'] >= train_median_demand).astype(int)
    daily_df['high_demand'] = (daily_df['daily_total_demand'] >= train_median_demand).astype(int)
    
    # Save processed datasets
    os.makedirs("data/processed", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)
    
    daily_df.to_csv("data/processed/daily_ml_dataset.csv", index=False)
    daily_df.to_csv("outputs/daily_ml_dataset.csv", index=False)
    
    print(f"[DATA PREPARATION] Processed daily ML dataset saved to data/processed/ and outputs/")
    print(f"  - Total Observations: {len(daily_df)}")
    print(f"  - Training Set: {len(train_df)} samples ({train_df['high_demand'].sum()} High / {len(train_df) - train_df['high_demand'].sum()} Low)")
    print(f"  - Testing Set: {len(test_df)} samples ({test_df['high_demand'].sum()} High / {len(test_df) - test_df['high_demand'].sum()} Low)")
    
    return train_df, test_df, daily_df, train_median_demand


def get_feature_sets():
    """
    Returns lists of numerical and categorical feature names along with excluded features.
    """
    numerical_features = ['temperature', 'feeling_temperature', 'humidity', 'windspeed']
    categorical_features = ['season', 'year', 'month', 'weekday', 'workingday', 'holiday', 'weather']
    
    excluded_features = [
        'date', 'day', 'casual_total', 'registered_total', 
        'daily_total_demand', 'high_demand'
    ]
    
    return numerical_features, categorical_features, excluded_features


if __name__ == "__main__":
    train_df, test_df, daily_df, threshold = prepare_ml_data()
    num_cols, cat_cols, excl_cols = get_feature_sets()
    print("[DATA PREPARATION] Numerical Features:", num_cols)
    print("[DATA PREPARATION] Categorical Features:", cat_cols)
    print("[DATA PREPARATION] Excluded (Target/Leaking) Features:", excl_cols)
