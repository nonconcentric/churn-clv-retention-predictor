"""
Scoring module: final fitted model and out-of-fold probability functions.
All notebooks should import from this module to ensure identical, calibrated probabilities.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.base import clone

from config import CLV_CONFIG
from features import build_preprocessor
from data import load_data, clean_data, get_split


def get_oof_probabilities(X: pd.DataFrame, y: pd.Series, random_state: int = 42, calibrate: bool = True) -> np.ndarray:
    """
    Get out-of-fold churn probabilities using cross_val_predict with calibration.
    
    Args:
        X: Feature matrix
        y: Target vector
        random_state: Random seed for reproducibility
        calibrate: Whether to use CalibratedClassifierCV (sigmoid, cv=5) for probability calibration
        
    Returns:
        Array of OOF churn probabilities (shape: n_samples)
    """
    preprocessor = build_preprocessor()
    
    base_model = LogisticRegression(max_iter=1000, random_state=random_state, class_weight="balanced")
    lr_pipeline = Pipeline([
        ("preprocessing", preprocessor),
        ("model", base_model)
    ])
    
    if calibrate:
        # Use CalibratedClassifierCV with sigmoid calibration (Platt scaling)
        # cv=5 for the calibration step
        calibrated_pipeline = CalibratedClassifierCV(
            lr_pipeline, 
            method="sigmoid", 
            cv=5,
            ensemble=True
        )
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
        churn_proba_oof = cross_val_predict(
            calibrated_pipeline, X, y, cv=cv, method="predict_proba", n_jobs=-1
        )[:, 1]
    else:
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
        churn_proba_oof = cross_val_predict(
            lr_pipeline, X, y, cv=cv, method="predict_proba", n_jobs=-1
        )[:, 1]
    
    return churn_proba_oof


def fit_final_model(X: pd.DataFrame, y: pd.Series, random_state: int = 42, calibrate: bool = True):
    """
    Fit the final calibrated model on all data.
    
    Args:
        X: Feature matrix (full dataset)
        y: Target vector (full dataset)
        random_state: Random seed for reproducibility
        calibrate: Whether to calibrate probabilities
        
    Returns:
        Fitted pipeline (calibrated if calibrate=True)
    """
    preprocessor = build_preprocessor()
    
    base_model = LogisticRegression(max_iter=1000, random_state=random_state, class_weight="balanced")
    lr_pipeline = Pipeline([
        ("preprocessing", preprocessor),
        ("model", base_model)
    ])
    
    if calibrate:
        calibrated_pipeline = CalibratedClassifierCV(
            lr_pipeline, 
            method="sigmoid", 
            cv=5,
            ensemble=True
        )
        calibrated_pipeline.fit(X, y)
        return calibrated_pipeline
    else:
        lr_pipeline.fit(X, y)
        return lr_pipeline


def get_final_calibrated_probabilities(X: pd.DataFrame, y: pd.Series, random_state: int = 42) -> np.ndarray:
    """
    Get calibrated probabilities using the final fitted model on full data.
    Uses cross_val_predict on the calibrated pipeline to avoid overfitting.
    
    Args:
        X: Feature matrix
        y: Target vector
        random_state: Random seed
        
    Returns:
        Array of calibrated churn probabilities
    """
    preprocessor = build_preprocessor()
    base_model = LogisticRegression(max_iter=1000, random_state=random_state, class_weight="balanced")
    lr_pipeline = Pipeline([
        ("preprocessing", preprocessor),
        ("model", base_model)
    ])
    
    calibrated_pipeline = CalibratedClassifierCV(
        lr_pipeline, 
        method="sigmoid", 
        cv=5,
        ensemble=True
    )
    
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    churn_proba_cal = cross_val_predict(
        calibrated_pipeline, X, y, cv=cv, method="predict_proba", n_jobs=-1
    )[:, 1]
    
    return churn_proba_cal


# Convenience function to load data and get calibrated OOF probabilities
def load_and_score(random_state: int = 42) -> tuple:
    """
    Load data and get calibrated OOF probabilities in one call.
    
    Returns:
        (df, X, y, churn_proba_cal) where churn_proba_cal are calibrated probabilities
    """
    df_raw = load_data()
    df = clean_data(df_raw)
    X = df.drop(columns=["Churn"])
    y = df["Churn"]
    churn_proba_cal = get_final_calibrated_probabilities(X, y, random_state=random_state)
    df["churn_probability_cal"] = churn_proba_cal
    return df, X, y, churn_proba_cal