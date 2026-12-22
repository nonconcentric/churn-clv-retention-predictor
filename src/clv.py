"""
CLV calculation module with proper hazard rate estimation.
All CLV logic lives here to ensure consistency across notebooks.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from config import CLV_CONFIG
from features import build_preprocessor
from data import load_data, clean_data, get_split


def estimate_baseline_hazard(df: pd.DataFrame) -> float:
    """
    Estimate the overall monthly churn hazard from the data.
    
    Uses exposure method: total churned / total tenure-months at risk.
    This assumes churn can happen at any month and we observe the snapshot.
    
    Args:
        df: Cleaned dataframe with 'tenure' and 'Churn' columns
        
    Returns:
        Baseline monthly hazard rate (float)
    """
    total_churned = df["Churn"].sum()
    total_exposure = df["tenure"].sum()
    hazard = total_churned / total_exposure
    return hazard


def estimate_hazard_by_contract(df: pd.DataFrame) -> dict:
    """
    Estimate monthly churn hazard per contract type.
    
    Args:
        df: Cleaned dataframe
        
    Returns:
        Dict mapping contract type to hazard rate
    """
    hazards = {}
    for contract_type in df["Contract"].unique():
        subset = df[df["Contract"] == contract_type]
        churned = subset["Churn"].sum()
        exposure = subset["tenure"].sum()
        hazards[contract_type] = churned / exposure if exposure > 0 else 0.0
    return hazards


def get_oof_churn_probabilities(X: pd.DataFrame, y: pd.Series, random_state: int = 42) -> np.ndarray:
    """
    Get out-of-fold churn probabilities using cross_val_predict.

    WARNING: these are UNCALIBRATED (class_weight="balanced" inflates them). Kept for reference only;
    use pipeline.base_frame()["p_cal"] for CLV, segmentation and expected-value work.
    
    Args:
        X: Feature matrix
        y: Target vector
        random_state: Random seed for reproducibility
        
    Returns:
        Array of OOF churn probabilities (shape: n_samples)
    """
    preprocessor = build_preprocessor()
    lr_pipeline = Pipeline([
        ("preprocessing", preprocessor),
        ("model", LogisticRegression(max_iter=1000, random_state=random_state, class_weight="balanced"))
    ])
    
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    churn_proba_oof = cross_val_predict(
        lr_pipeline, X, y, cv=cv, method="predict_proba", n_jobs=-1
    )[:, 1]
    
    return churn_proba_oof


def compute_customer_hazards(churn_proba: np.ndarray, baseline_hazard: float) -> np.ndarray:
    """
    Compute per-customer monthly hazard rates.
    
    Uses relative risk: h_i = baseline_hazard * (p_i / mean(p))
    Clips to reasonable bounds.
    
    Args:
        churn_proba: Out-of-fold churn probabilities
        baseline_hazard: Overall monthly hazard from data
        
    Returns:
        Array of per-customer monthly hazard rates
    """
    mean_proba = churn_proba.mean()
    relative_risk = churn_proba / mean_proba
    hazards = baseline_hazard * relative_risk
    
    # Clip to reasonable bounds
    clip_min = CLV_CONFIG.get("hazard_clip_min", 0.001)
    clip_max = CLV_CONFIG.get("hazard_clip_max", 0.30)
    hazards = np.clip(hazards, clip_min, clip_max)
    
    return hazards


def compute_survival_curve(hazards: np.ndarray, horizon: int) -> np.ndarray:
    """
    Compute survival probabilities S(t) = (1 - h)^t for each customer.
    
    Args:
        hazards: Per-customer monthly hazard rates (n_customers,)
        horizon: Number of months to project
        
    Returns:
        Survival matrix of shape (n_customers, horizon)
    """
    t = np.arange(1, horizon + 1)
    survival = (1 - hazards[:, np.newaxis]) ** t
    return survival


def compute_clv(
    df: pd.DataFrame,
    hazards: np.ndarray,
    horizon: int,
    gross_margin: float,
    servicing_cost: float,
    annual_discount_rate: float
) -> np.ndarray:
    """
    Compute CLV for each customer using discounted expected contribution.
    
    CLV_i = sum_{t=1}^{horizon} S_i(t) * contribution_i / (1 + monthly_dr)^t
    
    Args:
        df: Cleaned dataframe with MonthlyCharges
        hazards: Per-customer monthly hazard rates
        horizon: Projection horizon in months
        gross_margin: Gross margin fraction
        servicing_cost: Monthly servicing cost per customer
        annual_discount_rate: Annual discount rate
        
    Returns:
        Array of CLV values (n_customers,)
    """
    monthly_dr = (1 + annual_discount_rate) ** (1/12) - 1
    
    # Monthly contribution per customer
    monthly_contribution = df["MonthlyCharges"].values * gross_margin - servicing_cost
    
    # Survival probabilities
    survival = compute_survival_curve(hazards, horizon)
    
    # Discount factors
    t = np.arange(1, horizon + 1)
    discount = 1 / (1 + monthly_dr) ** t
    
    # CLV = sum over t of survival * contribution * discount
    clv = (monthly_contribution[:, np.newaxis] * survival * discount).sum(axis=1)
    
    return clv


def compute_clv_sensitivity(
    df: pd.DataFrame,
    hazards: np.ndarray,
    base_params: dict,
    param_name: str,
    param_values: list
) -> pd.DataFrame:
    """
    Compute CLV sensitivity to a single parameter.
    
    Args:
        df: Cleaned dataframe
        hazards: Per-customer hazard rates
        base_params: Base parameter dictionary
        param_name: Name of parameter to vary
        param_values: List of values to test
        
    Returns:
        DataFrame with sensitivity results
    """
    base_clv = compute_clv(df, hazards, **base_params).mean()
    
    results = []
    for val in param_values:
        params = base_params.copy()
        params[param_name] = val
        clv = compute_clv(df, hazards, **params).mean()
        pct_change = (clv / base_clv - 1) * 100
        results.append({
            "Parameter": param_name.replace("_", " ").title(),
            "Value": val,
            "Mean CLV": clv,
            "Change vs Base (%)": pct_change
        })
    
    return pd.DataFrame(results)


def sanity_check_clv(
    df: pd.DataFrame,
    clv: np.ndarray,
    hazards: np.ndarray,
    horizon: int,
    gross_margin: float,
    servicing_cost: float
) -> dict:
    """
    Sanity check: compare mean CLV with simple benchmark.
    
    Benchmark: mean monthly contribution * min(horizon, 1/overall_hazard)
    
    Returns:
        Dict with comparison metrics
    """
    monthly_contribution = df["MonthlyCharges"].values * gross_margin - servicing_cost
    mean_contribution = monthly_contribution.mean()
    
    overall_hazard = hazards.mean()
    expected_lifetime = 1 / overall_hazard if overall_hazard > 0 else horizon
    effective_horizon = min(horizon, expected_lifetime)
    
    benchmark = mean_contribution * effective_horizon
    mean_clv = clv.mean()
    
    return {
        "mean_clv": mean_clv,
        "benchmark_clv": benchmark,
        "ratio": mean_clv / benchmark if benchmark != 0 else np.nan,
        "mean_monthly_contribution": mean_contribution,
        "overall_hazard": overall_hazard,
        "expected_lifetime_months": expected_lifetime,
        "effective_horizon": effective_horizon
    }


def segment_customers(
    df: pd.DataFrame,
    clv: np.ndarray,
    churn_proba: np.ndarray,
    outreach_capacity_pct: float = 0.20,
    risk_threshold_05: float = 0.5
) -> pd.DataFrame:
    """
    Segment customers into 4 quadrants by Value (CLV) and Risk.
    
    High Value = CLV above median
    High Risk = top outreach_capacity_pct by churn probability (default 20%)
    Also computes 0.5 threshold for comparison.
    
    Args:
        df: Cleaned dataframe
        clv: CLV values
        churn_proba: Churn probabilities
        outreach_capacity_pct: Fraction of customers to flag as high risk
        risk_threshold_05: Alternative 0.5 threshold
        
    Returns:
        DataFrame with segmentation columns added
    """
    df = df.copy()
    df["clv"] = clv
    df["churn_probability"] = churn_proba
    
    # Value segmentation
    clv_median = np.median(clv)
    df["value_segment"] = np.where(df["clv"] >= clv_median, "High Value", "Low Value")
    
    # Risk segmentation: top X% by churn probability (rank-based so ties cannot inflate the list,
    # matching src/economics.py:build_frame)
    k = int(round(len(df) * outreach_capacity_pct))
    rank = df["churn_probability"].rank(method="first", ascending=False)
    is_high_risk = rank <= k
    df["risk_segment_capacity"] = np.where(is_high_risk, "High Risk", "Low Risk")
    risk_cutoff = float(df.loc[is_high_risk, "churn_probability"].min()) if k > 0 else 1.0
    
    # Also compute 0.5 threshold for comparison
    df["risk_segment_05"] = np.where(
        df["churn_probability"] >= risk_threshold_05, "High Risk", "Low Risk"
    )
    
    # Quadrants using capacity-based risk
    df["quadrant"] = df["value_segment"] + " / " + df["risk_segment_capacity"]
    
    return df, clv_median, risk_cutoff


def quadrant_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute summary statistics for each quadrant.
    
    Args:
        df: DataFrame with quadrant column
        
    Returns:
        Summary DataFrame
    """
    summary = df.groupby("quadrant").agg(
        count=("Churn", "count"),
        pct_of_total=("Churn", lambda x: len(x) / len(df) * 100),
        avg_clv=("clv", "mean"),
        avg_churn_prob=("churn_probability", "mean"),
        total_clv=("clv", "sum"),
        avg_monthly_charges=("MonthlyCharges", "mean"),
        avg_tenure=("tenure", "mean"),
    ).round(2)
    
    summary["pct_of_total"] = summary["pct_of_total"].round(1)
    return summary


def compute_servicing_cost_sensitivity(
    df: pd.DataFrame,
    hazards: np.ndarray,
    base_params: dict,
    servicing_cost_values: list
) -> pd.DataFrame:
    """
    Compute CLV sensitivity to servicing cost.
    
    Args:
        df: Cleaned dataframe
        hazards: Per-customer hazard rates
        base_params: Base parameter dictionary
        servicing_cost_values: List of servicing cost values to test
        
    Returns:
        DataFrame with sensitivity results including % negative CLV
    """
    results = []
    for cost in servicing_cost_values:
        params = base_params.copy()
        params["servicing_cost"] = cost
        clv = compute_clv(df, hazards, **params)
        neg_pct = (clv < 0).sum() / len(clv) * 100
        results.append({
            "Servicing Cost ($)": cost,
            "Mean CLV ($)": clv.mean(),
            "Median CLV ($)": np.median(clv),
            "Min CLV ($)": clv.min(),
            "Max CLV ($)": clv.max(),
            "% Negative CLV": neg_pct,
            "Count Negative CLV": (clv < 0).sum()
        })
    
    return pd.DataFrame(results)


def compute_value_if_saved(
    df: pd.DataFrame,
    baseline_hazard: float,
    horizon: int,
    gross_margin: float,
    servicing_cost: float,
    annual_discount_rate: float
) -> np.ndarray:
    """
    Compute the value preserved if a customer is saved (retained).
    
    This is the discounted expected contribution over the horizon assuming
    the customer stays at the baseline hazard (not their individual hazard).
    
    V_i = sum_{t=1}^{horizon} S_baseline(t) * contribution_i / (1 + monthly_dr)^t
    
    Args:
        df: Cleaned dataframe with MonthlyCharges
        baseline_hazard: Overall monthly hazard from data
        horizon: Projection horizon in months
        gross_margin: Gross margin fraction
        servicing_cost: Monthly servicing cost per customer
        annual_discount_rate: Annual discount rate
        
    Returns:
        Array of value-if-saved for each customer
    """
    monthly_dr = (1 + annual_discount_rate) ** (1/12) - 1
    
    # Monthly contribution per customer
    monthly_contribution = df["MonthlyCharges"].values * gross_margin - servicing_cost
    
    # Survival at baseline hazard
    t = np.arange(1, horizon + 1)
    survival_baseline = (1 - baseline_hazard) ** t
    
    # Discount factors
    discount = 1 / (1 + monthly_dr) ** t
    
    # Value if saved = sum over t of baseline_survival * contribution * discount
    v_saved = (monthly_contribution[:, np.newaxis] * survival_baseline * discount).sum(axis=1)
    
    return v_saved
