"""Cached scoring pipeline: cleaned data + out-of-fold probabilities (uncalibrated and calibrated)."""
from pathlib import Path
import pandas as pd

from data import PROJECT_ROOT, load_data, clean_data
from scoring import get_oof_probabilities, get_final_calibrated_probabilities

OUT_DIR = PROJECT_ROOT / "outputs"
OUT_DIR.mkdir(exist_ok=True)
PROB_FILE = OUT_DIR / "oof_probabilities.csv"


def base_frame(use_cache: bool = True, include_id: bool = False, random_state: int = 42) -> pd.DataFrame:
    """Cleaned dataframe with out-of-fold churn probabilities.

    p_uncal : logistic regression, class_weight='balanced' (probabilities are inflated by the class weight)
    p_cal   : same model + sigmoid calibration (CalibratedClassifierCV); use this for any expected-value maths
    Every probability is out-of-fold (5-fold stratified), so no customer is scored by a model that saw its label.
    """
    raw = load_data()
    df = clean_data(raw)
    if use_cache and PROB_FILE.exists():
        pr = pd.read_csv(PROB_FILE)
        if len(pr) == len(df):
            df["p_uncal"], df["p_cal"] = pr["p_uncal"].values, pr["p_cal"].values
            if include_id:
                df.insert(0, "customerID", raw["customerID"].values)
            return df
    X, y = df.drop(columns=["Churn"]), df["Churn"]
    df["p_uncal"] = get_oof_probabilities(X, y, random_state=random_state, calibrate=False)
    df["p_cal"] = get_final_calibrated_probabilities(X, y, random_state=random_state)
    df[["p_uncal", "p_cal"]].to_csv(PROB_FILE, index=False)
    if include_id:
        df.insert(0, "customerID", raw["customerID"].values)
    return df
