"""
Data loading, cleaning, and splitting utilities.
All notebooks should import from this module to ensure identical splits.
"""

from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

# Project root is parent of src/
PROJECT_ROOT = Path(__file__).parent.parent
LOCAL_DATA_PATH = PROJECT_ROOT / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
KAGGLE_DATA_PATH = Path("/kaggle/input/telco-customer-churn/WA_Fn-UseC_-Telco-Customer-Churn.csv")


def load_data() -> pd.DataFrame:
    """
    Load the Telco Customer Churn dataset.
    Tries local path first, falls back to Kaggle path.
    """
    if LOCAL_DATA_PATH.exists():
        df = pd.read_csv(LOCAL_DATA_PATH)
    elif KAGGLE_DATA_PATH.exists():
        df = pd.read_csv(KAGGLE_DATA_PATH)
    else:
        raise FileNotFoundError(
            f"Data not found at {LOCAL_DATA_PATH} or {KAGGLE_DATA_PATH}"
        )
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the raw dataframe:
    - Drop customerID (identifier, not a feature)
    - Convert TotalCharges to numeric; blanks occur for tenure==0 customers, fill with 0
    - Convert Churn to binary (Yes=1, No=0)
    - Ensure SeniorCitizen is categorical (stored as 0/1 int, treat as category)
    """
    df = df.copy()

    # Drop identifier
    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])

    # TotalCharges: blanks belong to tenure==0 customers (new signups with no billing history)
    # Fill with 0 after coercing errors
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)

    # Target: Churn Yes -> 1 (customer left in last month), No -> 0
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

    # SeniorCitizen is stored as 0/1 int but is categorical; ensure it stays as int for now
    # (preprocessor will handle it as categorical)
    df["SeniorCitizen"] = df["SeniorCitizen"].astype(int)

    return df


def get_split(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    """
    Stratified train/test split on Churn target.
    Returns X_train, X_test, y_train, y_test.
    """
    X = df.drop(columns=["Churn"])
    y = df["Churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    return X_train, X_test, y_train, y_test


def load_and_split(test_size: float = 0.2, random_state: int = 42):
    """Convenience function: load, clean, and split in one call."""
    df = load_data()
    df = clean_data(df)
    return get_split(df, test_size=test_size, random_state=random_state)