"""Final models for scoring customers and per-customer explanations (dashboard)."""
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from features import build_preprocessor, all_features, categorical_features
from scoring import fit_final_model


def fit_scoring_models(df: pd.DataFrame):
    """Return (calibrated_model, explainer_lr), both fit on all labelled data.
    calibrated_model gives probabilities; explainer_lr is the same balanced LR, used only for its coefficients."""
    X, y = df[all_features], df["Churn"]
    cal = fit_final_model(X, y, calibrate=True)
    lr = Pipeline([("preprocessing", build_preprocessor()),
                   ("model", LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced"))]).fit(X, y)
    return cal, lr


def _var_of(col: str) -> str:
    for v in categorical_features:
        if col.startswith(v + "_"):
            return v
    return col


def variable_contributions(lr: Pipeline, X_ref: pd.DataFrame, X: pd.DataFrame) -> pd.DataFrame:
    """Log-odds contribution of each ORIGINAL variable, centred on the average customer.

    contribution_j = coef_j * (z_j - mean(z_j)); one-hot columns are summed back to their variable, so a
    month-to-month customer shows a positive Contract contribution even though that level is the dropped reference.
    """
    pre, model = lr.named_steps["preprocessing"], lr.named_steps["model"]
    z_ref = pre.transform(X_ref[all_features])
    z = pre.transform(X[all_features])
    contrib = (z - z_ref.mean(axis=0)) * model.coef_[0]
    cols = pre.get_feature_names_out()
    out = pd.DataFrame(contrib, columns=cols, index=X.index)
    return out.T.groupby(_var_of).sum().T


def top_reasons(contrib: pd.DataFrame, X: pd.DataFrame, k: int = 3, min_effect: float = 0.10) -> pd.Series:
    """Text like 'Contract: Month-to-month; tenure: 3; PaymentMethod: Electronic check' (risk-increasing drivers only)."""
    vals = contrib.values
    names = np.array(contrib.columns)
    order = np.argsort(-vals, axis=1)[:, :k]
    texts = []
    for i in range(len(contrib)):
        parts = [f"{names[j]}: {X.iloc[i][names[j]]}" for j in order[i] if vals[i, j] >= min_effect]
        texts.append("; ".join(parts) if parts else "no strong risk driver")
    return pd.Series(texts, index=contrib.index)


def customer_contributions(contrib_row: pd.Series, row: pd.Series, top: int = 8) -> pd.DataFrame:
    s = contrib_row.reindex(contrib_row.abs().sort_values(ascending=False).index).head(top)
    return pd.DataFrame({"driver": [f"{v}: {row[v]}" for v in s.index], "contribution": s.values})
