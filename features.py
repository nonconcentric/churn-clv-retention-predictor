"""
Feature definitions and preprocessing pipeline builder.
All notebooks should import from this module to ensure identical preprocessing.
"""

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# Numeric features (continuous / ordinal)
numeric_features = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
]

# Categorical features (nominal / binary)
# SeniorCitizen is included here (was silently dropped before)
categorical_features = [
    "gender",
    "SeniorCitizen",  # FIX: was missing; stored as 0/1 but categorical
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

# All features used by the model (excludes customerID and Churn)
all_features = numeric_features + categorical_features


def build_preprocessor():
    """
    Build the ColumnTransformer for preprocessing.
    - Numeric: impute median, then standard scale
    - Categorical: impute most_frequent, then one-hot encode (drop first to avoid collinearity)
    Returns a fitted ColumnTransformer when used in a Pipeline.
    """
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    drop="first",  # avoid dummy variable trap
                    handle_unknown="ignore",  # robust to new categories in test
                    sparse_output=False,
                ),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ],
        remainder="drop",  # drop any columns not listed (e.g., customerID if present)
        verbose_feature_names_out=False,
    )

    return preprocessor


def get_feature_names_out(preprocessor, input_features=None):
    """
    Get output feature names from a fitted ColumnTransformer.
    Useful for inspecting coefficients.
    """
    # Let sklearn use the fitted feature_names_in_ to avoid mismatch
    return preprocessor.get_feature_names_out(input_features)