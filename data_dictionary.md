# Data Dictionary

| Column | Type | Meaning | Usage |
|--------|------|---------|-------|
| customerID | object | Unique customer identifier | Excluded (identifier) |
| gender | object | Customer gender (Male/Female) | Feature (categorical) |
| SeniorCitizen | int64 | Whether customer is a senior citizen (1=Yes, 0=No) | Feature (categorical) |
| Partner | object | Whether customer has a partner (Yes/No) | Feature (categorical) |
| Dependents | object | Whether customer has dependents (Yes/No) | Feature (categorical) |
| tenure | int64 | Number of months the customer has stayed with the company | Feature (numeric) |
| PhoneService | object | Whether customer has phone service (Yes/No) | Feature (categorical) |
| MultipleLines | object | Whether customer has multiple lines (Yes/No/No phone service) | Feature (categorical) |
| InternetService | object | Type of internet service (DSL/Fiber optic/No) | Feature (categorical) |
| OnlineSecurity | object | Whether customer has online security (Yes/No/No internet service) | Feature (categorical) |
| OnlineBackup | object | Whether customer has online backup (Yes/No/No internet service) | Feature (categorical) |
| DeviceProtection | object | Whether customer has device protection (Yes/No/No internet service) | Feature (categorical) |
| TechSupport | object | Whether customer has tech support (Yes/No/No internet service) | Feature (categorical) |
| StreamingTV | object | Whether customer has streaming TV (Yes/No/No internet service) | Feature (categorical) |
| StreamingMovies | object | Whether customer has streaming movies (Yes/No/No internet service) | Feature (categorical) |
| Contract | object | Contract term (Month-to-month/One year/Two year) | Feature (categorical) |
| PaperlessBilling | object | Whether customer uses paperless billing (Yes/No) | Feature (categorical) |
| PaymentMethod | object | Payment method (Electronic check/Mailed check/Bank transfer/Credit card) | Feature (categorical) |
| MonthlyCharges | float64 | Monthly charge amount (USD) | Feature (numeric) |
| TotalCharges | float64 | Total charges over tenure (USD); 0 for tenure=0 | Feature (numeric) |
| Churn | int64 | Target: 1=customer left last month, 0=stayed | Target |