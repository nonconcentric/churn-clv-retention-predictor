# Data Directory

This directory contains the raw dataset (gitignored).

## Dataset
**Telco Customer Churn** (IBM Watson / BlastChar)
- **Kaggle**: https://www.kaggle.com/datasets/blastchar/telco-customer-churn
- **File**: `WA_Fn-UseC_-Telco-Customer-Churn.csv`
- **Rows**: 7,043
- **Columns**: 21 (including customerID and Churn target)

## Download
Place the CSV file in this directory:
```
data/WA_Fn-UseC_-Telco-Customer-Churn.csv
```

The code in `src/data.py` will automatically detect it. On Kaggle, it falls back to `/kaggle/input/telco-customer-churn/WA_Fn-UseC_-Telco-Customer-Churn.csv`.