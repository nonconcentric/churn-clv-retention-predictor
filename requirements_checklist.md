# Track 08 requirements checklist

Every row points to the notebook and section holding the evidence. Re-run the notebooks and `python scripts/build_docs.py` to refresh the numbers.

| # | Tier | Requirement | Notebook / file | Evidence | Status |
|---|---|---|---|---|---|
| B1 | Basic | Dataset, schema, target definition, class balance | 01 | Schema, missing values, duplicates, target definition (Churn = Yes -> 1, left), class balance chart | Done |
| B2 | Basic | EDA, cleaning, feature definitions | 01 | Churn rate by contract, internet service, payment method, tech support, senior citizen, tenure bucket; boxplots; correlations; `docs/data_dictionary.md` | Done |
| B3 | Basic | CLV assumptions and horizon documented | 04, `src/config.py` | Assumption table (24 months, 70% margin, $15 servicing, 10% discount), formulas, hazard method | Done |
| B4 | Basic | Baseline Logistic Regression, clean split | 02 | Stratified 80/20 split, majority-class baseline, LR with and without class weights, preprocessing inside Pipeline | Done |
| B5 | Basic | ROC-AUC, precision, recall, confusion matrix, error interpretation | 02 | ROC and PR curves, classification report, confusion matrix, FP/FN interpretation with actual counts, CV metrics | Done |
| B6 | Basic | Value x risk segmentation with recommendations | 04 | Four quadrants, counts/CLV/risk per quadrant, generated recommendation table | Done |
| A1 | Advanced | LR vs tree-based model, CV, leakage-safe preprocessing | 03 | LR, Decision Tree, Random Forest, XGBoost (tuned RF/XGB) cross-validated on the training set only | Done |
| A2 | Advanced | Class imbalance and probability calibration | 03 | No handling vs class_weight vs SMOTE; calibration curves, Brier score, sigmoid vs isotonic chosen on training data | Done |
| A3 | Advanced | CLV with explicit margin/retention/horizon + sensitivity | 04 | Contribution-based discounted CLV, sanity check vs benchmark, one-at-a-time sensitivity, tornado chart, servicing-cost table | Done |
| A4 | Advanced | Value-risk segmentation and intervention-cost justification | 05 | Per-quadrant EV, spend, ROI, break-even save rate, policy comparison, label-based validation | Done |
| Br1 | Brownie | Out-of-time validation and leakage discussion | 05 section F | Not possible (no dates in the data); reasons, leakage risks, mitigations and a real-deployment plan are documented | Done (documented as not possible) |
| Br2 | Brownie | Threshold justified by capacity and FP/FN costs | 05 section B | Profit curves, per-customer break-even p*, FP/FN cost table at several cut-offs, policy comparison, recommended operating policy | Done |
| Br3 | Brownie | Retention playbook with quantified economics | 05 section D, `docs/retention_playbook.md` | Per-quadrant action, owner, cost, expected value, break-even, monitoring plan, experiment design with power analysis | Done |
| Extra | Extra | Interactive dashboard | `app/app.py` | Streamlit app: live assumptions, contact list, customer scoring, model quality, sensitivity, playbook | Done |

## Known limitations (stated openly in the notebooks)

- Economic inputs (save rate, offer, contact and servicing costs) are assumptions; the save rate must be measured by the holdout experiment.
- Single-snapshot data: no out-of-time test; `tenure` and `TotalCharges` are outcome-influenced.
- CLV is computed from the risk score, so value and risk are not independent.
- ROC-AUC differences between LR, Random Forest and XGBoost are within CV noise, so the simplest model is used.
