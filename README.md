# Customer Lifetime Value & Retention Predictor

BSAC WinterLab 2026-27, **Track 08**. Telco customer churn: predict who is likely to leave, estimate what each customer is worth, and decide **whom to contact, how much to spend, and how to prove it works**.

**Business decision:** with capacity to contact a fixed share of customers, which customers should the retention team call, with what offer, and is the campaign worth its cost?

## Headline results
<!-- HEADLINE -->
- **Model:** Logistic Regression (class_weight='balanced') + sigmoid calibration. Held-out test ROC-AUC 0.842, PR-AUC 0.634, Brier 0.138 (calibrated).
- **Ranking quality:** the top 20% of customers by risk contain 51% of all churners (68% of that list actually churned vs a 26.5% base rate).
- **Customer value:** mean 24-month CLV $588 (median $650); 16.8% of customers have negative CLV under the assumed servicing cost.
- **Campaign (assumptions, not measurements):** contact 1,409 customers for $93,190; expected net value $58,082 (ROI 62%); break-even save rate 12.3% vs an assumed 20%.
- **Next action:** run a randomised holdout on the campaign list to measure the real save rate before scaling.
<!-- /HEADLINE -->

All economic inputs (save rate, offer/contact/servicing cost, margin, horizon) are **assumptions**. The model ranks risk; it cannot measure how many customers an offer saves. Full numbers: [`docs/results_summary.md`](docs/results_summary.md).

## Folder structure
```
app/app.py                 Streamlit dashboard
notebooks/                 01 EDA | 02 baseline & evaluation | 03 model comparison & calibration
                           04 CLV & segmentation | 05 intervention economics & playbook
src/                       shared code: data, features, scoring, clv, economics, pipeline, explain, config
scripts/build_docs.py      regenerates docs/ from outputs/*.json
outputs/                   results written by the notebooks (JSON) + cached out-of-fold probabilities
docs/                      data dictionary, results summary, retention playbook, requirements checklist
data/                      put the Kaggle CSV here (not committed)
```

## How to run
```bash
pip install -r requirements.txt
# download WA_Fn-UseC_-Telco-Customer-Churn.csv into data/   (see data/README.md)
cd notebooks            # run notebooks 01 -> 05 in order (Restart & Run All)
cd .. && python scripts/build_docs.py     # refresh docs and this README block
streamlit run app/app.py                  # dashboard
```
On Kaggle the code falls back to `/kaggle/input/telco-customer-churn/`. Every notebook uses the same stratified 80/20 split (`random_state=42`) from `src/data.py`.

## Method in brief
1. **Model:** logistic regression with class weights, inside a scikit-learn pipeline (split first, preprocessing fit on training data only). Compared with decision tree, random forest and XGBoost by 5-fold CV on the training set; differences in ROC-AUC are within CV noise, so the explainable model is kept.
2. **Calibration:** class weighting inflates probabilities, so sigmoid (Platt) calibration is applied; every probability used downstream is **out-of-fold**.
3. **CLV:** discounted expected contribution over 24 months. Survival uses a baseline monthly hazard (churners / tenure-months) scaled by each customer's relative risk.
4. **Segments:** value (CLV above median) x risk (top 20% by probability, set by outreach capacity).
5. **Economics:** `EV = p x save_rate x value_if_saved - contact_cost - offer_cost`. Policies, profit curves, break-even save rates and sensitivity grids; validated against the real churn labels.
6. **Proof:** randomised-holdout design with sample-size calculation.

## Demo script (5 steps)
1. **Show the input:** the Telco snapshot, target definition and class balance (notebook 01).
2. **Run the workflow:** `streamlit run app/app.py`; show the live headline sentence.
3. **Inspect one result:** Model quality tab (calibration and risk deciles) or change the save rate and watch break-even.
4. **Explain the business implication:** contact list, quadrant playbook, why low-value/low-risk customers are not a save target.
5. **Close with the next action:** run the holdout experiment to measure the true save rate.

## Assumptions and limitations
- Save rate, offers, contact cost, servicing cost, margin, horizon and discount rate are illustrative (`src/config.py`); currency assumed USD.
- A churn score predicts risk, not the effect of an intervention.
- Single snapshot, no dates: no out-of-time validation. `tenure` and `TotalCharges` partly encode the outcome for churned customers.
- CLV is derived from the risk score, so value and risk are not independent.
- The offline contact list includes customers who had already left; in production only active customers would be scored.

## Author
- **Fellows:** Saksham Kumar , Ayush Pandey , Tanishq Patil
- **Roll Number / Branch:** 20252043/Chemical , 20252015/Chemical , 20252052/Chemical
- **Programme:** BSAC WinterLab 2026–27 (Track 08)
- **Organising Body:** Business Strategy and Analytics Club (BSAC), MNNIT Allahabad
