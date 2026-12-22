# Retention playbook

Generated from the notebook results (`outputs/economics.json`). All economics rest on the assumptions listed in `docs/results_summary.md` section 7.

## Summary

- **Who:** the top 20% of customers by calibrated churn risk (1,409 customers), split into High Value / High Risk and Low Value / High Risk.
- **Cost:** $93,190. **Expected net value:** $58,082 (ROI 62%) at an assumed 20% save rate.
- **Break-even save rate:** 12.3%. Below that the campaign loses money.
- **Evidence the ranking works:** 68% of the list actually churned (base rate 26.5%), and the list reaches 51% of all churners.
- **Next decision:** run the randomised holdout below before scaling.

## Quadrant actions

### High Value / High Risk
**975 customers** | mean CLV $819 | mean churn probability 65%

| Element | Specification |
|---|---|
| Target rule | CLV >= median and in top 20% by calibrated risk |
| Action | Proactive personal outreach + premium retention offer |
| Channel | Phone call from retention specialist + follow-up email |
| Offer | Contract upgrade (1-2 yr), tech-support bundle, switch to auto-pay |
| Owner | Retention Team Lead |
| Cost per customer | $80 |
| Expected net value if contacted | $41,989 |
| Break-even save rate | 13.0% |
| Success metric | 90-day churn vs holdout; offer acceptance |
| Review | Weekly, then bi-weekly |

### Low Value / High Risk
**434 customers** | mean CLV $481 | mean churn probability 64%

| Element | Specification |
|---|---|
| Target rule | CLV < median and in top 20% by calibrated risk |
| Action | Selective automated save attempt |
| Channel | SMS + email, no phone |
| Offer | Short discount or add-on trial |
| Owner | Automated Campaign Manager |
| Cost per customer | $35 |
| Expected net value if contacted | $16,092 |
| Break-even save rate | 9.7% |
| Success metric | Cost per save below value per save; 90-day churn vs holdout |
| Review | Bi-weekly, budget-capped |

### High Value / Low Risk
**2,547 customers** | mean CLV $980 | mean churn probability 19%

| Element | Specification |
|---|---|
| Target rule | CLV >= median, outside top 20% risk |
| Action | Loyalty reinforcement (not a save campaign) |
| Channel | Automated email / in-app |
| Offer | Perks, referral rewards |
| Owner | Customer Success Manager |
| Cost per customer | $30 |
| Expected net value if contacted | $19,733 |
| Break-even save rate | 15.9% |
| Success metric | NPS, referral rate, churn stays low |
| Review | Monthly |

### Low Value / Low Risk
**3,087 customers** | mean CLV $207 | mean churn probability 15%

| Element | Specification |
|---|---|
| Target rule | CLV < median, outside top 20% risk |
| Action | Grow ARPU: upsell / cross-sell |
| Channel | Digital |
| Offer | Add-on trials |
| Owner | Growth Marketing |
| Cost per customer | $20 |
| Expected net value if contacted | -$35,097 |
| Break-even save rate | 46.3% |
| Success metric | ARPU uplift, attach rate |
| Review | Monthly |

Low Value / Low Risk loses money as a save target (break-even save rate far above any plausible effect): manage it as a growth segment and measure ARPU, not churn.

## Monitoring plan

| Metric | Target | Frequency | Alert |
|---|---|---|---|
| Treated vs holdout 90-day churn | treated lower, p < 0.05 | weekly, then monthly | no difference at planned sample |
| Cost per retained customer | below value per save | bi-weekly | above value per save |
| Measured campaign ROI | above 0 | monthly | below 0 |
| Realised save rate vs break-even | above 12.3% | monthly | within 2 points of break-even |
| Calibration gap by decile | under 0.03 | monthly | above 0.05 |
| Complaint / opt-out rate | under 1% | weekly | above 2% |

Retrain if the calibration gap exceeds 0.05 for two consecutive months, ROC-AUC falls by more than 0.02, or pricing/product changes materially.

## Experiment: measuring the true save rate

Randomised holdout on the campaign list. Treatment = the playbook action; control = no contact. Primary metric = 90-day churn. Guardrails = offer cost, margin, complaint rate. Decision: continue if churn is significantly lower and measured ROI > 0; pivot if lower but ROI <= 0; stop if no significant difference.

| Effect to detect | n per arm | Total | Fits in list? |
|---|---|---|---|
| 3 pp | 3,901 | 7,802 | no |
| 5 pp | 1,423 | 2,846 | no |
| 8 pp | 566 | 1,132 | yes |
| break-even (8.3 pp) | 521 | 1,042 | yes |
| assumed save rate (20% -> 13.5 pp) | 203 | 406 | yes |

Offer costs are modeled conservatively as paid to every contacted customer; if offers are only incurred on redemption, break-even save rates drop further.

What would change the recommendation: a measured save rate below break-even; cost per retained customer above value per save; complaint rate above 2%.
