"""
Retention-campaign economics. Single source of truth used by notebooks 04/05 and the dashboard.

All economic inputs are ASSUMPTIONS (see config.py). Currency is assumed to be USD.

Definitions
-----------
p_i        calibrated, out-of-fold probability that customer i churns if left alone
V_i        value preserved if customer i is saved = discounted contribution over the horizon,
           assuming the saved customer then stays at the baseline monthly hazard
EV_i       p_i * SAVE_RATE * V_i - CONTACT_COST - OFFER_COST_i       (expected net value of contacting i)
p*_i       (CONTACT_COST + OFFER_COST_i) / (SAVE_RATE * V_i)          (contact i only if p_i >= p*_i)
"""
import numpy as np
import pandas as pd

from config import CLV_CONFIG
from clv import estimate_baseline_hazard, compute_clv, compute_value_if_saved

QUADRANTS = [
    "High Value / High Risk",
    "High Value / Low Risk",
    "Low Value / High Risk",
    "Low Value / Low Risk",
]
CAMPAIGN_QUADRANTS = ["High Value / High Risk", "Low Value / High Risk"]


def default_assumptions() -> dict:
    c = CLV_CONFIG
    return {
        "horizon": c["horizon_months"],
        "gross_margin": c["gross_margin"],
        "servicing_cost": c["monthly_servicing_cost"],
        "annual_discount_rate": c["annual_discount_rate"],
        "outreach_pct": c["outreach_capacity_pct"],
        "contact_cost": c["contact_cost"],
        "save_rate": c["save_rate"],
        "offer_costs": {
            "High Value / High Risk": c["offer_cost_high_value_high_risk"],
            "High Value / Low Risk": c["offer_cost_high_value_low_risk"],
            "Low Value / High Risk": c["offer_cost_low_value_high_risk"],
            "Low Value / Low Risk": c["offer_cost_low_value_low_risk"],
        },
        "offer_scale": 1.0,   # multiplies every offer cost (used for sensitivity)
        "hazard_scale": 1.0,  # multiplies per-customer hazards (used for sensitivity)
    }


def build_frame(base: pd.DataFrame, proba: np.ndarray, a: dict) -> pd.DataFrame:
    """Add hazard, CLV, value-if-saved, quadrant, costs, EV and p* to the customer table."""
    df = base.copy()
    p = np.asarray(proba, dtype=float)
    df["p"] = p

    h0 = estimate_baseline_hazard(df)
    h0_eff = float(np.clip(h0 * a["hazard_scale"], CLV_CONFIG["hazard_clip_min"], CLV_CONFIG["hazard_clip_max"]))
    hz = np.clip(h0 * a["hazard_scale"] * p / p.mean(), CLV_CONFIG["hazard_clip_min"], CLV_CONFIG["hazard_clip_max"])
    df["hazard"] = hz

    args = (a["horizon"], a["gross_margin"], a["servicing_cost"], a["annual_discount_rate"])
    df["clv"] = compute_clv(df, hz, *args)
    df["v_saved"] = compute_value_if_saved(df, h0_eff, *args)

    # Segments: value = CLV above median; risk = top outreach_pct by p (rank-based, so ties cannot inflate the list)
    n = len(df)
    k = int(round(n * a["outreach_pct"]))
    rank = df["p"].rank(method="first", ascending=False)
    df["high_risk"] = rank <= k
    df["high_value"] = df["clv"] >= df["clv"].median()
    df["quadrant"] = np.where(df["high_value"], "High Value", "Low Value") + " / " + np.where(df["high_risk"], "High Risk", "Low Risk")

    offer = df["quadrant"].map(a["offer_costs"]).astype(float) * a["offer_scale"]
    df["offer_cost"] = offer
    df["cost"] = a["contact_cost"] + offer
    df["ev"] = df["p"] * a["save_rate"] * df["v_saved"] - df["cost"]
    with np.errstate(divide="ignore", invalid="ignore"):
        pstar = df["cost"] / (a["save_rate"] * df["v_saved"])
    df["p_star"] = np.where(df["v_saved"] > 0, pstar, np.inf)
    df.attrs["baseline_hazard"] = h0
    df.attrs["capacity_n"] = k
    return df


def evaluate_list(df: pd.DataFrame, mask, a: dict) -> dict:
    """Economics of contacting the customers where mask is True."""
    s = df[mask]
    n = len(s)
    spend = float(s["cost"].sum())
    saves = float((s["p"] * a["save_rate"]).sum())
    retained = float((s["p"] * a["save_rate"] * s["v_saved"]).sum())
    pv = float((s["p"] * s["v_saved"]).sum())
    total_churn = df["Churn"].sum()
    return {
        "customers": int(n),
        "spend": spend,
        "expected_saves": saves,
        "retained_value": retained,
        "net_value": retained - spend,
        # Validation: same assumed save rate, but using the ACTUAL churn labels instead of probabilities
        "net_value_label_based": float((s["Churn"] * a["save_rate"] * s["v_saved"]).sum() - spend),
        "roi": (retained - spend) / spend if spend > 0 else np.nan,
        "breakeven_save_rate": spend / pv if pv > 0 else np.inf,
        "actual_churn_rate_in_list": float(s["Churn"].mean()) if n else np.nan,   # label check, not an assumption
        "share_of_all_churners_captured": float(s["Churn"].sum() / total_churn) if n else 0.0,
    }


def quadrant_economics(df: pd.DataFrame, a: dict) -> pd.DataFrame:
    rows = []
    for q in QUADRANTS:
        m = df["quadrant"] == q
        if m.sum() == 0:
            continue
        r = evaluate_list(df, m, a)
        s = df[m]
        rows.append({
            "Quadrant": q,
            "In campaign": q in CAMPAIGN_QUADRANTS,
            "Customers": r["customers"],
            "Mean p": s["p"].mean(),
            "Mean CLV": s["clv"].mean(),
            "Mean V (if saved)": s["v_saved"].mean(),
            "Offer cost": a["offer_costs"][q] * a["offer_scale"],
            "Spend if contacted": r["spend"],
            "Expected saves": r["expected_saves"],
            "Retained value": r["retained_value"],
            "Net value": r["net_value"],
            "ROI": r["roi"],
            "Break-even save rate": r["breakeven_save_rate"],
            "Actual churn rate": r["actual_churn_rate_in_list"],
        })
    return pd.DataFrame(rows)


def policy_table(df: pd.DataFrame, a: dict) -> pd.DataFrame:
    """Compare who-to-contact rules."""
    k = df.attrs.get("capacity_n", int(round(len(df) * a["outreach_pct"])))
    pol = {
        "Contact everyone": pd.Series(True, index=df.index),
        "Calibrated p >= 0.5": df["p"] >= 0.5,
        f"Top {a['outreach_pct']:.0%} by risk (campaign list)": df["high_risk"],
    }
    ev_rank = df["ev"].rank(method="first", ascending=False)
    pol[f"EV-ranked, within capacity (max {k:,})"] = (ev_rank <= k) & (df["ev"] > 0)
    pol["Every customer with EV > 0 (no cap)"] = df["ev"] > 0
    rows = []
    for name, m in pol.items():
        r = evaluate_list(df, m, a)
        r["Policy"] = name
        rows.append(r)
    out = pd.DataFrame(rows).set_index("Policy")
    return out


def profit_curve(df: pd.DataFrame, order_by: str = "ev") -> pd.DataFrame:
    """Cumulative expected net value as customers are contacted in descending order of `order_by`."""
    s = df.sort_values(order_by, ascending=False)
    out = pd.DataFrame({
        "contacted": np.arange(1, len(s) + 1),
        "cum_net": s["ev"].cumsum().values,
        "cum_spend": s["cost"].cumsum().values,
        "cum_churners": s["Churn"].cumsum().values,
    })
    return out


def gains_table(df: pd.DataFrame, bins: int = 10) -> pd.DataFrame:
    """Decile gains using ACTUAL labels: does the risk ranking really concentrate churners?"""
    s = df.sort_values("p", ascending=False).reset_index(drop=True)
    s["decile"] = (np.arange(len(s)) * bins // len(s)) + 1
    g = s.groupby("decile").agg(customers=("Churn", "size"), churners=("Churn", "sum"), mean_p=("p", "mean"))
    g["actual_rate"] = g["churners"] / g["customers"]
    g["cum_capture"] = g["churners"].cumsum() / s["Churn"].sum()
    g["lift"] = g["actual_rate"] / s["Churn"].mean()
    return g.reset_index()


def sensitivity_grid(base: pd.DataFrame, proba, a: dict, save_rates, offer_scales) -> pd.DataFrame:
    """Net value of the campaign list over save rate x offer-cost scale."""
    rows = {}
    for sr in save_rates:
        row = {}
        for sc in offer_scales:
            b = dict(a, save_rate=sr, offer_scale=sc)
            d = build_frame(base, proba, b)
            row[sc] = evaluate_list(d, d["high_risk"], b)["net_value"]
        rows[sr] = row
    return pd.DataFrame(rows).T


def clv_sensitivity(base: pd.DataFrame, proba, a: dict) -> pd.DataFrame:
    """One-at-a-time sensitivity of mean CLV (numeric, so it can feed a tornado chart)."""
    base_mean = build_frame(base, proba, a)["clv"].mean()
    grid = {
        "Gross margin": ("gross_margin", [0.5, 0.6, 0.7, 0.8, 0.9]),
        "Annual discount rate": ("annual_discount_rate", [0.05, 0.08, 0.10, 0.12, 0.15]),
        "Horizon (months)": ("horizon", [12, 18, 24, 36, 48]),
        "Monthly servicing cost": ("servicing_cost", [5, 10, 15, 20]),
        "Hazard scale": ("hazard_scale", [0.5, 0.75, 1.0, 1.25, 1.5]),
    }
    rows = []
    for label, (key, vals) in grid.items():
        for v in vals:
            d = build_frame(base, proba, dict(a, **{key: v}))
            rows.append({
                "Parameter": label, "Value": v, "Mean CLV": d["clv"].mean(),
                "Change vs base (%)": (d["clv"].mean() / base_mean - 1) * 100,
                "% customers CLV<0": (d["clv"] < 0).mean() * 100,
            })
    return pd.DataFrame(rows)


# Playbook text shared by the notebook, the dashboard and the generated docs
PLAYBOOK_SPEC = {
    "High Value / High Risk": dict(target="CLV >= median and in top 20% by calibrated risk", action="Proactive personal outreach + premium retention offer",
        channel="Phone call from retention specialist + follow-up email", offer="Contract upgrade (1-2 yr), tech-support bundle, switch to auto-pay",
        owner="Retention Team Lead", metric="90-day churn vs holdout; offer acceptance", cadence="Weekly, then bi-weekly"),
    "Low Value / High Risk": dict(target="CLV < median and in top 20% by calibrated risk", action="Selective automated save attempt",
        channel="SMS + email, no phone", offer="Short discount or add-on trial", owner="Automated Campaign Manager",
        metric="Cost per save below value per save; 90-day churn vs holdout", cadence="Bi-weekly, budget-capped"),
    "High Value / Low Risk": dict(target="CLV >= median, outside top 20% risk", action="Loyalty reinforcement (not a save campaign)",
        channel="Automated email / in-app", offer="Perks, referral rewards", owner="Customer Success Manager",
        metric="NPS, referral rate, churn stays low", cadence="Monthly"),
    "Low Value / Low Risk": dict(target="CLV < median, outside top 20% risk", action="Grow ARPU: upsell / cross-sell",
        channel="Digital", offer="Add-on trials", owner="Growth Marketing", metric="ARPU uplift, attach rate", cadence="Monthly"),
}
