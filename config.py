"""
Configuration for CLV calculations and economics assumptions.
All values are ASSUMPTIONS and should be adjusted based on business context.
Currency is assumed to be USD (dataset does not specify currency).
"""

CLV_CONFIG = {
    # Time horizon for CLV calculation (months) - ASSUMPTION
    "horizon_months": 24,
    # Gross margin as a fraction of revenue (e.g., 0.70 = 70% margin) - ASSUMPTION
    "gross_margin": 0.70,
    # Monthly servicing cost per customer (USD) - ASSUMPTION
    "monthly_servicing_cost": 15.0,
    # Annual discount rate for NPV calculation - ASSUMPTION
    "annual_discount_rate": 0.10,
    # Outreach capacity: fraction of customers we can contact (top % by risk) - ASSUMPTION
    "outreach_capacity_pct": 0.20,
    # Hazard clipping bounds (monthly hazard) - ASSUMPTION
    "hazard_clip_min": 0.001,
    "hazard_clip_max": 0.30,
    # Risk threshold for comparison (0.5) - not used for primary segmentation
    "risk_threshold_05": 0.5,
    # --- Economics assumptions for intervention (Part 2) ---
    # Cost to contact a customer (call, email, mail) - ASSUMPTION
    "contact_cost": 5.0,
    # Cost of retention offer per contacted customer (paid to everyone contacted) - ASSUMPTION
    "offer_cost": 50.0,
    # Probability an at-risk customer is retained if contacted (save rate) - ASSUMPTION
    "save_rate": 0.20,
    # Per-quadrant offer cost overrides (optional, None = use global offer_cost) - ASSUMPTION
    "offer_cost_high_value_high_risk": 75.0,
    "offer_cost_high_value_low_risk": 25.0,
    "offer_cost_low_value_high_risk": 30.0,
    "offer_cost_low_value_low_risk": 15.0,
}

# Derived values
CLV_CONFIG["monthly_discount_rate"] = (1 + CLV_CONFIG["annual_discount_rate"]) ** (1/12) - 1